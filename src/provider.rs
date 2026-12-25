//! [`OpenRouterProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1,
//! `provider_id = "openrouter"`) strictly over the brokered [`oms_sdk::HttpCredentialBroker`]
//! boundary (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId,
    ModelRequestOptions, ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ProjectionOutline,
    ReplayPayloadStore, ResponseBody, RetryableHttpOutcome, classify_http_response,
    classify_retryable_status, estimate_plan_tokens, execute_pre_delta_with_retry,
    is_benign_empty_completion, is_retryable_sdk_error, sleep_or_receiver_closed,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, OpenRouterConfig, PROVIDER_ID,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedOpenRouterRequest,
        encode_openrouter_request_with_options,
    },
    error::{ERROR_FORMAT, OpenRouterError},
    generation::{OpenRouterGenerationStats, fetch_generation_stats},
    parse::{
        OpenRouterFrameParser, OpenRouterTurnOutcome, ParseContext, PendingTurnOutcome,
        StreamEmitState, ThinkingCallback, parse_openrouter_body_uncommitted,
    },
};

/// `OpenRouter` Unified Gateway provider implementing [`oms_sdk::Provider`] (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or bearer tokens.
/// - Delegates `Authorization: Bearer <secret>` injection exclusively to the host broker
///   with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct OpenRouterProvider {
    config: OpenRouterConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    replay_store: Option<Arc<dyn ReplayPayloadStore>>,
    /// Payloads whose `reasoning_details` an upstream refused.
    refused_reasoning: Mutex<HashSet<BlobRef>>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl OpenRouterProvider {
    /// Construct a validated [`OpenRouterProvider`] bound to the host [`HttpCredentialBroker`].
    pub fn new(
        config: OpenRouterConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, OpenRouterError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            thinking_callback: None,
            replay_store: None,
            refused_reasoning: Mutex::new(HashSet::new()),
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped onto every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g. [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an optional [`ImagePayloadResolver`] for multimodal [`oms_contracts::ContentBlock::ImageRef`]
    /// wire encoding.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Attach an optional live [`ThinkingCallback`] invoked on every extracted reasoning delta.
    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
        self
    }

    /// Keep the payloads of replay attachments in `store`, and send stored `reasoning_details` back.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = Some(store);
        self
    }

    /// Override the initial [`ConnectionEpoch`].
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID.
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &OpenRouterConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded `OpenRouter` request.
    ///
    /// Strictly delegates credential injection to [`HttpCredentialBroker`] via
    /// [`OpenRouterConfig::secret_handle`] and NEVER embeds raw secrets in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedOpenRouterRequest,
    ) -> Result<HttpBrokerRequest, OpenRouterError> {
        let body_bytes = serde_json::to_vec(&encoded.body)
            .map_err(|error| OpenRouterError::Json(error.to_string()))?;
        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers: encoded.headers.clone(),
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Query `OpenRouter` `/api/v1/generation?id={gen_id}` through the scoped HTTP credential broker.
    ///
    /// Rejects query/path injection attempts in `gen_id` before any network call is constructed.
    pub async fn fetch_generation_stats(
        &self,
        gen_id: &str,
    ) -> Result<OpenRouterGenerationStats, OpenRouterError> {
        let epochs = self.epoch_provider.current_epochs();
        fetch_generation_stats(&self.config, self.http_broker.as_ref(), gen_id, epochs).await
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and cache boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.mark_exchange_ends();
        let estimated_input_cost = estimate_plan_tokens(
            plan,
            self.config.instructions_override.as_deref(),
            !self.config.strip_thinking_history,
        );
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "preserve_anthropic_ephemeral_cache_boundaries",
            ],
            estimated_input_cost,
        )
    }

    /// Execute a streaming `OpenRouter` turn returning both canonical [`ProviderTurnResult`]
    /// and OpenRouter-specific telemetry (`inline_cost_usd`, `upstream_provider`, keepalives).
    ///
    /// Events are sent as the response arrives. Transient HTTP failures (`408`, `424`, `429`,
    /// `500`, `502`, `503`, `504`, `529`), `Retry-After` headers, and benign empty completions
    /// retry under [`OpenRouterConfig::retry_policy`] strictly before any assistant output delta
    /// is emitted (`R9`, `R13`). When the request has `reasoning_details` and is refused before
    /// any event, it is sent once more without them.
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        self.stream_turn_detailed_with_options(plan, ModelRequestOptions::default(), event_tx)
            .await
    }

    /// Like [`Self::stream_turn_detailed`], applying additive [`ModelRequestOptions`]
    /// (`ServiceTier`, `CacheRetention`, `SamplingParams`) onto the wire request.
    pub async fn stream_turn_detailed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        options.validate()?;
        let mut refused = self.refused_reasoning().clone();
        let encoded = self.encode(&plan, &refused, &options)?;
        let has_reasoning = !encoded.sent_reasoning.is_empty();
        let failure = match self
            .execute_encoded_with_retry(&plan, &encoded, &event_tx)
            .await
        {
            Ok(outcome) => return Ok(outcome),
            Err(failure) => failure,
        };
        if !has_reasoning || !failure.can_be_refused_reasoning() {
            return Err(failure.error);
        }

        // All of them, because details that were left out can match the shorter request again.
        let stored_payloads = plan
            .replay_attachments
            .iter()
            .map(|attachment| attachment.payload_ref.clone());
        refused.extend(stored_payloads);
        let encoded = self.encode(&plan, &refused, &options)?;
        let outcome = self
            .execute_encoded_with_retry(&plan, &encoded, &event_tx)
            .await
            .map_err(|failure| failure.error)?;
        // Without the reasoning it worked, so later requests leave it out from the start.
        self.refused_reasoning().extend(refused);
        Ok(outcome)
    }

    fn refused_reasoning(&self) -> MutexGuard<'_, HashSet<BlobRef>> {
        self.refused_reasoning
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn encode(
        &self,
        plan: &ProviderRequestPlan,
        refused_reasoning: &HashSet<BlobRef>,
        request_options: &ModelRequestOptions,
    ) -> Result<EncodedOpenRouterRequest, OpenRouterError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(self.connection_epoch())
            .with_refused_reasoning(refused_reasoning)
            .with_request_options(request_options);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            options = options.with_image_resolver(resolver.as_ref());
        }
        if let Some(store) = &self.replay_store {
            options = options.with_replay_store(store.as_ref());
        }
        encode_openrouter_request_with_options(&self.config, plan, &options)
    }

    /// Execute an encoded request with bounded pre-delta transient HTTP and empty-completion
    /// retries (`R9`, `R13`).
    async fn execute_encoded_with_retry(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedOpenRouterRequest,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, FailedAttempt> {
        let cancel = CancelSignal::never();
        let ack_sent = AtomicBool::new(false);
        let pending = execute_pre_delta_with_retry(
            &self.config.retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_or_receiver_closed(delay, event_tx.clone()),
            |_attempt_num| self.attempt_once(plan, encoded, event_tx, &ack_sent),
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => FailedAttempt::before_events(OpenRouterError::Broker(
                SdkError::Cancelled("pre-delta retry cancelled".to_owned()),
            )),
            PreDeltaRetryError::Attempt(failed) => failed,
        })?;

        pending
            .commit(event_tx)
            .await
            .map_err(|error| FailedAttempt {
                error,
                emit_state: StreamEmitState::EmittedDelta,
            })
    }

    /// Send the request once and classify the reply for pre-delta retry.
    async fn attempt_once(
        &self,
        plan: &ProviderRequestPlan,
        encoded: &EncodedOpenRouterRequest,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_sent: &AtomicBool,
    ) -> PreDeltaAttemptOutcome<PendingTurnOutcome, FailedAttempt> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(FailedAttempt::before_events(
                OpenRouterError::StreamReceiverClosed,
            ));
        }

        let request = match self.build_http_request(encoded) {
            Ok(request) => request,
            Err(error) => {
                return PreDeltaAttemptOutcome::FatalError(FailedAttempt::before_events(error));
            }
        };
        let response = match self.http_broker.execute_http_stream(request).await {
            Ok(response) => response,
            Err(sdk_err) => {
                return classify_stream_error(
                    OpenRouterError::Broker(sdk_err),
                    StreamEmitState::Pending,
                );
            }
        };

        let status = response.status;
        if !(200..300).contains(&status) {
            let classification =
                classify_http_response(status, &response.headers, self.clock.now_unix_ms());
            let body = ResponseBody::new(response).read_error_body().await;
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&body);
            let failed = FailedAttempt::before_events(OpenRouterError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            });
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error: failed,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                    PreDeltaAttemptOutcome::FatalError(failed)
                }
            };
        }

        let mut response = ResponseBody::new(response);
        let parse_ctx = ParseContext {
            connection_epoch: self.connection_epoch(),
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            prefix_digest: encoded.prefix_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            requested_model: encoded.effective_model.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
        };
        let thinking_callback = self.thinking_callback.as_ref();
        let replay_store = self.replay_store.as_deref();
        let ack_suppressed = ack_sent.load(Ordering::Acquire);

        let is_sse = match response.is_sse().await {
            Ok(is_sse) => is_sse,
            Err(sdk_err) => {
                return classify_stream_error(
                    OpenRouterError::Broker(sdk_err),
                    StreamEmitState::Pending,
                );
            }
        };

        if !is_sse {
            let body = match response.read_to_end().await {
                Ok(body) => body,
                Err(sdk_err) => {
                    return classify_stream_error(
                        OpenRouterError::Broker(sdk_err),
                        StreamEmitState::Pending,
                    );
                }
            };
            return match parse_openrouter_body_uncommitted(
                &body,
                &parse_ctx,
                &self.logical_call_ids,
                event_tx,
                thinking_callback,
                replay_store,
                ack_suppressed,
            )
            .await
            {
                Ok(pending) => {
                    if pending.emit_state.is_acknowledged() {
                        ack_sent.store(true, Ordering::Release);
                    }
                    classify_completed_attempt(pending)
                }
                Err(failure) => {
                    if failure.emit_state.is_acknowledged() {
                        ack_sent.store(true, Ordering::Release);
                    }
                    classify_stream_error(failure.error, failure.emit_state)
                }
            };
        }

        let mut parser = OpenRouterFrameParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            event_tx,
            thinking_callback,
            replay_store,
            ack_suppressed,
        );
        let mut frames = response.into_frames();
        loop {
            let is_done = match frames.next_frame().await {
                Ok(Some(frame)) => parser.push(&frame).await,
                Ok(None) => Ok(true),
                Err(error) => Err(error.into()),
            };
            if parser.emit_state().is_acknowledged() {
                ack_sent.store(true, Ordering::Release);
            }
            match is_done {
                Ok(false) => {}
                Ok(true) => break,
                Err(error) => {
                    return classify_stream_error(error, parser.emit_state());
                }
            }
        }
        match parser.finish_uncommitted(frames.comments_seen()).await {
            Ok(pending) => {
                if pending.emit_state.is_acknowledged() {
                    ack_sent.store(true, Ordering::Release);
                }
                classify_completed_attempt(pending)
            }
            Err(failure) => {
                if failure.emit_state.is_acknowledged() {
                    ack_sent.store(true, Ordering::Release);
                }
                PreDeltaAttemptOutcome::FatalError(FailedAttempt {
                    error: failure.error,
                    emit_state: failure.emit_state,
                })
            }
        }
    }

    /// Execute a streaming `OpenRouter` turn returning the strongly typed [`OpenRouterError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenRouterError> {
        self.stream_turn_detailed(plan, event_tx)
            .await
            .map(|outcome| outcome.turn)
    }

    /// Execute a streaming `OpenRouter` turn with [`ModelRequestOptions`], returning the strongly
    /// typed [`OpenRouterError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenRouterError> {
        self.stream_turn_detailed_with_options(plan, options, event_tx)
            .await
            .map(|outcome| outcome.turn)
    }
}

#[async_trait]
impl Provider for OpenRouterProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn classify_completed_attempt(
    pending: PendingTurnOutcome,
) -> PreDeltaAttemptOutcome<PendingTurnOutcome, FailedAttempt> {
    let emitted_any_delta = pending.emit_state.emitted_any_delta();
    if is_benign_empty_completion(&pending.outcome.turn, emitted_any_delta) {
        PreDeltaAttemptOutcome::EmptyCompletion {
            emitted_any_delta,
            result: pending,
        }
    } else {
        PreDeltaAttemptOutcome::Completed(pending)
    }
}

fn classify_stream_error(
    error: OpenRouterError,
    emit_state: StreamEmitState,
) -> PreDeltaAttemptOutcome<PendingTurnOutcome, FailedAttempt> {
    let (is_transient, retry_after) = match &error {
        OpenRouterError::Broker(sdk_err) => {
            let retry_after = match sdk_err {
                SdkError::ProviderRejected { retry_after, .. } => *retry_after,
                _ => None,
            };
            (is_retryable_sdk_error(sdk_err), retry_after)
        }
        OpenRouterError::ProviderError { code, .. } => (
            code.as_deref()
                .and_then(|raw| raw.trim().parse::<u16>().ok())
                .is_some_and(|status| classify_retryable_status(status).is_retryable()),
            None,
        ),
        OpenRouterError::MalformedNativeCorrelation { .. }
        | OpenRouterError::IdOverflow(_)
        | OpenRouterError::InvalidConfig(_)
        | OpenRouterError::InvalidGenerationId(_)
        | OpenRouterError::HttpStatus { .. }
        | OpenRouterError::MalformedResponse(_)
        | OpenRouterError::UnresolvedContribution(_)
        | OpenRouterError::ReplayIntegrity(_)
        | OpenRouterError::ImageEncode(_)
        | OpenRouterError::Json(_)
        | OpenRouterError::StreamReceiverClosed
        | OpenRouterError::Contract(_) => (false, None),
    };
    let failed = FailedAttempt { error, emit_state };
    if is_transient {
        PreDeltaAttemptOutcome::RetryableError {
            error: failed,
            emitted_any_delta: emit_state.emitted_any_delta(),
            retry_after,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(failed)
    }
}

/// Error of one request.
struct FailedAttempt {
    error: OpenRouterError,
    emit_state: StreamEmitState,
}

impl FailedAttempt {
    const fn before_events(error: OpenRouterError) -> Self {
        Self {
            error,
            emit_state: StreamEmitState::Pending,
        }
    }

    /// Whether the upstream may have refused the `reasoning_details` of the request.
    ///
    /// The message is often only `Provider returned error`, so the status decides. After a
    /// keep-alive the status is already sent, and the error is a frame of the stream.
    fn can_be_refused_reasoning(&self) -> bool {
        !self.emit_state.is_acknowledged()
            && match &self.error {
                OpenRouterError::HttpStatus { status, .. } => matches!(status, 400 | 404),
                OpenRouterError::ProviderError { code, .. } => {
                    matches!(code.as_deref(), Some("400" | "404"))
                }
                _ => false,
            }
    }
}

impl From<OpenRouterError> for FailedAttempt {
    fn from(error: OpenRouterError) -> Self {
        Self::before_events(error)
    }
}
