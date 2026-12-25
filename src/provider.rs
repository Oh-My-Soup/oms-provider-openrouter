//! [`OpenRouterProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1,
//! `provider_id = "openrouter"`) strictly over the brokered [`oms_sdk::HttpCredentialBroker`]
//! boundary (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId,
    ModelRequestOptions, ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult, TokenUsage,
};
use oms_provider_support::{
    ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ProjectionOutline, ReplayPayloadStore, ResponseBody, RetryableHttpOutcome, TokioRetrySleeper,
    TurnAckTracker, classify_http_response, estimate_plan_tokens, is_benign_empty_completion,
    is_retryable_sdk_error, run_pre_delta_turn,
};
use oms_sdk::{CancelSignal, HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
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
    error::{OpenRouterError, is_retryable_provider_error, read_openrouter_http_error},
    generation::{OpenRouterGenerationStats, fetch_generation_stats},
    parse::{
        BodyParseError, OpenRouterFrameParser, OpenRouterTurnOutcome, ParseContext,
        PendingTurnOutcome, StreamEmitState, ThinkingCallback, parse_openrouter_body_uncommitted,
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
    ///
    /// Text-only `OpenRouter` endpoints return HTTP 404 (`"No endpoints found that support image input"`)
    /// when `image_url` blocks are sent. Callers (such as `oms-next`) should attach a resolver
    /// only when the selected model advertises vision input support (`supports_vision`), leaving
    /// text-only models without a resolver so historical images stay as `[image_ref: ...]` text.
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
    ///
    /// Closing the receiver of `event_tx` stops a running request at once.
    pub async fn stream_turn_detailed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        options.validate()?;
        let refused = self.refused_reasoning().clone();
        let encoded = self.encode(&plan, &refused, &options)?;
        let state = TurnState {
            plan: &plan,
            options: &options,
            event_tx: &event_tx,
            request: Mutex::new(Arc::new(encoded)),
            left_out_reasoning: AtomicBool::new(false),
            selected: Mutex::new(None),
            discarded: Mutex::new(DiscardedReplies::default()),
        };

        run_pre_delta_turn(
            &self.config.retry_policy,
            &CancelSignal::never(),
            self.clock.as_ref(),
            &TokioRetrySleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => OpenRouterError::Broker(SdkError::Cancelled(
                    "pre-delta retry cancelled".to_owned(),
                )),
                PreDeltaRetryError::Attempt(error) => error,
            },
            |_closed| OpenRouterError::StreamReceiverClosed,
            |_attempt_num, ack_tracker| self.run_attempt(&state, ack_tracker),
        )
        .await?;

        let mut selected = state
            .selected
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .ok_or_else(|| {
                OpenRouterError::MalformedResponse(
                    "OpenRouter turn ended without a reply".to_owned(),
                )
            })?;
        let discarded = state
            .discarded
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        selected.add_discarded_accounting(discarded.usage, discarded.cost_usd);
        let outcome = selected
            .commit(&event_tx, self.replay_store.as_deref())
            .await?;

        // Without the reasoning it worked, so later requests leave it out from the start.
        if state.left_out_reasoning.into_inner() {
            self.refused_reasoning().extend(stored_payloads(&plan));
        }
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

    /// Send the request, and once more without `reasoning_details` when the upstream may have
    /// refused them.
    async fn run_attempt(
        &self,
        state: &TurnState<'_>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenRouterError> {
        state.discard_selected();

        let request = Arc::clone(&state.request.lock().unwrap_or_else(PoisonError::into_inner));
        let mut reply = self.send_once(state, &request, ack_tracker.clone()).await;
        let is_refused = !request.sent_reasoning.is_empty()
            && reply
                .as_ref()
                .is_err_and(FailedAttempt::can_be_refused_reasoning);
        if is_refused {
            let request = match self.leave_out_reasoning(state) {
                Ok(request) => request,
                Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
            };
            reply = self.send_once(state, &request, ack_tracker).await;
        }

        let pending = match reply {
            Ok(pending) => pending,
            Err(failed) => return failed.into_outcome(),
        };
        let emitted_any_delta = pending.emit_state.emitted_any_delta();
        let is_empty = is_benign_empty_completion(&pending.outcome.turn, emitted_any_delta);
        // No events here: `PendingTurnOutcome::commit` sends them after it has stored the replay
        // payload that they refer to.
        let commit = PendingTurnCommit::new(pending.outcome.turn.clone(), Vec::new());
        *state
            .selected
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(pending);

        if is_empty {
            PreDeltaAttemptOutcome::EmptyCompletion {
                result: commit,
                emitted_any_delta,
            }
        } else {
            PreDeltaAttemptOutcome::Completed(commit)
        }
    }

    /// Encode the request of this turn again without any `reasoning_details`.
    fn leave_out_reasoning(
        &self,
        state: &TurnState<'_>,
    ) -> Result<Arc<EncodedOpenRouterRequest>, OpenRouterError> {
        // All of them, because details that were left out can match the shorter request again.
        let mut refused = self.refused_reasoning().clone();
        refused.extend(stored_payloads(state.plan));
        let request = Arc::new(self.encode(state.plan, &refused, state.options)?);

        *state.request.lock().unwrap_or_else(PoisonError::into_inner) = Arc::clone(&request);
        state.left_out_reasoning.store(true, Ordering::Release);
        Ok(request)
    }

    /// Send the request once and read the reply.
    async fn send_once(
        &self,
        state: &TurnState<'_>,
        encoded: &EncodedOpenRouterRequest,
        ack_tracker: TurnAckTracker,
    ) -> Result<PendingTurnOutcome, FailedAttempt> {
        let request = self.build_http_request(encoded)?;
        let response = self
            .http_broker
            .execute_http_stream(request)
            .await
            .map_err(FailedAttempt::before_response)?;
        if !(200..300).contains(&response.status) {
            return Err(self.read_refusal(response).await);
        }

        let parse_ctx = ParseContext {
            connection_epoch: self.connection_epoch(),
            turn_id: state.plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            prefix_digest: encoded.prefix_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            requested_model: encoded.effective_model.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
        };
        let thinking_callback = self.thinking_callback.as_ref();

        // Once the response has started, a lost connection is final, because the upstream may still
        // run and bill the first request.
        let mut response = ResponseBody::new(response);
        if !response.is_sse().await.map_err(OpenRouterError::Broker)? {
            let body = response
                .read_to_end()
                .await
                .map_err(OpenRouterError::Broker)?;
            return parse_openrouter_body_uncommitted(
                &body,
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                thinking_callback,
                ack_tracker,
            )
            .await
            .map_err(FailedAttempt::from);
        }

        let mut parser = OpenRouterFrameParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            state.event_tx,
            thinking_callback,
            ack_tracker,
        );
        let mut frames = response.into_frames();
        loop {
            let is_done = match frames.next_frame().await {
                Ok(Some(frame)) => parser.push(&frame).await,
                Ok(None) => Ok(true),
                Err(error) => Err(error.into()),
            };
            match is_done {
                Ok(false) => {}
                Ok(true) => break,
                Err(error) => return Err(FailedAttempt::in_reply(error, parser.emit_state())),
            }
        }
        parser
            .finish_uncommitted(frames.comments_seen())
            .await
            .map_err(FailedAttempt::from)
    }

    /// Read the error of a `response` with an error status.
    async fn read_refusal(&self, response: HttpBrokerStreamResponse) -> FailedAttempt {
        let status = response.status;
        let classification =
            classify_http_response(status, &response.headers, self.clock.now_unix_ms());
        let body = ResponseBody::new(response).read_error_body().await;
        let (provider_code, body_excerpt, context_overflow) =
            read_openrouter_http_error(status, &body);

        let (is_transient, retry_after) = match classification {
            RetryableHttpOutcome::Retryable { retry_after, .. } => (!context_overflow, retry_after),
            RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                (false, None)
            }
        };
        FailedAttempt {
            error: OpenRouterError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                retryable: is_transient,
                retry_after,
                context_overflow,
            },
            emit_state: StreamEmitState::Pending,
            is_transient,
            retry_after,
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

/// State of one turn that its attempts share.
struct TurnState<'a> {
    plan: &'a ProviderRequestPlan,
    options: &'a ModelRequestOptions,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    request: Mutex<Arc<EncodedOpenRouterRequest>>,
    /// Whether `request` was encoded again without `reasoning_details`.
    left_out_reasoning: AtomicBool,
    /// Whole outcome of the last completed attempt, because [`run_pre_delta_turn`] returns only the
    /// canonical turn.
    selected: Mutex<Option<PendingTurnOutcome>>,
    discarded: Mutex<DiscardedReplies>,
}

/// Accounting of the empty replies that were retried.
#[derive(Debug, Default)]
struct DiscardedReplies {
    usage: Option<TokenUsage>,
    cost_usd: Option<f64>,
}

impl TurnState<'_> {
    /// Drop the reply of the attempt before this one, and count its usage and cost.
    fn discard_selected(&self) {
        let selected = self
            .selected
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(reply) = selected else {
            return;
        };

        let mut discarded = self
            .discarded
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if reply.has_usage {
            let usage = reply.outcome.turn.usage;
            let total = discarded.usage.get_or_insert_default();
            total.input_tokens = total.input_tokens.saturating_add(usage.input_tokens);
            total.output_tokens = total.output_tokens.saturating_add(usage.output_tokens);
            total.cached_input_tokens = total
                .cached_input_tokens
                .saturating_add(usage.cached_input_tokens);
            total.reasoning_tokens = total
                .reasoning_tokens
                .saturating_add(usage.reasoning_tokens);
        }

        let cost = reply.outcome.inline_cost_usd;
        if let Some(cost) = cost.filter(|cost| cost.is_finite()) {
            discarded.cost_usd = Some(discarded.cost_usd.unwrap_or_default() + cost);
        }
    }
}

/// Stored payloads of `plan` that can hold `reasoning_details`.
fn stored_payloads(plan: &ProviderRequestPlan) -> impl Iterator<Item = BlobRef> + '_ {
    plan.replay_attachments
        .iter()
        .map(|attachment| attachment.payload_ref.clone())
}

/// Error of one request.
struct FailedAttempt {
    error: OpenRouterError,
    emit_state: StreamEmitState,
    /// Whether the request can be repeated when no output was sent yet.
    is_transient: bool,
    retry_after: Option<Duration>,
}

impl FailedAttempt {
    /// Error of the broker without any response.
    fn before_response(error: SdkError) -> Self {
        let retry_after = match &error {
            SdkError::ProviderRejected { retry_after, .. } => *retry_after,
            _ => None,
        };
        Self {
            is_transient: is_retryable_sdk_error(&error),
            error: OpenRouterError::Broker(error),
            emit_state: StreamEmitState::Pending,
            retry_after,
        }
    }

    /// Error in a reply that has started. Only an error that the provider reports can be repeated.
    fn in_reply(error: OpenRouterError, emit_state: StreamEmitState) -> Self {
        let is_transient = matches!(
            &error,
            OpenRouterError::ProviderError { code, context_overflow, .. }
                if is_retryable_provider_error(code.as_deref(), *context_overflow)
        );
        Self {
            error,
            emit_state,
            is_transient,
            retry_after: None,
        }
    }

    fn into_outcome(self) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenRouterError> {
        if self.is_transient {
            PreDeltaAttemptOutcome::RetryableError {
                error: self.error,
                emitted_any_delta: self.emit_state.emitted_any_delta(),
                retry_after: self.retry_after,
            }
        } else {
            PreDeltaAttemptOutcome::FatalError(self.error)
        }
    }

    /// Whether the upstream may have refused the `reasoning_details` of the request.
    ///
    /// The message is often only `Provider returned error`, so the status decides. After a
    /// keep-alive the status is already sent, and the error is a frame of the stream.
    fn can_be_refused_reasoning(&self) -> bool {
        !self.emit_state.is_acknowledged()
            && match &self.error {
                OpenRouterError::HttpStatus {
                    status,
                    context_overflow,
                    ..
                } => !context_overflow && matches!(status, 400 | 404),
                OpenRouterError::ProviderError {
                    code,
                    context_overflow,
                    ..
                } => {
                    !context_overflow
                        && matches!(
                            code.as_deref(),
                            Some(
                                "400"
                                    | "404"
                                    | "invalid_request"
                                    | "invalid_request_error"
                                    | "bad_request"
                            )
                        )
                }
                _ => false,
            }
    }
}

impl From<OpenRouterError> for FailedAttempt {
    fn from(error: OpenRouterError) -> Self {
        Self::in_reply(error, StreamEmitState::Pending)
    }
}

impl From<BodyParseError> for FailedAttempt {
    fn from(failure: BodyParseError) -> Self {
        Self::in_reply(failure.error, failure.emit_state)
    }
}
