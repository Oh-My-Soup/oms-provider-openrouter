//! [`OpenRouterProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1,
//! `provider_id = "openrouter"`) strictly over the brokered [`oms_sdk::HttpCredentialBroker`]
//! boundary (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ProjectionOutline, ReplayPayloadStore, ResponseBody, estimate_plan_tokens,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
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
        OpenRouterFrameParser, OpenRouterTurnOutcome, ParseContext, ThinkingCallback,
        parse_openrouter_body_with_store,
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
    /// Events are sent as the response arrives. When the request has `reasoning_details` and is
    /// refused before any event, it is sent once more without them.
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        let mut refused = self.refused_reasoning().clone();
        let encoded = self.encode(&plan, &refused)?;
        let has_reasoning = !encoded.sent_reasoning.is_empty();
        let failure = match self.attempt(&plan, encoded, &event_tx).await {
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
        let encoded = self.encode(&plan, &refused)?;
        let outcome = self
            .attempt(&plan, encoded, &event_tx)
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
    ) -> Result<EncodedOpenRouterRequest, OpenRouterError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(self.connection_epoch())
            .with_refused_reasoning(refused_reasoning);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(store) = &self.replay_store {
            options = options.with_replay_store(store.as_ref());
        }
        encode_openrouter_request_with_options(&self.config, plan, &options)
    }

    /// Send the request once and read the reply.
    async fn attempt(
        &self,
        plan: &ProviderRequestPlan,
        encoded: EncodedOpenRouterRequest,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, FailedAttempt> {
        let request = self.build_http_request(&encoded)?;
        let response = self
            .http_broker
            .execute_http_stream(request)
            .await
            .map_err(OpenRouterError::Broker)?;
        let mut response = ResponseBody::new(response);

        let status = response.status();
        if !(200..300).contains(&status) {
            let body = response.read_error_body().await;
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&body);
            return Err(FailedAttempt::before_events(OpenRouterError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            }));
        }

        let parse_ctx = ParseContext {
            connection_epoch: self.connection_epoch(),
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            prefix_digest: encoded.prefix_digest,
            compatibility_key: encoded.compatibility_key,
            requested_model: encoded.effective_model,
            now_unix_ms: self.clock.now_unix_ms(),
        };
        let thinking_callback = self.thinking_callback.as_ref();
        let replay_store = self.replay_store.as_deref();

        if !response.is_sse().await.map_err(OpenRouterError::Broker)? {
            let body = response
                .read_to_end()
                .await
                .map_err(OpenRouterError::Broker)?;
            return parse_openrouter_body_with_store(
                &body,
                &parse_ctx,
                &self.logical_call_ids,
                event_tx,
                thinking_callback,
                replay_store,
            )
            .await
            .map_err(|error| FailedAttempt {
                error,
                has_sent_events: true,
            });
        }

        let mut parser = OpenRouterFrameParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            event_tx,
            thinking_callback,
            replay_store,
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
                Err(error) => {
                    return Err(FailedAttempt {
                        error,
                        has_sent_events: parser.has_sent_events(),
                    });
                }
            }
        }
        parser
            .finish(frames.comments_seen())
            .await
            .map_err(|error| FailedAttempt {
                error,
                has_sent_events: true,
            })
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
}

/// Error of one request.
struct FailedAttempt {
    error: OpenRouterError,
    has_sent_events: bool,
}

impl FailedAttempt {
    const fn before_events(error: OpenRouterError) -> Self {
        Self {
            error,
            has_sent_events: false,
        }
    }

    /// Whether the upstream may have refused the `reasoning_details` of the request.
    ///
    /// The message is often only `Provider returned error`, so the status decides. After a
    /// keep-alive the status is already sent, and the error is a frame of the stream.
    fn can_be_refused_reasoning(&self) -> bool {
        !self.has_sent_events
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
