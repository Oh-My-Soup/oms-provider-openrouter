//! [`OpenRouterProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1,
//! `provider_id = "openrouter"`) strictly over the brokered [`oms_sdk::HttpCredentialBroker`]
//! boundary (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, HttpBrokerRequest, LogicalCallId, ProjectionConstraints, ProviderEvent,
    ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{ProjectionOutline, estimate_plan_tokens};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, OpenRouterConfig, PROVIDER_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedOpenRouterRequest,
        encode_openrouter_request_with_options,
    },
    error::{ERROR_FORMAT, OpenRouterError},
    generation::{OpenRouterGenerationStats, fetch_generation_stats},
    parse::{
        OpenRouterTurnOutcome, ParseContext, ThinkingCallback, is_sse_response,
        parse_openrouter_body, parse_openrouter_stream_with_callback,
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
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        let now_unix_ms = self.clock.now_unix_ms();
        let conn_epoch = self.connection_epoch();

        let mut encode_opts = EncodeOptions::new(now_unix_ms).with_connection_epoch(conn_epoch);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded = encode_openrouter_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded)?;

        let http_resp = self
            .http_broker
            .execute_http(http_req)
            .await
            .map_err(OpenRouterError::Broker)?;

        if !(200..300).contains(&http_resp.status) {
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&http_resp.body);
            return Err(OpenRouterError::HttpStatus {
                status: http_resp.status,
                provider_code,
                body_excerpt,
            });
        }

        let parse_ctx = ParseContext {
            connection_epoch: conn_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
        };

        if is_sse_response(&http_resp.headers, &http_resp.body) {
            parse_openrouter_stream_with_callback(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
                self.thinking_callback.as_ref(),
            )
            .await
        } else {
            parse_openrouter_body(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
                self.thinking_callback.as_ref(),
            )
            .await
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
