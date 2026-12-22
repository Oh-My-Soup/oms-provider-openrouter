//! `OpenRouter` routing, attribution, reasoning, cache-control, and security configuration
//! (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19, B5).

use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::OpenRouterError;

/// Stable provider identifier returned by [`oms_sdk::Provider::provider_id`].
pub const PROVIDER_ID: &str = "openrouter";

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-openrouter";

/// Package version of `oms-provider-openrouter`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const OPENROUTER_API_FAMILY: &str = "openrouter_chat_completions";

/// Default `OpenRouter` API v1 base URL.
pub const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// Default `OpenRouter` Chat Completions endpoint URL.
pub const DEFAULT_OPENROUTER_ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";

/// Default `OpenRouter` generation metadata endpoint URL (without `?id=...`).
pub const DEFAULT_OPENROUTER_GENERATION_ENDPOINT: &str = "https://openrouter.ai/api/v1/generation";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "openrouter-chat-v1";

/// Default encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "openrouter-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Resolve a base URL or full endpoint into the canonical `OpenRouter` `/chat/completions` URL.
pub fn resolve_openrouter_chat_endpoint(base_or_endpoint: &str) -> String {
    let trimmed = base_or_endpoint.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/api/v1") || trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/api/v1/chat/completions")
    }
}

/// Resolve a chat endpoint or base URL into the canonical `OpenRouter` `/generation` URL.
pub fn resolve_openrouter_generation_endpoint(chat_or_base_url: &str) -> String {
    let trimmed = chat_or_base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/generation") {
        trimmed.to_owned()
    } else if let Some(prefix) = trimmed.strip_suffix("/chat/completions") {
        format!("{prefix}/generation")
    } else if trimmed.ends_with("/api/v1") || trimmed.ends_with("/v1") {
        format!("{trimmed}/generation")
    } else {
        format!("{trimmed}/api/v1/generation")
    }
}

/// `OpenRouter` upstream provider data collection policy (`provider.data_collection`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataCollectionPolicy {
    Allow,
    Deny,
}

impl DataCollectionPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Deny => "deny",
        }
    }
}

impl fmt::Display for DataCollectionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `OpenRouter` provider routing sort preference (`provider.sort`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderSort {
    Price,
    Throughput,
    Latency,
}

impl ProviderSort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Price => "price",
            Self::Throughput => "throughput",
            Self::Latency => "latency",
        }
    }
}

impl fmt::Display for ProviderSort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed `OpenRouter` upstream provider routing preferences emitted under top-level `"provider"`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenRouterProviderPreferences {
    /// Ordered list of preferred provider slugs to try first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    /// Allowlist of provider slugs permitted to serve this request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    /// Denylist of provider slugs to exclude.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    /// Whether `OpenRouter` may fall back to alternative providers if preferred ones fail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Require upstream providers to support every parameter included in the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// Upstream provider data collection policy (`"allow"` or `"deny"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<DataCollectionPolicy>,
    /// Allowed quantization levels (e.g. `"bf16"`, `"fp8"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantizations: Vec<String>,
    /// Routing sort order (`"price"`, `"throughput"`, `"latency"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
}

impl OpenRouterProviderPreferences {
    /// Returns `true` when no routing preference fields are configured.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
            && self.only.is_empty()
            && self.ignore.is_empty()
            && self.allow_fallbacks.is_none()
            && self.require_parameters.is_none()
            && self.data_collection.is_none()
            && self.quantizations.is_empty()
            && self.sort.is_none()
    }

    pub fn with_order<I, S>(mut self, order: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.order = order.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_only<I, S>(mut self, only: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.only = only.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_ignore<I, S>(mut self, ignore: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.ignore = ignore.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_allow_fallbacks(mut self, allow: bool) -> Self {
        self.allow_fallbacks = Some(allow);
        self
    }

    pub fn with_require_parameters(mut self, require: bool) -> Self {
        self.require_parameters = Some(require);
        self
    }

    pub fn with_data_collection(mut self, policy: DataCollectionPolicy) -> Self {
        self.data_collection = Some(policy);
        self
    }

    pub fn with_quantizations<I, S>(mut self, quantizations: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.quantizations = quantizations.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_sort(mut self, sort: ProviderSort) -> Self {
        self.sort = Some(sort);
        self
    }
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

/// Configuration for [`crate::OpenRouterProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] (redacted in [`fmt::Debug`]) rather than raw
/// API keys or bearer tokens, and defaults to [`RedirectPolicy::DenyAll`] (RFC-0001 R19, B5).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public fields that are independent request options and part of the serialized form"
)]
pub struct OpenRouterConfig {
    /// Target `OpenRouter` Chat Completions endpoint URL
    /// (default: `https://openrouter.ai/api/v1/chat/completions`).
    pub endpoint_url: String,
    /// Optional explicit `OpenRouter` generation metadata endpoint URL
    /// (defaults to deriving `/generation` from `endpoint_url`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_endpoint_url: Option<String>,
    /// Default model slug (e.g. `"anthropic/claude-3.5-sonnet"`), used when `plan.model` is empty.
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes; redacted in `Debug`).
    pub secret_handle: SecretHandleId,
    /// Optional `OpenRouter` upstream provider routing preferences (`"provider"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_preferences: Option<OpenRouterProviderPreferences>,
    /// Optional fallback model slugs emitted under `"models"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_models: Vec<String>,
    /// Optional `OpenRouter` prompt transforms (e.g. `["middle-out"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transforms: Vec<String>,
    /// Optional attribution URL sent via the `HTTP-Referer` request header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_referer: Option<String>,
    /// Optional application title sent via the `X-Title` request header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_title: Option<String>,
    /// Optional `OpenRouter` reasoning effort (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"none"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional `OpenRouter` `reasoning.exclude` flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_exclude: Option<bool>,
    /// When `true`, injects Anthropic `cache_control: { "type": "ephemeral" }` breakpoints
    /// on Anthropic models routed through `OpenRouter` (`anthropic/claude-*`).
    #[serde(default)]
    pub enable_anthropic_cache_control: bool,
    /// Strip historical thinking blocks when replaying prior assistant turns (default `true`).
    #[serde(default = "default_true")]
    pub strip_thinking_history: bool,
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit output token ceiling emitted as `"max_tokens"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system instructions override prepended to `messages`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Whether to include `"stream_options": { "include_usage": true }` and `"usage": { "include": true }`.
    #[serde(default = "default_true")]
    pub include_usage: bool,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "instructions_override is prompt text and is not printed"
)]
impl fmt::Debug for OpenRouterConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenRouterConfig")
            .field("endpoint_url", &self.endpoint_url)
            .field("generation_endpoint_url", &self.generation_endpoint_url)
            .field("model", &self.model)
            .field("account_affinity", &self.account_affinity)
            .field("secret_handle", &"<REDACTED>")
            .field("provider_preferences", &self.provider_preferences)
            .field("fallback_models", &self.fallback_models)
            .field("transforms", &self.transforms)
            .field("http_referer", &self.http_referer)
            .field("app_title", &self.app_title)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("reasoning_exclude", &self.reasoning_exclude)
            .field(
                "enable_anthropic_cache_control",
                &self.enable_anthropic_cache_control,
            )
            .field("strip_thinking_history", &self.strip_thinking_history)
            .field("compat_class", &self.compat_class)
            .field("encoding_rev", &self.encoding_rev)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("redirect_policy", &self.redirect_policy)
            .field("timeout_ms", &self.timeout_ms)
            .field("stream", &self.stream)
            .field("include_usage", &self.include_usage)
            .finish()
    }
}

impl OpenRouterConfig {
    /// Construct a configuration targeting the default `OpenRouter` endpoint
    /// (`https://openrouter.ai/api/v1/chat/completions`) with secure defaults
    /// (`RedirectPolicy::DenyAll`, SSE streaming enabled, opaque [`SecretHandleId`]).
    pub fn new(
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self::with_endpoint(
            DEFAULT_OPENROUTER_ENDPOINT,
            model,
            account_affinity,
            secret_handle,
        )
    }

    /// Construct a configuration targeting a custom base URL or explicit endpoint URL.
    pub fn with_endpoint(
        base_or_endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        let raw_url = base_or_endpoint_url.into();
        let endpoint_url = resolve_openrouter_chat_endpoint(&raw_url);
        Self {
            endpoint_url,
            generation_endpoint_url: None,
            model: model.into(),
            account_affinity,
            secret_handle,
            provider_preferences: None,
            fallback_models: Vec::new(),
            transforms: Vec::new(),
            http_referer: None,
            app_title: None,
            reasoning_effort: None,
            reasoning_exclude: None,
            enable_anthropic_cache_control: false,
            strip_thinking_history: true,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
            include_usage: true,
        }
    }

    /// Resolved generation metadata endpoint URL (`.../api/v1/generation`).
    pub fn resolved_generation_endpoint(&self) -> String {
        match self
            .generation_endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty())
        {
            Some(explicit) => resolve_openrouter_generation_endpoint(explicit),
            None => resolve_openrouter_generation_endpoint(&self.endpoint_url),
        }
    }

    pub fn with_generation_endpoint_url(mut self, url: impl Into<String>) -> Self {
        self.generation_endpoint_url = Some(resolve_openrouter_generation_endpoint(&url.into()));
        self
    }

    pub fn with_provider_preferences(mut self, prefs: OpenRouterProviderPreferences) -> Self {
        self.provider_preferences = Some(prefs);
        self
    }

    pub fn with_fallback_models<I, S>(mut self, models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.fallback_models = models.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_transforms<I, S>(mut self, transforms: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.transforms = transforms.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_http_referer(mut self, referer: impl Into<String>) -> Self {
        self.http_referer = Some(referer.into());
        self
    }

    pub fn with_app_title(mut self, title: impl Into<String>) -> Self {
        self.app_title = Some(title.into());
        self
    }

    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    pub fn with_reasoning_exclude(mut self, exclude: bool) -> Self {
        self.reasoning_exclude = Some(exclude);
        self
    }

    pub fn with_anthropic_cache_control(mut self, enabled: bool) -> Self {
        self.enable_anthropic_cache_control = enabled;
        self
    }

    pub fn with_strip_thinking_history(mut self, strip: bool) -> Self {
        self.strip_thinking_history = strip;
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_include_usage(mut self, include_usage: bool) -> Self {
        self.include_usage = include_usage;
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), OpenRouterError> {
        validate_http_url("endpoint_url", &self.endpoint_url)?;
        let gen_url = self.resolved_generation_endpoint();
        validate_http_url("generation_endpoint_url", &gen_url)?;

        if self.model.trim().is_empty() {
            return Err(OpenRouterError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.compat_class.trim().is_empty() {
            return Err(OpenRouterError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(OpenRouterError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(OpenRouterError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if let Some(ref referer) = self.http_referer {
            validate_header_value("http_referer", referer)?;
        }
        if let Some(ref title) = self.app_title {
            validate_header_value("app_title", title)?;
        }

        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OpenRouterError::InvalidConfig(
                    "OpenRouter provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENROUTER_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

fn validate_http_url(field: &str, raw: &str) -> Result<(), OpenRouterError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OpenRouterError::InvalidConfig(format!(
            "{field} must not be empty"
        )));
    }
    let parsed = Url::parse(trimmed).map_err(|error| {
        OpenRouterError::InvalidConfig(format!("{field} is not a valid URL: {error}"))
    })?;
    match parsed.scheme() {
        "https" | "http" => {}
        other => {
            return Err(OpenRouterError::InvalidConfig(format!(
                "{field} scheme `{other}` is forbidden; expected https or http"
            )));
        }
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(OpenRouterError::InvalidConfig(format!(
            "{field} must not contain embedded URL userinfo"
        )));
    }
    if parsed.host_str().is_none() {
        return Err(OpenRouterError::InvalidConfig(format!(
            "{field} is missing a host"
        )));
    }
    Ok(())
}

fn validate_header_value(field: &str, value: &str) -> Result<(), OpenRouterError> {
    if value
        .bytes()
        .any(|byte| byte == b'\r' || byte == b'\n' || byte == 0)
    {
        return Err(OpenRouterError::InvalidConfig(format!(
            "{field} contains forbidden header control characters"
        )));
    }
    Ok(())
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs forwarded to [`oms_sdk::HttpCredentialBroker`].
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live runtime integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror those of EpochSnapshot"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    /// Create an allocator starting from `first_id` (must be non-zero).
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    /// Allocate the next unique [`LogicalCallId`] using checked non-wrapping arithmetic.
    pub fn allocate(&self) -> Result<LogicalCallId, OpenRouterError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(OpenRouterError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
