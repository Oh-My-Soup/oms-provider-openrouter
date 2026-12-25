//! `OpenRouter` SSE streaming parser with chunk-safe multi-byte UTF-8 reassembly,
//! `: OPENROUTER PROCESSING` keep-alive handling, `delta.reasoning` / `delta.reasoning_details` +
//! inline `<think>...</think>` splitting, inline `usage.cost` & `cached_tokens`,
//! mid-stream `{"error": ...}` framing, and RFC-0001 B4 tool-call correlation enforcement.

use oms_contracts::{
    ConnectionEpoch, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, ProviderItemId,
    ProviderTurnResult, ReplayCompatibilityKey, TokenUsage, TurnId,
};
pub use oms_provider_support::{
    ThinkSplitChunk, ThinkTagStreamSplitter, ThinkingCallback, is_sse_response,
    parse_chat_token_usage as parse_token_usage, strip_leading_think_tags,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod delta;
mod finish;
mod stream;

pub(crate) use finish::PendingTurnOutcome;
pub(crate) use stream::{
    BodyParseError, OpenRouterFrameParser, StreamEmitState, parse_openrouter_body_uncommitted,
};
pub use stream::{
    parse_openrouter_body, parse_openrouter_inline_cost, parse_openrouter_sse_chunks,
    parse_openrouter_stream, parse_openrouter_stream_with_callback,
};

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    /// Digest of the encoded tools and messages of the request.
    pub prefix_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    /// Model slug of the request.
    pub requested_model: String,
    pub now_unix_ms: u64,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenRouterCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Durable payload hashed to derive [`oms_contracts::ReplayAttachment::payload_ref`] for `OpenRouter` turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenRouterReplayPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub has_thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_digest: Option<ContentDigest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_details: Vec<Value>,
    /// Family of the model that answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_family: Option<String>,
    /// Digest of the request, when the reasoning is only valid after exactly that content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_digest: Option<ContentDigest>,
    pub correlations: Vec<OpenRouterCallCorrelation>,
}

/// Enriched turn outcome exposing OpenRouter-specific streaming telemetry alongside the
/// canonical [`ProviderTurnResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpenRouterTurnOutcome {
    /// Canonical OMS v2 provider turn result (carrying the final reply's context-sized usage).
    pub turn: ProviderTurnResult,
    /// Cumulative token usage billed on earlier discarded benign empty replies retried within this
    /// turn, kept separate from [`Self::turn`]`::usage` so context-window tracking stays accurate.
    pub discarded_empty_usage: Option<TokenUsage>,
    /// Authoritative inline cost reported by `OpenRouter` `usage.cost` (including BYOK upstream
    /// cost and any discarded benign empty replies within this turn).
    pub inline_cost_usd: Option<f64>,
    /// Upstream provider name reported by `OpenRouter` (`chunk.provider`).
    pub upstream_provider: Option<String>,
    /// Native upstream finish reason reported on the choice (`choice.native_finish_reason`).
    pub native_finish_reason: Option<String>,
    /// Number of SSE keep-alive comment lines (such as `: OPENROUTER PROCESSING`) ignored cleanly.
    pub keepalive_comments_seen: usize,
    /// Structured replay payload whose SHA-256 digest matches the produced [`oms_contracts::ReplayAttachment`].
    pub replay_payload: Option<OpenRouterReplayPayload>,
}
