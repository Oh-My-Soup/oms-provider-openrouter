//! `oms-provider-openrouter` — `OpenRouter` Unified Gateway Provider for OMS v2 (Slot 1,
//! RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Brokered HTTP & Credential Isolation (`R19`, `B5`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with redacted `Debug` output and [`oms_contracts::RedirectPolicy::DenyAll`] by default.
//! - **`OpenRouter` Routing & Attribution**: Typed `provider` routing preferences,
//!   fallback `models`, `transforms`, `reasoning: { effort, exclude }`, `HTTP-Referer` /
//!   `X-Title` headers, and Anthropic `cache_control: { type: "ephemeral" }` breakpoints.
//! - **Chunk-Safe Multi-Byte UTF-8 SSE Streaming & Keep-Alive Handling**: Ignores
//!   `: OPENROUTER PROCESSING` keep-alive comments cleanly, splits inline `<think>...</think>`
//!   alongside `delta.reasoning` / `delta.reasoning_details`, parses inline `usage.cost` &
//!   `cached_tokens`, and maps mid-stream HTTP 200 SSE `{"error": ...}` frames to typed errors.
//! - **Strict B4 Correlation**: Rejects duplicate, conflicting or missing/empty native
//!   `tool_calls[].id` fail-closed before emitting `ToolCallProposed` or `Completed`.
//! - **Reasoning Replay**: `reasoning_details` are stored and sent back unchanged while provider,
//!   endpoint, account and model stay the same.
//! - **Refusal Isolation**: A refused or content-filtered turn returns no content, tool calls
//!   or replay attachments.
//! - **Error Text**: Upstream error text is scrubbed of credential patterns and size limited.
//! - **Brokered Generation Stats**: Queries `/api/v1/generation?id={gen_id}` with strict
//!   query/path injection rejection.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod generation;
pub mod model_rules;
pub mod parse;
pub mod provider;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV,
    DEFAULT_OPENROUTER_BASE_URL, DEFAULT_OPENROUTER_ENDPOINT,
    DEFAULT_OPENROUTER_GENERATION_ENDPOINT, DEFAULT_TIMEOUT_MS, DataCollectionPolicy,
    EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator, OPENROUTER_API_FAMILY,
    OpenRouterConfig, OpenRouterProviderPreferences, PROVIDER_ID, PROVIDER_MODULE_ID,
    PROVIDER_VERSION, ProviderSort, RetryPolicy, StaticEpochProvider, SystemClock,
    resolve_openrouter_chat_endpoint, resolve_openrouter_generation_endpoint,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedImageBlock, EncodedOpenRouterRequest,
    ImageEncodeError, ImagePayloadResolver, InMemoryContributionResolver,
    InMemoryImagePayloadResolver, MAX_OPENROUTER_STOP_SEQUENCES,
    OPENROUTER_MAX_REQUEST_IMAGE_BASE64_BYTES, OPENROUTER_MAX_REQUEST_IMAGES,
    build_openrouter_headers, compute_projection_digest, effective_model,
    encode_openrouter_request, encode_openrouter_request_with_options, encode_tool_descriptor,
    encode_tool_outcome,
};
pub use error::{MalformedCorrelationKind, OpenRouterError};
pub use generation::{
    MAX_GENERATION_ID_LEN, OpenRouterGenerationStats, build_generation_stats_request,
    fetch_generation_stats, parse_generation_stats_body, validate_generation_id,
};
pub use model_rules::{
    ModelCapabilities, ReasoningScope, is_anthropic_model, model_capabilities, model_family,
};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    OpenRouterCallCorrelation, OpenRouterReplayPayload, OpenRouterTurnOutcome, ParseContext,
    ThinkSplitChunk, ThinkTagStreamSplitter, ThinkingCallback, is_sse_response,
    parse_openrouter_body, parse_openrouter_inline_cost, parse_openrouter_sse_chunks,
    parse_openrouter_stream, parse_openrouter_stream_with_callback, parse_token_usage,
    strip_leading_think_tags,
};
pub use provider::OpenRouterProvider;
