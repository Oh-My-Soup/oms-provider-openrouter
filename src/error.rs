//! Error definitions for `oms-provider-openrouter` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use std::time::Duration;

use oms_contracts::{ContractError, LogicalCallId};
pub use oms_provider_support::call_correlation::MalformedCorrelationKind;
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, ResponseFrameError, SseUtf8Error, UnresolvedContribution,
    WireCallIdConflict, classify_retryable_status, parse_error_json, scrub_error_label,
};
use oms_sdk::SdkError;
use serde_json::Value;
use thiserror::Error;

/// How `OpenRouter` reports errors in JSON responses and stream frames.
///
/// Always prefers `error.code` (numeric or string) over `error.metadata.error_type` so
/// authoritative HTTP status codes (e.g. `400`, `401`, `500`, `502`) are never overwritten by
/// provider-specific typed error names; `error.metadata.error_type` is inspected separately for
/// `context_length_exceeded` and used only as a fallback when `error.code` is absent.
pub(crate) const ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::CodeOrNumber).with_text_errors();

/// Typed errors produced by [`crate::OpenRouterProvider`], request encoding,
/// SSE/JSON response parsing, and generation metadata queries.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OpenRouterError {
    /// RFC-0001 B4: Provider batch contained duplicate, conflicting or missing/empty native `id`s
    /// on host-owned function calls; rejected fail-closed prior to tool execution.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping `LogicalCallId` or `ConnectionEpoch` counter overflow.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid `OpenRouter` provider configuration or forbidden redirect policy.
    #[error("invalid OpenRouter provider config: {0}")]
    InvalidConfig(String),

    /// Request supplied more stop sequences than `OpenRouter` accepts.
    #[error("OpenRouter accepts at most {max} stop sequences, got {provided}")]
    TooManyStopSequences { provided: usize, max: usize },

    /// Rejected generation ID containing invalid or injection characters (e.g. `&`, `?`, `/`, `..`).
    #[error("invalid OpenRouter generation ID: {0}")]
    InvalidGenerationId(String),

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("OpenRouter HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
        context_overflow: bool,
    },

    /// `OpenRouter` emitted an explicit error object (including mid-stream HTTP 200 SSE
    /// `{"error": {"code": 402, "message": "..."}}` frames).
    #[error("OpenRouter provider error (code={code:?}): {message}")]
    ProviderError {
        code: Option<String>,
        message: String,
        context_overflow: bool,
    },

    /// Response payload or SSE byte stream was syntactically or semantically malformed.
    #[error("malformed OpenRouter response payload: {0}")]
    MalformedResponse(String),

    /// A prompt contribution of the plan has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// A stored replay payload was changed.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrity(#[from] ReplayDigestMismatch),

    /// Multimodal inline image validation, resolution, or wire encoding failure.
    #[error("image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl OpenRouterError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<LogicalCallIdsExhausted> for OpenRouterError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<SseUtf8Error> for OpenRouterError {
    fn from(error: SseUtf8Error) -> Self {
        Self::MalformedResponse(error.to_string())
    }
}

impl From<WireCallIdConflict> for OpenRouterError {
    fn from(conflict: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            logical_call_ids: vec![conflict.logical_call_id],
            native_call_id: Some(scrub_error_label(conflict.call_id.as_str())),
            detail: conflict.to_string(),
        }
    }
}

impl From<ResponseFrameError> for OpenRouterError {
    fn from(error: ResponseFrameError) -> Self {
        match error {
            ResponseFrameError::Transport(error) => Self::Broker(error),
            ResponseFrameError::Utf8(error) => error.into(),
        }
    }
}

impl From<OpenRouterError> for SdkError {
    fn from(err: OpenRouterError) -> Self {
        match err {
            OpenRouterError::Broker(sdk_err) => sdk_err,
            OpenRouterError::Contract(contract_err) => Self::Contract(contract_err),
            OpenRouterError::InvalidConfig(msg) | OpenRouterError::InvalidGenerationId(msg) => {
                Self::InvalidArgument(msg)
            }
            OpenRouterError::TooManyStopSequences { .. } => Self::InvalidArgument(err.to_string()),
            OpenRouterError::HttpStatus {
                status,
                retryable,
                retry_after,
                context_overflow,
                ..
            } => Self::ProviderRejected {
                status,
                retryable,
                retry_after,
                context_overflow,
                message: err.to_string(),
            },
            OpenRouterError::ProviderError {
                ref code,
                context_overflow,
                ..
            } => {
                let status = parse_provider_error_status(code.as_deref(), context_overflow);
                let retryable = is_retryable_provider_error(code.as_deref(), context_overflow);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            OpenRouterError::ImageEncode(ref img_err) => match img_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(img_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(img_err.to_string())
                }
                ImageEncodeError::DigestMismatch(_) => Self::Internal(img_err.to_string()),
            },
            OpenRouterError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            OpenRouterError::MalformedNativeCorrelation { .. }
            | OpenRouterError::IdOverflow(_)
            | OpenRouterError::MalformedResponse(_)
            | OpenRouterError::UnresolvedContribution(_)
            | OpenRouterError::ReplayIntegrity(_)
            | OpenRouterError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

/// Extract `(code, message, context_overflow)` from a JSON `error` object or string (`CS-85`).
///
/// Prefers `error.code` (numeric or string) when present so numeric HTTP status codes like `400`,
/// `401`, `500`, and `502` are preserved intact, while inspecting `error.metadata.error_type`
/// independently for `context_length_exceeded` (and falling back to it only when `error.code` is
/// absent).
pub(crate) fn read_openrouter_error(
    error: Option<&Value>,
    default_message: &str,
) -> (Option<String>, String, bool) {
    let (code, message) = ERROR_FORMAT.read_error(error, default_message);
    let metadata_error_type = extract_metadata_error_type(error);
    let context_overflow = is_openrouter_context_overflow(
        http_error_status(code.as_deref()),
        code.as_deref(),
        metadata_error_type,
        &message,
    );
    let effective_code = code.or_else(|| metadata_error_type.map(scrub_error_label));
    (effective_code, message, context_overflow)
}

/// Extract `(provider_code, body_excerpt, context_overflow)` from a non-2xx `OpenRouter` HTTP
/// error body (`CS-85`).
pub(crate) fn read_openrouter_http_error(
    status: u16,
    body: &[u8],
) -> (Option<String>, String, bool) {
    let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(body);
    let parsed = parse_error_json(body);
    let metadata_error_type =
        extract_metadata_error_type(parsed.as_ref().and_then(|payload| payload.get("error")));
    let context_overflow = is_openrouter_context_overflow(
        Some(status),
        provider_code.as_deref(),
        metadata_error_type,
        &body_excerpt,
    );
    let effective_code = provider_code.or_else(|| metadata_error_type.map(scrub_error_label));
    (effective_code, body_excerpt, context_overflow)
}

fn extract_metadata_error_type(error: Option<&Value>) -> Option<&str> {
    error
        .and_then(|val| val.get("metadata"))
        .and_then(|meta| meta.get("error_type"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Detect `OpenRouter` context-length overflow rejections from typed error codes
/// (`error.metadata.error_type == "context_length_exceeded"`) or 400 error text.
pub(crate) fn is_openrouter_context_overflow(
    status_hint: Option<u16>,
    code: Option<&str>,
    metadata_error_type: Option<&str>,
    message: &str,
) -> bool {
    let is_overflow_code = |raw: &str| raw.trim().eq_ignore_ascii_case("context_length_exceeded");
    if metadata_error_type.is_some_and(is_overflow_code) || code.is_some_and(is_overflow_code) {
        return true;
    }
    if status_hint.is_some_and(|status| status != 400) {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    lower.contains("context_length_exceeded")
        || lower.contains("maximum context length")
        || lower.contains("context length exceeded")
        || lower.contains("prompt is too long")
        || lower.contains("exceeds the context")
}

/// HTTP error status in a numeric `code`. Other numbers are not a status.
fn http_error_status(code: Option<&str>) -> Option<u16> {
    let status = code?.trim().parse::<u16>().ok()?;
    (400..600).contains(&status).then_some(status)
}

pub(crate) fn parse_provider_error_status(code: Option<&str>, context_overflow: bool) -> u16 {
    if let Some(status) = http_error_status(code) {
        return status;
    }
    if context_overflow {
        return 400;
    }
    match code.map(|raw| raw.trim().to_ascii_lowercase()).as_deref() {
        Some("rate_limit_exceeded" | "too_many_requests" | "rate_limit") => 429,
        Some("overloaded" | "provider_overloaded" | "service_unavailable") => 503,
        Some("bad_gateway" | "provider_unavailable") => 502,
        Some("timeout" | "gateway_timeout" | "request_timeout") => 504,
        Some("authentication" | "authentication_error" | "unauthorized") => 401,
        Some("insufficient_credits" | "payment_required") => 402,
        Some("permission_denied" | "forbidden" | "moderation_flagged") => 403,
        Some("not_found" | "model_not_found") => 404,
        Some("invalid_request" | "invalid_request_error" | "bad_request" | "validation_error") => {
            400
        }
        _ => 500,
    }
}

/// Returns `true` when an `OpenRouter` in-stream or JSON `ProviderError` represents a transient
/// upstream failure eligible for pre-delta retry and runtime fallback (`CS-34`, `CS-85`).
pub(crate) fn is_retryable_provider_error(code: Option<&str>, context_overflow: bool) -> bool {
    if context_overflow {
        return false;
    }
    if let Some(status) = http_error_status(code) {
        return classify_retryable_status(status).is_retryable();
    }
    matches!(
        code.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some(
            "rate_limit_exceeded"
                | "too_many_requests"
                | "rate_limit"
                | "overloaded"
                | "provider_overloaded"
                | "service_unavailable"
                | "provider_unavailable"
                | "bad_gateway"
                | "timeout"
                | "gateway_timeout"
                | "request_timeout"
                | "server"
                | "unmapped"
                | "server_error"
                | "internal_error"
                | "internal_server_error"
        )
    )
}
