//! Error definitions for `oms-provider-openrouter` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use oms_contracts::{ContractError, LogicalCallId};
pub use oms_provider_support::call_correlation::MalformedCorrelationKind;
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, ResponseFrameError, SseUtf8Error, UnresolvedContribution,
    WireCallIdConflict, scrub_error_label,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// How `OpenRouter` reports errors in JSON responses and stream frames.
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

    /// Rejected generation ID containing invalid or injection characters (e.g. `&`, `?`, `/`, `..`).
    #[error("invalid OpenRouter generation ID: {0}")]
    InvalidGenerationId(String),

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("OpenRouter HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
    },

    /// `OpenRouter` emitted an explicit error object (including mid-stream HTTP 200 SSE
    /// `{"error": {"code": 402, "message": "..."}}` frames).
    #[error("OpenRouter provider error (code={code:?}): {message}")]
    ProviderError {
        code: Option<String>,
        message: String,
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
            OpenRouterError::ImageEncode(ref err) => match err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(err.to_string())
                }
                ImageEncodeError::DigestMismatch(_) => Self::Internal(err.to_string()),
            },
            OpenRouterError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}
