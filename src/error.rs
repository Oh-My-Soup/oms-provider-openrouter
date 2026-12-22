//! Error definitions for `oms-provider-openrouter` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of an RFC-0001 B4 malformed native tool-call correlation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned function call omitted or sent an empty/whitespace native `id`.
    MissingOrEmptyCallId,
    /// Two or more host-owned function calls in the same batch shared a native `id`.
    DuplicateCallId,
    /// Streamed deltas for the same tool call `index` supplied conflicting non-empty native `id`s.
    ConflictingCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyCallId => f.write_str("missing_or_empty_call_id"),
            Self::DuplicateCallId => f.write_str("duplicate_call_id"),
            Self::ConflictingCallId => f.write_str("conflicting_call_id"),
        }
    }
}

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

impl From<OpenRouterError> for SdkError {
    fn from(err: OpenRouterError) -> Self {
        match err {
            OpenRouterError::Broker(sdk_err) => sdk_err,
            OpenRouterError::Contract(contract_err) => Self::Contract(contract_err),
            OpenRouterError::InvalidConfig(msg) | OpenRouterError::InvalidGenerationId(msg) => {
                Self::InvalidArgument(msg)
            }
            OpenRouterError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}
