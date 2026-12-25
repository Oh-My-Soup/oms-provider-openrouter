//! Entry points for SSE and JSON responses, and the state they collect.

use std::{collections::BTreeMap, iter};

use oms_contracts::{LogicalCallId, ProviderEvent, TokenUsage};
use oms_provider_support::{
    ReplayPayloadStore, SseDecoder, SseFrame, ThinkTagStreamSplitter, ThinkingCallback,
    TurnAckTracker, parse_chat_token_usage,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    OpenRouterTurnOutcome, ParseContext,
    delta::ingest_delta_or_message,
    finish::{PendingTurnOutcome, finalize_openrouter_turn_uncommitted},
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{ERROR_FORMAT, OpenRouterError, is_openrouter_context_overflow},
};

#[derive(Debug, Clone)]
pub(super) struct PendingToolCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) tool_name: String,
    pub(super) arguments_buf: String,
}

/// How a stream ended.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReplyEnd {
    #[default]
    Normal,
    /// `[DONE]` came without a finish reason, so nothing says that the calls are complete.
    OnlyDoneMarker,
}

/// Failure while parsing a non-streaming JSON response body, tracking downstream emission progress
/// (`CS-83`).
pub(crate) struct BodyParseError {
    pub(crate) error: OpenRouterError,
    pub(crate) emit_state: StreamEmitState,
}

/// Emission progress of one response attempt for pre-delta retry safety (`R9`, `R13`, `CS-83`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamEmitState {
    #[default]
    Pending,
    Acknowledged,
    EmittedDelta,
}

impl StreamEmitState {
    pub(crate) const fn is_acknowledged(self) -> bool {
        !matches!(self, Self::Pending)
    }

    pub(crate) const fn emitted_any_delta(self) -> bool {
        matches!(self, Self::EmittedDelta)
    }
}

#[derive(Debug)]
pub(super) struct OpenRouterStreamAccumulator {
    pub(super) emit_state: StreamEmitState,
    /// Shared turn-wide tracker ensuring `RequestAcknowledged` fires at most once across retries
    /// and `reasoning_details`-stripped fallbacks (`CS-85`).
    pub(super) ack_tracker: TurnAckTracker,
    pub(super) response_id: Option<String>,
    /// Model that answered, which is another one than requested after a fallback.
    pub(super) response_model: Option<String>,
    pub(super) upstream_provider: Option<String>,
    pub(super) finish_reason_raw: Option<String>,
    pub(super) native_finish_reason: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) inline_cost_usd: Option<f64>,
    pub(super) reasoning_buf: String,
    pub(super) reasoning_details: Vec<Value>,
    pub(super) text_buf: String,
    pub(super) think_splitter: ThinkTagStreamSplitter,
    pub(super) tool_calls: BTreeMap<usize, PendingToolCall>,
    pub(super) refusal_buf: String,
    pub(super) had_refusal: bool,
    seen_any_frame: bool,
    pub(super) reply_end: ReplyEnd,
    pub(super) keepalive_comments_seen: usize,
}

impl OpenRouterStreamAccumulator {
    fn new(ack_tracker: TurnAckTracker, seen_any_frame: bool) -> Self {
        Self {
            emit_state: StreamEmitState::Pending,
            ack_tracker,
            response_id: None,
            response_model: None,
            upstream_provider: None,
            finish_reason_raw: None,
            native_finish_reason: None,
            usage: None,
            inline_cost_usd: None,
            reasoning_buf: String::new(),
            reasoning_details: Vec::new(),
            text_buf: String::new(),
            think_splitter: ThinkTagStreamSplitter::default(),
            tool_calls: BTreeMap::new(),
            refusal_buf: String::new(),
            had_refusal: false,
            seen_any_frame,
            reply_end: ReplyEnd::Normal,
            keepalive_comments_seen: 0,
        }
    }
}

/// Parse an `OpenRouter` SSE stream split across arbitrary raw byte chunks (safely handling
/// multi-byte UTF-8 sequences split across chunk boundaries and `: OPENROUTER PROCESSING`
/// keep-alive comments).
pub async fn parse_openrouter_sse_chunks<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut decoder = SseDecoder::new();
    let mut parser = OpenRouterFrameParser::new(
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
        None,
        TurnAckTracker::new(),
    );

    for chunk in chunks {
        decoder.push(chunk);
        // The whole chunk is decoded first, so invalid bytes in it fail before any event is sent.
        let frames =
            iter::from_fn(|| decoder.next_frame().transpose()).collect::<Result<Vec<_>, _>>()?;
        for frame in frames {
            if parser.push(&frame).await? {
                return parser.finish(decoder.comments_seen()).await;
            }
        }
    }
    if let Some(frame) = decoder.finish()? {
        parser.push(&frame).await?;
    }
    parser.finish(decoder.comments_seen()).await
}

/// Parser of the frames of one reply. Each frame sends its events at once.
pub(crate) struct OpenRouterFrameParser<'a> {
    ctx: &'a ParseContext,
    id_alloc: &'a LogicalCallIdAllocator,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&'a ThinkingCallback>,
    replay_store: Option<&'a dyn ReplayPayloadStore>,
    acc: OpenRouterStreamAccumulator,
    is_done: bool,
}

impl<'a> OpenRouterFrameParser<'a> {
    pub(crate) fn new(
        ctx: &'a ParseContext,
        id_alloc: &'a LogicalCallIdAllocator,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        thinking_cb: Option<&'a ThinkingCallback>,
        replay_store: Option<&'a dyn ReplayPayloadStore>,
        ack_tracker: TurnAckTracker,
    ) -> Self {
        Self {
            ctx,
            id_alloc,
            event_tx,
            thinking_cb,
            replay_store,
            acc: OpenRouterStreamAccumulator::new(ack_tracker, false),
            is_done: false,
        }
    }

    /// Read the next frame. Returns `true` when the reply is complete.
    pub(crate) async fn push(&mut self, frame: &SseFrame<'_>) -> Result<bool, OpenRouterError> {
        self.is_done = process_sse_frame(
            &frame.data,
            &mut self.acc,
            self.ctx,
            self.id_alloc,
            self.event_tx,
            self.thinking_cb,
        )
        .await?;
        Ok(self.is_done)
    }

    /// Current downstream emission progress of this attempt (`CS-83`).
    pub(crate) const fn emit_state(&self) -> StreamEmitState {
        self.acc.emit_state
    }

    /// End the reply without emitting terminal events yet, allowing safe pre-delta empty-completion
    /// retry before committing events downstream (`R9`, `R13`).
    pub(crate) async fn finish_uncommitted(
        mut self,
        keepalive_comments_seen: usize,
    ) -> Result<PendingTurnOutcome, BodyParseError> {
        self.acc.keepalive_comments_seen = keepalive_comments_seen;
        if !self.acc.seen_any_frame {
            return Err(BodyParseError {
                error: OpenRouterError::MalformedResponse(
                    "OpenRouter SSE stream contained zero data frames".to_owned(),
                ),
                emit_state: self.acc.emit_state,
            });
        }
        if !self.is_done && self.acc.finish_reason_raw.is_none() {
            return Err(BodyParseError {
                error: OpenRouterError::MalformedResponse(
                    "OpenRouter SSE stream ended before a finish reason, so the reply is incomplete"
                        .to_owned(),
                ),
                emit_state: self.acc.emit_state,
            });
        }
        finalize_openrouter_turn_uncommitted(
            self.acc,
            self.ctx,
            self.event_tx,
            self.thinking_cb,
            self.replay_store,
        )
        .await
    }

    /// End the reply, commit terminal events, and return the turn.
    pub(crate) async fn finish(
        self,
        keepalive_comments_seen: usize,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        let event_tx = self.event_tx;
        self.finish_uncommitted(keepalive_comments_seen)
            .await
            .map_err(|failure| failure.error)?
            .commit(event_tx)
            .await
    }
}

/// Parse a complete `OpenRouter` SSE byte payload.
pub async fn parse_openrouter_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    parse_openrouter_sse_chunks(iter::once(sse_bytes), ctx, id_alloc, event_tx, None).await
}

/// Parse a complete `OpenRouter` SSE byte payload with an optional live [`ThinkingCallback`].
pub async fn parse_openrouter_stream_with_callback(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    parse_openrouter_sse_chunks(iter::once(sse_bytes), ctx, id_alloc, event_tx, thinking_cb).await
}

/// Parse a non-streaming `OpenRouter` JSON response (`application/json`).
pub async fn parse_openrouter_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    parse_openrouter_body_uncommitted(
        json_bytes,
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
        None,
        TurnAckTracker::new(),
    )
    .await
    .map_err(|failure| failure.error)?
    .commit(event_tx)
    .await
}

/// Like [`parse_openrouter_body`], keeping the replay payload in `replay_store` and deferring
/// terminal events until committed so benign empty completions can retry cleanly.
pub(crate) async fn parse_openrouter_body_uncommitted(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: Option<&dyn ReplayPayloadStore>,
    ack_tracker: TurnAckTracker,
) -> Result<PendingTurnOutcome, BodyParseError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| BodyParseError {
        error: OpenRouterError::MalformedResponse(format!(
            "invalid OpenRouter JSON response body: {error}"
        )),
        emit_state: StreamEmitState::Pending,
    })?;

    if !payload.is_object() {
        return Err(BodyParseError {
            error: OpenRouterError::MalformedResponse(
                "expected top-level JSON object for OpenRouter body".to_owned(),
            ),
            emit_state: StreamEmitState::Pending,
        });
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(payload.get("error"), "OpenRouter API error");
        let context_overflow = is_openrouter_context_overflow(None, code.as_deref(), &message);
        return Err(BodyParseError {
            error: OpenRouterError::ProviderError {
                code,
                message,
                context_overflow,
            },
            emit_state: StreamEmitState::Pending,
        });
    }

    let mut acc = OpenRouterStreamAccumulator::new(ack_tracker, true);

    if let Err(error) =
        ingest_chunk_object(&payload, &mut acc, ctx, id_alloc, event_tx, thinking_cb).await
    {
        return Err(BodyParseError {
            error,
            emit_state: acc.emit_state,
        });
    }
    finalize_openrouter_turn_uncommitted(acc, ctx, event_tx, thinking_cb, replay_store).await
}

async fn process_sse_frame(
    raw_data: &str,
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, OpenRouterError> {
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        // Some servers leave out the finish reason, and then only complete arguments count.
        if acc.finish_reason_raw.is_none() {
            acc.reply_end = ReplyEnd::OnlyDoneMarker;
        }
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        OpenRouterError::MalformedResponse(format!("invalid OpenRouter SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    // Mid-stream OpenRouter HTTP 200 SSE error framing, e.g.:
    // `data: {"error": {"code": 402, "message": "Insufficient credits"}}`
    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "OpenRouter mid-stream error");
        let context_overflow = is_openrouter_context_overflow(None, code.as_deref(), &message);
        return Err(OpenRouterError::ProviderError {
            code,
            message,
            context_overflow,
        });
    }

    ingest_chunk_object(&payload, acc, ctx, id_alloc, event_tx, thinking_cb).await?;
    Ok(false)
}

async fn ingest_chunk_object(
    payload: &Value,
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenRouterError> {
    if acc.response_id.is_none() {
        if let Some(id) = payload
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
        {
            acc.response_id = Some(id.to_owned());
        }
    }
    if let Some(model) = payload
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.trim().is_empty())
    {
        acc.response_model = Some(model.to_owned());
    }
    if acc.upstream_provider.is_none() {
        if let Some(provider_name) = payload
            .get("provider")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
        {
            acc.upstream_provider = Some(provider_name.to_owned());
        }
    }

    // Emit the first `RequestAcknowledged` as soon as a valid non-error response chunk arrives
    // so pre-delta failures or cancellations never lose acknowledgement in the runtime journal.
    ensure_acknowledged(acc, ctx, event_tx).await?;

    if let Some(usage_val) = payload.get("usage") {
        if let Some(usage) = parse_chat_token_usage(usage_val) {
            acc.usage = Some(usage);
        }
        if let Some(cost) = parse_openrouter_inline_cost(usage_val) {
            acc.inline_cost_usd = Some(cost);
        }
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if choice.get("error").is_some_and(|error| !error.is_null()) {
                let (code, message) =
                    ERROR_FORMAT.read_error(choice.get("error"), "OpenRouter choice error");
                let context_overflow =
                    is_openrouter_context_overflow(None, code.as_deref(), &message);
                return Err(OpenRouterError::ProviderError {
                    code,
                    message,
                    context_overflow,
                });
            }

            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|reason| !reason.is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }

            if let Some(nfr) = choice
                .get("native_finish_reason")
                .and_then(Value::as_str)
                .filter(|reason| !reason.trim().is_empty())
            {
                acc.native_finish_reason = Some(nfr.to_owned());
            }

            if let Some(usage_val) = choice.get("usage") {
                if let Some(usage) = parse_chat_token_usage(usage_val) {
                    acc.usage = Some(usage);
                }
                if let Some(cost) = parse_openrouter_inline_cost(usage_val) {
                    acc.inline_cost_usd = Some(cost);
                }
            }

            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                ingest_delta_or_message(acc, ctx, delta, id_alloc, event_tx, thinking_cb).await?;
            }
        }
    }

    Ok(())
}

/// Extract `OpenRouter`'s authoritative inline cost (`usage.cost`, plus BYOK
/// `cost_details.upstream_inference_cost` when `is_byok == true`, faithful to upstream
/// `applyProviderReportedCost`).
pub fn parse_openrouter_inline_cost(val: &Value) -> Option<f64> {
    if !val.is_object() {
        return None;
    }
    let raw_cost = val
        .get("cost")
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0);

    if val.get("is_byok").and_then(Value::as_bool) == Some(true) {
        let upstream = val
            .pointer("/cost_details/upstream_inference_cost")
            .and_then(Value::as_f64)
            .filter(|cost| cost.is_finite() && *cost >= 0.0);
        if let Some(up) = upstream {
            return Some(raw_cost.unwrap_or(0.0) + up);
        }
    }

    raw_cost
}

pub(super) async fn emit_thinking_delta(
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    delta: &str,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenRouterError> {
    if delta.is_empty() {
        return Ok(());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;
    acc.emit_state = StreamEmitState::EmittedDelta;
    acc.reasoning_buf.push_str(delta);
    if let Some(cb) = thinking_cb {
        cb(delta);
    }
    send_event(
        event_tx,
        ProviderEvent::ReasoningDelta {
            delta: delta.to_owned(),
        },
    )
    .await
}

pub(super) async fn emit_text_delta(
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    delta: String,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), OpenRouterError> {
    if delta.is_empty() {
        return Ok(());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;
    acc.emit_state = StreamEmitState::EmittedDelta;
    acc.text_buf.push_str(&delta);
    send_event(event_tx, ProviderEvent::TextDelta { delta }).await
}

pub(super) async fn emit_tool_args_delta(
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    logical_call_id: LogicalCallId,
    delta_json: String,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), OpenRouterError> {
    if delta_json.is_empty() {
        return Ok(());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;
    acc.emit_state = StreamEmitState::EmittedDelta;
    send_event(
        event_tx,
        ProviderEvent::ToolCallArgumentsDelta {
            logical_call_id,
            delta_json,
        },
    )
    .await
}

pub(super) async fn ensure_acknowledged(
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), OpenRouterError> {
    if !acc.emit_state.is_acknowledged() {
        acc.emit_state = StreamEmitState::Acknowledged;
        if acc.ack_tracker.claim_first() {
            send_event(
                event_tx,
                ProviderEvent::RequestAcknowledged {
                    response_id: acc.response_id.clone(),
                    acknowledged_at_unix_ms: ctx.now_unix_ms,
                },
            )
            .await?;
        }
    }
    Ok(())
}

pub(super) async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), OpenRouterError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| OpenRouterError::StreamReceiverClosed)
}
