//! `OpenRouter` SSE streaming parser with chunk-safe multi-byte UTF-8 reassembly,
//! `: OPENROUTER PROCESSING` keep-alive handling, `delta.reasoning` / `delta.reasoning_details` +
//! inline `<think>...</think>` splitting, inline `usage.cost` & `cached_tokens`,
//! mid-stream `{"error": ...}` framing, and RFC-0001 B4 tool-call correlation enforcement.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use oms_contracts::{
    BlobRef, ConnectionEpoch, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderItemId, ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode,
    TokenUsage, ToolCallSpec, TurnId,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{MalformedCorrelationKind, OpenRouterError},
    scrub::{scrub_error_label, scrub_error_message},
};

/// Optional callback invoked with live thinking/reasoning deltas.
pub type ThinkingCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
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

/// Durable payload hashed to derive [`ReplayAttachment::payload_ref`] for `OpenRouter` turns.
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
    pub correlations: Vec<OpenRouterCallCorrelation>,
}

/// Enriched turn outcome exposing OpenRouter-specific streaming telemetry alongside the
/// canonical [`ProviderTurnResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpenRouterTurnOutcome {
    /// Canonical OMS v2 provider turn result.
    pub turn: ProviderTurnResult,
    /// Authoritative inline cost reported by `OpenRouter` `usage.cost` (including BYOK upstream cost).
    pub inline_cost_usd: Option<f64>,
    /// Upstream provider name reported by `OpenRouter` (`chunk.provider`).
    pub upstream_provider: Option<String>,
    /// Native upstream finish reason reported on the choice (`choice.native_finish_reason`).
    pub native_finish_reason: Option<String>,
    /// Number of SSE keep-alive comment lines (such as `: OPENROUTER PROCESSING`) ignored cleanly.
    pub keepalive_comments_seen: usize,
    /// Structured replay payload whose SHA-256 digest matches the produced [`ReplayAttachment`].
    pub replay_payload: Option<OpenRouterReplayPayload>,
}

/// Determine whether an HTTP response should be parsed as Server-Sent Events (SSE)
/// versus non-streaming JSON fallback.
pub fn is_sse_response(headers: &BTreeMap<String, String>, body: &[u8]) -> bool {
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            let lower = value.to_ascii_lowercase();
            if lower.contains("text/event-stream") {
                return true;
            }
            if lower.contains("application/json") {
                return false;
            }
        }
    }
    let rest = body.trim_ascii_start();
    !rest.starts_with(b"{")
        && (rest.starts_with(b"event:") || rest.starts_with(b"data:") || rest.starts_with(b":"))
}

// ============================================================================
// Chunk-Safe Multi-Byte UTF-8 Incremental SSE Decoder
// ============================================================================

/// Incremental SSE byte-chunk decoder that safely buffers incomplete multi-byte UTF-8
/// code points across arbitrary chunk splits (up to 3 trailing bytes), ignores SSE comment
/// lines (`: OPENROUTER PROCESSING`), and yields complete `data:` event payloads.
#[derive(Debug, Default)]
pub struct Utf8SseDecoder {
    pending_utf8: Vec<u8>,
    line_buf: String,
    pending_cr: bool,
    current_data_lines: Vec<String>,
    keepalive_comments_seen: usize,
}

impl Utf8SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count of SSE comment lines (e.g. `: OPENROUTER PROCESSING`) observed and ignored.
    pub const fn keepalive_comments_seen(&self) -> usize {
        self.keepalive_comments_seen
    }

    /// Feed an arbitrary raw byte chunk, returning all complete SSE `data:` payloads decoded so far.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, OpenRouterError> {
        let mut frames = Vec::new();
        if chunk.is_empty() {
            return Ok(frames);
        }

        let mut owned_combined: Vec<u8>;
        let slice: &[u8] = if self.pending_utf8.is_empty() {
            chunk
        } else {
            owned_combined = std::mem::take(&mut self.pending_utf8);
            owned_combined.extend_from_slice(chunk);
            &owned_combined
        };

        let mut offset = 0usize;
        let mut remaining = slice;
        if !remaining.is_empty() {
            match std::str::from_utf8(remaining) {
                Ok(valid) => self.ingest_str(valid, &mut frames),
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let (valid_bytes, rest) =
                            remaining.split_at_checked(valid_up_to).ok_or_else(|| {
                                OpenRouterError::MalformedResponse(
                                    "UTF-8 validation error: valid prefix exceeds chunk".to_owned(),
                                )
                            })?;
                        let valid_str = std::str::from_utf8(valid_bytes).map_err(|error| {
                            OpenRouterError::MalformedResponse(format!(
                                "UTF-8 validation error: {error}"
                            ))
                        })?;
                        self.ingest_str(valid_str, &mut frames);
                        offset += valid_up_to;
                        remaining = rest;
                    }
                    if err.error_len().is_some() {
                        return Err(OpenRouterError::MalformedResponse(format!(
                            "SSE stream contains invalid UTF-8 byte sequence at offset {offset}"
                        )));
                    }
                    // Incomplete multi-byte UTF-8 sequence split at chunk boundary: carry over.
                    self.pending_utf8.extend_from_slice(remaining);
                }
            }
        }

        Ok(frames)
    }

    /// Finalize the SSE stream at EOF, failing on truncated trailing UTF-8 bytes and
    /// flushing any final unterminated `data:` frame.
    pub fn finish(&mut self) -> Result<Vec<String>, OpenRouterError> {
        if !self.pending_utf8.is_empty() {
            return Err(OpenRouterError::MalformedResponse(format!(
                "SSE stream ended with {} truncated UTF-8 trailing byte(s)",
                self.pending_utf8.len()
            )));
        }

        let mut frames = Vec::new();
        if self.pending_cr {
            self.pending_cr = false;
            self.flush_line(&mut frames);
        }
        if !self.line_buf.is_empty() {
            self.flush_line(&mut frames);
        }
        if !self.current_data_lines.is_empty() {
            frames.push(std::mem::take(&mut self.current_data_lines).join("\n"));
        }
        Ok(frames)
    }

    fn ingest_str(&mut self, text: &str, out_frames: &mut Vec<String>) {
        for ch in text.chars() {
            if self.pending_cr {
                self.pending_cr = false;
                if ch == '\n' {
                    self.flush_line(out_frames);
                    continue;
                }
                self.flush_line(out_frames);
            }
            match ch {
                '\r' => {
                    self.pending_cr = true;
                }
                '\n' => {
                    self.flush_line(out_frames);
                }
                other => {
                    self.line_buf.push(other);
                }
            }
        }
    }

    fn flush_line(&mut self, out_frames: &mut Vec<String>) {
        let line = std::mem::take(&mut self.line_buf);
        if line.is_empty() {
            if !self.current_data_lines.is_empty() {
                out_frames.push(std::mem::take(&mut self.current_data_lines).join("\n"));
            }
            return;
        }
        if line.starts_with(':') {
            self.keepalive_comments_seen = self.keepalive_comments_seen.saturating_add(1);
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            self.current_data_lines
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        }
    }
}

// ============================================================================
// Streaming `<think>...</think>` Bounded-Holdback State-Machine Splitter
// ============================================================================

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const MAX_LEADING_WS_HOLDBACK: usize = 16;

/// Output of a single [`ThinkTagStreamSplitter::push`] or [`ThinkTagStreamSplitter::finish`] step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkSplitChunk {
    /// Reasoning/thinking characters extracted from inside `<think>...</think>`.
    pub thinking_delta: String,
    /// User-visible prose characters strictly free of leading `<think>...</think>` markup.
    pub text_delta: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SplitterState {
    DetectStart,
    InThink,
    SkipPostThinkNewlines,
    Visible,
}

/// Bounded-holdback streaming state machine separating leading `<think>...</think>` reasoning
/// blocks from user-visible `TextDelta` across arbitrary chunk boundaries.
#[derive(Debug, Clone)]
pub struct ThinkTagStreamSplitter {
    state: SplitterState,
    buf: String,
    saw_think_block: bool,
}

impl Default for ThinkTagStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkTagStreamSplitter {
    pub const MAX_HOLDBACK_BYTES: usize = MAX_LEADING_WS_HOLDBACK + THINK_OPEN_TAG.len() - 1;

    pub fn new() -> Self {
        Self {
            state: SplitterState::DetectStart,
            buf: String::new(),
            saw_think_block: false,
        }
    }

    pub fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    pub const fn saw_think_block(&self) -> bool {
        self.saw_think_block
    }

    pub fn push(&mut self, chunk: &str) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        if chunk.is_empty() {
            return out;
        }

        let mut pending = chunk;
        while !pending.is_empty() {
            match self.state {
                SplitterState::DetectStart => {
                    self.buf.push_str(pending);
                    pending = "";

                    let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                    let ws_len = self.buf.len() - trimmed.len();

                    if trimmed.is_empty() {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            out.text_delta.push_str(&self.buf);
                            self.buf.clear();
                            self.state = SplitterState::Visible;
                        }
                        break;
                    }

                    if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN_TAG) {
                        let remainder = after_open.to_owned();
                        self.buf.clear();
                        self.saw_think_block = true;
                        self.state = SplitterState::InThink;
                        if !remainder.is_empty() {
                            self.process_in_think(&remainder, &mut out);
                        }
                        break;
                    }

                    if THINK_OPEN_TAG.starts_with(trimmed) {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            let prefix = self.buf.split_off(ws_len);
                            out.text_delta.push_str(&self.buf);
                            self.buf = prefix;
                        }
                        break;
                    }

                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                    self.state = SplitterState::Visible;
                }

                SplitterState::InThink => {
                    let slice = pending;
                    pending = "";
                    self.process_in_think(slice, &mut out);
                }

                SplitterState::SkipPostThinkNewlines => {
                    let stripped = pending.trim_start_matches(['\r', '\n']);
                    if stripped.is_empty() {
                        pending = "";
                    } else {
                        self.state = SplitterState::Visible;
                        pending = stripped;
                    }
                }

                SplitterState::Visible => {
                    out.text_delta.push_str(pending);
                    pending = "";
                }
            }
        }

        out
    }

    fn process_in_think(&mut self, incoming: &str, out: &mut ThinkSplitChunk) {
        self.buf.push_str(incoming);
        if let Some((thinking, after_close)) = self.buf.split_once(THINK_CLOSE_TAG) {
            out.thinking_delta.push_str(thinking);
            self.state = SplitterState::SkipPostThinkNewlines;
            let stripped = after_close.trim_start_matches(['\r', '\n']);
            if !stripped.is_empty() {
                self.state = SplitterState::Visible;
                out.text_delta.push_str(stripped);
            }
            self.buf.clear();
            return;
        }

        let holdback = longest_close_tag_prefix_suffix(&self.buf);
        let emit_end = self.buf.len() - holdback;
        if emit_end > 0 {
            let tail = self.buf.split_off(emit_end);
            out.thinking_delta.push_str(&self.buf);
            self.buf = tail;
        }
    }

    pub fn finish(&mut self) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        match self.state {
            SplitterState::DetectStart => {
                if !self.buf.is_empty() {
                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::InThink => {
                if !self.buf.is_empty() {
                    out.thinking_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::SkipPostThinkNewlines | SplitterState::Visible => {}
        }
        self.state = SplitterState::Visible;
        out
    }
}

fn longest_close_tag_prefix_suffix(text: &str) -> usize {
    let close_bytes = THINK_CLOSE_TAG.as_bytes();
    let max_len = text.len().min(close_bytes.len() - 1);
    for suffix_len in (1..=max_len).rev() {
        let split_at = text.len() - suffix_len;
        if text.is_char_boundary(split_at)
            && text.as_bytes().get(split_at..) == close_bytes.get(..suffix_len)
        {
            return suffix_len;
        }
    }
    0
}

/// Strip a leading `<think>...</think>` block from historical assistant text.
pub fn strip_leading_think_tags(text: &str) -> String {
    let mut splitter = ThinkTagStreamSplitter::new();
    let mut visible = splitter.push(text).text_delta;
    visible.push_str(&splitter.finish().text_delta);
    visible
}

// ============================================================================
// OpenRouter SSE & JSON Response Parser
// ============================================================================

#[derive(Debug, Clone)]
struct PendingToolCall {
    logical_call_id: LogicalCallId,
    raw_call_id: Option<String>,
    tool_name: String,
    arguments_buf: String,
}

#[derive(Debug, Default)]
struct OpenRouterStreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    upstream_provider: Option<String>,
    finish_reason_raw: Option<String>,
    native_finish_reason: Option<String>,
    usage: Option<TokenUsage>,
    inline_cost_usd: Option<f64>,
    reasoning_buf: String,
    reasoning_details: Vec<Value>,
    text_buf: String,
    think_splitter: ThinkTagStreamSplitter,
    tool_calls: BTreeMap<usize, PendingToolCall>,
    refusal_buf: String,
    had_refusal: bool,
    seen_any_frame: bool,
    keepalive_comments_seen: usize,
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
    let mut decoder = Utf8SseDecoder::new();
    let mut acc = OpenRouterStreamAccumulator::default();
    let mut done = false;

    for chunk in chunks {
        let frames = decoder.push_bytes(chunk)?;
        for frame in frames {
            if process_sse_frame(&frame, &mut acc, ctx, id_alloc, event_tx, thinking_cb).await? {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
    }

    if !done {
        let trailing_frames = decoder.finish()?;
        for frame in trailing_frames {
            if process_sse_frame(&frame, &mut acc, ctx, id_alloc, event_tx, thinking_cb).await? {
                break;
            }
        }
    }

    acc.keepalive_comments_seen = decoder.keepalive_comments_seen();

    if !acc.seen_any_frame {
        return Err(OpenRouterError::MalformedResponse(
            "OpenRouter SSE stream contained zero data frames".to_owned(),
        ));
    }

    finalize_openrouter_turn(acc, ctx, event_tx, thinking_cb).await
}

/// Parse a complete `OpenRouter` SSE byte payload.
pub async fn parse_openrouter_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    parse_openrouter_sse_chunks(std::iter::once(sse_bytes), ctx, id_alloc, event_tx, None).await
}

/// Parse a complete `OpenRouter` SSE byte payload with an optional live [`ThinkingCallback`].
pub async fn parse_openrouter_stream_with_callback(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    parse_openrouter_sse_chunks(
        std::iter::once(sse_bytes),
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
    )
    .await
}

/// Parse a non-streaming `OpenRouter` JSON response (`application/json`).
pub async fn parse_openrouter_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenRouterError::MalformedResponse(format!(
            "invalid OpenRouter JSON response body: {error}"
        ))
    })?;

    if !payload.is_object() {
        return Err(OpenRouterError::MalformedResponse(
            "expected top-level JSON object for OpenRouter body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = extract_error_fields(payload.get("error"), "OpenRouter API error");
        return Err(OpenRouterError::ProviderError { code, message });
    }

    let mut acc = OpenRouterStreamAccumulator {
        seen_any_frame: true,
        ..OpenRouterStreamAccumulator::default()
    };

    ingest_chunk_object(&payload, &mut acc, ctx, id_alloc, event_tx, thinking_cb).await?;
    finalize_openrouter_turn(acc, ctx, event_tx, thinking_cb).await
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
            extract_error_fields(payload.get("error"), "OpenRouter mid-stream error");
        return Err(OpenRouterError::ProviderError { code, message });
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
    if acc.upstream_provider.is_none() {
        if let Some(provider_name) = payload
            .get("provider")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
        {
            acc.upstream_provider = Some(provider_name.to_owned());
        }
    }

    ensure_acknowledged(acc, ctx, event_tx).await?;

    if let Some(usage_val) = payload.get("usage") {
        if let Some(usage) = parse_token_usage(usage_val) {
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
                    extract_error_fields(choice.get("error"), "OpenRouter choice error");
                return Err(OpenRouterError::ProviderError { code, message });
            }

            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .filter(|reason| !reason.trim().is_empty())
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
                if let Some(usage) = parse_token_usage(usage_val) {
                    acc.usage = Some(usage);
                }
                if let Some(cost) = parse_openrouter_inline_cost(usage_val) {
                    acc.inline_cost_usd = Some(cost);
                }
            }

            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                ingest_delta_or_message(acc, delta, id_alloc, event_tx, thinking_cb).await?;
            }
        }
    }

    Ok(())
}

async fn ingest_delta_or_message(
    acc: &mut OpenRouterStreamAccumulator,
    obj: &Value,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenRouterError> {
    if let Some(refusal) = obj.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            acc.refusal_buf.push_str(refusal);
            acc.had_refusal = true;
        }
    }

    // 1. Explicit `delta.reasoning` or `delta.reasoning_content`.
    let explicit_reasoning = obj
        .get("reasoning")
        .and_then(Value::as_str)
        .filter(|reasoning| !reasoning.is_empty())
        .or_else(|| {
            obj.get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|reasoning| !reasoning.is_empty())
        });

    if let Some(r_delta) = explicit_reasoning {
        emit_thinking_delta(acc, r_delta, event_tx, thinking_cb).await?;
    }

    // 2. OpenRouter `delta.reasoning_details` array (`reasoning.text`, `reasoning.summary`,
    //    `reasoning.encrypted`). Accumulated verbatim for durable replay metadata; emits text
    //    fragments as `ReasoningDelta` only when plain `delta.reasoning` was not already sent on
    //    the same delta (preventing duplication).
    if let Some(details) = obj.get("reasoning_details").and_then(Value::as_array) {
        for detail in details {
            if !detail.is_object() {
                continue;
            }
            accumulate_reasoning_detail(&mut acc.reasoning_details, detail);
            if explicit_reasoning.is_none() {
                let detail_type = detail.get("type").and_then(Value::as_str).unwrap_or("");
                let fragment = match detail_type {
                    "reasoning.text" => detail.get("text").and_then(Value::as_str),
                    "reasoning.summary" => detail.get("summary").and_then(Value::as_str),
                    _ => None,
                };
                if let Some(text) = fragment.filter(|piece| !piece.is_empty()) {
                    emit_thinking_delta(acc, text, event_tx, thinking_cb).await?;
                }
            }
        }
    }

    // 3. `delta.content` routed through `ThinkTagStreamSplitter` for inline `<think>...</think>`.
    if let Some(content_str) = obj.get("content").and_then(Value::as_str) {
        if !content_str.is_empty() {
            let split = acc.think_splitter.push(content_str);
            if !split.thinking_delta.is_empty() {
                emit_thinking_delta(acc, &split.thinking_delta, event_tx, thinking_cb).await?;
            }
            if !split.text_delta.is_empty() {
                acc.text_buf.push_str(&split.text_delta);
                send_event(
                    event_tx,
                    ProviderEvent::TextDelta {
                        delta: split.text_delta,
                    },
                )
                .await?;
            }
        }
    } else if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            let part_type = part.get("type").and_then(Value::as_str).unwrap_or("text");
            match part_type {
                "thinking" | "reasoning" => {
                    if let Some(thinking) = part
                        .get("thinking")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|thinking| !thinking.is_empty())
                    {
                        emit_thinking_delta(acc, thinking, event_tx, thinking_cb).await?;
                    }
                }
                "refusal" => {
                    if let Some(refusal) = part
                        .get("refusal")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|refusal| !refusal.is_empty())
                    {
                        acc.refusal_buf.push_str(refusal);
                        acc.had_refusal = true;
                    }
                }
                _ => {
                    if let Some(part_text) = part.get("text").and_then(Value::as_str) {
                        if !part_text.is_empty() {
                            let split = acc.think_splitter.push(part_text);
                            if !split.thinking_delta.is_empty() {
                                emit_thinking_delta(
                                    acc,
                                    &split.thinking_delta,
                                    event_tx,
                                    thinking_cb,
                                )
                                .await?;
                            }
                            if !split.text_delta.is_empty() {
                                acc.text_buf.push_str(&split.text_delta);
                                send_event(
                                    event_tx,
                                    ProviderEvent::TextDelta {
                                        delta: split.text_delta,
                                    },
                                )
                                .await?;
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Streamed or complete `delta.tool_calls` reassembled by `index`.
    if let Some(tc_arr) = obj.get("tool_calls").and_then(Value::as_array) {
        for (arr_pos, tc_item) in tc_arr.iter().enumerate() {
            let index = match tc_item.get("index").and_then(Value::as_u64) {
                Some(raw_index) => usize::try_from(raw_index).map_err(|error| {
                    OpenRouterError::MalformedResponse(format!(
                        "OpenRouter tool_call index out of range: {error}"
                    ))
                })?,
                None => arr_pos,
            };
            let raw_id = tc_item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let fn_obj = tc_item.get("function");
            let fn_name = fn_obj
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let fn_args_delta = fn_obj
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");

            let logical_id = if let Some(existing) = acc.tool_calls.get_mut(&index) {
                let existing_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let incoming_id = raw_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                match (existing_id, incoming_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        return Err(OpenRouterError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            native_call_id: Some(scrub_error_label(inc)),
                            detail: format!(
                                "streamed tool_calls[{index}] ({}) supplied conflicting native id `{}` (previously `{}`); batch rejected before execution",
                                existing.logical_call_id,
                                scrub_error_label(inc),
                                scrub_error_label(ex)
                            ),
                        });
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                if !fn_name.is_empty() {
                    if existing.tool_name.is_empty() {
                        fn_name.clone_into(&mut existing.tool_name);
                    } else {
                        // Preserve clean streamed name accumulation (including repeated
                        // single-character or token deltas like `"a"` + `"a"` -> `"aa"`),
                        // while only skipping an exact repeat of the full name when the
                        // server re-sent the matching call `id` or arguments have already
                        // started streaming for a multi-char function name.
                        let is_redundant_full_name_repeat = existing.tool_name == fn_name
                            && (incoming_id.is_some()
                                || (fn_name.len() > 1
                                    && (!existing.arguments_buf.is_empty()
                                        || !fn_args_delta.is_empty())));
                        if !is_redundant_full_name_repeat {
                            existing.tool_name.push_str(fn_name);
                        }
                    }
                }
                existing.arguments_buf.push_str(fn_args_delta);
                existing.logical_call_id
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.tool_calls.insert(
                    index,
                    PendingToolCall {
                        logical_call_id,
                        raw_call_id: raw_id,
                        tool_name: fn_name.to_owned(),
                        arguments_buf: fn_args_delta.to_owned(),
                    },
                );
                logical_call_id
            };

            if !fn_args_delta.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id: logical_id,
                        delta_json: fn_args_delta.to_owned(),
                    },
                )
                .await?;
            }
        }
    }

    Ok(())
}

fn accumulate_reasoning_detail(details: &mut Vec<Value>, incoming: &Value) {
    let Some(in_obj) = incoming.as_object() else {
        return;
    };
    let detail_type = in_obj.get("type").and_then(Value::as_str);
    let fragment_field = match detail_type {
        Some("reasoning.text") => Some("text"),
        Some("reasoning.summary") => Some("summary"),
        _ => None,
    };

    if let (Some(frag_key), Some(last_obj)) = (
        fragment_field,
        details.last_mut().and_then(Value::as_object_mut),
    ) {
        let same_type = last_obj.get("type") == in_obj.get("type");
        let same_index = last_obj.get("index") == in_obj.get("index");
        let compatible_id = match (in_obj.get("id"), last_obj.get("id")) {
            (Some(incoming_id), Some(last_id)) if !incoming_id.is_null() && !last_id.is_null() => {
                incoming_id == last_id
            }
            _ => true,
        };
        if same_type && same_index && compatible_id {
            for (key, value) in in_obj {
                if key == frag_key {
                    if let Some(frag) = value.as_str() {
                        let prev = last_obj
                            .get(frag_key)
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        last_obj
                            .insert(frag_key.to_owned(), Value::String(format!("{prev}{frag}")));
                    }
                } else if !value.is_null() || !last_obj.contains_key(key) {
                    last_obj.insert(key.clone(), value.clone());
                }
            }
            return;
        }
    }

    details.push(incoming.clone());
}

async fn emit_thinking_delta(
    acc: &mut OpenRouterStreamAccumulator,
    delta: &str,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenRouterError> {
    if delta.is_empty() {
        return Ok(());
    }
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

async fn finalize_openrouter_turn(
    mut acc: OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
    let flushed = acc.think_splitter.finish();
    if !flushed.thinking_delta.is_empty() {
        emit_thinking_delta(&mut acc, &flushed.thinking_delta, event_tx, thinking_cb).await?;
    }
    if !flushed.text_delta.is_empty() {
        acc.text_buf.push_str(&flushed.text_delta);
        send_event(
            event_tx,
            ProviderEvent::TextDelta {
                delta: flushed.text_delta,
            },
        )
        .await?;
    }

    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // A turn that ended in refusal or `content_filter` is isolated: it proposes no tool
    // calls and returns no content or replay attachments.
    let is_content_filter = acc.finish_reason_raw.as_deref() == Some("content_filter");
    let is_refusal = acc.had_refusal || acc.finish_reason_raw.as_deref() == Some("refusal");

    if is_content_filter || is_refusal {
        let buffered = std::mem::take(&mut acc.refusal_buf);
        let (provider_code, message) = if is_content_filter {
            let msg = if buffered.trim().is_empty() {
                "OpenRouter turn isolated due to content_filter".to_owned()
            } else {
                buffered
            };
            (Some("content_filter".to_owned()), msg)
        } else {
            let msg = if buffered.trim().is_empty() {
                "OpenRouter turn ended with refusal".to_owned()
            } else {
                buffered
            };
            (Some("refusal".to_owned()), msg)
        };
        send_event(
            event_tx,
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            },
        )
        .await?;

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let finish_reason = if is_content_filter {
            ProviderFinishReason::ContentFilter
        } else {
            ProviderFinishReason::Refusal
        };

        let turn = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(turn.clone())).await?;
        return Ok(OpenRouterTurnOutcome {
            turn,
            inline_cost_usd: acc.inline_cost_usd,
            upstream_provider: acc.upstream_provider,
            native_finish_reason: acc.native_finish_reason,
            keepalive_comments_seen: acc.keepalive_comments_seen,
            replay_payload: None,
        });
    }

    // RFC-0001 B4: Validate the entire tool-call batch BEFORE emitting ANY
    // `ToolCallProposed` or `Completed` events.
    validate_tool_call_batch(&acc.tool_calls)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    if !acc.reasoning_buf.is_empty() {
        assistant_content.push(ContentBlock::Reasoning {
            text: acc.reasoning_buf.clone(),
            signature: None,
        });
    }
    if !acc.text_buf.is_empty() {
        assistant_content.push(ContentBlock::Text {
            text: acc.text_buf.clone(),
        });
    }

    let mut tool_calls: Vec<ToolCallSpec> = Vec::with_capacity(acc.tool_calls.len());
    for (_idx, pending) in acc.tool_calls {
        let native_id_str = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "OpenRouter tool_call `{}` ({}) missing native id",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            })?;
        let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
            OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(scrub_error_label(native_id_str)),
                detail: format!("invalid native tool_call id: {error}"),
            }
        })?;

        if pending.tool_name.trim().is_empty() {
            return Err(OpenRouterError::MalformedResponse(format!(
                "OpenRouter tool_call ({}) missing function.name",
                pending.logical_call_id
            )));
        }

        let raw_args = pending.arguments_buf.trim();
        let arguments_json: Value = if raw_args.is_empty() {
            json!({})
        } else {
            serde_json::from_str(raw_args).map_err(|error| {
                OpenRouterError::MalformedResponse(format!(
                    "invalid JSON arguments for tool `{}` ({}): {error}",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ))
            })?
        };

        let spec = ToolCallSpec {
            logical_call_id: pending.logical_call_id,
            provider_call_id: Some(provider_call_id),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: pending.tool_name,
            arguments_json,
        };
        assistant_content.push(ContentBlock::ToolCall(spec.clone()));
        tool_calls.push(spec);
    }

    for spec in &tool_calls {
        send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let (replay_attachments, replay_payload) = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &acc.reasoning_buf,
        acc.upstream_provider.clone(),
        acc.inline_cost_usd,
        acc.native_finish_reason.clone(),
        acc.reasoning_details,
        &tool_calls,
    )?;
    for att in &replay_attachments {
        send_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    let finish_reason =
        determine_finish_reason(!tool_calls.is_empty(), acc.finish_reason_raw.as_deref());

    let turn = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    send_event(event_tx, ProviderEvent::Completed(turn.clone())).await?;

    Ok(OpenRouterTurnOutcome {
        turn,
        inline_cost_usd: acc.inline_cost_usd,
        upstream_provider: acc.upstream_provider,
        native_finish_reason: acc.native_finish_reason,
        keepalive_comments_seen: acc.keepalive_comments_seen,
        replay_payload,
    })
}

fn validate_tool_call_batch(
    tool_calls: &BTreeMap<usize, PendingToolCall>,
) -> Result<(), OpenRouterError> {
    let mut call_ids_order: Vec<String> = Vec::new();
    let mut logical_ids_by_native: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for pending in tool_calls.values() {
        let trimmed_opt = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty());

        let Some(native_id) = trimmed_opt else {
            return Err(OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected fail-closed",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            });
        };

        if let Err(err) = ProviderCallId::new(native_id) {
            return Err(OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(scrub_error_label(native_id)),
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has invalid native id: {err}",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            });
        }

        let entry = logical_ids_by_native
            .entry(native_id.to_owned())
            .or_insert_with(|| {
                call_ids_order.push(native_id.to_owned());
                Vec::new()
            });
        entry.push(pending.logical_call_id);
    }

    for native_id in call_ids_order {
        if let Some(logical_ids) = logical_ids_by_native.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(OpenRouterError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateCallId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(scrub_error_label(&native_id)),
                    detail: format!(
                        "duplicate native tool_call id `{}` across {} host-owned tool calls ({:?}); batch rejected fail-closed",
                        scrub_error_label(&native_id),
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "private helper; each argument is a distinct accumulator field moved or borrowed separately"
)]
fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    upstream_provider: Option<String>,
    inline_cost_usd: Option<f64>,
    native_finish_reason: Option<String>,
    reasoning_details: Vec<Value>,
    tool_calls: &[ToolCallSpec],
) -> Result<(Vec<ReplayAttachment>, Option<OpenRouterReplayPayload>), OpenRouterError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let correlations: Vec<OpenRouterCallCorrelation> = tool_calls
        .iter()
        .map(|tc| OpenRouterCallCorrelation {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: tc.provider_item_id.clone(),
            execution_owner: tc.execution_owner,
            tool_name: tc.tool_name.clone(),
        })
        .collect();

    let has_thinking = !reasoning_text.is_empty() || !reasoning_details.is_empty();
    let thinking_digest = if reasoning_text.is_empty() {
        None
    } else {
        Some(ContentDigest::sha256_of(reasoning_text.as_bytes()))
    };

    let should_emit = !correlations.is_empty()
        || has_thinking
        || response_id.is_some()
        || inline_cost_usd.is_some()
        || upstream_provider.is_some();

    if !should_emit {
        return Ok((Vec::new(), None));
    }

    let payload = OpenRouterReplayPayload {
        response_id: response_id.map(ToOwned::to_owned),
        turn_id: ctx.turn_id,
        covered_entries: ctx.covered_entries.clone(),
        encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
        has_thinking,
        thinking_digest,
        upstream_provider,
        inline_cost_usd,
        native_finish_reason,
        reasoning_details,
        correlations,
    };

    let bytes =
        serde_json::to_vec(&payload).map_err(|error| OpenRouterError::Json(error.to_string()))?;
    let digest = ContentDigest::sha256_of(&bytes);
    let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;

    let scope = format!("turn:{}:openrouter_metadata", ctx.turn_id.as_u64());
    let attachment = ReplayAttachment {
        owner,
        format_version,
        scope,
        covered_entries: ctx.covered_entries.clone(),
        base_projection_digest: ctx.base_projection_digest.clone(),
        compatibility_key: ctx.compatibility_key.clone(),
        payload_ref,
        replay_mode: ReplayMode::CorrelationMetadata,
    };

    Ok((vec![attachment], Some(payload)))
}

/// Map the finish reason of a turn that was neither refused nor content filtered.
fn determine_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    if let Some(fr) = raw_finish_reason {
        match fr {
            "tool_calls" | "function_call" => return ProviderFinishReason::ToolCalls,
            "length" | "max_tokens" => return ProviderFinishReason::Length,
            "cancelled" => return ProviderFinishReason::Cancelled,
            "error" => return ProviderFinishReason::Error,
            _ => {}
        }
    }
    ProviderFinishReason::Stop
}

/// Extract token usage from `OpenRouter`'s `usage` payload (including `cached_tokens`
/// and `completion_tokens_details.reasoning_tokens`).
pub fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let prompt_opt = val
        .get("prompt_tokens")
        .or_else(|| val.get("input_tokens"))
        .and_then(Value::as_u64);
    let completion_opt = val
        .get("completion_tokens")
        .or_else(|| val.get("output_tokens"))
        .and_then(Value::as_u64);
    let total_opt = val.get("total_tokens").and_then(Value::as_u64);

    if prompt_opt.is_none() && completion_opt.is_none() && total_opt.is_none() {
        return None;
    }

    let input_tokens = prompt_opt.unwrap_or(0);
    let output_tokens =
        completion_opt.unwrap_or_else(|| total_opt.unwrap_or(0).saturating_sub(input_tokens));
    let cached_input_tokens = val
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| val.pointer("/input_tokens_details/cached_tokens"))
        .or_else(|| val.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = val
        .pointer("/completion_tokens_details/reasoning_tokens")
        .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    })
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

/// Read `code` and `message` from an upstream error value, scrubbed and size limited.
pub(crate) fn extract_error_fields(
    err_val: Option<&Value>,
    default_msg: &str,
) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    if let Some(text) = val.as_str() {
        return (None, scrub_error_message(text));
    }
    let code = val.get("code").and_then(|raw_code| {
        raw_code
            .as_str()
            .map(scrub_error_label)
            .or_else(|| raw_code.as_i64().map(|n| n.to_string()))
            .or_else(|| raw_code.as_u64().map(|n| n.to_string()))
    });
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), scrub_error_message);
    (code, message)
}

async fn ensure_acknowledged(
    acc: &mut OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), OpenRouterError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), OpenRouterError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| OpenRouterError::StreamReceiverClosed)
}
