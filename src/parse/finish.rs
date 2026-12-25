//! End of a turn: refusal isolation, B4 validation, tool calls and replay metadata.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, ModuleId, PROVIDER_ATTACHMENT_VERSION,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderTurnResult, ReplayAttachment,
    ReplayMode, TokenUsage, ToolCallSpec,
};
use oms_provider_support::{
    ReplayPayloadStore, ThinkingCallback,
    call_correlation::{NativeCall, NativeCallIdFault, check_native_call_ids},
    scrub_error_label, store_verified_payload,
};
use serde::de::IgnoredAny;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    OpenRouterCallCorrelation, OpenRouterReplayPayload, OpenRouterTurnOutcome, ParseContext,
    stream::{
        BodyParseError, OpenRouterStreamAccumulator, PendingToolCall, ReplyEnd, StreamEmitState,
        emit_text_delta, emit_thinking_delta, ensure_acknowledged, send_event,
    },
};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{MalformedCorrelationKind, OpenRouterError},
    model_rules::{accepts_reasoning_of, model_capabilities, model_family},
};

/// Finalized turn whose terminal events have not yet been sent downstream so benign empty
/// completions can be discarded and retried without duplicating terminal events (`R9`, `R13`).
pub(crate) struct PendingTurnOutcome {
    pub(crate) outcome: OpenRouterTurnOutcome,
    pub(crate) emit_state: StreamEmitState,
    pub(crate) has_usage: bool,
    pending_events: Vec<ProviderEvent>,
}

impl PendingTurnOutcome {
    /// Fold token usage and inline USD cost from earlier discarded benign empty replies into this
    /// final outcome and its buffered terminal events before committing downstream.
    pub(crate) fn add_discarded_accounting(
        &mut self,
        discarded_usage: TokenUsage,
        had_discarded_usage: bool,
        discarded_cost_usd: Option<f64>,
    ) {
        if had_discarded_usage {
            let usage = &mut self.outcome.turn.usage;
            usage.input_tokens = usage
                .input_tokens
                .saturating_add(discarded_usage.input_tokens);
            usage.output_tokens = usage
                .output_tokens
                .saturating_add(discarded_usage.output_tokens);
            usage.cached_input_tokens = usage
                .cached_input_tokens
                .saturating_add(discarded_usage.cached_input_tokens);
            usage.reasoning_tokens = usage
                .reasoning_tokens
                .saturating_add(discarded_usage.reasoning_tokens);
            self.has_usage = true;

            let updated_usage = self.outcome.turn.usage;
            let mut updated_usage_event = false;
            for event in &mut self.pending_events {
                match event {
                    ProviderEvent::UsageUpdate(existing) => {
                        *existing = updated_usage;
                        updated_usage_event = true;
                    }
                    ProviderEvent::Completed(turn) => {
                        turn.usage = updated_usage;
                    }
                    _ => {}
                }
            }
            if !updated_usage_event {
                let insert_pos = self
                    .pending_events
                    .iter()
                    .position(|event| matches!(event, ProviderEvent::Completed(_)))
                    .unwrap_or(self.pending_events.len());
                self.pending_events
                    .insert(insert_pos, ProviderEvent::UsageUpdate(updated_usage));
            }
        }

        if let Some(extra_cost) = discarded_cost_usd.filter(|cost| cost.is_finite()) {
            self.outcome.inline_cost_usd = Some(match self.outcome.inline_cost_usd {
                Some(existing) if existing.is_finite() => existing + extra_cost,
                _ => extra_cost,
            });
        }
    }

    /// Emit all buffered terminal events downstream in canonical order and return the outcome.
    pub(crate) async fn commit(
        self,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<OpenRouterTurnOutcome, OpenRouterError> {
        for event in self.pending_events {
            send_event(event_tx, event).await?;
        }
        Ok(self.outcome)
    }
}

pub(super) async fn finalize_openrouter_turn_uncommitted(
    mut acc: OpenRouterStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<PendingTurnOutcome, BodyParseError> {
    let flushed = acc.think_splitter.finish();
    if !flushed.thinking_delta.is_empty() {
        if let Err(error) = emit_thinking_delta(
            &mut acc,
            ctx,
            &flushed.thinking_delta,
            event_tx,
            thinking_cb,
        )
        .await
        {
            return Err(BodyParseError {
                error,
                emit_state: acc.emit_state,
            });
        }
    }
    if !flushed.text_delta.is_empty() {
        if let Err(error) = emit_text_delta(&mut acc, ctx, flushed.text_delta, event_tx).await {
            return Err(BodyParseError {
                error,
                emit_state: acc.emit_state,
            });
        }
    }

    if let Err(error) = ensure_acknowledged(&mut acc, ctx, event_tx).await {
        return Err(BodyParseError {
            error,
            emit_state: acc.emit_state,
        });
    }

    let emit_state = acc.emit_state;
    let mut pending_events: Vec<ProviderEvent> = Vec::new();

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
        pending_events.push(ProviderEvent::RefusalDiagnostic {
            message,
            provider_code,
        });

        if has_usage {
            pending_events.push(ProviderEvent::UsageUpdate(usage));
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
        pending_events.push(ProviderEvent::Completed(turn.clone()));
        return Ok(PendingTurnOutcome {
            outcome: OpenRouterTurnOutcome {
                turn,
                inline_cost_usd: acc.inline_cost_usd,
                upstream_provider: acc.upstream_provider,
                native_finish_reason: acc.native_finish_reason,
                keepalive_comments_seen: acc.keepalive_comments_seen,
                replay_payload: None,
            },
            emit_state,
            has_usage,
            pending_events,
        });
    }

    // An errored, cancelled, or unrecognized termination never proposes or executes tool calls.
    if let Some(finish_reason) = aborted_finish_reason(acc.finish_reason_raw.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        if !acc.reasoning_buf.is_empty() {
            assistant_content.push(ContentBlock::Reasoning {
                text: acc.reasoning_buf,
                signature: None,
            });
        }
        if !acc.text_buf.is_empty() {
            assistant_content.push(ContentBlock::Text { text: acc.text_buf });
        }

        if has_usage {
            pending_events.push(ProviderEvent::UsageUpdate(usage));
        }

        let turn = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        pending_events.push(ProviderEvent::Completed(turn.clone()));
        return Ok(PendingTurnOutcome {
            outcome: OpenRouterTurnOutcome {
                turn,
                inline_cost_usd: acc.inline_cost_usd,
                upstream_provider: acc.upstream_provider,
                native_finish_reason: acc.native_finish_reason,
                keepalive_comments_seen: acc.keepalive_comments_seen,
                replay_payload: None,
            },
            emit_state,
            has_usage,
            pending_events,
        });
    }

    // RFC-0001 B4: Validate the entire tool-call batch BEFORE emitting ANY
    // `ToolCallProposed` or `Completed` events.
    if let Err(error) = validate_tool_call_batch(&acc.tool_calls) {
        return Err(BodyParseError { error, emit_state });
    }
    if let Err(error) = reject_cut_off_call(&acc) {
        return Err(BodyParseError { error, emit_state });
    }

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
            .ok_or_else(|| BodyParseError {
                error: OpenRouterError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                    logical_call_ids: vec![pending.logical_call_id],
                    native_call_id: None,
                    detail: format!(
                        "OpenRouter tool_call `{}` ({}) missing native id",
                        scrub_error_label(&pending.tool_name),
                        pending.logical_call_id
                    ),
                },
                emit_state,
            })?;
        let provider_call_id =
            ProviderCallId::new(native_id_str).map_err(|error| BodyParseError {
                error: OpenRouterError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                    logical_call_ids: vec![pending.logical_call_id],
                    native_call_id: Some(scrub_error_label(native_id_str)),
                    detail: format!("invalid native tool_call id: {error}"),
                },
                emit_state,
            })?;

        if pending.tool_name.trim().is_empty() {
            return Err(BodyParseError {
                error: OpenRouterError::MalformedResponse(format!(
                    "OpenRouter tool_call ({}) missing function.name",
                    pending.logical_call_id
                )),
                emit_state,
            });
        }

        let raw_args = pending.arguments_buf.trim();
        let arguments_json: Value = if raw_args.is_empty() {
            json!({})
        } else {
            serde_json::from_str(raw_args).map_err(|error| BodyParseError {
                error: OpenRouterError::MalformedResponse(format!(
                    "invalid JSON arguments for tool `{}` ({}): {error}",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                )),
                emit_state,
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
        pending_events.push(ProviderEvent::ToolCallProposed(spec.clone()));
    }

    if has_usage {
        pending_events.push(ProviderEvent::UsageUpdate(usage));
    }

    let (replay_attachments, replay_payload) = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &acc.reasoning_buf,
        acc.upstream_provider.clone(),
        acc.inline_cost_usd,
        acc.native_finish_reason.clone(),
        acc.reasoning_details,
        acc.response_model.as_deref(),
        &tool_calls,
        replay_store,
    )
    .map_err(|error| BodyParseError { error, emit_state })?;
    for att in &replay_attachments {
        pending_events.push(ProviderEvent::ReplayAttachmentProduced(att.clone()));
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

    pending_events.push(ProviderEvent::Completed(turn.clone()));

    Ok(PendingTurnOutcome {
        outcome: OpenRouterTurnOutcome {
            turn,
            inline_cost_usd: acc.inline_cost_usd,
            upstream_provider: acc.upstream_provider,
            native_finish_reason: acc.native_finish_reason,
            keepalive_comments_seen: acc.keepalive_comments_seen,
            replay_payload,
        },
        emit_state,
        has_usage,
        pending_events,
    })
}

/// Refuse a reply that ended inside the arguments of a call, so that the call never runs with a
/// part of them.
///
/// Arguments are a JSON object, so a part of them is empty or not valid JSON.
fn reject_cut_off_call(acc: &OpenRouterStreamAccumulator) -> Result<(), OpenRouterError> {
    // The token limit can only cut off the last call. Without a finish reason, any call can lack
    // its arguments.
    let unconfirmed_calls = if acc.reply_end == ReplyEnd::OnlyDoneMarker {
        acc.tool_calls.len()
    } else {
        usize::from(matches!(
            acc.finish_reason_raw.as_deref(),
            Some("length" | "max_tokens")
        ))
    };
    for call in acc.tool_calls.values().rev().take(unconfirmed_calls) {
        if serde_json::from_str::<IgnoredAny>(&call.arguments_buf).is_err() {
            return Err(OpenRouterError::MalformedResponse(format!(
                "the reply ended inside the arguments of tool call `{}`, so no call was run",
                scrub_error_label(&call.tool_name)
            )));
        }
    }
    Ok(())
}

/// RFC-0001 B4: each host-owned call of the batch needs a valid native `id` of its own.
fn validate_tool_call_batch(
    tool_calls: &BTreeMap<usize, PendingToolCall>,
) -> Result<(), OpenRouterError> {
    check_native_call_ids(tool_calls.values().map(|pending| NativeCall {
        logical_call_id: pending.logical_call_id,
        native_call_id: pending.raw_call_id.as_deref(),
        tool_name: &pending.tool_name,
    }))
    .map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => OpenRouterError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: None,
            detail: format!(
                "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected fail-closed",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Invalid {
            call,
            native_call_id,
            error,
        } => OpenRouterError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: Some(scrub_error_label(native_call_id)),
            detail: format!(
                "host-owned tool_call `{}` assigned {} has invalid native id: {error}",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Duplicate {
            native_call_id,
            logical_call_ids,
        } => {
            let native_call_id = scrub_error_label(native_call_id);
            let detail = format!(
                "duplicate native tool_call id `{native_call_id}` across {} host-owned tool calls ({logical_call_ids:?}); batch rejected fail-closed",
                logical_call_ids.len()
            );
            OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::DuplicateCallId,
                logical_call_ids,
                native_call_id: Some(native_call_id),
                detail,
            }
        }
    })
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
    response_model: Option<&str>,
    tool_calls: &[ToolCallSpec],
    replay_store: Option<&dyn ReplayPayloadStore>,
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

    // After a fallback to another model, the reasoning state is kept as metadata and not replayed.
    let can_be_replayed =
        response_model.is_none_or(|model| accepts_reasoning_of(&ctx.requested_model, model));
    let replay_mode = if !reasoning_details.is_empty() && can_be_replayed {
        ReplayMode::SignedBlock
    } else {
        ReplayMode::CorrelationMetadata
    };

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
        response_family: response_model.map(model_family),
        prefix_digest: model_capabilities(response_model.unwrap_or(&ctx.requested_model))
            .reasoning_needs_same_prefix
            .then(|| ctx.prefix_digest.clone()),
        correlations,
    };

    let bytes =
        serde_json::to_vec(&payload).map_err(|error| OpenRouterError::Json(error.to_string()))?;
    let payload_ref = store_verified_payload(replay_store, bytes)?;

    let scope = format!("turn:{}:openrouter_metadata", ctx.turn_id.as_u64());
    let attachment = ReplayAttachment {
        owner,
        format_version,
        scope,
        covered_entries: ctx.covered_entries.clone(),
        base_projection_digest: ctx.base_projection_digest.clone(),
        compatibility_key: ctx.compatibility_key.clone(),
        payload_ref,
        replay_mode,
    };

    Ok((vec![attachment], Some(payload)))
}

/// Non-normal termination reasons that must never propose or execute tool calls.
fn aborted_finish_reason(raw_finish_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match raw_finish_reason? {
        "stop" | "tool_calls" | "function_call" | "length" | "max_tokens" | "content_filter"
        | "refusal" => None,
        "cancelled" => Some(ProviderFinishReason::Cancelled),
        _ => Some(ProviderFinishReason::Error),
    }
}

/// Map the finish reason of a turn that was neither refused nor content filtered.
fn determine_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if let Some(aborted) = aborted_finish_reason(raw_finish_reason) {
        return aborted;
    }
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match raw_finish_reason {
        Some("tool_calls" | "function_call") => ProviderFinishReason::ToolCalls,
        Some("length" | "max_tokens") => ProviderFinishReason::Length,
        Some("stop") | None => ProviderFinishReason::Stop,
        Some(_) => ProviderFinishReason::Error,
    }
}
