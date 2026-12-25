//! Content, reasoning, refusal and tool call parts of a `delta` or `message` object.

use oms_contracts::ProviderEvent;
use oms_provider_support::{ThinkingCallback, scrub_error_label};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use super::stream::{
    OpenRouterStreamAccumulator, PendingToolCall, emit_thinking_delta, send_event,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{MalformedCorrelationKind, OpenRouterError},
};

pub(super) async fn ingest_delta_or_message(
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
            merge_reasoning_fragment(last_obj, in_obj, frag_key);
            return;
        }
    }

    details.push(incoming.clone());
}

/// Append the fragment in `incoming` to `entry`, and take over its other fields.
fn merge_reasoning_fragment(
    entry: &mut Map<String, Value>,
    incoming: &Map<String, Value>,
    fragment_field: &str,
) {
    for (key, value) in incoming {
        if key != fragment_field {
            if (!value.is_null() && entry.get(key) != Some(value)) || !entry.contains_key(key) {
                entry.insert(key.clone(), value.clone());
            }
            continue;
        }

        let Some(fragment) = value.as_str() else {
            continue;
        };

        if let Some(Value::String(existing)) = entry.get_mut(fragment_field) {
            existing.push_str(fragment);
        } else {
            entry.insert(
                fragment_field.to_owned(),
                Value::String(fragment.to_owned()),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::accumulate_reasoning_detail;

    #[test]
    fn reasoning_detail_fragments_append_in_place_without_per_chunk_reallocation() {
        const CHUNKS: usize = 2_000;
        const FRAGMENT: &str = "aaaaaaaaaa";

        for (detail_type, field) in [("reasoning.text", "text"), ("reasoning.summary", "summary")] {
            let chunk = json!({
                "type": detail_type,
                "index": 0,
                field: FRAGMENT,
            });
            let mut details = Vec::new();
            let mut prev_addr: Option<usize> = None;
            let mut reallocations = 0usize;

            for _ in 0..CHUNKS {
                accumulate_reasoning_detail(&mut details, &chunk);
                let current_addr = details
                    .last()
                    .and_then(|entry| entry.get(field))
                    .and_then(Value::as_str)
                    .expect("accumulated fragment string")
                    .as_ptr()
                    .addr();
                if let Some(prev) = prev_addr {
                    if current_addr != prev {
                        reallocations += 1;
                    }
                }
                prev_addr = Some(current_addr);
            }

            assert_eq!(details.len(), 1);
            assert_eq!(
                details[0].get(field).and_then(Value::as_str),
                Some(FRAGMENT.repeat(CHUNKS).as_str())
            );
            assert!(
                reallocations <= 64,
                "expected amortized O(log N) buffer reallocations for {detail_type}, got {reallocations} across {CHUNKS} chunks"
            );
        }
    }

    #[test]
    fn reasoning_detail_fragments_handle_missing_null_and_distinct_entries() {
        let mut details = Vec::new();

        // Missing initial fragment field followed by streamed text and a signature-only delta.
        accumulate_reasoning_detail(&mut details, &json!({"type": "reasoning.text", "index": 0}));
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.text", "index": 0, "text": "hello"}),
        );
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.text", "index": 0, "text": " world"}),
        );
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.text", "index": 0, "text": null, "signature": "sig-1"}),
        );

        // Initial null fragment field replaced on first string delta, then appended in place.
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.summary", "index": 1, "id": "rs-1", "summary": null}),
        );
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.summary", "index": 1, "id": "rs-1", "summary": "part-a"}),
        );
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.summary", "index": 1, "id": "rs-1", "summary": "-part-b"}),
        );

        // Conflicting non-null id starts a distinct entry even at the same type and index.
        accumulate_reasoning_detail(
            &mut details,
            &json!({"type": "reasoning.summary", "index": 1, "id": "rs-2", "summary": "other"}),
        );

        assert_eq!(
            details,
            vec![
                json!({
                    "type": "reasoning.text",
                    "index": 0,
                    "text": "hello world",
                    "signature": "sig-1",
                }),
                json!({
                    "type": "reasoning.summary",
                    "index": 1,
                    "id": "rs-1",
                    "summary": "part-a-part-b",
                }),
                json!({
                    "type": "reasoning.summary",
                    "index": 1,
                    "id": "rs-2",
                    "summary": "other",
                }),
            ]
        );
    }
}
