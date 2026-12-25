//! `OpenRouter` Chat Completions request encoder with provider routing preferences,
//! fallback models, prompt transforms, reasoning config, attribution headers, and
//! Anthropic `cache_control: { type: "ephemeral" }` breakpoints
//! (RFC-0001 §4.4 Slot 1, R9–R11, B4).

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CacheRetention, CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest,
    ExecutionOwner, LogicalCallId, MessageRole, ModelRequestOptions, ProviderCallId,
    ProviderRequestPlan, ReplayCompatibilityKey, SamplingParams, ServiceTier, ToolCallSpec,
    ToolDescriptor, ToolResultBlock,
};
use oms_provider_support::{
    ReplayPayloadStore, extract_host_call_order, full_history_call_ids, join_instructions,
    media::resolve_and_encode_image_ref, order_tool_results, resolve_request_contributions,
    scrub_error_label, strip_leading_think_tags, turn_local_position,
};
pub use oms_provider_support::{
    encode_tool_outcome,
    media::{
        EncodedImageBlock, ImageEncodeError, ImagePayloadResolver, InMemoryImagePayloadResolver,
    },
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use self::{prefix::PrefixDigest, reasoning_replay::StoredReasoning};
use crate::{
    config::OpenRouterConfig,
    error::{MalformedCorrelationKind, OpenRouterError},
    model_rules::is_anthropic_model,
};

/// Maximum number of stop sequences accepted by `OpenRouter` Chat Completions.
pub const MAX_OPENROUTER_STOP_SEQUENCES: usize = 4;

mod prefix;
mod reasoning_replay;

/// Options controlling `OpenRouter` request encoding.
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    /// Store with the `reasoning_details` of earlier replies.
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    /// Payloads with `reasoning_details` that must not be sent.
    pub refused_reasoning: Option<&'a HashSet<BlobRef>>,
    /// Resolver for multimodal [`ContentBlock::ImageRef`] payloads.
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    /// Additive [`ModelRequestOptions`] (service tier, cache retention, sampling controls).
    pub request_options: Option<&'a ModelRequestOptions>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
            replay_store: None,
            refused_reasoning: None,
            image_resolver: None,
            request_options: None,
        }
    }

    pub const fn with_connection_epoch(mut self, epoch: ConnectionEpoch) -> Self {
        self.expected_connection_epoch = Some(epoch);
        self
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    pub const fn with_refused_reasoning(mut self, refused: &'a HashSet<BlobRef>) -> Self {
        self.refused_reasoning = Some(refused);
        self
    }

    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    pub const fn with_request_options(mut self, options: &'a ModelRequestOptions) -> Self {
        self.request_options = Some(options);
        self
    }
}

/// Output of [`encode_openrouter_request`] / [`encode_openrouter_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedOpenRouterRequest {
    /// Serialized `OpenRouter` `/api/v1/chat/completions` JSON request body.
    pub body: Value,
    /// Non-credential request headers (`content-type`, `accept`, optional `HTTP-Referer`, `X-Title`).
    /// Never includes `Authorization` (credential injection belongs exclusively to the host broker).
    pub headers: BTreeMap<String, String>,
    /// Projection digest covering all canonical messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Effective model slug selected for the request.
    pub effective_model: String,
    /// Whether Anthropic ephemeral `cache_control` breakpoints were injected.
    pub anthropic_cache_control_applied: bool,
    /// Payloads whose `reasoning_details` are in the request.
    pub sent_reasoning: Vec<BlobRef>,
    /// Digest of the encoded tools and messages, without cache breakpoints.
    pub prefix_digest: ContentDigest,
}

/// Resolve the effective `OpenRouter` model slug (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(config: &'a OpenRouterConfig, plan: &'a ProviderRequestPlan) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Map a canonical [`ToolDescriptor`] to an OpenAI/OpenRouter function tool definition.
pub fn encode_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": desc.tool_id,
            "description": desc.description,
            "parameters": desc.input_schema_json,
        }
    })
}

/// Build the non-credential HTTP headers for an `OpenRouter` request (`HTTP-Referer`, `X-Title`, etc.).
///
/// Strictly omits `Authorization` so credentials are injected solely by [`oms_sdk::HttpCredentialBroker`].
pub fn build_openrouter_headers(
    config: &OpenRouterConfig,
    plan: &ProviderRequestPlan,
) -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "accept".to_owned(),
        if config.stream {
            "text/event-stream, application/json".to_owned()
        } else {
            "application/json".to_owned()
        },
    );
    if let Some(referer) = config
        .http_referer
        .as_deref()
        .map(str::trim)
        .filter(|referer| !referer.is_empty())
    {
        headers.insert("HTTP-Referer".to_owned(), referer.to_owned());
    }
    if let Some(title) = config
        .app_title
        .as_deref()
        .map(str::trim)
        .filter(|title| !title.is_empty())
    {
        headers.insert("X-Title".to_owned(), title.to_owned());
    }
    if let Some(ref routing_key) = plan.cache_routing_key {
        headers.insert(
            "x-oms-prompt-cache-key".to_owned(),
            routing_key.as_str().to_owned(),
        );
    }
    headers
}

/// Deterministically compute the projection digest for `covered_entries` under [`OpenRouterConfig`].
pub fn compute_projection_digest(
    config: &OpenRouterConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    oms_provider_support::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(effective_model(config, plan)),
        [
            ("authorization_domain", json!(plan.authorization_domain)),
            ("model", json!(effective_model(config, plan))),
            ("instructions_override", json!(config.instructions_override)),
            ("provider_preferences", json!(config.provider_preferences)),
            ("fallback_models", json!(config.fallback_models)),
            ("transforms", json!(config.transforms)),
            (
                "enable_anthropic_cache_control",
                json!(config.enable_anthropic_cache_control),
            ),
        ],
    )
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenRouter` `/api/v1/chat/completions` request.
pub fn encode_openrouter_request(
    config: &OpenRouterConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedOpenRouterRequest, OpenRouterError> {
    encode_openrouter_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenRouter` `/api/v1/chat/completions` request
/// with explicit encoding options.
pub fn encode_openrouter_request_with_options(
    config: &OpenRouterConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedOpenRouterRequest, OpenRouterError> {
    config.validate()?;
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
    }

    let model = effective_model(config, plan).to_owned();
    let compat_key = config.compatibility_key_for_model(&model);
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // Calls of providers without native IDs get an ID for this request only.
    let call_id_by_logical = full_history_call_ids(&plan.messages)?;

    // Collect embedded injection IDs so frozen contributions are never duplicated.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        None,
    )?;

    let mut wire_messages: Vec<Value> = Vec::new();

    if let Some(instr) = join_instructions(
        config.instructions_override.as_deref(),
        &contributions.system,
    ) {
        wire_messages.push(json!({
            "role": "system",
            "content": instr,
        }));
    }

    // `developer` has the authority of `system` for some models, so memory has the `user` role.
    wire_messages.extend(contributions.prefix.iter().map(|text| user_message(text)));

    let tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
    let mut reasoning = reasoning_replay::find_reasoning_details(
        plan,
        &compat_key,
        options.replay_store,
        options.refused_reasoning,
        PrefixDigest::new(&tools)?,
    )?;
    encode_message_slice(
        &plan.messages,
        &contributions.turn_local,
        config.strip_thinking_history,
        options.image_resolver,
        &mut reasoning,
        &call_id_by_logical,
        &mut wire_messages,
    )?;

    let (prefix_digest, sent_reasoning) = reasoning.finish(&wire_messages)?;

    let cache_retention = options
        .request_options
        .map_or(CacheRetention::Default, |opts| opts.cache_retention);
    let mut anthropic_cache_control_applied = false;
    if let Some(cache_control) = effective_anthropic_cache_control(
        config.enable_anthropic_cache_control,
        cache_retention,
        &model,
    ) {
        anthropic_cache_control_applied =
            apply_anthropic_cache_control(&mut wire_messages, &cache_control);
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.clone()));

    let fallbacks: Vec<Value> = config
        .fallback_models
        .iter()
        .map(|fallback| fallback.trim())
        .filter(|fallback| !fallback.is_empty())
        .map(|fallback| Value::String(fallback.to_owned()))
        .collect();
    if !fallbacks.is_empty() {
        body.insert("models".to_owned(), Value::Array(fallbacks));
    }

    body.insert("messages".to_owned(), Value::Array(wire_messages));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if config.include_usage {
        body.insert("usage".to_owned(), json!({ "include": true }));
        if config.stream {
            body.insert(
                "stream_options".to_owned(),
                json!({ "include_usage": true }),
            );
        }
    }

    let sampling = options
        .request_options
        .and_then(|opts| opts.sampling.as_ref());

    if let Some(max_tokens) = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_output_tokens)
    {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(sampling) = sampling {
        if let Some(temperature) = sampling.temperature() {
            body.insert("temperature".to_owned(), json!(temperature));
        }
        if let Some(top_p) = sampling.top_p() {
            body.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(top_k) = sampling.top_k() {
            body.insert("top_k".to_owned(), json!(top_k));
        }
        let stop_sequences = sampling.stop_sequences();
        if stop_sequences.len() > MAX_OPENROUTER_STOP_SEQUENCES {
            return Err(OpenRouterError::TooManyStopSequences {
                provided: stop_sequences.len(),
                max: MAX_OPENROUTER_STOP_SEQUENCES,
            });
        }
        if !stop_sequences.is_empty() {
            body.insert("stop".to_owned(), json!(stop_sequences));
        }
    }

    if let Some(service_tier) = options
        .request_options
        .and_then(|opts| encode_service_tier(opts.service_tier))
    {
        body.insert(
            "service_tier".to_owned(),
            Value::String(service_tier.to_owned()),
        );
    }

    if let Some(ref prefs) = config.provider_preferences {
        if !prefs.is_empty() {
            let prefs_val = serde_json::to_value(prefs)
                .map_err(|error| OpenRouterError::Json(error.to_string()))?;
            body.insert("provider".to_owned(), prefs_val);
        }
    }

    let transforms: Vec<Value> = config
        .transforms
        .iter()
        .map(|transform| transform.trim())
        .filter(|transform| !transform.is_empty())
        .map(|transform| Value::String(transform.to_owned()))
        .collect();
    if !transforms.is_empty() {
        body.insert("transforms".to_owned(), Value::Array(transforms));
    }

    encode_openrouter_reasoning_field(config, &mut body);

    if !tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(tools));
    }

    let headers = build_openrouter_headers(config, plan);

    Ok(EncodedOpenRouterRequest {
        body: Value::Object(body),
        headers,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        effective_model: model,
        anthropic_cache_control_applied,
        sent_reasoning,
        prefix_digest,
    })
}

fn encode_openrouter_reasoning_field(config: &OpenRouterConfig, body: &mut Map<String, Value>) {
    let effort = config
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());

    if effort.is_none() && config.reasoning_exclude.is_none() {
        return;
    }

    let mut reasoning_obj = Map::new();
    if let Some(eff) = effort {
        let lower = eff.to_ascii_lowercase();
        if matches!(lower.as_str(), "none" | "off" | "disabled") {
            reasoning_obj.insert("enabled".to_owned(), Value::Bool(false));
        } else {
            reasoning_obj.insert("effort".to_owned(), Value::String(lower));
        }
    }
    if let Some(exclude) = config.reasoning_exclude {
        reasoning_obj.insert("exclude".to_owned(), Value::Bool(exclude));
    }

    if !reasoning_obj.is_empty() {
        body.insert("reasoning".to_owned(), Value::Object(reasoning_obj));
    }
}

const fn encode_service_tier(service_tier: ServiceTier) -> Option<&'static str> {
    match service_tier {
        ServiceTier::Default => None,
        ServiceTier::Fast => Some("priority"),
        ServiceTier::UltraFast => Some("ultrafast"),
        ServiceTier::Slow => Some("flex"),
    }
}

fn effective_anthropic_cache_control(
    config_enabled: bool,
    retention: CacheRetention,
    model: &str,
) -> Option<Value> {
    if !is_anthropic_model(model) {
        return None;
    }
    match retention {
        CacheRetention::Default => config_enabled.then(|| json!({ "type": "ephemeral" })),
        CacheRetention::Ephemeral => Some(json!({ "type": "ephemeral" })),
        CacheRetention::Persistent => Some(json!({ "type": "ephemeral", "ttl": "1h" })),
    }
}

/// Inject `OpenRouter` Anthropic prompt-caching breakpoints (`cache_control`) onto the system
/// prefix message (if present) and onto the last non-empty text message
/// (faithful to upstream `maybeAddAnthropicCacheControl` in `openai-completions.ts`).
fn apply_anthropic_cache_control(messages: &mut [Value], cache_control: &Value) -> bool {
    let mut applied = false;
    let mut marked_system_idx: Option<usize> = None;

    // 1. Cache the leading system/developer prompt block if non-empty.
    for (idx, msg) in messages.iter_mut().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            if attach_cache_control_to_message(msg, cache_control) {
                applied = true;
                marked_system_idx = Some(idx);
                break;
            }
        } else {
            break;
        }
    }

    // 2. Cache the last non-empty text message so the cached prefix advances each turn
    //    (including tool results during multi-turn tool loops).
    for (idx, msg) in messages.iter_mut().enumerate().rev() {
        if marked_system_idx == Some(idx) {
            continue;
        }
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if !matches!(role, "user" | "assistant" | "developer" | "tool") {
            continue;
        }
        if attach_cache_control_to_message(msg, cache_control) {
            applied = true;
            break;
        }
    }

    applied
}

fn attach_cache_control_to_message(msg: &mut Value, cache_control: &Value) -> bool {
    let Some(obj) = msg.as_object_mut() else {
        return false;
    };
    let Some(content) = obj.get_mut("content") else {
        return false;
    };

    match content {
        Value::String(current) => {
            if current.trim().is_empty() {
                return false;
            }
            let text = current.clone();
            *content = json!([{
                "type": "text",
                "text": text,
                "cache_control": cache_control.clone(),
            }]);
            true
        }
        Value::Array(parts) => {
            for part in parts.iter_mut().rev() {
                if let Some(part_obj) = part.as_object_mut() {
                    let is_text = part_obj
                        .get("type")
                        .and_then(Value::as_str)
                        .is_none_or(|kind| kind == "text");
                    let has_non_empty_text = part_obj
                        .get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty());
                    if is_text && has_non_empty_text {
                        part_obj.insert("cache_control".to_owned(), cache_control.clone());
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn user_message(text: &str) -> Value {
    json!({
        "role": "user",
        "content": text,
    })
}

enum EncodedMessagePart {
    Text(String),
    Image(Value),
}

/// Encode the history, with the `turn_local` contributions next to the last user message.
fn encode_message_slice(
    messages: &[CanonicalMessage],
    turn_local: &[String],
    strip_thinking_history: bool,
    image_resolver: Option<&dyn ImagePayloadResolver>,
    reasoning: &mut StoredReasoning,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenRouterError> {
    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut idx = 0;
    let turn_local_index = turn_local_position(messages);
    let mut turn_local = turn_local.iter().map(|text| user_message(text));

    while let Some(msg) = messages.get(idx) {
        if idx == turn_local_index {
            out_messages.extend(&mut turn_local);
        }
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::User {
                    "user"
                } else {
                    "system"
                };

                let mut parts: Vec<EncodedMessagePart> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            parts.push(EncodedMessagePart::Text(text.clone()));
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            if let Some(resolver) = image_resolver {
                                match resolve_and_encode_image_ref(
                                    blob_ref, media_type, resolver, None,
                                ) {
                                    Ok(encoded_image) => {
                                        parts.push(EncodedMessagePart::Image(
                                            encoded_image.to_openai_chat_image_url_block(),
                                        ));
                                    }
                                    Err(
                                        ImageEncodeError::UnsupportedMediaType { .. }
                                        | ImageEncodeError::EmptyPayload { .. }
                                        | ImageEncodeError::PayloadTooLarge { .. }
                                        | ImageEncodeError::MissingPayload { .. },
                                    ) => {
                                        parts.push(EncodedMessagePart::Text(format!(
                                            "[image_ref: {media_type} {blob_ref}]"
                                        )));
                                    }
                                    Err(
                                        err @ (ImageEncodeError::NotContentAddressed { .. }
                                        | ImageEncodeError::DigestMismatch(_)),
                                    ) => return Err(OpenRouterError::ImageEncode(err)),
                                }
                            } else {
                                parts.push(EncodedMessagePart::Text(format!(
                                    "[image_ref: {media_type} {blob_ref}]"
                                )));
                            }
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            parts.push(EncodedMessagePart::Text(format!(
                                "[artifact: {display_label} ({media_type})]"
                            )));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            parts.push(EncodedMessagePart::Text(format!("[redacted: {reason}]")));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !parts.is_empty() || inline_tool_results.is_empty() {
                    let plain_text_segments: Option<Vec<&str>> = parts
                        .iter()
                        .map(|part| match part {
                            EncodedMessagePart::Text(text) => Some(text.as_str()),
                            EncodedMessagePart::Image(_) => None,
                        })
                        .collect();
                    let content = if let Some(segments) = plain_text_segments {
                        Value::String(segments.join("\n"))
                    } else {
                        let wire_parts: Vec<Value> = parts
                            .into_iter()
                            .map(|part| match part {
                                EncodedMessagePart::Text(text) => json!({
                                    "type": "text",
                                    "text": text,
                                }),
                                EncodedMessagePart::Image(image_block) => image_block,
                            })
                            .collect();
                        Value::Array(wire_parts)
                    };
                    out_messages.push(json!({
                        "role": role_str,
                        "content": content,
                    }));
                }

                if !inline_tool_results.is_empty() {
                    emit_ordered_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_messages,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_segments: Vec<String> = Vec::new();
                let mut reasoning_segments: Vec<String> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            let cleaned = if strip_thinking_history {
                                strip_leading_think_tags(text)
                            } else {
                                text.clone()
                            };
                            if !cleaned.is_empty() {
                                text_segments.push(cleaned);
                            }
                        }
                        ContentBlock::Reasoning { text, signature } => {
                            // Never downgrade encrypted/signed reasoning payloads to plain text.
                            if !strip_thinking_history && signature.is_none() && !text.is_empty() {
                                reasoning_segments.push(text.clone());
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                    }
                }

                let mut encoded_tool_calls: Vec<Value> = Vec::with_capacity(function_calls.len());
                for spec in function_calls {
                    let native_call_id = call_id_by_logical
                        .get(&spec.logical_call_id)
                        .or(spec.provider_call_id.as_ref())
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| OpenRouterError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                scrub_error_label(&spec.tool_name), spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| OpenRouterError::Json(error.to_string()))?;

                    encoded_tool_calls.push(json!({
                        "id": native_call_id,
                        "type": "function",
                        "function": {
                            "name": spec.tool_name,
                            "arguments": arguments_str,
                        }
                    }));
                }

                let joined_text = text_segments.join("\n");
                if !joined_text.is_empty()
                    || !encoded_tool_calls.is_empty()
                    || !reasoning_segments.is_empty()
                {
                    // Upstream APIs reject reasoning without the output that followed it.
                    let has_output = !joined_text.is_empty() || !encoded_tool_calls.is_empty();
                    let details = if has_output {
                        reasoning.take(idx, out_messages)?
                    } else {
                        None
                    };
                    let mut asst_obj = Map::new();
                    asst_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                    if joined_text.is_empty() && !encoded_tool_calls.is_empty() {
                        asst_obj.insert("content".to_owned(), Value::Null);
                    } else {
                        asst_obj.insert("content".to_owned(), Value::String(joined_text));
                    }
                    // The details hold the same reasoning, with its signatures.
                    if let Some(details) = details {
                        asst_obj.insert("reasoning_details".to_owned(), Value::Array(details));
                    } else if !reasoning_segments.is_empty() {
                        asst_obj.insert(
                            "reasoning".to_owned(),
                            Value::String(reasoning_segments.join("\n")),
                        );
                    }
                    if !encoded_tool_calls.is_empty() {
                        asst_obj.insert("tool_calls".to_owned(), Value::Array(encoded_tool_calls));
                    }
                    out_messages.push(Value::Object(asst_obj));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_messages,
                )?;
                expected_call_order.clear();
            }
        }
    }
    // Without a user message they come last.
    out_messages.extend(turn_local);

    Ok(())
}

fn emit_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenRouterError> {
    let ordered = order_tool_results(results, call_id_by_logical, expected_call_order).map_err(
        |missing| {
            let result = missing.result;
            OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "cannot encode tool message for `{}` ({}) without native ProviderCallId",
                    scrub_error_label(&result.tool_name),
                    result.logical_call_id
                ),
            }
        },
    )?;
    for (native_id, result) in ordered {
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": encode_tool_outcome(&result.outcome),
        }));
    }
    Ok(())
}
