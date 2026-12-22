//! `OpenRouter` Chat Completions request encoder with provider routing preferences,
//! fallback models, prompt transforms, reasoning config, attribution headers, and
//! Anthropic `cache_control: { type: "ephemeral" }` breakpoints
//! (RFC-0001 §4.4 Slot 1, R9–R11, B4).

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest, ExecutionOwner,
    InjectionReceipt, LogicalCallId, MessageRole, PromptRegion, ProviderCallId,
    ProviderRequestPlan, ReplayCompatibilityKey, ToolCallSpec, ToolDescriptor, ToolOutcome,
    ToolResultBlock,
};
use serde_json::{Map, Value, json};

use crate::{
    config::OpenRouterConfig,
    error::{MalformedCorrelationKind, OpenRouterError},
    parse::strip_leading_think_tags,
};

/// Optional resolver for frozen [`InjectionReceipt`] payload bytes not already inlined
/// inside [`ProviderRequestPlan::messages`].
pub trait ContributionResolver: Send + Sync {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String>;
}

/// Simple in-memory [`ContributionResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryContributionResolver {
    blobs: BTreeMap<BlobRef, String>,
}

impl InMemoryContributionResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, rendered_text: impl Into<String>) {
        self.blobs.insert(blob_ref, rendered_text.into());
    }
}

impl ContributionResolver for InMemoryContributionResolver {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        self.blobs.get(&receipt.rendered_content_ref).cloned()
    }
}

/// Options controlling `OpenRouter` request encoding.
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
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

/// Returns `true` when `model` routes to an Anthropic Claude model through `OpenRouter`
/// (e.g. `anthropic/claude-3.5-sonnet`, `anthropic/claude-opus-4:beta`, `claude-3-7-sonnet`).
pub fn is_anthropic_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("anthropic/") || lower.starts_with("claude-")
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
    let compat_key = config.compatibility_key();
    let model = effective_model(config, plan);

    let msg_by_id: HashMap<u64, &CanonicalMessage> = plan
        .messages
        .iter()
        .map(|msg| (msg.entry_id, msg))
        .collect();

    let covered_msgs: Vec<Value> = covered_entries
        .iter()
        .filter_map(|id| msg_by_id.get(id))
        .map(|msg| {
            let receipt_fingerprints: Vec<Value> = msg
                .injection_receipts
                .iter()
                .map(receipt_immutable_fingerprint)
                .collect();
            json!({
                "entry_id": msg.entry_id,
                "parent_entry_id": msg.parent_entry_id,
                "role": msg.role,
                "content": msg.content,
                "receipts": receipt_fingerprints,
            })
        })
        .collect();

    let tools_fingerprint: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "tool_id": tool.tool_id,
                "description": tool.description,
                "input_schema_json": tool.input_schema_json,
            })
        })
        .collect();

    let mut prefix_receipts: Vec<&InjectionReceipt> = plan
        .rendered_contributions
        .iter()
        .filter(|receipt| {
            matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::ToolDefs
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            )
        })
        .collect();
    prefix_receipts.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });
    let receipts_fingerprint: Vec<Value> = prefix_receipts
        .into_iter()
        .map(receipt_immutable_fingerprint)
        .collect();

    let canonical_payload = json!({
        "compatibility_key": compat_key,
        "authorization_domain": plan.authorization_domain,
        "model": model,
        "instructions_override": config.instructions_override,
        "provider_preferences": config.provider_preferences,
        "fallback_models": config.fallback_models,
        "transforms": config.transforms,
        "enable_anthropic_cache_control": config.enable_anthropic_cache_control,
        "tools": tools_fingerprint,
        "prefix_contributions": receipts_fingerprint,
        "messages": covered_msgs,
    });

    let bytes = serde_json::to_vec(&canonical_payload).unwrap_or_default();
    ContentDigest::sha256_of(&bytes)
}

fn receipt_immutable_fingerprint(receipt: &InjectionReceipt) -> Value {
    json!({
        "injection_id": receipt.injection_id,
        "module_digest": receipt.module_digest,
        "config_digest": receipt.config_digest,
        "renderer_version": receipt.renderer_version,
        "placement": receipt.placement,
        "ordering_key": receipt.ordering_key,
        "rendered_content_digest": receipt.rendered_content_digest,
        "visibility_scope": receipt.visibility_scope,
    })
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

    let compat_key = config.compatibility_key();
    let model = effective_model(config, plan).to_owned();
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // Build global lookup of host-owned LogicalCallId -> ProviderCallId across canonical history.
    let mut call_id_by_logical: HashMap<LogicalCallId, ProviderCallId> = HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_id_by_logical.insert(spec.logical_call_id, native_id.clone());
                    }
                }
            }
        }
    }

    // Collect embedded injection IDs so frozen contributions are never duplicated.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let (system_contributions, developer_contributions) =
        collect_contributions(plan, &embedded_injection_ids, options.contribution_resolver);

    let mut wire_messages: Vec<Value> = Vec::new();

    if let Some(instr) = build_combined_instructions(
        config.instructions_override.as_deref(),
        &system_contributions,
    ) {
        wire_messages.push(json!({
            "role": "system",
            "content": instr,
        }));
    }

    for contribution_text in developer_contributions {
        if !contribution_text.is_empty() {
            wire_messages.push(json!({
                "role": "system",
                "content": contribution_text,
            }));
        }
    }

    encode_message_slice(
        &plan.messages,
        config.strip_thinking_history,
        &call_id_by_logical,
        &mut wire_messages,
    )?;

    let mut anthropic_cache_control_applied = false;
    if config.enable_anthropic_cache_control && is_anthropic_model(&model) {
        anthropic_cache_control_applied = apply_anthropic_cache_control(&mut wire_messages);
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

    if let Some(max_tokens) = config.max_output_tokens {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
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

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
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

/// Inject `OpenRouter` Anthropic prompt-caching breakpoints (`cache_control: { "type": "ephemeral" }`)
/// onto the system prefix message (if present) and onto the last non-empty text message
/// (faithful to upstream `maybeAddAnthropicCacheControl` in `openai-completions.ts`).
fn apply_anthropic_cache_control(messages: &mut [Value]) -> bool {
    let mut applied = false;
    let mut marked_system_idx: Option<usize> = None;

    // 1. Cache the leading system/developer prompt block if non-empty.
    for (idx, msg) in messages.iter_mut().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            if attach_ephemeral_cache_control_to_message(msg) {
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
        if attach_ephemeral_cache_control_to_message(msg) {
            applied = true;
            break;
        }
    }

    applied
}

fn attach_ephemeral_cache_control_to_message(msg: &mut Value) -> bool {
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
                "cache_control": { "type": "ephemeral" }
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
                        part_obj.insert("cache_control".to_owned(), json!({ "type": "ephemeral" }));
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn collect_contributions(
    plan: &ProviderRequestPlan,
    embedded_injection_ids: &HashSet<&str>,
    resolver: Option<&dyn ContributionResolver>,
) -> (Vec<String>, Vec<String>) {
    let Some(resolver) = resolver else {
        return (Vec::new(), Vec::new());
    };

    let mut ordered: Vec<&InjectionReceipt> = plan.rendered_contributions.iter().collect();
    ordered.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });

    let mut seen_keys: HashSet<(&str, &str)> = HashSet::new();
    let mut system_parts = Vec::new();
    let mut developer_parts = Vec::new();

    for receipt in ordered {
        if embedded_injection_ids.contains(receipt.injection_id.as_str()) {
            continue;
        }
        let dedup_key = (
            receipt.injection_id.as_str(),
            receipt.rendered_content_digest.as_hex(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        let Some(text) = resolver.resolve_contribution(receipt) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        match receipt.placement {
            PromptRegion::SystemInstructions => system_parts.push(text),
            _ => developer_parts.push(text),
        }
    }

    (system_parts, developer_parts)
}

fn build_combined_instructions(
    override_str: Option<&str>,
    system_contributions: &[String],
) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(instructions) = override_str
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        parts.push(instructions);
    }
    for contrib in system_contributions {
        let trimmed = contrib.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn extract_host_call_order(msg: &CanonicalMessage) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                Some((spec.logical_call_id, spec.provider_call_id.clone()))
            }
            _ => None,
        })
        .collect()
}

fn encode_message_slice(
    messages: &[CanonicalMessage],
    strip_thinking_history: bool,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenRouterError> {
    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut idx = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::User {
                    "user"
                } else {
                    "system"
                };

                let mut text_segments: Vec<String> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_segments.push(text.clone());
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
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
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !text_segments.is_empty() || inline_tool_results.is_empty() {
                    out_messages.push(json!({
                        "role": role_str,
                        "content": text_segments.join("\n"),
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
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| OpenRouterError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                spec.tool_name, spec.logical_call_id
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
                    let mut asst_obj = Map::new();
                    asst_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                    if joined_text.is_empty() && !encoded_tool_calls.is_empty() {
                        asst_obj.insert("content".to_owned(), Value::Null);
                    } else {
                        asst_obj.insert("content".to_owned(), Value::String(joined_text));
                    }
                    if !reasoning_segments.is_empty() {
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

    Ok(())
}

fn emit_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenRouterError> {
    let mut resolved: Vec<(usize, &ToolResultBlock, String)> = Vec::with_capacity(results.len());
    for (orig_idx, result) in results.iter().enumerate() {
        let native_id = result
            .provider_call_id
            .as_ref()
            .or_else(|| call_id_by_logical.get(&result.logical_call_id))
            .map(|id| id.as_str().trim().to_owned())
            .filter(|id| !id.is_empty())
            .ok_or_else(|| OpenRouterError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "cannot encode tool message for `{}` ({}) without native ProviderCallId",
                    result.tool_name, result.logical_call_id
                ),
            })?;
        resolved.push((orig_idx, result, native_id));
    }

    resolved.sort_by_key(|(orig_idx, result, native_id)| {
        let canonical_pos = expected_call_order
            .iter()
            .position(|(expected_logical, expected_native)| {
                *expected_logical == result.logical_call_id
                    || expected_native
                        .as_ref()
                        .is_some_and(|n| n.as_str() == native_id.as_str())
            })
            .unwrap_or(usize::MAX);
        (canonical_pos, *orig_idx)
    });

    let mut emitted_call_ids: HashSet<String> = HashSet::new();
    for (_orig_idx, result, native_id) in resolved {
        if !emitted_call_ids.insert(native_id.clone()) {
            continue;
        }
        let output_str = encode_tool_outcome(&result.outcome);
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": output_str,
        }));
    }

    Ok(())
}

/// Encode a canonical [`ToolOutcome`] into an `OpenRouter` tool result string while preserving
/// RFC-0001 §3.2 non-empty content invariants for failures, denials, cancellations, and unknowns.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> String {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => text_segments.push(text.clone()),
                    ContentBlock::Redacted { reason, .. } => {
                        text_segments.push(format!("[redacted: {reason}]"));
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        text_segments.push(format!("[artifact: {display} ({media_type})]"));
                    }
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let joined = text_segments.join("\n");
            if !joined.is_empty() {
                joined
            } else if !output.details_json.is_null() {
                serde_json::to_string(&output.details_json).unwrap_or_else(|_| "{}".to_owned())
            } else if output.is_error {
                "tool execution failed".to_owned()
            } else {
                String::new()
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty_msg = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            serde_json::to_string(&json!({
                "status": "failed",
                "error_code": error_code,
                "message": non_empty_msg,
                "retryable": retryable,
            }))
            .unwrap_or_else(|_| non_empty_msg.to_owned())
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "denied",
                "reason": non_empty,
                "hard_denial": hard_denial,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "cancelled",
                "reason": non_empty,
                "non_execution_proven": non_execution_proven,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "outcome_unknown",
                "reason": non_empty,
                "last_observed_state": last_observed_state,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
    }
}
