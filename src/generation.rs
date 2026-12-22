//! Brokered `OpenRouter` `/api/v1/generation?id={gen_id}` metadata client with strict
//! query/path injection rejection (faithful to upstream `openrouter-generation.ts` and
//! RFC-0001 R19 / B5).

use std::collections::BTreeMap;

use oms_contracts::HttpBrokerRequest;
use oms_sdk::HttpCredentialBroker;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::{
    config::{EpochSnapshot, OpenRouterConfig},
    error::OpenRouterError,
    parse::extract_error_fields,
};

/// Maximum permitted length in bytes for an `OpenRouter` generation ID.
pub const MAX_GENERATION_ID_LEN: usize = 256;

/// Typed generation billing, latency, and token telemetry returned by
/// `GET /api/v1/generation?id={gen_id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenRouterGenerationStats {
    pub id: String,
    pub model: Option<String>,
    pub provider_name: Option<String>,
    pub total_cost_usd: Option<f64>,
    pub tokens_prompt: Option<u64>,
    pub tokens_completion: Option<u64>,
    pub native_tokens_prompt: Option<u64>,
    pub native_tokens_completion: Option<u64>,
    pub native_tokens_cached: Option<u64>,
    pub latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_finish_reason: Option<String>,
}

/// Strictly validate an `OpenRouter` generation identifier before embedding it into the
/// `/api/v1/generation?id={gen_id}` query string.
///
/// Rejects empty strings, whitespace, control characters, path traversal (`..`, `/`, `\`),
/// percent-encoding (`%`), and query/fragment smuggling (`&`, `?`, `#`, `=`).
pub fn validate_generation_id(gen_id: &str) -> Result<&str, OpenRouterError> {
    if gen_id.is_empty() {
        return Err(OpenRouterError::InvalidGenerationId(
            "generation ID must not be empty".to_owned(),
        ));
    }
    if gen_id.len() > MAX_GENERATION_ID_LEN {
        return Err(OpenRouterError::InvalidGenerationId(format!(
            "generation ID length {} exceeds max {}",
            gen_id.len(),
            MAX_GENERATION_ID_LEN
        )));
    }
    if gen_id.starts_with('.') || gen_id.ends_with('.') || gen_id.contains("..") {
        return Err(OpenRouterError::InvalidGenerationId(format!(
            "generation ID `{gen_id}` contains forbidden dot/traversal sequence"
        )));
    }
    if !gen_id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
    {
        return Err(OpenRouterError::InvalidGenerationId(format!(
            "generation ID `{gen_id}` contains forbidden query/path characters; only [A-Za-z0-9._:-] permitted"
        )));
    }
    Ok(gen_id)
}

/// Build the brokered `GET /api/v1/generation?id={gen_id}` request after strictly
/// validating `gen_id` against query/path injection.
pub fn build_generation_stats_request(
    config: &OpenRouterConfig,
    gen_id: &str,
    epochs: EpochSnapshot,
) -> Result<HttpBrokerRequest, OpenRouterError> {
    config.validate()?;
    let validated_id = validate_generation_id(gen_id)?;

    let base_endpoint = config.resolved_generation_endpoint();
    let mut parsed_url = Url::parse(&base_endpoint).map_err(|error| {
        OpenRouterError::InvalidConfig(format!(
            "invalid OpenRouter generation endpoint `{base_endpoint}`: {error}"
        ))
    })?;
    parsed_url.set_query(None);
    parsed_url.query_pairs_mut().append_pair("id", validated_id);

    let mut headers = BTreeMap::new();
    headers.insert("accept".to_owned(), "application/json".to_owned());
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

    Ok(HttpBrokerRequest {
        method: "GET".to_owned(),
        url: parsed_url.to_string(),
        headers,
        body: Vec::new(),
        secret_handle: Some(config.secret_handle.clone()),
        credential_header: Some("authorization".to_owned()),
        credential_prefix: Some("Bearer ".to_owned()),
        redirect_policy: config.redirect_policy.clone(),
        timeout_ms: config.timeout_ms,
        lease_epoch: epochs.lease_epoch,
        policy_epoch: epochs.policy_epoch,
        capability_epoch: epochs.capability_epoch,
    })
}

/// Parse an `OpenRouter` `/api/v1/generation` JSON response body and verify `data.id == expected_id`.
pub fn parse_generation_stats_body(
    json_bytes: &[u8],
    expected_id: &str,
) -> Result<OpenRouterGenerationStats, OpenRouterError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenRouterError::MalformedResponse(format!(
            "invalid generation metadata JSON body: {error}"
        ))
    })?;

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) =
            extract_error_fields(payload.get("error"), "OpenRouter generation query error");
        return Err(OpenRouterError::ProviderError { code, message });
    }

    let data = payload.get("data").unwrap_or(&payload);
    let Some(obj) = data.as_object() else {
        return Err(OpenRouterError::MalformedResponse(
            "OpenRouter generation metadata missing `data` object".to_owned(),
        ));
    };

    let returned_id = obj
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            OpenRouterError::MalformedResponse(
                "OpenRouter generation metadata missing non-empty `data.id`".to_owned(),
            )
        })?;

    if returned_id != expected_id {
        return Err(OpenRouterError::MalformedResponse(format!(
            "OpenRouter generation metadata id mismatch: expected `{expected_id}`, got `{returned_id}`"
        )));
    }

    let total_cost_usd = obj
        .get("total_cost")
        .or_else(|| obj.get("total_cost_usd"))
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0);

    let latency_ms = obj
        .get("latency_ms")
        .or_else(|| obj.get("latency"))
        .and_then(parse_u64_or_rounded_f64);

    Ok(OpenRouterGenerationStats {
        id: returned_id.to_owned(),
        model: obj
            .get("model")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        provider_name: obj
            .get("provider_name")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        total_cost_usd,
        tokens_prompt: obj.get("tokens_prompt").and_then(Value::as_u64),
        tokens_completion: obj.get("tokens_completion").and_then(Value::as_u64),
        native_tokens_prompt: obj.get("native_tokens_prompt").and_then(Value::as_u64),
        native_tokens_completion: obj.get("native_tokens_completion").and_then(Value::as_u64),
        native_tokens_cached: obj.get("native_tokens_cached").and_then(Value::as_u64),
        latency_ms,
        native_finish_reason: obj
            .get("native_finish_reason")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    })
}

/// Execute a brokered `GET /api/v1/generation?id={gen_id}` lookup via [`HttpCredentialBroker`].
pub async fn fetch_generation_stats(
    config: &OpenRouterConfig,
    http_broker: &dyn HttpCredentialBroker,
    gen_id: &str,
    epochs: EpochSnapshot,
) -> Result<OpenRouterGenerationStats, OpenRouterError> {
    let validated_id = validate_generation_id(gen_id)?;
    let http_req = build_generation_stats_request(config, validated_id, epochs)?;
    let http_resp = http_broker
        .execute_http(http_req)
        .await
        .map_err(OpenRouterError::Broker)?;

    if !(200..300).contains(&http_resp.status) {
        let (provider_code, body_excerpt) = parse_http_error_excerpt(&http_resp.body);
        return Err(OpenRouterError::HttpStatus {
            status: http_resp.status,
            provider_code,
            body_excerpt,
        });
    }

    parse_generation_stats_body(&http_resp.body, validated_id)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the float is finite and non-negative, and `as` saturates at u64::MAX"
)]
fn parse_u64_or_rounded_f64(val: &Value) -> Option<u64> {
    if let Some(integer) = val.as_u64() {
        return Some(integer);
    }
    val.as_f64()
        .filter(|float| float.is_finite() && *float >= 0.0)
        .map(|float| float.round() as u64)
}

fn parse_http_error_excerpt(body: &[u8]) -> (Option<String>, String) {
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        if let Some(err) = val.get("error") {
            let (code, msg) = extract_error_fields(Some(err), "");
            if !msg.is_empty() {
                return (code, truncate_utf8(&msg, 512));
            }
        }
    }
    let text = String::from_utf8_lossy(body);
    (None, truncate_utf8(text.trim(), 512))
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    #[expect(
        clippy::string_slice,
        reason = "`end` is below the length and walked back to a char boundary"
    )]
    let mut out = text[..end].to_owned();
    out.push_str("...");
    out
}
