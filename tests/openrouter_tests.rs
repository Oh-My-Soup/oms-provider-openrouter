//! Integration & security tests for `oms-provider-openrouter` (RFC-0001 v5 §4.3, §4.4 Slot 1,
//! R9–R11, R19, B4, B5).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilitySpec,
    ConnectionEpoch, ContentBlock, ContentDigest, ContractSlot, MessageRole, ModuleManifest,
    ModuleTransport, MountMode, NetworkProtocol, PromptCacheRoutingKey, ProviderAccountAffinity,
    ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, RunId,
    SchedulingClass, SecretHandleId, SessionId, SpeculationClass, ToolDescriptor, ToolOutcome,
    ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_openrouter::{
    DataCollectionPolicy, FixedClock, LogicalCallIdAllocator, MalformedCorrelationKind,
    ModelProvider, OpenRouterConfig, OpenRouterError, OpenRouterProvider,
    OpenRouterProviderPreferences, PROVIDER_ID, PROVIDER_MODULE_ID, ParseContext, ProviderSort,
    encode_openrouter_request, is_anthropic_model, parse_openrouter_sse_chunks,
};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Pure-Tokio Local HTTP/1.1 Mock Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let val = value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read_body = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read_body {
        let remaining = content_length - already_read_body;
        let mut rest = vec![0u8; remaining];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

fn build_scoped_broker(
    base_url: &str,
    allowed_paths: Vec<String>,
    handle_name: &str,
    secret_literal: &str,
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
    let parsed = Url::parse(base_url).expect("valid URL");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        secret_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
        .expect("broker")
        .with_redactor(redactor);
    broker
        .register_secret(
            BrokerSecretEntry::new(handle.clone(), secret_literal, vec![origin], allowed_paths)
                .expect("secret entry"),
        )
        .expect("register secret");

    (handle, Arc::new(broker))
}

fn sample_read_file_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: "Read a UTF-8 file from the workspace".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_200_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(10),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: Some(PromptCacheRoutingKey::new("or-cache-key-1").expect("key")),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-openrouter-test").expect("domain"),
        plan_digest: ContentDigest::sha256_of(format!("plan-{turn_id}-{model}").as_bytes()),
    }
}

async fn write_chunked_sse(stream: &mut TcpStream, chunks: &[&[u8]]) {
    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write SSE headers");
    for chunk in chunks {
        let header = format!("{:x}\r\n", chunk.len());
        stream
            .write_all(header.as_bytes())
            .await
            .expect("chunk len");
        stream.write_all(chunk).await.expect("chunk bytes");
        stream.write_all(b"\r\n").await.expect("chunk crlf");
        stream.flush().await.expect("flush chunk");
    }
    stream.write_all(b"0\r\n\r\n").await.expect("chunk end");
    stream.flush().await.expect("flush end");
}

// ============================================================================
// Test 1: Live Tokio SSE streaming (: OPENROUTER PROCESSING + delta.reasoning
//         + chunked delta.tool_calls + usage.cost/cached_tokens + Turn 2 replay)
// ============================================================================

#[tokio::test]
async fn live_streaming_keepalive_reasoning_tool_calls_cost_and_turn2_replay() {
    let secret_literal = "sk-or-v1-supersecret-live-test-0001";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}/api/v1");

    let captured_requests: Arc<Mutex<Vec<CapturedHttpRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let server_task = tokio::spawn(async move {
        // Turn 1: SSE stream with keepalive comments, delta.reasoning, chunked delta.tool_calls,
        // and inline usage.cost + cached_tokens.
        let (mut s1, _) = listener.accept().await.expect("accept turn 1");
        let req1 = read_http_request(&mut s1).await;
        captured_clone.lock().expect("lock").push(req1);

        let turn1_chunks: [&[u8]; 6] = [
            b": OPENROUTER PROCESSING\n\n",
            b": OPENROUTER PROCESSING\n\ndata: {\"id\":\"gen-or-turn1\",\"provider\":\"Anthropic\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning\":\"Inspecting Cargo.toml first.\"}}]}\n\n",
            b"data: {\"id\":\"gen-or-turn1\",\"provider\":\"Anthropic\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_or_001\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            b"data: {\"id\":\"gen-or-turn1\",\"provider\":\"Anthropic\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
            b"data: {\"id\":\"gen-or-turn1\",\"provider\":\"Anthropic\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\",\"native_finish_reason\":\"tool_use\"}],\"usage\":{\"prompt_tokens\":320,\"completion_tokens\":48,\"total_tokens\":368,\"cost\":0.00425,\"prompt_tokens_details\":{\"cached_tokens\":200},\"completion_tokens_details\":{\"reasoning_tokens\":14}}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut s1, &turn1_chunks).await;

        // Turn 2: Tool result replay -> final text answer.
        let (mut s2, _) = listener.accept().await.expect("accept turn 2");
        let req2 = read_http_request(&mut s2).await;
        captured_clone.lock().expect("lock").push(req2);

        let turn2_chunks: [&[u8]; 3] = [
            b": OPENROUTER PROCESSING\n\n",
            b"data: {\"id\":\"gen-or-turn2\",\"provider\":\"Anthropic\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Package is oms-provider-openrouter.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":410,\"completion_tokens\":12,\"cost\":0.0021,\"prompt_tokens_details\":{\"cached_tokens\":300}}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut s2, &turn2_chunks).await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        secret_literal,
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-openrouter-1").expect("acct"),
        handle,
    )
    .with_http_referer("https://oms.local")
    .with_app_title("OMS-Next");

    let provider = OpenRouterProvider::new(config, broker)
        .expect("provider")
        .with_clock(Arc::new(FixedClock::new(1_700_200_100_000)));

    // --- Turn 1 ---
    let user_msg = mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read Cargo.toml".to_owned(),
        }],
    );
    let plan1 = mk_plan(
        1,
        "anthropic/claude-3.5-sonnet",
        vec![user_msg.clone()],
        vec![sample_read_file_tool()],
    );

    let (tx1, mut rx1) = mpsc::channel(64);
    let outcome1 = provider
        .stream_turn_detailed(plan1, tx1)
        .await
        .expect("turn 1 succeeds");

    let mut events1 = Vec::new();
    while let Some(ev) = rx1.recv().await {
        events1.push(ev);
    }

    assert_eq!(outcome1.keepalive_comments_seen, 2);
    assert_eq!(outcome1.upstream_provider.as_deref(), Some("Anthropic"));
    assert_eq!(outcome1.native_finish_reason.as_deref(), Some("tool_use"));
    assert!((outcome1.inline_cost_usd.expect("inline cost") - 0.00425).abs() < 1e-12);
    assert_eq!(outcome1.turn.response_id.as_deref(), Some("gen-or-turn1"));
    assert_eq!(outcome1.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(outcome1.turn.usage.input_tokens, 320);
    assert_eq!(outcome1.turn.usage.output_tokens, 48);
    assert_eq!(outcome1.turn.usage.cached_input_tokens, 200);
    assert_eq!(outcome1.turn.usage.reasoning_tokens, 14);
    assert_eq!(outcome1.turn.tool_calls.len(), 1);
    let tc = &outcome1.turn.tool_calls[0];
    assert_eq!(tc.tool_name, "read_file");
    assert_eq!(
        tc.provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("call_or_001")
    );
    assert_eq!(tc.arguments_json, json!({ "path": "Cargo.toml" }));

    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta == "Inspecting Cargo.toml first."
    )));
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );

    // --- Turn 2: Tool Result Replay ---
    let assistant_msg = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        outcome1.turn.assistant_content.clone(),
    );
    let tool_msg = mk_msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: "[package]\nname = \"oms-provider-openrouter\"".to_owned(),
                    }],
                    details_json: Value::Null,
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        })],
    );
    let plan2 = mk_plan(
        2,
        "anthropic/claude-3.5-sonnet",
        vec![user_msg, assistant_msg, tool_msg],
        vec![sample_read_file_tool()],
    );

    let (tx2, _rx2) = mpsc::channel(64);
    let outcome2 = provider
        .stream_turn_detailed(plan2, tx2)
        .await
        .expect("turn 2 succeeds");

    assert_eq!(outcome2.turn.finish_reason, ProviderFinishReason::Stop);
    assert!(outcome2.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Package is oms-provider-openrouter."
    )));

    server_task.await.expect("server join");

    let reqs = captured_requests.lock().expect("lock");
    assert_eq!(reqs.len(), 2);
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-or-v1-supersecret-live-test-0001")
    );
    assert_eq!(
        reqs[0].headers.get("http-referer").map(String::as_str),
        Some("https://oms.local")
    );
    assert_eq!(
        reqs[0].headers.get("x-title").map(String::as_str),
        Some("OMS-Next")
    );

    // Verify Turn 2 replayed assistant tool_calls + tool result correlated by native call_id.
    let body2: Value = serde_json::from_slice(&reqs[1].body).expect("turn 2 JSON");
    let msgs2 = body2["messages"].as_array().expect("messages array");
    assert_eq!(msgs2[1]["role"], "assistant");
    assert_eq!(msgs2[1]["tool_calls"][0]["id"], "call_or_001");
    assert_eq!(msgs2[1]["tool_calls"][0]["function"]["name"], "read_file");
    assert_eq!(msgs2[2]["role"], "tool");
    assert_eq!(msgs2[2]["tool_call_id"], "call_or_001");
    assert!(
        msgs2[2]["content"]
            .as_str()
            .expect("tool content")
            .contains("oms-provider-openrouter")
    );
}

// ============================================================================
// Test 2: Live `/api/v1/generation?id=gen-123` brokered fetch + injection rejection
// ============================================================================

#[tokio::test]
async fn live_generation_stats_fetch_and_injection_rejection() {
    let secret_literal = "sk-or-v1-generation-secret-9999";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}/api/v1");

    let request_count = Arc::new(AtomicUsize::new(0));
    let count_clone = Arc::clone(&request_count);
    let captured_line = Arc::new(Mutex::new(String::new()));
    let captured_auth = Arc::new(Mutex::new(String::new()));
    let line_clone = Arc::clone(&captured_line);
    let auth_clone = Arc::clone(&captured_auth);

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept generation GET");
        count_clone.fetch_add(1, Ordering::SeqCst);
        let req = read_http_request(&mut stream).await;
        *line_clone.lock().expect("lock") = req.request_line;
        *auth_clone.lock().expect("lock") = req
            .headers
            .get("authorization")
            .cloned()
            .unwrap_or_default();

        let body = json!({
            "data": {
                "id": "gen-123",
                "model": "anthropic/claude-3.5-sonnet",
                "provider_name": "Anthropic",
                "total_cost": 0.01375,
                "tokens_prompt": 1024,
                "tokens_completion": 256,
                "native_tokens_prompt": 1100,
                "native_tokens_completion": 280,
                "native_tokens_cached": 750,
                "latency": 642,
                "native_finish_reason": "end_turn"
            }
        })
        .to_string();

        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream
            .write_all(resp.as_bytes())
            .await
            .expect("write generation resp");
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec![
            "/api/v1/chat/completions".to_owned(),
            "/api/v1/generation".to_owned(),
        ],
        "openrouter-api-key",
        secret_literal,
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-gen").expect("acct"),
        handle,
    );
    let provider = OpenRouterProvider::new(config, broker).expect("provider");

    // 1. Injection attempts MUST be rejected BEFORE touching the HTTP broker or server.
    for bad_id in [
        "abc&foo=bar",
        "gen-123?admin=true",
        "../secret",
        "gen/123",
        "gen%26x=1",
        "gen#frag",
        "gen 123",
        "",
    ] {
        let err = provider
            .fetch_generation_stats(bad_id)
            .await
            .expect_err("injection gen_id must be rejected");
        assert!(
            matches!(err, OpenRouterError::InvalidGenerationId(_)),
            "expected InvalidGenerationId for `{bad_id}`, got {err:?}"
        );
    }
    assert_eq!(
        request_count.load(Ordering::SeqCst),
        0,
        "injection attempts must never trigger network I/O"
    );

    // 2. Valid brokered generation metadata lookup.
    let stats = provider
        .fetch_generation_stats("gen-123")
        .await
        .expect("valid generation stats fetch");

    server_task.await.expect("server join");

    assert_eq!(request_count.load(Ordering::SeqCst), 1);
    assert_eq!(
        captured_line.lock().expect("lock").as_str(),
        "GET /api/v1/generation?id=gen-123 HTTP/1.1"
    );
    assert_eq!(
        captured_auth.lock().expect("lock").as_str(),
        "Bearer sk-or-v1-generation-secret-9999"
    );
    assert_eq!(stats.id, "gen-123");
    assert_eq!(stats.model.as_deref(), Some("anthropic/claude-3.5-sonnet"));
    assert_eq!(stats.provider_name.as_deref(), Some("Anthropic"));
    assert!((stats.total_cost_usd.expect("cost") - 0.01375).abs() < 1e-12);
    assert_eq!(stats.tokens_prompt, Some(1024));
    assert_eq!(stats.tokens_completion, Some(256));
    assert_eq!(stats.native_tokens_prompt, Some(1100));
    assert_eq!(stats.native_tokens_completion, Some(280));
    assert_eq!(stats.native_tokens_cached, Some(750));
    assert_eq!(stats.latency_ms, Some(642));
    assert_eq!(stats.native_finish_reason.as_deref(), Some("end_turn"));
}

// ============================================================================
// Test 3: Request encoder verifies provider routing prefs, models fallbacks,
//         HTTP-Referer/X-Title headers, Anthropic cache_control, and Debug redaction
// ============================================================================

#[test]
fn request_encoder_routing_prefs_fallbacks_headers_and_anthropic_cache_control() {
    let handle = SecretHandleId::new("openrouter-secret-handle-sensitive").expect("handle");
    let prefs = OpenRouterProviderPreferences::default()
        .with_order(["Anthropic", "Amazon Bedrock"])
        .with_only(["Anthropic", "Amazon Bedrock", "Google Vertex"])
        .with_ignore(["DeepInfra"])
        .with_allow_fallbacks(false)
        .with_require_parameters(true)
        .with_data_collection(DataCollectionPolicy::Deny)
        .with_quantizations(["bf16", "fp8"])
        .with_sort(ProviderSort::Throughput);

    let config = OpenRouterConfig::new(
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-routing").expect("acct"),
        handle,
    )
    .with_provider_preferences(prefs)
    .with_fallback_models(["openai/gpt-4o", "google/gemini-2.5-pro"])
    .with_transforms(["middle-out"])
    .with_http_referer("https://github.com/oms/oms-next")
    .with_app_title("OMS Next Agent")
    .with_reasoning_effort("high")
    .with_reasoning_exclude(false)
    .with_anthropic_cache_control(true)
    .with_instructions_override("You are a concise Rust engineer.");

    // Verify Debug output redacts secret_handle.
    let debug_str = format!("{config:?}");
    assert!(
        !debug_str.contains("openrouter-secret-handle-sensitive"),
        "Debug output must redact secret_handle, got: {debug_str}"
    );
    assert!(debug_str.contains("<REDACTED>"));

    // 1. Anthropic model routed through OpenRouter gets cache_control breakpoints.
    assert!(is_anthropic_model("anthropic/claude-3.5-sonnet"));
    let plan_claude = mk_plan(
        1,
        "anthropic/claude-3.5-sonnet",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Summarize the module manifest.".to_owned(),
            }],
        )],
        vec![sample_read_file_tool()],
    );

    let encoded =
        encode_openrouter_request(&config, &plan_claude, 1_700_200_000_000).expect("encode claude");

    assert!(encoded.anthropic_cache_control_applied);
    assert_eq!(encoded.body["model"], "anthropic/claude-3.5-sonnet");
    assert_eq!(
        encoded.body["models"],
        json!(["openai/gpt-4o", "google/gemini-2.5-pro"])
    );
    assert_eq!(encoded.body["transforms"], json!(["middle-out"]));
    assert_eq!(
        encoded.body["reasoning"],
        json!({ "effort": "high", "exclude": false })
    );
    assert_eq!(
        encoded.body["provider"],
        json!({
            "order": ["Anthropic", "Amazon Bedrock"],
            "only": ["Anthropic", "Amazon Bedrock", "Google Vertex"],
            "ignore": ["DeepInfra"],
            "allow_fallbacks": false,
            "require_parameters": true,
            "data_collection": "deny",
            "quantizations": ["bf16", "fp8"],
            "sort": "throughput"
        })
    );

    // Attribution headers present; Authorization NEVER emitted by encoder.
    assert_eq!(
        encoded.headers.get("HTTP-Referer").map(String::as_str),
        Some("https://github.com/oms/oms-next")
    );
    assert_eq!(
        encoded.headers.get("X-Title").map(String::as_str),
        Some("OMS Next Agent")
    );
    assert!(!encoded.headers.contains_key("authorization"));
    assert!(!encoded.headers.contains_key("Authorization"));

    // Verify Anthropic cache_control breakpoints on system AND last user message.
    let msgs = encoded.body["messages"].as_array().expect("messages");
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(
        msgs[0]["content"][0]["cache_control"],
        json!({ "type": "ephemeral" })
    );
    assert_eq!(msgs[1]["role"], "user");
    assert_eq!(
        msgs[1]["content"][0]["cache_control"],
        json!({ "type": "ephemeral" })
    );

    // 2. Non-Anthropic model routed through OpenRouter does NOT get cache_control injected.
    assert!(!is_anthropic_model("openai/gpt-4o"));
    let plan_gpt = mk_plan(
        1,
        "openai/gpt-4o",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Hello GPT-4o".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let encoded_gpt =
        encode_openrouter_request(&config, &plan_gpt, 1_700_200_000_000).expect("encode gpt");
    assert!(!encoded_gpt.anthropic_cache_control_applied);
    assert!(encoded_gpt.body["messages"][0]["content"].is_string());
    assert!(encoded_gpt.body["messages"][1]["content"].is_string());
}

// ============================================================================
// Test 4: Mid-stream HTTP 200 SSE `{"error": {"code": 402, ...}}` mapped to typed error
// ============================================================================

#[tokio::test]
async fn mid_stream_http_200_sse_error_402_mapped_to_typed_provider_error() {
    let secret_literal = "sk-or-v1-midstream-err-test";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}/api/v1");

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        let chunks: [&[u8]; 3] = [
            b": OPENROUTER PROCESSING\n\n",
            b"data: {\"id\":\"gen-err-402\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial \"}}]}\n\n",
            b"data: {\"error\":{\"code\":402,\"message\":\"Insufficient credits\"}}\n\n",
        ];
        write_chunked_sse(&mut stream, &chunks).await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        secret_literal,
    );
    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-err").expect("acct"),
        handle,
    );
    let provider = OpenRouterProvider::new(config, broker).expect("provider");

    let plan = mk_plan(
        1,
        "openai/gpt-4o",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Trigger credit error".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, mut rx) = mpsc::channel(32);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("mid-stream 402 error must fail turn");

    server_task.await.expect("server join");

    assert_eq!(
        err,
        OpenRouterError::ProviderError {
            code: Some("402".to_owned()),
            message: "Insufficient credits".to_owned(),
        }
    );

    // Ensure Completed event was NEVER emitted.
    let mut saw_completed = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::Completed(_)) {
            saw_completed = true;
        }
    }
    assert!(!saw_completed);
}

// ============================================================================
// Test 5: B4 duplicate & missing/empty native call IDs rejected fail-closed
// ============================================================================

#[tokio::test]
async fn b4_duplicate_and_empty_native_call_ids_rejected_fail_closed() {
    let config = OpenRouterConfig::new(
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-b4").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"b4-test"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_700_200_000_000,
    };
    let id_alloc = LogicalCallIdAllocator::default();

    // Case A: Duplicate native call_id across two distinct tool calls.
    let dup_sse = concat!(
        "data: {\"id\":\"gen-dup\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"call_dup_99\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}},",
        "{\"index\":1,\"id\":\"call_dup_99\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx_dup, mut rx_dup) = mpsc::channel(32);
    let dup_err = parse_openrouter_sse_chunks([dup_sse.as_bytes()], &ctx, &id_alloc, &tx_dup, None)
        .await
        .expect_err("duplicate native call_id must fail closed");
    drop(tx_dup);

    match dup_err {
        OpenRouterError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
            assert_eq!(native_call_id.as_deref(), Some("call_dup_99"));
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateCallId), got {other:?}"),
    }

    while let Some(ev) = rx_dup.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
            ),
            "must never emit ToolCallProposed or Completed on B4 rejection, saw {ev:?}"
        );
    }

    // Case B: Empty/whitespace native call_id rejected fail-closed.
    let empty_sse = concat!(
        "data: {\"id\":\"gen-empty\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"   \",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx_empty, mut rx_empty) = mpsc::channel(32);
    let empty_err =
        parse_openrouter_sse_chunks([empty_sse.as_bytes()], &ctx, &id_alloc, &tx_empty, None)
            .await
            .expect_err("empty native call_id must fail closed");
    drop(tx_empty);

    assert!(empty_err.is_malformed_native_correlation());
    assert!(matches!(
        empty_err,
        OpenRouterError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            ..
        }
    ));
    while let Some(ev) = rx_empty.recv().await {
        assert!(!matches!(
            ev,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        ));
    }
}

// ============================================================================
// Test 6: B5 HTTP 302 redirect rejected fail-closed with zero credential leakage
// ============================================================================

#[tokio::test]
async fn b5_http_302_redirect_rejected_fail_closed_with_zero_secret_leakage() {
    let secret_literal = "sk-or-v1-DO-NOT-LEAK-302-TOKEN";

    let trap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind trap");
    let trap_addr = trap_listener.local_addr().expect("trap addr");
    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_hits_clone = Arc::clone(&trap_hits);

    let trap_task = tokio::spawn(async move {
        if let Ok((mut trap_stream, _)) = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            trap_listener.accept(),
        )
        .await
        .unwrap_or_else(|_| Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "ok")))
        {
            trap_hits_clone.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut trap_stream).await;
            let _ = trap_stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind origin");
    let origin_addr = origin_listener.local_addr().expect("origin addr");
    let base_url = format!("http://{origin_addr}/api/v1");

    let origin_task = tokio::spawn(async move {
        let (mut stream, _) = origin_listener.accept().await.expect("accept origin");
        let _req = read_http_request(&mut stream).await;
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{trap_addr}/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(resp.as_bytes()).await.expect("write 302");
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        secret_literal,
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-b5").expect("acct"),
        handle,
    );
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = OpenRouterProvider::new(config, broker).expect("provider");
    let plan = mk_plan(
        1,
        "anthropic/claude-3.5-sonnet",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Hello".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("HTTP 302 must be denied by RedirectPolicy::DenyAll");

    origin_task.await.expect("origin join");
    trap_task.await.expect("trap join");

    assert_eq!(
        trap_hits.load(Ordering::SeqCst),
        0,
        "redirect target must NEVER receive a request or credential"
    );
    let err_text = format!("{err} | {err:?}");
    assert!(
        !err_text.contains(secret_literal),
        "error diagnostic must never leak secret bytes: {err_text}"
    );
    assert!(
        err_text.to_ascii_lowercase().contains("redirect")
            || err_text.to_ascii_lowercase().contains("denyall"),
        "expected redirect denial error, got: {err_text}"
    );
}

// ============================================================================
// Test 7: Multi-byte UTF-8 split across SSE chunks + inline `<think>` & reasoning_details
// ============================================================================

#[tokio::test]
async fn multibyte_utf8_split_across_sse_chunks_and_inline_think_tags() {
    let config = OpenRouterConfig::new(
        "deepseek/deepseek-r1",
        ProviderAccountAffinity::new("acct-utf8").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );
    let ctx = ParseContext {
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(7),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"utf8-test"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_700_200_000_000,
    };
    let id_alloc = LogicalCallIdAllocator::default();

    // Full SSE payload containing multi-byte UTF-8 (4-byte emoji 🦀🚀, 3-byte Japanese 東京テスト,
    // 2-byte café) inside both `<think>...</think>` and visible content, plus `reasoning_details`.
    let full_sse = concat!(
        ": OPENROUTER PROCESSING\n\n",
        "data: {\"id\":\"gen-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"index\":0,\"text\":\"分析中🦀\"}]}}]}\n\n",
        "data: {\"id\":\"gen-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<thi\"}}]}\n\n",
        "data: {\"id\":\"gen-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>東京テスト✨</thi\"}}]}\n\n",
        "data: {\"id\":\"gen-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>\\nこんにちは🦀 café 🚀!\"}}]}\n\n",
        "data: {\"id\":\"gen-utf8\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    // Slice the raw UTF-8 byte stream into 2-byte chunks so EVERY 3-byte and 4-byte UTF-8
    // character is forcibly split across SSE chunk boundaries!
    let raw_bytes = full_sse.as_bytes();
    let chunks: Vec<&[u8]> = raw_bytes.chunks(2).collect();

    let (tx, mut rx) = mpsc::channel(128);
    let outcome = parse_openrouter_sse_chunks(chunks, &ctx, &id_alloc, &tx, None)
        .await
        .expect("chunk-split multi-byte UTF-8 SSE must parse losslessly");
    drop(tx);

    let mut streamed_text = String::new();
    let mut streamed_reasoning = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            ProviderEvent::TextDelta { delta } => streamed_text.push_str(&delta),
            ProviderEvent::ReasoningDelta { delta } => streamed_reasoning.push_str(&delta),
            _ => {}
        }
    }

    assert_eq!(outcome.keepalive_comments_seen, 1);
    assert_eq!(streamed_reasoning, "分析中🦀東京テスト✨");
    assert_eq!(streamed_text, "こんにちは🦀 café 🚀!");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Stop);
    assert!(outcome.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Reasoning { text, .. } if text == "分析中🦀東京テスト✨"
    )));
    assert!(outcome.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "こんにちは🦀 café 🚀!"
    )));

    // Also verify a live chunked HTTP/1.1 TCP stream splitting a 4-byte UTF-8 emoji (`🦀`)
    // mid-codepoint across separate TCP chunks works end-to-end through ScopedHttpCredentialBroker.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");
    let server_sse = full_sse.as_bytes().to_vec();
    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        let parts: Vec<&[u8]> = server_sse.chunks(7).collect();
        write_chunked_sse(&mut stream, &parts).await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        "sk-or-v1-utf8-live",
    );
    let live_cfg = OpenRouterConfig::with_endpoint(
        &base_url,
        "deepseek/deepseek-r1",
        ProviderAccountAffinity::new("acct-utf8-live").expect("acct"),
        handle,
    );
    let provider = OpenRouterProvider::new(live_cfg, broker).expect("provider");
    let plan = mk_plan(
        1,
        "deepseek/deepseek-r1",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Say hi in Japanese with crab".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (live_tx, _live_rx) = mpsc::channel(64);
    let live_res = provider
        .stream_turn_typed(plan, live_tx)
        .await
        .expect("live chunked multi-byte UTF-8 SSE must succeed");
    server_task.await.expect("server join");
    assert!(live_res.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "こんにちは🦀 café 🚀!"
    )));
}

// ============================================================================
// Test 8: `oms-module.toml` contract manifest validation & `provider_id` check
// ============================================================================

#[test]
fn oms_module_toml_manifest_contract_and_provider_id_validation() {
    let manifest_src = include_str!("../oms-module.toml");
    let manifest =
        ModuleManifest::from_toml_str(manifest_src).expect("oms-module.toml must parse & validate");

    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.module_id.as_str(), "oms/provider-openrouter");
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(
        iface
            .negotiated_features
            .contains(&"streaming_sse".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"provider_routing".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"anthropic_cache_control".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"generation_metadata".to_owned())
    );

    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            origin,
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        } if origin == "https://openrouter.ai"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            destination_origin,
            operation,
        } if secret_handle.as_str() == "openrouter-api-key"
            && destination_origin == "https://openrouter.ai"
            && operation == "http_bearer_auth"
    )));

    // Verify `oms_sdk::Provider::provider_id` returns `"openrouter"`.
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("b"));
    let config = OpenRouterConfig::new(
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-manifest").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );
    let provider = OpenRouterProvider::new(config, broker).expect("provider");
    assert_eq!(provider.provider_id(), PROVIDER_ID);
    assert_eq!(provider.provider_id(), "openrouter");
}
