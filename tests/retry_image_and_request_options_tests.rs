//! Behavior-named regression tests for `oms-provider-openrouter`:
//! - Shared pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`)
//!   with `Retry-After` / `retry-after-ms` and `ScopedHttpCredentialBroker` + `RedirectPolicy::DenyAll`
//! - Non-retry invariant once any assistant output delta is emitted (`R9`, `R13`)
//! - Safe benign empty-completion retry via `is_benign_empty_completion` (folding discarded
//!   empty-reply usage and cost into the final turn outcome)
//! - Immediate single-emit `RequestAcknowledged` delivery via `TurnAckTracker` across retries and
//!   `reasoning_details`-stripped fallbacks, with a shared turn-wide retry budget
//! - Real multimodal `ImageRef` OpenAI-compatible `image_url` data URI encoding, placeholder
//!   fallback for unavailable/unsupported images, and fail-closed digest integrity checks
//! - `ModelRequestOptions` (`ServiceTier`, `CacheRetention`, `SamplingParams`) via
//!   `Provider::stream_turn_with_options`

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, HttpBrokerRequest, HttpBrokerResponse, MessageRole,
    ModelRequestOptions, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestEnvelope, ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams,
    SecretHandleId, ServiceTier, SessionId, TurnId,
};
use oms_provider_openrouter::{
    EncodeOptions, FixedClock, ImageEncodeError, InMemoryImagePayloadResolver, ModelProvider,
    OpenRouterConfig, OpenRouterError, OpenRouterProvider, OpenRouterProviderPreferences,
    ProviderSort, RetryPolicy, encode_openrouter_request_with_options,
};
use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore,
    media::{MAX_INLINE_IMAGE_BYTES, encode_base64},
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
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

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let bytes_read = stream.read(&mut tmp).await.expect("read HTTP request");
        if bytes_read == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..bytes_read]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let _request_line = lines.next();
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

    CapturedHttpRequest { headers, body }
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
        .with_redactor(redactor)
        .expect("redactor");
    broker
        .register_secret(
            BrokerSecretEntry::new(handle.clone(), secret_literal, vec![origin], allowed_paths)
                .expect("secret entry"),
        )
        .expect("register secret");

    (handle, Arc::new(broker))
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_700_300_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn make_plan(model: &str, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(10),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::new(1),
        model: model.to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-openrouter-retry").expect("domain"),
        plan_digest: ContentDigest::sha256_of(b"plan-openrouter-retry"),
    }
}

fn fast_retry_policy(max_attempts: u32, empty_retries: u32) -> RetryPolicy {
    RetryPolicy::default()
        .with_max_attempts(max_attempts)
        .with_base_delay(Duration::from_millis(5))
        .with_max_delay(Duration::from_millis(250))
        .with_max_total_wait(Duration::from_secs(2))
        .with_empty_completion_retries(empty_retries)
}

async fn write_status_response(
    stream: &mut TcpStream,
    status_line: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) {
    let mut raw = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        raw.push_str(name);
        raw.push_str(": ");
        raw.push_str(value);
        raw.push_str("\r\n");
    }
    raw.push_str("\r\n");
    raw.push_str(body);
    stream.write_all(raw.as_bytes()).await.expect("write HTTP");
    stream.flush().await.expect("flush HTTP");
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

async fn drain_events(mut receiver: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut collected = Vec::new();
    while let Some(event) = receiver.recv().await {
        collected.push(event);
    }
    collected
}

struct ScriptedResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    chunks: Vec<Vec<u8>>,
}

#[derive(Default)]
struct HeaderAwareScriptedBroker {
    responses: Mutex<VecDeque<ScriptedResponse>>,
    attempts: AtomicUsize,
}

impl HeaderAwareScriptedBroker {
    fn push_response(&self, status: u16, headers: &[(&str, &str)], chunks: &[&[u8]]) {
        let header_map = headers
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        let owned_chunks = chunks.iter().map(|chunk| chunk.to_vec()).collect();
        self.responses
            .lock()
            .expect("lock")
            .push_back(ScriptedResponse {
                status,
                headers: header_map,
                chunks: owned_chunks,
            });
    }

    fn attempts(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for HeaderAwareScriptedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "expected streaming execution".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        let scripted = self
            .responses
            .lock()
            .expect("lock")
            .pop_front()
            .expect("scripted response available");
        let (tx, rx) = mpsc::channel(scripted.chunks.len().max(1));
        for chunk in scripted.chunks {
            tx.try_send(Ok(chunk)).expect("send scripted chunk");
        }
        Ok(HttpBrokerStreamResponse {
            status: scripted.status,
            headers: scripted.headers,
            final_url: req.url,
            redirect_count: 0,
            chunks: rx,
        })
    }
}

// ============================================================================
// 1. Pre-Delta Transient HTTP Retry (`429` / `529` / `503`) with `Retry-After`
// ============================================================================

#[tokio::test]
async fn pre_delta_transient_http_429_529_503_retries_with_retry_after_and_succeeds() {
    let secret_literal = "sk-or-v1-retry-secret-live-token";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");

    let captured_requests = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let server_task = tokio::spawn(async move {
        // Attempt 1: 429 with decimal Retry-After.
        let (mut stream, _) = listener.accept().await.expect("accept 1");
        let req1 = read_http_request(&mut stream).await;
        captured_clone.lock().expect("lock").push(req1);
        write_status_response(
            &mut stream,
            "429 Too Many Requests",
            &[("Retry-After", "0.03")],
            r#"{"error":{"code":429,"message":"rate limited"}}"#,
        )
        .await;

        // Attempt 2: 529 overloaded with retry-after-ms.
        let (mut stream, _) = listener.accept().await.expect("accept 2");
        let req2 = read_http_request(&mut stream).await;
        captured_clone.lock().expect("lock").push(req2);
        write_status_response(
            &mut stream,
            "529 Site Overloaded",
            &[("retry-after-ms", "25")],
            r#"{"error":{"code":529,"message":"upstream overloaded"}}"#,
        )
        .await;

        // Attempt 3: 503 with Retry-After.
        let (mut stream, _) = listener.accept().await.expect("accept 3");
        let req3 = read_http_request(&mut stream).await;
        captured_clone.lock().expect("lock").push(req3);
        write_status_response(
            &mut stream,
            "503 Service Unavailable",
            &[("Retry-After", "0.02")],
            r#"{"error":{"code":503,"message":"service temporarily unavailable"}}"#,
        )
        .await;

        // Attempt 4: 200 OK SSE reply.
        let (mut stream, _) = listener.accept().await.expect("accept 4");
        let req4 = read_http_request(&mut stream).await;
        captured_clone.lock().expect("lock").push(req4);
        write_chunked_sse(
            &mut stream,
            &[
                b": OPENROUTER PROCESSING\n\n",
                b"data: {\"id\":\"gen-recovered\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Recovered after transient retries.\"},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;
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
        ProviderAccountAffinity::new("acct-retry").expect("acct"),
        handle,
    )
    .with_retry_policy(fast_retry_policy(4, 0));
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = OpenRouterProvider::new(config, broker)
        .expect("provider")
        .with_clock(Arc::new(FixedClock::new(1_700_300_000_000)));

    let plan = make_plan(
        "anthropic/claude-3.5-sonnet",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Ping with retries".to_owned(),
            }],
        )],
    );

    let (tx, rx) = mpsc::channel(32);
    let started = Instant::now();
    let result = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect("turn recovers after 429, 529, 503");
    let elapsed = started.elapsed();

    server_task.await.expect("server join");

    let events = drain_events(rx).await;
    let requests = captured_requests.lock().expect("lock");
    assert_eq!(requests.len(), 4);
    for request in requests.iter() {
        assert_eq!(
            request.headers.get("authorization").map(String::as_str),
            Some("Bearer sk-or-v1-retry-secret-live-token")
        );
    }
    assert!(
        elapsed >= Duration::from_millis(65),
        "expected Retry-After delays (>= 75ms total), elapsed={elapsed:?}"
    );
    assert_eq!(result.response_id.as_deref(), Some("gen-recovered"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered after transient retries.".to_owned(),
        }]
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn pre_delta_retry_honors_should_retry_false_zero_quota_and_no_retry_policy() {
    let make_provider = |broker: Arc<HeaderAwareScriptedBroker>, policy: RetryPolicy| {
        let cfg = OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-headers").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(policy);
        OpenRouterProvider::new(cfg, broker)
            .expect("provider")
            .with_clock(Arc::new(FixedClock::new(1_700_300_000_000)))
    };

    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Check retry headers".to_owned(),
            }],
        )],
    );

    // `X-Should-Retry: false` stops retry on 503 immediately.
    let broker_no_retry_hdr = Arc::new(HeaderAwareScriptedBroker::default());
    broker_no_retry_hdr.push_response(
        503,
        &[("X-Should-Retry", "false")],
        &[br#"{"error":{"code":503,"message":"do not retry"}}"#],
    );
    let (tx, _rx) = mpsc::channel(8);
    let err = make_provider(Arc::clone(&broker_no_retry_hdr), fast_retry_policy(4, 0))
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect_err("x-should-retry: false must not retry");
    assert!(matches!(
        err,
        OpenRouterError::HttpStatus { status: 503, .. }
    ));
    assert_eq!(broker_no_retry_hdr.attempts(), 1);

    // Zero-quota `x-ratelimit-limit-requests: 0` stops retry on 429 immediately.
    let broker_zero_quota = Arc::new(HeaderAwareScriptedBroker::default());
    broker_zero_quota.push_response(
        429,
        &[("x-ratelimit-limit-requests", "0"), ("Retry-After", "1")],
        &[br#"{"error":{"code":429,"message":"quota exhausted"}}"#],
    );
    let (tx, _rx) = mpsc::channel(8);
    let err = make_provider(Arc::clone(&broker_zero_quota), fast_retry_policy(4, 0))
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect_err("zero-quota 429 must not retry");
    assert!(matches!(
        err,
        OpenRouterError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(broker_zero_quota.attempts(), 1);

    // `RetryPolicy::no_retry()` disables transient retries altogether.
    let broker_policy_off = Arc::new(HeaderAwareScriptedBroker::default());
    broker_policy_off.push_response(
        503,
        &[],
        &[br#"{"error":{"code":503,"message":"unavailable"}}"#],
    );
    let (tx, _rx) = mpsc::channel(8);
    let err = make_provider(Arc::clone(&broker_policy_off), RetryPolicy::no_retry())
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("RetryPolicy::no_retry must stop after 1 attempt");
    assert!(matches!(
        err,
        OpenRouterError::HttpStatus { status: 503, .. }
    ));
    assert_eq!(broker_policy_off.attempts(), 1);
}

#[tokio::test]
async fn pre_delta_retry_covers_remaining_transient_statuses_and_cancellation() {
    let broker = Arc::new(HeaderAwareScriptedBroker::default());
    for status in [408, 424, 500, 502, 504] {
        broker.push_response(status, &[], &[b"{\"error\":{\"message\":\"transient\"}}"]);
    }
    broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ],
    );

    let cfg = OpenRouterConfig::new(
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-all-codes").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    )
    .with_retry_policy(fast_retry_policy(6, 0));
    let provider =
        OpenRouterProvider::new(cfg, Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>)
            .expect("provider")
            .with_clock(Arc::new(FixedClock::new(1_700_300_000_000)));

    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Retry all transient status codes".to_owned(),
            }],
        )],
    );

    let (tx, _rx) = mpsc::channel(16);
    let turn = provider
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect("recovers across 408/424/500/502/504");
    assert_eq!(broker.attempts(), 6);
    assert_eq!(turn.finish_reason, ProviderFinishReason::Stop);

    // Closed event receiver aborts before sending any HTTP request.
    let cancel_broker = Arc::new(HeaderAwareScriptedBroker::default());
    let cancel_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-cancel").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        ),
        Arc::clone(&cancel_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");

    let (tx, rx) = mpsc::channel(8);
    drop(rx);
    let err = cancel_provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("closed event receiver must fail immediately");
    assert_eq!(err, OpenRouterError::StreamReceiverClosed);
    assert_eq!(cancel_broker.attempts(), 0);
}

#[tokio::test]
async fn request_acknowledged_survives_pre_delta_stream_error_and_malformed_tool_call() {
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Verify RequestAcknowledged on pre-delta failures".to_owned(),
            }],
        )],
    );

    // Case 1: Empty first chunk followed by a non-retryable in-band error frame.
    let err_broker = Arc::new(HeaderAwareScriptedBroker::default());
    err_broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-ack-err\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"error\":{\"code\":402,\"message\":\"Insufficient credits\"}}\n\n",
        ],
    );
    let err_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-ack-err").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&err_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx, rx) = mpsc::channel(16);
    let err = err_provider
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect_err("402 mid-stream error must fail");
    assert!(matches!(err, OpenRouterError::ProviderError { .. }));
    let events = drain_events(rx).await;
    assert_eq!(
        events
            .iter()
            .filter_map(|event| match event {
                ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![Some("gen-ack-err".to_owned())]
    );

    // Case 2: Finished reply with a tool call missing both native ID and arguments.
    let tool_broker = Arc::new(HeaderAwareScriptedBroker::default());
    tool_broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-ack-bad-call\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"read_file\",\"arguments\":\"\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            b"data: [DONE]\n\n",
        ],
    );
    let tool_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-ack-tool").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&tool_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx, rx) = mpsc::channel(16);
    let err = tool_provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("malformed tool call without native ID must fail");
    assert!(err.is_malformed_native_correlation());
    let events = drain_events(rx).await;
    assert_eq!(
        events
            .iter()
            .filter_map(|event| match event {
                ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![Some("gen-ack-bad-call".to_owned())]
    );
}

// ============================================================================
// 2. Non-Retry Once a Delta Is Emitted & Pre-Delta In-Band SSE Retry
// ============================================================================

#[tokio::test]
async fn mid_stream_transient_error_after_emitted_delta_is_never_retried() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");

    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_clone = Arc::clone(&hit_count);

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        hit_clone.fetch_add(1, Ordering::SeqCst);
        let _req = read_http_request(&mut stream).await;
        write_chunked_sse(
            &mut stream,
            &[
                b": OPENROUTER PROCESSING\n\n",
                b"data: {\"id\":\"gen-partial\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial output \"}}]}\n\n",
                b"data: {\"error\":{\"code\":503,\"message\":\"Upstream overloaded mid-stream\"}}\n\n",
            ],
        )
        .await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        "sk-or-v1-post-delta-secret",
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-post-delta").expect("acct"),
        handle,
    )
    .with_retry_policy(fast_retry_policy(4, 2));

    let provider = OpenRouterProvider::new(config, broker).expect("provider");
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Stream then fail mid-turn".to_owned(),
            }],
        )],
    );

    let (tx, rx) = mpsc::channel(32);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("mid-stream 503 after TextDelta must fail without retrying");

    server_task.await.expect("server join");

    assert_eq!(
        hit_count.load(Ordering::SeqCst),
        1,
        "must never replay after any assistant delta has been emitted"
    );
    assert_eq!(
        err,
        OpenRouterError::ProviderError {
            code: Some("503".to_owned()),
            message: "Upstream overloaded mid-stream".to_owned(),
            context_overflow: false,
        }
    );

    let events = drain_events(rx).await;
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Partial output "
    )));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );
}

#[tokio::test]
async fn pre_delta_in_band_sse_overloaded_error_retries_cleanly() {
    let broker = Arc::new(HeaderAwareScriptedBroker::default());
    broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b": OPENROUTER PROCESSING\n\n",
            b"data: {\"error\":{\"code\":529,\"message\":\"Provider overloaded before output\"}}\n\n",
        ],
    );
    broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b": OPENROUTER PROCESSING\n\n",
            b"data: {\"id\":\"gen-after-529\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Clean retry\"},\"finish_reason\":\"stop\"}]}\n\n",
            b"data: [DONE]\n\n",
        ],
    );

    let provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "anthropic/claude-3.5-sonnet",
            ProviderAccountAffinity::new("acct-inband").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(3, 0)),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");

    let plan = make_plan(
        "anthropic/claude-3.5-sonnet",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Retry pre-delta 529 SSE frame".to_owned(),
            }],
        )],
    );

    let (tx, rx) = mpsc::channel(32);
    let turn = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect("pre-delta SSE 529 retries cleanly");

    let events = drain_events(rx).await;
    assert_eq!(broker.attempts(), 2);
    assert_eq!(turn.response_id.as_deref(), Some("gen-after-529"));
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "Clean retry".to_owned(),
        }]
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

// ============================================================================
// 3. Safe Empty-Completion Retry & RedirectPolicy Preservation
// ============================================================================

#[tokio::test]
async fn benign_empty_completion_retries_without_duplicate_terminal_events() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");

    let server_task = tokio::spawn(async move {
        // Attempt 1: benign empty completion (`finish_reason: "stop"`, `completion_tokens: 0`).
        let (mut stream, _) = listener.accept().await.expect("accept empty");
        let _req = read_http_request(&mut stream).await;
        write_chunked_sse(
            &mut stream,
            &[
                b"data: {\"id\":\"gen-empty\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":0,\"cost\":0.002}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Attempt 2: real visible answer.
        let (mut stream, _) = listener.accept().await.expect("accept answer");
        let _req = read_http_request(&mut stream).await;
        write_chunked_sse(
            &mut stream,
            &[
                b"data: {\"id\":\"gen-answer\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Actual response\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"cost\":0.005}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        "sk-or-v1-empty-retry-secret",
    );
    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-empty").expect("acct"),
        handle,
    )
    .with_retry_policy(fast_retry_policy(1, 2));

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider = OpenRouterProvider::new(config, broker)
        .expect("provider")
        .with_replay_store(Arc::clone(&replay_store) as Arc<dyn ReplayPayloadStore>);
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Recover from empty completion".to_owned(),
            }],
        )],
    );

    let (tx, rx) = mpsc::channel(32);
    let outcome = provider
        .stream_turn_detailed(plan, tx)
        .await
        .expect("empty completion retries and succeeds");
    let turn = outcome.turn;

    server_task.await.expect("server join");

    let events = drain_events(rx).await;
    assert_eq!(turn.response_id.as_deref(), Some("gen-answer"));
    assert_eq!(
        replay_store.len(),
        1,
        "the discarded reply must not leave a payload in the store"
    );
    assert!(replay_store.contains(&turn.replay_attachments[0].payload_ref));
    // `turn.usage` reflects only the final reply so runtime context-size tracking is not inflated.
    assert_eq!(turn.usage.input_tokens, 12);
    assert_eq!(turn.usage.output_tokens, 3);
    // Earlier discarded empty-reply tokens are reported separately on `OpenRouterTurnOutcome`.
    let discarded = outcome
        .discarded_empty_usage
        .expect("discarded empty reply usage must be tracked separately");
    assert_eq!(discarded.input_tokens, 12);
    assert_eq!(discarded.output_tokens, 0);
    assert!(
        outcome
            .inline_cost_usd
            .is_some_and(|cost| (cost - 0.007).abs() < 1e-9),
        "discarded empty reply cost should fold into final inline_cost_usd: {:?}",
        outcome.inline_cost_usd
    );
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "Actual response".to_owned(),
        }]
    );
    // UsageUpdate emitted downstream reflects the final reply's context usage.
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::UsageUpdate(usage) if usage.input_tokens == 12 && usage.output_tokens == 3
    )));
    // First attempt emits RequestAcknowledged immediately; retry suppresses duplicate ack.
    let ack_ids: Vec<Option<String>> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ack_ids, vec![Some("gen-empty".to_owned())]);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );
}

#[tokio::test]
async fn empty_completion_budget_exhaustion_and_non_benign_empty_turns_do_not_over_retry() {
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Check empty retry guards".to_owned(),
            }],
        )],
    );

    // Exhausted empty-completion budget returns the final empty completion cleanly with 1 Completed.
    let exhausted_broker = Arc::new(HeaderAwareScriptedBroker::default());
    let empty_sse = b"data: {\"id\":\"gen-still-empty\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\ndata: [DONE]\n\n";
    exhausted_broker.push_response(200, &[("content-type", "text/event-stream")], &[empty_sse]);
    exhausted_broker.push_response(200, &[("content-type", "text/event-stream")], &[empty_sse]);
    let provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-empty-cap").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(1, 1)),
        Arc::clone(&exhausted_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx, rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect("exhausted empty retries return final turn cleanly");
    let events = drain_events(rx).await;
    assert_eq!(exhausted_broker.attempts(), 2);
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(result.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Refusal with empty content MUST NOT retry.
    let refusal_broker = Arc::new(HeaderAwareScriptedBroker::default());
    refusal_broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-refusal\",\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"Disallowed\"},\"finish_reason\":\"refusal\"}]}\n\ndata: [DONE]\n\n",
        ],
    );
    let refusal_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-refusal").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(1, 2)),
        Arc::clone(&refusal_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx, _rx) = mpsc::channel(16);
    let refusal = refusal_provider
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect("refusal completes cleanly");
    assert_eq!(refusal.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(refusal_broker.attempts(), 1);

    // High output_tokens (> 1) MUST NOT retry even when visible text is empty.
    let high_tokens_broker = Arc::new(HeaderAwareScriptedBroker::default());
    high_tokens_broker.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-high-tok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":32}}\n\ndata: [DONE]\n\n",
        ],
    );
    let high_tokens_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-tokens").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(1, 2)),
        Arc::clone(&high_tokens_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx, _rx) = mpsc::channel(16);
    let high_tok = high_tokens_provider
        .stream_turn_typed(plan, tx)
        .await
        .expect("high output_tokens empty turn completes without retry");
    assert_eq!(high_tok.usage.output_tokens, 32);
    assert_eq!(high_tokens_broker.attempts(), 1);
}

#[tokio::test]
async fn transient_retry_followed_by_redirect_still_enforces_deny_all() {
    let secret_literal = "sk-or-v1-DO-NOT-LEAK-RETRY-302";

    let trap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind trap");
    let trap_addr = trap_listener.local_addr().expect("trap addr");
    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_hits_clone = Arc::clone(&trap_hits);
    let trap_task = tokio::spawn(async move {
        if let Ok((mut trap_stream, _)) =
            tokio::time::timeout(Duration::from_millis(300), trap_listener.accept())
                .await
                .unwrap_or_else(|_| Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "ok")))
        {
            trap_hits_clone.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut trap_stream).await;
            trap_stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .expect("write trap response");
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind origin");
    let origin_addr = origin_listener.local_addr().expect("origin addr");
    let base_url = format!("http://{origin_addr}/api/v1");

    let origin_task = tokio::spawn(async move {
        // Attempt 1: retryable 503.
        let (mut stream, _) = origin_listener.accept().await.expect("accept 1");
        let _req = read_http_request(&mut stream).await;
        write_status_response(
            &mut stream,
            "503 Service Unavailable",
            &[("retry-after-ms", "10")],
            r#"{"error":{"code":503,"message":"retry once"}}"#,
        )
        .await;

        // Attempt 2: malicious 302 redirect.
        let (mut stream, _) = origin_listener.accept().await.expect("accept 2");
        let _req = read_http_request(&mut stream).await;
        let redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{trap_addr}/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        stream
            .write_all(redirect.as_bytes())
            .await
            .expect("write 302");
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
        ProviderAccountAffinity::new("acct-redirect-retry").expect("acct"),
        handle,
    )
    .with_retry_policy(fast_retry_policy(3, 0));

    let provider = OpenRouterProvider::new(config, broker).expect("provider");
    let plan = make_plan(
        "anthropic/claude-3.5-sonnet",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Verify redirect stays denied after retry".to_owned(),
            }],
        )],
    );

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("redirect on retry attempt must fail closed");

    origin_task.await.expect("origin join");
    trap_task.await.expect("trap join");

    assert_eq!(trap_hits.load(Ordering::SeqCst), 0);
    let err_diag = format!("{err} | {err:?}");
    assert!(!err_diag.contains(secret_literal));
    assert!(
        err_diag.to_ascii_lowercase().contains("redirect")
            || err_diag.to_ascii_lowercase().contains("denyall")
    );
}

// ============================================================================
// 4. Real Multimodal `ImageRef` Wire Encoding & Fail-Closed Rejection
// ============================================================================

#[tokio::test]
async fn multimodal_image_ref_encodes_native_openai_image_url_data_uri_over_http() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");

    let captured_body = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_body);

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let req = read_http_request(&mut stream).await;
        *captured_clone.lock().expect("lock") = req.body;
        write_chunked_sse(
            &mut stream,
            &[
                b"data: {\"id\":\"gen-vision\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Saw PNG and JPEG images.\"},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;
    });

    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload".to_vec();
    let jpeg_bytes = b"\xff\xd8\xff\xe0fake-jpeg-payload".to_vec();
    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let jpeg_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&jpeg_bytes));

    let mut image_resolver = InMemoryImagePayloadResolver::new();
    image_resolver.insert(png_ref.clone(), png_bytes.clone());
    image_resolver.insert(jpeg_ref.clone(), jpeg_bytes.clone());

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        "sk-or-v1-vision-secret",
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-vision").expect("acct"),
        handle,
    )
    .with_anthropic_cache_control(true);

    let provider = OpenRouterProvider::new(config, broker)
        .expect("provider")
        .with_image_resolver(Arc::new(image_resolver));

    let plan = make_plan(
        "anthropic/claude-3.5-sonnet",
        vec![user_message(
            1,
            vec![
                ContentBlock::Text {
                    text: "Compare these two images.".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "image/png".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: jpeg_ref,
                    media_type: "IMAGE/JPEG; charset=binary".to_owned(),
                },
            ],
        )],
    );

    let (tx, _rx) = mpsc::channel(32);
    let turn = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect("multimodal turn succeeds");

    server_task.await.expect("server join");
    assert_eq!(turn.response_id.as_deref(), Some("gen-vision"));

    let wire_json: Value =
        serde_json::from_slice(&captured_body.lock().expect("lock")).expect("wire json");
    let raw_str = wire_json.to_string();
    assert!(
        !raw_str.contains("[image_ref:"),
        "must never downgrade ImageRef to placeholder text: {raw_str}"
    );

    let content_parts = wire_json["messages"][0]["content"]
        .as_array()
        .expect("multimodal user content must be an array");
    assert_eq!(content_parts.len(), 3);
    assert_eq!(
        content_parts[0],
        json!({
            "type": "text",
            "text": "Compare these two images.",
            "cache_control": { "type": "ephemeral" },
        })
    );
    assert_eq!(
        content_parts[1],
        json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:image/png;base64,{}", encode_base64(&png_bytes)),
            }
        })
    );
    assert_eq!(
        content_parts[2],
        json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:image/jpeg;base64,{}", encode_base64(&jpeg_bytes)),
            }
        })
    );
}

#[test]
fn multimodal_image_ref_degrades_unavailable_and_rejects_tampered_payloads() {
    let config = OpenRouterConfig::new(
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-vision-err").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );

    let svg_ref = BlobRef::new("blob:svg").expect("ref");
    let oversized_ref = BlobRef::new("blob:huge").expect("ref");
    let empty_ref = BlobRef::new("blob:empty").expect("ref");
    let missing_ref = BlobRef::new("blob:missing").expect("ref");
    let unhashed_ref = BlobRef::new("blob:unhashed-legacy").expect("ref");
    let tampered_ref = BlobRef::new(format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(b"expected-bytes").as_hex()
    ))
    .expect("ref");

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(svg_ref.clone(), b"<svg/>".to_vec());
    resolver.insert(
        oversized_ref.clone(),
        vec![0x42u8; MAX_INLINE_IMAGE_BYTES + 1],
    );
    resolver.insert(empty_ref.clone(), Vec::new());
    resolver.insert(unhashed_ref.clone(), b"valid-png".to_vec());
    resolver.insert(tampered_ref.clone(), b"tampered-bytes".to_vec());

    let with_resolver = EncodeOptions::new(1).with_image_resolver(&resolver);

    // 1. Disallowed/legacy MIME (`image/svg+xml`, `application/octet-stream`, header-injected)
    //    degrades cleanly to `[image_ref: ...]` placeholder text.
    for bad_mime in [
        "image/svg+xml",
        "text/html",
        "application/octet-stream",
        "image/png\r\nX-Injected: 1",
    ] {
        let plan = make_plan(
            "openai/gpt-4o",
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: svg_ref.clone(),
                    media_type: bad_mime.to_owned(),
                }],
            )],
        );
        let encoded = encode_openrouter_request_with_options(&config, &plan, &with_resolver)
            .expect("disallowed MIME must degrade to placeholder text");
        assert_eq!(
            encoded.body["messages"][0]["content"],
            format!("[image_ref: {bad_mime} {svg_ref}]")
        );
    }

    // 2. Oversized (> 20 MiB), empty, and missing payloads degrade to placeholder text.
    for (blob_ref, mime) in [
        (oversized_ref, "image/png"),
        (empty_ref, "image/webp"),
        (missing_ref.clone(), "image/png"),
    ] {
        let plan = make_plan(
            "openai/gpt-4o",
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: blob_ref.clone(),
                    media_type: mime.to_owned(),
                }],
            )],
        );
        let encoded = encode_openrouter_request_with_options(&config, &plan, &with_resolver)
            .expect("unavailable image must degrade to placeholder text");
        assert_eq!(
            encoded.body["messages"][0]["content"],
            format!("[image_ref: {mime} {blob_ref}]")
        );
    }

    // Omitting the resolver also preserves placeholder text (GV-63).
    let missing_plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: missing_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    let fallback_encoded =
        encode_openrouter_request_with_options(&config, &missing_plan, &EncodeOptions::new(1))
            .expect("missing resolver keeps placeholder text");
    assert_eq!(
        fallback_encoded.body["messages"][0]["content"],
        format!("[image_ref: image/png {missing_ref}]")
    );

    // 3. Non-content-addressed ref and tampered SHA-256 payload remain fail-closed.
    let unhashed_plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: unhashed_ref,
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    assert!(matches!(
        encode_openrouter_request_with_options(&config, &unhashed_plan, &with_resolver),
        Err(OpenRouterError::ImageEncode(
            ImageEncodeError::NotContentAddressed { .. }
        ))
    ));

    let tampered_plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: tampered_ref,
                media_type: "image/png".to_owned(),
            }],
        )],
    );
    assert!(matches!(
        encode_openrouter_request_with_options(&config, &tampered_plan, &with_resolver),
        Err(OpenRouterError::ImageEncode(
            ImageEncodeError::DigestMismatch(_)
        ))
    ));
}

// ============================================================================
// 5. `ModelRequestOptions` via `Provider::stream_turn_with_options`
// ============================================================================

#[tokio::test]
async fn stream_turn_with_options_encodes_sampling_service_tier_and_cache_retention_over_http() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/api/v1");

    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_clone = Arc::clone(&captured_bodies);

    let server_task = tokio::spawn(async move {
        for idx in 0..4u32 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            let body: Value = serde_json::from_slice(&req.body).expect("request JSON");
            captured_clone.lock().expect("lock").push(body);
            let sse = format!(
                "data: {{\"id\":\"gen-opt-{idx}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok-{idx}\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
            );
            write_chunked_sse(&mut stream, &[sse.as_bytes()]).await;
        }
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/api/v1/chat/completions".to_owned()],
        "openrouter-api-key",
        "sk-or-v1-options-secret",
    );

    let config = OpenRouterConfig::with_endpoint(
        &base_url,
        "anthropic/claude-3.5-sonnet",
        ProviderAccountAffinity::new("acct-options").expect("acct"),
        handle,
    )
    .with_max_output_tokens(512)
    .with_provider_preferences(
        OpenRouterProviderPreferences::default()
            .with_order(["Anthropic", "Amazon Bedrock"])
            .with_sort(ProviderSort::Throughput),
    )
    .with_instructions_override("Follow strict Rust coding rules.");

    let provider = OpenRouterProvider::new(config, broker).expect("provider");

    let claude_plan = make_plan(
        "anthropic/claude-3.5-sonnet",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Explain request options".to_owned(),
            }],
        )],
    );

    // Call 1: Anthropic model + Fast + Persistent cache + full SamplingParams.
    let sampling = SamplingParams::new()
        .with_temperature(0.35)
        .expect("temperature")
        .with_top_p(0.9)
        .expect("top_p")
        .with_top_k(40)
        .expect("top_k")
        .with_max_output_tokens(2048)
        .expect("max_output_tokens")
        .with_stop_sequences(vec!["STOP".to_owned(), "\n\n".to_owned()])
        .expect("stop_sequences");
    let fast_persistent = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(sampling)
        .expect("sampling");

    let (tx, _rx) = mpsc::channel(16);
    ModelProvider::stream_turn_with_options(
        &provider,
        ProviderRequestEnvelope::new(claude_plan.clone(), fast_persistent),
        tx,
    )
    .await
    .expect("call 1 succeeds");

    // Call 2: Anthropic model + Slow + Ephemeral cache.
    let slow_ephemeral = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral);
    let (tx, _rx) = mpsc::channel(16);
    ModelProvider::stream_turn_with_options(
        &provider,
        ProviderRequestEnvelope::new(claude_plan.clone(), slow_ephemeral),
        tx,
    )
    .await
    .expect("call 2 succeeds");

    // Call 3: Non-Anthropic model + UltraFast + Persistent cache (must not inject Anthropic cache_control).
    let gpt_plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Check non-Anthropic routing".to_owned(),
            }],
        )],
    );
    let ultra_fast_persistent = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::UltraFast)
        .with_cache_retention(CacheRetention::Persistent);
    let (tx, _rx) = mpsc::channel(16);
    ModelProvider::stream_turn_with_options(
        &provider,
        ProviderRequestEnvelope::new(gpt_plan, ultra_fast_persistent),
        tx,
    )
    .await
    .expect("call 3 succeeds");

    // Call 4: Backwards-compatible `Provider::stream_turn` preserves config defaults untouched.
    let (tx, _rx) = mpsc::channel(16);
    ModelProvider::stream_turn(&provider, claude_plan, tx)
        .await
        .expect("call 4 succeeds");

    server_task.await.expect("server join");

    let bodies = captured_bodies.lock().expect("lock");
    assert_eq!(bodies.len(), 4);

    // Verify Call 1 wire JSON (`service_tier: "priority"`, `provider.sort` preserved).
    let req1 = &bodies[0];
    assert_eq!(req1["temperature"], json!(0.35));
    assert_eq!(req1["top_p"], json!(0.9));
    assert_eq!(req1["top_k"], json!(40));
    assert_eq!(req1["max_tokens"], json!(2048));
    assert_eq!(req1["stop"], json!(["STOP", "\n\n"]));
    assert_eq!(req1["service_tier"], json!("priority"));
    assert_eq!(
        req1["provider"],
        json!({
            "order": ["Anthropic", "Amazon Bedrock"],
            "sort": "throughput",
        })
    );
    assert_eq!(
        req1["messages"][0]["content"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );
    assert_eq!(
        req1["messages"][1]["content"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" })
    );

    // Verify Call 2 wire JSON (`service_tier: "flex"`, `provider.sort` preserved).
    let req2 = &bodies[1];
    assert!(req2.get("temperature").is_none());
    assert!(req2.get("top_p").is_none());
    assert!(req2.get("top_k").is_none());
    assert!(req2.get("stop").is_none());
    assert_eq!(req2["max_tokens"], json!(512));
    assert_eq!(req2["service_tier"], json!("flex"));
    assert_eq!(req2["provider"]["sort"], json!("throughput"));
    assert_eq!(
        req2["messages"][0]["content"][0]["cache_control"],
        json!({ "type": "ephemeral" })
    );

    // Verify Call 3 wire JSON (non-Anthropic model gets `service_tier: "ultrafast"`, no cache_control).
    let req3 = &bodies[2];
    assert_eq!(req3["service_tier"], json!("ultrafast"));
    assert_eq!(req3["provider"]["sort"], json!("throughput"));
    assert!(req3["messages"][0]["content"].is_string());
    assert!(req3["messages"][1]["content"].is_string());

    // Verify Call 4 wire JSON (legacy `stream_turn` omits `service_tier` and preserves config defaults).
    let req4 = &bodies[3];
    assert!(req4.get("temperature").is_none());
    assert!(req4.get("top_p").is_none());
    assert!(req4.get("top_k").is_none());
    assert!(req4.get("stop").is_none());
    assert!(req4.get("service_tier").is_none());
    assert_eq!(req4["max_tokens"], json!(512));
    assert_eq!(req4["provider"]["sort"], json!("throughput"));
    assert!(req4["messages"][0]["content"].is_string());
    assert!(req4["messages"][1]["content"].is_string());
}

#[test]
fn openrouter_rejects_more_than_four_stop_sequences() {
    let config = OpenRouterConfig::new(
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-stops").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Too many stops".to_owned(),
            }],
        )],
    );
    let sampling = SamplingParams::new()
        .with_stop_sequences(vec![
            "s1".to_owned(),
            "s2".to_owned(),
            "s3".to_owned(),
            "s4".to_owned(),
            "s5".to_owned(),
        ])
        .expect("contract allows up to 16");
    let opts = ModelRequestOptions::new()
        .with_sampling(sampling)
        .expect("valid contract options");

    let err = encode_openrouter_request_with_options(
        &config,
        &plan,
        &EncodeOptions::new(1).with_request_options(&opts),
    )
    .expect_err("OpenRouter accepts at most 4 stop sequences");
    assert_eq!(
        err,
        OpenRouterError::TooManyStopSequences {
            provided: 5,
            max: 4,
        }
    );
    assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn http_and_stream_errors_convert_to_structured_sdk_provider_rejected() {
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Check ProviderRejected conversion".to_owned(),
            }],
        )],
    );

    // 1. HTTP 429 with Retry-After -> ProviderRejected { status: 429, retryable: true, retry_after }.
    let broker_429 = Arc::new(HeaderAwareScriptedBroker::default());
    broker_429.push_response(
        429,
        &[("retry-after", "9")],
        &[b"{\"error\":{\"code\":429,\"message\":\"Rate limited\"}}"],
    );
    let prov_429 = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-429").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_429) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx1, _rx1) = mpsc::channel(4);
    let err1 = ModelProvider::stream_turn(&prov_429, plan.clone(), tx1)
        .await
        .expect_err("429 must convert to ProviderRejected");
    assert!(matches!(
        err1,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(9)
    ));

    // 2. HTTP 400 with opaque message + metadata.error_type == "context_length_exceeded"
    //    -> ProviderRejected { status: 400, context_overflow: true }.
    let broker_400 = Arc::new(HeaderAwareScriptedBroker::default());
    broker_400.push_response(
        400,
        &[],
        &[
            b"{\"error\":{\"code\":400,\"message\":\"Provider returned error\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}",
        ],
    );
    let prov_400 = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-400").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_400) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx2, _rx2) = mpsc::channel(4);
    let err2 = ModelProvider::stream_turn(&prov_400, plan.clone(), tx2)
        .await
        .expect_err("400 overflow must convert to ProviderRejected");
    assert!(matches!(
        err2,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    // 3. HTTP 200 in-stream transient error (503) -> ProviderRejected { status: 503, retryable: true }.
    let broker_sse = Arc::new(HeaderAwareScriptedBroker::default());
    broker_sse.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[b"data: {\"error\":{\"code\":503,\"message\":\"Upstream temporarily unavailable\"}}\n\n"],
    );
    let prov_sse = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-sse").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_sse) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx3, _rx3) = mpsc::channel(4);
    let err3 = ModelProvider::stream_turn(&prov_sse, plan.clone(), tx3)
        .await
        .expect_err("in-stream 503 must convert to ProviderRejected");
    assert!(matches!(
        err3,
        SdkError::ProviderRejected {
            status: 503,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 4. HTTP 200 in-stream metadata.error_type == "context_length_exceeded" with generic message
    //    -> ProviderRejected { status: 400, retryable: false, context_overflow: true }.
    let broker_sse_overflow = Arc::new(HeaderAwareScriptedBroker::default());
    broker_sse_overflow.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"error\":{\"code\":400,\"message\":\"Provider returned error\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}\n\n",
        ],
    );
    let prov_sse_overflow = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-sse-overflow").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_sse_overflow) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx4, _rx4) = mpsc::channel(4);
    let err4 = ModelProvider::stream_turn(&prov_sse_overflow, plan.clone(), tx4)
        .await
        .expect_err("in-stream metadata context_length_exceeded must convert to ProviderRejected");
    assert!(matches!(
        err4,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    // 5. HTTP 200 in-stream 500 with `metadata.error_type == "server"` preserves numeric status
    //    500, retries pre-delta and recovers, and reports retryable=true when exhausted.
    let broker_500_retry = Arc::new(HeaderAwareScriptedBroker::default());
    broker_500_retry.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"error\":{\"code\":500,\"message\":\"Provider returned error\",\"metadata\":{\"error_type\":\"server\"}}}\n\n",
        ],
    );
    broker_500_retry.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"id\":\"gen-after-500-server\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ],
    );
    let prov_500_retry = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-500-server").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(2, 0)),
        Arc::clone(&broker_500_retry) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx5, _rx5) = mpsc::channel(8);
    let recovered = ModelProvider::stream_turn(&prov_500_retry, plan.clone(), tx5)
        .await
        .expect("pre-delta 500 with metadata.error_type=server must retry and recover");
    assert_eq!(
        recovered.response_id.as_deref(),
        Some("gen-after-500-server")
    );

    // Exhausted 500 with `unmapped` -> status 500, retryable: true.
    let broker_500_unmapped = Arc::new(HeaderAwareScriptedBroker::default());
    broker_500_unmapped.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"error\":{\"code\":500,\"message\":\"Provider returned error\",\"metadata\":{\"error_type\":\"unmapped\"}}}\n\n",
        ],
    );
    let prov_500_unmapped = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-500-unmapped").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_500_unmapped) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx5b, _rx5b) = mpsc::channel(4);
    let err5b = ModelProvider::stream_turn(&prov_500_unmapped, plan.clone(), tx5b)
        .await
        .expect_err("exhausted 500/unmapped must return retryable 500 ProviderRejected");
    assert!(matches!(
        err5b,
        SdkError::ProviderRejected {
            status: 500,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    // 6. Numeric `error.code` takes precedence over `metadata.error_type` for status codes:
    //    401 + `authentication` -> status 401 (non-retryable); 502 + `provider_unavailable` -> 502 (retryable).
    let broker_typed_codes = Arc::new(HeaderAwareScriptedBroker::default());
    broker_typed_codes.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"error\":{\"code\":401,\"message\":\"Invalid auth\",\"metadata\":{\"error_type\":\"authentication\"}}}\n\n",
        ],
    );
    broker_typed_codes.push_response(
        200,
        &[("content-type", "text/event-stream")],
        &[
            b"data: {\"error\":{\"code\":502,\"message\":\"Upstream down\",\"metadata\":{\"error_type\":\"provider_unavailable\"}}}\n\n",
        ],
    );
    let prov_typed = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-pr-typed").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker_typed_codes) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx6, _rx6) = mpsc::channel(4);
    let err6 = ModelProvider::stream_turn(&prov_typed, plan.clone(), tx6)
        .await
        .expect_err("401/authentication must keep status 401");
    assert!(matches!(
        err6,
        SdkError::ProviderRejected {
            status: 401,
            retryable: false,
            context_overflow: false,
            ..
        }
    ));
    let (tx7, _rx7) = mpsc::channel(4);
    let err7 = ModelProvider::stream_turn(&prov_typed, plan, tx7)
        .await
        .expect_err("502/provider_unavailable must keep status 502");
    assert!(matches!(
        err7,
        SdkError::ProviderRejected {
            status: 502,
            retryable: true,
            context_overflow: false,
            ..
        }
    ));
}

#[derive(Default)]
struct TransportScriptedBroker {
    outcomes: Mutex<VecDeque<Result<HttpBrokerStreamResponse, SdkError>>>,
    attempts: AtomicUsize,
}

#[async_trait]
impl HttpCredentialBroker for TransportScriptedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("streaming expected".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        self.outcomes
            .lock()
            .expect("lock")
            .pop_front()
            .expect("queued outcome")
    }
}

#[tokio::test]
async fn connection_lost_retries_and_recovers_while_timed_out_fails_immediately() {
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "Verify ConnectionLost vs TimedOut".to_owned(),
            }],
        )],
    );

    // 1. Pre-delta ConnectionLost retries once and succeeds.
    let (chunk_tx, chunk_rx) = mpsc::channel(4);
    chunk_tx
        .try_send(Ok(
            b"data: {\"id\":\"gen-conn-ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                .to_vec(),
        ))
        .expect("send chunk");
    drop(chunk_tx);

    let conn_broker = Arc::new(TransportScriptedBroker::default());
    conn_broker
        .outcomes
        .lock()
        .expect("lock")
        .push_back(Err(SdkError::connection_lost("peer reset before headers")));
    conn_broker
        .outcomes
        .lock()
        .expect("lock")
        .push_back(Ok(HttpBrokerStreamResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            final_url: "https://openrouter.ai/api/v1/chat/completions".to_owned(),
            redirect_count: 0,
            chunks: chunk_rx,
        }));

    let conn_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-conn-retry").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(3, 0)),
        Arc::clone(&conn_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx1, _rx1) = mpsc::channel(16);
    let turn = conn_provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect("pre-delta ConnectionLost must retry and recover");
    assert_eq!(conn_broker.attempts.load(Ordering::SeqCst), 2);
    assert_eq!(turn.response_id.as_deref(), Some("gen-conn-ok"));

    // 2. TimedOut fails immediately after 1 attempt without retrying.
    let timeout_broker = Arc::new(TransportScriptedBroker::default());
    timeout_broker
        .outcomes
        .lock()
        .expect("lock")
        .push_back(Err(SdkError::TimedOut("120s timeout".to_owned())));
    let timeout_provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-timeout").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(fast_retry_policy(4, 0)),
        Arc::clone(&timeout_broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let (tx2, _rx2) = mpsc::channel(8);
    let err = timeout_provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("TimedOut must fail without retrying");
    assert_eq!(timeout_broker.attempts.load(Ordering::SeqCst), 1);
    assert!(matches!(
        err,
        OpenRouterError::Broker(SdkError::TimedOut(_))
    ));
}

#[tokio::test(start_paused = true)]
async fn the_retry_delay_of_a_broker_rejection_is_honored() {
    let throttled = || {
        Err(SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(Duration::from_secs(17)),
            context_overflow: false,
            message: "slow down".to_owned(),
        })
    };
    let broker = Arc::new(TransportScriptedBroker::default());
    broker
        .outcomes
        .lock()
        .expect("lock")
        .extend([throttled(), throttled()]);
    let provider = OpenRouterProvider::new(
        OpenRouterConfig::new(
            "openai/gpt-4o",
            ProviderAccountAffinity::new("acct-throttled").expect("acct"),
            SecretHandleId::new("openrouter-api-key").expect("handle"),
        )
        .with_retry_policy(RetryPolicy::default().with_max_attempts(2)),
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
    )
    .expect("provider");
    let plan = make_plan(
        "openai/gpt-4o",
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: "wait".to_owned(),
            }],
        )],
    );

    let (tx, _rx) = mpsc::channel(8);
    let started = tokio::time::Instant::now();
    provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("both requests are refused");
    assert_eq!(broker.attempts.load(Ordering::SeqCst), 2);
    assert!(started.elapsed() >= Duration::from_secs(17));
}

#[test]
fn openrouter_config_retry_policy_defaults_clamps_and_roundtrips_json() {
    let config = OpenRouterConfig::new(
        "openai/gpt-4o",
        ProviderAccountAffinity::new("acct-cfg").expect("acct"),
        SecretHandleId::new("openrouter-api-key").expect("handle"),
    );
    assert_eq!(config.retry_policy, RetryPolicy::default());

    let custom_policy = RetryPolicy::default()
        .with_max_attempts(99)
        .with_base_delay(Duration::from_millis(250))
        .with_empty_completion_retries(99);
    let updated = config.clone().with_retry_policy(custom_policy);
    assert_eq!(
        updated.retry_policy.max_attempts(),
        oms_provider_support::HARD_MAX_ATTEMPTS
    );
    assert_eq!(
        updated.retry_policy.empty_completion_retries(),
        oms_provider_support::HARD_MAX_EMPTY_COMPLETION_RETRIES
    );

    // Roundtrip JSON serialization preserves retry_policy.
    let encoded = serde_json::to_string(&updated).expect("serialize");
    let decoded: OpenRouterConfig = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(decoded, updated);

    // Legacy JSON without `retry_policy` field deserializes cleanly with defaults.
    let mut legacy_val = serde_json::to_value(&config).expect("to_value");
    legacy_val
        .as_object_mut()
        .expect("object")
        .remove("retry_policy");
    let legacy_decoded: OpenRouterConfig =
        serde_json::from_value(legacy_val).expect("deserialize legacy config");
    assert_eq!(legacy_decoded.retry_policy, RetryPolicy::default());

    // Debug output prints retry_policy while continuing to redact secret_handle.
    let debug_str = format!("{updated:?}");
    assert!(debug_str.contains("retry_policy"));
    assert!(debug_str.contains("<REDACTED>"));
    assert!(!debug_str.contains("openrouter-api-key"));
}
