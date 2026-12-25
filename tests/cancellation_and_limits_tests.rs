//! Closed receivers, lost connections, image limits of a request, endpoint addresses, and error
//! codes of `oms-provider-openrouter`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage, ContentBlock,
    ContentDigest, HttpBrokerRequest, HttpBrokerResponse, MessageRole, ProviderAccountAffinity,
    ProviderRequestPlan, RunId, SecretHandleId, SessionId, TurnId,
};
use oms_provider_openrouter::{
    EncodeOptions, InMemoryImagePayloadResolver, ModelProvider, OpenRouterConfig, OpenRouterError,
    OpenRouterProvider, RetryPolicy, encode_openrouter_request_with_options,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::Value;
use tokio::sync::{Notify, mpsc};

const MIB: usize = 1024 * 1024;
const FIRST_FRAME: &[u8] =
    b"data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n";
const REPLY: &[u8] = b"data: {\"id\":\"r2\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

type BodyChunk = Result<Vec<u8>, SdkError>;

struct Reply {
    status: u16,
    content_type: &'static str,
    chunks: Vec<BodyChunk>,
}

/// Broker that answers in order and never ends a body. `None` is a request without any response.
struct OpenBodyBroker {
    replies: Mutex<VecDeque<Option<Reply>>>,
    calls: AtomicUsize,
    started: Notify,
    open_bodies: Mutex<Vec<mpsc::Sender<BodyChunk>>>,
}

impl OpenBodyBroker {
    fn new(replies: impl IntoIterator<Item = Option<Reply>>) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into_iter().collect()),
            calls: AtomicUsize::new(0),
            started: Notify::new(),
            open_bodies: Mutex::default(),
        })
    }
}

#[async_trait]
impl HttpCredentialBroker for OpenBodyBroker {
    /// Lookups of generation metadata are not streamed, and the service is always overloaded.
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Ok(HttpBrokerResponse {
            status: 503,
            headers: BTreeMap::new(),
            body: b"{\"error\":{\"code\":503,\"message\":\"overloaded\"}}".to_vec(),
            final_url: req.url,
            redirect_count: 0,
        })
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        let reply = self.replies.lock().unwrap().pop_front().unwrap();
        let Some(reply) = reply else {
            return std::future::pending().await;
        };

        let (sender, chunks) = mpsc::channel(reply.chunks.len().max(1));
        for chunk in reply.chunks {
            sender.try_send(chunk).unwrap();
        }
        self.open_bodies.lock().unwrap().push(sender);
        Ok(HttpBrokerStreamResponse {
            status: reply.status,
            headers: BTreeMap::from([("content-type".to_owned(), reply.content_type.to_owned())]),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn config_for(endpoint: &str) -> OpenRouterConfig {
    OpenRouterConfig::with_endpoint(
        endpoint,
        "openai/gpt-5",
        ProviderAccountAffinity::new("account").unwrap(),
        SecretHandleId::new("openrouter-api-key").unwrap(),
    )
}

fn config() -> OpenRouterConfig {
    config_for("https://openrouter.ai")
}

fn provider(config: OpenRouterConfig, broker: &Arc<OpenBodyBroker>) -> OpenRouterProvider {
    OpenRouterProvider::new(config, Arc::clone(broker) as Arc<dyn HttpCredentialBroker>).unwrap()
}

/// Plan with one user message for each block, oldest first.
fn plan(blocks: impl IntoIterator<Item = ContentBlock>) -> ProviderRequestPlan {
    let messages = (1..)
        .zip(blocks)
        .map(|(entry_id, block)| CanonicalMessage {
            entry_id,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![block],
            created_at_unix_ms: 1,
            injection_receipts: Vec::new(),
        })
        .collect();
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::new(1),
        model: "openai/gpt-5".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn text_plan() -> ProviderRequestPlan {
    plan([ContentBlock::Text {
        text: "hello".to_owned(),
    }])
}

/// Encode one message for each image of `sizes`, oldest first. Returns which images are sent.
fn sent_images(sizes: &[usize]) -> Vec<bool> {
    let mut resolver = InMemoryImagePayloadResolver::new();
    let blocks: Vec<ContentBlock> = (0u8..)
        .zip(sizes)
        .map(|(seed, size)| {
            let bytes = vec![seed; *size];
            let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
            resolver.insert(blob_ref.clone(), bytes);
            ContentBlock::ImageRef {
                blob_ref,
                media_type: "image/png".to_owned(),
            }
        })
        .collect();
    let options = EncodeOptions::new(1).with_image_resolver(&resolver);
    let encoded =
        encode_openrouter_request_with_options(&config(), &plan(blocks), &options).unwrap();
    let messages = encoded.body["messages"].as_array().unwrap();
    messages.iter().map(is_image).collect()
}

/// Whether `message` has an image. Otherwise it must have the placeholder text.
fn is_image(message: &Value) -> bool {
    let content = &message["content"];
    if content[0].get("image_url").is_some() {
        return true;
    }
    let placeholder = content.as_str().unwrap();
    assert!(placeholder.starts_with("[image_ref: image/png blob:"));
    false
}

#[tokio::test]
async fn a_closed_receiver_stops_a_running_request() {
    let silent_after = |status, chunk: &[u8]| {
        Some(Reply {
            status,
            content_type: "text/event-stream",
            chunks: vec![Ok(chunk.to_vec())],
        })
    };
    for reply in [
        None,
        silent_after(503, b"{\"error\":"),
        silent_after(200, FIRST_FRAME),
    ] {
        let broker = OpenBodyBroker::new([reply]);
        let provider = provider(config(), &broker);
        let (events, receiver) = mpsc::channel(4);
        let turn = tokio::time::timeout(
            Duration::from_secs(5),
            provider.stream_turn_typed(text_plan(), events),
        );
        let cancel = async {
            broker.started.notified().await;
            drop(receiver);
        };
        let (result, ()) = tokio::join!(turn, cancel);

        let error = result
            .expect("the turn must end when its receiver is dropped")
            .unwrap_err();
        assert_eq!(error, OpenRouterError::StreamReceiverClosed);
        assert_eq!(broker.calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn a_connection_lost_after_the_response_started_is_not_retried() {
    let lost = || Err(SdkError::connection_lost("reset by peer"));
    let policy = RetryPolicy::default().with_base_delay(Duration::from_millis(1));
    for (content_type, chunks) in [
        ("text/event-stream", vec![lost()]),
        ("text/event-stream", vec![Ok(FIRST_FRAME.to_vec()), lost()]),
        ("application/json", vec![Ok(b"{\"id\":".to_vec()), lost()]),
        ("", vec![lost()]),
    ] {
        let first = Reply {
            status: 200,
            content_type,
            chunks,
        };
        let second = Reply {
            status: 200,
            content_type: "text/event-stream",
            chunks: vec![Ok(REPLY.to_vec())],
        };
        let broker = OpenBodyBroker::new([Some(first), Some(second)]);
        let (events, _receiver) = mpsc::channel(8);

        let error = provider(config().with_retry_policy(policy), &broker)
            .stream_turn_typed(text_plan(), events)
            .await
            .unwrap_err();
        assert!(
            matches!(error, OpenRouterError::Broker(SdkError::ConnectionLost(_))),
            "{error:?}"
        );
        assert_eq!(broker.calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn a_request_has_only_the_newest_images_up_to_the_count_limit() {
    let mut expected = vec![false; 2];
    expected.extend([true; 20]);
    assert_eq!(sent_images(&[64; 22]), expected);
}

#[test]
fn an_image_that_does_not_fit_takes_nothing_from_older_images() {
    let sizes = [1024, 5 * MIB, 4 * MIB, 5 * MIB];
    assert_eq!(sent_images(&sizes), [true, false, true, true]);
}

#[test]
fn an_endpoint_with_a_query_or_fragment_is_refused_and_not_printed() {
    for endpoint in [
        "https://example.com/api/v1?key=hidden-value",
        "https://example.com/api/v1/chat/completions?key=hidden-value",
        "https://example.com/api/v1/chat/completions#hidden-value",
        "https://user:hidden-value@example.com/api/v1",
    ] {
        for config in [
            config_for(endpoint),
            config().with_generation_endpoint_url(endpoint),
        ] {
            let error = config.validate().unwrap_err();
            assert!(matches!(error, OpenRouterError::InvalidConfig(_)));

            let printed = format!("{error} {error:?} {config:?}");
            assert!(!printed.contains("hidden-value"), "{printed}");
        }
    }
    config_for("https://example.com/api/v1").validate().unwrap();
}

/// Error of a turn whose reply is only an error frame with `code` and `message`.
async fn stream_error(code: u32, message: &str) -> SdkError {
    let frame = format!("data: {{\"error\":{{\"code\":{code},\"message\":\"{message}\"}}}}\n\n");
    let broker = OpenBodyBroker::new([Some(Reply {
        status: 200,
        content_type: "text/event-stream",
        chunks: vec![Ok(frame.into_bytes())],
    })]);
    let provider = provider(config().with_retry_policy(RetryPolicy::no_retry()), &broker);
    let (events, _receiver) = mpsc::channel(4);
    ModelProvider::stream_turn(&provider, text_plan(), events)
        .await
        .unwrap_err()
}

#[tokio::test]
async fn error_codes_of_a_stream_keep_their_meaning() {
    // The code says that the endpoint is down, so its description is not a full context.
    let error = stream_error(
        503,
        "The endpoint with maximum context length 128000 is temporarily unavailable",
    )
    .await;
    assert!(
        matches!(
            error,
            SdkError::ProviderRejected {
                status: 503,
                retryable: true,
                context_overflow: false,
                ..
            }
        ),
        "{error:?}"
    );

    // A number that is no HTTP error status must not be reported as one.
    for code in [0, 200, 1001] {
        let error = stream_error(code, "failed").await;
        assert!(
            matches!(error, SdkError::ProviderRejected { status: 500, .. }),
            "{error:?}"
        );
    }
}

#[tokio::test]
async fn an_overloaded_generation_lookup_can_be_retried() {
    let broker = OpenBodyBroker::new([]);
    let error = provider(config(), &broker)
        .fetch_generation_stats("gen-1")
        .await
        .unwrap_err();
    assert!(matches!(
        SdkError::from(error),
        SdkError::ProviderRejected {
            status: 503,
            retryable: true,
            ..
        }
    ));
}
