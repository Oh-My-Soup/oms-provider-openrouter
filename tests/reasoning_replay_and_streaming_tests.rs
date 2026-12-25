//! Reasoning replay, memory placement and streaming of `oms-provider-openrouter`
//! (RFC-0001 §4.4 Slots 1 and 2).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId,
    CanonicalMessage, ContentBlock, ContentDigest, DeliveryState, ExecutionContextScope,
    ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LogicalCallId,
    MessageRole, MountMode, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderRequestPlan, ReplayMode, RunId, SchedulingClass, SecretHandleId, SessionId,
    SpeculationClass, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_openrouter::{
    EncodeOptions, FixedClock, OpenRouterConfig, OpenRouterError, OpenRouterProvider,
    encode_openrouter_request_with_options, is_anthropic_model, model_family,
};
use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore, RetryPolicy};
use oms_sdk::{
    HttpBrokerStreamResponse, HttpCredentialBroker, InMemoryContributionResolver, SdkError,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type Chunks = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

/// Broker that answers the requests in order and keeps their bodies.
#[derive(Default)]
struct ScriptedBroker {
    responses: Mutex<VecDeque<(u16, Chunks)>>,
    bodies: Mutex<Vec<Value>>,
}

impl ScriptedBroker {
    fn respond(&self, status: u16, chunks: &[&[u8]]) {
        let (sender, receiver) = mpsc::channel(chunks.len().max(1));
        for chunk in chunks {
            sender.try_send(Ok(chunk.to_vec())).unwrap();
        }
        self.respond_live(status, receiver);
    }

    fn respond_live(&self, status: u16, chunks: Chunks) {
        self.responses.lock().unwrap().push_back((status, chunks));
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the reply must be streamed".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.bodies
            .lock()
            .unwrap()
            .push(serde_json::from_slice(&req.body).unwrap());
        let (status, chunks) = self.responses.lock().unwrap().pop_front().unwrap();
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn message(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(entry_id),
        role,
        content,
        created_at_unix_ms: 1,
        injection_receipts: Vec::new(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: String::new(),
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

fn receipt(id: &str, placement: PromptRegion, state: DeliveryState) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(1, 0, 0),
        placement,
        ordering_key: id.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: state,
        delivered_at_unix_ms: None,
    }
}

/// Resolver whose text for each receipt is the ID of the receipt.
fn resolver(receipts: &[InjectionReceipt]) -> Arc<InMemoryContributionResolver> {
    let mut resolver = InMemoryContributionResolver::new();
    for receipt in receipts {
        resolver.insert(
            receipt.rendered_content_ref.clone(),
            receipt.injection_id.as_str(),
        );
    }
    Arc::new(resolver)
}

/// One receipt per region, from the last region to the first.
fn receipts_of_every_region() -> Vec<InjectionReceipt> {
    [
        ("compaction", PromptRegion::CompactionEpoch),
        ("tail", PromptRegion::VolatileTail),
        ("recall", PromptRegion::TurnLocalRecall),
        ("history", PromptRegion::HistoricalExchanges),
        ("memory", PromptRegion::SessionStartMemory),
        ("tools", PromptRegion::ToolDefs),
        ("rules", PromptRegion::SystemInstructions),
    ]
    .into_iter()
    .map(|(id, region)| receipt(id, region, DeliveryState::Frozen))
    .collect()
}

/// Take the events that arrived. The time of the acknowledgement is set to 0, because it differs
/// between runs.
fn drain(receiver: &mut mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => {
                ProviderEvent::RequestAcknowledged {
                    response_id,
                    acknowledged_at_unix_ms: 0,
                }
            }
            event => event,
        })
        .collect()
}
fn tool_call(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: format!("tool_{number}"),
        arguments_json: json!({}),
    })
}

fn tool_result(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        tool_name: format!("tool_{number}"),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text(format!("result {number}")),
        },
    })
}
const FIRST_TEXT_END: &str = "東京🦀\"}}]}\n\n";
const REPLY: &str = concat!(
    ": keepalive\n\n",
    "data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"content\":\"東京🦀\"}}]}\n\n",
    "data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",",
    "\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: [DONE]\n\n",
);

fn config(model: &str) -> OpenRouterConfig {
    OpenRouterConfig::new(
        model,
        ProviderAccountAffinity::new("account").unwrap(),
        SecretHandleId::new("openrouter-api-key").unwrap(),
    )
}

fn provider(broker: &Arc<ScriptedBroker>) -> OpenRouterProvider {
    provider_for("anthropic/claude-sonnet-4", broker)
}

fn provider_for(model: &str, broker: &Arc<ScriptedBroker>) -> OpenRouterProvider {
    let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(broker) as _;
    OpenRouterProvider::new(config(model), broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1)))
}

/// Reply with a signed block whose text and signature arrive separately, an encrypted block and
/// text, from `model`.
fn reasoning_reply(number: u64, model: &str) -> String {
    [
        json!({"reasoning_details": [
            {"type": "reasoning.text", "index": 0, "text": "think", "format": "anthropic-claude-v1"}
        ]}),
        json!({"reasoning_details": [
            {"type": "reasoning.text", "index": 0, "signature": format!("sig {number}")}
        ]}),
        json!({"reasoning_details": [
            {"type": "reasoning.encrypted", "index": 1, "data": "opaque"}
        ]}),
        json!({"content": format!("answer {number}")}),
    ]
    .into_iter()
    .map(|delta| {
        let chunk = json!({"id": "r1", "model": model, "choices": [{"delta": delta}]});
        format!("data: {chunk}\n\n")
    })
    .chain(["data: [DONE]\n\n".to_owned()])
    .collect()
}

fn read_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "read".to_owned(),
        description: "Read a file".to_owned(),
        input_schema_json: json!({"type": "object"}),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn details(number: u64) -> Value {
    json!([
        {
            "type": "reasoning.text",
            "index": 0,
            "text": "think",
            "format": "anthropic-claude-v1",
            "signature": format!("sig {number}"),
        },
        {"type": "reasoning.encrypted", "index": 1, "data": "opaque"},
    ])
}

/// Three user questions to Claude, where the first two have an answer from `model` with reasoning.
async fn conversation(model: &str) -> (ProviderRequestPlan, Arc<InMemoryReplayPayloadStore>) {
    conversation_with("anthropic/claude-sonnet-4", [model, model]).await
}

/// Three user questions to `requested`, where the first two have an answer with reasoning from
/// the models in `answered`.
async fn conversation_with(
    requested: &str,
    answered: [&str; 2],
) -> (ProviderRequestPlan, Arc<InMemoryReplayPayloadStore>) {
    conversation_with_recall(requested, answered, &[]).await
}

/// Like [`conversation_with`], where the second question has `recall`.
async fn conversation_with_recall(
    requested: &str,
    answered: [&str; 2],
    recall: &[InjectionReceipt],
) -> (ProviderRequestPlan, Arc<InMemoryReplayPayloadStore>) {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let mut messages = vec![message(1, MessageRole::User, vec![text("question 1")])];
    let mut attachments = Vec::new();
    for (number, model) in (1..).zip(answered) {
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(200, &[reasoning_reply(number, model).as_bytes()]);
        let (events, _received) = mpsc::channel(64);
        let reply_id = number * 2;
        let mut request = plan(reply_id, messages.clone());
        request.replay_attachments.clone_from(&attachments);
        if number == 2 {
            request.rendered_contributions = recall.to_vec();
        }
        let turn = provider_for(requested, &broker)
            .with_contribution_resolver(resolver(recall))
            .with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>)
            .stream_turn_typed(request, events)
            .await
            .unwrap();
        attachments.extend(turn.replay_attachments);
        messages.push(message(
            reply_id,
            MessageRole::Assistant,
            turn.assistant_content,
        ));
        messages.push(message(reply_id + 1, MessageRole::User, vec![text("next")]));
    }
    let mut request = plan(6, messages);
    request.replay_attachments = attachments;
    (request, store)
}

fn encode(
    model: &str,
    request: &ProviderRequestPlan,
    store: &InMemoryReplayPayloadStore,
) -> Vec<Value> {
    let options = EncodeOptions::new(1).with_replay_store(store);
    let encoded =
        encode_openrouter_request_with_options(&config(model), request, &options).unwrap();
    encoded.body["messages"].as_array().unwrap().clone()
}

#[tokio::test]
async fn reasoning_details_return_with_the_reply_they_came_with() {
    let (request, store) = conversation("anthropic/claude-sonnet-4").await;
    assert!(
        request
            .replay_attachments
            .iter()
            .all(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
    );
    let messages = encode("anthropic/claude-opus-4", &request, &store);
    assert_eq!(messages[1]["content"], "answer 1");
    assert_eq!(messages[1]["reasoning_details"], details(1));
    assert_eq!(messages[3]["content"], "answer 2");
    assert_eq!(messages[3]["reasoning_details"], details(2));
    assert!(messages[1].get("reasoning").is_none());
}

#[tokio::test]
async fn reasoning_details_are_not_sent_to_another_model_family_or_account() {
    let (mut request, store) = conversation("anthropic/claude-sonnet-4").await;
    let has_details = |messages: &[Value]| {
        messages
            .iter()
            .any(|message| message.get("reasoning_details").is_some())
    };
    assert!(!has_details(&encode("openai/gpt-5", &request, &store)));

    for attachment in &mut request.replay_attachments {
        attachment.compatibility_key.account_scope = ProviderAccountAffinity::new("other").unwrap();
    }
    assert!(!has_details(&encode(
        "anthropic/claude-sonnet-4",
        &request,
        &store
    )));
}

#[tokio::test]
async fn reasoning_of_a_fallback_model_is_not_replayed() {
    let (request, store) = conversation("google/gemini-2.5-pro").await;
    assert!(
        request
            .replay_attachments
            .iter()
            .all(|attachment| attachment.replay_mode == ReplayMode::CorrelationMetadata)
    );
    let messages = encode("anthropic/claude-sonnet-4", &request, &store);
    assert!(messages[1].get("reasoning_details").is_none());
}

#[tokio::test]
async fn a_changed_payload_is_rejected_and_a_missing_one_is_left_out() {
    let (request, store) = conversation("anthropic/claude-sonnet-4").await;
    let empty = InMemoryReplayPayloadStore::new();
    let messages = encode("anthropic/claude-sonnet-4", &request, &empty);
    assert!(messages[1].get("reasoning_details").is_none());

    store.store_bytes(
        request.replay_attachments[0].payload_ref.clone(),
        b"{}".to_vec(),
    );
    let options = EncodeOptions::new(1).with_replay_store(store.as_ref());
    let error = encode_openrouter_request_with_options(
        &config("anthropic/claude-sonnet-4"),
        &request,
        &options,
    )
    .unwrap_err();
    assert!(matches!(error, OpenRouterError::ReplayIntegrity(_)));
}

#[test]
fn only_system_instructions_have_the_system_role() {
    let mut request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    request.rendered_contributions = receipts_of_every_region();
    let config = config("openai/gpt-5");
    let error = encode_openrouter_request_with_options(&config, &request, &EncodeOptions::new(1))
        .unwrap_err();
    assert!(matches!(error, OpenRouterError::UnresolvedContribution(_)));

    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new(1).with_contribution_resolver(resolver.as_ref());
    let encoded = encode_openrouter_request_with_options(&config, &request, &options).unwrap();
    let messages = encoded.body["messages"].as_array().unwrap();
    let sent: Vec<(&str, &str)> = messages
        .iter()
        .map(|item| {
            (
                item["role"].as_str().unwrap(),
                item["content"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        sent,
        [
            ("system", "rules"),
            ("user", "tools"),
            ("user", "memory"),
            ("user", "history"),
            ("user", "compaction"),
            ("user", "recall"),
            ("user", "tail"),
            ("user", "hi"),
        ]
    );
}

#[test]
fn model_rules_give_the_family_and_cache_control() {
    for (model, family, has_cache_control) in [
        ("anthropic/claude-opus-4:beta", "anthropic", true),
        ("~anthropic/claude-sonnet-latest", "anthropic", true),
        ("Claude-3-7-sonnet", "anthropic", true),
        ("openai/gpt-5", "gpt-5", false),
        ("openai/gpt-5-2025-08-07", "gpt-5", false),
        ("gpt-5-20250807", "gpt-5", false),
        ("openai/gpt-5-mini", "gpt-5-mini", false),
        (
            "google/gemini-2.5-pro-preview-05-06",
            "gemini-2.5-pro-preview-05-06",
            false,
        ),
        ("deepseek/deepseek-r1:free", "deepseek-r1", false),
        ("openrouter/auto", "openrouter/auto", false),
        ("~openai/gpt-latest", "~openai/gpt-latest", false),
    ] {
        assert_eq!(model_family(model), family);
        assert_eq!(is_anthropic_model(model), has_cache_control, "{model}");
    }
}

#[tokio::test]
async fn text_arrives_before_the_reply_is_complete() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, receiver) = mpsc::channel(4);
    broker.respond_live(200, receiver);
    let provider = provider(&broker);
    let (events, mut event_stream) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let turn = tokio::spawn(async move { provider.stream_turn_typed(request, events).await });

    let (first, rest) = REPLY.split_at(REPLY.find(FIRST_TEXT_END).unwrap() + FIRST_TEXT_END.len());
    chunks.send(Ok(first.as_bytes().to_vec())).await.unwrap();
    loop {
        let event = event_stream
            .recv()
            .await
            .expect("the text comes before the end");
        if matches!(event, ProviderEvent::TextDelta { .. }) {
            break;
        }
    }

    chunks.send(Ok(rest.as_bytes().to_vec())).await.unwrap();
    drop(chunks);
    turn.await.unwrap().unwrap();
}

#[tokio::test]
async fn the_reply_does_not_depend_on_where_the_chunks_end() {
    let mut expected = None;
    for position in 0..=REPLY.len() {
        let (start, end) = REPLY.as_bytes().split_at(position);
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(200, &[start, end]);
        let (events, mut received) = mpsc::channel(64);
        let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
        let turn = provider(&broker)
            .stream_turn_typed(request, events)
            .await
            .unwrap();
        let reply = (turn, drain(&mut received));
        assert_eq!(
            *expected.get_or_insert_with(|| reply.clone()),
            reply,
            "{position}"
        );
    }
    let (turn, _) = expected.unwrap();
    assert_eq!(turn.tool_calls.len(), 1);
    assert!(turn.assistant_content.contains(&text("東京🦀")));
}

#[tokio::test]
async fn a_broken_transfer_is_an_error() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, receiver) = mpsc::channel(1);
    chunks
        .try_send(Err(SdkError::Internal("connection reset".to_owned())))
        .unwrap();
    broker.respond_live(200, receiver);
    let (events, _received) = mpsc::channel(8);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let error = provider(&broker)
        .stream_turn_typed(request, events)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("connection reset"), "{error}");
}

/// A finished exchange of a provider without native call IDs.
fn foreign_history() -> Vec<CanonicalMessage> {
    vec![
        message(1, MessageRole::User, vec![text("hi")]),
        message(2, MessageRole::Assistant, vec![tool_call(9, None)]),
        message(3, MessageRole::Tool, vec![tool_result(9, None)]),
    ]
}

#[test]
fn history_without_native_ids_gets_the_same_id_in_call_and_result() {
    let mut request = plan(4, foreign_history());
    let config = config("openai/gpt-5");
    let options = EncodeOptions::new(1);
    let encoded = encode_openrouter_request_with_options(&config, &request, &options).unwrap();
    let messages = &encoded.body["messages"];
    assert_eq!(messages[1]["tool_calls"][0]["id"], "oms_call_9");
    assert_eq!(messages[2]["tool_call_id"], "oms_call_9");

    request.messages.push(message(
        4,
        MessageRole::Assistant,
        vec![tool_call(10, Some("oms_call_9"))],
    ));
    assert!(matches!(
        encode_openrouter_request_with_options(&config, &request, &options),
        Err(OpenRouterError::MalformedNativeCorrelation { .. })
    ));
}

/// The contents of a request with a finished run before the last question, and `recall` for it.
fn contents_with(recall: &str) -> Vec<Value> {
    let mut request = plan(
        3,
        vec![
            message(1, MessageRole::User, vec![text("old question")]),
            message(2, MessageRole::Assistant, vec![text("old answer")]),
            message(3, MessageRole::User, vec![text("question")]),
        ],
    );
    request.rendered_contributions = vec![
        receipt(recall, PromptRegion::TurnLocalRecall, DeliveryState::Frozen),
        receipt(
            "memory",
            PromptRegion::SessionStartMemory,
            DeliveryState::Frozen,
        ),
    ];
    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new(1).with_contribution_resolver(resolver.as_ref());
    let encoded =
        encode_openrouter_request_with_options(&config("openai/gpt-5"), &request, &options)
            .unwrap();
    encoded.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["content"].clone())
        .collect()
}

#[test]
fn a_new_recall_leaves_the_older_history_unchanged() {
    assert_eq!(
        contents_with("recall-1"),
        [
            "memory",
            "old question",
            "old answer",
            "recall-1",
            "question"
        ]
    );
    assert_eq!(
        contents_with("recall-1")[..3],
        contents_with("recall-2")[..3]
    );
}

/// For each request of `broker`, how many messages have `reasoning_details`.
fn details_per_request(broker: &ScriptedBroker) -> Vec<usize> {
    let bodies = broker.bodies.lock().unwrap();
    bodies
        .iter()
        .map(|body| {
            let messages = body["messages"].as_array().unwrap();
            messages
                .iter()
                .filter(|message| message.get("reasoning_details").is_some())
                .count()
        })
        .collect()
}

const REFUSED: &[u8] = b"{\"error\":{\"code\":400,\"message\":\"Provider returned error\"}}";
const REFUSED_TYPED: &[u8] = b"{\"error\":{\"code\":400,\"message\":\"Provider returned error\",\"metadata\":{\"error_type\":\"invalid_request\"}}}";

#[tokio::test]
async fn refused_reasoning_is_left_out_of_a_second_request_and_of_later_ones() {
    let (request, store) = conversation("anthropic/claude-sonnet-4").await;
    let stream_error = [
        b": OPENROUTER PROCESSING\n\ndata: ".as_slice(),
        REFUSED,
        b"\n\n",
    ]
    .concat();
    let typed_stream_error = [
        b": OPENROUTER PROCESSING\n\ndata: ".as_slice(),
        REFUSED_TYPED,
        b"\n\n",
    ]
    .concat();
    for (status, refusal) in [
        (400, REFUSED),
        (404, REFUSED),
        (200, stream_error.as_slice()),
        (200, typed_stream_error.as_slice()),
    ] {
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(status, &[refusal]);
        broker.respond(200, &[REPLY.as_bytes()]);
        broker.respond(200, &[REPLY.as_bytes()]);
        let provider =
            provider(&broker).with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>);
        for _ in 0..2 {
            let (events, _received) = mpsc::channel(32);
            provider
                .stream_turn_typed(request.clone(), events)
                .await
                .unwrap();
        }
        assert_eq!(details_per_request(&broker), [2, 0, 0], "{status}");
    }
}

#[tokio::test]
async fn reasoning_details_fallback_shares_ack_tracker_and_retry_budget() {
    let (request, store) = conversation("anthropic/claude-sonnet-4").await;
    let fast_policy = |max_attempts: u32| {
        RetryPolicy::default()
            .with_max_attempts(max_attempts)
            .with_base_delay(Duration::from_millis(1))
            .with_max_delay(Duration::from_millis(5))
            .with_max_total_wait(Duration::from_secs(1))
            .with_empty_completion_retries(0)
    };

    // Scenario A: first attempt sends an acknowledging chunk then a pre-delta 502 error,
    // its retry gets HTTP 400 (refused reasoning), and the reasoning-stripped fallback
    // succeeds. `RequestAcknowledged` must be emitted exactly once across the entire turn.
    let ack_then_502 = concat!(
        "data: {\"id\":\"ack-first\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        "data: {\"error\":{\"code\":502,\"message\":\"Upstream bad gateway\"}}\n\n",
    );
    let broker_ack = Arc::new(ScriptedBroker::default());
    broker_ack.respond(200, &[ack_then_502.as_bytes()]);
    broker_ack.respond(400, &[REFUSED]);
    broker_ack.respond(200, &[REPLY.as_bytes()]);
    let provider_ack = OpenRouterProvider::new(
        config("anthropic/claude-sonnet-4").with_retry_policy(fast_policy(3)),
        Arc::clone(&broker_ack) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1)))
    .with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>);

    let (tx_ack, mut rx_ack) = mpsc::channel(32);
    provider_ack
        .stream_turn_typed(request.clone(), tx_ack)
        .await
        .expect("fallback should succeed after pre-delta 502 and 400");
    let events_ack = drain(&mut rx_ack);
    let ack_ids: Vec<Option<String>> = events_ack
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ack_ids, vec![Some("ack-first".to_owned())]);
    assert_eq!(details_per_request(&broker_ack), [2, 2, 0]);

    // Scenario B: with `max_attempts = 2` (1 transient retry total), consuming that transient
    // retry before the 400 leaves 0 transient retries for the reasoning-stripped fallback,
    // so a 503 on the fallback fails immediately instead of starting a fresh retry budget.
    let broker_budget = Arc::new(ScriptedBroker::default());
    broker_budget.respond(
        502,
        &[b"{\"error\":{\"code\":502,\"message\":\"bad gateway\"}}"],
    );
    broker_budget.respond(400, &[REFUSED]);
    broker_budget.respond(
        503,
        &[b"{\"error\":{\"code\":503,\"message\":\"unavailable\"}}"],
    );
    let provider_budget = OpenRouterProvider::new(
        config("anthropic/claude-sonnet-4").with_retry_policy(fast_policy(2)),
        Arc::clone(&broker_budget) as Arc<dyn HttpCredentialBroker>,
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1)))
    .with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>);

    let (tx_budget, _rx_budget) = mpsc::channel(32);
    let err = provider_budget
        .stream_turn_typed(request, tx_budget)
        .await
        .expect_err("fallback must not receive a fresh transient retry budget");
    assert!(matches!(
        err,
        OpenRouterError::HttpStatus { status: 503, .. }
    ));
    assert_eq!(details_per_request(&broker_budget), [2, 2, 0]);
}

#[tokio::test]
async fn an_error_that_is_not_about_reasoning_is_returned() {
    let (request, store) = conversation("anthropic/claude-sonnet-4").await;
    let send = |request: ProviderRequestPlan, statuses: &'static [u16]| {
        let broker = Arc::new(ScriptedBroker::default());
        for status in statuses {
            broker.respond(*status, &[REFUSED]);
        }
        let provider =
            provider(&broker).with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>);
        async move {
            let (events, _received) = mpsc::channel(32);
            let error = provider
                .stream_turn_typed(request, events)
                .await
                .unwrap_err();
            assert!(matches!(error, OpenRouterError::HttpStatus { .. }));
            details_per_request(&broker)
        }
    };
    // The second refusal ends the turn.
    assert_eq!(send(request.clone(), &[400, 400]).await, [2, 0]);
    assert_eq!(send(request, &[401]).await, [2]);
    let without_reasoning = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    assert_eq!(send(without_reasoning, &[400]).await, [0]);
}

#[tokio::test]
async fn a_reply_with_only_reasoning_is_not_sent() {
    let (mut request, store) = conversation("anthropic/claude-sonnet-4").await;
    request.messages[3]
        .content
        .retain(|block| matches!(block, ContentBlock::Reasoning { .. }));
    let messages = encode("anthropic/claude-sonnet-4", &request, &store);
    let roles: Vec<&Value> = messages.iter().map(|message| &message["role"]).collect();
    assert_eq!(roles, ["user", "assistant", "user", "user"]);
    assert_eq!(messages[1]["reasoning_details"], details(1));

    let config = config("anthropic/claude-sonnet-4").with_strip_thinking_history(false);
    let options = EncodeOptions::new(1).with_replay_store(store.as_ref());
    let encoded = encode_openrouter_request_with_options(&config, &request, &options).unwrap();
    assert_eq!(encoded.body["messages"][3]["reasoning"], "think");
    assert!(
        encoded.body["messages"][3]
            .get("reasoning_details")
            .is_none()
    );
}

#[tokio::test]
async fn reasoning_behind_a_router_goes_back_to_the_model_that_answered_last() {
    let claude = "anthropic/claude-sonnet-4";
    for router in ["openrouter/auto", "~openai/gpt-latest"] {
        let (request, store) = conversation_with(router, [claude, claude]).await;
        let messages = encode(router, &request, &store);
        assert_eq!(messages[1]["reasoning_details"], details(1));
        assert_eq!(messages[3]["reasoning_details"], details(2));

        let (request, store) = conversation_with(router, [claude, "openai/gpt-5"]).await;
        let messages = encode(router, &request, &store);
        assert!(messages[1].get("reasoning_details").is_none());
        assert_eq!(messages[3]["reasoning_details"], details(2));

        // Claude answered after the details of the other model, which are not sent any more.
        let (request, store) = conversation_with(router, ["openai/gpt-5", claude]).await;
        let messages = encode(router, &request, &store);
        assert!(messages[1].get("reasoning_details").is_none());
        assert!(messages[3].get("reasoning_details").is_none());
    }
}

#[tokio::test]
async fn encrypted_reasoning_stays_with_its_model() {
    let answered = ["openai/gpt-5-2025-08-07", "openai/gpt-5"];
    let (request, store) = conversation_with("openai/gpt-5", answered).await;
    let same_model = encode("openai/gpt-5", &request, &store);
    assert_eq!(same_model[1]["reasoning_details"], details(1));
    let other_model = encode("openai/gpt-5-mini", &request, &store);
    assert!(other_model[1].get("reasoning_details").is_none());
}

#[test]
fn an_invented_id_of_an_old_ollama_session_is_replaced_in_call_and_result() {
    let mut messages = foreign_history();
    messages[1].content = vec![tool_call(9, Some("ollama-call-0"))];
    messages[2].content = vec![tool_result(9, Some("ollama-call-0"))];
    let encoded = encode_openrouter_request_with_options(
        &config("openai/gpt-5"),
        &plan(4, messages),
        &EncodeOptions::new(1),
    )
    .unwrap();
    let messages = &encoded.body["messages"];
    assert_eq!(messages[1]["tool_calls"][0]["id"], "oms_call_9");
    assert_eq!(messages[2]["tool_call_id"], "oms_call_9");
}

#[tokio::test]
async fn claude_reasoning_is_left_out_after_other_content_than_it_was_made_with() {
    let claude = "anthropic/claude-sonnet-4";
    let recall = [receipt(
        "recall",
        PromptRegion::TurnLocalRecall,
        DeliveryState::Frozen,
    )];
    let (mut request, store) = conversation_with_recall(claude, [claude, claude], &recall).await;

    // The next run no longer has the recall that the second reply was made with.
    let messages = encode(claude, &request, &store);
    assert_eq!(messages[1]["reasoning_details"], details(1));
    assert_eq!(messages[3]["content"], "answer 2");
    assert!(messages[3].get("reasoning_details").is_none());

    // During the run it stays in place.
    let mut same_run = request.clone();
    same_run.messages.truncate(4);
    same_run.rendered_contributions = recall.to_vec();
    let resolver = resolver(&recall);
    let options = EncodeOptions::new(1)
        .with_replay_store(store.as_ref())
        .with_contribution_resolver(resolver.as_ref());
    let encoded =
        encode_openrouter_request_with_options(&config(claude), &same_run, &options).unwrap();
    assert_eq!(encoded.body["messages"][2]["content"], "recall");
    assert_eq!(encoded.body["messages"][4]["reasoning_details"], details(2));

    // Cache breakpoints move and do not count, but changed instructions do.
    let options = EncodeOptions::new(1).with_replay_store(store.as_ref());
    let cached = config(claude).with_anthropic_cache_control(true);
    let encoded = encode_openrouter_request_with_options(&cached, &request, &options).unwrap();
    assert_eq!(encoded.sent_reasoning.len(), 1);
    let instructed = config(claude).with_instructions_override("new rules");
    let encoded = encode_openrouter_request_with_options(&instructed, &request, &options).unwrap();
    assert_eq!(encoded.sent_reasoning, []);

    request.tools = vec![read_tool()];
    let messages = encode(claude, &request, &store);
    assert!(messages[1].get("reasoning_details").is_none());
}

#[tokio::test]
async fn reasoning_that_is_not_tied_to_its_request_survives_a_recall() {
    let model = "openai/gpt-5";
    let recall = [receipt(
        "recall",
        PromptRegion::TurnLocalRecall,
        DeliveryState::Frozen,
    )];
    let (request, store) = conversation_with_recall(model, [model, model], &recall).await;
    let messages = encode(model, &request, &store);
    assert_eq!(messages[1]["reasoning_details"], details(1));
    assert_eq!(messages[3]["reasoning_details"], details(2));
}

#[tokio::test]
async fn the_second_request_has_no_reasoning_at_all() {
    let claude = "anthropic/claude-sonnet-4";
    let (mut request, store) = conversation(claude).await;
    // The second reply was made without the details of the first one, so they are not sent
    // together, but would match once the first ones are gone.
    let alone = {
        let second_turn = plan(4, request.messages[..3].to_vec());
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(200, &[reasoning_reply(2, claude).as_bytes()]);
        let (events, _received) = mpsc::channel(64);
        let turn = provider(&broker)
            .with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>)
            .stream_turn_typed(second_turn, events)
            .await
            .unwrap();
        turn.replay_attachments
    };
    request.replay_attachments.truncate(1);
    request.replay_attachments.extend(alone);

    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(400, &[REFUSED]);
    broker.respond(200, &[REPLY.as_bytes()]);
    let (events, _received) = mpsc::channel(32);
    provider(&broker)
        .with_replay_store(store as Arc<dyn ReplayPayloadStore>)
        .stream_turn_typed(request, events)
        .await
        .unwrap();
    assert_eq!(details_per_request(&broker), [1, 0]);
}

fn sse_frames(frames: &[Value]) -> String {
    let frames: Vec<String> = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    frames.concat()
}

/// Run one turn whose reply is `frames` and then the end of the connection.
async fn run_frames(frames: &[Value]) -> (Result<Vec<Value>, String>, Vec<ProviderEvent>) {
    run_body(&sse_frames(frames)).await
}

async fn run_body(body: &str) -> (Result<Vec<Value>, String>, Vec<ProviderEvent>) {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(200, &[body.as_bytes()]);
    let (sender, mut events) = mpsc::channel(64);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let arguments = provider(&broker)
        .stream_turn_typed(request, sender)
        .await
        .map(|turn| {
            turn.tool_calls
                .into_iter()
                .map(|call| call.arguments_json)
                .collect()
        })
        .map_err(|error| error.to_string());
    (arguments, drain(&mut events))
}

fn call_frame(arguments: &str, finish_reason: Option<&str>) -> Value {
    json!({"id": "gen-1", "choices": [{
        "delta": {"tool_calls": [{
            "index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": arguments}
        }]},
        "finish_reason": finish_reason
    }]})
}

fn has_finished(events: &[ProviderEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )
    })
}

#[tokio::test]
async fn a_stream_that_ends_too_early_is_an_error() {
    // The arguments of the call were still to come, so it must not run without any.
    let (result, events) = run_frames(&[call_frame("", None)]).await;
    let error = result.unwrap_err();
    assert!(error.contains("ended before a finish reason"), "{error}");
    assert!(!has_finished(&events));

    // A finish reason is enough. `[DONE]` can be missing.
    let (result, _) = run_frames(&[call_frame("{}", Some("tool_calls"))]).await;
    assert_eq!(result, Ok(vec![json!({})]));
}

#[tokio::test]
async fn a_call_that_the_token_limit_cut_off_does_not_run() {
    for arguments in ["", "{\"path\":"] {
        let (result, events) = run_frames(&[call_frame(arguments, Some("length"))]).await;
        let error = result.unwrap_err();
        assert!(error.contains("inside the arguments"), "{error}");
        assert!(!has_finished(&events));
    }

    // The limit came after the last call was complete.
    let (result, _) = run_frames(&[call_frame("{\"n\":1}", Some("length"))]).await;
    assert_eq!(result, Ok(vec![json!({"n": 1})]));
}

#[tokio::test]
async fn a_reply_without_a_finish_reason_runs_only_complete_calls() {
    let run = async |frames: &[Value]| {
        let body = sse_frames(frames) + "data: [DONE]\n\n";
        run_body(&body).await
    };
    let mut second = call_frame("{}", None);
    second["choices"][0]["delta"]["tool_calls"][0]["index"] = json!(1);
    second["choices"][0]["delta"]["tool_calls"][0]["id"] = json!("call_2");
    for frames in [
        vec![call_frame("", None)],
        vec![call_frame("", None), second],
    ] {
        let (result, events) = run(&frames).await;
        let error = result.unwrap_err();
        assert!(error.contains("inside the arguments"), "{error}");
        assert!(!has_finished(&events));
    }

    // Complete arguments need no finish reason, and empty ones count when there is one.
    for frame in [call_frame("{}", None), call_frame("", Some("tool_calls"))] {
        let (result, _) = run(&[frame]).await;
        assert_eq!(result, Ok(vec![json!({})]));
    }
}
