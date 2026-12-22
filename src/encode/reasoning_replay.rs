//! Lookup of the `reasoning_details` that belong to earlier replies.

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, MessageRole, ProviderRequestPlan, ReplayCompatibilityKey,
    ReplayMode, TurnId,
};
use oms_provider_support::{ReplayPayloadStore, load_verified_payload};
use serde_json::Value;

use crate::{config::PROVIDER_MODULE_ID, error::OpenRouterError, parse::OpenRouterReplayPayload};

/// `reasoning_details` that a request sends back.
#[derive(Default)]
pub(super) struct StoredReasoning {
    replies: HashMap<usize, StoredReply>,
}

struct StoredReply {
    payload_ref: BlobRef,
    details: Vec<Value>,
    response_family: Option<String>,
}

impl StoredReasoning {
    /// Take the details of the assistant message at `index`, and add their payload to `sent`.
    pub(super) fn take(&mut self, index: usize, sent: &mut Vec<BlobRef>) -> Option<Vec<Value>> {
        let reply = self.replies.remove(&index)?;
        sent.push(reply.payload_ref);
        Some(reply.details)
    }
}

/// Find the stored `reasoning_details` of the assistant messages in `plan`.
///
/// Attachments of another provider, account, endpoint or model family are skipped, and so are
/// `refused` payloads and payloads that are not in the store. Behind a router, only the details
/// from the model that answered last are kept, because reasoning does not go from one model to
/// another.
pub(super) fn find_reasoning_details(
    plan: &ProviderRequestPlan,
    compatibility_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
    refused: Option<&HashSet<BlobRef>>,
) -> Result<StoredReasoning, OpenRouterError> {
    let mut stored = StoredReasoning::default();
    let Some(store) = replay_store else {
        return Ok(stored);
    };
    for attachment in &plan.replay_attachments {
        if attachment.replay_mode != ReplayMode::SignedBlock
            || attachment.owner.as_str() != PROVIDER_MODULE_ID
            || attachment.compatibility_key != *compatibility_key
            || refused.is_some_and(|refused| refused.contains(&attachment.payload_ref))
        {
            continue;
        }
        let Some(bytes) = load_verified_payload(store, &attachment.payload_ref)? else {
            continue;
        };
        let payload: OpenRouterReplayPayload = serde_json::from_slice(&bytes)
            .map_err(|error| OpenRouterError::Json(error.to_string()))?;
        if let Some(index) =
            find_reply(&plan.messages, &attachment.covered_entries, payload.turn_id)
        {
            stored.replies.insert(
                index,
                StoredReply {
                    payload_ref: attachment.payload_ref.clone(),
                    details: payload.reasoning_details,
                    response_family: payload.response_family,
                },
            );
        }
    }

    let last_family = stored
        .replies
        .iter()
        .max_by_key(|(index, _)| **index)
        .and_then(|(_, reply)| reply.response_family.clone());
    stored
        .replies
        .retain(|_, reply| reply.response_family == last_family);
    Ok(stored)
}

/// Index of the reply to the request with `covered_entries`: the assistant message of the turn,
/// else the one directly after the last covered entry.
fn find_reply(
    messages: &[CanonicalMessage],
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    let is_reply = |message: &CanonicalMessage| message.role == MessageRole::Assistant;
    let after_request = covered_entries
        .last()
        .and_then(|entry_id| {
            messages
                .iter()
                .position(|message| message.entry_id == *entry_id)
        })
        .map(|index| index + 1);
    messages
        .iter()
        .enumerate()
        .skip(after_request.unwrap_or(0))
        .find(|(_, message)| is_reply(message) && message.turn_id == turn_id)
        .map(|(index, _)| index)
        .or_else(|| after_request.filter(|index| messages.get(*index).is_some_and(is_reply)))
}
