//! Digest of everything that a request sends before a reply.

use oms_contracts::ContentDigest;
use serde::Serialize;
use serde_json::Value;

use crate::error::OpenRouterError;

/// Running digest of the tools and the messages.
///
/// Cache breakpoints do not count, so the digest is taken before they are set. Each message is
/// hashed once, on top of the digest before it.
pub(super) struct PrefixDigest {
    digest: ContentDigest,
    message_count: usize,
    buffer: Vec<u8>,
}

impl PrefixDigest {
    pub(super) fn new(tools: &[Value]) -> Result<Self, OpenRouterError> {
        let mut buffer = Vec::new();
        write_json(&mut buffer, &tools)?;
        Ok(Self {
            digest: ContentDigest::sha256_of(&buffer),
            message_count: 0,
            buffer,
        })
    }

    /// Add the messages after the ones that were added before, and return the digest.
    pub(super) fn add_messages(
        &mut self,
        messages: &[Value],
    ) -> Result<&ContentDigest, OpenRouterError> {
        for message in messages.iter().skip(self.message_count) {
            self.buffer.clear();
            self.buffer
                .extend_from_slice(self.digest.as_hex().as_bytes());
            write_json(&mut self.buffer, message)?;
            self.digest = ContentDigest::sha256_of(&self.buffer);
        }
        self.message_count = messages.len();
        Ok(&self.digest)
    }
}

fn write_json(buffer: &mut Vec<u8>, value: &impl Serialize) -> Result<(), OpenRouterError> {
    serde_json::to_writer(buffer, value).map_err(|error| OpenRouterError::Json(error.to_string()))
}
