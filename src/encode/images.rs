//! Choice and encoding of the images that fit into one request.

use std::collections::HashMap;

use oms_contracts::{BlobRef, CanonicalMessage, ContentBlock, MessageRole};
use oms_provider_support::media::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadResolver, MAX_INLINE_IMAGE_BYTES,
    resolve_and_encode_image_ref_with_limit,
};

use crate::error::OpenRouterError;

/// Maximum number of images in one request (`CS-37`).
///
/// `OpenRouter` documents that the number depends on the upstream provider and the model:
/// <https://openrouter.ai/docs/guides/overview/multimodal/image-understanding>
/// Claude accepts only smaller images in a request with more than 20 of them, so 20 work without
/// knowledge of the upstream:
/// <https://platform.claude.com/docs/en/build-with-claude/vision>
pub const OPENROUTER_MAX_REQUEST_IMAGES: usize = 20;

/// Maximum base64 size of all images in one request (`CS-37`).
///
/// `OpenRouter` documents no size. Gemini accepts requests with inline images of up to 20 MB, so
/// more than 3.2 MB stay free for text and tools:
/// <https://ai.google.dev/gemini-api/docs/image-understanding>
pub const OPENROUTER_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 16 * 1024 * 1024;

/// Position of a message in the plan, and of an image in its content.
type ImageSlot = (usize, usize);

/// Encoded images of a request. An image that is not in here is sent as placeholder text.
#[derive(Debug, Default)]
pub(super) struct RequestImages {
    encoded: HashMap<ImageSlot, EncodedImageBlock>,
}

impl RequestImages {
    /// Encode the images of `messages`, newest first, within [`OPENROUTER_MAX_REQUEST_IMAGES`] and
    /// [`OPENROUTER_MAX_REQUEST_IMAGE_BASE64_BYTES`].
    ///
    /// An image that does not fit takes nothing from older images. Integrity failures
    /// ([`ImageEncodeError::NotContentAddressed`] and [`ImageEncodeError::DigestMismatch`]) are
    /// errors (`CS-34`).
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, OpenRouterError> {
        let mut encoded = HashMap::new();
        let Some(resolver) = resolver else {
            return Ok(Self { encoded });
        };

        let mut remaining_base64 = OPENROUTER_MAX_REQUEST_IMAGE_BASE64_BYTES;
        for (slot, blob_ref, media_type) in newest_images(messages) {
            if encoded.len() >= OPENROUTER_MAX_REQUEST_IMAGES {
                break;
            }

            let max_bytes = MAX_INLINE_IMAGE_BYTES.min(remaining_base64 / 4 * 3);
            if let Some(image) = encode_image_ref(blob_ref, media_type, resolver, max_bytes)? {
                remaining_base64 = remaining_base64.saturating_sub(image.base64_data().len());
                encoded.insert(slot, image);
            }
        }
        Ok(Self { encoded })
    }

    /// Remove and return the image at `block` of `message`, if it is sent.
    pub(super) fn take(&mut self, message: usize, block: usize) -> Option<EncodedImageBlock> {
        self.encoded.remove(&(message, block))
    }
}

/// Images that the encoder sends, newest first.
fn newest_images(
    messages: &[CanonicalMessage],
) -> impl Iterator<Item = (ImageSlot, &BlobRef, &str)> {
    messages
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, message)| {
            matches!(
                message.role,
                MessageRole::System | MessageRole::Developer | MessageRole::User
            )
        })
        .flat_map(|(message_index, message)| {
            let blocks = message.content.iter().enumerate().rev();
            blocks.filter_map(move |(block_index, block)| match block {
                ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } => Some(((message_index, block_index), blob_ref, media_type.as_str())),
                _ => None,
            })
        })
}

/// Load and encode one image of at most `max_bytes`.
///
/// Returns `None` for an unsupported media type and for a payload that is missing, empty or too
/// large, so that such an image does not block the later turns of the session.
fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_bytes: usize,
) -> Result<Option<EncodedImageBlock>, OpenRouterError> {
    match resolve_and_encode_image_ref_with_limit(blob_ref, media_type, resolver, max_bytes, None) {
        Ok(image) => Ok(Some(image)),
        Err(
            ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::MissingPayload { .. },
        ) => Ok(None),
        Err(
            error @ (ImageEncodeError::NotContentAddressed { .. }
            | ImageEncodeError::DigestMismatch(_)),
        ) => Err(OpenRouterError::ImageEncode(error)),
    }
}
