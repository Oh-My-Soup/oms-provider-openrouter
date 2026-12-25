# oms-provider-openrouter

OpenRouter provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It streams chat completions, thinking and tool calls from models served through OpenRouter.

## Use

```bash
oms-next module enable openrouter --apply
```

Select it with `--provider openrouter`. The default model is `anthropic/claude-sonnet-4`.

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | API key (required) |
| `OPENROUTER_BASE_URL` | Optional. Replaces `https://openrouter.ai` |

## Behavior

- Replies are streamed as they arrive. `timeout_ms` limits the wait for each attempt without new data; request timeouts are not retried.
- Before any assistant output delta is emitted, transient HTTP failures (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`), mid-stream retryable SSE error frames, connections lost before a response starts, and benign empty completions are retried under `OpenRouterConfig::retry_policy`. A connection that is lost after a response has started ends the turn, because the upstream may still run and bill the first request. Exhausted HTTP and in-stream errors map to structured `SdkError::ProviderRejected` (including `context_overflow` for `context_length_exceeded`).
- Canonical `ImageRef` blocks in user messages are resolved via `ImagePayloadResolver` into OpenAI-compatible `image_url` data URIs, falling back to `[image_ref: ...]` placeholder text when no resolver is configured (e.g. for text-only models without `supports_vision`) or when an image has an unsupported MIME type or is empty/missing/oversized, while keeping non-content-addressed refs and digest mismatches fail-closed.
- One request has at most 20 images and 16 MiB of images after base64 encoding. The newest images are sent first, and the others become placeholder text.
- A custom endpoint must not contain a user name, a password, query parameters or a fragment.
- `ModelRequestOptions` maps `ServiceTier` onto OpenRouter's `service_tier` parameter (`priority`, `ultrafast`, `flex`), forwards sampling parameters (`temperature`, `top_p`, `top_k`, `max_tokens`, and up to 4 `stop` sequences), and maps `CacheRetention` onto Anthropic `cache_control` breakpoints for `anthropic/*` models.
- `reasoning_details` are stored with the session and sent back unchanged to the same endpoint, account and model. Claude models share them, but only while the tools and all content before the reply stay the same. Reasoning from a fallback model is not sent back. Behind a router such as `openrouter/auto`, only the reasoning of the model that answered last is sent.
- If a request with `reasoning_details` is refused with status 400 or 404 before any response chunk, it is sent once more without them.
- A session can continue after a switch from a provider without call IDs. Its calls get an ID of the form `oms_call_<n>` in the request only.
- Memory is sent as user messages. Recall for the current turn is placed before the last user message, so that the prompt cache of the older history stays valid. Only system instructions have the system role.

## Permissions

- Network: `https://openrouter.ai`
- Secret: `openrouter-api-key`, for `https://openrouter.ai`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
