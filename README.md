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
