//! Rules for the models that `OpenRouter` serves (RFC-0001 §4.4 Slot 1).

use oms_provider_support::{ModelRule, find_model_rule};

/// Which models accept the reasoning state of a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningScope {
    /// Only the model that made it. Encrypted reasoning is bound to its model.
    Model,
    /// All models with the same name here.
    Shared(&'static str),
    /// The slug stands for a model that `OpenRouter` picks for each request.
    Router,
}

/// What the provider has to know about a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub reasoning_scope: ReasoningScope,
    /// Reasoning is only valid after exactly the tools and messages that it was made with.
    pub reasoning_needs_same_prefix: bool,
    /// The model reads Anthropic `cache_control` breakpoints.
    pub anthropic_cache_control: bool,
}

const ANTHROPIC: ModelCapabilities = ModelCapabilities {
    reasoning_scope: ReasoningScope::Shared("anthropic"),
    reasoning_needs_same_prefix: true,
    anthropic_cache_control: true,
};
const ROUTER: ModelCapabilities = ModelCapabilities {
    reasoning_scope: ReasoningScope::Router,
    reasoning_needs_same_prefix: false,
    anthropic_cache_control: false,
};
const OTHER: ModelCapabilities = ModelCapabilities {
    reasoning_scope: ReasoningScope::Model,
    reasoning_needs_same_prefix: false,
    anthropic_cache_control: false,
};

/// The first matching rule wins. `~` starts an alias such as `~openai/gpt-latest`. A slug without
/// a vendor is what some gateways report.
const MODEL_RULES: &[ModelRule<ModelCapabilities>] = &[
    rule("anthropic/*", ANTHROPIC),
    rule("~anthropic/*", ANTHROPIC),
    rule("claude-*", ANTHROPIC),
    rule("~*", ROUTER),
    rule("openrouter/*", ROUTER),
];

const fn rule(
    pattern: &'static str,
    capabilities: ModelCapabilities,
) -> ModelRule<ModelCapabilities> {
    ModelRule {
        pattern,
        capabilities,
    }
}

/// Capabilities of `model`.
pub fn model_capabilities(model: &str) -> ModelCapabilities {
    find_model_rule(MODEL_RULES, model)
        .copied()
        .unwrap_or(OTHER)
}

/// Family of `model` for the replay compatibility key.
///
/// For a model of its own family this is the name without the vendor, the variant such as `:free`
/// and the snapshot date, because a reply can name its model with or without them.
pub fn model_family(model: &str) -> String {
    let slug = model.trim().to_ascii_lowercase();
    match model_capabilities(&slug).reasoning_scope {
        ReasoningScope::Shared(family) => family.to_owned(),
        ReasoningScope::Router => slug,
        ReasoningScope::Model => {
            let name = slug
                .rsplit_once('/')
                .map_or(slug.as_str(), |(_, name)| name);
            let name = name.split_once(':').map_or(name, |(name, _)| name);
            without_snapshot_date(name).to_owned()
        }
    }
}

/// Remove `-YYYY-MM-DD` or `-YYYYMMDD` from the end of `name`.
fn without_snapshot_date(name: &str) -> &str {
    let mut rest = name;
    for length in [2, 2, 4] {
        let Some((head, part)) = rest.rsplit_once('-') else {
            return name;
        };
        if !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return name;
        }
        if part.len() == 8 && rest.len() == name.len() {
            return head;
        }
        if part.len() != length {
            return name;
        }
        rest = head;
    }
    rest
}

/// Whether the reasoning state in a reply of `response_model` can go back to `requested_model`.
///
/// The two differ after a fallback, and always for a router.
pub(crate) fn accepts_reasoning_of(requested_model: &str, response_model: &str) -> bool {
    model_capabilities(requested_model).reasoning_scope == ReasoningScope::Router
        || model_family(requested_model) == model_family(response_model)
}

/// Returns `true` when `model` routes to an Anthropic Claude model through `OpenRouter`
/// (e.g. `anthropic/claude-3.5-sonnet`, `anthropic/claude-opus-4:beta`, `claude-3-7-sonnet`).
pub fn is_anthropic_model(model: &str) -> bool {
    model_capabilities(model).anthropic_cache_control
}
