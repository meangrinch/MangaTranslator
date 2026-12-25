import pytest

from core.config import TranslationConfig
from core.services.translation import _build_generation_config


@pytest.mark.parametrize(
    ("provider", "model", "effort", "key", "expected"),
    [
        # The CLI has no "auto", so any effort but "none" turns adaptive thinking on
        ("Anthropic", "claude-opus-4-6", "high", "thinking_type", "adaptive"),
        ("Anthropic", "claude-opus-4-6", "none", "thinking_type", None),
        ("Anthropic", "claude-opus-5-6", "auto", "thinking_type", None),
        ("Anthropic", "claude-opus-5-6", "none", "thinking_type", None),
        ("Anthropic", "claude-sonnet-5-6", "auto", "thinking_type", None),
        ("Anthropic", "claude-sonnet-5-6", "none", "thinking_type", None),
        ("Google", "gemini-4-carbon", "minimal", "thinkingLevel", "low"),
        ("Google", "gemini-helium", "none", "thinkingLevel", "minimal"),
        ("Google", "gemini-helium", "minimal", "thinkingLevel", "minimal"),
        ("Google", "gemini-helium", "xhigh", "thinkingLevel", "xhigh"),
        ("Google", "gemini-helium", "max", "thinkingLevel", "xhigh"),
        ("Google", "gemini-2.5-flash-lite", "none", "thinkingBudget", 0),
        ("OpenAI", "gpt-6.2-sol", "none", "reasoning_effort", "low"),
        ("OpenAI", "gpt-6.3-astra", "none", "reasoning_effort", "low"),
        ("OpenAI", "gpt-6.3-astra", "minimal", "reasoning_effort", "low"),
        ("OpenAI", "gpt-6.3-astra", "max", "reasoning_effort", "max"),
        # OpenRouter maps efforts itself, so they go out as given
        (
            "OpenRouter",
            "google/gemini-4-carbon",
            "minimal",
            "reasoning_effort",
            "minimal",
        ),
        (
            "OpenRouter",
            "google/gemini-helium",
            "minimal",
            "reasoning_effort",
            "minimal",
        ),
        ("QwenCloud", "qwen4-max", "medium", "reasoning_effort", "high"),
        ("QwenCloud", "qwen4-max", "none", "reasoning_effort", None),
        ("SpaceXAI", "grok-4.7", "none", "reasoning_effort", "low"),
        ("Z.ai", "glm-5.3", "auto", "reasoning_effort", "high"),
        ("Z.ai", "glm-5.4", "none", "reasoning_effort", "low"),
        ("Z.ai", "glm-5.4", "medium", "reasoning_effort", "high"),
        ("Z.ai", "glm-5.4", "auto", "reasoning_effort", "high"),
        ("Z.ai", "glm-5.4", "xhigh", "reasoning_effort", "max"),
        ("Z.ai", "glm-5.4", "max", "reasoning_effort", "max"),
        ("Moonshot AI", "kimi-k3", "none", "reasoning_effort", "low"),
        ("Moonshot AI", "kimi-k3.2-flash", "none", "reasoning_effort", "low"),
        ("Moonshot AI", "kimi-k3.2-flash", "minimal", "reasoning_effort", "low"),
        ("Moonshot AI", "kimi-k3.2-flash", "medium", "reasoning_effort", "medium"),
        ("Moonshot AI", "kimi-k3.2-flash", "xhigh", "reasoning_effort", "xhigh"),
        ("Moonshot AI", "kimi-k3.2-flash", "max", "reasoning_effort", "max"),
        ("Meta Model", "muse-ember-1.1", "none", "reasoning_effort", "minimal"),
        ("Meta Model", "muse-ember-1.1", "max", "reasoning_effort", "max"),
        ("Meta Model", "muse-spark-1.3", "none", "reasoning_effort", "minimal"),
        (
            "Meta Model",
            "muse-spark-1.3-contributor",
            "max",
            "reasoning_effort",
            "xhigh",
        ),
    ],
)
def test_reasoning_effort_becomes_one_the_model_accepts(
    provider, model, effort, key, expected
):
    config = TranslationConfig(reasoning_effort=effort, max_tokens=4096)
    generation_config = _build_generation_config(provider, model, config)
    # Gemini nests its level one deeper than the other providers' top-level keys
    sent = generation_config.get("thinkingConfig", generation_config)
    assert sent.get(key) == expected


@pytest.mark.parametrize(
    ("provider", "model", "effort", "expected"),
    [
        ("Anthropic", "claude-opus-4-6", "xhigh", "max"),
        ("Anthropic", "claude-opus-5-6", "xhigh", "xhigh"),
        ("Anthropic", "claude-opus-5-6", "max", "max"),
        ("Anthropic", "claude-sonnet-5-6", "xhigh", "xhigh"),
        ("Anthropic", "claude-sonnet-5-6", "max", "max"),
        # OpenRouter maps efforts itself, so they go out as given
        ("OpenRouter", "anthropic/claude-opus-4-6", "xhigh", "xhigh"),
        ("OpenRouter", "anthropic/claude-opus-5.6", "xhigh", "xhigh"),
        ("OpenRouter", "anthropic/claude-sonnet-5.6", "max", "max"),
    ],
)
def test_claude_effort_becomes_one_the_model_accepts(provider, model, effort, expected):
    config = TranslationConfig(effort=effort, max_tokens=4096)
    assert _build_generation_config(provider, model, config)["effort"] == expected


@pytest.mark.parametrize(
    ("provider", "model", "key", "expected"),
    [
        ("Google", "gemini-4-carbon", "thinkingLevel", "medium"),
        ("Google", "gemini-4-hydrogen", "thinkingLevel", "high"),
        ("Google", "gemini-helium", "thinkingLevel", "high"),
        ("OpenAI", "gpt-6.2-sol", "reasoning_effort", "medium"),
        ("OpenAI", "gpt-6.2-sol-pro", "reasoning_mode", "pro"),
        ("OpenAI", "gpt-6.3-astra", "reasoning_effort", "medium"),
        ("SpaceXAI", "grok-4.7", "reasoning_effort", "medium"),
        ("OpenRouter", "openai/gpt-6.2-sol", "reasoning_effort", "medium"),
        ("OpenRouter", "openai/gpt-6.3-astra", "reasoning_effort", "medium"),
        ("QwenCloud", "qwen4-max", "reasoning_effort", "high"),
        ("Z.ai", "glm-5.4", "reasoning_effort", "high"),
        ("Meta Model", "muse-ember-1.1", "reasoning_effort", "medium"),
    ],
)
def test_default_effort_where_supported(provider, model, key, expected):
    config = TranslationConfig(max_tokens=4096)
    generation_config = _build_generation_config(provider, model, config)
    sent = generation_config.get("thinkingConfig", generation_config)
    assert sent.get(key) == expected


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_gemini_25_flash_lite_xhigh_and_max_use_high_budget_not_zero(effort):
    config = TranslationConfig(reasoning_effort=effort, max_tokens=4096)
    generation_config = _build_generation_config(
        "Google", "gemini-2.5-flash-lite", config
    )
    assert generation_config["thinkingConfig"]["thinkingBudget"] == int(4096 * 0.8)


def test_calculate_reasoning_budget_rejects_unknown_effort():
    from core.config import calculate_reasoning_budget

    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        calculate_reasoning_budget(4096, "bogus")


def test_opencode_keeps_explicit_reasoning_effort_none():
    config = TranslationConfig(reasoning_effort="none", max_tokens=4096)
    generation_config = _build_generation_config("OpenCode", "deepseek-v4", config)
    assert generation_config["reasoning_effort"] == "none"


def test_glm54_keeps_thinking_enabled_even_when_effort_is_none():
    config = TranslationConfig(reasoning_effort="none", max_tokens=4096)
    generation_config = _build_generation_config("Z.ai", "glm-5.4", config)
    assert generation_config["thinking"] == {"type": "enabled"}
    assert generation_config["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    ("provider", "model", "service_tier", "expected_sent"),
    [
        ("Google", "gemini-4-carbon", "flex", "flex"),
        ("Google", "gemini-4-carbon", "priority", "priority"),
        ("Google", "gemini-4-carbon", "standard", None),
        ("Google", "gemini-helium", "flex", "flex"),
        ("Google", "gemini-helium", "priority", "priority"),
        ("Google", "gemini-helium", "standard", None),
        ("Google", "gemma-4-31b-it", "flex", None),
        ("OpenAI", "gpt-6.1-sol", "flex", "flex"),
        ("OpenAI", "gpt-6.2-sol", "flex", None),
        ("OpenAI", "gpt-6.2-sol", "priority", "priority"),
        ("OpenAI", "gpt-6.3-astra", "flex", None),
        ("OpenAI", "gpt-6.3-astra", "priority", "priority"),
        ("OpenAI", "gpt-6.1-sol", "standard", None),
    ],
)
def test_call_llm_endpoint_forwards_supported_service_tier(
    monkeypatch, provider, model, service_tier, expected_sent
):
    from core.services import translation

    captured = {}

    def fake_endpoint(**kwargs):
        captured.update(kwargs)
        return "1: Hello"

    monkeypatch.setitem(
        translation._PROVIDER_ENDPOINTS,
        provider,
        (
            "google_api_key" if provider == "Google" else "openai_api_key",
            provider,
            fake_endpoint,
        ),
    )
    config = TranslationConfig(
        provider=provider,
        model_name=model,
        google_api_key="g-key",
        openai_api_key="o-key",
        service_tier=service_tier,
    )
    assert translation._call_llm_endpoint(config, [], "go") == "1: Hello"
    assert captured["service_tier"] == expected_sent
