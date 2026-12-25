import pytest

from utils.model_metadata import (
    FLUX_SDCPP_INT8_CONVROT,
    _nearest_effort,
    anthropic_model_flags,
    clamp_meta_reasoning_effort,
    clamp_moonshot_reasoning_effort,
    clamp_openai_reasoning_effort,
    clamp_zai_reasoning_effort,
    default_gemini_thinking_level,
    flux_sdcpp_valid_diffusion_quant,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_valid_quant,
    flux_valid_backend,
    gemini_thinking_levels,
    get_max_tokens_cap,
    is_anthropic_reasoning_model,
    is_gemini_3_plus_model,
    is_gemini_helium_model,
    is_gemini_no_minimal_thinking_model,
    is_gemini_no_sampling_model,
    is_moonshot_k3_model,
    is_openai_virtual_pro,
    is_opencode_multimodal_model,
    is_opus_5_model,
    is_opus_55_model,
    is_opus_56_model,
    is_rosetta_model,
    is_sonnet_5_model,
    is_sonnet_55_model,
    is_sonnet_56_model,
    is_xai_reasoning_model,
    is_zai_forced_thinking_model,
    is_zai_reasoning_model,
    is_zai_vision_model,
    moonshot_reasoning_efforts,
    openai_service_tiers,
    resolve_openai_api_model_name,
    service_tiers_for_model,
    supports_gemini_service_tier,
    supports_gpt5_max_effort,
    supports_gpt5_xhigh_effort,
    supports_openai_original_image_detail,
    supports_zai_reasoning_effort,
)


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("OpenAI", "gpt-5.2-chat-latest", 16384),
        ("OpenAI", "gpt-5.5", None),
        ("OpenRouter", "openai/gpt-5.2-chat", 16384),
        ("OpenRouter", "anthropic/claude-sonnet-4-6", None),
        ("Moonshot AI", "kimi-k2.5", 32768),
        ("OpenAI", None, None),
    ],
)
def test_get_max_tokens_cap(provider, model, expected):
    assert get_max_tokens_cap(provider, model) == expected


@pytest.mark.parametrize(
    ("model", "xhigh", "max_"),
    [
        ("gpt-5", False, False),
        ("gpt-5.2", True, False),
        ("gpt-5.6-sol", True, True),
        # Minor versions must compare numerically, not lexically.
        ("gpt-5.10", True, True),
        ("openai/gpt-5.4", True, False),
        ("claude-opus-5", False, False),
    ],
)
def test_gpt5_effort_support(model, xhigh, max_):
    assert supports_gpt5_xhigh_effort(model) is xhigh
    assert supports_gpt5_max_effort(model) is max_


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("gpt-5", "max", "high"),
        ("gpt-5.2", "max", "xhigh"),
        ("gpt-5.6-sol", "max", "max"),
        ("gpt-6-sol", "minimal", "low"),
        ("gpt-6-sol", "none", "none"),
        ("gpt-6.2-sol", "none", "low"),
        ("gpt-6.3-astra", "none", "low"),
        ("gpt-6.3-astra", "minimal", "low"),
        ("gpt-6.3-astra", "max", "max"),
    ],
)
def test_clamp_openai_reasoning_effort(model, effort, expected):
    assert clamp_openai_reasoning_effort(model, effort) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5.6-sol-pro", "gpt-5.6-sol"),
        ("gpt-6.2-sol-pro", "gpt-6.2-sol"),
        ("gpt-6.3-astra", "gpt-6.3-astra"),
        ("gpt-6.3-astra-pro", "gpt-6.3-astra-pro"),
        ("gpt-5.5-pro", "gpt-5.5-pro"),
        ("gpt-5.4", "gpt-5.4"),
        (None, None),
    ],
)
def test_resolve_openai_api_model_name(model, expected):
    assert resolve_openai_api_model_name(model) == expected


def test_gpt63_astra_has_no_virtual_pro_mode():
    assert is_openai_virtual_pro("gpt-6.3-astra-pro") is False
    assert is_openai_virtual_pro("gpt-6.2-astra-pro") is True


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-6-luna", True),
        ("gpt-6.3-astra", True),
        ("gpt-5.4", True),
        ("gpt-5.3", False),
        ("gpt-5.5-mini", False),
    ],
)
def test_supports_openai_original_image_detail(model, expected):
    assert supports_openai_original_image_detail(model) is expected


def test_sonnet_5_and_55_are_distinct():
    assert is_sonnet_55_model("claude-sonnet-5-5")
    assert not is_sonnet_5_model("claude-sonnet-5-5")
    assert is_sonnet_5_model("claude-sonnet-5")


def test_opus_and_sonnet_56_are_distinct():
    assert is_opus_56_model("claude-opus-5-6")
    assert not is_opus_5_model("claude-opus-5-6")
    assert not is_opus_55_model("claude-opus-5-6")
    assert not is_opus_5_model("claude-opus-5-5")
    assert is_opus_5_model("claude-opus-5")

    assert is_sonnet_56_model("claude-sonnet-5-6")
    assert not is_sonnet_5_model("claude-sonnet-5-6")
    assert not is_sonnet_55_model("claude-sonnet-5-6")


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "anthropic/claude-opus-5.6",
        "anthropic/claude-sonnet-5.6",
    ],
)
def test_claude_56_metadata(model):
    assert is_anthropic_reasoning_model(model)
    assert anthropic_model_flags(model) == {
        "is_claude_effort": True,
        "is_claude_effort_max": True,
        "is_claude_effort_xhigh": True,
        "is_claude_omit_thinking": True,
    }


def test_claude_opus_45_is_not_supported():
    assert not is_anthropic_reasoning_model("claude-opus-4-5-20251101")
    assert anthropic_model_flags("claude-opus-4-5-20251101") == {}
    assert is_anthropic_reasoning_model("claude-opus-4-6")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("grok-4.3", True),
        ("grok-4.20-reasoning", True),
        ("grok-4.20-non-reasoning", False),
        ("grok-3", False),
    ],
)
def test_is_xai_reasoning_model(model, expected):
    assert is_xai_reasoning_model(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("glm-5.2", False),
        ("glm-5.3", False),
        ("glm-5.4", True),
        ("opencode/glm-5.4", True),
        ("opencode/deepseek-v4-pro", False),
        ("qwen3-coder", False),
        ("gpt-5.5", True),
        ("claude-sonnet-4-6", True),
        ("kimi-k2.5", True),
        ("some-brand-new-model", True),
    ],
)
def test_is_opencode_multimodal_model(model, expected):
    assert is_opencode_multimodal_model(model) is expected


@pytest.mark.parametrize(
    ("model", "reasoning", "effort_param", "forced_thinking", "vision"),
    [
        ("glm-5.4", True, True, True, True),
        ("opencode/glm-5.4", True, True, True, True),
        ("glm-5.3-flash", True, True, True, True),
        ("glm-5.3", True, True, True, False),
        ("glm-5.2", True, True, False, False),
        ("glm-5.1", True, False, False, False),
        ("glm-5", True, False, False, False),
        ("glm-4.7", False, False, False, False),
        (None, False, False, False, False),
    ],
)
def test_zai_model_capabilities(
    model, reasoning, effort_param, forced_thinking, vision
):
    assert is_zai_reasoning_model(model) is reasoning
    assert supports_zai_reasoning_effort(model) is effort_param
    assert is_zai_forced_thinking_model(model) is forced_thinking
    assert is_zai_vision_model(model) is vision


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("glm-5.4", "none", "low"),
        ("glm-5.4", "minimal", "low"),
        ("glm-5.4", "low", "low"),
        ("glm-5.4", "medium", "high"),
        ("glm-5.4", "auto", "high"),
        ("glm-5.4", "high", "high"),
        ("glm-5.4", "xhigh", "max"),
        ("glm-5.4", "max", "max"),
        ("glm-5.2", "none", "none"),
    ],
)
def test_clamp_zai_reasoning_effort(model, effort, expected):
    assert clamp_zai_reasoning_effort(model, effort) == expected


@pytest.mark.parametrize(
    ("model", "is_k3", "efforts"),
    [
        ("kimi-k3.2-flash", True, ("low", "medium", "high", "xhigh", "max")),
        ("kimi-k3.1-pro", True, ("low", "high", "max")),
        ("kimi-k3", True, ("low", "high", "max")),
        ("kimi-k2.6", False, ()),
        (None, False, ()),
    ],
)
def test_moonshot_k3_model_capabilities(model, is_k3, efforts):
    assert is_moonshot_k3_model(model) is is_k3
    assert moonshot_reasoning_efforts(model) == efforts


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("kimi-k3.2-flash", "none", "low"),
        ("kimi-k3.2-flash", "minimal", "low"),
        ("kimi-k3.2-flash", "low", "low"),
        ("kimi-k3.2-flash", "medium", "medium"),
        ("kimi-k3.2-flash", "high", "high"),
        ("kimi-k3.2-flash", "auto", "high"),
        ("kimi-k3.2-flash", "xhigh", "xhigh"),
        ("kimi-k3.2-flash", "max", "max"),
        ("kimi-k3.1-pro", "medium", "high"),
        ("kimi-k3.1-pro", "xhigh", "max"),
        ("kimi-k2.6", "none", "none"),
    ],
)
def test_clamp_moonshot_reasoning_effort(model, effort, expected):
    assert clamp_moonshot_reasoning_effort(model, effort) == expected


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("muse-ember-1.1", "none", "minimal"),
        ("muse-ember-1.1", "auto", "high"),
        ("muse-ember-1.1", "max", "max"),
        ("muse-wonder-1.0", "max", "max"),
        ("muse-spark-1.3", "none", "minimal"),
        ("muse-spark-1.3-contributor", "none", "minimal"),
        ("muse-spark-1.3-contributor", "max", "xhigh"),
        ("muse-spark-1.2", "max", "xhigh"),
        ("non-muse-model", "none", "none"),
    ],
)
def test_clamp_meta_reasoning_effort(model, effort, expected):
    assert clamp_meta_reasoning_effort(model, effort) == expected


def test_is_rosetta_model_requires_vendor_and_name():
    assert is_rosetta_model("yanoljanext-rosetta-4b-2511")
    assert is_rosetta_model("YanoljaNEXT_Rosetta 12B")
    assert not is_rosetta_model("rosetta-4b")


def test_flux_valid_backend():
    assert flux_valid_backend("flux_kontext", "nunchaku") == "nunchaku"
    assert flux_valid_backend("flux_klein_4b", "nunchaku") == "sdnq"
    assert flux_valid_backend("flux_kontext", "bogus") == "sdnq"


def test_flux_sdnq_valid_quant_falls_back_to_default():
    assert flux_sdnq_valid_quant("flux_klein_4b", "8bit") == "8bit"
    assert flux_sdnq_valid_quant("flux_klein_4b", "bogus") == "4bit"
    assert flux_sdnq_valid_quant("flux_kontext", "bogus") == "4bit"


def test_flux_text_encoder_quant_falls_back_to_model_default():
    assert flux_sdcpp_valid_text_encoder_quant("flux_klein_4b", "Q8_0") == "Q8_0"
    # Qwen-only quant is invalid for Kontext's T5 encoder.
    assert flux_sdcpp_valid_text_encoder_quant("flux_kontext", "Q4_K_XL") == "Q4_K_M"
    assert flux_sdcpp_valid_text_encoder_quant("flux_klein_9b", "nope") == "Q4_K_XL"


def test_flux_diffusion_quant_falls_back_to_model_default():
    assert flux_sdcpp_valid_diffusion_quant("fibo2_edit_turbo", "Q4_K_M") == (
        FLUX_SDCPP_INT8_CONVROT
    )
    assert flux_sdcpp_valid_diffusion_quant(
        "flux_klein_4b", FLUX_SDCPP_INT8_CONVROT
    ) == ("Q4_K_M")
    assert flux_sdcpp_valid_diffusion_quant("flux3_klein", "Q8_0") == "Q8_0"
    assert flux_sdcpp_valid_diffusion_quant("lama_manga", "Q6_K") == "Q6_K"


def test_nearest_effort_picks_closest_and_breaks_ties_upward():
    # Equal distance between "low" and "high" breaks toward the stronger level
    assert _nearest_effort("medium", ("low", "high")) == "high"
    # Non-scale values such as "auto" map as "high"
    assert _nearest_effort("auto", ("low", "high", "max")) == "high"
    assert _nearest_effort("high", ()) == "high"


def test_nearest_effort_rejects_unrecognized_effort_string():
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        _nearest_effort("bogus", ("low", "high"))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-helium", True),
        ("gemini-4-neon", True),
        ("gemini-4-carbon", True),
        ("gemini-3.8-flash", True),
        ("gemini-2.5-flash-lite", True),
        ("gemma-4-31b-it", False),
        ("gemma-4-26b-a4b-it", False),
        (None, False),
    ],
)
def test_supports_gemini_service_tier(model, expected):
    assert supports_gemini_service_tier(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-6.3-astra", ("standard", "priority")),
        ("gpt-6.2-astra", ("standard", "priority")),
        ("gpt-6.2-sol", ("standard", "priority")),
        ("gpt-6.2-sol-pro", ("standard", "priority")),
        ("gpt-6.2-astra-pro", ("standard", "priority")),
        ("gpt-6.1-sol", ("standard", "flex", "priority")),
        ("gpt-6-astra", ("standard", "flex", "priority")),
        ("gpt-5.6-sol", ("standard", "flex", "priority")),
        ("gpt-5.4-2026-03-05", ("standard", "flex", "priority")),
        ("gpt-5.4-mini-2026-03-17", ("standard", "flex", "priority")),
    ],
)
def test_openai_service_tiers(model, expected):
    assert openai_service_tiers(model) == expected


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("Google", "gemini-helium", ("standard", "flex", "priority")),
        ("Google", "gemini-4-carbon", ("standard", "flex", "priority")),
        ("Google", "gemma-4-31b-it", ()),
        ("OpenAI", "gpt-6.3-astra", ("standard", "priority")),
        ("OpenAI", "gpt-6.2-sol", ("standard", "priority")),
        ("OpenAI", "gpt-6.1-sol", ("standard", "flex", "priority")),
        ("Anthropic", "claude-opus-5", ()),
        ("OpenRouter", "google/gemini-4-carbon", ()),
    ],
)
def test_service_tiers_for_model(provider, model, expected):
    assert service_tiers_for_model(provider, model) == expected


@pytest.mark.parametrize("model", ["gemini-helium", "google/gemini-helium"])
def test_gemini_helium_metadata(model):
    assert is_gemini_helium_model(model)
    assert is_gemini_3_plus_model(model)
    assert is_gemini_no_sampling_model(model)
    assert not is_gemini_no_minimal_thinking_model(model)
    assert gemini_thinking_levels(model) == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert default_gemini_thinking_level(model) == "high"
