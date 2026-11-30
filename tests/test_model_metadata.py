import pytest

from utils.model_metadata import (
    FLUX_SDCPP_DIFFUSION_QUANTS,
    FLUX_SDCPP_INT8_CONVROT,
    FLUX_SDCPP_TEXT_ENCODER_QUANTS,
    FLUX_SDNQ_QUANT_REPOS,
    FLUX_SDNQ_QUANTS,
    anthropic_effort_config,
    anthropic_model_flags,
    anthropic_reasoning_effort_config,
    clamp_openai_reasoning_effort,
    clamp_qwencloud_reasoning_effort,
    default_qwencloud_reasoning_effort,
    flux_method_backends,
    flux_sdcpp_diffusion_quants,
    flux_sdcpp_valid_diffusion_quant,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_quant_default,
    flux_sdnq_quants,
    flux_sdnq_valid_quant,
    flux_steps_fixed,
    flux_steps_range,
    flux_valid_backend,
    gemini_thinking_levels,
    get_max_tokens_cap,
    is_anthropic_no_sampling_model,
    is_gemini_3_plus_model,
    is_gemini_4_model,
    is_gemini_25_flash_lite_model,
    is_gemini_no_sampling_model,
    is_google_reasoning_model,
    is_meta_reasoning_model,
    is_opencode_chat_completions_model,
    is_opencode_multimodal_model,
    is_qwen4_model,
    is_qwencloud_reasoning_model,
    is_rosetta_model,
    is_sonnet_5_model,
    is_sonnet_55_model,
    is_xai_reasoning_model,
    qwencloud_reasoning_efforts,
    resolve_openai_api_model_name,
    supports_gpt5_max_effort,
    supports_gpt5_xhigh_effort,
    supports_meta_max_effort,
    supports_meta_reasoning_effort,
    supports_openai_original_image_detail,
    supports_qwencloud_reasoning_effort,
    supports_xai_reasoning_parameter,
    xai_reasoning_efforts,
)


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("OpenAI", "gpt-5.2-chat-latest", 16384),
        ("OpenAI", "gpt-5.5", None),
        ("OpenRouter", "openai/gpt-5.2-chat", 16384),
        ("OpenRouter", "anthropic/claude-sonnet-4-6", None),
        ("Moonshot AI", "kimi-k2.5", 32768),
        ("Google", "gemini-4-argon", None),
        ("Google", "gemini-3.8-flash", None),
        ("OpenRouter", "google/gemini-4-argon", None),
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
        ("gpt-5", "xhigh", "high"),
        ("gpt-5.6-sol", "max", "max"),
        ("gpt-5", "none", "none"),
        ("gpt-6-sol", "minimal", "low"),
        ("gpt-6-sol", "none", "none"),
        ("gpt-6-astra", "none", "low"),
        ("gpt-6.1-sol", "none", "low"),
        ("gpt-6.1-terra", "none", "none"),
        ("gpt-6.1-terra", "minimal", "low"),
        ("gpt-6.2-sol", "none", "low"),
        ("gpt-6.2-sol", "minimal", "low"),
        ("gpt-6.2-sol", "max", "max"),
        ("gpt-6.2-astra", "none", "low"),
        ("gpt-6.2-astra", "minimal", "low"),
        ("gpt-6.2-astra", "xhigh", "xhigh"),
        ("gpt-6.2-sol-pro", "none", "low"),
        ("gpt-6.2-astra-pro", "none", "low"),
        ("gpt-6-sol", "max", "max"),
    ],
)
def test_clamp_openai_reasoning_effort(model, effort, expected):
    assert clamp_openai_reasoning_effort(model, effort) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5.6-sol-pro", "gpt-5.6-sol"),
        ("gpt-6-astra-pro", "gpt-6-astra"),
        ("gpt-6.1-terra-pro", "gpt-6.1-terra"),
        ("gpt-6.2-sol-pro", "gpt-6.2-sol"),
        ("gpt-6.2-astra-pro", "gpt-6.2-astra"),
        ("gpt-5.5-pro", "gpt-5.5-pro"),
        ("gpt-5.4", "gpt-5.4"),
        (None, None),
    ],
)
def test_resolve_openai_api_model_name(model, expected):
    assert resolve_openai_api_model_name(model) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-6-luna", True),
        ("gpt-6.2-sol", True),
        ("gpt-6.2-astra", True),
        ("gpt-5.4", True),
        ("gpt-5.3", False),
        ("gpt-5.5-mini", False),
    ],
)
def test_supports_openai_original_image_detail(model, expected):
    assert supports_openai_original_image_detail(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-5-20251101", {"is_claude_effort": True}),
        (
            "claude-sonnet-4-6",
            {"is_claude_effort": True, "is_claude_effort_max": True},
        ),
        (
            "claude-opus-4-7",
            {
                "is_claude_effort": True,
                "is_claude_effort_max": True,
                "is_claude_effort_xhigh": True,
            },
        ),
        (
            "anthropic/claude-haiku-5-5",
            {
                "is_claude_effort": True,
                "is_claude_effort_max": True,
                "is_claude_effort_xhigh": True,
                "is_claude_adaptive_default": True,
            },
        ),
        (None, {}),
    ],
)
def test_anthropic_model_flags(model, expected):
    assert anthropic_model_flags(model) == expected


def test_sonnet_5_and_55_are_distinct():
    assert is_sonnet_55_model("claude-sonnet-5-5")
    assert not is_sonnet_5_model("claude-sonnet-5-5")
    assert is_sonnet_5_model("claude-sonnet-5")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-7", True),
        ("claude-fable-5-1", True),
        ("claude-sonnet-4-6", False),
        ("claude-opus-4-5-20251101", False),
    ],
)
def test_is_anthropic_no_sampling_model(model, expected):
    assert is_anthropic_no_sampling_model(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-fable-5-1", (False, [], None)),
        ("claude-fable-5-2", (False, [], None)),
        ("claude-haiku-5-5", (True, ["auto", "none"], "auto")),
        ("claude-sonnet-4-6", (True, ["auto", "none"], "auto")),
        (
            "claude-opus-4-5-20251101",
            (True, ["high", "medium", "low", "none"], "low"),
        ),
        ("gpt-5.5", (False, [], None)),
    ],
)
def test_anthropic_reasoning_effort_config(model, expected):
    assert anthropic_reasoning_effort_config(model) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-4-5", (True, ["high", "medium", "low"], "medium")),
        ("claude-sonnet-4-6", (True, ["max", "high", "medium", "low"], "medium")),
        (
            "claude-opus-4-7",
            (True, ["max", "xhigh", "high", "medium", "low"], "medium"),
        ),
    ],
)
def test_anthropic_effort_config(model, expected):
    assert anthropic_effort_config(model) == expected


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
    ("model", "efforts", "takes_parameter"),
    [
        ("grok-4.7", ("low", "medium", "high", "xhigh"), True),
        ("grok-4-multi-agent", ("low", "medium", "high", "xhigh"), True),
        ("grok-4.5-fast", ("none", "low", "medium", "high"), True),
        # The efforts go by generation alone; only the parameter check sees the suffix
        ("grok-4.5-non-reasoning", ("none", "low", "medium", "high"), False),
        ("grok-4.20-reasoning", (), False),
        (None, (), False),
    ],
)
def test_xai_reasoning_efforts(model, efforts, takes_parameter):
    assert xai_reasoning_efforts(model) == efforts
    assert supports_xai_reasoning_parameter(model) is takes_parameter


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("muse-wonder-1.0", True),
        ("muse-ember-1.0", True),
        ("muse-spark-1.3", True),
        ("muse-spark-1.3-contributor", False),
        ("muse-spark-1.3-contributor-free", False),
        ("muse-spark-1.2", False),
        (None, False),
    ],
)
def test_supports_meta_max_effort(model, expected):
    assert supports_meta_max_effort(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("glm-5.2", False),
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
    ("model", "tier", "expected"),
    [
        ("kimi-k2.6", "zen", True),
        ("glm-5.3-flash", "go", True),
        ("some-brand-new-model", "zen", True),
        ("gpt-6-luna", "go", False),
        ("claude-haiku-5-5", "zen", False),
        ("gemini-3.8-flash", "zen", False),
        ("grok-4.7", "go", False),
        ("muse-spark-1.3-contributor-free", "zen", False),
        ("jev-1.13-free", "zen", False),
        ("qwen3.7-plus", "zen", False),
        ("qwen3.8-max", "zen", True),
        ("qwen3.8-max", "go", False),
        ("minimax-m3", "zen", True),
        ("minimax-m3", "go", False),
    ],
)
def test_is_opencode_chat_completions_model(model, tier, expected):
    assert is_opencode_chat_completions_model(model, tier) is expected


def test_muse_ember_is_a_reasoning_model():
    assert is_meta_reasoning_model("muse-ember-1.0")
    assert supports_meta_reasoning_effort("muse-ember-1.0")


@pytest.mark.parametrize(
    "model",
    [
        "gemini-4-argon",
        "google/gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "google/gemini-4-neon",
    ],
)
def test_gemini_4_is_a_thinking_level_model_without_sampling(model):
    assert is_gemini_4_model(model)
    assert is_gemini_3_plus_model(model)
    assert is_gemini_no_sampling_model(model)
    assert is_google_reasoning_model(model)


@pytest.mark.parametrize(
    ("model", "levels"),
    [
        ("gemini-4-hydrogen", ("low", "medium", "high", "xhigh")),
        ("gemini-4-neon", ("low", "medium", "high", "xhigh")),
        ("gemini-4-argon", ("low", "medium", "high")),
        ("gemini-4-carbon", ("low", "medium", "high")),
    ],
)
def test_gemini_4_thinking_levels(model, levels):
    assert gemini_thinking_levels(model) == levels


def test_gemini_4_does_not_match_gemma_4_or_gemini_3():
    assert not is_gemini_4_model("gemma-4-31b-it")
    assert not is_gemini_4_model("gemini-3.8-flash")
    assert not is_gemini_3_plus_model("gemma-4-31b-it")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-2.5-flash-lite", True),
        ("gemini-2.5-flash", False),
        ("gemini-2.5-pro", False),
    ],
)
def test_only_gemini_25_flash_lite_remains_supported(model, expected):
    assert is_gemini_25_flash_lite_model(model) is expected
    assert is_google_reasoning_model(model) is expected


def test_is_rosetta_model_requires_vendor_and_name():
    assert is_rosetta_model("yanoljanext-rosetta-4b-2511")
    assert is_rosetta_model("YanoljaNEXT_Rosetta 12B")
    assert not is_rosetta_model("rosetta-4b")


def test_flux_valid_backend():
    assert flux_valid_backend("flux_klein_4b", "nunchaku") == "sdnq"
    assert flux_valid_backend("flux_klein_9b", "sdcpp") == "sdcpp"
    assert flux_valid_backend("flux_kontext", "nunchaku") == "nunchaku"
    assert flux_valid_backend("flux_kontext", "bogus") == "sdnq"
    assert flux_valid_backend("flux3_klein", "nunchaku") == "sdnq"
    assert flux_valid_backend("qwen_image_2_1_turbo", "sdcpp") == "sdcpp"
    assert flux_valid_backend("fibo2_edit_turbo", "sdnq") == "sdnq"
    assert flux_valid_backend("fibo2_edit_turbo", "nunchaku") == "sdnq"


def test_flux_method_backends_cover_only_diffusion_methods():
    assert flux_method_backends("fibo2_edit_turbo") == ("sdcpp", "sdnq")
    assert "nunchaku" in flux_method_backends("flux_kontext")
    assert flux_method_backends("lama_manga") == ()
    assert flux_method_backends("opencv") == ()


def test_flux_sdnq_quants_metadata():
    assert FLUX_SDNQ_QUANTS == ("8bit", "4bit")
    expected_repos = {
        "flux_klein_4b": {
            "8bit": "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256",
            "4bit": "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic",
        },
        "flux3_klein": {
            "8bit": "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit",
            "4bit": "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit",
        },
        "fibo2_edit_turbo": {
            "8bit": "OzzyGT/fibo_2_0_edit_turbo_sdnq_dynamic_8bit",
            "4bit": "OzzyGT/fibo_2_0_edit_turbo_sdnq_dynamic_4bit",
        },
        "qwen_image_2_1_turbo": {
            "8bit": "OzzyGT/Qwen_Image_2_1_Turbo_sdnq_dynamic_8bit",
            "4bit": "SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256",
        },
    }
    for model_key, repos in expected_repos.items():
        assert flux_sdnq_quants(model_key) == ("8bit", "4bit")
        assert flux_sdnq_quant_default(model_key) == "4bit"
        assert FLUX_SDNQ_QUANT_REPOS[model_key]["repos"] == repos
        assert flux_sdnq_valid_quant(model_key, "8bit") == "8bit"
        assert flux_sdnq_valid_quant(model_key, "4bit") == "4bit"
        assert flux_sdnq_valid_quant(model_key, "bogus") == "4bit"

    for single_quant_key in ("flux_klein_9b", "flux_kontext"):
        assert flux_sdnq_quants(single_quant_key) == ()
        assert flux_sdnq_quant_default(single_quant_key) == ""
        assert flux_sdnq_valid_quant(single_quant_key, "8bit") == "8bit"
        assert flux_sdnq_valid_quant(single_quant_key, "bogus") == "4bit"


def test_flux_text_encoder_quant_falls_back_to_model_default():
    assert flux_sdcpp_valid_text_encoder_quant("flux_klein_4b", "Q8_0") == "Q8_0"
    # Qwen-only quant is invalid for Kontext's T5 encoder.
    assert flux_sdcpp_valid_text_encoder_quant("flux_kontext", "Q4_K_XL") == "Q4_K_M"
    assert flux_sdcpp_valid_text_encoder_quant("flux_klein_9b", "nope") == "Q4_K_XL"


def test_flux_diffusion_quants_are_per_model():
    assert flux_sdcpp_diffusion_quants("fibo2_edit_turbo") == (FLUX_SDCPP_INT8_CONVROT,)
    assert FLUX_SDCPP_INT8_CONVROT in flux_sdcpp_diffusion_quants("flux3_klein")
    assert FLUX_SDCPP_INT8_CONVROT not in flux_sdcpp_diffusion_quants("flux_klein_4b")
    assert FLUX_SDCPP_INT8_CONVROT in FLUX_SDCPP_DIFFUSION_QUANTS
    assert FLUX_SDCPP_INT8_CONVROT in FLUX_SDCPP_TEXT_ENCODER_QUANTS
    assert len(set(FLUX_SDCPP_DIFFUSION_QUANTS)) == len(FLUX_SDCPP_DIFFUSION_QUANTS)


def test_flux_diffusion_quant_falls_back_to_model_default():
    assert flux_sdcpp_valid_diffusion_quant("fibo2_edit_turbo", "Q4_K_M") == (
        FLUX_SDCPP_INT8_CONVROT
    )
    assert flux_sdcpp_valid_diffusion_quant(
        "flux_klein_4b", FLUX_SDCPP_INT8_CONVROT
    ) == ("Q4_K_M")
    assert flux_sdcpp_valid_diffusion_quant("flux3_klein", "Q8_0") == "Q8_0"
    assert flux_sdcpp_valid_diffusion_quant("lama_manga", "Q6_K") == "Q6_K"


def test_new_model_text_encoder_quants():
    assert (
        flux_sdcpp_valid_text_encoder_quant("flux3_klein", FLUX_SDCPP_INT8_CONVROT)
        == FLUX_SDCPP_INT8_CONVROT
    )
    # Fibo's text encoder is GGUF only
    assert (
        flux_sdcpp_valid_text_encoder_quant("fibo2_edit_turbo", FLUX_SDCPP_INT8_CONVROT)
        == "Q4_K_XL"
    )
    assert flux_sdcpp_valid_text_encoder_quant("qwen_image_2_1_turbo", "Q8_0") == "Q8_0"


def test_flux_steps_per_method():
    assert flux_steps_range("flux_klein_4b") == (4, 12)
    assert flux_steps_range("flux_kontext") == (8, 30)
    assert flux_steps_range("flux3_klein") == (16, 16)
    assert flux_steps_range("fibo2_edit_turbo") == (4, 12)
    assert flux_steps_fixed("qwen_image_2_1_turbo")
    assert not flux_steps_fixed("flux3_klein")


@pytest.mark.parametrize(
    ("model", "efforts", "default"),
    [
        ("qwen4-max", ("none", "low", "high", "xhigh"), "high"),
        ("qwen/qwen4-max", ("none", "low", "high", "xhigh"), "high"),
        ("qwen3.8-max", ("none", "low", "medium", "xhigh"), "xhigh"),
        ("qwen3.7-max", (), "auto"),
    ],
)
def test_qwencloud_reasoning_metadata(model, efforts, default):
    assert is_qwencloud_reasoning_model(model)
    assert supports_qwencloud_reasoning_effort(model) is bool(efforts)
    assert is_qwen4_model(model) is ("qwen4" in model)
    assert qwencloud_reasoning_efforts(model) == efforts
    assert default_qwencloud_reasoning_effort(model) == default


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("qwen4-max", "minimal", "low"),
        ("qwen4-max", "medium", "high"),
        ("qwen4-max", "max", "xhigh"),
        ("qwen4-max", "xhigh", "xhigh"),
        ("qwen3.8-max", "high", "xhigh"),
        ("qwen3.8-max", "medium", "medium"),
    ],
)
def test_clamp_qwencloud_reasoning_effort(model, effort, expected):
    assert clamp_qwencloud_reasoning_effort(model, effort) == expected
