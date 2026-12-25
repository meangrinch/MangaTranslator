import pytest

from ui import callbacks, utils


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("Anthropic", "claude-sonnet-4-6"),
        ("OpenRouter", "anthropic/claude-sonnet-4.6"),
    ],
)
@pytest.mark.parametrize(
    ("reasoning_effort", "temp_interactive"), [("none", True), ("auto", False)]
)
def test_sampling_toggle_respects_reasoning_effort(
    provider, model, reasoning_effort, temp_interactive
):
    temp = callbacks.handle_use_custom_sampling_change(
        provider, model, reasoning_effort, True
    )[0]
    assert temp["interactive"] is temp_interactive
    assert temp["visible"] is temp_interactive


def test_model_change_sliders_follow_the_effort_it_selects(monkeypatch):
    monkeypatch.setattr(
        utils,
        "get_reasoning_effort_config",
        lambda provider, model_name: (True, ["auto", "none"], "none"),
    )
    temp = callbacks.handle_model_change("Anthropic", "claude-sonnet-4-6", 0.1)[0]
    assert temp["interactive"] is True


@pytest.mark.parametrize("provider", ["Z.ai", "OpenCode"])
def test_glm54_reasoning_effort_config_has_no_none_option(provider):
    assert utils.get_reasoning_effort_config(provider, "glm-5.4") == (
        True,
        ["max", "high", "low"],
        "high",
    )


def test_glm54_thinking_status_never_reports_no_thinking():
    assert utils.format_thinking_status("Z.ai", "glm-5.4", None) == " (thinking: high)"
    assert utils.format_thinking_status("Z.ai", "glm-5.4", "none") == " (thinking: low)"


def test_glm54_is_default_zai_model_and_visible_in_llm_ocr():
    import main
    from ui import settings_manager

    assert settings_manager.PROVIDER_MODELS["Z.ai"][0] == "glm-5.4"
    assert main.CLI_DEFAULT_MODELS["Z.ai"] == "glm-5.4"
    llm_ocr_models = [
        m
        for m in settings_manager.PROVIDER_MODELS["Z.ai"]
        if utils.is_zai_vision_model(m)
    ]
    assert "glm-5.4" in llm_ocr_models
    assert "glm-5.3" not in llm_ocr_models


@pytest.mark.parametrize("provider", ["OpenAI", "OpenCode", "OpenAI-Compatible"])
def test_gpt63_astra_reasoning_effort_config_has_no_none_option(provider):
    assert utils.get_reasoning_effort_config(provider, "gpt-6.3-astra") == (
        True,
        ["max", "xhigh", "high", "medium", "low"],
        "medium",
    )


def test_gpt63_astra_disables_sampling_and_is_default_openai_model():
    import main
    from ui import settings_manager

    assert utils.get_sampling_interactivity_for_effort(
        "OpenAI", "gpt-6.3-astra", "none"
    ) == (False, False)
    assert settings_manager.PROVIDER_MODELS["OpenAI"][0] == "gpt-6.3-astra"
    assert "gpt-6.3-astra-pro" not in settings_manager.PROVIDER_MODELS["OpenAI"]
    assert main.CLI_DEFAULT_MODELS["OpenAI"] == "gpt-6.3-astra"


def test_gemini_helium_offers_minimal_and_xhigh_and_defaults_to_high():
    from ui import settings_manager

    assert "gemini-helium" in settings_manager.PROVIDER_MODELS["Google"]
    assert utils.get_reasoning_effort_config("Google", "gemini-helium") == (
        True,
        ["xhigh", "high", "medium", "low", "minimal"],
        "high",
    )
    assert utils.get_reasoning_effort_config("OpenRouter", "google/gemini-helium") == (
        True,
        ["xhigh", "high", "medium", "low", "minimal", "none"],
        "high",
    )
    assert (
        utils.format_thinking_status("Google", "gemini-helium", None)
        == " (thinking: high)"
    )
    assert (
        utils.format_thinking_status("OpenRouter", "google/gemini-helium", None)
        == " (thinking: high)"
    )
    assert utils.get_sampling_slider_interactivity(
        "Google", "gemini-helium", "minimal", True
    ) == (False, False, False)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("Anthropic", "claude-opus-5-6"),
        ("Anthropic", "claude-sonnet-5-6"),
        ("OpenRouter", "anthropic/claude-opus-5.6"),
        ("OpenRouter", "anthropic/claude-sonnet-5.6"),
    ],
)
def test_claude_56_hides_thinking_disables_sampling_and_exposes_effort(provider, model):
    import main
    from ui import settings_manager

    assert settings_manager.PROVIDER_MODELS["Anthropic"][0] == "claude-opus-5-6"
    assert "claude-sonnet-5-6" in settings_manager.PROVIDER_MODELS["Anthropic"]
    assert main.CLI_DEFAULT_MODELS["Anthropic"] == "claude-opus-5-6"
    assert utils.get_reasoning_effort_config(provider, model) == (False, [], None)
    assert utils.get_effort_config(provider, model) == (
        True,
        ["max", "xhigh", "high", "medium", "low"],
        "medium",
    )
    assert utils.get_sampling_slider_interactivity(provider, model, "none", True) == (
        False,
        False,
        False,
    )
    assert utils.format_thinking_status(provider, model, None) == ""


@pytest.mark.parametrize("provider", ["Moonshot AI", "OpenCode"])
def test_kimi_k32_flash_reasoning_effort_config(provider):
    assert utils.get_reasoning_effort_config(provider, "kimi-k3.2-flash") == (
        True,
        ["max", "xhigh", "high", "medium", "low"],
        "high",
    )
    assert utils.get_reasoning_effort_config(provider, "kimi-k3.1-pro") == (
        True,
        ["max", "high", "low"],
        "high",
    )


def test_kimi_k32_flash_is_top_moonshot_model_and_disables_sampling():
    from ui import settings_manager

    assert settings_manager.PROVIDER_MODELS["Moonshot AI"][0] == "kimi-k3.2-flash"
    assert utils.get_sampling_slider_interactivity(
        "Moonshot AI", "kimi-k3.2-flash", "low", True
    ) == (False, False, False)
    assert (
        utils.format_thinking_status("Moonshot AI", "kimi-k3.2-flash", None)
        == " (thinking: high)"
    )
    assert (
        utils.format_thinking_status("Moonshot AI", "kimi-k3.2-flash", "none")
        == " (thinking: low)"
    )
