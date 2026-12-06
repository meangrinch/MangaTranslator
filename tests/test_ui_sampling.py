import pytest

from ui import callbacks, utils


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("Anthropic", "claude-opus-4-5-20251101"),
        ("OpenRouter", "anthropic/claude-opus-4.5"),
    ],
)
@pytest.mark.parametrize(
    ("reasoning_effort", "temp_interactive"), [("none", True), ("low", False)]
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
        lambda provider, model_name: (True, ["low", "none"], "none"),
    )
    temp = callbacks.handle_model_change("Anthropic", "claude-opus-4-5-20251101", 0.1)[
        0
    ]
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
