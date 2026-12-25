import os
import re
from pathlib import Path
from typing import Any

import gradio as gr
import requests
from PIL import Image

from core.config import env_api_key
from core.llm_defaults import get_provider_sampling_defaults
from utils.endpoints import openrouter_is_reasoning_model
from utils.endpoints.image_edit import register_openrouter_image_models
from utils.endpoints.openai_compatible import build_openai_compatible_url
from utils.logging import log_message
from utils.model_metadata import (
    FLUX_BACKENDS,
    FLUX_SDNQ_QUANT_LABELS,
    FLUX_SDNQ_QUANTS,
    NO_WEB_SEARCH_PROVIDERS,
    REASONING_MODEL_CHECKS,
    anthropic_effort_config,
    anthropic_model_flags,
    anthropic_omits_thinking_config,
    anthropic_reasoning_effort_config,
    anthropic_uses_adaptive_thinking_info,
    clamp_moonshot_reasoning_effort,
    clamp_zai_reasoning_effort,
    default_gemini_thinking_level,
    default_qwencloud_reasoning_effort,
    flux_method_backends,
    flux_sdnq_quants,
    gemini_thinking_levels,
    get_gpt5_generation,
    get_hy_mt2_sampling_defaults,
    get_max_tokens_cap,
    gpt6_reasoning_efforts,
    is_anthropic_model_family,
    is_anthropic_no_sampling_model,
    is_anthropic_reasoning_model,
    is_azure_url,
    is_deepseek_reasoning_model,
    is_deepseek_vision_model,
    is_gemini_3_plus_model,
    is_gemini_25_flash_lite_model,
    is_gemini_no_minimal_thinking_model,
    is_gemini_no_sampling_model,
    is_gemma_model,
    is_google_model_family,
    is_gpt5_chat_variant,
    is_gpt5_series,
    is_gpt6_series,
    is_gpt56_virtual_pro,
    is_hy_mt2_model,
    is_mimo_multimodal_model,
    is_mimo_reasoning_model,
    is_moonshot_reasoning_model,
    is_openai_compatible_reasoning_model,
    is_openai_model_family,
    is_openai_reasoning_model,
    is_opencode_chat_completions_model,
    is_opencode_multimodal_model,
    is_qwencloud_reasoning_model,
    is_xai_reasoning_model,
    is_zai_forced_thinking_model,
    is_zai_reasoning_model,
    is_zai_vision_model,
    meta_reasoning_efforts,
    moonshot_reasoning_efforts,
    qwencloud_reasoning_efforts,
    service_tiers_for_model,
    supports_gemini_code_execution,
    supports_gpt5_max_effort,
    supports_gpt5_xhigh_effort,
    supports_gpt6_none_effort,
    supports_meta_reasoning_effort,
    supports_moonshot_reasoning_effort,
    supports_openai_original_image_detail,
    supports_openai_verbosity,
    supports_qwencloud_reasoning_effort,
    supports_xai_reasoning_parameter,
    supports_zai_reasoning_effort,
    xai_reasoning_efforts,
)

from .settings_manager import (
    API_INPAINTING_MODELS,
    DEFAULT_SETTINGS,
    PROVIDER_MODELS,
    get_saved_settings,
)

_FLUX_BACKEND_LABELS = {
    "sdcpp": "sd.cpp",
    "sdnq": "SDNQ",
    "nunchaku": "Nunchaku (CUDA)",
}


def flux_backend_choices(method: str) -> list[tuple[str, str]]:
    """Backend radio choices for an inpainting method.

    Methods without a backend hide the radio but offer every backend, so the saved
    choice stays valid until a Flux method is selected again.
    """
    backends = flux_method_backends(method) or FLUX_BACKENDS
    return [(_FLUX_BACKEND_LABELS[backend], backend) for backend in backends]


def flux_sdnq_quant_choices(method: str) -> list[tuple[str, str]]:
    """SDNQ quant radio choices for an inpainting method.

    Single-quant methods hide the radio but keep all SDNQ quant choices valid so
    the saved choice survives until a multi-quant method is selected again.
    """
    quants = flux_sdnq_quants(method) or FLUX_SDNQ_QUANTS
    return [(FLUX_SDNQ_QUANT_LABELS.get(quant, quant), quant) for quant in quants]


def get_available_providers(ocr_method: str) -> list[str]:
    """Get list of available providers based on OCR method."""
    return list(PROVIDER_MODELS.keys())


ERROR_PREFIX = "❌ Error: "
SUCCESS_PREFIX = "✅ "

# Global caches for API models (Session-based)
OPENROUTER_MODEL_CACHE = {}
COMPATIBLE_MODEL_CACHE = {"url": None, "models": None}
OPENCODE_MODEL_CACHE: dict[str, Any] = {"zen": None, "go": None}


def get_available_font_packs(fonts_base_dir: Path) -> tuple[list[str], str | None]:
    """Get list of available font packs (subdirectories) in the fonts directory"""
    if not fonts_base_dir.exists():
        return [], None
    font_dirs = [d.name for d in fonts_base_dir.iterdir() if d.is_dir()]
    font_dirs.sort()

    default_font = font_dirs[0] if font_dirs else None

    return font_dirs, default_font


def is_valid_google_api_key(api_key: str) -> bool:
    """Return True for legacy traffic keys (AI...) or auth keys (AQ...)."""
    if api_key.startswith("AI") and len(api_key) == 39:
        return True
    return bool(api_key.startswith("AQ") and len(api_key) == 53)


def validate_api_key(api_key: str, provider: str) -> tuple[bool, str]:
    """Validate API key format based on provider."""
    # Use environment variable if field is empty
    if not api_key:
        api_key = env_api_key(provider)

    if not api_key and provider != "OpenAI-Compatible":
        return False, f"{provider} API key is required"
    elif not api_key and provider == "OpenAI-Compatible":
        return True, f"{provider} API key is optional and not provided."

    if provider == "Google" and not is_valid_google_api_key(api_key):
        return (
            False,
            "Invalid Google API key format (should start with 'AI' and be 39 chars, or start with 'AQ' and be 53 chars)",
        )
    if provider == "OpenAI" and not (api_key.startswith("sk-") and len(api_key) >= 48):
        return False, "Invalid OpenAI API key format (should start with 'sk-')"
    if provider == "Anthropic" and not (
        api_key.startswith("sk-ant-") and len(api_key) >= 100
    ):
        return False, "Invalid Anthropic API key format (should start with 'sk-ant-')"
    if provider == "SpaceXAI" and not api_key.startswith("xai-"):
        return False, "Invalid SpaceXAI API key format (should start with 'xai-')"
    if provider == "OpenRouter" and not (
        api_key.startswith("sk-or-") and len(api_key) >= 48
    ):
        return False, "Invalid OpenRouter API key format (should start with 'sk-or-')"
    if provider == "DeepSeek" and not api_key.startswith("sk-"):
        return False, "Invalid DeepSeek API key format (should start with 'sk-')"
    if provider == "Moonshot AI" and not api_key.startswith("sk-"):
        return False, "Invalid Moonshot AI API key format (should start with 'sk-')"
    if provider == "Xiaomi MiMo" and not (
        (api_key.startswith(("sk-", "tp-"))) and len(api_key) >= 8
    ):
        return (
            False,
            "Invalid Xiaomi MiMo API key format (should start with 'sk-' or 'tp-')",
        )
    if provider == "QwenCloud" and not (
        api_key.startswith("sk-") and len(api_key) >= 32
    ):
        return (
            False,
            "Invalid QwenCloud API key format (should start with 'sk-')",
        )
    if provider == "Meta Model" and not (
        api_key.startswith("LLM_") and len(api_key) >= 20
    ):
        return (
            False,
            "Invalid Meta Model API key format (should start with 'LLM_')",
        )
    if provider == "OpenCode" and not (
        (api_key.startswith(("sk-", "opencode-", "zen-", "go-"))) and len(api_key) >= 10
    ):
        return (
            False,
            "Invalid OpenCode API key format (should start with 'sk-', 'opencode-', 'zen-', or 'go-')",
        )
    # No specific format check for Z.ai or OpenAI-Compatible keys

    return True, f"{provider} API key format looks valid"


def validate_huggingface_token(token: str) -> tuple[bool, str]:
    """Validate HuggingFace token format."""
    if not token:
        token = os.environ.get("HF_TOKEN", "")

    if not token:
        return True, "HuggingFace token is optional and not provided."

    if not token.startswith("hf_"):
        return False, "Invalid HuggingFace token format (should start with 'hf_')"

    return True, "HuggingFace token format looks valid"


def validate_image(image: Any) -> tuple[bool, str]:
    """Validate uploaded image (accepts path or PIL Image)"""
    if image is None:
        return False, "Please upload an image"

    try:
        if isinstance(image, (str, Path)):
            img = Image.open(image)
            filepath = Path(image)
            if filepath.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                return False, "Unsupported image format. Please use JPEG, PNG or WEBP."
        elif isinstance(image, Image.Image):
            img = image
        else:
            return False, f"Unexpected image type: {type(image)}"

        width, height = img.size
        if width < 600 or height < 600:
            return (
                False,
                f"Image dimensions too small ({width}x{height}). Min recommended size is 600x600.",
            )

        return True, "Image is valid"
    except FileNotFoundError:
        return False, f"Invalid image path: {image}"
    except Exception as e:
        return False, f"Invalid image: {e!s}"


def validate_font_directory(font_dir: Path) -> tuple[bool, str]:
    """Validate that the font directory contains at least one font file"""
    if not font_dir.exists():
        return (
            False,
            f"Font directory '{font_dir.name}' not found at {font_dir.resolve()}",
        )
    if not font_dir.is_dir():
        return False, f"Path '{font_dir.name}' is not a directory."

    font_files = list(font_dir.glob("*.ttf")) + list(font_dir.glob("*.otf"))
    if not font_files:
        return (
            False,
            f"No font files (.ttf or .otf) found in '{font_dir.name}' directory",
        )

    return True, f"Found {len(font_files)} font files in directory"


def update_font_dropdown(fonts_base_dir: Path):
    """Update the font pack dropdown list"""
    try:
        font_packs, _ = get_available_font_packs(fonts_base_dir)
        saved_settings = get_saved_settings()
        current_font = saved_settings.get("font_pack")
        selected_font_val = (
            current_font
            if current_font in font_packs
            else (font_packs[0] if font_packs else None)
        )

        current_batch_font = saved_settings.get("batch_font_pack")
        selected_batch_font_val = (
            current_batch_font
            if current_batch_font in font_packs
            else (font_packs[0] if font_packs else None)
        )

        return (
            gr.update(choices=font_packs, value=selected_font_val),
            gr.update(choices=font_packs, value=selected_batch_font_val),
            f"{SUCCESS_PREFIX}Found {len(font_packs)} font packs",
        )
    except Exception as e:
        return gr.update(choices=[]), gr.update(choices=[]), f"{ERROR_PREFIX}{e!s}"


def refresh_models_and_fonts(fonts_base_dir: Path):
    """Update font dropdown lists; also clears dynamic model caches."""
    OPENROUTER_MODEL_CACHE.clear()
    COMPATIBLE_MODEL_CACHE.update({"url": None, "models": None})
    OPENCODE_MODEL_CACHE.update({"zen": None, "go": None})
    try:
        font_packs, _ = get_available_font_packs(fonts_base_dir)
        saved_settings = get_saved_settings()
        current_font = saved_settings.get("font_pack")
        selected_font_val = (
            current_font
            if current_font in font_packs
            else (font_packs[0] if font_packs else None)
        )
        single_font_result = gr.update(choices=font_packs, value=selected_font_val)

        current_batch_font = saved_settings.get("batch_font_pack")
        selected_batch_font_val = (
            current_batch_font
            if current_batch_font in font_packs
            else (font_packs[0] if font_packs else None)
        )
        batch_font_result = gr.update(choices=font_packs, value=selected_batch_font_val)

        osb_choices = ["", *font_packs]
        current_sfx_font = saved_settings.get("outside_text_sfx_font_pack")
        selected_sfx_font_val = (
            current_sfx_font if current_sfx_font in osb_choices else ""
        )
        sfx_font_result = gr.update(choices=osb_choices, value=selected_sfx_font_val)

        current_narration_font = saved_settings.get("outside_text_narration_font_pack")
        selected_narration_font_val = (
            current_narration_font if current_narration_font in osb_choices else ""
        )
        narration_font_result = gr.update(
            choices=osb_choices, value=selected_narration_font_val
        )

        font_count = len(font_packs)
        font_text = "1 font pack" if font_count == 1 else f"{font_count} font packs"
        gr.Info(f"Found {font_text}")

        return (
            single_font_result,
            batch_font_result,
            sfx_font_result,
            narration_font_result,
        )
    except Exception as e:
        gr.Warning(f"Error refreshing resources: {e!s}")
        font_packs, _ = get_available_font_packs(fonts_base_dir)
        return (
            gr.update(choices=font_packs),
            gr.update(choices=font_packs),
            gr.update(choices=["", *font_packs]),
            gr.update(choices=["", *font_packs]),
        )


def is_reasoning_model(provider: str, model_name: str | None) -> bool:
    """Check if a model is reasoning-capable based on provider and model name."""
    if not model_name:
        return False

    if provider == "OpenRouter":
        try:
            return openrouter_is_reasoning_model(model_name, debug=False)
        except Exception:
            return False
    check = REASONING_MODEL_CHECKS.get(provider)
    return check(model_name) if check else False


def get_enable_web_search_label_and_info(provider: str) -> tuple[str, str]:
    """
    Returns the label and info text for the enable_web_search checkbox based on provider.

    Args:
        provider: The provider name

    Returns:
        Tuple of (label, info) strings
    """
    # All providers use the same label
    label = "Enable Web Search"

    info_map = {
        "Google": (
            "Use Gemini's web search for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "OpenAI": (
            "Use OpenAI's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "Anthropic": (
            "Use Anthropic's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "SpaceXAI": (
            "Use SpaceXAI's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "Meta Model": (
            "Use Meta Model's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "DeepSeek": (
            "Use DeepSeek's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "Z.ai": (
            "Use Z.ai's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "Xiaomi MiMo": (
            "Use Xiaomi MiMo's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "QwenCloud": (
            "Use QwenCloud's web search tool for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
        "OpenRouter": (
            "Use the model's built-in web search through OpenRouter for up-to-date information. "
            "Might improve translation quality. Can be used with 'special instructions' to discover more information."
        ),
    }

    info = info_map.get(
        provider,
        "Enable web search for up-to-date information. Might improve translation quality.",
    )
    return (label, info)


def get_reasoning_effort_label(provider: str, model_name: str | None = None) -> str:
    """
    Returns the label for the reasoning_effort dropdown based on provider/model.

    Args:
        provider: The provider name
        model_name: The model name (optional)

    Returns:
        Label string:
        - "Thinking Level" for Gemini 3 models
        - "Thinking Budget" for Google reasoning models (non-Gemini 3)
        - "Extended Thinking" for Anthropic reasoning models
        - "Multi-Agent Depth" for SpaceXAI multi-agent models
        - "Reasoning Effort" otherwise
    """
    if not model_name:
        return "Reasoning Effort"

    gemini3 = is_gemini_3_plus_model(model_name)
    gemma = is_gemma_model(model_name)

    if provider == "SpaceXAI" and "multi-agent" in model_name.lower():
        return "Multi-Agent Depth"
    elif (provider in {"Google", "OpenRouter"}) and (gemini3 or gemma):
        return "Thinking Level"
    elif (
        provider == "Google"
        and is_reasoning_model(provider, model_name)
        and not gemini3
        and not gemma
    ):
        return "Thinking Budget"
    elif provider == "OpenRouter":
        if (
            is_google_model_family(model_name)
            and is_reasoning_model(provider, model_name)
            and not gemini3
        ):
            return "Thinking Budget"
        elif is_anthropic_model_family(model_name) and is_anthropic_reasoning_model(
            model_name
        ):
            return "Extended Thinking"
    elif provider == "Anthropic" and is_anthropic_reasoning_model(model_name):
        return "Extended Thinking"
    else:
        return "Reasoning Effort"


def get_reasoning_effort_info_text(
    provider: str, model_name: str | None = None, choices: list[str] | None = None
) -> str:
    """Get provider-specific info text for reasoning effort dropdown."""
    if choices is None:
        choices = []

    if provider == "Google":
        if is_gemini_3_plus_model(model_name) or is_gemma_model(model_name):
            return "Controls model's internal reasoning effort."
        base_text = "Controls reasoning token allocation relative to 'max_tokens'"
    elif provider == "Anthropic":
        return (
            "Enables or disables adaptive thinking (auto=model decides, none=disabled)."
        )
    elif provider == "OpenAI":
        return "Controls model's internal reasoning effort."
    elif provider == "SpaceXAI":
        if model_name and "multi-agent" in model_name.lower():
            return (
                "Controls SpaceXAI multi-agent agent count "
                "(low/medium=4 agents, high/xhigh=16 agents)."
            )
        if supports_xai_reasoning_parameter(model_name):
            return "Controls model's internal reasoning effort."
        return "Grok reasons automatically; no configurable reasoning effort is sent."
    elif provider == "Moonshot AI":
        if supports_moonshot_reasoning_effort(model_name):
            return "Controls model's internal reasoning effort."
        return "Enables or disables model thinking (auto=enabled, none=disabled)."
    elif provider == "Xiaomi MiMo":
        return "Enables or disables model thinking (auto=enabled, none=disabled)."
    elif provider == "QwenCloud":
        if supports_qwencloud_reasoning_effort(model_name):
            return "Controls model's internal reasoning effort."
        return "Enables or disables model thinking (auto=enabled, none=disabled)."
    elif provider in {"Meta Model", "OpenCode", "DeepSeek"}:
        return "Controls model's internal reasoning effort."
    elif provider == "Z.ai":
        if supports_zai_reasoning_effort(model_name):
            return "Controls model's internal reasoning effort."
        return "Enables or disables model thinking (auto=enabled, none=disabled)."
    elif provider == "OpenRouter" and model_name:
        if is_anthropic_model_family(
            model_name
        ) and anthropic_uses_adaptive_thinking_info(model_name):
            return "Enables or disables adaptive thinking (auto=model decides, none=disabled)."
        elif (
            (
                is_openai_model_family(model_name)
                and is_openai_reasoning_model(model_name)
            )
            or is_xai_reasoning_model(model_name)
            or is_gemini_3_plus_model(model_name)
            or is_gemma_model(model_name)
        ):
            return "Controls model's internal reasoning effort."
        else:
            base_text = (
                "Controls reasoning token budget allocation relative to 'max_tokens'"
            )
    else:
        base_text = "Controls reasoning token budget allocation relative to max_tokens"

    options = []
    if "auto" in choices:
        options.append("auto=model decides")
    if "max" in choices:
        options.append("max=maximum effort")
    if "xhigh" in choices:
        options.append("xhigh=95%")
    if "high" in choices:
        options.append("high=80%")
    if "medium" in choices:
        options.append("medium=50%")
    if "low" in choices:
        options.append("low=20%")
    if "minimal" in choices:
        options.append("minimal=10%")
    if "none" in choices:
        options.append("none=disabled")

    if options:
        return f"{base_text} ({', '.join(options)})."
    else:
        return base_text + "."


def get_reasoning_effort_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str | None]:
    """
    Get reasoning effort configuration for a provider/model combination.

    Returns:
        Tuple of (visible, choices, default_value)
    """
    if not model_name:
        return False, [], None

    lm = model_name.lower()

    if provider == "Google":
        is_reasoning = is_reasoning_model(provider, model_name)
        if not is_reasoning:
            return False, [], None

        thinking_levels = gemini_thinking_levels(model_name)
        if thinking_levels:
            # Listed strongest first
            return (
                True,
                list(reversed(thinking_levels)),
                default_gemini_thinking_level(model_name),
            )

        # Gemini 2.5 Flash-Lite takes a token budget
        return True, ["auto", "high", "medium", "low", "minimal", "none"], "auto"

    elif provider == "OpenAI":
        if not is_openai_reasoning_model(model_name):
            return False, [], None

        if "chat" in lm:
            return False, [], None

        if is_gpt6_series(model_name):
            return True, gpt6_reasoning_efforts(model_name), "medium"

        gen = get_gpt5_generation(model_name)

        if "-pro" in lm:
            # GPT-5.6 pro is reasoning.mode=pro; effort is independent (full 5.6 set).
            if is_gpt56_virtual_pro(model_name) or supports_gpt5_max_effort(model_name):
                return (
                    True,
                    ["max", "xhigh", "high", "medium", "low", "none"],
                    "medium",
                )
            if gen in ("5.4", "5.2"):
                return True, ["xhigh", "high", "medium"], "medium"
            return True, ["high", "medium", "low"], "medium"

        if supports_gpt5_max_effort(model_name):
            return True, ["max", "xhigh", "high", "medium", "low", "none"], "medium"
        if supports_gpt5_xhigh_effort(model_name):
            return True, ["xhigh", "high", "medium", "low", "none"], "medium"
        return True, ["high", "medium", "low", "none"], "medium"

    elif provider == "Anthropic":
        return anthropic_reasoning_effort_config(model_name)

    elif provider == "SpaceXAI":
        if not supports_xai_reasoning_parameter(model_name):
            return False, [], None
        # Listed strongest first
        return True, list(reversed(xai_reasoning_efforts(model_name))), "medium"

    elif provider == "DeepSeek":
        if is_deepseek_reasoning_model(model_name):
            return True, ["max", "high", "low", "none"], "high"
        return False, [], None

    elif provider == "Z.ai":
        is_reasoning = is_zai_reasoning_model(model_name)
        if not is_reasoning:
            return False, [], None
        if is_zai_forced_thinking_model(model_name):
            return True, ["max", "high", "low"], "high"
        if supports_zai_reasoning_effort(model_name):
            return True, ["max", "high", "low", "none"], "high"
        return True, ["auto", "none"], "auto"

    elif provider == "Moonshot AI":
        if supports_moonshot_reasoning_effort(model_name):
            return (
                True,
                list(reversed(moonshot_reasoning_efforts(model_name))),
                "high",
            )
        if is_moonshot_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        return False, [], None

    elif provider == "Xiaomi MiMo":
        if is_mimo_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        return False, [], None

    elif provider == "QwenCloud":
        if supports_qwencloud_reasoning_effort(model_name):
            return (
                True,
                list(reversed(qwencloud_reasoning_efforts(model_name))),
                default_qwencloud_reasoning_effort(model_name),
            )
        if is_qwencloud_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        return False, [], None

    elif provider == "Meta Model":
        efforts = meta_reasoning_efforts(model_name)
        if efforts:
            return True, list(reversed(efforts)), "medium"
        return False, [], None

    elif provider == "OpenCode":
        if not model_name:
            return False, [], None
        if is_deepseek_reasoning_model(model_name):
            return True, ["max", "high", "low", "none"], "high"
        if supports_qwencloud_reasoning_effort(model_name):
            return (
                True,
                list(reversed(qwencloud_reasoning_efforts(model_name))),
                default_qwencloud_reasoning_effort(model_name),
            )
        if is_qwencloud_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        if is_zai_forced_thinking_model(model_name):
            return True, ["max", "high", "low"], "high"
        if supports_zai_reasoning_effort(model_name):
            return True, ["max", "high", "low", "none"], "high"
        if is_zai_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        if supports_moonshot_reasoning_effort(model_name):
            return (
                True,
                list(reversed(moonshot_reasoning_efforts(model_name))),
                "high",
            )
        if is_moonshot_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        if is_mimo_reasoning_model(model_name):
            return True, ["auto", "none"], "auto"
        if is_openai_reasoning_model(model_name):
            if is_gpt6_series(model_name):
                return True, gpt6_reasoning_efforts(model_name), "medium"
            return True, ["high", "medium", "low", "none"], "medium"
        if is_xai_reasoning_model(model_name):
            return True, ["high", "medium", "low", "none"], "medium"
        if supports_meta_reasoning_effort(model_name):
            return True, list(reversed(meta_reasoning_efforts(model_name))), "medium"
        if is_anthropic_reasoning_model(model_name):
            return anthropic_reasoning_effort_config(model_name)
        return False, [], None

    elif provider == "OpenRouter":
        lm = model_name.lower()
        if is_google_model_family(model_name):
            is_reasoning = is_reasoning_model(provider, model_name)
            if not is_reasoning:
                return False, [], None

            if is_gemma_model(model_name):
                return True, ["high", "minimal"], "high"

            if is_gemini_no_minimal_thinking_model(model_name):
                return (
                    True,
                    ["xhigh", "high", "medium", "low", "none"],
                    default_gemini_thinking_level(model_name),
                )

            return (
                True,
                ["xhigh", "high", "medium", "low", "minimal", "none"],
                default_gemini_thinking_level(model_name),
            )

        if is_anthropic_model_family(model_name):
            return anthropic_reasoning_effort_config(model_name)

        try:
            is_reasoning = openrouter_is_reasoning_model(model_name, debug=False)
        except Exception:
            is_reasoning = False

        if is_reasoning:
            return True, ["xhigh", "high", "medium", "low", "minimal", "none"], "medium"

        return False, [], None

    elif provider == "OpenAI-Compatible":
        if not model_name:
            return False, [], None
        if is_anthropic_model_family(model_name):
            return anthropic_reasoning_effort_config(model_name)
        if is_openai_model_family(model_name) and is_openai_reasoning_model(model_name):
            if is_gpt6_series(model_name):
                return True, gpt6_reasoning_efforts(model_name), "medium"
            return True, ["high", "medium", "low", "none"], "medium"
        if is_openai_compatible_reasoning_model(model_name):
            return True, ["high", "medium", "low", "none"], "medium"
        return False, [], None

    return False, [], None


def get_effort_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str | None]:
    """
    Get effort configuration for Claude Opus/Sonnet 4.6+, Haiku 5.5+, and Fable 5+ models (Anthropic/OpenRouter/OpenAI-Compatible).

    Returns:
        Tuple of (visible, choices, default_value)
    """
    if provider not in ("Anthropic", "OpenRouter", "OpenAI-Compatible"):
        return False, [], None
    if provider in (
        "OpenRouter",
        "OpenAI-Compatible",
    ) and not is_anthropic_model_family(model_name):
        return False, [], None

    return anthropic_effort_config(model_name)


def get_verbosity_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str | None]:
    """
    Get verbosity configuration for GPT-5 and GPT-6 series models (OpenAI/OpenRouter/OpenAI-Compatible).

    Returns:
        Tuple of (visible, choices, default_value)
    """
    if provider not in ("OpenAI", "OpenRouter", "OpenAI-Compatible"):
        return False, [], None

    if supports_openai_verbosity(model_name):
        return True, ["high", "medium", "low"], "low"

    return False, [], None


def get_sampling_interactivity_for_effort(
    provider: str, model_name: str | None, reasoning_effort: str | None = None
) -> tuple[bool, bool]:
    """Whether temp/top_p sliders should be interactive given the current reasoning effort.

    For GPT-5 series (non-chat): only allowed when effort is 'none'.
    For other OpenAI reasoning models (GPT-6): never allowed (except 6.0 Sol/Luna and 6.1 Terra when effort is 'none').
    For DeepSeek reasoning models: only allowed when effort is 'none'.
    For Claude models that accept sampling params: only allowed while thinking is off.
    Returns (temp_interactive, top_p_interactive).
    """
    if (
        (
            provider == "Anthropic"
            or (provider == "OpenRouter" and is_anthropic_model_family(model_name))
        )
        and is_anthropic_reasoning_model(model_name)
        and not is_anthropic_no_sampling_model(model_name)
    ):
        allow = reasoning_effort == "none"
        return allow, allow

    if provider == "DeepSeek" and is_deepseek_reasoning_model(model_name):
        allow = reasoning_effort == "none"
        return allow, allow

    if provider not in ("OpenAI", "OpenRouter"):
        return True, True

    if not is_openai_reasoning_model(model_name) or is_gpt5_chat_variant(model_name):
        return True, True

    if is_gpt5_series(model_name):
        allow = reasoning_effort == "none"
        return allow, allow

    if is_gpt6_series(model_name) and supports_gpt6_none_effort(model_name):
        allow = reasoning_effort == "none"
        return allow, allow

    return False, False


def _model_disallows_all_sampling_params(provider: str, model_name: str | None) -> bool:
    """Models that reject temperature/top-k at the API (e.g. Claude Opus 4.7+, Gemini 3.6+ Flash, Gemini 3.5 Flash Lite)."""
    if provider == "Anthropic":
        return is_anthropic_no_sampling_model(model_name)
    if provider == "OpenRouter" and is_anthropic_model_family(model_name):
        return is_anthropic_no_sampling_model(model_name)
    if provider == "Moonshot AI":
        return is_moonshot_reasoning_model(model_name)
    if provider == "Google" or (
        provider == "OpenRouter" and is_google_model_family(model_name)
    ):
        return is_gemini_no_sampling_model(model_name)
    return False


def get_sampling_slider_interactivity(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None = None,
    use_custom_sampling: bool = True,
) -> tuple[bool, bool, bool]:
    """Return (temp, top_p, top_k) slider interactivity for the current provider/model."""
    if not use_custom_sampling:
        return False, False, False

    temp_interactive, top_p_interactive = get_sampling_interactivity_for_effort(
        provider, model_name, reasoning_effort
    )
    top_k_interactive = True

    if provider == "Anthropic":
        top_k_interactive = False
        top_p_interactive = False
    elif provider in (
        "OpenAI",
        "SpaceXAI",
        "Meta Model",
        "DeepSeek",
        "Z.ai",
        "Moonshot AI",
        "Xiaomi MiMo",
        "QwenCloud",
        "OpenCode",
    ):
        top_k_interactive = False
    elif provider in ("OpenRouter", "OpenAI-Compatible"):
        is_anthropic_model = is_anthropic_model_family(model_name)
        is_openai_model = is_openai_model_family(model_name)
        if is_anthropic_model:
            top_p_interactive = False
        if is_openai_model or is_anthropic_model:
            top_k_interactive = False

    if _model_disallows_all_sampling_params(provider, model_name):
        temp_interactive = False
        top_p_interactive = False
        top_k_interactive = False

    return temp_interactive, top_p_interactive, top_k_interactive


def is_use_custom_sampling_visible(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None = None,
) -> bool:
    """Show the toggle only when at least one sampling slider can be adjusted."""
    temp, top_p, top_k = get_sampling_slider_interactivity(
        provider, model_name, reasoning_effort, use_custom_sampling=True
    )
    return temp or top_p or top_k


def get_temperature_max(provider: str, model_name: str | None) -> float:
    if provider == "Anthropic" or is_anthropic_model_family(model_name):
        return 1.0
    return 2.0


def get_media_resolution_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str]:
    """
    Get media resolution configuration for a provider/model combination.

    Returns:
        Tuple of (visible, choices, info_text)
    """
    if provider == "Google" and is_gemini_3_plus_model(model_name):
        return (
            True,
            ["auto", "high", "medium", "low"],
            "Resolution for Gemini to process images.",
        )
    elif provider == "SpaceXAI":
        return (True, ["auto", "high", "low"], "Resolution for Grok to process images.")

    return False, ["auto"], ""


def get_image_detail_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str, str]:
    """Get image detail configuration for a provider/model combination."""
    if provider in ("OpenRouter", "OpenAI-Compatible"):
        if not is_openai_model_family(model_name):
            return False, ["auto"], "auto", ""
    elif provider != "OpenAI":
        return False, ["auto"], "auto", ""

    choices = ["auto", "high", "low"]
    info = "Detail level for OpenAI to process bubble/context images."

    if supports_openai_original_image_detail(model_name):
        choices = ["auto", "original", "high", "low"]
        info += " 'original' is available on GPT-5.4+ models."

    lm = (model_name or "").lower()
    if "gpt-5.5" in lm or "gpt-5.6" in lm:
        info += " On GPT-5.5/5.6, 'auto' is the same as 'original'."

    return True, choices, "auto", info


def get_service_tier_config(
    provider: str, model_name: str | None
) -> tuple[bool, list[str], str, str]:
    """Get service tier configuration for Google Gemini and OpenAI models."""
    tiers = service_tiers_for_model(provider, model_name)
    if not tiers:
        return False, ["standard"], "standard", ""

    if provider == "Google":
        info = (
            "Processing tier for Google Gemini. 'flex' is 50% cheaper with higher "
            "latency; 'priority' is faster at 1.8x cost."
        )
    elif "flex" in tiers:
        info = (
            "Processing tier for OpenAI. 'flex' is 50% cheaper with higher latency; "
            "'priority' (Fast mode) is faster at 2x cost."
        )
    else:
        info = (
            "Processing tier for OpenAI. 'priority' (Fast mode) is faster at 2x cost. "
            "'flex' is unavailable on GPT-6.2+."
        )

    return True, list(tiers), "standard", info


def is_code_execution_visible(provider: str, model_name: str | None) -> bool:
    """Check if code execution checkbox should be visible (Gemini 3+ on Google only)."""
    return provider == "Google" and supports_gemini_code_execution(model_name)


def update_translation_ui(
    provider: str,
    ocr_method: str = "LLM",
    use_custom_sampling: bool = True,
    opencode_tier: str | None = None,
):
    """Updates API key/URL visibility, model dropdown, temp slider max, and top_k interactivity.

    Args:
        provider: The selected translation provider
        ocr_method: OCR method ("LLM", "manga-ocr", or "paddleocr-vl-1.6"). Used to filter vision-only models.
        use_custom_sampling: Whether custom sampling controls are enabled.
        opencode_tier: OpenCode tier selection ("zen" or "go").
    """
    saved_settings = get_saved_settings()
    provider_models_dict = saved_settings.get(
        "provider_models", DEFAULT_SETTINGS["provider_models"]
    )
    remembered_model = provider_models_dict.get(provider)
    models = PROVIDER_MODELS.get(provider, [])

    if provider == "Z.ai" and ocr_method == "LLM":
        models = [m for m in models if is_zai_vision_model(m)]
    elif provider == "Xiaomi MiMo" and ocr_method == "LLM":
        models = [m for m in models if is_mimo_multimodal_model(m)]
    elif provider == "DeepSeek" and ocr_method == "LLM":
        models = [m for m in models if is_deepseek_vision_model(m)]

    selected_model = (
        remembered_model
        if remembered_model in models
        else (models[0] if models else None)
    )

    google_visible_update = gr.update(visible=(provider == "Google"))
    openai_visible_update = gr.update(visible=(provider == "OpenAI"))
    anthropic_visible_update = gr.update(visible=(provider == "Anthropic"))
    xai_visible_update = gr.update(visible=(provider == "SpaceXAI"))
    meta_visible_update = gr.update(visible=(provider == "Meta Model"))
    deepseek_visible_update = gr.update(visible=(provider == "DeepSeek"))
    zai_visible_update = gr.update(visible=(provider == "Z.ai"))
    moonshot_visible_update = gr.update(visible=(provider == "Moonshot AI"))
    mimo_visible_update = gr.update(visible=(provider == "Xiaomi MiMo"))
    qwencloud_visible_update = gr.update(visible=(provider == "QwenCloud"))
    opencode_visible_update = gr.update(visible=(provider == "OpenCode"))
    opencode_tier_visible_update = gr.update(visible=(provider == "OpenCode"))
    openrouter_visible_update = gr.update(visible=(provider == "OpenRouter"))
    openai_compatible_url_visible_update = gr.update(
        visible=(provider == "OpenAI-Compatible")
    )
    openai_compatible_key_visible_update = gr.update(
        visible=(provider == "OpenAI-Compatible")
    )
    if provider in ("OpenRouter", "OpenAI-Compatible", "OpenCode"):
        cached_models = (
            OPENCODE_MODEL_CACHE.get(
                "go" if "go" in (opencode_tier or "").lower() else "zen"
            )
            if provider == "OpenCode"
            else None
        )
        if cached_models:
            if ocr_method == "LLM":
                available_choices = [
                    m for m in cached_models if is_opencode_multimodal_model(m)
                ]
            else:
                available_choices = list(cached_models)
            selected_model = (
                remembered_model
                if remembered_model in available_choices
                else (available_choices[0] if available_choices else None)
            )
            model_update = gr.update(choices=available_choices, value=selected_model)
        else:
            model_update = gr.update(
                value=remembered_model,
                choices=[remembered_model] if remembered_model else [],
            )
    else:
        model_update = gr.update(choices=models, value=selected_model)

    sampling_defaults = get_provider_sampling_defaults(provider)
    default_temp = float(sampling_defaults["temperature"])
    default_top_p = float(sampling_defaults["top_p"])
    default_top_k = int(sampling_defaults["top_k"])

    temp_max = get_temperature_max(provider, remembered_model)
    new_temp_value = min(default_temp, temp_max)

    reasoning_effort_visible, reasoning_choices, reasoning_default_value = (
        get_reasoning_effort_config(provider, remembered_model)
    )
    if reasoning_choices and reasoning_default_value not in reasoning_choices:
        reasoning_default_value = reasoning_choices[0] if reasoning_choices else None
    elif not reasoning_choices:
        reasoning_default_value = None

    # Sliders follow the effort the radio is reset to below
    temp_interactive, top_p_interactive, top_k_interactive = (
        get_sampling_slider_interactivity(
            provider,
            remembered_model,
            reasoning_default_value,
            use_custom_sampling=use_custom_sampling,
        )
    )
    use_custom_sampling_visible = is_use_custom_sampling_visible(
        provider, remembered_model, reasoning_default_value
    )

    temp_update = gr.update(
        maximum=temp_max,
        value=new_temp_value,
        interactive=temp_interactive,
        visible=use_custom_sampling_visible,
    )
    top_k_update = gr.update(
        interactive=top_k_interactive,
        value=default_top_k,
        visible=use_custom_sampling_visible,
    )
    top_p_update = gr.update(
        value=default_top_p,
        interactive=top_p_interactive,
        visible=use_custom_sampling_visible,
    )
    use_custom_sampling_update = gr.update(visible=use_custom_sampling_visible)

    if remembered_model:
        is_reasoning = is_reasoning_model(provider, remembered_model)
        max_tokens_value = 32768 if is_reasoning else 4096
    else:
        max_tokens_value = 4096

    max_tokens_cap = get_max_tokens_cap(provider, remembered_model)
    max_tokens_maximum = max_tokens_cap if max_tokens_cap is not None else 63488
    max_tokens_value = min(max_tokens_value, max_tokens_maximum)
    max_tokens_update = gr.update(value=max_tokens_value, maximum=max_tokens_maximum)

    is_gemini_3_google = provider == "Google" and is_gemini_3_plus_model(
        remembered_model
    )
    is_gemini_3_openrouter = provider == "OpenRouter" and is_gemini_3_plus_model(
        remembered_model
    )

    enable_web_search_visible = provider not in NO_WEB_SEARCH_PROVIDERS
    enable_web_search_label, enable_web_search_info = (
        get_enable_web_search_label_and_info(provider)
    )

    enable_web_search_update = gr.update(
        visible=enable_web_search_visible,
        label=enable_web_search_label,
        info=enable_web_search_info,
    )

    is_gemini_3 = is_gemini_3_google or is_gemini_3_openrouter
    media_resolution_visible = provider == "Google" and not is_gemini_3
    media_resolution_update = gr.update(visible=media_resolution_visible)

    # Gemini 3 and SpaceXAI specific dropdowns
    mr_visible, mr_choices, mr_info_base = get_media_resolution_config(
        provider, remembered_model
    )

    mr_bubbles_info = mr_info_base.replace("process images", "process bubble images")

    mr_update_kwargs = {
        "visible": mr_visible,
        "choices": mr_choices,
    }
    if not mr_visible:
        mr_update_kwargs["value"] = "auto"

    media_resolution_bubbles_update = gr.update(
        info=mr_bubbles_info, **mr_update_kwargs
    )

    mr_context_info = mr_info_base.replace(
        "process images", "process context (full page) images"
    )
    media_resolution_context_update = gr.update(
        info=mr_context_info, **mr_update_kwargs
    )

    reasoning_info_text = get_reasoning_effort_info_text(
        provider, remembered_model, reasoning_choices
    )

    reasoning_effort_label = get_reasoning_effort_label(provider, remembered_model)

    reasoning_effort_visible_update = gr.update(
        visible=reasoning_effort_visible,
        choices=reasoning_choices,
        value=reasoning_default_value,
        label=reasoning_effort_label,
        info=reasoning_info_text,
    )

    # Effort dropdown (Claude Opus/Sonnet 4.6+, Haiku 5.5+, Fable 5+)
    effort_visible, effort_choices, effort_default_value = get_effort_config(
        provider, remembered_model
    )
    effort_update = gr.update(
        visible=effort_visible,
        choices=effort_choices,
        value=effort_default_value,
    )

    enable_code_execution_update = gr.update(
        visible=is_code_execution_visible(provider, remembered_model)
    )

    (
        image_detail_visible,
        image_detail_choices,
        image_detail_default,
        image_detail_info,
    ) = get_image_detail_config(provider, remembered_model)
    image_detail_update = gr.update(
        visible=image_detail_visible,
        choices=image_detail_choices,
        value=image_detail_default,
        info=image_detail_info,
    )

    # Verbosity dropdown (GPT-5 and GPT-6 series)
    verbosity_visible, verbosity_choices, verbosity_default_value = (
        get_verbosity_config(provider, remembered_model)
    )
    verbosity_update = gr.update(
        visible=verbosity_visible,
        choices=verbosity_choices,
        value=verbosity_default_value,
    )

    (
        service_tier_visible,
        service_tier_choices,
        service_tier_default,
        service_tier_info,
    ) = get_service_tier_config(provider, remembered_model)
    saved_service_tier = saved_settings.get("service_tier", service_tier_default)
    service_tier_value = (
        saved_service_tier
        if saved_service_tier in service_tier_choices
        else service_tier_default
    )
    service_tier_update = gr.update(
        visible=service_tier_visible,
        choices=service_tier_choices,
        value=service_tier_value,
        info=service_tier_info,
    )

    return (
        google_visible_update,
        openai_visible_update,
        anthropic_visible_update,
        xai_visible_update,
        meta_visible_update,
        deepseek_visible_update,
        zai_visible_update,
        moonshot_visible_update,
        mimo_visible_update,
        qwencloud_visible_update,
        opencode_visible_update,
        opencode_tier_visible_update,
        openrouter_visible_update,
        openai_compatible_url_visible_update,
        openai_compatible_key_visible_update,
        model_update,
        temp_update,
        top_p_update,
        top_k_update,
        max_tokens_update,
        use_custom_sampling_update,
        enable_web_search_update,
        enable_code_execution_update,
        image_detail_update,
        media_resolution_update,
        media_resolution_bubbles_update,
        media_resolution_context_update,
        reasoning_effort_visible_update,
        effort_update,
        verbosity_update,
        service_tier_update,
    )


def update_params_for_model(
    provider: str,
    model_name: str | None,
    current_temp: float,
    use_custom_sampling: bool = True,
    current_service_tier: str | None = None,
):
    """Adjusts temp/top_k sliders and visibility toggles based on selected provider/model."""
    if not provider:
        return gr.update(), gr.update()

    temp_max = get_temperature_max(provider, model_name)
    reasoning_visible, reasoning_choices, default_val = get_reasoning_effort_config(
        provider, model_name
    )

    if default_val in reasoning_choices:
        value = default_val
    elif reasoning_choices:
        value = reasoning_choices[0]
    else:
        value = None

    # Sliders follow the effort the radio is reset to below
    temp_interactive, top_p_interactive, top_k_interactive = (
        get_sampling_slider_interactivity(
            provider, model_name, value, use_custom_sampling=use_custom_sampling
        )
    )
    use_custom_sampling_visible = is_use_custom_sampling_visible(
        provider, model_name, value
    )

    if is_hy_mt2_model(model_name):
        hy = get_hy_mt2_sampling_defaults(model_name)
        temp_update = gr.update(
            maximum=temp_max,
            value=min(float(hy["temperature"]), temp_max),
            interactive=temp_interactive,
            visible=use_custom_sampling_visible,
        )
        top_p_update = gr.update(
            value=float(hy["top_p"]),
            interactive=top_p_interactive,
            visible=use_custom_sampling_visible,
        )
        top_k_update = gr.update(
            value=0 if hy["top_k"] is None else int(hy["top_k"]),
            interactive=top_k_interactive,
            visible=use_custom_sampling_visible,
        )
    else:
        temp_update = gr.update(
            maximum=temp_max,
            value=min(current_temp, temp_max),
            interactive=temp_interactive,
            visible=use_custom_sampling_visible,
        )
        top_k_update = gr.update(
            interactive=top_k_interactive,
            visible=use_custom_sampling_visible,
        )
        top_p_update = gr.update(
            interactive=top_p_interactive,
            visible=use_custom_sampling_visible,
        )
    use_custom_sampling_update = gr.update(visible=use_custom_sampling_visible)

    is_gemini_3_google = provider == "Google" and is_gemini_3_plus_model(model_name)
    is_gemini_3_openrouter = provider == "OpenRouter" and is_gemini_3_plus_model(
        model_name
    )

    info_text = get_reasoning_effort_info_text(provider, model_name, reasoning_choices)
    reasoning_effort_label = get_reasoning_effort_label(provider, model_name)

    reasoning_effort_update = gr.update(
        visible=reasoning_visible,
        choices=reasoning_choices,
        value=value,
        label=reasoning_effort_label,
        info=info_text,
    )

    enable_web_search_visible = provider not in NO_WEB_SEARCH_PROVIDERS

    enable_web_search_label, enable_web_search_info = (
        get_enable_web_search_label_and_info(provider)
    )

    enable_web_search_update = gr.update(
        visible=enable_web_search_visible,
        label=enable_web_search_label,
        info=enable_web_search_info,
    )

    (
        image_detail_visible,
        image_detail_choices,
        image_detail_default,
        image_detail_info,
    ) = get_image_detail_config(provider, model_name)
    image_detail_update = gr.update(
        visible=image_detail_visible,
        choices=image_detail_choices,
        value=image_detail_default,
        info=image_detail_info,
    )

    is_gemini_3 = is_gemini_3_google or is_gemini_3_openrouter
    media_resolution_visible = provider == "Google" and not is_gemini_3
    media_resolution_update = gr.update(visible=media_resolution_visible)

    # Gemini 3 and SpaceXAI specific dropdowns
    mr_visible, mr_choices, mr_info_base = get_media_resolution_config(
        provider, model_name
    )

    mr_bubbles_info = mr_info_base.replace("process images", "process bubble images")
    media_resolution_bubbles_update = gr.update(
        visible=mr_visible,
        choices=mr_choices,
        info=mr_bubbles_info,
    )

    mr_context_info = mr_info_base.replace(
        "process images", "process context (full page) images"
    )
    media_resolution_context_update = gr.update(
        visible=mr_visible,
        choices=mr_choices,
        info=mr_context_info,
    )

    is_reasoning = is_reasoning_model(provider, model_name)

    max_tokens_value = 32768 if is_reasoning else 4096
    max_tokens_cap = get_max_tokens_cap(provider, model_name)
    max_tokens_maximum = max_tokens_cap if max_tokens_cap is not None else 63488
    max_tokens_value = min(max_tokens_value, max_tokens_maximum)
    max_tokens_update = gr.update(value=max_tokens_value, maximum=max_tokens_maximum)

    # Effort dropdown (Claude Opus/Sonnet 4.6+, Haiku 5.5+, Fable 5+)
    effort_visible, effort_choices, effort_default_value = get_effort_config(
        provider, model_name
    )
    effort_update = gr.update(
        visible=effort_visible,
        choices=effort_choices,
        value=effort_default_value,
    )

    enable_code_execution_update = gr.update(
        visible=is_code_execution_visible(provider, model_name)
    )

    # Verbosity dropdown (GPT-5 and GPT-6 series)
    verbosity_visible, verbosity_choices, verbosity_default_value = (
        get_verbosity_config(provider, model_name)
    )
    verbosity_update = gr.update(
        visible=verbosity_visible,
        choices=verbosity_choices,
        value=verbosity_default_value,
    )

    (
        service_tier_visible,
        service_tier_choices,
        service_tier_default,
        service_tier_info,
    ) = get_service_tier_config(provider, model_name)
    service_tier_value = (
        current_service_tier
        if current_service_tier in service_tier_choices
        else service_tier_default
    )
    service_tier_update = gr.update(
        visible=service_tier_visible,
        choices=service_tier_choices,
        value=service_tier_value,
        info=service_tier_info,
    )

    return (
        temp_update,
        top_p_update,
        top_k_update,
        max_tokens_update,
        use_custom_sampling_update,
        enable_web_search_update,
        enable_code_execution_update,
        image_detail_update,
        media_resolution_update,
        media_resolution_bubbles_update,
        media_resolution_context_update,
        reasoning_effort_update,
        effort_update,
        verbosity_update,
        service_tier_update,
    )


def switch_settings_view(
    selected_group_index: int,
    setting_groups: list[gr.Group],
    nav_buttons: list[gr.Button],
):
    """Handles switching visibility of setting groups and styling nav buttons."""
    updates = []
    for i, _ in enumerate(setting_groups):
        updates.append(gr.update(visible=(i == selected_group_index)))
    base_class = "nav-button"
    selected_class = "nav-button-selected"
    for i, _ in enumerate(nav_buttons):
        new_classes = [base_class]
        if i == selected_group_index:
            new_classes.append(selected_class)
        updates.append(gr.update(elem_classes=new_classes))
    return updates


def _get_openrouter_raw_models(verbose: bool = False) -> list[dict[str, Any]] | None:
    """Return cached OpenRouter `/api/v1/models` list, fetching once per session."""
    raw_models = OPENROUTER_MODEL_CACHE.get("raw_response")
    if raw_models is not None:
        return raw_models
    log_message("Fetching OpenRouter models from API...", verbose=verbose)
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=15)
        response.raise_for_status()
        data = response.json()
        raw_models = data.get("data", [])
        OPENROUTER_MODEL_CACHE["raw_response"] = raw_models
        log_message(
            f"Fetched {len(raw_models)} models from OpenRouter API", verbose=verbose
        )
        return raw_models
    except requests.exceptions.RequestException as e:
        gr.Warning(f"Failed to fetch OpenRouter models: {e}")
        return None
    except Exception as e:  # Catch other potential errors like JSON parsing
        gr.Warning(f"Unexpected error fetching OpenRouter models: {e}")
        return None


def _get_openrouter_raw_image_models(
    verbose: bool = False,
) -> list[dict[str, Any]] | None:
    """Return cached OpenRouter `/api/v1/images/models` list, fetching once per session."""
    raw_models = OPENROUTER_MODEL_CACHE.get("image_models")
    if raw_models is not None:
        return raw_models
    log_message("Fetching OpenRouter image models from API...", verbose=verbose)
    try:
        response = requests.get(
            "https://openrouter.ai/api/v1/images/models", timeout=15
        )
        response.raise_for_status()
        data = response.json()
        raw_models = data.get("data", [])
        OPENROUTER_MODEL_CACHE["image_models"] = raw_models
        register_openrouter_image_models(raw_models)
        log_message(
            f"Fetched {len(raw_models)} image models from OpenRouter API",
            verbose=verbose,
        )
        return raw_models
    except requests.exceptions.RequestException as e:
        gr.Warning(f"Failed to fetch OpenRouter image models: {e}")
        return None
    except Exception as e:
        gr.Warning(f"Unexpected error fetching OpenRouter image models: {e}")
        return None


def filter_openrouter_image_edit_models(raw_models: list[dict[str, Any]]) -> list[str]:
    """Filter OpenRouter image models that support raster image-to-image editing."""
    filtered_models = []
    for model in raw_models:
        model_id = str(model.get("id") or "")
        if not model_id:
            continue
        if model_id.startswith("openrouter/") or model_id.endswith(":batch"):
            continue
        arch = model.get("architecture", {}) or {}
        input_modalities = arch.get("input_modalities", []) or []
        if not isinstance(input_modalities, list):
            input_modalities = []
        input_modalities_lc = [str(m).lower() for m in input_modalities]

        output_modalities = arch.get("output_modalities", []) or []
        if not isinstance(output_modalities, list):
            output_modalities = []
        output_modalities_lc = [str(m).lower() for m in output_modalities]

        if "image" not in input_modalities_lc or "image" not in output_modalities_lc:
            continue

        supported_params = model.get("supported_parameters")
        if isinstance(supported_params, dict):
            input_refs = supported_params.get("input_references")
            if not (isinstance(input_refs, dict) and (input_refs.get("max") or 0) > 0):
                continue
            out_fmt = supported_params.get("output_format")
            if isinstance(out_fmt, dict):
                fmt_vals = [str(v).lower() for v in (out_fmt.get("values") or [])]
                if fmt_vals and all(v == "svg" for v in fmt_vals):
                    continue

        filtered_models.append(model_id)

    filtered_models.sort()
    return filtered_models


def fetch_and_update_openrouter_image_models(current_model: str | None = None):
    """Fetch OpenRouter image models and filter to image-editing capable models."""
    saved_settings = get_saved_settings()
    verbose = saved_settings.get("verbose", False)
    provider_models_dict = saved_settings.get(
        "outside_text_api_provider_models",
        DEFAULT_SETTINGS["outside_text_api_provider_models"],
    )
    remembered_model = provider_models_dict.get("OpenRouter")

    raw_models = _get_openrouter_raw_image_models(verbose=verbose)
    if raw_models is None:
        if remembered_model:
            return gr.update(choices=[remembered_model], value=remembered_model)
        return gr.update(choices=[], value=None)

    filtered_models = filter_openrouter_image_edit_models(raw_models)
    log_message(
        f"Filtered to {len(filtered_models)} OpenRouter image-editing models",
        verbose=verbose,
    )

    choices = list(filtered_models)
    preferred_model = current_model if current_model in choices else None
    if preferred_model is None and remembered_model:
        preferred_model = remembered_model
        if preferred_model not in choices:
            choices.append(preferred_model)

    selected_model = preferred_model or (choices[0] if choices else None)
    return gr.update(choices=choices, value=selected_model)


def update_osb_api_provider_ui(provider: str, current_model: str | None = None):
    """Return a dropdown update for OSB API model selection when provider changes."""
    if provider == "OpenRouter":
        return fetch_and_update_openrouter_image_models(current_model=current_model)

    choices = list(API_INPAINTING_MODELS.get(provider, []))
    saved_settings = get_saved_settings()
    provider_models_dict = saved_settings.get(
        "outside_text_api_provider_models",
        DEFAULT_SETTINGS["outside_text_api_provider_models"],
    )
    remembered_model = provider_models_dict.get(provider)
    selected_model = remembered_model or (choices[0] if choices else None)
    if selected_model and selected_model not in choices:
        choices.append(selected_model)
    return gr.update(choices=choices, value=selected_model)


def fetch_and_update_openrouter_models(
    ocr_method: str = "LLM", current_model: str | None = None
):
    """Fetches models from OpenRouter API and updates dropdown.

    Args:
        ocr_method: "LLM" for vision-capable models, "manga-ocr"/"paddleocr-vl-1.6" for text-only models
    """
    verbose = get_saved_settings().get("verbose", False)
    was_cached = OPENROUTER_MODEL_CACHE.get("raw_response") is not None
    raw_models = _get_openrouter_raw_models(verbose=verbose)
    if raw_models is None:
        return gr.update(choices=[])
    if was_cached:
        log_message(
            f"Using cached OpenRouter models (filtering for OCR method: {ocr_method})",
            verbose=verbose,
        )

    # Filter models in-memory based on OCR method
    filtered_models = []
    for model in raw_models:
        arch = model.get("architecture", {}) or {}
        input_modalities = arch.get("input_modalities", []) or []
        if not isinstance(input_modalities, list):
            input_modalities = []
        input_modalities_lc = [str(m).lower() for m in input_modalities]

        output_modalities = arch.get("output_modalities", []) or []
        if not isinstance(output_modalities, list):
            output_modalities = []
        output_modalities_lc = [str(m).lower() for m in output_modalities]

        if ocr_method in (
            "baberu-ocr",
            "hayai-ocr-v2.5-nova",
            "manga-ocr",
            "paddleocr-vl-1.6",
        ):
            # For local OCR: require text input and text output
            if "text" in input_modalities_lc and "text" in output_modalities_lc:
                filtered_models.append(model["id"])
        else:
            # For LLM OCR: require vision capability (image input + text output)
            if "image" in input_modalities_lc and "text" in output_modalities_lc:
                filtered_models.append(model["id"])

    filtered_models.sort()

    log_message(
        f"Filtered to {len(filtered_models)} OpenRouter models (OCR method: {ocr_method})",
        verbose=verbose,
    )

    saved_settings = get_saved_settings()
    provider_models_dict = saved_settings.get(
        "provider_models", DEFAULT_SETTINGS["provider_models"]
    )
    remembered_or_model = provider_models_dict.get("OpenRouter")

    preferred_model = current_model if current_model in filtered_models else None
    if preferred_model is None and remembered_or_model in filtered_models:
        preferred_model = remembered_or_model

    selected_or_model = preferred_model or (
        filtered_models[0] if filtered_models else None
    )
    return gr.update(choices=filtered_models, value=selected_or_model)


def fetch_and_update_compatible_models(
    url: str,
    api_key: str | None,
    current_model: str | None = None,
    force_refresh: bool = False,
):
    """Fetches models from a generic OpenAI-Compatible endpoint and updates dropdown.

    Args:
        url: Base URL of the OpenAI-Compatible endpoint.
        api_key: Optional API key for the endpoint.
        current_model: Currently selected model in the dropdown to preserve when available.
        force_refresh: If True, bypass cache and re-fetch models from the endpoint.
    """
    verbose = get_saved_settings().get("verbose", False)
    if not url or not url.startswith(("http://", "https://")):
        gr.Warning(
            "Please enter a valid URL (starting with http:// or https://) for the OpenAI-Compatible endpoint."
        )
        return gr.update(choices=[], value=None)

    if (
        not force_refresh
        and COMPATIBLE_MODEL_CACHE.get("url") == url
        and COMPATIBLE_MODEL_CACHE.get("models") is not None
    ):
        log_message(f"Using cached models from {url}", verbose=verbose)
        cached_models = COMPATIBLE_MODEL_CACHE["models"]
        saved_settings = get_saved_settings()
        provider_models_dict = saved_settings.get(
            "provider_models", DEFAULT_SETTINGS["provider_models"]
        )
        remembered_comp_model = provider_models_dict.get("OpenAI-Compatible")
        selected_comp_model = (
            current_model
            if current_model in cached_models
            else (
                remembered_comp_model
                if remembered_comp_model in cached_models
                else (cached_models[0] if cached_models else None)
            )
        )
        return gr.update(choices=cached_models, value=selected_comp_model)

    log_message(f"Fetching models from {url}", verbose=verbose)
    extracted_dep_name = None
    if is_azure_url(url) and "/openai/deployments/" in url:
        match = re.search(r"/openai/deployments/([^/?#]+)", url)
        if match:
            extracted_dep_name = match.group(1)

    try:
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            if is_azure_url(url):
                headers["api-key"] = api_key

        fetch_url = (
            build_openai_compatible_url(url).removesuffix("/chat/completions")
            + "/models"
        )

        response = requests.get(fetch_url, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()

        all_models_data = data.get("data")
        if not all_models_data or not isinstance(all_models_data, list):
            if isinstance(data.get("models"), list):
                all_models_data = data["models"]
            elif isinstance(data.get("value"), list):
                all_models_data = data["value"]
            else:
                all_models_data = []

        fetched_models = []
        for model in all_models_data:
            if isinstance(model, dict):
                raw_id = (
                    model.get("id") or model.get("name") or model.get("deployment_name")
                )
                if raw_id:
                    clean_id = str(raw_id).rsplit("/", 1)[-1]
                    if clean_id:
                        fetched_models.append(clean_id)
        fetched_models = [m for m in fetched_models if m]
        fetched_models = [m for m in fetched_models if "embedding" not in m.lower()]
        if extracted_dep_name and extracted_dep_name not in fetched_models:
            fetched_models.insert(0, extracted_dep_name)
        fetched_models.sort()

        if not fetched_models and extracted_dep_name:
            fetched_models = [extracted_dep_name]

        COMPATIBLE_MODEL_CACHE["url"] = url
        COMPATIBLE_MODEL_CACHE["models"] = fetched_models
        log_message(f"Fetched {len(fetched_models)} models from {url}", verbose=verbose)
        if not fetched_models:
            gr.Warning(
                f"No models found at {fetch_url}. Check the URL and API key (if required)."
            )

        saved_settings = get_saved_settings()
        provider_models_dict = saved_settings.get(
            "provider_models", DEFAULT_SETTINGS["provider_models"]
        )
        remembered_comp_model = provider_models_dict.get("OpenAI-Compatible")
        # A deployment named in the URL is the model to send
        selected_comp_model = extracted_dep_name or (
            current_model
            if current_model in fetched_models
            else (
                remembered_comp_model
                if remembered_comp_model in fetched_models
                else (fetched_models[0] if fetched_models else None)
            )
        )
        return gr.update(choices=fetched_models, value=selected_comp_model)

    except Exception as e:
        if extracted_dep_name:
            fallback_models = [extracted_dep_name]
            COMPATIBLE_MODEL_CACHE["url"] = url
            COMPATIBLE_MODEL_CACHE["models"] = fallback_models
            return gr.update(choices=fallback_models, value=extracted_dep_name)
        gr.Warning(f"Error fetching models from {url}: {e}")
        return gr.update(choices=[], value=None)


def fetch_and_update_opencode_models(
    tier: str = "zen",
    api_key: str | None = None,
    current_model: str | None = None,
    force_refresh: bool = False,
    ocr_method: str = "LLM",
):
    """Fetches models dynamically from the OpenCode Zen or Go endpoint.

    Args:
        tier: "OpenCode Zen" / "zen" or "OpenCode Go" / "go".
        api_key: Optional OpenCode API key.
        current_model: Currently selected model to preserve if present.
        force_refresh: If True, bypass cache and re-query endpoint.
        ocr_method: OCR method ("LLM" for vision-capable models, "manga-ocr"/"paddleocr-vl-1.6" for all models).
    """
    verbose = get_saved_settings().get("verbose", False)
    is_go = "go" in (tier or "").lower()
    tier_key = "go" if is_go else "zen"
    url = (
        "https://opencode.ai/zen/go/v1/models"
        if is_go
        else "https://opencode.ai/zen/v1/models"
    )

    cached = OPENCODE_MODEL_CACHE.get(tier_key)
    if not force_refresh and cached is not None:
        log_message(f"Using cached OpenCode ({tier_key}) models", verbose=verbose)
        models = cached
    else:
        resolved_api_key = api_key or env_api_key("OpenCode")
        if not resolved_api_key:
            return gr.update(choices=[], value=None)

        log_message(
            f"Fetching OpenCode ({tier_key}) models from {url}...", verbose=verbose
        )
        try:
            headers = {"Authorization": f"Bearer {resolved_api_key}"}
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            raw_list = data.get("data", []) if isinstance(data, dict) else data
            fetched_ids = []
            if isinstance(raw_list, list):
                for item in raw_list:
                    if isinstance(item, dict) and "id" in item:
                        fetched_ids.append(item["id"])
                    elif isinstance(item, str):
                        fetched_ids.append(item)

            # Only chat/completions models are callable from this app
            fetched_ids = sorted(
                m
                for m in fetched_ids
                if is_opencode_chat_completions_model(m, tier_key)
            )
            OPENCODE_MODEL_CACHE[tier_key] = fetched_ids
            models = fetched_ids
            log_message(
                f"Fetched {len(models)} OpenCode ({tier_key}) models",
                verbose=verbose,
            )
        except Exception as e:
            gr.Warning(f"Error fetching OpenCode models from {url}: {e}")
            return gr.update(choices=[], value=None)

    if ocr_method == "LLM":
        filtered_models = [m for m in models if is_opencode_multimodal_model(m)]
    else:
        filtered_models = list(models)

    saved_settings = get_saved_settings()
    provider_models_dict = saved_settings.get(
        "provider_models", DEFAULT_SETTINGS["provider_models"]
    )
    remembered_model = provider_models_dict.get("OpenCode")

    preferred_model = current_model if current_model in filtered_models else None
    if preferred_model is None and remembered_model in filtered_models:
        preferred_model = remembered_model

    selected_model = preferred_model or (
        filtered_models[0] if filtered_models else None
    )
    return gr.update(choices=filtered_models, value=selected_model)


def initial_dynamic_fetch(
    provider: str,
    url: str,
    key: str | None,
    opencode_tier: str | None = None,
    opencode_key: str | None = None,
    ocr_method: str = "LLM",
):
    """Handle initial model fetching for dynamic providers on app load."""
    if provider == "OpenRouter":
        return fetch_and_update_openrouter_models(ocr_method=ocr_method)
    elif provider == "OpenAI-Compatible":
        return fetch_and_update_compatible_models(url, key)
    elif provider == "OpenCode":
        return fetch_and_update_opencode_models(
            tier=opencode_tier or "zen",
            api_key=opencode_key,
            ocr_method=ocr_method,
        )
    return gr.update()


def format_thinking_status(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None,
) -> str:
    """
    Format the thinking status string for success messages.

    Args:
        provider: The provider name (e.g., "Google", "Anthropic", "OpenRouter")
        model_name: The model name
        reasoning_effort: The reasoning effort level (e.g., "high", "medium", "low", "auto", "none")

    Returns:
        str: Formatted thinking status string (e.g., " (thinking: high)" or " (no thinking)")
    """
    if not model_name:
        return ""

    thinking_status_str = ""
    if provider == "Google" and model_name:
        if is_gemini_3_plus_model(model_name):
            effort = reasoning_effort or default_gemini_thinking_level(model_name)
            thinking_status_str = f" (thinking: {effort})"
        elif is_gemini_25_flash_lite_model(model_name):
            effort = reasoning_effort or "auto"
            if effort == "none":
                thinking_status_str = " (no thinking)"
            else:
                thinking_status_str = f" (thinking: {effort})"
    elif provider == "OpenRouter" and is_gemini_3_plus_model(model_name):
        effort = reasoning_effort or default_gemini_thinking_level(model_name)
        thinking_status_str = f" (thinking: {effort})"
    elif (
        provider == "Anthropic"
        or (provider == "OpenRouter" and is_anthropic_model_family(model_name))
    ) and is_anthropic_reasoning_model(model_name):
        if not anthropic_omits_thinking_config(model_name):
            flags = anthropic_model_flags(model_name)
            effort = reasoning_effort or (
                "auto" if flags.get("is_claude_adaptive_default") else "none"
            )
            if effort == "none":
                thinking_status_str = " (no thinking)"
            else:
                thinking_status_str = f" (thinking: {effort})"
    elif provider == "DeepSeek" and is_deepseek_reasoning_model(model_name):
        effort = reasoning_effort or "high"
        if effort == "none":
            thinking_status_str = " (no thinking)"
        else:
            thinking_status_str = f" (thinking: {effort})"
    elif provider == "Z.ai" and is_zai_forced_thinking_model(model_name):
        effort = clamp_zai_reasoning_effort(model_name, reasoning_effort or "high")
        thinking_status_str = f" (thinking: {effort})"
    elif provider == "Z.ai" and supports_zai_reasoning_effort(model_name):
        effort = reasoning_effort or "high"
        if effort == "none":
            thinking_status_str = " (no thinking)"
        else:
            thinking_status_str = f" (thinking: {effort})"
    elif provider == "Moonshot AI":
        if supports_moonshot_reasoning_effort(model_name):
            effort = clamp_moonshot_reasoning_effort(
                model_name, reasoning_effort or "high"
            )
            thinking_status_str = f" (thinking: {effort})"
        elif is_moonshot_reasoning_model(model_name):
            effort = reasoning_effort or "auto"
            if effort == "none":
                thinking_status_str = " (no thinking)"
            else:
                thinking_status_str = f" (thinking: {effort})"

    return thinking_status_str
