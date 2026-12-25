import contextlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

from core.llm_defaults import DEFAULT_LLM_PROVIDER, get_provider_sampling_defaults
from core.validation import clamp_settings
from utils.logging import log_message

CONFIG_FILE = (
    Path(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")))
    / "MangaTranslator"
    / "config.json"
)

CURRENT_CONFIG_VERSION = 2
_DETECTION_CONFIDENCE_KEYS = (
    "confidence",
    "conjoined_confidence",
    "panel_confidence",
    "outside_text_sfx_confidence",
    "outside_text_narration_confidence",
)

PROVIDER_MODELS: dict[str, list[str]] = {
    "Google": [
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ],
    "OpenAI": [
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5-2026-04-23",
        "gpt-5.4-2026-03-05",
        "gpt-5.4-mini-2026-03-17",
        "gpt-5.2-2025-12-11",
        "gpt-6.2-astra-pro",
        "gpt-6.2-sol-pro",
        "gpt-6.1-sol-pro",
        "gpt-6.1-terra-pro",
        "gpt-6-astra-pro",
        "gpt-6-sol-pro",
        "gpt-6-luna-pro",
        "gpt-5.6-sol-pro",
        "gpt-5.6-terra-pro",
        "gpt-5.6-luna-pro",
        "gpt-5.5-pro-2026-04-23",
        "gpt-5.4-pro-2026-03-05",
        "gpt-5.2-pro-2025-12-11",
    ],
    "Anthropic": [
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
    ],
    "SpaceXAI": [
        "grok-4.7",
        "grok-4.6",
        "grok-4.5",
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        "grok-4.20-0309-non-reasoning",
        "grok-4.20-multi-agent-0309",
    ],
    "Meta Model": [
        "muse-ember-1.1",
        "muse-wonder-1.0",
        "muse-ember-1.0",
        "muse-spark-1.3-contributor",
        "muse-spark-1.3",
        "muse-spark-1.2-contributor",
        "muse-spark-1.2",
        "muse-spark-1.1",
    ],
    "DeepSeek": [
        "deepseek-flash",
        "deepseek-v4-pro",
    ],
    "Z.ai": [
        "glm-5.4",
        "glm-5.3-flash",
        "glm-5.3",
        "glm-5.2",
        "glm-5.1",
        "glm-5",
    ],
    "Moonshot AI": [
        "kimi-k3.2-flash",
        "kimi-k3.1-pro",
        "kimi-k3",
        "kimi-k2.6",
    ],
    "Xiaomi MiMo": [
        "mimo-v2.6-pro",
        "mimo-v2.6-flash",
    ],
    "QwenCloud": [
        "qwen4-max",
        "qwen3.8-flash",
        "qwen3.8-max-0902",
        "qwen3.8-max",
        "qwen3.7-max",
        "qwen3.7-plus",
        "qwen3.7-flash",
    ],
    "OpenCode": [],
    "OpenRouter": [],
    "OpenAI-Compatible": [],
}

API_INPAINTING_MODELS: dict[str, list[str]] = {
    "Google": [
        "gemini-nano-banana-3",
        "gemini-nano-banana-2.1",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-3-pro-image",
    ],
    "OpenAI": [
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2",
    ],
    "OpenRouter": [],
}

DEFAULT_PROVIDER = DEFAULT_LLM_PROVIDER
DEFAULT_PROVIDER_SAMPLING = get_provider_sampling_defaults(DEFAULT_PROVIDER)

DEFAULT_SETTINGS = {
    "provider": DEFAULT_PROVIDER,
    "google_api_key": "",
    "openai_api_key": "",
    "anthropic_api_key": "",
    "spacexai_api_key": "",
    "meta_api_key": "",
    "deepseek_api_key": "",
    "zai_api_key": "",
    "moonshot_api_key": "",
    "mimo_api_key": "",
    "qwencloud_api_key": "",
    "opencode_api_key": "",
    "opencode_tier": "zen",
    "openrouter_api_key": "",
    "openai_compatible_url": "http://localhost:8080/v1",
    "openai_compatible_api_key": "",
    "model_name": (
        PROVIDER_MODELS[DEFAULT_PROVIDER][0]
        if PROVIDER_MODELS[DEFAULT_PROVIDER]
        else None
    ),  # Default active model
    "provider_models": {
        "Google": PROVIDER_MODELS["Google"][0] if PROVIDER_MODELS["Google"] else None,
        "OpenAI": PROVIDER_MODELS["OpenAI"][0] if PROVIDER_MODELS["OpenAI"] else None,
        "Anthropic": (
            PROVIDER_MODELS["Anthropic"][0] if PROVIDER_MODELS["Anthropic"] else None
        ),
        "SpaceXAI": (
            PROVIDER_MODELS["SpaceXAI"][0] if PROVIDER_MODELS["SpaceXAI"] else None
        ),
        "Meta Model": (
            PROVIDER_MODELS["Meta Model"][0] if PROVIDER_MODELS["Meta Model"] else None
        ),
        "DeepSeek": (
            PROVIDER_MODELS["DeepSeek"][0] if PROVIDER_MODELS["DeepSeek"] else None
        ),
        "Z.ai": PROVIDER_MODELS["Z.ai"][0] if PROVIDER_MODELS["Z.ai"] else None,
        "Moonshot AI": (
            PROVIDER_MODELS["Moonshot AI"][0]
            if PROVIDER_MODELS["Moonshot AI"]
            else None
        ),
        "Xiaomi MiMo": (
            PROVIDER_MODELS["Xiaomi MiMo"][0]
            if PROVIDER_MODELS["Xiaomi MiMo"]
            else None
        ),
        "QwenCloud": (
            PROVIDER_MODELS["QwenCloud"][0] if PROVIDER_MODELS["QwenCloud"] else None
        ),
        "OpenCode": None,
        "OpenRouter": None,
        "OpenAI-Compatible": None,
    },
    "input_language": "Japanese",
    "output_language": "English",
    "reading_direction": "rtl",
    "translation_mode": "one-step",
    "ocr_method": "LLM",
    "confidence": 0.40,
    "conjoined_confidence": 0.65,
    "panel_confidence": 0.45,
    "seg_model": "rfdetr",  # "sam3", "sam2", or "rfdetr"
    "conjoined_detection": True,
    "use_panel_sorting": True,
    "use_otsu_threshold": False,
    "scale_threshold_to_background": True,
    "thresholding_value": 200,
    "roi_shrink_px": 5,
    "inpaint_colored_bubbles": True,
    "text_segmentation": True,
    "temperature": DEFAULT_PROVIDER_SAMPLING["temperature"],
    "top_p": DEFAULT_PROVIDER_SAMPLING["top_p"],
    "top_k": DEFAULT_PROVIDER_SAMPLING["top_k"],
    "max_tokens": 32768,
    "max_font_size": 32,
    "min_font_size": 8,
    "auto_font_size": True,
    "auto_font_size_scale": 1.1,
    "line_spacing_mult": 1.0,
    "use_ligatures": False,
    "hyphenate_before_scaling": True,
    "hyphenation_min_word_length": 8,
    "badness_exponent": 3.0,
    "padding_pixels": 4.0,
    "supersampling_factor": 4,
    "detach_trailing_punctuation": True,
    "auto_vertical_text": True,
    "vertical_line_spacing_mult": 1.0,
    "vertical_font_size_mult": 1.0,
    "font_pack": None,
    "verbose": False,
    "jpeg_quality": 95,
    "png_compression": 2,
    "output_format": "png",
    "image_upscale_mode": "off",
    "image_upscale_factor": 2.0,
    "image_upscale_model": "model_lite",
    "cleaning_only": False,
    "upscaling_only": False,
    "test_mode": False,
    "reasoning_effort": None,  # None = the model's default from get_reasoning_effort_config
    # Claude Opus/Sonnet 4.6+, Haiku 5.5+, Fable 5+: how eagerly it spends tokens
    "effort": "medium",
    "verbosity": "low",  # GPT-5 and GPT-6 series (high/medium/low)
    "service_tier": "standard",  # Google Gemini and OpenAI (standard/flex/priority)
    "enable_web_search": False,
    # Google, Gemini 3+: lets the model zoom into and rotate crops with code
    "enable_code_execution": False,
    "use_custom_sampling": True,
    "image_detail": "auto",  # OpenAI models (auto/original/high/low)
    # Gemini before 3 (auto/high/medium/low); newer models use the per-image fields
    "media_resolution": "auto",
    "media_resolution_bubbles": "auto",  # Gemini 3+ and SpaceXAI
    "media_resolution_context": "auto",  # Gemini 3+ and SpaceXAI
    "auto_scale": True,
    "split_long_strips": True,
    "send_full_page_context": True,
    "whiteout_conjoined_bubbles": True,
    "special_instructions": "",
    "ero_doujinshi_mode": False,
    "ocr_correction": False,
    "force_cache_translations": False,
    "overlap_llm_with_inpaint": True,
    "huggingface_token": "",
    "resize_method": "model_lite",  # "model", "model_lite", "lanczos", or "none"
    "bubble_min_side_pixels": 128,
    "context_image_max_side_pixels": 1024,
    "osb_min_side_pixels": 128,
    "outside_text_enabled": True,
    "outside_text_seed": 1,
    "outside_text_inpainting_method": "lama_manga",
    "outside_text_api_provider": "Google",
    "outside_text_api_model": API_INPAINTING_MODELS["Google"][0],
    "outside_text_api_provider_models": {
        "Google": API_INPAINTING_MODELS["Google"][0],
        "OpenAI": API_INPAINTING_MODELS["OpenAI"][0],
        "OpenRouter": None,
    },
    "outside_text_inpainting_backend": "sdnq",
    "outside_text_sdnq_low_vram": False,
    "outside_text_sdnq_quant": "4bit",
    "outside_text_sdcpp_cache_mode": "step-skip",
    "outside_text_sdcpp_diffusion_quant": "Q4_K_M",
    "outside_text_sdcpp_text_encoder_quant": "Q4_K_XL",
    "outside_text_inpainting_steps": 4,
    "outside_text_luminance_correction": True,
    "outside_text_upscale_small_crops": True,
    "outside_text_group_inpainting_regions": False,
    "outside_text_preserve_art": True,
    "outside_text_kontext_residual_diff_threshold": 0.15,
    "outside_text_sfx_confidence": 0.35,
    "outside_text_narration_confidence": 0.45,
    "outside_text_caption_boxes_only": False,
    "outside_text_recover_missed_text": True,
    "outside_text_enable_false_positive_filtering": True,
    "outside_text_min_area_ignore_ratio": 0.0,
    "outside_text_bbox_expansion_percent_width": 0.1,
    "outside_text_bbox_expansion_percent_height": 0.1,
    "outside_text_render_expansion_narrow_multiplier": 1.0,
    "outside_text_render_expansion_tiny_multiplier": 1.0,
    "outside_text_render_expansion_aspect_ratio_threshold": 0.4,
    "outside_text_render_expansion_area_ratio_threshold": 0.005,
    "outside_text_sfx_font_pack": "",
    "outside_text_narration_font_pack": "",
    "outside_text_max_font_size": 64,
    "outside_text_min_font_size": 10,
    "outside_text_use_ligatures": False,
    "outside_text_outline_ratio": 0.15,
    "outside_text_line_spacing_mult": 1.0,
    "outside_text_padding_pixels": 4.0,
    "outside_text_auto_vertical_text": True,
    "outside_text_vertical_line_spacing_mult": 1.0,
    "outside_text_vertical_font_size_mult": 1.0,
    "outside_text_text_box_proximity_ratio": 0.02,
    "outside_text_follow_tilt": True,
}

DEFAULT_BATCH_SETTINGS = {
    "batch_input_language": "Japanese",
    "batch_output_language": "English",
    "batch_reading_direction": "rtl",
    "batch_font_pack": None,
    "batch_special_instructions": "",
    "batch_ero_doujinshi_mode": False,
    "batch_parallel_requests": 1,
    "batch_parallel_within_pages": False,
    "batch_overlap_llm_with_inpaint": True,
    "batch_retry_failed_once": True,
    "batch_previous_context_image_count": 0,
    "batch_previous_context_text_count": 3,
    "batch_continue_context_across_queue": False,
    "batch_terminology_memory": True,
}


def _apply_provider_sampling_defaults(settings: dict[str, Any], provider: str):
    sampling = get_provider_sampling_defaults(provider)
    settings["temperature"] = sampling["temperature"]
    settings["top_p"] = sampling["top_p"]
    settings["top_k"] = sampling["top_k"]


# Legacy config.json keys migrated automatically on load.
# Secret/token keys fill in when the new key is absent or empty; regular keys fill in
# only when the new key is absent (so explicit False/0 values are never overwritten).
LEGACY_SECRET_KEY_MIGRATIONS: dict[str, str] = {
    "gemini_api_key": "google_api_key",
    "xai_api_key": "spacexai_api_key",
    "outside_text_huggingface_token": "huggingface_token",
}

LEGACY_KEY_MIGRATIONS: dict[str, str] = {
    "auto_threshold": "scale_threshold_to_background",
    "upscale_method": "resize_method",
    "outside_text_flux_backend": "outside_text_inpainting_backend",
    "outside_text_flux_low_vram": "outside_text_sdnq_low_vram",
    "outside_text_flux_sdnq_quant": "outside_text_sdnq_quant",
    "outside_text_flux_sdcpp_cache_mode": "outside_text_sdcpp_cache_mode",
    "outside_text_flux_sdcpp_diffusion_quant": "outside_text_sdcpp_diffusion_quant",
    "outside_text_flux_sdcpp_text_encoder_quant": (
        "outside_text_sdcpp_text_encoder_quant"
    ),
    "outside_text_flux_num_inference_steps": "outside_text_inpainting_steps",
    "outside_text_flux_luminance_correction": "outside_text_luminance_correction",
    "outside_text_flux_upscale_small_crops": "outside_text_upscale_small_crops",
    "outside_text_flux_group_regions": "outside_text_group_inpainting_regions",
    "outside_text_flux_preserve_art": "outside_text_preserve_art",
    "outside_text_flux_residual_diff_threshold": (
        "outside_text_kontext_residual_diff_threshold"
    ),
    "outside_text_osb_text_free_only": "outside_text_caption_boxes_only",
    "outside_text_osb_recover_missed_text": "outside_text_recover_missed_text",
    "outside_text_osb_max_font_size": "outside_text_max_font_size",
    "outside_text_osb_min_font_size": "outside_text_min_font_size",
    "outside_text_osb_use_ligatures": "outside_text_use_ligatures",
    "outside_text_osb_outline_ratio": "outside_text_outline_ratio",
    "outside_text_osb_line_spacing": "outside_text_line_spacing_mult",
    "outside_text_osb_padding_pixels": "outside_text_padding_pixels",
    "outside_text_osb_auto_vertical_text": "outside_text_auto_vertical_text",
    "outside_text_osb_vertical_line_spacing_mult": (
        "outside_text_vertical_line_spacing_mult"
    ),
    "outside_text_osb_vertical_font_size_mult": (
        "outside_text_vertical_font_size_mult"
    ),
    "outside_text_osb_render_expansion_narrow_multiplier": (
        "outside_text_render_expansion_narrow_multiplier"
    ),
    "outside_text_osb_render_expansion_tiny_multiplier": (
        "outside_text_render_expansion_tiny_multiplier"
    ),
    "outside_text_osb_render_expansion_aspect_ratio_threshold": (
        "outside_text_render_expansion_aspect_ratio_threshold"
    ),
    "outside_text_osb_render_expansion_area_ratio_threshold": (
        "outside_text_render_expansion_area_ratio_threshold"
    ),
    "outside_text_osb_follow_tilt": "outside_text_follow_tilt",
}

# Canonical save order for config.json (unknown keys appended alphabetically at the end)
CANONICAL_CONFIG_KEY_ORDER: list[str] = [
    # Provider and model selection
    "provider_models",
    "provider",
    "model_name",
    "google_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "spacexai_api_key",
    "meta_api_key",
    "deepseek_api_key",
    "zai_api_key",
    "moonshot_api_key",
    "mimo_api_key",
    "qwencloud_api_key",
    "opencode_api_key",
    "opencode_tier",
    "openrouter_api_key",
    "openai_compatible_url",
    "openai_compatible_api_key",
    "huggingface_token",
    # Translation behavior / LLM options
    "input_language",
    "output_language",
    "reading_direction",
    "batch_reading_direction",
    "translation_mode",
    "ocr_method",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "send_full_page_context",
    "whiteout_conjoined_bubbles",
    "resize_method",
    "bubble_min_side_pixels",
    "context_image_max_side_pixels",
    "osb_min_side_pixels",
    "reasoning_effort",
    "effort",
    "verbosity",
    "service_tier",
    "enable_web_search",
    "enable_code_execution",
    "use_custom_sampling",
    "image_detail",
    "media_resolution",
    "media_resolution_bubbles",
    "media_resolution_context",
    "special_instructions",
    "batch_special_instructions",
    "ero_doujinshi_mode",
    "batch_ero_doujinshi_mode",
    "ocr_correction",
    "force_cache_translations",
    "overlap_llm_with_inpaint",
    "batch_overlap_llm_with_inpaint",
    # Rendering
    "font_pack",
    "max_font_size",
    "min_font_size",
    "auto_font_size",
    "auto_font_size_scale",
    "line_spacing_mult",
    "use_ligatures",
    "hyphenate_before_scaling",
    "hyphenation_min_word_length",
    "badness_exponent",
    "padding_pixels",
    "supersampling_factor",
    "detach_trailing_punctuation",
    "auto_vertical_text",
    "vertical_line_spacing_mult",
    "vertical_font_size_mult",
    # Models / Detection
    "confidence",
    "conjoined_confidence",
    "seg_model",
    "conjoined_detection",
    "panel_confidence",
    "use_panel_sorting",
    # Cleaning
    "thresholding_value",
    "use_otsu_threshold",
    "scale_threshold_to_background",
    "roi_shrink_px",
    "inpaint_colored_bubbles",
    "text_segmentation",
    # Outside Text Removal
    "outside_text_enabled",
    "outside_text_seed",
    "outside_text_inpainting_method",
    "outside_text_api_provider",
    "outside_text_api_model",
    "outside_text_api_provider_models",
    "outside_text_inpainting_backend",
    "outside_text_sdnq_low_vram",
    "outside_text_sdnq_quant",
    "outside_text_sdcpp_cache_mode",
    "outside_text_sdcpp_diffusion_quant",
    "outside_text_sdcpp_text_encoder_quant",
    "outside_text_inpainting_steps",
    "outside_text_luminance_correction",
    "outside_text_upscale_small_crops",
    "outside_text_group_inpainting_regions",
    "outside_text_preserve_art",
    "outside_text_kontext_residual_diff_threshold",
    "outside_text_sfx_confidence",
    "outside_text_narration_confidence",
    "outside_text_caption_boxes_only",
    "outside_text_recover_missed_text",
    "outside_text_enable_false_positive_filtering",
    "outside_text_min_area_ignore_ratio",
    "outside_text_bbox_expansion_percent_width",
    "outside_text_bbox_expansion_percent_height",
    "outside_text_render_expansion_narrow_multiplier",
    "outside_text_render_expansion_tiny_multiplier",
    "outside_text_render_expansion_aspect_ratio_threshold",
    "outside_text_render_expansion_area_ratio_threshold",
    "outside_text_text_box_proximity_ratio",
    "outside_text_sfx_font_pack",
    "outside_text_narration_font_pack",
    "outside_text_max_font_size",
    "outside_text_min_font_size",
    "outside_text_use_ligatures",
    "outside_text_outline_ratio",
    "outside_text_line_spacing_mult",
    "outside_text_padding_pixels",
    "outside_text_auto_vertical_text",
    "outside_text_vertical_line_spacing_mult",
    "outside_text_vertical_font_size_mult",
    "outside_text_follow_tilt",
    # Output
    "output_format",
    "jpeg_quality",
    "png_compression",
    "split_long_strips",
    "image_upscale_mode",
    "image_upscale_factor",
    "image_upscale_model",
    "auto_scale",
    # General
    "verbose",
    "cleaning_only",
    "upscaling_only",
    "test_mode",
    # Batch
    "batch_input_language",
    "batch_output_language",
    "batch_font_pack",
    "batch_parallel_requests",
    "batch_parallel_within_pages",
    "batch_retry_failed_once",
    "batch_previous_context_image_count",
    "batch_previous_context_text_count",
    "batch_continue_context_across_queue",
    "batch_terminology_memory",
    # Metadata
    "config_version",
    "last_seen_version",
]


def _get_config_version(data: dict[str, Any]) -> int:
    raw = data.get("config_version", 0)
    if isinstance(raw, bool):
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _write_config_atomic(data: dict[str, Any]) -> None:
    os.makedirs(CONFIG_FILE.parent, exist_ok=True)
    # Write then swap, so a failed write can't leave a truncated config behind
    tmp_file = CONFIG_FILE.with_name(CONFIG_FILE.name + ".tmp")
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_file, CONFIG_FILE)
    finally:
        tmp_file.unlink(missing_ok=True)


def migrate_config() -> bool:
    """Run one-time schema migrations on config.json in place.

    Returns True if config.json was updated, False otherwise.
    """
    if not CONFIG_FILE.exists():
        return False
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False

    version = _get_config_version(data)
    if version >= CURRENT_CONFIG_VERSION:
        return False

    if version < 2:
        reset_any = False
        for key in ("confidence", "conjoined_confidence", "panel_confidence"):
            default_val = DEFAULT_SETTINGS[key]
            if key in data:
                if data[key] != default_val:
                    reset_any = True
                data[key] = default_val

        sfx_default = DEFAULT_SETTINGS["outside_text_sfx_confidence"]
        narration_default = DEFAULT_SETTINGS["outside_text_narration_confidence"]
        osb_keys_present = any(
            k in data
            for k in (
                "outside_text_sfx_confidence",
                "outside_text_narration_confidence",
                "outside_text_confidence",
                "outside_text_osb_confidence",
            )
        )
        if osb_keys_present:
            prev_legacy = data.get(
                "outside_text_confidence", data.get("outside_text_osb_confidence")
            )
            prev_sfx = data.get("outside_text_sfx_confidence", prev_legacy)
            prev_narr = data.get("outside_text_narration_confidence", prev_legacy)
            if (
                prev_sfx != sfx_default
                or prev_narr != narration_default
                or "outside_text_confidence" in data
                or "outside_text_osb_confidence" in data
            ):
                reset_any = True
            data["outside_text_sfx_confidence"] = sfx_default
            data["outside_text_narration_confidence"] = narration_default
            data.pop("outside_text_confidence", None)
            data.pop("outside_text_osb_confidence", None)

        if reset_any:
            log_message(
                "Reset detection confidence thresholds to tuned defaults "
                f"(bubble={DEFAULT_SETTINGS['confidence']}, "
                f"conjoined={DEFAULT_SETTINGS['conjoined_confidence']}, "
                f"panel={DEFAULT_SETTINGS['panel_confidence']}, "
                f"OSB SFX={sfx_default}, OSB narration={narration_default}).",
                always_print=True,
            )

    data["config_version"] = CURRENT_CONFIG_VERSION
    try:
        _write_config_atomic(data)
        return True
    except Exception as e:
        log_message(
            f"Warning: Failed to persist migrated config at {CONFIG_FILE}: {e}",
            always_print=True,
        )
        return False


def save_config(incoming_settings: dict[str, Any]):
    """Save all settings to config file, updating provider_models and cleaning old keys."""
    try:
        current_config_on_disk = {}
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    current_config_on_disk = json.load(f)
            except json.JSONDecodeError:
                log_message(
                    f"Warning: Could not decode existing config file at {CONFIG_FILE}. Overwriting with new settings.",
                    always_print=True,
                )
            except Exception as e:
                log_message(
                    f"Warning: Error reading config file {CONFIG_FILE}: {e}. Overwriting with new settings.",
                    always_print=True,
                )

        known_keys = set(DEFAULT_SETTINGS.keys()) | set(DEFAULT_BATCH_SETTINGS.keys())
        known_keys.add("provider_models")
        known_keys.add("outside_text_api_provider_models")
        known_keys.add("cleaning_only")
        known_keys.add("upscaling_only")
        all_defaults = {**DEFAULT_SETTINGS, **DEFAULT_BATCH_SETTINGS}
        known_keys.add("openai_compatible_url")
        known_keys.add("openai_compatible_api_key")
        known_keys.add("translation_mode")

        config_to_write = {}
        changed_setting_keys = []

        provider_models_to_save = current_config_on_disk.get(
            "provider_models", DEFAULT_SETTINGS["provider_models"].copy()
        )
        if not isinstance(provider_models_to_save, dict):  # Handle potential corruption
            provider_models_to_save = DEFAULT_SETTINGS["provider_models"].copy()

        # Migrate deprecated "Gemini" key → "Google"
        if "Gemini" in provider_models_to_save:
            provider_models_to_save.setdefault(
                "Google", provider_models_to_save.pop("Gemini")
            )

        selected_provider = incoming_settings.get("provider")
        selected_model = incoming_settings.get("model_name")
        if selected_provider and selected_model:
            provider_models_to_save[selected_provider] = selected_model

        old_provider_models = current_config_on_disk.get("provider_models", {})
        if old_provider_models != provider_models_to_save:
            changed_setting_keys.append("provider_models")
        config_to_write["provider_models"] = provider_models_to_save

        raw_osb_api_pm = current_config_on_disk.get("outside_text_api_provider_models")
        osb_api_provider_models_to_save = (
            raw_osb_api_pm.copy()
            if isinstance(raw_osb_api_pm, dict)
            else DEFAULT_SETTINGS["outside_text_api_provider_models"].copy()
        )
        selected_osb_api_provider = incoming_settings.get("outside_text_api_provider")
        selected_osb_api_model = incoming_settings.get("outside_text_api_model")
        if selected_osb_api_provider and selected_osb_api_model:
            osb_api_provider_models_to_save[selected_osb_api_provider] = (
                selected_osb_api_model
            )
        old_osb_api_provider_models = current_config_on_disk.get(
            "outside_text_api_provider_models", {}
        )
        if old_osb_api_provider_models != osb_api_provider_models_to_save:
            changed_setting_keys.append("outside_text_api_provider_models")
        config_to_write["outside_text_api_provider_models"] = (
            osb_api_provider_models_to_save
        )

        nullable_keys = {
            "model_name",
            "outside_text_api_model",
            "max_tokens",
            "reasoning_effort",
            "font_pack",
            "batch_font_pack",
        }
        # Hidden provider-specific controls send None; keep their on-disk value.
        preserve_when_none_keys = {"effort", "verbosity", "service_tier"}

        for key in known_keys:
            if key in {"provider_models", "outside_text_api_provider_models"}:
                continue
            has_incoming = key in incoming_settings
            incoming_value = incoming_settings.get(key)
            current_value_on_disk = current_config_on_disk.get(key)
            default_value = all_defaults.get(key)

            if has_incoming and incoming_value is None:
                if key in preserve_when_none_keys:
                    value_to_write = (
                        current_value_on_disk
                        if key in current_config_on_disk
                        else default_value
                    )
                elif key in nullable_keys:
                    value_to_write = None
                else:
                    value_to_write = default_value
            elif incoming_value is not None:
                value_to_write = incoming_value
            else:
                value_to_write = (
                    current_value_on_disk
                    if key in current_config_on_disk
                    else default_value
                )
            config_to_write[key] = value_to_write

            changed = False
            if key in current_config_on_disk:
                if current_value_on_disk != value_to_write:
                    changed = True
            elif value_to_write != default_value:
                changed = True

            if changed:
                changed_setting_keys.append(key)

        config_to_write = clamp_settings(config_to_write)

        config_to_write["config_version"] = CURRENT_CONFIG_VERSION
        if "last_seen_version" in current_config_on_disk:
            config_to_write["last_seen_version"] = current_config_on_disk[
                "last_seen_version"
            ]

        known_in_order = [k for k in CANONICAL_CONFIG_KEY_ORDER if k in config_to_write]
        unknown_keys = sorted(
            [k for k in config_to_write if k not in CANONICAL_CONFIG_KEY_ORDER]
        )
        ordered_keys = known_in_order + unknown_keys
        ordered_config: dict[str, Any] = OrderedDict(
            (k, config_to_write[k]) for k in ordered_keys
        )

        _write_config_atomic(ordered_config)

        if changed_setting_keys:
            changed_setting_keys = [k for k in changed_setting_keys if k is not None]
            changed_setting_keys.sort()
            return f"Saved changes: {', '.join(changed_setting_keys)}"
        else:
            return "Saved changes: none"

    except Exception as e:
        import traceback

        traceback.print_exc()
        return f"Failed to save settings: {e!s}"


def get_saved_settings() -> dict[str, Any]:
    """Get all saved settings from config file, falling back to defaults."""
    settings = {}
    settings.update(DEFAULT_SETTINGS)
    settings.update(DEFAULT_BATCH_SETTINGS)

    try:
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved_config = json.load(f)

            for key in settings:
                if key in saved_config:
                    settings[key] = saved_config[key]

            if "provider_models" not in settings:
                settings["provider_models"] = DEFAULT_SETTINGS["provider_models"].copy()
            elif not isinstance(settings["provider_models"], dict):
                log_message(
                    "Warning: 'provider_models' in config is not a dictionary. Resetting.",
                    always_print=True,
                )
                settings["provider_models"] = DEFAULT_SETTINGS["provider_models"].copy()

            if "outside_text_api_provider_models" not in settings or not isinstance(
                settings["outside_text_api_provider_models"], dict
            ):
                settings["outside_text_api_provider_models"] = DEFAULT_SETTINGS[
                    "outside_text_api_provider_models"
                ].copy()
            else:
                merged_osb_pm = DEFAULT_SETTINGS[
                    "outside_text_api_provider_models"
                ].copy()
                merged_osb_pm.update(settings["outside_text_api_provider_models"])
                settings["outside_text_api_provider_models"] = merged_osb_pm

            # Back-compat: migrate older configs
            try:
                # 1) provider string: Gemini -> Google, xAI -> SpaceXAI
                if saved_config.get("provider") == "Gemini":
                    settings["provider"] = "Google"
                if saved_config.get("provider") == "xAI":
                    settings["provider"] = "SpaceXAI"

                # 2) Legacy key renames (secret/token keys fill when unset or empty;
                #    regular keys fill only when the new key is absent)
                for old_key, new_key in LEGACY_SECRET_KEY_MIGRATIONS.items():
                    if (
                        new_key in settings
                        and not settings[new_key]
                        and saved_config.get(old_key)
                    ):
                        settings[new_key] = saved_config[old_key]
                for old_key, new_key in LEGACY_KEY_MIGRATIONS.items():
                    if (
                        new_key in settings
                        and new_key not in saved_config
                        and old_key in saved_config
                    ):
                        settings[new_key] = saved_config[old_key]

                # Fan out legacy single OSB font key to both SFX and Narration keys
                # whenever the individual key is absent.
                legacy_osb_font = None
                has_legacy_osb_font = False
                for old_font_key in (
                    "outside_text_font_pack",
                    "outside_text_osb_font_pack",
                ):
                    if old_font_key in saved_config:
                        legacy_osb_font = saved_config[old_font_key]
                        has_legacy_osb_font = True
                        break
                if has_legacy_osb_font:
                    for new_font_key in (
                        "outside_text_sfx_font_pack",
                        "outside_text_narration_font_pack",
                    ):
                        if new_font_key not in saved_config:
                            settings[new_font_key] = legacy_osb_font

                # 3) provider_models: move key 'Gemini' -> 'Google', 'xAI' -> 'SpaceXAI'
                pm = settings.get("provider_models") or {}
                if isinstance(pm, dict) and "Gemini" in pm:
                    pm.setdefault("Google", pm.get("Gemini"))
                    with contextlib.suppress(Exception):
                        del pm["Gemini"]
                    settings["provider_models"] = pm
                if isinstance(pm, dict) and "xAI" in pm:
                    pm.setdefault("SpaceXAI", pm.get("xAI"))
                    with contextlib.suppress(Exception):
                        del pm["xAI"]
                    settings["provider_models"] = pm

                # 4) ocr_method: paddleocr-vl -> paddleocr-vl-1.6
                if settings.get("ocr_method") == "paddleocr-vl":
                    settings["ocr_method"] = "paddleocr-vl-1.6"

                # 5) sd.cpp cache: cache-dit/taylorseer/dbcache -> step-skip
                if settings.get("outside_text_sdcpp_cache_mode") in (
                    "cache-dit",
                    "taylorseer",
                    "dbcache",
                ):
                    settings["outside_text_sdcpp_cache_mode"] = "step-skip"

                # 6) seg_model: yolo -> rfdetr
                if settings.get("seg_model") == "yolo":
                    settings["seg_model"] = "rfdetr"

                # 7) One-time detection confidence threshold reset for pre-v2 configs
                if _get_config_version(saved_config) < CURRENT_CONFIG_VERSION:
                    for key in _DETECTION_CONFIDENCE_KEYS:
                        settings[key] = DEFAULT_SETTINGS[key]
            except Exception:
                pass

            loaded_provider = settings.get("provider", DEFAULT_SETTINGS["provider"])
            provider_models_dict = settings.get(
                "provider_models", DEFAULT_SETTINGS["provider_models"]
            )
            saved_model_for_provider = provider_models_dict.get(loaded_provider)

            if (
                loaded_provider in {"OpenRouter", "OpenAI-Compatible", "OpenCode"}
                or saved_model_for_provider
            ):
                settings["model_name"] = saved_model_for_provider
            else:
                valid_models = PROVIDER_MODELS.get(loaded_provider, [])
                default_model_for_provider = DEFAULT_SETTINGS["provider_models"].get(
                    loaded_provider
                )
                if (
                    default_model_for_provider
                    and default_model_for_provider in valid_models
                ):
                    settings["model_name"] = default_model_for_provider
                elif valid_models:
                    settings["model_name"] = valid_models[0]
                else:
                    settings["model_name"] = None

            loaded_osb_provider = settings.get(
                "outside_text_api_provider",
                DEFAULT_SETTINGS["outside_text_api_provider"],
            )
            osb_pm = settings.get(
                "outside_text_api_provider_models",
                DEFAULT_SETTINGS["outside_text_api_provider_models"],
            )
            saved_osb_model = osb_pm.get(loaded_osb_provider)
            if saved_osb_model:
                settings["outside_text_api_model"] = saved_osb_model
            elif loaded_osb_provider == "OpenRouter":
                if not settings.get("outside_text_api_model"):
                    settings["outside_text_api_model"] = None
            else:
                valid_osb_models = API_INPAINTING_MODELS.get(loaded_osb_provider, [])
                if not settings.get("outside_text_api_model"):
                    settings["outside_text_api_model"] = (
                        valid_osb_models[0] if valid_osb_models else None
                    )

    except json.JSONDecodeError:
        log_message(
            f"Warning: Could not decode config file at {CONFIG_FILE}. Using defaults.",
            always_print=True,
        )
        default_provider = DEFAULT_SETTINGS["provider"]
        if default_provider not in {"OpenRouter", "OpenAI-Compatible"}:
            valid_models = PROVIDER_MODELS.get(default_provider, [])
            settings["model_name"] = valid_models[0] if valid_models else None
        else:
            settings["model_name"] = None
    except Exception as e:
        log_message(
            f"Warning: Error reading config file {CONFIG_FILE}: {e}. Using defaults.",
            always_print=True,
        )
        default_provider = DEFAULT_SETTINGS["provider"]
        if default_provider not in {"OpenRouter", "OpenAI-Compatible"}:
            valid_models = PROVIDER_MODELS.get(default_provider, [])
            settings["model_name"] = valid_models[0] if valid_models else None
        else:
            settings["model_name"] = None

    return clamp_settings(settings)


def reset_to_defaults() -> dict[str, Any]:
    """Reset all settings to default values, preserving saved API keys if they exist."""
    settings = {}
    settings.update(DEFAULT_SETTINGS)
    settings.update(DEFAULT_BATCH_SETTINGS)

    # Preserve existing keys if they exist in the current saved config
    current_saved = {}
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                current_saved = json.load(f)
        except Exception as e:
            raise RuntimeError(
                f"Could not read {CONFIG_FILE} to preserve API keys: {e}"
            ) from e
        if not isinstance(current_saved, dict):
            raise RuntimeError(
                f"Could not read {CONFIG_FILE} to preserve API keys: expected a JSON object"
            )

        preserved_keys = [
            "google_api_key",
            "openai_api_key",
            "anthropic_api_key",
            "spacexai_api_key",
            "meta_api_key",
            "deepseek_api_key",
            "zai_api_key",
            "moonshot_api_key",
            "mimo_api_key",
            "qwencloud_api_key",
            "opencode_api_key",
            "opencode_tier",
            "openrouter_api_key",
            "openai_compatible_api_key",
            "huggingface_token",
            "config_version",
            "last_seen_version",
        ]
        for key in preserved_keys:
            if key in current_saved:
                settings[key] = current_saved[key]
        for old_key, new_key in LEGACY_SECRET_KEY_MIGRATIONS.items():
            if not settings.get(new_key) and current_saved.get(old_key):
                settings[new_key] = current_saved[old_key]

        if "font_pack" in current_saved:
            settings["font_pack"] = current_saved["font_pack"]
        if "batch_font_pack" in current_saved:
            settings["batch_font_pack"] = current_saved["batch_font_pack"]
        legacy_osb_font = None
        has_legacy_osb_font = False
        for old_font_key in (
            "outside_text_font_pack",
            "outside_text_osb_font_pack",
        ):
            if old_font_key in current_saved:
                legacy_osb_font = current_saved[old_font_key]
                has_legacy_osb_font = True
                break
        for new_font_key in (
            "outside_text_sfx_font_pack",
            "outside_text_narration_font_pack",
        ):
            if new_font_key in current_saved:
                settings[new_font_key] = current_saved[new_font_key]
            elif has_legacy_osb_font:
                settings[new_font_key] = legacy_osb_font

        if "provider" in current_saved:
            settings["provider"] = current_saved["provider"]
        if "provider_models" in current_saved and isinstance(
            current_saved["provider_models"], dict
        ):
            settings["provider_models"] = current_saved["provider_models"].copy()
        else:
            settings["provider_models"] = DEFAULT_SETTINGS["provider_models"].copy()

    if "provider_models" not in settings:
        settings["provider_models"] = DEFAULT_SETTINGS["provider_models"].copy()
    settings["outside_text_api_provider_models"] = DEFAULT_SETTINGS[
        "outside_text_api_provider_models"
    ].copy()

    preserved_provider = settings.get("provider", DEFAULT_SETTINGS["provider"])
    settings["model_name"] = settings["provider_models"].get(preserved_provider)
    _apply_provider_sampling_defaults(settings, preserved_provider)
    settings["cleaning_only"] = DEFAULT_SETTINGS["cleaning_only"]
    settings["upscaling_only"] = DEFAULT_SETTINGS["upscaling_only"]
    settings["translation_mode"] = DEFAULT_SETTINGS["translation_mode"]

    return settings
