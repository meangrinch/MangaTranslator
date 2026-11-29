from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from core.config import (
    CleaningConfig,
    DetectionConfig,
    MangaTranslatorConfig,
    OutputConfig,
    OutsideTextConfig,
    PreprocessingConfig,
    RenderingConfig,
    TranslationConfig,
)
from utils.model_metadata import (
    flux_sdcpp_valid_diffusion_quant,
    flux_sdcpp_valid_text_encoder_quant,
    flux_valid_backend,
)


@dataclass
class UIDetectionSettings:
    """UI state for detection settings."""

    confidence: float = 0.6
    conjoined_confidence: float = 0.35
    panel_confidence: float = 0.25
    seg_model: str = "yolo"  # "sam3", "sam2", or "yolo"
    bubble_detector_model: str = "yolo_2"  # "yolo_1" or "yolo_2"
    conjoined_detection: bool = True
    use_panel_sorting: bool = True
    use_osb_text_verification: bool = True


@dataclass
class UICleaningSettings:
    """UI state for cleaning settings."""

    thresholding_value: int = 200
    use_otsu_threshold: bool = False
    auto_threshold: bool = True
    roi_shrink_px: int = 5
    inpaint_colored_bubbles: bool = True
    text_segmentation: bool = True


@dataclass
class UITranslationProviderSettings:
    """UI state for translation provider settings."""

    provider: str = "Google"
    google_api_key: str | None = ""
    openai_api_key: str | None = ""
    anthropic_api_key: str | None = ""
    xai_api_key: str | None = ""
    meta_api_key: str | None = ""
    deepseek_api_key: str | None = ""
    zai_api_key: str | None = ""
    moonshot_api_key: str | None = ""
    mimo_api_key: str | None = ""
    qwencloud_api_key: str | None = ""
    opencode_api_key: str | None = ""
    opencode_tier: str = "zen"
    openrouter_api_key: str | None = ""
    openai_compatible_url: str = "http://localhost:8080/v1"
    openai_compatible_api_key: str | None = ""
    # SSE streaming for the OpenAI-Compatible endpoint (HTTP 524 avoidance)
    openai_compatible_streaming: bool = True
    # Cloudflare bypass (applies to every provider's endpoint)
    cf_bypass_enabled: bool = False
    cf_bypass_mode: str = "auto"  # "auto", "curl_cffi", or "stealth"
    cf_bypass_headless: bool = True
    cf_bypass_timeout: int = 90
    cf_bypass_proxies: str = ""


@dataclass
class UITranslationLLMSettings:
    """UI state for LLM-specific translation settings."""

    model_name: str | None = None
    temperature: float = 0.1
    top_p: float = 0.95
    top_k: int = 64
    max_tokens: int | None = None
    translation_mode: str = "one-step"
    reading_direction: str = "rtl"
    send_full_page_context: bool = True
    whiteout_conjoined_bubbles: bool = True
    upscale_method: str = "model_lite"
    bubble_min_side_pixels: int = 128
    context_image_max_side_pixels: int = 1024
    osb_min_side_pixels: int = 128
    special_instructions: str | None = None
    ero_doujinshi_mode: bool = False
    ocr_correction: bool = False
    force_cache_translations: bool = False
    ocr_method: str = "LLM"  # "LLM", "baberu-ocr", "hayai-ocr-v2.5-nova", "manga-ocr", or "paddleocr-vl-1.6"


@dataclass
class UIRenderingSettings:
    """UI state for rendering settings."""

    max_font_size: int = 32
    min_font_size: int = 8
    auto_font_size: bool = True
    line_spacing_mult: float = 1.0
    use_ligatures: bool = False
    hyphenate_before_scaling: bool = True
    hyphenation_min_word_length: int = 8
    badness_exponent: float = 3.0
    padding_pixels: float = 4.0
    supersampling_factor: int = 4
    detach_trailing_punctuation: bool = True
    auto_vertical_text: bool = True
    vertical_line_spacing_mult: float = 1.0
    vertical_font_size_mult: float = 1.0


@dataclass
class UIOutputSettings:
    """UI state for output settings."""

    output_format: str = "png"
    jpeg_quality: int = 95
    png_compression: int = 2
    image_upscale_mode: str = "off"  # "off", "initial", "final"
    image_upscale_factor: float = 2.0
    image_upscale_model: str = "model_lite"  # "model" or "model_lite"


@dataclass
class UIOutsideTextSettings:
    """UI state for outside speech bubble text removal settings."""

    enabled: bool = False
    enable_page_number_filtering: bool = False
    page_filter_margin_threshold: float = 0.1
    page_filter_min_area_ratio: float = 0.05
    min_area_ignore_ratio: float = 0.0
    seed: int = 1  # -1 = random
    huggingface_token: str = ""
    # flux_klein_9b, flux_klein_4b, flux_kontext, flux3_klein, fibo2_edit_turbo,
    # qwen_image_2_1_turbo, lama_manga, opencv, none
    inpainting_method: str = "flux_klein_4b"
    flux_backend: str = "sdnq"  # "sdcpp", "sdnq", "nunchaku"; see FLUX_METHOD_BACKENDS
    flux_low_vram: str = "auto"  # SDNQ CPU offload: "auto", "on" or "off"
    flux_sdcpp_cache_mode: str = "step-skip"
    flux_sdcpp_diffusion_quant: str = "Q4_K_M"
    flux_sdcpp_text_encoder_quant: str = "Q4_K_XL"
    flux_num_inference_steps: int = 4
    flux_luminance_correction: bool = (
        True  # Match patch luminance to surrounding context
    )
    flux_upscale_small_crops: bool = True
    flux_group_regions: bool = False
    flux_preserve_art: bool = True
    flux_residual_diff_threshold: float = 0.15
    osb_confidence: float = 0.5
    osb_text_free_only: bool = False
    osb_recover_missed_text: bool = True
    osb_font_dir: str = ""  # Empty = use main font
    osb_max_font_size: int = 64
    osb_min_font_size: int = 10
    osb_use_ligatures: bool = False
    osb_outline_ratio: float = 0.15
    osb_line_spacing: float = 1.0
    osb_padding_pixels: float = 4.0
    osb_auto_vertical_text: bool = True
    osb_vertical_line_spacing_mult: float = 1.0
    osb_vertical_font_size_mult: float = 1.0
    bbox_expansion_percent_width: float = 0.1
    bbox_expansion_percent_height: float = 0.1
    osb_render_expansion_narrow_multiplier: float = 1.0
    osb_render_expansion_tiny_multiplier: float = 1.0
    osb_render_expansion_aspect_ratio_threshold: float = 0.4
    osb_render_expansion_area_ratio_threshold: float = 0.005
    text_box_proximity_ratio: float = 0.02
    osb_follow_tilt: bool = True
    osb_max_tilt_deg: float = 20.0
    osb_min_tilt_deg: float = 3.0
    osb_tilt_confidence_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.flux_backend = flux_valid_backend(
            self.inpainting_method, self.flux_backend
        )
        self.flux_sdcpp_diffusion_quant = flux_sdcpp_valid_diffusion_quant(
            self.inpainting_method, self.flux_sdcpp_diffusion_quant
        )
        self.flux_sdcpp_text_encoder_quant = flux_sdcpp_valid_text_encoder_quant(
            self.inpainting_method, self.flux_sdcpp_text_encoder_quant
        )


@dataclass
class UIGeneralSettings:
    """UI state for general application settings."""

    verbose: bool = False
    cleaning_only: bool = False
    upscaling_only: bool = False
    test_mode: bool = False
    enable_web_search: bool = False
    # Google, Gemini 3+: lets the model zoom into and rotate crops with code
    enable_code_execution: bool = False
    use_custom_sampling: bool = True
    image_detail: str = "auto"  # OpenAI models (auto/original/high/low)
    # Gemini before 3 (auto/high/medium/low); newer models use the per-image fields
    media_resolution: str = "auto"
    media_resolution_bubbles: str = "auto"  # Gemini 3+ and SpaceXAI
    media_resolution_context: str = "auto"  # Gemini 3+ and SpaceXAI
    reasoning_effort: str | None = None
    # Claude Opus 4.5+, Sonnet 4.6+, Haiku 5.5+, Fable 5+: how eagerly it spends tokens
    effort: str | None = None
    verbosity: str | None = None  # GPT-5 and GPT-6 series (high/medium/low)
    auto_scale: bool = True
    split_long_strips: bool = True
    overlap_llm_with_inpaint: bool = True


@dataclass
class UIConfigState:
    """Represents the complete configuration state managed by the UI."""

    detection: UIDetectionSettings = field(default_factory=UIDetectionSettings)
    cleaning: UICleaningSettings = field(default_factory=UICleaningSettings)
    provider_settings: UITranslationProviderSettings = field(
        default_factory=UITranslationProviderSettings
    )
    llm_settings: UITranslationLLMSettings = field(
        default_factory=UITranslationLLMSettings
    )
    rendering: UIRenderingSettings = field(default_factory=UIRenderingSettings)
    output: UIOutputSettings = field(default_factory=UIOutputSettings)
    outside_text: UIOutsideTextSettings = field(default_factory=UIOutsideTextSettings)
    general: UIGeneralSettings = field(default_factory=UIGeneralSettings)

    # Specific UI elements state (saved in config.json)
    input_language: str = "Japanese"
    output_language: str = "English"
    font_pack: str | None = None
    batch_input_language: str = "Japanese"
    batch_output_language: str = "English"
    batch_font_pack: str | None = None
    batch_special_instructions: str | None = None
    batch_ero_doujinshi_mode: bool = False
    batch_parallel_requests: int = 1
    batch_parallel_within_pages: bool = False
    batch_overlap_llm_with_inpaint: bool = True
    batch_retry_failed_once: bool = True
    batch_previous_context_image_count: int = 0
    batch_previous_context_text_count: int = 3
    batch_terminology_memory: bool = True
    # Not saved: a remembered choice would feed one series' glossary into the next
    batch_glossary_file: str = ""

    def to_save_dict(self) -> dict[str, Any]:
        """Converts the UI state into a dictionary suitable for saving to config.json."""
        data = {
            "confidence": self.detection.confidence,
            "conjoined_confidence": self.detection.conjoined_confidence,
            "panel_confidence": self.detection.panel_confidence,
            "seg_model": self.detection.seg_model,
            "bubble_detector_model": self.detection.bubble_detector_model,
            "conjoined_detection": self.detection.conjoined_detection,
            "use_panel_sorting": self.detection.use_panel_sorting,
            "use_osb_text_verification": self.detection.use_osb_text_verification,
            "reading_direction": self.llm_settings.reading_direction,
            "thresholding_value": self.cleaning.thresholding_value,
            "use_otsu_threshold": self.cleaning.use_otsu_threshold,
            "auto_threshold": self.cleaning.auto_threshold,
            "roi_shrink_px": self.cleaning.roi_shrink_px,
            "inpaint_colored_bubbles": self.cleaning.inpaint_colored_bubbles,
            "text_segmentation": self.cleaning.text_segmentation,
            "provider": self.provider_settings.provider,
            "google_api_key": self.provider_settings.google_api_key,
            "openai_api_key": self.provider_settings.openai_api_key,
            "anthropic_api_key": self.provider_settings.anthropic_api_key,
            "xai_api_key": self.provider_settings.xai_api_key,
            "meta_api_key": self.provider_settings.meta_api_key,
            "deepseek_api_key": self.provider_settings.deepseek_api_key,
            "zai_api_key": self.provider_settings.zai_api_key,
            "moonshot_api_key": self.provider_settings.moonshot_api_key,
            "mimo_api_key": self.provider_settings.mimo_api_key,
            "qwencloud_api_key": self.provider_settings.qwencloud_api_key,
            "opencode_api_key": self.provider_settings.opencode_api_key,
            "opencode_tier": self.provider_settings.opencode_tier,
            "openrouter_api_key": self.provider_settings.openrouter_api_key,
            "openai_compatible_url": self.provider_settings.openai_compatible_url,
            "openai_compatible_api_key": self.provider_settings.openai_compatible_api_key,
            "openai_compatible_streaming": self.provider_settings.openai_compatible_streaming,
            "cf_bypass_enabled": self.provider_settings.cf_bypass_enabled,
            "cf_bypass_mode": self.provider_settings.cf_bypass_mode,
            "cf_bypass_headless": self.provider_settings.cf_bypass_headless,
            "cf_bypass_timeout": self.provider_settings.cf_bypass_timeout,
            "cf_bypass_proxies": self.provider_settings.cf_bypass_proxies,
            "model_name": self.llm_settings.model_name,
            "temperature": self.llm_settings.temperature,
            "top_p": self.llm_settings.top_p,
            "top_k": self.llm_settings.top_k,
            "max_tokens": self.llm_settings.max_tokens,
            "translation_mode": self.llm_settings.translation_mode,
            "ocr_method": self.llm_settings.ocr_method,
            "send_full_page_context": self.llm_settings.send_full_page_context,
            "whiteout_conjoined_bubbles": self.llm_settings.whiteout_conjoined_bubbles,
            "upscale_method": self.llm_settings.upscale_method,
            "bubble_min_side_pixels": self.llm_settings.bubble_min_side_pixels,
            "context_image_max_side_pixels": self.llm_settings.context_image_max_side_pixels,
            "osb_min_side_pixels": self.llm_settings.osb_min_side_pixels,
            "special_instructions": self.llm_settings.special_instructions or "",
            "ero_doujinshi_mode": self.llm_settings.ero_doujinshi_mode,
            "ocr_correction": self.llm_settings.ocr_correction,
            "force_cache_translations": self.llm_settings.force_cache_translations,
            "overlap_llm_with_inpaint": self.general.overlap_llm_with_inpaint,
            "font_pack": self.font_pack,
            "max_font_size": self.rendering.max_font_size,
            "min_font_size": self.rendering.min_font_size,
            "auto_font_size": self.rendering.auto_font_size,
            "line_spacing_mult": self.rendering.line_spacing_mult,
            "use_ligatures": self.rendering.use_ligatures,
            "hyphenate_before_scaling": self.rendering.hyphenate_before_scaling,
            "hyphenation_min_word_length": self.rendering.hyphenation_min_word_length,
            "badness_exponent": self.rendering.badness_exponent,
            "padding_pixels": self.rendering.padding_pixels,
            "supersampling_factor": self.rendering.supersampling_factor,
            "detach_trailing_punctuation": self.rendering.detach_trailing_punctuation,
            "auto_vertical_text": self.rendering.auto_vertical_text,
            "vertical_line_spacing_mult": self.rendering.vertical_line_spacing_mult,
            "vertical_font_size_mult": self.rendering.vertical_font_size_mult,
            "outside_text_enabled": self.outside_text.enabled,
            "outside_text_seed": self.outside_text.seed,
            "outside_text_huggingface_token": self.outside_text.huggingface_token,
            "outside_text_inpainting_method": self.outside_text.inpainting_method,
            "outside_text_flux_backend": self.outside_text.flux_backend,
            "outside_text_flux_low_vram": self.outside_text.flux_low_vram,
            "outside_text_flux_sdcpp_cache_mode": self.outside_text.flux_sdcpp_cache_mode,
            "outside_text_flux_sdcpp_diffusion_quant": self.outside_text.flux_sdcpp_diffusion_quant,
            "outside_text_flux_sdcpp_text_encoder_quant": self.outside_text.flux_sdcpp_text_encoder_quant,
            "outside_text_flux_num_inference_steps": self.outside_text.flux_num_inference_steps,
            "outside_text_flux_luminance_correction": self.outside_text.flux_luminance_correction,
            "outside_text_flux_upscale_small_crops": self.outside_text.flux_upscale_small_crops,
            "outside_text_flux_group_regions": self.outside_text.flux_group_regions,
            "outside_text_flux_preserve_art": self.outside_text.flux_preserve_art,
            "outside_text_flux_residual_diff_threshold": self.outside_text.flux_residual_diff_threshold,
            "outside_text_osb_confidence": self.outside_text.osb_confidence,
            "outside_text_osb_text_free_only": self.outside_text.osb_text_free_only,
            "outside_text_osb_recover_missed_text": self.outside_text.osb_recover_missed_text,
            "outside_text_enable_page_number_filtering": self.outside_text.enable_page_number_filtering,
            "outside_text_page_filter_margin_threshold": self.outside_text.page_filter_margin_threshold,
            "outside_text_page_filter_min_area_ratio": self.outside_text.page_filter_min_area_ratio,
            "outside_text_min_area_ignore_ratio": self.outside_text.min_area_ignore_ratio,
            "outside_text_osb_font_pack": self.outside_text.osb_font_dir,
            "outside_text_osb_max_font_size": self.outside_text.osb_max_font_size,
            "outside_text_osb_min_font_size": self.outside_text.osb_min_font_size,
            "outside_text_osb_use_ligatures": self.outside_text.osb_use_ligatures,
            "outside_text_osb_outline_ratio": self.outside_text.osb_outline_ratio,
            "outside_text_osb_line_spacing": self.outside_text.osb_line_spacing,
            "outside_text_osb_padding_pixels": self.outside_text.osb_padding_pixels,
            "outside_text_osb_auto_vertical_text": self.outside_text.osb_auto_vertical_text,
            "outside_text_osb_vertical_line_spacing_mult": self.outside_text.osb_vertical_line_spacing_mult,
            "outside_text_osb_vertical_font_size_mult": self.outside_text.osb_vertical_font_size_mult,
            "outside_text_bbox_expansion_percent_width": self.outside_text.bbox_expansion_percent_width,
            "outside_text_bbox_expansion_percent_height": self.outside_text.bbox_expansion_percent_height,
            "outside_text_osb_render_expansion_narrow_multiplier": (
                self.outside_text.osb_render_expansion_narrow_multiplier
            ),
            "outside_text_osb_render_expansion_tiny_multiplier": (
                self.outside_text.osb_render_expansion_tiny_multiplier
            ),
            "outside_text_osb_render_expansion_aspect_ratio_threshold": (
                self.outside_text.osb_render_expansion_aspect_ratio_threshold
            ),
            "outside_text_osb_render_expansion_area_ratio_threshold": (
                self.outside_text.osb_render_expansion_area_ratio_threshold
            ),
            "outside_text_text_box_proximity_ratio": self.outside_text.text_box_proximity_ratio,
            "outside_text_osb_follow_tilt": self.outside_text.osb_follow_tilt,
            "outside_text_osb_max_tilt_deg": self.outside_text.osb_max_tilt_deg,
            "outside_text_osb_min_tilt_deg": self.outside_text.osb_min_tilt_deg,
            "outside_text_osb_tilt_confidence_threshold": (
                self.outside_text.osb_tilt_confidence_threshold
            ),
            "output_format": self.output.output_format,
            "jpeg_quality": self.output.jpeg_quality,
            "png_compression": self.output.png_compression,
            "image_upscale_mode": self.output.image_upscale_mode,
            "image_upscale_factor": self.output.image_upscale_factor,
            "image_upscale_model": self.output.image_upscale_model,
            "verbose": self.general.verbose,
            "cleaning_only": self.general.cleaning_only,
            "upscaling_only": self.general.upscaling_only,
            "test_mode": self.general.test_mode,
            "enable_web_search": self.general.enable_web_search,
            "enable_code_execution": self.general.enable_code_execution,
            "use_custom_sampling": self.general.use_custom_sampling,
            "image_detail": self.general.image_detail,
            "media_resolution": self.general.media_resolution,
            "media_resolution_bubbles": self.general.media_resolution_bubbles,
            "media_resolution_context": self.general.media_resolution_context,
            "reasoning_effort": self.general.reasoning_effort,
            "effort": self.general.effort,
            "verbosity": self.general.verbosity,
            "auto_scale": self.general.auto_scale,
            "split_long_strips": self.general.split_long_strips,
            "input_language": self.input_language,
            "output_language": self.output_language,
            "batch_input_language": self.batch_input_language,
            "batch_output_language": self.batch_output_language,
            "batch_font_pack": self.batch_font_pack,
            "batch_special_instructions": self.batch_special_instructions or "",
            "batch_ero_doujinshi_mode": self.batch_ero_doujinshi_mode,
            "batch_parallel_requests": self.batch_parallel_requests,
            "batch_parallel_within_pages": self.batch_parallel_within_pages,
            "batch_overlap_llm_with_inpaint": self.batch_overlap_llm_with_inpaint,
            "batch_retry_failed_once": self.batch_retry_failed_once,
            "batch_previous_context_image_count": (
                self.batch_previous_context_image_count
                if (
                    self.llm_settings.send_full_page_context
                    and self.llm_settings.ocr_method == "LLM"
                )
                else 0
            ),
            "batch_previous_context_text_count": self.batch_previous_context_text_count,
            "batch_terminology_memory": self.batch_terminology_memory,
        }
        return data

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "UIConfigState":
        """Creates a UIConfigState instance from a dictionary (e.g., loaded from config.json)."""

        from . import (  # Local import to avoid circular dependency issues
            settings_manager,
        )

        defaults = settings_manager.DEFAULT_SETTINGS.copy()
        defaults.update(settings_manager.DEFAULT_BATCH_SETTINGS)

        return UIConfigState(
            detection=UIDetectionSettings(
                confidence=data.get("confidence", defaults["confidence"]),
                conjoined_confidence=data.get(
                    "conjoined_confidence", defaults.get("conjoined_confidence", 0.35)
                ),
                panel_confidence=data.get(
                    "panel_confidence", defaults.get("panel_confidence", 0.25)
                ),
                seg_model=data.get("seg_model", defaults.get("seg_model", "yolo")),
                bubble_detector_model=data.get(
                    "bubble_detector_model",
                    defaults.get("bubble_detector_model", "yolo_2"),
                ),
                conjoined_detection=data.get(
                    "conjoined_detection",
                    defaults.get("conjoined_detection", True),
                ),
                use_osb_text_verification=data.get(
                    "use_osb_text_verification",
                    defaults.get("use_osb_text_verification", True),
                ),
                use_panel_sorting=data.get(
                    "use_panel_sorting",
                    defaults.get("use_panel_sorting", True),
                ),
            ),
            cleaning=UICleaningSettings(
                thresholding_value=data.get(
                    "thresholding_value", defaults["thresholding_value"]
                ),
                use_otsu_threshold=data.get(
                    "use_otsu_threshold", defaults["use_otsu_threshold"]
                ),
                auto_threshold=data.get(
                    "auto_threshold", defaults.get("auto_threshold", True)
                ),
                roi_shrink_px=data.get(
                    "roi_shrink_px", defaults.get("roi_shrink_px", 5)
                ),
                inpaint_colored_bubbles=data.get(
                    "inpaint_colored_bubbles",
                    defaults.get("inpaint_colored_bubbles", True),
                ),
                text_segmentation=data.get(
                    "text_segmentation", defaults.get("text_segmentation", True)
                ),
            ),
            outside_text=UIOutsideTextSettings(
                enabled=data.get("outside_text_enabled", False),
                enable_page_number_filtering=data.get(
                    "outside_text_enable_page_number_filtering",
                    defaults.get("outside_text_enable_page_number_filtering", False),
                ),
                page_filter_margin_threshold=data.get(
                    "outside_text_page_filter_margin_threshold",
                    defaults.get("outside_text_page_filter_margin_threshold", 0.1),
                ),
                page_filter_min_area_ratio=data.get(
                    "outside_text_page_filter_min_area_ratio",
                    defaults.get("outside_text_page_filter_min_area_ratio", 0.05),
                ),
                min_area_ignore_ratio=data.get(
                    "outside_text_min_area_ignore_ratio",
                    defaults.get("outside_text_min_area_ignore_ratio", 0.0),
                ),
                seed=data.get("outside_text_seed", 1),
                huggingface_token=data.get("outside_text_huggingface_token", ""),
                inpainting_method=data.get(
                    "outside_text_inpainting_method",
                    defaults.get("outside_text_inpainting_method", "flux_klein_4b"),
                ),
                flux_backend=data.get(
                    "outside_text_flux_backend",
                    defaults.get("outside_text_flux_backend", "sdnq"),
                ),
                flux_low_vram=data.get("outside_text_flux_low_vram", "auto"),
                flux_sdcpp_cache_mode=data.get(
                    "outside_text_flux_sdcpp_cache_mode",
                    defaults.get("outside_text_flux_sdcpp_cache_mode", "step-skip"),
                ),
                flux_sdcpp_diffusion_quant=data.get(
                    "outside_text_flux_sdcpp_diffusion_quant",
                    defaults.get("outside_text_flux_sdcpp_diffusion_quant", "Q4_K_M"),
                ),
                flux_sdcpp_text_encoder_quant=data.get(
                    "outside_text_flux_sdcpp_text_encoder_quant",
                    defaults.get(
                        "outside_text_flux_sdcpp_text_encoder_quant", "Q4_K_XL"
                    ),
                ),
                flux_num_inference_steps=data.get(
                    "outside_text_flux_num_inference_steps", 4
                ),
                flux_luminance_correction=data.get(
                    "outside_text_flux_luminance_correction", True
                ),
                flux_upscale_small_crops=data.get(
                    "outside_text_flux_upscale_small_crops", True
                ),
                flux_group_regions=data.get("outside_text_flux_group_regions", False),
                flux_preserve_art=data.get("outside_text_flux_preserve_art", True),
                flux_residual_diff_threshold=data.get(
                    "outside_text_flux_residual_diff_threshold", 0.15
                ),
                osb_confidence=data.get("outside_text_osb_confidence", 0.5),
                osb_text_free_only=data.get("outside_text_osb_text_free_only", False),
                osb_recover_missed_text=data.get(
                    "outside_text_osb_recover_missed_text", True
                ),
                osb_font_dir=data.get(
                    "outside_text_osb_font_pack",
                    defaults.get("outside_text_osb_font_pack", ""),
                ),
                osb_max_font_size=data.get("outside_text_osb_max_font_size", 64),
                osb_min_font_size=data.get("outside_text_osb_min_font_size", 10),
                osb_use_ligatures=data.get("outside_text_osb_use_ligatures", False),
                osb_outline_ratio=data.get("outside_text_osb_outline_ratio", 0.15),
                osb_line_spacing=data.get("outside_text_osb_line_spacing", 1.0),
                osb_padding_pixels=data.get("outside_text_osb_padding_pixels", 4.0),
                osb_auto_vertical_text=data.get(
                    "outside_text_osb_auto_vertical_text",
                    defaults.get("outside_text_osb_auto_vertical_text", True),
                ),
                osb_vertical_line_spacing_mult=data.get(
                    "outside_text_osb_vertical_line_spacing_mult", 1.0
                ),
                osb_vertical_font_size_mult=data.get(
                    "outside_text_osb_vertical_font_size_mult", 1.0
                ),
                bbox_expansion_percent_width=data.get(
                    "outside_text_bbox_expansion_percent_width", 0.1
                ),
                bbox_expansion_percent_height=data.get(
                    "outside_text_bbox_expansion_percent_height", 0.1
                ),
                osb_render_expansion_narrow_multiplier=data.get(
                    "outside_text_osb_render_expansion_narrow_multiplier",
                    defaults.get(
                        "outside_text_osb_render_expansion_narrow_multiplier", 1.0
                    ),
                ),
                osb_render_expansion_tiny_multiplier=data.get(
                    "outside_text_osb_render_expansion_tiny_multiplier",
                    defaults.get(
                        "outside_text_osb_render_expansion_tiny_multiplier", 1.0
                    ),
                ),
                osb_render_expansion_aspect_ratio_threshold=data.get(
                    "outside_text_osb_render_expansion_aspect_ratio_threshold", 0.4
                ),
                osb_render_expansion_area_ratio_threshold=data.get(
                    "outside_text_osb_render_expansion_area_ratio_threshold", 0.005
                ),
                text_box_proximity_ratio=data.get(
                    "outside_text_text_box_proximity_ratio", 0.02
                ),
                osb_follow_tilt=data.get("outside_text_osb_follow_tilt", True),
                osb_max_tilt_deg=data.get("outside_text_osb_max_tilt_deg", 20.0),
                osb_min_tilt_deg=data.get("outside_text_osb_min_tilt_deg", 3.0),
                osb_tilt_confidence_threshold=data.get(
                    "outside_text_osb_tilt_confidence_threshold", 0.5
                ),
            ),
            provider_settings=UITranslationProviderSettings(
                provider=data.get("provider", defaults["provider"]),
                google_api_key=data.get(
                    "google_api_key", defaults.get("google_api_key", "")
                ),
                openai_api_key=data.get("openai_api_key", defaults["openai_api_key"]),
                anthropic_api_key=data.get(
                    "anthropic_api_key", defaults["anthropic_api_key"]
                ),
                xai_api_key=data.get("xai_api_key", defaults["xai_api_key"]),
                meta_api_key=data.get("meta_api_key", defaults.get("meta_api_key", "")),
                deepseek_api_key=data.get(
                    "deepseek_api_key", defaults.get("deepseek_api_key", "")
                ),
                zai_api_key=data.get("zai_api_key", defaults.get("zai_api_key", "")),
                moonshot_api_key=data.get(
                    "moonshot_api_key", defaults.get("moonshot_api_key", "")
                ),
                mimo_api_key=data.get("mimo_api_key", defaults.get("mimo_api_key", "")),
                qwencloud_api_key=data.get(
                    "qwencloud_api_key", defaults.get("qwencloud_api_key", "")
                ),
                opencode_api_key=data.get(
                    "opencode_api_key", defaults.get("opencode_api_key", "")
                ),
                opencode_tier=data.get(
                    "opencode_tier", defaults.get("opencode_tier", "zen")
                ),
                openrouter_api_key=data.get(
                    "openrouter_api_key", defaults["openrouter_api_key"]
                ),
                openai_compatible_url=data.get(
                    "openai_compatible_url", defaults["openai_compatible_url"]
                ),
                openai_compatible_api_key=data.get(
                    "openai_compatible_api_key", defaults["openai_compatible_api_key"]
                ),
                openai_compatible_streaming=bool(
                    data.get(
                        "openai_compatible_streaming",
                        defaults.get("openai_compatible_streaming", True),
                    )
                ),
                cf_bypass_enabled=data.get(
                    "cf_bypass_enabled", defaults.get("cf_bypass_enabled", False)
                ),
                cf_bypass_mode=data.get(
                    "cf_bypass_mode", defaults.get("cf_bypass_mode", "auto")
                ),
                cf_bypass_headless=data.get(
                    "cf_bypass_headless", defaults.get("cf_bypass_headless", True)
                ),
                cf_bypass_timeout=data.get(
                    "cf_bypass_timeout", defaults.get("cf_bypass_timeout", 90)
                ),
                cf_bypass_proxies=data.get(
                    "cf_bypass_proxies", defaults.get("cf_bypass_proxies", "")
                ),
            ),
            llm_settings=UITranslationLLMSettings(
                model_name=data.get("model_name"),
                temperature=data.get("temperature", defaults["temperature"]),
                top_p=data.get("top_p", defaults["top_p"]),
                top_k=data.get("top_k", defaults["top_k"]),
                max_tokens=data.get("max_tokens", defaults.get("max_tokens")),
                translation_mode=data.get(
                    "translation_mode", defaults["translation_mode"]
                ),
                ocr_method=data.get("ocr_method", defaults.get("ocr_method", "LLM")),
                reading_direction=data.get(
                    "reading_direction", defaults["reading_direction"]
                ),
                send_full_page_context=data.get("send_full_page_context", True),
                whiteout_conjoined_bubbles=data.get("whiteout_conjoined_bubbles", True),
                upscale_method=data.get(
                    "upscale_method", defaults.get("upscale_method", "model_lite")
                ),
                bubble_min_side_pixels=data.get("bubble_min_side_pixels", 128),
                context_image_max_side_pixels=data.get(
                    "context_image_max_side_pixels", 1024
                ),
                osb_min_side_pixels=data.get("osb_min_side_pixels", 128),
                special_instructions=data.get("special_instructions") or None,
                ero_doujinshi_mode=bool(
                    data.get(
                        "ero_doujinshi_mode",
                        defaults.get("ero_doujinshi_mode", False),
                    )
                ),
                ocr_correction=bool(
                    data.get("ocr_correction", defaults.get("ocr_correction", False))
                ),
                force_cache_translations=bool(
                    data.get(
                        "force_cache_translations",
                        defaults.get("force_cache_translations", False),
                    )
                ),
            ),
            rendering=UIRenderingSettings(
                max_font_size=data.get("max_font_size", defaults["max_font_size"]),
                min_font_size=data.get("min_font_size", defaults["min_font_size"]),
                auto_font_size=data.get(
                    "auto_font_size", defaults.get("auto_font_size", True)
                ),
                line_spacing_mult=data.get(
                    "line_spacing_mult", defaults["line_spacing_mult"]
                ),
                use_ligatures=data.get("use_ligatures", defaults["use_ligatures"]),
                hyphenate_before_scaling=data.get(
                    "hyphenate_before_scaling",
                    defaults.get("hyphenate_before_scaling", True),
                ),
                hyphenation_min_word_length=data.get(
                    "hyphenation_min_word_length",
                    defaults.get("hyphenation_min_word_length", 8),
                ),
                badness_exponent=data.get(
                    "badness_exponent", defaults.get("badness_exponent", 3.0)
                ),
                padding_pixels=data.get(
                    "padding_pixels", defaults.get("padding_pixels", 4.0)
                ),
                supersampling_factor=data.get(
                    "supersampling_factor", defaults.get("supersampling_factor", 4)
                ),
                detach_trailing_punctuation=data.get(
                    "detach_trailing_punctuation",
                    defaults.get("detach_trailing_punctuation", True),
                ),
                auto_vertical_text=data.get(
                    "auto_vertical_text",
                    defaults.get("auto_vertical_text", True),
                ),
                vertical_line_spacing_mult=data.get("vertical_line_spacing_mult", 1.0),
                vertical_font_size_mult=data.get("vertical_font_size_mult", 1.0),
            ),
            output=UIOutputSettings(
                output_format=data.get("output_format", defaults["output_format"]),
                jpeg_quality=data.get("jpeg_quality", defaults["jpeg_quality"]),
                png_compression=data.get(
                    "png_compression", defaults["png_compression"]
                ),
                image_upscale_mode=data.get(
                    "image_upscale_mode", defaults.get("image_upscale_mode", "off")
                ),
                image_upscale_factor=data.get(
                    "image_upscale_factor",
                    defaults.get("image_upscale_factor", 2.0),
                ),
                image_upscale_model=data.get(
                    "image_upscale_model",
                    defaults.get("image_upscale_model", "model_lite"),
                ),
            ),
            general=UIGeneralSettings(
                verbose=data.get("verbose", defaults["verbose"]),
                cleaning_only=data.get("cleaning_only", defaults["cleaning_only"]),
                upscaling_only=data.get(
                    "upscaling_only", defaults.get("upscaling_only", False)
                ),
                test_mode=data.get("test_mode", defaults.get("test_mode", False)),
                enable_web_search=data.get(
                    "enable_web_search", defaults.get("enable_web_search", False)
                ),
                enable_code_execution=data.get(
                    "enable_code_execution",
                    defaults.get("enable_code_execution", False),
                ),
                use_custom_sampling=data.get(
                    "use_custom_sampling",
                    defaults.get("use_custom_sampling", True),
                ),
                image_detail=data.get(
                    "image_detail",
                    defaults.get("image_detail", "auto"),
                ),
                media_resolution=data.get(
                    "media_resolution",
                    defaults.get("media_resolution", "auto"),
                ),
                media_resolution_bubbles=data.get(
                    "media_resolution_bubbles",
                    defaults.get("media_resolution_bubbles", "auto"),
                ),
                media_resolution_context=data.get(
                    "media_resolution_context",
                    defaults.get("media_resolution_context", "auto"),
                ),
                reasoning_effort=data.get(
                    "reasoning_effort", defaults.get("reasoning_effort")
                ),
                effort=data.get("effort", defaults.get("effort", "medium")),
                verbosity=data.get("verbosity", defaults.get("verbosity", "low")),
                auto_scale=data.get("auto_scale", defaults.get("auto_scale", True)),
                split_long_strips=data.get(
                    "split_long_strips", defaults.get("split_long_strips", True)
                ),
                overlap_llm_with_inpaint=bool(
                    data.get(
                        "overlap_llm_with_inpaint",
                        defaults.get("overlap_llm_with_inpaint", True),
                    )
                ),
            ),
            input_language=data.get("input_language", defaults["input_language"]),
            output_language=data.get("output_language", defaults["output_language"]),
            font_pack=data.get("font_pack"),
            batch_input_language=data.get(
                "batch_input_language", defaults["batch_input_language"]
            ),
            batch_output_language=data.get(
                "batch_output_language", defaults["batch_output_language"]
            ),
            batch_font_pack=data.get("batch_font_pack"),
            batch_special_instructions=data.get("batch_special_instructions") or None,
            batch_ero_doujinshi_mode=bool(
                data.get(
                    "batch_ero_doujinshi_mode",
                    defaults.get("batch_ero_doujinshi_mode", False),
                )
            ),
            batch_parallel_requests=int(data.get("batch_parallel_requests", 1)),
            batch_parallel_within_pages=bool(
                data.get("batch_parallel_within_pages", False)
            ),
            batch_overlap_llm_with_inpaint=bool(
                data.get("batch_overlap_llm_with_inpaint", True)
            ),
            batch_retry_failed_once=bool(data.get("batch_retry_failed_once", True)),
            batch_previous_context_image_count=int(
                data.get("batch_previous_context_image_count", 0)
            ),
            batch_previous_context_text_count=int(
                data.get("batch_previous_context_text_count", 3)
            ),
            batch_terminology_memory=bool(data.get("batch_terminology_memory", True)),
        )


def map_ui_to_backend_config(
    ui_state: UIConfigState,
    fonts_base_dir: Path,
    target_device: torch.device | None,
    is_batch: bool = False,
) -> MangaTranslatorConfig:
    """Maps the UIConfigState to the backend MangaTranslatorConfig."""

    yolo_path = ""
    font_pack_name = ui_state.batch_font_pack if is_batch else ui_state.font_pack
    font_dir_path = fonts_base_dir / font_pack_name if font_pack_name else ""
    input_lang = ui_state.batch_input_language if is_batch else ui_state.input_language
    output_lang = (
        ui_state.batch_output_language if is_batch else ui_state.output_language
    )

    detection_cfg = DetectionConfig(
        confidence=ui_state.detection.confidence,
        panel_confidence=ui_state.detection.panel_confidence,
    )
    detection_cfg.conjoined_confidence = ui_state.detection.conjoined_confidence
    detection_cfg.seg_model = ui_state.detection.seg_model
    detection_cfg.bubble_detector_model = ui_state.detection.bubble_detector_model
    detection_cfg.conjoined_detection = ui_state.detection.conjoined_detection
    detection_cfg.use_panel_sorting = ui_state.detection.use_panel_sorting
    detection_cfg.use_osb_text_verification = (
        ui_state.detection.use_osb_text_verification
    )

    cleaning_cfg = CleaningConfig(
        thresholding_value=ui_state.cleaning.thresholding_value,
        use_otsu_threshold=ui_state.cleaning.use_otsu_threshold,
        auto_threshold=ui_state.cleaning.auto_threshold,
        roi_shrink_px=ui_state.cleaning.roi_shrink_px,
        inpaint_colored_bubbles=ui_state.cleaning.inpaint_colored_bubbles,
        text_segmentation=ui_state.cleaning.text_segmentation,
    )

    translation_cfg = TranslationConfig(
        provider=ui_state.provider_settings.provider,
        google_api_key=ui_state.provider_settings.google_api_key or "",
        openai_api_key=ui_state.provider_settings.openai_api_key or "",
        anthropic_api_key=ui_state.provider_settings.anthropic_api_key or "",
        xai_api_key=ui_state.provider_settings.xai_api_key or "",
        meta_api_key=ui_state.provider_settings.meta_api_key or "",
        deepseek_api_key=ui_state.provider_settings.deepseek_api_key or "",
        zai_api_key=ui_state.provider_settings.zai_api_key or "",
        moonshot_api_key=ui_state.provider_settings.moonshot_api_key or "",
        mimo_api_key=ui_state.provider_settings.mimo_api_key or "",
        qwencloud_api_key=ui_state.provider_settings.qwencloud_api_key or "",
        opencode_api_key=ui_state.provider_settings.opencode_api_key or "",
        opencode_tier=ui_state.provider_settings.opencode_tier,
        openrouter_api_key=ui_state.provider_settings.openrouter_api_key or "",
        openai_compatible_url=ui_state.provider_settings.openai_compatible_url,
        openai_compatible_api_key=ui_state.provider_settings.openai_compatible_api_key,
        openai_compatible_streaming=ui_state.provider_settings.openai_compatible_streaming,
        cf_bypass_enabled=ui_state.provider_settings.cf_bypass_enabled,
        cf_bypass_mode=ui_state.provider_settings.cf_bypass_mode,
        cf_bypass_headless=ui_state.provider_settings.cf_bypass_headless,
        cf_bypass_timeout=ui_state.provider_settings.cf_bypass_timeout,
        cf_bypass_proxies=ui_state.provider_settings.cf_bypass_proxies,
        model_name=ui_state.llm_settings.model_name or "",
        temperature=ui_state.llm_settings.temperature,
        top_p=ui_state.llm_settings.top_p,
        top_k=ui_state.llm_settings.top_k,
        max_tokens=ui_state.llm_settings.max_tokens,
        input_language=input_lang,
        output_language=output_lang,
        reading_direction=ui_state.llm_settings.reading_direction,
        translation_mode=ui_state.llm_settings.translation_mode,
        ocr_method=ui_state.llm_settings.ocr_method,
        enable_web_search=ui_state.general.enable_web_search,
        enable_code_execution=ui_state.general.enable_code_execution,
        use_custom_sampling=ui_state.general.use_custom_sampling,
        image_detail=ui_state.general.image_detail,
        media_resolution=ui_state.general.media_resolution,
        media_resolution_bubbles=ui_state.general.media_resolution_bubbles,
        media_resolution_context=ui_state.general.media_resolution_context,
        send_full_page_context=ui_state.llm_settings.send_full_page_context,
        whiteout_conjoined_bubbles=ui_state.llm_settings.whiteout_conjoined_bubbles,
        upscale_method=ui_state.llm_settings.upscale_method,
        bubble_min_side_pixels=ui_state.llm_settings.bubble_min_side_pixels,
        context_image_max_side_pixels=ui_state.llm_settings.context_image_max_side_pixels,
        previous_context_image_count=(
            ui_state.batch_previous_context_image_count
            if (
                is_batch
                and ui_state.llm_settings.send_full_page_context
                and ui_state.llm_settings.ocr_method == "LLM"
            )
            else 0
        ),
        previous_context_text_count=(
            ui_state.batch_previous_context_text_count if is_batch else 0
        ),
        terminology_memory=is_batch and ui_state.batch_terminology_memory,
        terminology_memory_path=(
            # Windows "Copy as path" wraps the path in quotes
            (ui_state.batch_glossary_file.strip().strip('"') or None)
            if is_batch
            else None
        ),
        osb_min_side_pixels=ui_state.llm_settings.osb_min_side_pixels,
        special_instructions=ui_state.llm_settings.special_instructions,
        ero_doujinshi_mode=(
            ui_state.batch_ero_doujinshi_mode
            if is_batch
            else ui_state.llm_settings.ero_doujinshi_mode
        ),
        ocr_correction=ui_state.llm_settings.ocr_correction,
        force_cache_translations=ui_state.llm_settings.force_cache_translations,
        reasoning_effort=ui_state.general.reasoning_effort,
        effort=ui_state.general.effort,
        verbosity=ui_state.general.verbosity,
    )

    rendering_cfg = RenderingConfig(
        font_dir=str(font_dir_path),
        max_font_size=ui_state.rendering.max_font_size,
        min_font_size=ui_state.rendering.min_font_size,
        auto_font_size=ui_state.rendering.auto_font_size,
        line_spacing_mult=ui_state.rendering.line_spacing_mult,
        use_ligatures=ui_state.rendering.use_ligatures,
        hyphenate_before_scaling=ui_state.rendering.hyphenate_before_scaling,
        hyphenation_min_word_length=(ui_state.rendering.hyphenation_min_word_length),
        badness_exponent=ui_state.rendering.badness_exponent,
        padding_pixels=ui_state.rendering.padding_pixels,
        supersampling_factor=ui_state.rendering.supersampling_factor,
        detach_trailing_punctuation=ui_state.rendering.detach_trailing_punctuation,
        auto_vertical_text=ui_state.rendering.auto_vertical_text,
        vertical_line_spacing_mult=ui_state.rendering.vertical_line_spacing_mult,
        vertical_font_size_mult=ui_state.rendering.vertical_font_size_mult,
    )

    upscale_mode = ui_state.output.image_upscale_mode
    upscale_factor = ui_state.output.image_upscale_factor

    output_cfg = OutputConfig(
        output_format=ui_state.output.output_format,
        jpeg_quality=ui_state.output.jpeg_quality,
        png_compression=ui_state.output.png_compression,
        upscale_final_image=upscale_mode == "final",
        image_upscale_factor=upscale_factor,
        image_upscale_model=ui_state.output.image_upscale_model,
    )

    # Determine OSB font (use main font if not specified)
    osb_font_pack = (
        ui_state.outside_text.osb_font_dir
        if ui_state.outside_text.osb_font_dir
        else ui_state.font_pack
    )
    osb_font_path = fonts_base_dir / osb_font_pack if osb_font_pack else None

    outside_text_cfg = OutsideTextConfig(
        enabled=ui_state.outside_text.enabled,
        enable_page_number_filtering=ui_state.outside_text.enable_page_number_filtering,
        page_filter_margin_threshold=ui_state.outside_text.page_filter_margin_threshold,
        page_filter_min_area_ratio=ui_state.outside_text.page_filter_min_area_ratio,
        min_area_ignore_ratio=ui_state.outside_text.min_area_ignore_ratio,
        seed=ui_state.outside_text.seed,
        huggingface_token=ui_state.outside_text.huggingface_token,
        inpainting_method=ui_state.outside_text.inpainting_method,
        flux_backend=ui_state.outside_text.flux_backend,
        flux_low_vram=ui_state.outside_text.flux_low_vram,
        flux_sdcpp_cache_mode=ui_state.outside_text.flux_sdcpp_cache_mode,
        flux_sdcpp_diffusion_quant=ui_state.outside_text.flux_sdcpp_diffusion_quant,
        flux_sdcpp_text_encoder_quant=ui_state.outside_text.flux_sdcpp_text_encoder_quant,
        flux_num_inference_steps=ui_state.outside_text.flux_num_inference_steps,
        flux_luminance_correction=ui_state.outside_text.flux_luminance_correction,
        flux_upscale_small_crops=ui_state.outside_text.flux_upscale_small_crops,
        flux_group_regions=ui_state.outside_text.flux_group_regions,
        flux_preserve_art=ui_state.outside_text.flux_preserve_art,
        flux_residual_diff_threshold=ui_state.outside_text.flux_residual_diff_threshold,
        osb_confidence=ui_state.outside_text.osb_confidence,
        osb_text_free_only=ui_state.outside_text.osb_text_free_only,
        osb_recover_missed_text=ui_state.outside_text.osb_recover_missed_text,
        osb_font_dir=str(osb_font_path) if osb_font_path else None,
        osb_max_font_size=ui_state.outside_text.osb_max_font_size,
        osb_min_font_size=ui_state.outside_text.osb_min_font_size,
        osb_use_ligatures=ui_state.outside_text.osb_use_ligatures,
        osb_outline_ratio=ui_state.outside_text.osb_outline_ratio,
        osb_line_spacing=ui_state.outside_text.osb_line_spacing,
        osb_padding_pixels=ui_state.outside_text.osb_padding_pixels,
        osb_auto_vertical_text=ui_state.outside_text.osb_auto_vertical_text,
        osb_vertical_line_spacing_mult=ui_state.outside_text.osb_vertical_line_spacing_mult,
        osb_vertical_font_size_mult=ui_state.outside_text.osb_vertical_font_size_mult,
        bbox_expansion_percent_width=ui_state.outside_text.bbox_expansion_percent_width,
        bbox_expansion_percent_height=ui_state.outside_text.bbox_expansion_percent_height,
        osb_render_expansion_narrow_multiplier=ui_state.outside_text.osb_render_expansion_narrow_multiplier,
        osb_render_expansion_tiny_multiplier=ui_state.outside_text.osb_render_expansion_tiny_multiplier,
        osb_render_expansion_aspect_ratio_threshold=ui_state.outside_text.osb_render_expansion_aspect_ratio_threshold,
        osb_render_expansion_area_ratio_threshold=ui_state.outside_text.osb_render_expansion_area_ratio_threshold,
        text_box_proximity_ratio=ui_state.outside_text.text_box_proximity_ratio,
        osb_follow_tilt=ui_state.outside_text.osb_follow_tilt,
        osb_max_tilt_deg=ui_state.outside_text.osb_max_tilt_deg,
        osb_min_tilt_deg=ui_state.outside_text.osb_min_tilt_deg,
        osb_tilt_confidence_threshold=ui_state.outside_text.osb_tilt_confidence_threshold,
    )

    preprocessing_cfg = PreprocessingConfig(
        enabled=upscale_mode == "initial",
        factor=upscale_factor,
        auto_scale=ui_state.general.auto_scale,
        split_long_strips=ui_state.general.split_long_strips,
    )

    backend_config = MangaTranslatorConfig(
        yolo_model_path=str(yolo_path),
        verbose=ui_state.general.verbose,
        device=target_device,
        detection=detection_cfg,
        cleaning=cleaning_cfg,
        translation=translation_cfg,
        rendering=rendering_cfg,
        output=output_cfg,
        outside_text=outside_text_cfg,
        preprocessing=preprocessing_cfg,
        cleaning_only=ui_state.general.cleaning_only,
        upscaling_only=ui_state.general.upscaling_only,
        test_mode=ui_state.general.test_mode,
        parallel_requests=ui_state.batch_parallel_requests if is_batch else 1,
        batch_parallel_within_pages=(
            bool(ui_state.batch_parallel_within_pages) if is_batch else False
        ),
        overlap_llm_with_inpaint=bool(ui_state.general.overlap_llm_with_inpaint),
        retry_failed_once=(
            bool(ui_state.batch_retry_failed_once) if is_batch else False
        ),
    )

    return backend_config
