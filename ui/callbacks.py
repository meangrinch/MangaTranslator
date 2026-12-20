import copy
import html
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from PIL import Image

from core.config import PROVIDER_API_KEYS, MangaTranslatorConfig, env_api_key
from core.pipeline import natural_path_sort_key
from core.terminology import load_terms
from core.text.text_processing import text_layout_control_interactivity
from core.validation import (
    validate_mutually_exclusive_modes,
    validate_zip_file,
)
from utils import cancellation
from utils.archive import sanitize_output_dirname
from utils.exceptions import CancellationError, ValidationError
from utils.model_metadata import (
    FLUX_SDCPP_DIFFUSION_QUANTS,
    FLUX_SDCPP_TEXT_ENCODER_QUANTS,
    flux_sdcpp_diffusion_quants,
    flux_sdcpp_text_encoder_quants,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_quants,
    is_anthropic_model_family,
    is_deepseek_vision_model,
    is_mimo_multimodal_model,
    is_openai_model_family,
    is_opencode_multimodal_model,
    is_zai_vision_model,
)
from utils.path_list import (
    FAILED_DIRNAME,
    read_image_paths_from_txt,
    read_path_list_headers,
)

from . import logic, settings_manager, utils
from .ui_models import (
    UICleaningSettings,
    UIConfigState,
    UIDetectionSettings,
    UIGeneralSettings,
    UIOutputSettings,
    UIOutsideTextSettings,
    UIRenderingSettings,
    UITranslationLLMSettings,
    UITranslationProviderSettings,
    map_ui_to_backend_config,
)

ERROR_PREFIX = "❌ Error: "
SUCCESS_PREFIX = "✅ "


def _radio_choices(values):
    return [(value, value) for value in values]


def _clean_error_message(message: Any) -> str:
    """Normalize error text for display and avoid duplicate prefixes/quotes."""
    try:
        text = str(message).strip()
    except Exception:
        text = ""

    if (len(text) >= 2) and (
        (text[0] == text[-1] == "'") or (text[0] == text[-1] == '"')
    ):
        text = text[1:-1].strip()

    if text.startswith(ERROR_PREFIX):
        return text
    return f"{ERROR_PREFIX}{text}"


def _status_update(message: str) -> gr.update:
    """Create a gr.update() for the status textbox with calculated line count.

    Accounts for both explicit newlines and text wrapping (~120 chars per line).
    """
    line_count = 0
    for line in message.split("\n"):
        # Each segment takes at least 1 line, plus additional lines for wrapping
        line_count += max(1, (len(line) + 119) // 120)
    return gr.update(value=message, lines=line_count)


def _build_ui_state_from_args(args: tuple, is_batch: bool) -> UIConfigState:
    """Build UIConfigState from UI component arguments, handling single vs batch mode differences."""
    (
        confidence,
        conjoined_confidence,
        panel_confidence,
        seg_model_val,
        conjoined_detection_checkbox_val,
        use_panel_sorting_checkbox_val,
        thresholding_value,
        use_otsu_threshold,
        auto_threshold,
        inpaint_colored_bubbles,
        roi_shrink_px,
        provider_selector,
        google_api_key,
        openai_api_key,
        anthropic_api_key,
        xai_api_key,
        meta_api_key,
        deepseek_api_key,
        zai_api_key,
        moonshot_api_key,
        mimo_api_key,
        qwencloud_api_key,
        opencode_api_key,
        opencode_tier,
        openrouter_api_key,
        openai_compatible_url_input,
        openai_compatible_api_key_input,
        config_model_name,
        temperature,
        top_p,
        top_k,
        use_custom_sampling_val,
        max_tokens,
        config_translation_mode,
        ocr_method_val,
        ocr_correction_val,
        force_cache_translations_val,
        input_language,
        output_language,
        reading_direction,
        font_dropdown,
        max_font_size,
        min_font_size,
        auto_font_size,
        auto_font_size_scale,
        line_spacing_mult,
        use_ligatures,
        output_format,
        jpeg_quality,
        png_compression,
        verbose,
        cleaning_only_toggle,
        upscaling_only_val,
        test_mode_toggle,
        enable_web_search_val,
        enable_code_execution_val,
        image_detail_val,
        media_resolution_val,
        media_resolution_bubbles_val,
        media_resolution_context_val,
        reasoning_effort_val,
        effort_val,
        verbosity_val,
        service_tier_val,
        send_full_page_context_val,
        whiteout_conjoined_bubbles_val,
        upscale_method_val,
        bubble_min_side_pixels_val,
        context_image_max_side_pixels_val,
        osb_min_side_pixels_val,
        hyphenate_before_scaling_val,
        detach_trailing_punctuation_val,
        auto_vertical_text_val,
        vertical_line_spacing_mult_val,
        vertical_font_size_mult_val,
        hyphenation_min_word_length_val,
        badness_exponent_val,
        padding_pixels_val,
        supersampling_factor_val,
        outside_text_enabled_val,
        outside_text_seed_val,
        outside_text_inpainting_method_val,
        outside_text_api_provider_val,
        outside_text_api_model_val,
        outside_text_flux_backend_val,
        outside_text_flux_low_vram_val,
        outside_text_flux_sdnq_quant_val,
        outside_text_flux_sdcpp_cache_mode_val,
        outside_text_flux_sdcpp_diffusion_quant_val,
        outside_text_flux_sdcpp_text_encoder_quant_val,
        outside_text_flux_num_inference_steps_val,
        outside_text_flux_luminance_correction_val,
        outside_text_flux_upscale_small_crops_val,
        outside_text_flux_group_regions_val,
        outside_text_flux_preserve_art_val,
        outside_text_flux_residual_diff_threshold_val,
        outside_text_sfx_confidence_val,
        outside_text_narration_confidence_val,
        outside_text_osb_text_free_only_val,
        text_segmentation_val,
        outside_text_osb_recover_missed_text_val,
        outside_text_min_area_ignore_ratio_percent_val,
        outside_text_enable_false_positive_filtering_val,
        outside_text_huggingface_token_val,
        outside_text_sfx_font_pack_val,
        outside_text_narration_font_pack_val,
        outside_text_osb_max_font_size_val,
        outside_text_osb_min_font_size_val,
        outside_text_osb_use_ligatures_val,
        outside_text_osb_outline_ratio_val,
        outside_text_osb_line_spacing_val,
        outside_text_osb_padding_pixels_val,
        outside_text_osb_auto_vertical_text_val,
        outside_text_osb_vertical_line_spacing_mult_val,
        outside_text_osb_vertical_font_size_mult_val,
        outside_text_bbox_expansion_percent_width_val,
        outside_text_bbox_expansion_percent_height_val,
        outside_text_osb_render_expansion_narrow_multiplier_val,
        outside_text_osb_render_expansion_aspect_ratio_threshold_val,
        outside_text_osb_render_expansion_tiny_multiplier_val,
        outside_text_osb_render_expansion_area_threshold_percent_val,
        outside_text_text_box_proximity_ratio_val,
        outside_text_osb_follow_tilt_val,
        image_upscale_mode_val,
        image_upscale_factor_val,
        image_upscale_model_val,
        auto_scale_val,
        split_long_strips_val,
        batch_input_language,
        batch_output_language,
        batch_reading_direction,
        batch_font_dropdown,
        special_instructions_val,
        batch_special_instructions_val,
        ero_doujinshi_mode_val,
        batch_ero_doujinshi_mode_val,
        batch_parallel_requests_val,
        batch_parallel_within_pages_val,
        overlap_llm_with_inpaint_val,
        batch_overlap_llm_with_inpaint_val,
        batch_retry_failed_once_val,
        batch_previous_context_image_count_val,
        batch_previous_context_text_count_val,
        batch_continue_context_across_queue_val,
        batch_terminology_memory_val,
        batch_glossary_file_val,
    ) = args

    final_input_language = batch_input_language if is_batch else input_language
    final_output_language = batch_output_language if is_batch else output_language
    final_reading_direction = batch_reading_direction if is_batch else reading_direction
    final_font_pack = batch_font_dropdown if is_batch else font_dropdown
    final_special_instructions = (
        batch_special_instructions_val if is_batch else special_instructions_val
    )
    final_overlap_llm_with_inpaint = (
        batch_overlap_llm_with_inpaint_val if is_batch else overlap_llm_with_inpaint_val
    )
    final_ero_doujinshi_mode = (
        batch_ero_doujinshi_mode_val if is_batch else ero_doujinshi_mode_val
    )

    return UIConfigState(
        detection=UIDetectionSettings(
            confidence=confidence,
            conjoined_confidence=conjoined_confidence,
            panel_confidence=panel_confidence,
            seg_model=seg_model_val,
            conjoined_detection=conjoined_detection_checkbox_val,
            use_panel_sorting=use_panel_sorting_checkbox_val,
        ),
        cleaning=UICleaningSettings(
            thresholding_value=thresholding_value,
            use_otsu_threshold=use_otsu_threshold,
            scale_threshold_to_background=auto_threshold,
            roi_shrink_px=int(roi_shrink_px),
            inpaint_colored_bubbles=inpaint_colored_bubbles,
            text_segmentation=bool(text_segmentation_val),
        ),
        outside_text=UIOutsideTextSettings(
            enabled=outside_text_enabled_val,
            seed=int(outside_text_seed_val),
            inpainting_method=outside_text_inpainting_method_val,
            api_provider=outside_text_api_provider_val or "Google",
            api_model=(outside_text_api_model_val or "").strip(),
            inpainting_backend=outside_text_flux_backend_val,
            sdnq_low_vram=outside_text_flux_low_vram_val,
            sdnq_quant=outside_text_flux_sdnq_quant_val,
            sdcpp_cache_mode=outside_text_flux_sdcpp_cache_mode_val,
            sdcpp_diffusion_quant=outside_text_flux_sdcpp_diffusion_quant_val,
            sdcpp_text_encoder_quant=outside_text_flux_sdcpp_text_encoder_quant_val,
            inpainting_steps=int(outside_text_flux_num_inference_steps_val),
            luminance_correction=outside_text_flux_luminance_correction_val,
            upscale_small_crops=outside_text_flux_upscale_small_crops_val,
            group_inpainting_regions=outside_text_flux_group_regions_val,
            preserve_art=outside_text_flux_preserve_art_val,
            kontext_residual_diff_threshold=float(
                outside_text_flux_residual_diff_threshold_val
            ),
            sfx_confidence=float(outside_text_sfx_confidence_val),
            narration_confidence=float(outside_text_narration_confidence_val),
            caption_boxes_only=bool(outside_text_osb_text_free_only_val),
            recover_missed_text=bool(outside_text_osb_recover_missed_text_val),
            min_area_ignore_ratio=float(outside_text_min_area_ignore_ratio_percent_val)
            / 100.0,
            enable_false_positive_filtering=outside_text_enable_false_positive_filtering_val,
            sfx_font_dir=outside_text_sfx_font_pack_val,
            narration_font_dir=outside_text_narration_font_pack_val,
            max_font_size=int(outside_text_osb_max_font_size_val),
            min_font_size=int(outside_text_osb_min_font_size_val),
            use_ligatures=outside_text_osb_use_ligatures_val,
            outline_ratio=float(outside_text_osb_outline_ratio_val),
            line_spacing_mult=float(outside_text_osb_line_spacing_val),
            padding_pixels=float(outside_text_osb_padding_pixels_val),
            auto_vertical_text=outside_text_osb_auto_vertical_text_val,
            vertical_line_spacing_mult=float(
                outside_text_osb_vertical_line_spacing_mult_val
            ),
            vertical_font_size_mult=float(outside_text_osb_vertical_font_size_mult_val),
            bbox_expansion_percent_width=float(
                outside_text_bbox_expansion_percent_width_val
            ),
            bbox_expansion_percent_height=float(
                outside_text_bbox_expansion_percent_height_val
            ),
            render_expansion_narrow_multiplier=float(
                outside_text_osb_render_expansion_narrow_multiplier_val
            ),
            render_expansion_tiny_multiplier=float(
                outside_text_osb_render_expansion_tiny_multiplier_val
            ),
            render_expansion_aspect_ratio_threshold=float(
                outside_text_osb_render_expansion_aspect_ratio_threshold_val
            ),
            render_expansion_area_ratio_threshold=float(
                outside_text_osb_render_expansion_area_threshold_percent_val
            )
            / 100.0,
            text_box_proximity_ratio=float(outside_text_text_box_proximity_ratio_val),
            follow_tilt=bool(outside_text_osb_follow_tilt_val),
        ),
        provider_settings=UITranslationProviderSettings(
            provider=provider_selector,
            google_api_key=google_api_key,
            openai_api_key=openai_api_key,
            anthropic_api_key=anthropic_api_key,
            spacexai_api_key=xai_api_key,
            meta_api_key=meta_api_key,
            deepseek_api_key=deepseek_api_key,
            zai_api_key=zai_api_key,
            moonshot_api_key=moonshot_api_key,
            mimo_api_key=mimo_api_key,
            qwencloud_api_key=qwencloud_api_key,
            opencode_api_key=opencode_api_key,
            opencode_tier=("go" if "go" in str(opencode_tier).lower() else "zen"),
            openrouter_api_key=openrouter_api_key,
            openai_compatible_url=openai_compatible_url_input,
            openai_compatible_api_key=openai_compatible_api_key_input,
        ),
        llm_settings=UITranslationLLMSettings(
            model_name=config_model_name,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            reading_direction=final_reading_direction,
            translation_mode=config_translation_mode,
            ocr_method=ocr_method_val,
            send_full_page_context=send_full_page_context_val,
            whiteout_conjoined_bubbles=whiteout_conjoined_bubbles_val,
            resize_method=upscale_method_val,
            bubble_min_side_pixels=bubble_min_side_pixels_val,
            context_image_max_side_pixels=context_image_max_side_pixels_val,
            osb_min_side_pixels=osb_min_side_pixels_val,
            special_instructions=final_special_instructions,
            ero_doujinshi_mode=bool(final_ero_doujinshi_mode),
            ocr_correction=bool(ocr_correction_val),
            force_cache_translations=bool(force_cache_translations_val),
        ),
        rendering=UIRenderingSettings(
            max_font_size=max_font_size,
            min_font_size=min_font_size,
            auto_font_size=bool(auto_font_size),
            auto_font_size_scale=float(auto_font_size_scale),
            line_spacing_mult=line_spacing_mult,
            use_ligatures=use_ligatures,
            hyphenate_before_scaling=hyphenate_before_scaling_val,
            detach_trailing_punctuation=detach_trailing_punctuation_val,
            auto_vertical_text=auto_vertical_text_val,
            vertical_line_spacing_mult=float(vertical_line_spacing_mult_val),
            vertical_font_size_mult=float(vertical_font_size_mult_val),
            hyphenation_min_word_length=hyphenation_min_word_length_val,
            badness_exponent=badness_exponent_val,
            padding_pixels=padding_pixels_val,
            supersampling_factor=int(supersampling_factor_val),
        ),
        output=UIOutputSettings(
            output_format=output_format,
            jpeg_quality=jpeg_quality,
            png_compression=png_compression,
            image_upscale_mode=image_upscale_mode_val,
            image_upscale_factor=image_upscale_factor_val,
            image_upscale_model=image_upscale_model_val,
            split_long_strips=split_long_strips_val,
        ),
        general=UIGeneralSettings(
            huggingface_token=outside_text_huggingface_token_val,
            verbose=verbose,
            cleaning_only=cleaning_only_toggle,
            upscaling_only=upscaling_only_val,
            test_mode=test_mode_toggle,
            enable_web_search=enable_web_search_val,
            enable_code_execution=enable_code_execution_val,
            use_custom_sampling=use_custom_sampling_val,
            image_detail=image_detail_val,
            media_resolution=media_resolution_val,
            media_resolution_bubbles=media_resolution_bubbles_val,
            media_resolution_context=media_resolution_context_val,
            reasoning_effort=reasoning_effort_val,
            effort=effort_val,
            verbosity=verbosity_val,
            service_tier=service_tier_val,
            auto_scale=auto_scale_val,
            overlap_llm_with_inpaint=bool(final_overlap_llm_with_inpaint),
        ),
        input_language=final_input_language,
        output_language=final_output_language,
        font_pack=final_font_pack,
        batch_input_language=batch_input_language,
        batch_output_language=batch_output_language,
        batch_reading_direction=batch_reading_direction,
        batch_font_pack=batch_font_dropdown,
        batch_ero_doujinshi_mode=bool(batch_ero_doujinshi_mode_val),
        batch_parallel_requests=int(batch_parallel_requests_val),
        batch_parallel_within_pages=bool(batch_parallel_within_pages_val),
        batch_retry_failed_once=bool(batch_retry_failed_once_val),
        batch_previous_context_image_count=int(batch_previous_context_image_count_val),
        batch_previous_context_text_count=int(batch_previous_context_text_count_val),
        batch_continue_context_across_queue=bool(
            batch_continue_context_across_queue_val
        ),
        batch_terminology_memory=bool(batch_terminology_memory_val),
        batch_glossary_file=str(batch_glossary_file_val or "").strip(),
    )


def _validate_ui_state(ui_state: UIConfigState) -> None:
    """Validate UI state including modes and API keys. Raises gr.Error on validation failure."""
    try:
        validate_mutually_exclusive_modes(
            ui_state.general.cleaning_only,
            ui_state.general.upscaling_only,
            ui_state.general.test_mode,
        )
    except ValidationError as e:
        raise gr.Error(f"{ERROR_PREFIX}{e!s}") from e

    if (
        not ui_state.general.cleaning_only
        and not ui_state.general.upscaling_only
        and not ui_state.general.test_mode
    ):
        api_key_to_validate = ""
        provider_selector = ui_state.provider_settings.provider
        if provider_selector == "Google":
            api_key_to_validate = ui_state.provider_settings.google_api_key
        elif provider_selector == "OpenAI":
            api_key_to_validate = ui_state.provider_settings.openai_api_key
        elif provider_selector == "Anthropic":
            api_key_to_validate = ui_state.provider_settings.anthropic_api_key
        elif provider_selector == "SpaceXAI":
            api_key_to_validate = ui_state.provider_settings.spacexai_api_key
        elif provider_selector == "Meta Model":
            api_key_to_validate = ui_state.provider_settings.meta_api_key
        elif provider_selector == "DeepSeek":
            api_key_to_validate = ui_state.provider_settings.deepseek_api_key
        elif provider_selector == "Z.ai":
            api_key_to_validate = ui_state.provider_settings.zai_api_key
        elif provider_selector == "Moonshot AI":
            api_key_to_validate = ui_state.provider_settings.moonshot_api_key
        elif provider_selector == "Xiaomi MiMo":
            api_key_to_validate = ui_state.provider_settings.mimo_api_key
        elif provider_selector == "QwenCloud":
            api_key_to_validate = ui_state.provider_settings.qwencloud_api_key
        elif provider_selector == "OpenCode":
            api_key_to_validate = ui_state.provider_settings.opencode_api_key
        elif provider_selector == "OpenRouter":
            api_key_to_validate = ui_state.provider_settings.openrouter_api_key
        elif provider_selector == "OpenAI-Compatible":
            api_key_to_validate = ui_state.provider_settings.openai_compatible_api_key

        api_valid, api_msg = utils.validate_api_key(
            api_key_to_validate, provider_selector
        )
        if not api_valid and not (
            provider_selector == "OpenAI-Compatible" and not api_key_to_validate
        ):
            raise gr.Error(f"{ERROR_PREFIX}{api_msg}")

    if (
        ui_state.provider_settings.provider == "OpenAI-Compatible"
        and not ui_state.general.cleaning_only
        and not ui_state.general.upscaling_only
        and not ui_state.general.test_mode
    ):
        if not ui_state.provider_settings.openai_compatible_url:
            raise gr.Error(f"{ERROR_PREFIX}OpenAI-Compatible URL is required.")
        if not ui_state.provider_settings.openai_compatible_url.startswith(
            ("http://", "https://")
        ):
            raise gr.Error(
                f"{ERROR_PREFIX}Invalid OpenAI-Compatible URL format. Must start with http:// or https://",
            )

    if (
        ui_state.outside_text.enabled
        and ui_state.outside_text.inpainting_method == "api"
        and not ui_state.general.upscaling_only
    ):
        osb_provider = ui_state.outside_text.api_provider
        osb_model = (ui_state.outside_text.api_model or "").strip()
        if not osb_model:
            raise gr.Error(
                f"{ERROR_PREFIX}API Model is required when using {osb_provider} for API inpainting."
            )
        key_entry = PROVIDER_API_KEYS.get(osb_provider)
        osb_api_key = ""
        if key_entry:
            osb_api_key = getattr(ui_state.provider_settings, key_entry[0], "") or ""
            if not osb_api_key:
                osb_api_key = env_api_key(osb_provider)
        api_valid, api_msg = utils.validate_api_key(osb_api_key, osb_provider)
        if not api_valid:
            raise gr.Error(f"{ERROR_PREFIX}OSB API ({osb_provider}): {api_msg}")

    if ui_state.outside_text.enabled or ui_state.detection.seg_model == "sam3":
        hf_valid, hf_msg = utils.validate_huggingface_token(
            ui_state.general.huggingface_token
        )
        if not hf_valid:
            raise gr.Error(f"{ERROR_PREFIX}{hf_msg}")


def _format_single_success_message(
    result_image: Image.Image,
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
    saved_paths: list[Path],
    processing_time: float,
) -> str:
    """Formats the success message for single image translation."""
    width, height = result_image.size
    provider = backend_config.translation.provider
    model_name = backend_config.translation.model_name
    thinking_status_str = utils.format_thinking_status(
        provider,
        model_name,
        backend_config.translation.reasoning_effort,
    )
    temp_val = backend_config.translation.temperature
    top_p_val = backend_config.translation.top_p
    top_k_val = backend_config.translation.top_k

    llm_params_str = f"• LLM Params: Temp={temp_val:.2f}, Top-P={top_p_val:.2f}"
    param_notes = ""
    if provider == "Google":
        llm_params_str += f", Top-K={top_k_val}"
    elif provider == "Anthropic":
        llm_params_str += f", Top-K={top_k_val}"
        param_notes = " (Temp clamped <= 1.0)"
    elif provider == "OpenAI":
        param_notes = " (Top-K N/A)"
    elif provider == "OpenRouter":
        if is_openai_model_family(model_name) or is_anthropic_model_family(model_name):
            param_notes = " (Temp clamped <= 1.0, Top-K N/A)"
        else:
            llm_params_str += f", Top-K={top_k_val}"
    elif provider == "OpenAI-Compatible":
        llm_params_str += f", Top-K={top_k_val}"
    llm_params_str += param_notes

    if backend_config.cleaning_only:
        processing_mode_str = "Cleaning Only"
    elif backend_config.upscaling_only:
        processing_mode_str = "Upscaling Only"
    else:
        processing_mode_str = "Translation"

    if backend_config.test_mode:
        model_display = "<Test Mode>"
    elif backend_config.cleaning_only:
        model_display = "<Cleaning-only Mode>"
    elif backend_config.upscaling_only:
        model_display = "<Upscaling-only Mode>"
    else:
        model_display = f"{model_name}{thinking_status_str}"

    msg_parts = [
        f"{SUCCESS_PREFIX}{processing_mode_str} completed!\n",
        f"• Image Size: {width}x{height} pixels\n",
    ]

    if (
        getattr(backend_config, "preprocessing", None)
        and backend_config.preprocessing.upscale_initial_image
    ):
        msg_parts.append(
            f"• Initial Image Upscaling: {backend_config.preprocessing.upscale_factor}x\n"
        )

    msg_parts.append(
        f"• Outside Text Detection: {'Enabled' if backend_config.outside_text.enabled else 'Disabled'}\n"
    )

    if backend_config.outside_text.enabled:
        method_display = backend_config.outside_text.inpainting_method
        if method_display == "api":
            api_model = backend_config.outside_text.api_model
            method_display = (
                f"API ({backend_config.outside_text.api_provider} / {api_model})"
            )
        msg_parts.append(f"• Inpainting Method: {method_display}\n")
        if (
            not backend_config.outside_text.caption_boxes_only
            and backend_config.outside_text.sfx_font_dir
        ):
            sfx_font_pack_name = Path(backend_config.outside_text.sfx_font_dir).name
            msg_parts.append(f"• SFX Font Pack: {sfx_font_pack_name}\n")
        if backend_config.outside_text.narration_font_dir:
            narration_font_pack_name = Path(
                backend_config.outside_text.narration_font_dir
            ).name
            msg_parts.append(f"• Narration Font Pack: {narration_font_pack_name}\n")

    msg_parts.extend(
        [
            f"• Provider: {provider}\n",
            f"• Model: {model_display}\n",
            f"• Source Language: {backend_config.translation.input_language}\n",
            f"• Target Language: {backend_config.translation.output_language}\n",
            f"• Reading Direction: {backend_config.translation.reading_direction.upper()}\n",
            f"• Translation Mode: {backend_config.translation.translation_mode}\n",
        ]
    )

    if (
        not backend_config.cleaning_only
        and not backend_config.upscaling_only
        and backend_config.translation.translation_mode == "two-step"
    ):
        msg_parts.append(
            f"• OCR Correction: {'On' if backend_config.translation.ocr_correction else 'Off'}\n"
        )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.append(
            f"• Force Cache Translations: {'On' if backend_config.translation.force_cache_translations else 'Off'}\n"
        )
        msg_parts.append(
            f"• Full-Page Context: {'On' if backend_config.translation.send_full_page_context else 'Off'}\n"
        )
        previous_context_count = backend_config.translation.previous_context_image_count
        if previous_context_count:
            msg_parts.append(f"• Previous Context Images: {previous_context_count}\n")

    msg_parts.append(
        f"• Resize Method: {backend_config.translation.resize_method.title()}\n"
    )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        msg_parts.append(f"{llm_params_str}\n")

    msg_parts.append(f"• Font Pack: {font_dir_path.name}\n")

    if backend_config.output.upscale_final_image:
        msg_parts.append(
            f"• Final Image Upscaling: {backend_config.output.image_upscale_factor}x\n"
        )

    if backend_config.output.output_format == "png":
        msg_parts.append("• Output Format: png\n")
        msg_parts.append(
            f"• PNG Compression: {backend_config.output.png_compression}\n"
        )
    elif backend_config.output.output_format == "jpeg":
        msg_parts.append("• Output Format: jpeg\n")
        msg_parts.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
    else:
        try:
            ext = saved_paths[0].suffix.lower() if saved_paths else ""
        except Exception:
            ext = ""
        if ext in {".jpg", ".jpeg"}:
            msg_parts.append("• Output Format: auto → jpeg\n")
            msg_parts.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
        elif ext == ".png":
            msg_parts.append("• Output Format: auto → png\n")
            msg_parts.append(
                f"• PNG Compression: {backend_config.output.png_compression}\n"
            )
        elif ext == ".webp":
            msg_parts.append("• Output Format: auto → webp\n")
        else:
            msg_parts.append("• Output Format: auto\n")

    if len(saved_paths) > 1:
        saved_summary = (
            f"{saved_paths[0]} ... {saved_paths[-1]} ({len(saved_paths)} sections)"
        )
    else:
        saved_summary = str(saved_paths[0]) if saved_paths else ""

    msg_parts.extend(
        [
            f"\n• Processing Time: {processing_time:.2f} seconds\n",
            f"• Saved to: {saved_summary}",
        ]
    )
    return "".join(msg_parts)


def _format_batch_settings_lines(
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
    output_paths: list[Path] | None = None,
) -> list[str]:
    """Formats the shared settings lines used by single-batch and queue summaries."""
    provider = backend_config.translation.provider
    model_name = backend_config.translation.model_name
    thinking_status_str = utils.format_thinking_status(
        provider,
        model_name,
        backend_config.translation.reasoning_effort,
    )
    temp_val = backend_config.translation.temperature
    top_p_val = backend_config.translation.top_p
    top_k_val = backend_config.translation.top_k

    llm_params_str = f"• LLM Params: Temp={temp_val:.2f}, Top-P={top_p_val:.2f}"
    param_notes = ""
    if provider == "Google":
        llm_params_str += f", Top-K={top_k_val}"
    elif provider == "Anthropic":
        llm_params_str += f", Top-K={top_k_val}"
        param_notes = " (Temp clamped <= 1.0)"
    elif provider == "OpenAI":
        param_notes = " (Top-K N/A)"
    elif provider == "OpenRouter":
        if is_openai_model_family(model_name) or is_anthropic_model_family(model_name):
            param_notes = " (Temp clamped <= 1.0, Top-K N/A)"
        else:
            llm_params_str += f", Top-K={top_k_val}"
    elif provider == "OpenAI-Compatible":
        param_notes = " (Top-K N/A)"
    llm_params_str += param_notes

    if backend_config.test_mode:
        model_display = "<Test Mode>"
    elif backend_config.cleaning_only:
        model_display = "<Cleaning-only Mode>"
    elif backend_config.upscaling_only:
        model_display = "<Upscaling-only Mode>"
    else:
        model_display = f"{model_name}{thinking_status_str}"

    lines: list[str] = []

    if (
        getattr(backend_config, "preprocessing", None)
        and backend_config.preprocessing.upscale_initial_image
    ):
        lines.append(
            f"• Initial Image Upscaling: {backend_config.preprocessing.upscale_factor}x\n"
        )

    lines.append(
        f"• Outside Text Detection: {'Enabled' if backend_config.outside_text.enabled else 'Disabled'}\n"
    )

    if backend_config.outside_text.enabled:
        method_display = backend_config.outside_text.inpainting_method
        if method_display == "api":
            api_model = backend_config.outside_text.api_model
            method_display = (
                f"API ({backend_config.outside_text.api_provider} / {api_model})"
            )
        lines.append(f"• Inpainting Method: {method_display}\n")
        if (
            not backend_config.outside_text.caption_boxes_only
            and backend_config.outside_text.sfx_font_dir
        ):
            sfx_font_pack_name = Path(backend_config.outside_text.sfx_font_dir).name
            lines.append(f"• SFX Font Pack: {sfx_font_pack_name}\n")
        if backend_config.outside_text.narration_font_dir:
            narration_font_pack_name = Path(
                backend_config.outside_text.narration_font_dir
            ).name
            lines.append(f"• Narration Font Pack: {narration_font_pack_name}\n")

    lines.extend(
        [
            f"• Provider: {provider}\n",
            f"• Model: {model_display}\n",
            f"• Source Language: {backend_config.translation.input_language}\n",
            f"• Target Language: {backend_config.translation.output_language}\n",
            f"• Reading Direction: {backend_config.translation.reading_direction.upper()}\n",
            f"• Translation Mode: {backend_config.translation.translation_mode}\n",
        ]
    )

    if (
        not backend_config.cleaning_only
        and not backend_config.upscaling_only
        and backend_config.translation.translation_mode == "two-step"
    ):
        lines.append(
            f"• OCR Correction: {'On' if backend_config.translation.ocr_correction else 'Off'}\n"
        )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        lines.append(
            f"• Force Cache Translations: {'On' if backend_config.translation.force_cache_translations else 'Off'}\n"
        )
        lines.append(
            f"• Full-Page Context: {'On' if backend_config.translation.send_full_page_context else 'Off'}\n"
        )
        previous_context_count = backend_config.translation.previous_context_image_count
        if previous_context_count:
            lines.append(f"• Previous Context Images: {previous_context_count}\n")

    lines.append(
        f"• Resize Method: {backend_config.translation.resize_method.title()}\n"
    )

    if not backend_config.cleaning_only and not backend_config.upscaling_only:
        lines.append(f"{llm_params_str}\n")

    lines.append(f"• Font Pack: {font_dir_path.name}\n")

    if backend_config.output.upscale_final_image:
        lines.append(
            f"• Final Image Upscaling: {backend_config.output.image_upscale_factor}x\n"
        )

    if backend_config.output.output_format == "png":
        lines.append("• Output Format: png\n")
        lines.append(f"• PNG Compression: {backend_config.output.png_compression}\n")
    elif backend_config.output.output_format == "jpeg":
        lines.append("• Output Format: jpeg\n")
        lines.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
    else:
        lines.append("• Output Format: auto\n")
        try:
            exts: set[str] = set()
            for out_dir in output_paths or []:
                out_dir = Path(out_dir)
                if out_dir.exists() and out_dir.is_dir():
                    for p in out_dir.rglob("*.*"):
                        if (
                            p.is_file()
                            and p.relative_to(out_dir).parts[0] != FAILED_DIRNAME
                            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                        ):
                            exts.add(p.suffix.lower())
            only_jpeg = exts and all(e in {".jpg", ".jpeg"} for e in exts)
            only_png = exts == {".png"}
            if only_png:
                lines.append(
                    f"• PNG Compression: {backend_config.output.png_compression}\n"
                )
            elif only_jpeg:
                lines.append(f"• JPEG Quality: {backend_config.output.jpeg_quality}\n")
        except Exception:
            pass

    return lines


def _format_batch_success_message(
    results: dict[str, Any],
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
) -> str:
    """Formats the success message for batch processing."""
    success_count = results["success_count"]
    error_count = results["error_count"]
    total_images = success_count + error_count
    processing_time = results["processing_time"]
    output_path = results["output_path"]
    seconds_per_image = processing_time / success_count if success_count > 0 else 0

    failure_details = ""
    if error_count > 0:
        failed_pages = results.get("errors", {})
        failure_parts = [f"• Warning: {error_count} image(s) failed to process.\n"]
        if failed_pages:
            failure_parts.append("\nFailed pages:\n")
            failure_parts.extend(
                f"• {filename}: {error_msg}\n"
                for filename, error_msg in failed_pages.items()
            )
        failure_details = "".join(failure_parts)

    if backend_config.cleaning_only:
        processing_mode_str = "Cleaning Only"
    elif backend_config.upscaling_only:
        processing_mode_str = "Upscaling Only"
    else:
        processing_mode_str = "Translation"

    msg_parts = [
        f"{SUCCESS_PREFIX}Batch {processing_mode_str.lower()} completed!\n",
        *_format_batch_settings_lines(
            backend_config, font_dir_path, output_paths=[Path(output_path)]
        ),
    ]

    msg_parts.append(f"\n• Successful Translations: {success_count}/{total_images}\n")
    msg_parts.append(failure_details)
    retry_attempted = results.get("retry_attempted_count")
    if retry_attempted:
        retry_ok = results.get("retry_success_count", 0)
        retry_fail = results.get("retry_failed_count", 0)
        msg_parts.append(
            f"• Retry pass: {retry_ok} recovered, {retry_fail} still failed "
            f"(of {retry_attempted} attempted)\n"
        )
    failed_paths_file = results.get("failed_paths_file")
    if failed_paths_file:
        msg_parts.append(f"• Failed paths list: {failed_paths_file}\n")

    msg_parts.extend(
        [
            f"\n• Total Processing Time: {processing_time:.2f} seconds ({seconds_per_image:.2f} seconds/image)\n",
            f"• Saved to: {output_path}",
        ]
    )
    glossary_path = results.get("glossary_path")
    if glossary_path:
        has_terms = bool(load_terms(glossary_path))
        msg_parts.append(
            f"\n• Glossary: {glossary_path}{'' if has_terms else ' (no terms found)'}"
        )
    return "".join(msg_parts)


def handle_translate_click(
    *args: Any,
    models_dir: Path,
    fonts_base_dir: Path,
    target_device: torch.device | None,
) -> tuple[Any, Any, Any]:
    """Callback for the 'Translate' button click. Uses dataclasses for config."""
    input_image_path = args[0]
    start_time = time.time()
    cancellation_manager = cancellation.CancellationManager()
    cancellation.activate(cancellation_manager)
    empty_output = (
        gr.update(value=None, visible=True),
        gr.update(value=None, visible=False),
    )
    try:
        img_valid, img_msg = utils.validate_image(input_image_path)
        if not img_valid:
            raise gr.Error(f"{ERROR_PREFIX}{img_msg}")

        ui_state = _build_ui_state_from_args(args[1:], is_batch=False)

        _validate_ui_state(ui_state)

        backend_config = map_ui_to_backend_config(
            ui_state=ui_state,
            fonts_base_dir=fonts_base_dir,
            target_device=target_device,
            is_batch=False,
        )
        selected_font_pack_name = ui_state.font_pack

        result_image, saved_paths = logic.translate_manga_logic(
            image=input_image_path,
            config=backend_config,
            selected_font_pack_name=selected_font_pack_name,
            models_dir=models_dir,
            fonts_base_dir=fonts_base_dir,
            cancellation_manager=cancellation_manager,
        )

        # Re-get font path for success message (logic already validated it)
        font_dir_path = (
            fonts_base_dir / selected_font_pack_name
            if selected_font_pack_name
            else Path(".")
        )

        processing_time = time.time() - start_time
        status_msg = _format_single_success_message(
            result_image,
            backend_config,
            font_dir_path,
            saved_paths,
            processing_time,
        )

        if len(saved_paths) > 1:
            return (
                gr.update(value=None, visible=False),
                gr.update(value=[str(p) for p in saved_paths], visible=True),
                _status_update(status_msg),
            )
        return (
            gr.update(value=result_image.copy(), visible=True),
            gr.update(value=None, visible=False),
            _status_update(status_msg),
        )

    except gr.Error as e:
        cleaned = _clean_error_message(e)
        gr.Warning(cleaned)
        return (*empty_output, _status_update(cleaned))
    except CancellationError:
        return (*empty_output, _status_update("Translation cancelled by user."))
    except (ValidationError, FileNotFoundError, ValueError, logic.LogicError) as e:
        cleaned = _clean_error_message(e)
        gr.Warning(cleaned)
        return (*empty_output, _status_update(cleaned))
    except Exception as e:
        import traceback

        traceback.print_exc()
        cleaned = _clean_error_message(f"An unexpected error occurred: {e!s}")
        gr.Warning(cleaned)
        return (*empty_output, _status_update(cleaned))


def _normalize_zip_inputs(input_zip: Any) -> list[str]:
    if not input_zip:
        return []
    if isinstance(input_zip, (str, Path)):
        return [str(input_zip)]
    if isinstance(input_zip, list):
        return [str(p) for p in input_zip if p]
    raise ValidationError("Invalid archive input format.")


def _format_queue_status_badge(item: dict[str, Any]) -> str:
    state = item.get("state", "pending")
    status_text = html.escape(str(item.get("status", "Pending")))
    variant = state
    if state == "done" and "failed" in status_text.lower():
        variant = "warn"
    return f'<span class="queue-status queue-status-{variant}">{status_text}</span>'


def _format_queue_rows(
    queue_items: list[dict[str, Any]], selected_idx: int | None
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, item in enumerate(queue_items):
        if idx == selected_idx:
            idx_cell = f'<span class="queue-idx queue-idx-selected">▸ {idx + 1}</span>'
        else:
            idx_cell = f'<span class="queue-idx">{idx + 1}</span>'
        rows.append(
            [
                idx_cell,
                item["label"],
                item["output_name"],
                _format_queue_status_badge(item),
            ]
        )
    return rows


def _queue_button_updates(
    queue_items: list[dict[str, Any]],
    selected_idx: int | None,
    processing: bool = False,
) -> tuple[Any, Any, Any, Any]:
    has_items = bool(queue_items)
    valid_sel = selected_idx is not None and 0 <= selected_idx < len(queue_items)
    return (
        gr.update(interactive=not processing and valid_sel and selected_idx > 0),
        gr.update(
            interactive=not processing
            and valid_sel
            and selected_idx < len(queue_items) - 1
        ),
        gr.update(interactive=not processing and valid_sel),
        gr.update(interactive=not processing and has_items),
    )


def _preview_path_list_output_name(txt_path: Path) -> str:
    headers = read_path_list_headers(txt_path)
    run_dir = headers.get("output_dir")
    return Path(run_dir).name if run_dir else "(timestamp)"


def _make_queue_job(
    label: str,
    input_value: str | list[str] | dict[str, Any],
    output_name: str,
) -> dict[str, Any]:
    return {
        "label": label,
        "input": input_value,
        "output_name": output_name,
        "status": "Pending",
        "state": "pending",
    }


def _build_batch_jobs(input_files: Any, input_zip: Any) -> list[dict[str, Any]]:
    """Build normalized batch queue jobs from the Batch tab's upload slots."""
    if input_files and not isinstance(input_files, list):
        raise ValidationError("Invalid input format. Expected a list of files.")

    files_list = [str(p) for p in input_files if p] if input_files else []
    zip_entries = _normalize_zip_inputs(input_zip)

    archive_paths: list[Path] = []
    txt_paths: list[Path] = []
    for raw_path in zip_entries:
        p = Path(raw_path)
        if p.suffix.lower() == ".txt":
            txt_paths.append(p)
        else:
            archive_paths.append(validate_zip_file(raw_path))

    archive_paths.sort(key=lambda p: natural_path_sort_key(Path(p.name)))
    txt_paths.sort(key=lambda p: natural_path_sort_key(Path(p.name)))

    jobs: list[dict[str, Any]] = []

    # Preserve existing combined modes when a single archive or path list is
    # uploaded alongside loose images.
    if len(txt_paths) == 1 and not archive_paths and files_list:
        expanded = [str(p) for p in read_image_paths_from_txt(txt_paths[0])]
        if not expanded:
            raise ValidationError(
                "No existing image paths found in the path list file."
            )
        merged = files_list + expanded
        label = f"{len(merged)} image" if len(merged) == 1 else f"{len(merged)} images"
        return [_make_queue_job(label, merged, "(timestamp)")]

    if len(archive_paths) == 1 and not txt_paths and files_list:
        archive = archive_paths[0]
        output_name = sanitize_output_dirname(archive.stem) or "(timestamp)"
        img_word = "image" if len(files_list) == 1 else "images"
        return [
            _make_queue_job(
                f"{archive.name} + {len(files_list)} {img_word}",
                {"zip": str(archive), "files": files_list},
                output_name,
            )
        ]

    for archive in archive_paths:
        output_name = sanitize_output_dirname(archive.stem) or "(timestamp)"
        jobs.append(_make_queue_job(archive.name, str(archive), output_name))

    for txt_path in txt_paths:
        if not read_image_paths_from_txt(txt_path):
            raise ValidationError(
                f"No existing image paths found in '{txt_path.name}'."
            )
        jobs.append(
            _make_queue_job(
                txt_path.name,
                str(txt_path),
                _preview_path_list_output_name(txt_path),
            )
        )

    if files_list:
        label = (
            f"{len(files_list)} image"
            if len(files_list) == 1
            else f"{len(files_list)} images"
        )
        jobs.append(_make_queue_job(label, files_list, "(timestamp)"))

    return jobs


def _collect_gallery_images(output_path: Path) -> list[str]:
    if not output_path.exists():
        return []
    processed_files = list(output_path.rglob("*.*"))
    image_extensions = [".jpg", ".jpeg", ".png", ".webp"]
    processed_files = [
        f
        for f in processed_files
        if f.is_file()
        and f.suffix.lower() in image_extensions
        # failed/ holds untranslated copies of the failed pages
        and f.relative_to(output_path).parts[0] != FAILED_DIRNAME
    ]
    processed_files.sort(
        key=lambda f: natural_path_sort_key(f.relative_to(output_path))
    )
    return [str(file_path) for file_path in processed_files]


def _format_batch_queue_summary(
    run_records: list[dict[str, Any]],
    total_runnable: int,
    backend_config: MangaTranslatorConfig,
    font_dir_path: Path,
    *,
    cancelled: bool = False,
    total_time: float = 0.0,
) -> str:
    done_records = [r for r in run_records if r["state"] == "done"]
    failed_records = [r for r in run_records if r["state"] == "failed"]
    total_success = sum(r.get("success_count", 0) for r in done_records)
    total_errors = sum(r.get("error_count", 0) for r in done_records)
    total_images = total_success + total_errors
    seconds_per_image = total_time / total_success if total_success > 0 else 0.0

    if backend_config.cleaning_only:
        processing_mode_str = "cleaning only"
    elif backend_config.upscaling_only:
        processing_mode_str = "upscaling only"
    else:
        processing_mode_str = "translation"

    if cancelled:
        header = (
            f"Batch queue {processing_mode_str} cancelled by user. "
            f"({len(done_records)}/{total_runnable} batches completed)\n"
        )
    elif failed_records or total_errors > 0:
        header = (
            f"{SUCCESS_PREFIX}Batch queue {processing_mode_str} completed with warnings "
            f"({len(done_records)}/{total_runnable} batches succeeded, "
            f"{len(failed_records)} failed)\n"
        )
    else:
        header = (
            f"{SUCCESS_PREFIX}Batch queue {processing_mode_str} completed! "
            f"({len(done_records)}/{total_runnable} batches)\n"
        )

    done_output_paths = [Path(r["output_path"]) for r in done_records]
    msg_parts = [
        header,
        *_format_batch_settings_lines(
            backend_config, font_dir_path, output_paths=done_output_paths
        ),
        "\nBatch Results:\n",
    ]

    for idx, rec in enumerate(run_records, start=1):
        label = rec["label"]
        state = rec["state"]
        if state == "done":
            ok = rec["success_count"]
            err = rec["error_count"]
            tot = ok + err
            elapsed = rec["processing_time"]
            out_path = rec["output_path"]
            err_note = f", {err} failed" if err > 0 else ""
            msg_parts.append(
                f"• {idx}. {label} — {ok}/{tot} translated{err_note} "
                f"({elapsed:.2f}s) → {out_path}\n"
            )
            results = rec.get("results") or {}
            retry_attempted = results.get("retry_attempted_count")
            if retry_attempted:
                retry_ok = results.get("retry_success_count", 0)
                retry_fail = results.get("retry_failed_count", 0)
                msg_parts.append(
                    f"    Retry pass: {retry_ok} recovered, {retry_fail} still failed "
                    f"(of {retry_attempted} attempted)\n"
                )
            failed_pages = results.get("errors") or {}
            for filename, error_msg in failed_pages.items():
                msg_parts.append(f"    Failed page — {filename}: {error_msg}\n")
            if rec.get("failed_paths_file"):
                msg_parts.append(f"    Failed paths list: {rec['failed_paths_file']}\n")
            if rec.get("glossary_path"):
                has_terms = bool(load_terms(rec["glossary_path"]))
                suffix = "" if has_terms else " (no terms found)"
                msg_parts.append(f"    Glossary: {rec['glossary_path']}{suffix}\n")
        elif state == "cancelled":
            msg_parts.append(f"• {idx}. {label} — Cancelled\n")
        else:
            msg_parts.append(
                f"• {idx}. {label} — Failed: {rec.get('error', 'Unknown error')}\n"
            )

    msg_parts.append(f"\n• Total Translations: {total_success}/{total_images}\n")
    msg_parts.append(
        f"• Total Processing Time: {total_time:.2f} seconds "
        f"({seconds_per_image:.2f} seconds/image)"
    )
    return "".join(msg_parts)


def handle_zip_or_failed_paths_upload(
    file_paths: str | list[str] | None,
) -> tuple[Any, Any]:
    """Reject any failed-paths .txt that lists no existing images.

    Valid .txt files stay in their slot so the batch can read their run folder
    and glossary headers; ZIP/CBZ archives are left as Gradio set them.
    """
    if not file_paths:
        return gr.update(), gr.update()

    is_single = isinstance(file_paths, (str, Path))
    entries = [str(file_paths)] if is_single else [str(p) for p in file_paths if p]
    if not entries:
        return gr.update(), gr.update()

    kept: list[str] = []
    rejected_any = False
    for entry in entries:
        if Path(entry).suffix.lower() == ".txt" and not read_image_paths_from_txt(
            entry
        ):
            rejected_any = True
            continue
        kept.append(entry)

    if not rejected_any:
        return gr.update(), gr.update()

    gr.Warning("No existing image paths found in the path list file.")
    if is_single:
        return gr.update(), gr.update(value=None)
    return gr.update(), gr.update(value=kept or None)


def handle_add_to_queue(
    input_files: Any,
    input_zip: Any,
    queue_items: list[dict[str, Any]] | None,
    selected_idx: int | None,
):
    """Append staged batch inputs to the processing queue and clear uploaders."""
    existing = [dict(item) for item in (queue_items or [])]
    try:
        new_jobs = _build_batch_jobs(input_files, input_zip)
    except (ValidationError, FileNotFoundError) as e:
        gr.Warning(_clean_error_message(e))
        up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates(
            existing, selected_idx
        )
        return (
            existing,
            selected_idx,
            gr.update(visible=bool(existing)),
            gr.update(value=_format_queue_rows(existing, selected_idx)),
            up_upd,
            down_upd,
            remove_upd,
            clear_upd,
            gr.update(),
            gr.update(),
        )

    if not new_jobs:
        gr.Warning(
            "Please upload images, a folder, a ZIP/CBZ archive, "
            "or a failed-paths .txt file before adding to the queue."
        )
        up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates(
            existing, selected_idx
        )
        return (
            existing,
            selected_idx,
            gr.update(visible=bool(existing)),
            gr.update(value=_format_queue_rows(existing, selected_idx)),
            up_upd,
            down_upd,
            remove_upd,
            clear_upd,
            gr.update(),
            gr.update(),
        )

    updated = existing + new_jobs
    up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates(
        updated, selected_idx
    )
    return (
        updated,
        selected_idx,
        gr.update(visible=True),
        gr.update(value=_format_queue_rows(updated, selected_idx)),
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
        None,
        None,
    )


def handle_queue_select(
    queue_items: list[dict[str, Any]] | None,
    evt: gr.SelectData,
):
    """Select a row in the processing queue table for reordering or removal."""
    items = [dict(item) for item in (queue_items or [])]
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    selected_idx = idx if isinstance(idx, int) and 0 <= idx < len(items) else None
    up_upd, down_upd, remove_upd, _ = _queue_button_updates(items, selected_idx)
    return (
        selected_idx,
        gr.update(value=_format_queue_rows(items, selected_idx)),
        up_upd,
        down_upd,
        remove_upd,
    )


def handle_queue_move(
    queue_items: list[dict[str, Any]] | None,
    selected_idx: int | None,
    direction: int,
):
    """Move the selected queued batch up (-1) or down (+1)."""
    items = [dict(item) for item in (queue_items or [])]
    if selected_idx is not None and 0 <= selected_idx < len(items):
        target_idx = selected_idx + direction
        if 0 <= target_idx < len(items):
            items[selected_idx], items[target_idx] = (
                items[target_idx],
                items[selected_idx],
            )
            selected_idx = target_idx
    up_upd, down_upd, remove_upd, _ = _queue_button_updates(items, selected_idx)
    return (
        items,
        selected_idx,
        gr.update(value=_format_queue_rows(items, selected_idx)),
        up_upd,
        down_upd,
        remove_upd,
    )


def handle_queue_remove(
    queue_items: list[dict[str, Any]] | None,
    selected_idx: int | None,
):
    """Remove the selected item from the processing queue."""
    items = [dict(item) for item in (queue_items or [])]
    if selected_idx is not None and 0 <= selected_idx < len(items):
        items.pop(selected_idx)
        selected_idx = min(selected_idx, len(items) - 1) if items else None
    up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates(items, selected_idx)
    return (
        items,
        selected_idx,
        gr.update(visible=bool(items)),
        gr.update(value=_format_queue_rows(items, selected_idx)),
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
    )


def handle_queue_clear():
    """Clear all items from the processing queue and hide the queue panel."""
    up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates([], None)
    return (
        [],
        None,
        gr.update(visible=False),
        gr.update(value=[]),
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
    )


def _is_path_list_job(job: dict[str, Any]) -> bool:
    inp = job.get("input")
    return isinstance(inp, str) and Path(inp).suffix.lower() == ".txt"


def handle_batch_click(
    *args: Any,
    models_dir: Path,
    fonts_base_dir: Path,
    target_device: torch.device | None,
    progress=gr.Progress(track_tqdm=True),  # noqa: B008
):
    """Callback for the 'Start Batch Translating' button click. Supports queued batches."""
    input_files = args[0]
    input_zip = args[1] if len(args) > 1 else None
    raw_queue = args[2] if len(args) > 2 else []
    queue_items = [dict(item) for item in (raw_queue or [])]
    progress(0, desc="Starting batch process...")
    cancellation_manager = cancellation.CancellationManager()
    cancellation.activate(cancellation_manager)

    def _yield_state(
        gallery: Any,
        status_text: str,
        *,
        clear_uploads: bool = False,
        show_queue: bool | None = None,
    ):
        visible = bool(queue_items) if show_queue is None else show_queue
        return (
            gallery,
            _status_update(status_text),
            [dict(item) for item in queue_items],
            None,
            gr.update(visible=visible),
            gr.update(value=_format_queue_rows(queue_items, None)),
            None if clear_uploads else gr.update(),
            None if clear_uploads else gr.update(),
        )

    try:
        try:
            staged_jobs = _build_batch_jobs(input_files, input_zip)
        except (ValidationError, FileNotFoundError) as e:
            raise gr.Error(f"{ERROR_PREFIX}{e!s}") from e

        if not queue_items and not staged_jobs:
            raise gr.Error(
                f"{ERROR_PREFIX}Please upload images, a folder, a ZIP/CBZ archive, "
                "or a failed-paths .txt file."
            )

        ui_state = _build_ui_state_from_args(args[3:], is_batch=True)
        _validate_ui_state(ui_state)

        backend_config = map_ui_to_backend_config(
            ui_state=ui_state,
            fonts_base_dir=fonts_base_dir,
            target_device=target_device,
            is_batch=True,
        )
        selected_font_pack_name = ui_state.batch_font_pack
        font_dir_path = (
            fonts_base_dir / selected_font_pack_name
            if selected_font_pack_name
            else Path(".")
        )

        # Single direct upload with an empty queue: keep original single-batch UX.
        if not queue_items and len(staged_jobs) == 1:
            results = logic.process_batch_logic(
                input_dir_or_files=staged_jobs[0]["input"],
                config=backend_config,
                selected_font_pack_name=selected_font_pack_name,
                models_dir=models_dir,
                fonts_base_dir=fonts_base_dir,
                gradio_progress=progress,
                cancellation_manager=cancellation_manager,
            )
            gallery_images = _collect_gallery_images(results["output_path"])
            status_msg = _format_batch_success_message(
                results, backend_config, font_dir_path
            )
            progress(1.0, desc="Batch complete!")
            yield _yield_state(gallery_images, status_msg, show_queue=False)
            return

        # Queue mode (existing queue items and/or multiple staged archives).
        clear_uploads = bool(staged_jobs)
        if staged_jobs:
            queue_items.extend(staged_jobs)

        runnable_indices = [
            idx for idx, item in enumerate(queue_items) if item.get("state") != "done"
        ]
        if not runnable_indices:
            raise gr.Error(
                f"{ERROR_PREFIX}All queued batches have already finished. "
                "Add new files or clear the queue."
            )

        total_runnable = len(runnable_indices)
        queue_start_time = time.time()
        run_records: list[dict[str, Any]] = []
        last_gallery: list[str] | None = None
        cancelled = False
        cleared_once = False
        continue_context = bool(ui_state.batch_continue_context_across_queue)
        carried_glossary_path: str | None = None
        carried_context_texts: list[list[str]] = []
        carried_context_images: list[dict[str, str]] = []

        if continue_context:
            for item in queue_items[: runnable_indices[0]]:
                if _is_path_list_job(item):
                    continue
                if item.get("state") == "done":
                    carried_glossary_path = (
                        item.get("_tail_glossary_path") or carried_glossary_path
                    )
                    carried_context_texts = list(item.get("_tail_context_texts") or [])
                else:
                    carried_context_texts = []

        for run_pos, queue_idx in enumerate(runnable_indices):
            if cancellation_manager.is_cancelled():
                cancelled = True
                break

            job = queue_items[queue_idx]
            job["state"] = "running"
            job["status"] = "Running"
            use_carried = continue_context and not _is_path_list_job(job)

            live_lines = [
                f"Running batch {run_pos + 1}/{total_runnable}: {job['label']}..."
            ]
            for prev in run_records:
                if prev["state"] == "done":
                    ok = prev["success_count"]
                    tot = ok + prev["error_count"]
                    live_lines.append(
                        f"• {prev['label']}: Done ({ok}/{tot}) → {prev['output_path']}"
                    )
                elif prev["state"] == "failed":
                    live_lines.append(f"• {prev['label']}: Failed ({prev['error']})")

            yield _yield_state(
                last_gallery,
                "\n".join(live_lines),
                clear_uploads=clear_uploads and not cleared_once,
                show_queue=True,
            )
            cleared_once = True

            if total_runnable > 1:

                def _job_progress(
                    val,
                    desc="Processing...",
                    _pos=run_pos,
                ):
                    clamped = max(0.0, min(1.0, float(val)))
                    overall = (_pos + clamped) / total_runnable
                    progress(
                        overall,
                        desc=f"[Batch {_pos + 1}/{total_runnable}] {desc}",
                    )

                job_progress = _job_progress
            else:
                job_progress = progress

            try:
                results = logic.process_batch_logic(
                    input_dir_or_files=job["input"],
                    config=copy.deepcopy(backend_config),
                    selected_font_pack_name=selected_font_pack_name,
                    models_dir=models_dir,
                    fonts_base_dir=fonts_base_dir,
                    gradio_progress=job_progress,
                    cancellation_manager=cancellation_manager,
                    glossary_path_override=(
                        carried_glossary_path if use_carried else None
                    ),
                    initial_previous_context_images=(
                        (carried_context_images or None) if use_carried else None
                    ),
                    initial_previous_context_texts=(
                        (carried_context_texts or None) if use_carried else None
                    ),
                    collect_tail_context=use_carried,
                )
            except CancellationError:
                job["state"] = "cancelled"
                job["status"] = "Cancelled"
                run_records.append({"label": job["label"], "state": "cancelled"})
                cancelled = True
                break
            except (
                ValidationError,
                FileNotFoundError,
                ValueError,
                logic.LogicError,
            ) as e:
                if use_carried:
                    carried_context_texts = []
                    carried_context_images = []
                err_text = _clean_error_message(e).removeprefix(ERROR_PREFIX)
                job["state"] = "failed"
                job["status"] = "Failed"
                run_records.append(
                    {"label": job["label"], "state": "failed", "error": err_text}
                )
                continue
            except Exception as e:
                if use_carried:
                    carried_context_texts = []
                    carried_context_images = []
                import traceback

                traceback.print_exc()
                err_text = f"An unexpected error occurred: {e!s}"
                job["state"] = "failed"
                job["status"] = "Failed"
                run_records.append(
                    {"label": job["label"], "state": "failed", "error": err_text}
                )
                continue

            if use_carried:
                carried_glossary_path = carried_glossary_path or results.get(
                    "glossary_path"
                )
                carried_context_texts = list(results.get("tail_context_texts") or [])
                carried_context_images = list(results.get("tail_context_images") or [])
                job["_tail_glossary_path"] = carried_glossary_path
                job["_tail_context_texts"] = carried_context_texts

            ok = results["success_count"]
            err = results["error_count"]
            tot = ok + err
            output_path = results["output_path"]
            job["output_name"] = output_path.name
            job["state"] = "done"
            job["status"] = (
                f"Done ({ok}/{tot}, {err} failed)" if err > 0 else f"Done ({ok}/{tot})"
            )

            job_gallery = _collect_gallery_images(output_path)
            if job_gallery or last_gallery is None:
                last_gallery = job_gallery

            run_records.append(
                {
                    "label": job["label"],
                    "state": "done",
                    "results": results,
                    "success_count": ok,
                    "error_count": err,
                    "output_path": output_path,
                    "processing_time": results["processing_time"],
                    "failed_paths_file": results.get("failed_paths_file"),
                    "glossary_path": results.get("glossary_path"),
                }
            )

        total_time = time.time() - queue_start_time

        if total_runnable == 1 and len(run_records) == 1:
            rec = run_records[0]
            if rec["state"] == "done":
                status_msg = _format_batch_success_message(
                    rec["results"], backend_config, font_dir_path
                )
                progress(1.0, desc="Batch complete!")
            elif rec["state"] == "cancelled":
                status_msg = "Batch process cancelled by user."
                progress(1.0, desc="Cancelled")
            else:
                status_msg = _clean_error_message(rec["error"])
                gr.Warning(status_msg)
                progress(1.0, desc="Error occurred")
        else:
            status_msg = _format_batch_queue_summary(
                run_records,
                total_runnable,
                backend_config,
                font_dir_path,
                cancelled=cancelled,
                total_time=total_time,
            )
            failed_count = sum(1 for r in run_records if r["state"] == "failed")
            if cancelled:
                progress(1.0, desc="Cancelled")
            elif failed_count:
                gr.Warning(
                    f"{failed_count} of {total_runnable} queued batch(es) failed. "
                    "See Status for details."
                )
                progress(1.0, desc="Batch queue finished with errors")
            else:
                progress(1.0, desc="Batch queue complete!")

        yield _yield_state(
            last_gallery,
            status_msg,
            clear_uploads=clear_uploads and not cleared_once,
            show_queue=True,
        )

    except gr.Error as e:
        progress(1.0, desc="Error occurred")
        cleaned = _clean_error_message(e)
        gr.Warning(cleaned)
        yield _yield_state(None, cleaned)
    except CancellationError:
        progress(1.0, desc="Cancelled")
        yield _yield_state(None, "Batch process cancelled by user.")
    except (ValidationError, FileNotFoundError, ValueError, logic.LogicError) as e:
        progress(1.0, desc="Error occurred")
        cleaned = _clean_error_message(e)
        gr.Warning(cleaned)
        yield _yield_state(None, cleaned)
    except Exception as e:
        progress(1.0, desc="Error occurred")
        import traceback

        traceback.print_exc()
        cleaned = _clean_error_message(
            f"An unexpected error occurred during batch processing: {e!s}"
        )
        gr.Warning(cleaned)
        yield _yield_state(None, cleaned)


def handle_save_config_click(*args: Any) -> str:
    """Callback for the 'Save Config' button. Uses dataclasses."""
    (
        conf,
        conjoined_conf,
        panel_conf,
        seg_model,
        conjoined_detection,
        use_panel_sorting,
        thresholding_val,
        otsu,
        auto_threshold,
        inpaint_colored_bubbles,
        roi_shrink_px,
        prov,
        gem_key,
        oai_key,
        ant_key,
        xai_key,
        meta_key,
        deepseek_key,
        zai_key,
        moonshot_key,
        mimo_key,
        qwencloud_key,
        opencode_key,
        opencode_tier_val,
        or_key,
        comp_url,
        comp_key,
        model,
        temp,
        tp,
        tk,
        use_custom_sampling_val,
        max_tokens,
        trans_mode,
        ocr_method_val,
        ocr_correction_val,
        force_cache_translations_val,
        max_fs,
        min_fs,
        auto_fs,
        auto_fs_scale,
        ls,
        liga,
        out_fmt,
        jq,
        pngc,
        verb,
        cleaning_only_val,
        upscaling_only_val,
        test_mode_val,
        s_in_lang,
        s_out_lang,
        s_rd,
        s_font,
        b_in_lang,
        b_out_lang,
        b_rd,
        b_font,
        enable_web_search_val,
        enable_code_execution_val,
        image_detail_val,
        media_resolution_val,
        media_resolution_bubbles_val,
        media_resolution_context_val,
        reasoning_effort_val,
        effort_val,
        verbosity_val,
        service_tier_val,
        send_full_page_context_val,
        whiteout_conjoined_bubbles_val,
        upscale_method_val,
        bubble_min_side_pixels_val,
        context_image_max_side_pixels_val,
        osb_min_side_pixels_val,
        hyphenate_before_scaling_val,
        detach_trailing_punctuation_val,
        auto_vertical_text_val,
        vertical_line_spacing_mult_val,
        vertical_font_size_mult_val,
        special_instructions_val,
        batch_special_instructions_val,
        ero_doujinshi_mode_val,
        batch_ero_doujinshi_mode_val,
        hyphenation_min_word_length_val,
        badness_exponent_val,
        padding_pixels_val,
        supersampling_factor_val,
        outside_text_enabled_val,
        outside_text_seed_val,
        outside_text_inpainting_method_val,
        outside_text_api_provider_val,
        outside_text_api_model_val,
        outside_text_flux_backend_val,
        outside_text_flux_low_vram_val,
        outside_text_flux_sdnq_quant_val,
        outside_text_flux_sdcpp_cache_mode_val,
        outside_text_flux_sdcpp_diffusion_quant_val,
        outside_text_flux_sdcpp_text_encoder_quant_val,
        outside_text_flux_num_inference_steps_val,
        outside_text_flux_luminance_correction_val,
        outside_text_flux_upscale_small_crops_val,
        outside_text_flux_group_regions_val,
        outside_text_flux_preserve_art_val,
        outside_text_flux_residual_diff_threshold_val,
        outside_text_sfx_confidence_val,
        outside_text_narration_confidence_val,
        outside_text_osb_text_free_only_val,
        text_segmentation_val,
        outside_text_osb_recover_missed_text_val,
        outside_text_min_area_ignore_ratio_percent_val,
        outside_text_enable_false_positive_filtering_val,
        outside_text_huggingface_token_val,
        outside_text_sfx_font_pack_val,
        outside_text_narration_font_pack_val,
        outside_text_osb_max_font_size_val,
        outside_text_osb_min_font_size_val,
        outside_text_osb_use_ligatures_val,
        outside_text_osb_outline_ratio_val,
        outside_text_osb_line_spacing_val,
        outside_text_osb_padding_pixels_val,
        outside_text_osb_auto_vertical_text_val,
        outside_text_osb_vertical_line_spacing_mult_val,
        outside_text_osb_vertical_font_size_mult_val,
        outside_text_bbox_expansion_percent_width_val,
        outside_text_bbox_expansion_percent_height_val,
        outside_text_osb_render_expansion_narrow_multiplier_val,
        outside_text_osb_render_expansion_aspect_ratio_threshold_val,
        outside_text_osb_render_expansion_tiny_multiplier_val,
        outside_text_osb_render_expansion_area_threshold_percent_val,
        outside_text_text_box_proximity_ratio_val,
        outside_text_osb_follow_tilt_val,
        image_upscale_mode_val,
        image_upscale_factor_val,
        image_upscale_model_val,
        auto_scale_val,
        split_long_strips_val,
        batch_parallel_requests_val,
        batch_parallel_within_pages_val,
        overlap_llm_with_inpaint_val,
        batch_overlap_llm_with_inpaint_val,
        batch_retry_failed_once_val,
        batch_previous_context_image_count_val,
        batch_previous_context_text_count_val,
        batch_continue_context_across_queue_val,
        batch_terminology_memory_val,
        batch_glossary_file_val,
    ) = args
    ui_state = UIConfigState(
        detection=UIDetectionSettings(
            confidence=conf,
            conjoined_confidence=conjoined_conf,
            panel_confidence=panel_conf,
            seg_model=seg_model,
            conjoined_detection=conjoined_detection,
            use_panel_sorting=use_panel_sorting,
        ),
        cleaning=UICleaningSettings(
            thresholding_value=thresholding_val,
            use_otsu_threshold=otsu,
            scale_threshold_to_background=auto_threshold,
            inpaint_colored_bubbles=inpaint_colored_bubbles,
            roi_shrink_px=int(max(0, min(10, roi_shrink_px))),
            text_segmentation=bool(text_segmentation_val),
        ),
        outside_text=UIOutsideTextSettings(
            enabled=outside_text_enabled_val,
            seed=int(outside_text_seed_val),
            inpainting_method=outside_text_inpainting_method_val,
            api_provider=outside_text_api_provider_val or "Google",
            api_model=(outside_text_api_model_val or "").strip(),
            inpainting_backend=outside_text_flux_backend_val,
            sdnq_low_vram=outside_text_flux_low_vram_val,
            sdnq_quant=outside_text_flux_sdnq_quant_val,
            sdcpp_cache_mode=outside_text_flux_sdcpp_cache_mode_val,
            sdcpp_diffusion_quant=outside_text_flux_sdcpp_diffusion_quant_val,
            sdcpp_text_encoder_quant=outside_text_flux_sdcpp_text_encoder_quant_val,
            inpainting_steps=int(outside_text_flux_num_inference_steps_val),
            luminance_correction=outside_text_flux_luminance_correction_val,
            upscale_small_crops=outside_text_flux_upscale_small_crops_val,
            group_inpainting_regions=outside_text_flux_group_regions_val,
            preserve_art=outside_text_flux_preserve_art_val,
            kontext_residual_diff_threshold=float(
                outside_text_flux_residual_diff_threshold_val
            ),
            sfx_confidence=float(outside_text_sfx_confidence_val),
            narration_confidence=float(outside_text_narration_confidence_val),
            caption_boxes_only=bool(outside_text_osb_text_free_only_val),
            recover_missed_text=bool(outside_text_osb_recover_missed_text_val),
            min_area_ignore_ratio=float(outside_text_min_area_ignore_ratio_percent_val)
            / 100.0,
            enable_false_positive_filtering=outside_text_enable_false_positive_filtering_val,
            sfx_font_dir=outside_text_sfx_font_pack_val,
            narration_font_dir=outside_text_narration_font_pack_val,
            max_font_size=int(outside_text_osb_max_font_size_val),
            min_font_size=int(outside_text_osb_min_font_size_val),
            use_ligatures=outside_text_osb_use_ligatures_val,
            outline_ratio=float(outside_text_osb_outline_ratio_val),
            line_spacing_mult=float(outside_text_osb_line_spacing_val),
            padding_pixels=float(outside_text_osb_padding_pixels_val),
            auto_vertical_text=outside_text_osb_auto_vertical_text_val,
            vertical_line_spacing_mult=float(
                outside_text_osb_vertical_line_spacing_mult_val
            ),
            vertical_font_size_mult=float(outside_text_osb_vertical_font_size_mult_val),
            bbox_expansion_percent_width=float(
                outside_text_bbox_expansion_percent_width_val
            ),
            bbox_expansion_percent_height=float(
                outside_text_bbox_expansion_percent_height_val
            ),
            render_expansion_narrow_multiplier=float(
                outside_text_osb_render_expansion_narrow_multiplier_val
            ),
            render_expansion_tiny_multiplier=float(
                outside_text_osb_render_expansion_tiny_multiplier_val
            ),
            render_expansion_aspect_ratio_threshold=float(
                outside_text_osb_render_expansion_aspect_ratio_threshold_val
            ),
            render_expansion_area_ratio_threshold=float(
                outside_text_osb_render_expansion_area_threshold_percent_val
            )
            / 100.0,
            text_box_proximity_ratio=float(outside_text_text_box_proximity_ratio_val),
            follow_tilt=bool(outside_text_osb_follow_tilt_val),
        ),
        provider_settings=UITranslationProviderSettings(
            provider=prov,
            google_api_key=gem_key,
            openai_api_key=oai_key,
            anthropic_api_key=ant_key,
            spacexai_api_key=xai_key,
            meta_api_key=meta_key,
            deepseek_api_key=deepseek_key,
            zai_api_key=zai_key,
            moonshot_api_key=moonshot_key,
            mimo_api_key=mimo_key,
            qwencloud_api_key=qwencloud_key,
            opencode_api_key=opencode_key,
            opencode_tier=("go" if "go" in str(opencode_tier_val).lower() else "zen"),
            openrouter_api_key=or_key,
            openai_compatible_url=comp_url,
            openai_compatible_api_key=comp_key,
        ),
        llm_settings=UITranslationLLMSettings(
            model_name=model,
            temperature=temp,
            top_p=tp,
            top_k=tk,
            max_tokens=max_tokens,
            reading_direction=s_rd,
            translation_mode=trans_mode,
            ocr_method=ocr_method_val,
            send_full_page_context=send_full_page_context_val,
            whiteout_conjoined_bubbles=whiteout_conjoined_bubbles_val,
            resize_method=upscale_method_val,
            bubble_min_side_pixels=bubble_min_side_pixels_val,
            context_image_max_side_pixels=context_image_max_side_pixels_val,
            osb_min_side_pixels=osb_min_side_pixels_val,
            special_instructions=special_instructions_val,
            ero_doujinshi_mode=bool(ero_doujinshi_mode_val),
            ocr_correction=bool(ocr_correction_val),
            force_cache_translations=bool(force_cache_translations_val),
        ),
        rendering=UIRenderingSettings(
            max_font_size=max_fs,
            min_font_size=min_fs,
            auto_font_size=bool(auto_fs),
            auto_font_size_scale=float(auto_fs_scale),
            line_spacing_mult=ls,
            use_ligatures=liga,
            hyphenate_before_scaling=hyphenate_before_scaling_val,
            detach_trailing_punctuation=detach_trailing_punctuation_val,
            auto_vertical_text=auto_vertical_text_val,
            vertical_line_spacing_mult=float(vertical_line_spacing_mult_val),
            vertical_font_size_mult=float(vertical_font_size_mult_val),
            hyphenation_min_word_length=hyphenation_min_word_length_val,
            badness_exponent=badness_exponent_val,
            padding_pixels=padding_pixels_val,
            supersampling_factor=int(supersampling_factor_val),
        ),
        output=UIOutputSettings(
            output_format=out_fmt,
            jpeg_quality=jq,
            png_compression=pngc,
            image_upscale_mode=image_upscale_mode_val,
            image_upscale_factor=image_upscale_factor_val,
            image_upscale_model=image_upscale_model_val,
            split_long_strips=split_long_strips_val,
        ),
        general=UIGeneralSettings(
            huggingface_token=outside_text_huggingface_token_val,
            verbose=verb,
            cleaning_only=cleaning_only_val,
            upscaling_only=upscaling_only_val,
            test_mode=test_mode_val,
            enable_web_search=enable_web_search_val,
            enable_code_execution=enable_code_execution_val,
            use_custom_sampling=use_custom_sampling_val,
            image_detail=image_detail_val,
            media_resolution=media_resolution_val,
            media_resolution_bubbles=media_resolution_bubbles_val,
            media_resolution_context=media_resolution_context_val,
            reasoning_effort=reasoning_effort_val,
            effort=effort_val,
            verbosity=verbosity_val,
            service_tier=service_tier_val,
            auto_scale=auto_scale_val,
            overlap_llm_with_inpaint=bool(overlap_llm_with_inpaint_val),
        ),
        input_language=s_in_lang,
        output_language=s_out_lang,
        font_pack=s_font,
        batch_input_language=b_in_lang,
        batch_output_language=b_out_lang,
        batch_reading_direction=b_rd,
        batch_font_pack=b_font,
        batch_special_instructions=batch_special_instructions_val,
        batch_ero_doujinshi_mode=bool(batch_ero_doujinshi_mode_val),
        batch_parallel_requests=int(batch_parallel_requests_val),
        batch_parallel_within_pages=bool(batch_parallel_within_pages_val),
        batch_overlap_llm_with_inpaint=bool(batch_overlap_llm_with_inpaint_val),
        batch_retry_failed_once=bool(batch_retry_failed_once_val),
        batch_previous_context_image_count=int(batch_previous_context_image_count_val),
        batch_previous_context_text_count=int(batch_previous_context_text_count_val),
        batch_continue_context_across_queue=bool(
            batch_continue_context_across_queue_val
        ),
        batch_terminology_memory=bool(batch_terminology_memory_val),
        batch_glossary_file=str(batch_glossary_file_val or "").strip(),
    )

    settings_dict = ui_state.to_save_dict()
    # Persist send_full_page_context from the single UI value (used for both single and batch flows).
    settings_dict["send_full_page_context"] = bool(send_full_page_context_val)
    message = settings_manager.save_config(settings_dict)
    return message


def handle_reset_defaults_click(fonts_base_dir: Path) -> list[gr.update]:
    """Callback for the 'Reset Defaults' button. Uses dataclasses."""

    default_settings_dict = settings_manager.reset_to_defaults()
    default_ui_state = UIConfigState.from_dict(default_settings_dict)

    available_fonts, _ = utils.get_available_font_packs(fonts_base_dir)
    reset_single_font = default_ui_state.font_pack
    if reset_single_font not in available_fonts:
        reset_single_font = available_fonts[0] if available_fonts else None
    default_ui_state.font_pack = reset_single_font

    batch_reset_font = default_ui_state.batch_font_pack
    if batch_reset_font not in available_fonts:
        batch_reset_font = available_fonts[0] if available_fonts else None
    default_ui_state.batch_font_pack = batch_reset_font

    default_provider = default_ui_state.provider_settings.provider
    default_model_name = default_ui_state.llm_settings.model_name
    if not default_model_name:
        default_model_name = settings_manager.DEFAULT_SETTINGS["provider_models"].get(
            default_provider
        )
        default_ui_state.llm_settings.model_name = default_model_name

    if default_provider in {"OpenRouter", "OpenAI-Compatible", "OpenCode"}:
        default_models_choices = [default_model_name] if default_model_name else []
    else:
        default_models_choices = settings_manager.PROVIDER_MODELS.get(
            default_provider, []
        )

    gemini_visible = default_provider == "Google"
    openai_visible = default_provider == "OpenAI"
    anthropic_visible = default_provider == "Anthropic"
    xai_visible = default_provider == "SpaceXAI"
    meta_visible = default_provider == "Meta Model"
    deepseek_visible = default_provider == "DeepSeek"
    zai_visible = default_provider == "Z.ai"
    moonshot_visible = default_provider == "Moonshot AI"
    mimo_visible = default_provider == "Xiaomi MiMo"
    qwencloud_visible = default_provider == "QwenCloud"
    opencode_visible = default_provider == "OpenCode"
    opencode_tier_visible = default_provider == "OpenCode"
    openrouter_visible = default_provider == "OpenRouter"
    compatible_visible = default_provider == "OpenAI-Compatible"
    (
        temp_update,
        top_p_update,
        top_k_update,
        _,  # max_tokens_update - unused (using saved default instead)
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
    ) = utils.update_params_for_model(
        default_provider, default_model_name, default_ui_state.llm_settings.temperature
    )
    temp_val = temp_update.get("value", default_ui_state.llm_settings.temperature)
    temp_max = temp_update.get("maximum", 2.0)
    top_p_interactive = top_p_update.get("interactive", True)
    top_k_interactive = top_k_update.get("interactive", True)
    top_k_val = top_k_update.get("value", default_ui_state.llm_settings.top_k)
    use_custom_sampling_visible = use_custom_sampling_update.get("visible", True)
    is_reasoning = utils.is_reasoning_model(default_provider, default_model_name)
    max_tokens_val = 32768 if is_reasoning else 4096
    enable_web_search_visible = enable_web_search_update.get("visible", False)
    enable_code_execution_visible = enable_code_execution_update.get("visible", False)
    image_detail_visible = image_detail_update.get("visible", False)
    media_resolution_visible = media_resolution_update.get("visible", False)
    media_resolution_bubbles_visible = media_resolution_bubbles_update.get(
        "visible", False
    )
    media_resolution_context_visible = media_resolution_context_update.get(
        "visible", False
    )
    reasoning_visible = reasoning_effort_update.get("visible", False)
    reasoning_effort_val = reasoning_effort_update.get(
        "value", default_ui_state.general.reasoning_effort
    )
    effort_visible = effort_update.get("visible", False)
    effort_val = effort_update.get("value", default_ui_state.general.effort)
    verbosity_visible = verbosity_update.get("visible", False)
    verbosity_val = verbosity_update.get("value", default_ui_state.general.verbosity)
    service_tier_visible = service_tier_update.get("visible", False)
    text_encoder_quant = flux_sdcpp_valid_text_encoder_quant(
        default_ui_state.outside_text.inpainting_method,
        default_ui_state.outside_text.sdcpp_text_encoder_quant,
    )
    text_encoder_quants = (
        flux_sdcpp_text_encoder_quants(default_ui_state.outside_text.inpainting_method)
        or FLUX_SDCPP_TEXT_ENCODER_QUANTS
    )
    text_layout_flags = text_layout_control_interactivity(
        default_ui_state.output_language,
        default_ui_state.batch_output_language,
        default_ui_state.rendering.hyphenate_before_scaling,
    )
    reset_hyphenate_relevant = text_layout_flags["hyphenate_before_scaling"]
    reset_hyphenate_value = (
        default_ui_state.rendering.hyphenate_before_scaling
        if reset_hyphenate_relevant
        else False
    )
    text_layout_flags = text_layout_control_interactivity(
        default_ui_state.output_language,
        default_ui_state.batch_output_language,
        reset_hyphenate_value,
    )

    return [
        default_ui_state.detection.confidence,
        default_ui_state.detection.conjoined_confidence,
        gr.update(
            value=default_ui_state.detection.panel_confidence,
            interactive=default_ui_state.detection.use_panel_sorting,
        ),
        default_ui_state.detection.seg_model,
        default_ui_state.detection.conjoined_detection,
        default_ui_state.detection.use_panel_sorting,
        default_ui_state.cleaning.thresholding_value,
        default_ui_state.cleaning.use_otsu_threshold,
        default_ui_state.cleaning.scale_threshold_to_background,
        default_ui_state.cleaning.inpaint_colored_bubbles,
        default_ui_state.cleaning.roi_shrink_px,
        gr.update(value=default_provider),
        gr.update(
            value=default_ui_state.provider_settings.google_api_key,
            visible=gemini_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.openai_api_key,
            visible=openai_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.anthropic_api_key,
            visible=anthropic_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.spacexai_api_key,
            visible=xai_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.meta_api_key,
            visible=meta_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.deepseek_api_key,
            visible=deepseek_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.zai_api_key,
            visible=zai_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.moonshot_api_key,
            visible=moonshot_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.mimo_api_key,
            visible=mimo_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.qwencloud_api_key,
            visible=qwencloud_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.opencode_api_key,
            visible=opencode_visible,
        ),
        gr.update(
            value=(
                "OpenCode Go"
                if (default_ui_state.provider_settings.opencode_tier or "").lower()
                == "go"
                else "OpenCode Zen"
            ),
            visible=opencode_tier_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.openrouter_api_key,
            visible=openrouter_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.openai_compatible_url,
            visible=compatible_visible,
        ),
        gr.update(
            value=default_ui_state.provider_settings.openai_compatible_api_key,
            visible=compatible_visible,
        ),
        gr.update(choices=default_models_choices, value=default_model_name),
        gr.update(
            value=temp_val,
            maximum=temp_max,
            visible=use_custom_sampling_visible,
        ),
        gr.update(
            value=default_ui_state.llm_settings.top_p,
            interactive=top_p_interactive,
            visible=use_custom_sampling_visible,
        ),
        gr.update(
            value=top_k_val,
            interactive=top_k_interactive,
            visible=use_custom_sampling_visible,
        ),
        gr.update(
            value=default_ui_state.general.use_custom_sampling,
            visible=use_custom_sampling_visible,
        ),
        gr.update(value=max_tokens_val),
        gr.update(value=default_ui_state.llm_settings.translation_mode),
        gr.update(value=default_ui_state.llm_settings.ocr_method),
        gr.update(
            value=default_ui_state.llm_settings.ocr_correction,
            visible=(default_ui_state.llm_settings.translation_mode == "two-step"),
        ),
        gr.update(
            value=default_ui_state.llm_settings.force_cache_translations,
        ),
        default_ui_state.rendering.max_font_size,
        default_ui_state.rendering.min_font_size,
        default_ui_state.rendering.auto_font_size,
        gr.update(
            value=default_ui_state.rendering.auto_font_size_scale,
            visible=default_ui_state.rendering.auto_font_size,
        ),
        default_ui_state.rendering.line_spacing_mult,
        default_ui_state.rendering.use_ligatures,
        default_ui_state.output.output_format,
        default_ui_state.output.jpeg_quality,
        default_ui_state.output.png_compression,
        default_ui_state.general.verbose,
        default_ui_state.general.cleaning_only,
        default_ui_state.general.upscaling_only,
        default_ui_state.general.test_mode,
        default_ui_state.input_language,
        default_ui_state.output_language,
        default_ui_state.llm_settings.reading_direction,
        gr.update(value=default_ui_state.font_pack),
        default_ui_state.batch_input_language,
        default_ui_state.batch_output_language,
        default_ui_state.batch_reading_direction,
        gr.update(value=default_ui_state.batch_font_pack),
        gr.update(
            value=default_ui_state.general.enable_web_search,
            visible=enable_web_search_visible,
        ),
        gr.update(
            value=default_ui_state.general.enable_code_execution,
            visible=enable_code_execution_visible,
        ),
        gr.update(
            value=default_ui_state.general.image_detail,
            visible=image_detail_visible,
            choices=image_detail_update.get("choices"),
            info=image_detail_update.get("info"),
        ),
        gr.update(
            value=default_ui_state.general.media_resolution,
            visible=media_resolution_visible,
        ),
        gr.update(
            value=default_ui_state.general.media_resolution_bubbles,
            visible=media_resolution_bubbles_visible,
            choices=media_resolution_bubbles_update.get("choices"),
            info=media_resolution_bubbles_update.get("info"),
        ),
        gr.update(
            value=default_ui_state.general.media_resolution_context,
            visible=media_resolution_context_visible,
            choices=media_resolution_context_update.get("choices"),
            info=media_resolution_context_update.get("info"),
        ),
        gr.update(
            value=reasoning_effort_val,
            visible=reasoning_visible,
            choices=reasoning_effort_update.get("choices"),
            label=reasoning_effort_update.get("label"),
            info=reasoning_effort_update.get("info"),
        ),
        gr.update(
            value=effort_val,
            visible=effort_visible,
            choices=effort_update.get("choices"),
        ),
        gr.update(
            value=verbosity_val,
            visible=verbosity_visible,
            choices=verbosity_update.get("choices"),
        ),
        gr.update(
            value=default_ui_state.general.service_tier,
            visible=service_tier_visible,
            choices=service_tier_update.get("choices"),
            info=service_tier_update.get("info"),
        ),
        "Settings reset to defaults (API keys preserved).",
        gr.update(value=default_ui_state.llm_settings.send_full_page_context),
        gr.update(value=default_ui_state.llm_settings.whiteout_conjoined_bubbles),
        gr.update(value=default_ui_state.llm_settings.resize_method),
        default_ui_state.llm_settings.bubble_min_side_pixels,
        default_ui_state.llm_settings.context_image_max_side_pixels,
        default_ui_state.llm_settings.osb_min_side_pixels,
        gr.update(
            value=reset_hyphenate_value,
            interactive=reset_hyphenate_relevant,
        ),
        gr.update(value=default_ui_state.rendering.detach_trailing_punctuation),
        gr.update(value=default_ui_state.rendering.auto_vertical_text),
        default_ui_state.rendering.vertical_line_spacing_mult,
        default_ui_state.rendering.vertical_font_size_mult,
        gr.update(
            value=default_ui_state.rendering.hyphenation_min_word_length,
            interactive=text_layout_flags["hyphenation_min_word_length"],
        ),
        default_ui_state.llm_settings.special_instructions or "",
        default_ui_state.batch_special_instructions or "",
        default_ui_state.llm_settings.ero_doujinshi_mode,
        default_ui_state.batch_ero_doujinshi_mode,
        default_ui_state.outside_text.enabled,
        default_ui_state.outside_text.seed,
        gr.update(value=default_ui_state.outside_text.inpainting_method),
        gr.update(
            choices=list(settings_manager.API_INPAINTING_MODELS.keys()),
            value=default_ui_state.outside_text.api_provider,
            visible=(default_ui_state.outside_text.inpainting_method == "api"),
        ),
        gr.update(
            choices=list(
                settings_manager.API_INPAINTING_MODELS.get(
                    default_ui_state.outside_text.api_provider, []
                )
            ),
            value=default_ui_state.outside_text.api_model,
            visible=(default_ui_state.outside_text.inpainting_method == "api"),
        ),
        gr.update(
            value=default_ui_state.outside_text.inpainting_backend,
            choices=utils.flux_backend_choices(
                default_ui_state.outside_text.inpainting_method
            ),
        ),
        default_ui_state.outside_text.inpainting_backend,
        default_ui_state.outside_text.sdnq_low_vram,
        gr.update(
            value=default_ui_state.outside_text.sdnq_quant,
            choices=utils.flux_sdnq_quant_choices(
                default_ui_state.outside_text.inpainting_method
            ),
            visible=(
                default_ui_state.outside_text.inpainting_backend == "sdnq"
                and len(
                    flux_sdnq_quants(default_ui_state.outside_text.inpainting_method)
                )
                > 1
            ),
        ),
        default_ui_state.outside_text.sdnq_quant,
        default_ui_state.outside_text.sdcpp_cache_mode,
        gr.update(
            value=default_ui_state.outside_text.sdcpp_diffusion_quant,
            choices=_radio_choices(
                flux_sdcpp_diffusion_quants(
                    default_ui_state.outside_text.inpainting_method
                )
                or FLUX_SDCPP_DIFFUSION_QUANTS
            ),
        ),
        default_ui_state.outside_text.sdcpp_diffusion_quant,
        gr.update(
            value=text_encoder_quant,
            choices=_radio_choices(text_encoder_quants),
        ),
        text_encoder_quant,
        default_ui_state.outside_text.inpainting_steps,
        default_ui_state.outside_text.luminance_correction,
        default_ui_state.outside_text.upscale_small_crops,
        default_ui_state.outside_text.group_inpainting_regions,
        default_ui_state.outside_text.preserve_art,
        default_ui_state.outside_text.kontext_residual_diff_threshold,
        gr.update(
            value=default_ui_state.outside_text.sfx_confidence,
            interactive=not default_ui_state.outside_text.caption_boxes_only,
        ),
        default_ui_state.outside_text.narration_confidence,
        default_ui_state.outside_text.caption_boxes_only,
        default_ui_state.cleaning.text_segmentation,
        default_ui_state.outside_text.recover_missed_text,
        default_ui_state.outside_text.min_area_ignore_ratio * 100.0,
        gr.update(value=default_ui_state.outside_text.enable_false_positive_filtering),
        default_ui_state.general.huggingface_token,
        gr.update(
            value=default_ui_state.outside_text.sfx_font_dir,
            interactive=not default_ui_state.outside_text.caption_boxes_only,
        ),
        gr.update(value=default_ui_state.outside_text.narration_font_dir),
        default_ui_state.outside_text.max_font_size,
        default_ui_state.outside_text.min_font_size,
        default_ui_state.outside_text.use_ligatures,
        default_ui_state.outside_text.outline_ratio,
        default_ui_state.outside_text.line_spacing_mult,
        default_ui_state.outside_text.padding_pixels,
        default_ui_state.outside_text.auto_vertical_text,
        default_ui_state.outside_text.vertical_line_spacing_mult,
        default_ui_state.outside_text.vertical_font_size_mult,
        default_ui_state.outside_text.bbox_expansion_percent_width,
        default_ui_state.outside_text.bbox_expansion_percent_height,
        default_ui_state.outside_text.render_expansion_narrow_multiplier,
        default_ui_state.outside_text.render_expansion_aspect_ratio_threshold,
        default_ui_state.outside_text.render_expansion_tiny_multiplier,
        default_ui_state.outside_text.render_expansion_area_ratio_threshold * 100.0,
        default_ui_state.outside_text.text_box_proximity_ratio,
        gr.update(value=default_ui_state.outside_text.follow_tilt),
        gr.update(value=default_ui_state.output.image_upscale_mode),
        gr.update(
            value=default_ui_state.output.image_upscale_factor,
            interactive=default_ui_state.output.image_upscale_mode != "off",
        ),
        gr.update(
            value=default_ui_state.output.image_upscale_model,
            interactive=default_ui_state.output.image_upscale_mode != "off",
        ),
        default_ui_state.general.auto_scale,
        default_ui_state.output.split_long_strips,
        default_ui_state.batch_parallel_requests,
        default_ui_state.batch_parallel_within_pages,
        default_ui_state.general.overlap_llm_with_inpaint,
        default_ui_state.batch_overlap_llm_with_inpaint,
        default_ui_state.batch_retry_failed_once,
        default_ui_state.batch_previous_context_image_count,
        default_ui_state.batch_previous_context_text_count,
        default_ui_state.batch_continue_context_across_queue,
        default_ui_state.batch_terminology_memory,
        default_ui_state.batch_glossary_file,
    ]


def handle_provider_change(
    provider: str,
    ocr_method: str = "LLM",
    use_custom_sampling: bool = True,
    opencode_tier: str | None = None,
):
    """Handles changes in the provider selector."""
    return utils.update_translation_ui(
        provider, ocr_method, use_custom_sampling, opencode_tier
    )


def handle_opencode_tier_change(
    opencode_tier: str,
    current_model: str | None,
    current_temp: float,
    use_custom_sampling: bool = True,
    ocr_method: str = "LLM",
):
    """Handles switching between OpenCode Zen and OpenCode Go endpoint tiers."""
    is_go = "go" in (opencode_tier or "").lower()
    tier_key = "go" if is_go else "zen"

    saved_settings = settings_manager.get_saved_settings()
    provider_models_dict = saved_settings.get(
        "provider_models", settings_manager.DEFAULT_SETTINGS["provider_models"]
    )

    cached_models = utils.OPENCODE_MODEL_CACHE.get(tier_key) or []
    if ocr_method == "LLM":
        available_choices = [
            m for m in cached_models if is_opencode_multimodal_model(m)
        ]
    else:
        available_choices = list(cached_models)

    remembered_model = provider_models_dict.get("OpenCode")
    selected_model = (
        remembered_model
        if remembered_model in available_choices
        else (
            available_choices[0]
            if available_choices
            else (remembered_model or current_model)
        )
    )

    model_update = gr.update(
        choices=available_choices
        if available_choices
        else ([selected_model] if selected_model else []),
        value=selected_model,
    )
    param_updates = utils.update_params_for_model(
        "OpenCode", selected_model, current_temp, use_custom_sampling
    )

    return (model_update, *param_updates)


def handle_output_format_change(output_format_value: str):
    """Handles changes in the output format radio button."""
    is_jpeg = output_format_value == "jpeg"
    is_png = output_format_value == "png"

    jpeg_interactive = not is_png
    png_interactive = not is_jpeg

    return gr.update(interactive=jpeg_interactive), gr.update(
        interactive=png_interactive
    )


def handle_refresh_resources_click(fonts_base_dir: Path):
    """Callback for the 'Refresh Models / Fonts' button."""
    return utils.refresh_models_and_fonts(fonts_base_dir)


def handle_unload_models_click():
    """Callback for the 'Unload Models' button."""
    try:
        from core.ml.model_manager import get_model_manager

        model_manager = get_model_manager()
        model_manager.unload_all()
        gr.Info("All models unloaded from memory successfully.")
    except Exception as e:
        gr.Warning(f"Error unloading models: {e!s}")


def handle_model_change(
    provider: str,
    model_name: str | None,
    current_temp: float,
    use_custom_sampling: bool = True,
    current_service_tier: str | None = None,
):
    """Handles changes in the model name dropdown."""
    return utils.update_params_for_model(
        provider, model_name, current_temp, use_custom_sampling, current_service_tier
    )


def handle_reasoning_effort_change(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None,
    use_custom_sampling: bool = True,
):
    """Updates temp/top_p slider interactivity when reasoning effort changes."""
    temp_ok, top_p_ok, top_k_ok = utils.get_sampling_slider_interactivity(
        provider,
        model_name,
        reasoning_effort,
        use_custom_sampling=use_custom_sampling,
    )
    visible = utils.is_use_custom_sampling_visible(
        provider, model_name, reasoning_effort
    )
    return (
        gr.update(interactive=temp_ok, visible=visible),
        gr.update(interactive=top_p_ok, visible=visible),
        gr.update(interactive=top_k_ok, visible=visible),
        gr.update(visible=visible),
    )


def handle_use_custom_sampling_change(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None,
    use_custom_sampling: bool,
):
    """Updates sampling slider interactivity when custom sampling is toggled."""
    return handle_reasoning_effort_change(
        provider, model_name, reasoning_effort, use_custom_sampling
    )[:3]


def handle_osb_api_provider_change(
    provider: str,
    current_model: str | None = None,
):
    """Handles changes in the OSB API inpainting provider selector."""
    return utils.update_osb_api_provider_ui(provider, current_model=current_model)


def handle_app_load(
    provider: str,
    url: str,
    key: str | None,
    opencode_tier: str | None = None,
    opencode_key: str | None = None,
    ocr_method: str = "LLM",
    osb_inpainting_method: str = "lama_manga",
    osb_api_provider: str = "Google",
):
    """Callback for the app.load event to fetch dynamic models."""
    translation_model_update = utils.initial_dynamic_fetch(
        provider,
        url,
        key,
        opencode_tier=opencode_tier,
        opencode_key=opencode_key,
        ocr_method=ocr_method,
    )
    osb_api_model_update = (
        utils.fetch_and_update_openrouter_image_models()
        if osb_inpainting_method == "api" and osb_api_provider == "OpenRouter"
        else gr.update()
    )
    return translation_model_update, osb_api_model_update


def update_process_buttons(
    queue_items: list[dict[str, Any]] | None = None,
    selected_idx: int | None = None,
    *,
    processing: bool,
    button_text_processing: str,
    button_text_idle: str,
):
    """Toggle visibility and interactivity of processing and queue buttons."""
    up_upd, down_upd, remove_upd, clear_upd = _queue_button_updates(
        queue_items or [], selected_idx, processing=processing
    )
    return (
        gr.update(
            interactive=not processing,
            value=button_text_processing if processing else button_text_idle,
        ),
        gr.update(visible=not processing),  # Clear button
        gr.update(visible=processing),  # Cancel button
        # Also update the other tab's buttons to prevent concurrent runs
        gr.update(interactive=not processing),
        gr.update(visible=not processing),
        gr.update(visible=processing),
        gr.update(interactive=not processing),  # Add to Queue button
        up_upd,
        down_upd,
        remove_upd,
        clear_upd,
    )


def cancel_process():
    """Signal that the current process should be cancelled."""
    cancellation.cancel_active()


def handle_thresholding_change(use_otsu_threshold: bool):
    """Handles changes in the Otsu thresholding checkbox to enable/disable thresholding_value slider."""
    return gr.update(interactive=not use_otsu_threshold)


def handle_text_layout_language_change(
    output_language: str,
    batch_output_language: str,
):
    """Enable/disable Text Layout hyphenation controls for the target language(s).

    Gradio checkboxes do not grey out clearly when only interactive=False, so when
    long-word breaking is irrelevant the checkbox is forced off. When it becomes
    relevant again, restore from saved config (same pattern as OCR-gated checkboxes
    in handle_ocr_method_change).
    """
    saved_settings = settings_manager.get_saved_settings()
    restored_hyphenate = saved_settings.get("hyphenate_before_scaling", True)
    flags = text_layout_control_interactivity(
        output_language, batch_output_language, restored_hyphenate
    )
    hyphenate_relevant = flags["hyphenate_before_scaling"]
    hyphenate_value = restored_hyphenate if hyphenate_relevant else False
    return (
        gr.update(interactive=hyphenate_relevant, value=hyphenate_value),
        gr.update(interactive=flags["hyphenation_min_word_length"]),
    )


def handle_hyphenation_change(
    hyphenate_before_scaling: bool,
    output_language: str,
    batch_output_language: str,
):
    """Enable/disable the min word length slider from checkbox + target language(s)."""
    flags = text_layout_control_interactivity(
        output_language, batch_output_language, hyphenate_before_scaling
    )
    return gr.update(interactive=flags["hyphenation_min_word_length"])


def handle_cleaning_only_change(cleaning_only: bool):
    """Handles changes in the cleaning-only checkbox to disable upscaling-only and test mode if enabled."""
    return (
        gr.update(
            interactive=not cleaning_only, value=False if cleaning_only else None
        ),
        gr.update(
            interactive=not cleaning_only, value=False if cleaning_only else None
        ),
    )


def handle_upscaling_only_change(upscaling_only: bool):
    """Handles changes in the upscaling-only checkbox to disable cleaning-only and test mode if enabled."""
    return (
        gr.update(
            interactive=not upscaling_only, value=False if upscaling_only else None
        ),
        gr.update(
            interactive=not upscaling_only, value=False if upscaling_only else None
        ),
    )


def handle_test_mode_change(test_mode: bool):
    """Handles changes in the test mode checkbox to disable cleaning-only and upscaling-only if enabled."""
    return (
        gr.update(interactive=not test_mode, value=False if test_mode else None),
        gr.update(interactive=not test_mode, value=False if test_mode else None),
    )


def handle_conjoined_detection_change(_conjoined_detection: bool):
    """Handles changes in the conjoined detection checkbox to clear SAM cache."""
    from core.caching import get_cache

    cache = get_cache()
    cache.clear_sam_cache()
    return gr.update(interactive=_conjoined_detection)


def handle_luminance_correction_change(_enabled: bool):
    """Handles changes in the flux luminance correction checkbox to clear inpaint cache."""
    from core.caching import get_cache

    cache = get_cache()
    cache.clear_inpaint_cache()


_STATIC_MODEL_PROVIDERS = (
    "Z.ai",
    "Moonshot AI",
    "Xiaomi MiMo",
    "Meta Model",
    "QwenCloud",
    "DeepSeek",
)
_VISION_MODEL_FILTERS = {
    "Z.ai": is_zai_vision_model,
    "Xiaomi MiMo": is_mimo_multimodal_model,
    "DeepSeek": is_deepseek_vision_model,
}


def _ocr_method_model_update(
    provider: str,
    ocr_method: str,
    current_model: str | None,
    openai_compatible_url: str,
    openai_compatible_api_key: str | None,
    opencode_tier: str | None,
    opencode_api_key: str | None,
):
    """Refreshes the model dropdown for a provider after the OCR method changes."""
    text_only = ocr_method in (
        "baberu-ocr",
        "hayai-ocr-v2.5-nova",
        "manga-ocr",
        "paddleocr-vl-1.6",
    )

    if provider == "OpenRouter":
        return utils.fetch_and_update_openrouter_models(
            ocr_method="manga-ocr" if text_only else "LLM",
            current_model=current_model,
        )
    if provider == "OpenAI-Compatible":
        return utils.fetch_and_update_compatible_models(
            openai_compatible_url, openai_compatible_api_key, current_model
        )
    if provider == "OpenCode":
        saved_settings = settings_manager.get_saved_settings()
        tier = opencode_tier or saved_settings.get("opencode_tier") or "zen"
        key = opencode_api_key or saved_settings.get("opencode_api_key") or ""
        return utils.fetch_and_update_opencode_models(
            tier=tier,
            api_key=key,
            current_model=current_model,
            ocr_method=ocr_method,
        )
    if provider not in _STATIC_MODEL_PROVIDERS:
        return gr.update()

    models = settings_manager.PROVIDER_MODELS.get(provider, [])
    # Text-only OCR modes can use every model; LLM OCR needs vision models
    vision_filter = _VISION_MODEL_FILTERS.get(provider)
    if vision_filter and not text_only:
        models = [m for m in models if vision_filter(m)]
    provider_models_dict = settings_manager.get_saved_settings().get(
        "provider_models", settings_manager.DEFAULT_SETTINGS["provider_models"]
    )
    remembered_model = provider_models_dict.get(provider)
    selected_model = (
        remembered_model
        if remembered_model in models
        else (models[0] if models else None)
    )
    return gr.update(choices=models, value=selected_model)


def _text_only_ocr_control_updates() -> list:
    """Disables the image-dependent controls when OCR runs locally (text-only mode)."""
    return [
        gr.update(value=False, interactive=False),
        gr.update(value=0, interactive=False),
        gr.update(),
        # Disable code execution checkbox (Gemini 3+ only, disabled in text-only mode)
        gr.update(value=False, interactive=False),
        gr.update(interactive=False),
        # Disable media resolution dropdowns (no images sent to LLM in text-only mode)
        gr.update(interactive=False),
        gr.update(interactive=False),
        gr.update(interactive=False),
    ]


def handle_ocr_method_change(
    ocr_method: str,
    input_language: str,
    original_language_state: str,
    batch_input_language: str,
    batch_original_language_state: str,
    provider: str,
    current_model: str | None,
    openai_compatible_url: str,
    openai_compatible_api_key: str | None,
    opencode_tier: str | None = None,
    opencode_api_key: str | None = None,
):
    """Handles changes in OCR method selection."""
    import gradio as gr

    from . import layout, utils

    updates = []

    available_providers = utils.get_available_providers(ocr_method)
    current_provider = (
        provider
        if provider in available_providers
        else available_providers[0]
        if available_providers
        else "Google"
    )
    provider_selector_update = gr.update(
        choices=available_providers, value=current_provider
    )
    updates.append(provider_selector_update)

    if ocr_method == "manga-ocr":
        if input_language != "Japanese":
            saved_language = input_language
        else:
            saved_language = original_language_state

        updates.append(
            gr.update(value="Japanese", choices=["Japanese"], interactive=False)
        )
        updates.append(saved_language)

        if batch_input_language != "Japanese":
            batch_saved_language = batch_input_language
        else:
            batch_saved_language = batch_original_language_state

        updates.append(
            gr.update(value="Japanese", choices=["Japanese"], interactive=False)
        )
        updates.append(batch_saved_language)

        updates.extend(_text_only_ocr_control_updates())
    elif ocr_method in ("hayai-ocr-v2.5-nova", "baberu-ocr", "paddleocr-vl-1.6"):
        if ocr_method == "hayai-ocr-v2.5-nova":
            supported_langs = layout.HAYAI_OCR_LANGUAGES
        elif ocr_method == "baberu-ocr":
            supported_langs = layout.BABERU_OCR_LANGUAGES
        else:
            supported_langs = layout.PADDLE_OCR_VL_LANGUAGES

        if input_language in supported_langs:
            saved_language = original_language_state
            selected_lang = input_language
        else:
            saved_language = input_language
            selected_lang = (
                "Japanese" if "Japanese" in supported_langs else supported_langs[0]
            )

        updates.append(
            gr.update(value=selected_lang, choices=supported_langs, interactive=True)
        )
        updates.append(saved_language)

        if batch_input_language in supported_langs:
            batch_saved_language = batch_original_language_state
            batch_selected_lang = batch_input_language
        else:
            batch_saved_language = batch_input_language
            batch_selected_lang = (
                "Japanese" if "Japanese" in supported_langs else supported_langs[0]
            )

        updates.append(
            gr.update(
                value=batch_selected_lang,
                choices=supported_langs,
                interactive=True,
            )
        )
        updates.append(batch_saved_language)

        updates.extend(_text_only_ocr_control_updates())
    else:
        restored_language = (
            original_language_state if original_language_state else input_language
        )
        updates.append(
            gr.update(
                value=restored_language,
                choices=layout.SOURCE_LANGUAGES,
                interactive=True,
            )
        )
        updates.append(original_language_state)

        batch_restored_language = (
            batch_original_language_state
            if batch_original_language_state
            else batch_input_language
        )
        updates.append(
            gr.update(
                value=batch_restored_language,
                choices=layout.SOURCE_LANGUAGES,
                interactive=True,
            )
        )
        updates.append(batch_original_language_state)

        saved_settings = settings_manager.get_saved_settings()
        restored_send_full_page_context = saved_settings.get(
            "send_full_page_context", True
        )
        updates.append(
            gr.update(value=restored_send_full_page_context, interactive=True)
        )
        restored_previous_context_count = saved_settings.get(
            "batch_previous_context_image_count", 0
        )
        updates.append(
            gr.update(
                value=(
                    restored_previous_context_count
                    if restored_send_full_page_context
                    else 0
                ),
                interactive=restored_send_full_page_context,
            )
        )
        restored_whiteout = saved_settings.get("whiteout_conjoined_bubbles", True)
        updates.append(gr.update(value=restored_whiteout, interactive=True))
        updates.append(gr.update(interactive=True))
        updates.append(gr.update(interactive=True))
        updates.append(gr.update(interactive=True))
        updates.append(gr.update(interactive=True))
        updates.append(gr.update(interactive=True))

    updates.append(
        _ocr_method_model_update(
            current_provider,
            ocr_method,
            current_model,
            openai_compatible_url,
            openai_compatible_api_key,
            opencode_tier,
            opencode_api_key,
        )
    )
    updates.append(current_provider)

    return updates


def handle_translation_mode_change(translation_mode: str, current_ocr_method: str):
    """Handles changes in translation mode to enable/disable OCR method and correction selection."""
    import gradio as gr

    is_two_step = translation_mode == "two-step"
    if translation_mode == "one-step":
        if current_ocr_method in (
            "baberu-ocr",
            "hayai-ocr-v2.5-nova",
            "manga-ocr",
            "paddleocr-vl-1.6",
        ):
            ocr_update = gr.update(value="LLM", interactive=False)
        else:
            ocr_update = gr.update(interactive=False)
    else:
        ocr_update = gr.update(interactive=True)

    ocr_correction_update = gr.update(visible=is_two_step)
    return ocr_update, ocr_correction_update
