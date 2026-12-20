import base64
import functools
import io
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from core.terminology import GLOSSARY_DIR
from core.text.text_processing import text_layout_control_interactivity
from utils.model_metadata import (
    FLUX_SDCPP_DIFFUSION_QUANTS,
    FLUX_SDCPP_TEXT_ENCODER_QUANTS,
    KLEIN_PIPELINE_METHODS,
    NO_WEB_SEARCH_PROVIDERS,
    flux_method_backends,
    flux_sdcpp_diffusion_quants,
    flux_sdcpp_text_encoder_default,
    flux_sdcpp_text_encoder_quants,
    flux_sdcpp_valid_diffusion_quant,
    flux_sdcpp_valid_text_encoder_quant,
    flux_sdnq_quants,
    flux_sdnq_valid_quant,
    flux_steps_fixed,
    flux_steps_range,
    flux_valid_backend,
)

from . import callbacks, settings_manager, utils


def _glossary_choices() -> list[tuple[str, str]]:
    files = sorted(
        GLOSSARY_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return [("New", ""), *((p.name, str(p)) for p in files)]


_ALPHABETICAL_LANGUAGES = [
    "Afrikaans",
    "Albanian",
    "Arabic",
    "Armenian",
    "Bengali",
    "Bosnian",
    "Bulgarian",
    "Catalan",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "Croatian",
    "Czech",
    "Danish",
    "Dutch",
    "English",
    "Estonian",
    "Persian (Farsi)",
    "Finnish",
    "French",
    "Galician",
    "Georgian",
    "German",
    "Greek",
    "Gujarati",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Icelandic",
    "Indonesian",
    "Italian",
    "Japanese",
    "Kannada",
    "Korean",
    "Latvian",
    "Lithuanian",
    "Malay",
    "Marathi",
    "Norwegian",
    "Polish",
    "Portuguese",
    "Punjabi",
    "Romanian",
    "Russian",
    "Serbian (Cyrillic)",
    "Serbian (Latin)",
    "Slovak",
    "Slovenian",
    "Spanish",
    "Swahili",
    "Swedish",
    "Tamil",
    "Telugu",
    "Thai",
    "Filipino (Tagalog)",
    "Turkish",
    "Ukrainian",
    "Urdu",
    "Uzbek",
    "Vietnamese",
    "Welsh",
]

SOURCE_LANGUAGES = [
    "Japanese",
    "Korean",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
] + [
    lang
    for lang in _ALPHABETICAL_LANGUAGES
    if lang
    not in ["Japanese", "Korean", "Chinese (Simplified)", "Chinese (Traditional)"]
]

TARGET_LANGUAGES = ["English"] + [
    lang for lang in _ALPHABETICAL_LANGUAGES if lang != "English"
]

# Languages supported by PaddleOCR-VL-1.6 (53 of the 59 in _ALPHABETICAL_LANGUAGES)
_PADDLE_OCR_VL_UNSUPPORTED = frozenset(
    ["Armenian", "Georgian", "Gujarati", "Hebrew", "Kannada", "Punjabi"]
)
PADDLE_OCR_VL_LANGUAGES = [
    lang for lang in _ALPHABETICAL_LANGUAGES if lang not in _PADDLE_OCR_VL_UNSUPPORTED
]

HAYAI_OCR_LANGUAGES = [
    "Japanese",
    "Korean",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "English",
]

BABERU_OCR_LANGUAGES = [
    "Japanese",
    "Chinese (Simplified)",
    "Chinese (Traditional)",
    "English",
]


def get_ocr_language_config(
    ocr_method: str, saved_lang: str
) -> tuple[list[str], str, bool]:
    """Return (choices, selected_value, interactive) for Source Language given ocr_method."""
    if ocr_method == "manga-ocr":
        return ["Japanese"], "Japanese", False
    if ocr_method == "hayai-ocr-v2.5-nova":
        choices = HAYAI_OCR_LANGUAGES
    elif ocr_method == "baberu-ocr":
        choices = BABERU_OCR_LANGUAGES
    elif ocr_method == "paddleocr-vl-1.6":
        choices = PADDLE_OCR_VL_LANGUAGES
    else:
        return SOURCE_LANGUAGES, saved_lang, True
    value = (
        saved_lang
        if saved_lang in choices
        else ("Japanese" if "Japanese" in choices else choices[0])
    )
    return choices, value, True


LOCAL_OCR_METHODS = (
    "baberu-ocr",
    "hayai-ocr-v2.5-nova",
    "manga-ocr",
    "paddleocr-vl-1.6",
)
OCR_METHODS = ["LLM", *LOCAL_OCR_METHODS]

js_credits = """
    const footer = document.querySelector('footer');
    if (footer) {
        if (footer.parentNode.querySelector('.mangatl-credits')) {
            return;
        }
        const newContent = document.createElement('div');
        newContent.className = 'mangatl-credits';
        newContent.innerHTML = 'made by <a href="https://github.com/meangrinch">grinnch</a> with ❤️';

        newContent.style.textAlign = 'center';
        newContent.style.paddingTop = '50px';
        newContent.style.color = 'lightgray';

        const link = newContent.querySelector('a');
        if (link) {
            link.style.color = 'gray';
            link.style.textDecoration = 'underline';
        }

        footer.parentNode.insertBefore(newContent, footer);
    }
"""

js_status_fade = """
() => {
    const statusElement = document.getElementById('config_status_message');

    if (statusElement) {
        if (statusElement && statusElement.textContent.trim() !== "") {
            clearTimeout(statusElement.fadeTimer);
            clearTimeout(statusElement.resetTimer);

            statusElement.style.display = 'block';
            statusElement.style.transition = 'none';
            statusElement.style.opacity = '1';

            const fadeDelay = 6000;
            const fadeDuration = 1000;

            statusElement.fadeTimer = setTimeout(() => {
                statusElement.style.transition = `opacity ${fadeDuration}ms ease-out`;
                statusElement.style.opacity = '0';

                statusElement.resetTimer = setTimeout(() => {
                    statusElement.style.display = 'none';
                    statusElement.style.opacity = '1';
                    statusElement.style.transition = 'none';
                }, fadeDuration);

            }, fadeDelay);
        } else {
            statusElement.style.display = 'none';
        }
    }
}
"""

js_refresh_button_reset = """
() => {
    setTimeout(() => {
        const refreshButton = document.querySelector('.config-refresh-button button');
         if (refreshButton) {
            refreshButton.textContent = 'Refresh Models / Fonts';
            refreshButton.disabled = false;
        }
    }, 100); // Small delay to ensure Gradio update cycle completes
}
"""

js_refresh_button_processing = """
() => {
    const refreshButton = document.querySelector('.config-refresh-button button');
    if (refreshButton) {
        refreshButton.textContent = 'Refreshing...';
        refreshButton.disabled = true;
    }
    return []; // Required for JS function input/output
}
"""


js_reset_status_height = """
() => {
    setTimeout(() => {
        const ids = ['#translator_status_message textarea', '#batch_status_message textarea'];
        ids.forEach(selector => {
            const el = document.querySelector(selector);
            if (el) {
                el.style.height = '';
                el.style.removeProperty('height');
            }
        });
    }, 100);
}
"""


APP_ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "icon.png"
FAVICON_PATH = APP_ICON_PATH.with_name("icon-192.png")


def _get_icon_data_uri(path: Path, size: int | None = None) -> str:
    if not path.is_file():
        return ""
    if size:
        img = Image.open(path)
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        raw = buf.getvalue()
    else:
        raw = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('utf-8')}"


def _get_app_header_html() -> str:
    data_uri = _get_icon_data_uri(APP_ICON_PATH, size=128)
    icon_img = (
        f'<img src="{data_uri}" alt="MangaTranslator Icon" class="mangatranslator-logo" />'
        if data_uri
        else ""
    )
    return (
        f'<div class="mangatranslator-header">{icon_img}'
        f'<h1 class="mangatranslator-title">MangaTranslator</h1></div>'
    )


def get_launch_kwargs() -> dict[str, Any]:
    """Page-level options that Gradio 6 takes in launch() instead of gr.Blocks()."""
    return {
        # Gradio 6's bundled Source Sans Pro SemiBold lacks most glyphs, so load it
        # from Google Fonts like Gradio 5 did; a bare Font stops Gradio declaring the local file.
        "theme": gr.themes.Default(
            font=[
                gr.themes.Font("Source Sans Pro"),
                "ui-sans-serif",
                "system-ui",
                "sans-serif",
            ],
        ),
        "head": '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600&display=swap">',
        "js": f"function() {{\n{js_credits}\n}}",
        "css_paths": str(Path(__file__).with_name("style.css")),
    }


def create_layout(
    models_dir: Path, fonts_base_dir: Path, target_device: Any
) -> gr.Blocks:
    """Creates the Gradio UI layout and connects callbacks."""

    with gr.Blocks(title="MangaTranslator") as app:
        gr.HTML(_get_app_header_html(), padding=False)

        font_choices, initial_default_font = utils.get_available_font_packs(
            fonts_base_dir
        )
        saved_settings = settings_manager.get_saved_settings()

        saved_font_pack = saved_settings.get("font_pack")
        default_font = (
            saved_font_pack
            if saved_font_pack in font_choices
            else (initial_default_font if initial_default_font else None)
        )
        batch_saved_font_pack = saved_settings.get("batch_font_pack")
        batch_default_font = (
            batch_saved_font_pack
            if batch_saved_font_pack in font_choices
            else (initial_default_font if initial_default_font else None)
        )

        saved_sfx_font_pack = saved_settings.get("outside_text_sfx_font_pack", "")
        if saved_sfx_font_pack not in (["", *font_choices]):
            saved_sfx_font_pack = ""
        saved_narration_font_pack = saved_settings.get(
            "outside_text_narration_font_pack", ""
        )
        if saved_narration_font_pack not in (["", *font_choices]):
            saved_narration_font_pack = ""

        initial_provider = saved_settings.get(
            "provider", settings_manager.DEFAULT_SETTINGS["provider"]
        )
        initial_model_name = saved_settings.get("model_name")

        if initial_provider in {"OpenRouter", "OpenAI-Compatible", "OpenCode"}:
            initial_models_choices = [initial_model_name] if initial_model_name else []
        else:
            initial_models_choices = settings_manager.PROVIDER_MODELS.get(
                initial_provider, []
            )

        saved_max_tokens = saved_settings.get("max_tokens")
        if saved_max_tokens is not None:
            initial_max_tokens = saved_max_tokens
        else:
            is_reasoning = utils.is_reasoning_model(
                initial_provider, initial_model_name
            )
            initial_max_tokens = 32768 if is_reasoning else 4096

        initial_max_tokens_cap = utils.get_max_tokens_cap(
            initial_provider, initial_model_name
        )
        initial_max_tokens_maximum = (
            initial_max_tokens_cap if initial_max_tokens_cap is not None else 63488
        )

        initial_ocr_method = saved_settings.get(
            "ocr_method",
            settings_manager.DEFAULT_SETTINGS.get("ocr_method", "LLM"),
        )
        (
            _init_single_lang_choices,
            _init_single_lang_val,
            _init_single_lang_interactive,
        ) = get_ocr_language_config(
            initial_ocr_method, saved_settings.get("input_language", "Japanese")
        )
        (
            _init_batch_lang_choices,
            _init_batch_lang_val,
            _init_batch_lang_interactive,
        ) = get_ocr_language_config(
            initial_ocr_method, saved_settings.get("batch_input_language", "Japanese")
        )

        with gr.Tabs():
            with gr.TabItem("Translator"):  # noqa: SIM117
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image = gr.Image(
                            type="filepath",
                            label="Upload Image",
                            buttons=["fullscreen"],
                            image_mode=None,
                            elem_id="translator_input_image",
                        )
                        font_dropdown = gr.Dropdown(
                            choices=font_choices,
                            label="Text Font",
                            value=default_font,
                            filterable=False,
                        )
                        with gr.Accordion("Translation Settings", open=True):
                            # Hidden state to store original language selection before manga-ocr forces Japanese
                            original_language_state = gr.State(
                                value=saved_settings.get("input_language", "Japanese")
                            )
                            input_language = gr.Dropdown(
                                _init_single_lang_choices,
                                label="Source Language",
                                value=_init_single_lang_val,
                                interactive=_init_single_lang_interactive,
                                allow_custom_value=True,
                            )
                            output_language = gr.Dropdown(
                                TARGET_LANGUAGES,
                                label="Target Language",
                                value=saved_settings.get("output_language", "English"),
                                allow_custom_value=True,
                            )
                            reading_direction = gr.Radio(
                                choices=["rtl", "ltr"],
                                label="Reading Direction",
                                value=saved_settings.get("reading_direction", "rtl"),
                                info="Order for sorting bubbles (rtl=Manga, ltr=Manhwa/Manhua/Comic).",
                                elem_id="translator_reading_direction",
                            )
                            ero_doujinshi_mode = gr.Checkbox(
                                label="Ero-doujinshi Mode",
                                value=bool(
                                    saved_settings.get("ero_doujinshi_mode", False)
                                ),
                                info="Optimize translation for 18+ content. Uses more tokens, but may reduce refusals.",
                                elem_id="translator_ero_doujinshi_mode",
                            )
                        special_instructions = gr.Textbox(
                            label="Special Instructions",
                            placeholder="Give the LLM optional context, formatting instructions, etc.",
                            value=saved_settings.get("special_instructions", ""),
                            lines=1,
                            max_lines=10,
                            elem_id="translator_special_instructions",
                        )
                        overlap_llm_with_inpaint = gr.Checkbox(
                            label="Overlap LLM With Inpainting",
                            value=bool(
                                saved_settings.get("overlap_llm_with_inpaint", True)
                            ),
                            info="Run LLM translation concurrently with inpainting.",
                        )
                    with gr.Column(scale=1):
                        output_image = gr.Image(
                            type="pil",
                            label="Translated Image",
                            interactive=False,
                            buttons=["download", "fullscreen"],
                            elem_id="translator_output_image",
                        )
                        output_gallery = gr.Gallery(
                            label="Translated Strip Sections",
                            show_label=True,
                            visible=False,
                            columns=4,
                            fit_columns=False,
                            height="auto",
                            object_fit="contain",
                            buttons=["download", "download_all", "fullscreen"],
                            elem_id="translator_output_gallery",
                        )
                        status_message = gr.Textbox(
                            label="Status",
                            interactive=False,
                            elem_id="translator_status_message",
                        )
                        with gr.Row():
                            translate_button = gr.Button("Translate", variant="primary")
                            clear_button = gr.Button("Clear")
                            cancel_button = gr.Button(
                                "Cancel", variant="stop", visible=False
                            )

            with gr.TabItem("Batch"):  # noqa: SIM117
                with gr.Row():
                    with gr.Column(scale=1):
                        input_files = gr.File(
                            label="Upload Images or Folder",
                            file_count="directory",
                            file_types=["image"],
                            type="filepath",
                        )
                        input_zip = gr.File(
                            label="Upload ZIP/CBZ Archive(s) (preserves directory structure) or failed_paths.txt",
                            file_count="multiple",
                            file_types=[".zip", ".cbz", ".txt"],
                            type="filepath",
                        )
                        batch_add_queue_button = gr.Button(
                            "Add to Queue",
                            variant="secondary",
                            elem_id="batch_add_queue_button",
                        )
                        batch_queue_state = gr.State(value=[])
                        batch_queue_selected_idx = gr.State(value=None)
                        batch_font_dropdown = gr.Dropdown(
                            choices=font_choices,
                            label="Text Font",
                            value=batch_default_font,
                            filterable=False,
                        )
                        with gr.Accordion("Translation Settings", open=True):
                            # Hidden state to store original language selection before manga-ocr forces Japanese
                            batch_original_language_state = gr.State(
                                value=saved_settings.get(
                                    "batch_input_language", "Japanese"
                                )
                            )
                            batch_input_language = gr.Dropdown(
                                _init_batch_lang_choices,
                                label="Source Language",
                                value=_init_batch_lang_val,
                                interactive=_init_batch_lang_interactive,
                                allow_custom_value=True,
                            )
                            batch_output_language = gr.Dropdown(
                                TARGET_LANGUAGES,
                                label="Target Language",
                                value=saved_settings.get(
                                    "batch_output_language", "English"
                                ),
                                allow_custom_value=True,
                            )
                            batch_reading_direction = gr.Radio(
                                choices=["rtl", "ltr"],
                                label="Reading Direction",
                                value=saved_settings.get(
                                    "batch_reading_direction", "rtl"
                                ),
                                info="Order for sorting bubbles (rtl=Manga, ltr=Manhwa/Manhua/Comic).",
                                elem_id="batch_reading_direction",
                            )
                            batch_ero_doujinshi_mode = gr.Checkbox(
                                label="Ero-doujinshi Mode",
                                value=bool(
                                    saved_settings.get(
                                        "batch_ero_doujinshi_mode", False
                                    )
                                ),
                                info="Optimize translation for 18+ content. Uses more tokens, but may reduce refusals.",
                                elem_id="batch_ero_doujinshi_mode",
                            )
                        with gr.Accordion("Instructions & Terminology", open=True):
                            batch_special_instructions = gr.Textbox(
                                label="Special Instructions",
                                placeholder="Give the LLM optional context, formatting instructions, etc.",
                                value=saved_settings.get(
                                    "batch_special_instructions", ""
                                ),
                                lines=1,
                                max_lines=10,
                                elem_id="batch_special_instructions",
                            )
                            batch_terminology_memory = gr.Checkbox(
                                label="Terminology Memory",
                                value=bool(
                                    saved_settings.get("batch_terminology_memory", True)
                                ),
                                info=(
                                    "Keeps character names, places, and other "
                                    "recurring terms in a glossary so they're "
                                    "translated the same way on every page."
                                ),
                            )
                            batch_glossary_file = gr.Dropdown(
                                _glossary_choices(),
                                label="Glossary File",
                                value="",
                                allow_custom_value=True,
                                info=(
                                    "To continue a series, pick the previous "
                                    "chapter's glossary or paste a path. New "
                                    "glossaries are saved in output/.glossary."
                                ),
                                visible=bool(
                                    saved_settings.get("batch_terminology_memory", True)
                                ),
                            )
                        batch_parallel_requests = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=int(saved_settings.get("batch_parallel_requests", 1)),
                            step=1,
                            label="Parallel Requests",
                            info=(
                                "Controls the number of parallel workers, "
                                "one per page. Does not affect translation "
                                "quality. LLM calls only run in parallel when "
                                "Previous Context OCR Text is 0."
                            ),
                        )
                        batch_parallel_within_pages = gr.Checkbox(
                            label="Use Parallel Requests Within Pages",
                            value=bool(
                                saved_settings.get("batch_parallel_within_pages", False)
                            ),
                            info=(
                                "Allows parallel workers to be shared with "
                                "independent inpainting work within each page."
                            ),
                        )
                        batch_overlap_llm_with_inpaint = gr.Checkbox(
                            label="Overlap LLM With Inpainting",
                            value=bool(
                                saved_settings.get(
                                    "batch_overlap_llm_with_inpaint", True
                                )
                            ),
                            info="Run LLM translation concurrently with inpainting.",
                        )
                        batch_previous_context_image_count = gr.Slider(
                            minimum=0,
                            maximum=10,
                            value=int(
                                saved_settings.get(
                                    "batch_previous_context_image_count", 0
                                )
                                if saved_settings.get("send_full_page_context", True)
                                else 0
                            ),
                            step=1,
                            label="Previous Context Images",
                            info=(
                                "Sends up to this many previous source pages "
                                "as visual reference when full-page context is enabled. "
                                "Might improve translation quality."
                            ),
                            interactive=(
                                saved_settings.get("send_full_page_context", True)
                                and saved_settings.get("ocr_method", "LLM") == "LLM"
                            ),
                        )
                        batch_previous_context_text_count = gr.Slider(
                            minimum=0,
                            maximum=50,
                            value=int(
                                saved_settings.get(
                                    "batch_previous_context_text_count", 3
                                )
                            ),
                            step=1,
                            label="Previous Context OCR Text",
                            info=(
                                "Sends up to this many previous pages' OCR text "
                                "transcripts as narrative reference. "
                                "Might improve translation quality."
                            ),
                        )
                        batch_continue_context_across_queue = gr.Checkbox(
                            label="Continue Context Across Queued Batches",
                            value=bool(
                                saved_settings.get(
                                    "batch_continue_context_across_queue", False
                                )
                            ),
                            info=(
                                "Carry previous-page context and the shared glossary "
                                "from each queued batch into the next (for consecutive "
                                "chapters of the same series)."
                            ),
                        )
                        batch_retry_failed_once = gr.Checkbox(
                            label="Retry Failed Images Once",
                            value=bool(
                                saved_settings.get("batch_retry_failed_once", True)
                            ),
                            info=(
                                "Automatically retry each failed image once "
                                "at the very end."
                            ),
                        )
                    with gr.Column(scale=1):
                        batch_output_gallery = gr.Gallery(
                            label="Translated Images",
                            show_label=True,
                            columns=4,
                            fit_columns=False,
                            height="auto",
                            object_fit="contain",
                            buttons=["download", "download_all", "fullscreen"],
                            elem_id="batch_output_gallery",
                        )
                        with gr.Column(
                            visible=False, elem_id="batch_queue_group"
                        ) as batch_queue_group:
                            batch_queue_table = gr.Dataframe(
                                value=None,
                                headers=["#", "Input", "Output Folder", "Status"],
                                datatype=["html", "str", "str", "html"],
                                type="array",
                                label="Processing Queue",
                                interactive=False,
                                max_height=280,
                                wrap=True,
                                buttons=[],
                                column_widths=["9%", "39%", "32%", "20%"],
                                elem_id="batch_queue_table",
                            )
                            with gr.Row(elem_id="batch_queue_actions"):
                                batch_queue_up_button = gr.Button(
                                    "Move Up",
                                    size="sm",
                                    min_width=0,
                                    interactive=False,
                                )
                                batch_queue_down_button = gr.Button(
                                    "Move Down",
                                    size="sm",
                                    min_width=0,
                                    interactive=False,
                                )
                                batch_queue_remove_button = gr.Button(
                                    "Remove",
                                    size="sm",
                                    min_width=0,
                                    interactive=False,
                                    elem_classes=["queue-danger-btn"],
                                )
                                batch_queue_clear_button = gr.Button(
                                    "Clear Queue",
                                    size="sm",
                                    min_width=0,
                                    interactive=False,
                                    elem_classes=["queue-danger-btn"],
                                )
                        batch_status_message = gr.Textbox(
                            label="Status",
                            interactive=False,
                            elem_id="batch_status_message",
                        )
                        with gr.Row():
                            batch_process_button = gr.Button(
                                "Start Batch Translating", variant="primary"
                            )
                            batch_clear_button = gr.Button("Clear")
                            batch_cancel_button = gr.Button(
                                "Cancel", variant="stop", visible=False
                            )

            with gr.TabItem("Config", elem_id="settings-tab-container"):
                config_initial_provider = initial_provider
                config_initial_model_name = initial_model_name
                config_initial_models_choices = initial_models_choices

                with gr.Row(elem_id="config-button-row"):
                    save_config_btn = gr.Button(
                        "Save Config", variant="primary", scale=3
                    )
                    reset_defaults_btn = gr.Button(
                        "Reset Defaults", variant="secondary", scale=1
                    )

                # Assign specific ID for JS targeting
                config_status = gr.Markdown(elem_id="config_status_message")

                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_id="settings-nav"):
                        nav_buttons = []
                        setting_groups = []
                        nav_button_detection = gr.Button(
                            "Detection",
                            elem_classes=["nav-button", "nav-button-selected"],
                        )
                        nav_buttons.append(nav_button_detection)
                        nav_button_cleaning = gr.Button(
                            "Cleaning", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_cleaning)
                        nav_button_translation = gr.Button(
                            "Translation", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_translation)
                        nav_button_rendering = gr.Button(
                            "Rendering", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_rendering)
                        nav_button_outside_text = gr.Button(
                            "OSB Text", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_outside_text)
                        nav_button_output = gr.Button(
                            "Output", elem_classes="nav-button"
                        )
                        nav_buttons.append(nav_button_output)
                        nav_button_other = gr.Button("Other", elem_classes="nav-button")
                        nav_buttons.append(nav_button_other)

                    with gr.Column(scale=4, elem_id="config-content-area"):
                        with gr.Group(
                            visible=True, elem_classes="settings-group"
                        ) as group_detection:
                            gr.Markdown("### Speech Bubble Detection")
                            confidence = gr.Slider(
                                0.1,
                                1.0,
                                value=saved_settings.get("confidence", 0.40),
                                step=0.01,
                                label="Bubble Confidence Threshold",
                                info="Lower values detect more bubbles, but potentially include false positives.",
                            )
                            conjoined_detection_checkbox = gr.Checkbox(
                                value=saved_settings.get("conjoined_detection", True),
                                label="Conjoined Bubble Detection",
                                info=(
                                    "Uses a secondary RT-DETR model to detect and split "
                                    "conjoined speech bubbles into separate bubbles."
                                ),
                            )
                            conjoined_confidence = gr.Slider(
                                0.1,
                                1.0,
                                value=saved_settings.get("conjoined_confidence", 0.65),
                                step=0.05,
                                label="Conjoined Bubble Confidence Threshold",
                                info="Increase to filter out false positives, but may miss some conjoined bubbles.",
                                interactive=saved_settings.get(
                                    "conjoined_detection", True
                                ),
                            )
                            use_panel_sorting_checkbox = gr.Checkbox(
                                value=saved_settings.get("use_panel_sorting", True),
                                label="Use Panel-aware Sorting",
                                info=(
                                    "Use detected panel frames to group and sort speech bubbles "
                                    "within each panel for better reading order accuracy."
                                ),
                            )
                            panel_confidence = gr.Slider(
                                0.05,
                                1.0,
                                value=saved_settings.get("panel_confidence", 0.45),
                                step=0.01,
                                label="Panel Confidence Threshold",
                                info="Increase to filter out false positives, but may miss some panels.",
                                interactive=saved_settings.get(
                                    "use_panel_sorting", True
                                ),
                            )
                            seg_model = gr.Radio(
                                choices=["sam3", "sam2", "rfdetr"],
                                value=saved_settings.get("seg_model", "rfdetr"),
                                label="Segmentation Model",
                                info=(
                                    "Model to use to segment speech bubbles. "
                                    "SAM 3 requires a HF token (shared with 'OSB Text' section)."
                                ),
                            )
                        setting_groups.append(group_detection)

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_cleaning:
                            gr.Markdown("### Mask Cleaning & Refinement")
                            thresholding_value = gr.Slider(
                                0,
                                255,
                                value=saved_settings.get("thresholding_value", 200),
                                step=1,
                                label="Fixed Threshold Value",
                                info=(
                                    "Brightness threshold for text detection. Lower helps clean "
                                    "edge-hugging text, but may thin bubble outlines"
                                ),
                                interactive=not saved_settings.get(
                                    "use_otsu_threshold", False
                                ),
                            )
                            use_otsu_threshold = gr.Checkbox(
                                value=saved_settings.get("use_otsu_threshold", False),
                                label="Force Automatic Thresholding (Otsu)",
                                info=(
                                    "Force Otsu's method for thresholding instead of the fixed value (on all bubbles). "
                                    "Recommended for varied lighting. Used as fallback when the fixed "
                                    "value fails, regardless of set value."
                                ),
                            )
                            auto_threshold = gr.Checkbox(
                                value=saved_settings.get(
                                    "scale_threshold_to_background", True
                                ),
                                label="Scale Threshold to Bubble Background",
                                info=(
                                    "Treat the fixed value as calibrated for pure-white bubbles and "
                                    "scale it to each bubble's own background, so off-white or gray "
                                    "bubbles are cleaned like white ones. Ignored when Otsu is forced."
                                ),
                            )
                            roi_shrink_px = gr.Slider(
                                0,
                                10,
                                value=saved_settings.get("roi_shrink_px", 5),
                                step=1,
                                label="Shrink Threshold ROI (px)",
                                info=(
                                    "Shrink the threshold ROI inward by N pixels before fill. "
                                    "Lower helps clean edge-hugging text; higher preserves outlines."
                                ),
                            )
                            _text_segmentation = saved_settings.get(
                                "text_segmentation", True
                            )
                            text_segmentation = gr.Checkbox(
                                value=_text_segmentation,
                                label="Use Text Segmentation Model",
                                info=(
                                    "Use SAM-TS-L to generate glyph-level masks of the text to "
                                    "erase letters that touch bubble outlines, clamp OSB inpainting "
                                    "to only the letters, and improve OSB tilt detection. Disable "
                                    "if text outlines fail to get cleaned properly."
                                ),
                            )

                        setting_groups.append(group_cleaning)

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_translation:
                            gr.Markdown("### OCR & Translation")
                            config_translation_mode = gr.Radio(
                                choices=["one-step", "two-step"],
                                label="Translation Mode",
                                value=saved_settings.get(
                                    "translation_mode",
                                    settings_manager.DEFAULT_SETTINGS[
                                        "translation_mode"
                                    ],
                                ),
                                info=(
                                    "Determines whether to perform OCR and translation together or separately. "
                                    "'two-step' might improve translation quality for less-capable LLMs."
                                ),
                                elem_id="config_translation_mode",
                            )
                            initial_ocr_method = saved_settings.get(
                                "ocr_method",
                                settings_manager.DEFAULT_SETTINGS.get(
                                    "ocr_method", "LLM"
                                ),
                            )
                            ocr_method_radio = gr.Radio(
                                choices=OCR_METHODS,
                                label="OCR Method",
                                value=initial_ocr_method,
                                info=(
                                    "Determines whether to use a vision-capable LLM or a local OCR model for OCR. "
                                    "Local OCR options enable text-only LLMs for translation "
                                    "and must be used in 'two-step' translation mode."
                                ),
                                elem_id="ocr_method_radio",
                                interactive=saved_settings.get(
                                    "translation_mode",
                                    settings_manager.DEFAULT_SETTINGS[
                                        "translation_mode"
                                    ],
                                )
                                != "one-step",
                            )
                            ocr_correction = gr.Checkbox(
                                label="OCR Correction",
                                value=bool(
                                    saved_settings.get(
                                        "ocr_correction",
                                        settings_manager.DEFAULT_SETTINGS.get(
                                            "ocr_correction", False
                                        ),
                                    )
                                ),
                                info=(
                                    "Instruct the LLM to contextually correct poor OCR during translation."
                                ),
                                elem_id="config_ocr_correction",
                                visible=saved_settings.get(
                                    "translation_mode",
                                    settings_manager.DEFAULT_SETTINGS[
                                        "translation_mode"
                                    ],
                                )
                                == "two-step",
                            )
                            force_cache_translations = gr.Checkbox(
                                label="Force Cache Translations",
                                value=bool(
                                    saved_settings.get(
                                        "force_cache_translations",
                                        settings_manager.DEFAULT_SETTINGS.get(
                                            "force_cache_translations", False
                                        ),
                                    )
                                ),
                                info=(
                                    "Explicitly save and reuse translations from cache, even for non-deterministic sampling."
                                ),
                                elem_id="config_force_cache_translations",
                            )

                            gr.Markdown("### LLM Settings")
                            available_providers = utils.get_available_providers(
                                initial_ocr_method
                            )
                            initial_provider_value = (
                                config_initial_provider
                                if config_initial_provider in available_providers
                                else (
                                    available_providers[0]
                                    if available_providers
                                    else "Google"
                                )
                            )
                            if initial_provider_value != config_initial_provider:
                                config_initial_provider = initial_provider_value
                            provider_selector = gr.Radio(
                                choices=available_providers,
                                label="Translation Provider",
                                value=initial_provider_value,
                                elem_id="provider_selector",
                            )
                            provider_state = gr.State(
                                value=initial_provider_value,
                            )
                            google_api_key = gr.Textbox(
                                label="Google AI Studio API Key",
                                placeholder="Enter Google AI Studio API key (starts with AI... / AQ...)",
                                type="password",
                                value=saved_settings.get("google_api_key", ""),
                                visible=(config_initial_provider == "Google"),
                                elem_id="google_api_key",
                                info="Stored locally. Or set via GOOGLE_API_KEY / GEMINI_API_KEY env var.",
                            )
                            openai_api_key = gr.Textbox(
                                label="OpenAI API Key",
                                placeholder="Enter OpenAI API key (starts with sk-...)",
                                type="password",
                                value=saved_settings.get("openai_api_key", ""),
                                visible=(config_initial_provider == "OpenAI"),
                                elem_id="openai_api_key",
                                info="Stored locally. Or set via OPENAI_API_KEY env var.",
                            )
                            anthropic_api_key = gr.Textbox(
                                label="Anthropic API Key",
                                placeholder="Enter Anthropic API key (starts with sk-ant-...)",
                                type="password",
                                value=saved_settings.get("anthropic_api_key", ""),
                                visible=(config_initial_provider == "Anthropic"),
                                elem_id="anthropic_api_key",
                                info="Stored locally. Or set via ANTHROPIC_API_KEY env var.",
                            )
                            xai_api_key = gr.Textbox(
                                label="SpaceXAI API Key",
                                placeholder="Enter SpaceXAI API key (starts with xai-...)",
                                type="password",
                                value=saved_settings.get("spacexai_api_key", ""),
                                visible=(config_initial_provider == "SpaceXAI"),
                                elem_id="spacexai_api_key",
                                info="Stored locally. Or set via SPACEXAI_API_KEY / XAI_API_KEY env var.",
                            )
                            meta_api_key = gr.Textbox(
                                label="Meta Model API Key",
                                placeholder="Enter Meta Model API key (starts with LLM_...)",
                                type="password",
                                value=saved_settings.get("meta_api_key", ""),
                                visible=(config_initial_provider == "Meta Model"),
                                elem_id="meta_api_key",
                                info="Stored locally. Or set via META_MODEL_API_KEY / META_API_KEY env var.",
                            )
                            deepseek_api_key = gr.Textbox(
                                label="DeepSeek API Key",
                                placeholder="Enter DeepSeek API key (starts with sk-...)",
                                type="password",
                                value=saved_settings.get("deepseek_api_key", ""),
                                visible=(config_initial_provider == "DeepSeek"),
                                elem_id="deepseek_api_key",
                                info="Stored locally. Or set via DEEPSEEK_API_KEY env var.",
                            )
                            zai_api_key = gr.Textbox(
                                label="Z.ai API Key",
                                placeholder="Enter Z.ai API key",
                                type="password",
                                value=saved_settings.get("zai_api_key", ""),
                                visible=(config_initial_provider == "Z.ai"),
                                elem_id="zai_api_key",
                                info="Stored locally. Or set via ZAI_API_KEY env var.",
                            )
                            moonshot_api_key = gr.Textbox(
                                label="Moonshot API Key",
                                placeholder="Enter Moonshot API key (starts with sk-...)",
                                type="password",
                                value=saved_settings.get("moonshot_api_key", ""),
                                visible=(config_initial_provider == "Moonshot AI"),
                                elem_id="moonshot_api_key",
                                info="Stored locally. Or set via MOONSHOT_API_KEY env var.",
                            )
                            mimo_api_key = gr.Textbox(
                                label="Xiaomi MiMo API Key",
                                placeholder="Enter MiMo API key (starts with sk-... or tp-...)",
                                type="password",
                                value=saved_settings.get("mimo_api_key", ""),
                                visible=(config_initial_provider == "Xiaomi MiMo"),
                                elem_id="mimo_api_key",
                                info=(
                                    "Stored locally. Or set via MIMO_API_KEY env var. "
                                    "Pay-as-you-go keys start with sk-; Token Plan keys start with tp-."
                                ),
                            )
                            qwencloud_api_key = gr.Textbox(
                                label="QwenCloud API Key",
                                placeholder="Enter QwenCloud API key (starts with sk-...)",
                                type="password",
                                value=saved_settings.get("qwencloud_api_key", ""),
                                visible=(config_initial_provider == "QwenCloud"),
                                elem_id="qwencloud_api_key",
                                info="Stored locally. Or set via QWENCLOUD_API_KEY / QWEN_API_KEY env var.",
                            )
                            opencode_api_key = gr.Textbox(
                                label="OpenCode API Key",
                                placeholder="Enter OpenCode API key (e.g. sk-..., opencode-...)",
                                type="password",
                                value=saved_settings.get("opencode_api_key", ""),
                                visible=(config_initial_provider == "OpenCode"),
                                elem_id="opencode_api_key",
                                info="Stored locally. Or set via OPENCODE_API_KEY env var.",
                            )
                            opencode_tier = gr.Radio(
                                label="Endpoint Tier",
                                choices=["OpenCode Zen", "OpenCode Go"],
                                value=(
                                    "OpenCode Go"
                                    if (
                                        saved_settings.get("opencode_tier") or ""
                                    ).lower()
                                    == "go"
                                    else "OpenCode Zen"
                                ),
                                visible=(config_initial_provider == "OpenCode"),
                                elem_id="opencode_tier",
                                info="OpenCode Zen (pay-per-use / free models) or OpenCode Go (subscription models).",
                            )
                            openrouter_api_key = gr.Textbox(
                                label="OpenRouter API Key",
                                placeholder="Enter OpenRouter API key (starts with sk-or-...)",
                                type="password",
                                value=saved_settings.get("openrouter_api_key", ""),
                                visible=(config_initial_provider == "OpenRouter"),
                                elem_id="openrouter_api_key",
                                info="Stored locally. Or set via OPENROUTER_API_KEY env var.",
                            )
                            openai_compatible_url_input = gr.Textbox(
                                label="OpenAI-Compatible URL",
                                placeholder="Enter Base URL (e.g., http://localhost:8080/v1 or https://<resource>.openai.azure.com)",
                                type="text",
                                value=saved_settings.get(
                                    "openai_compatible_url",
                                    settings_manager.DEFAULT_SETTINGS[
                                        "openai_compatible_url"
                                    ],
                                ),
                                visible=(
                                    config_initial_provider == "OpenAI-Compatible"
                                ),
                                elem_id="openai_compatible_url_input",
                                info="Base URL of your OpenAI-Compatible endpoint or Azure OpenAI endpoint.",
                            )
                            openai_compatible_api_key_input = gr.Textbox(
                                label="OpenAI-Compatible API Key (Optional)",
                                placeholder="Enter API key if required",
                                type="password",
                                value=saved_settings.get(
                                    "openai_compatible_api_key", ""
                                ),
                                visible=(
                                    config_initial_provider == "OpenAI-Compatible"
                                ),
                                elem_id="openai_compatible_api_key_input",
                                info="Stored locally. Or set via OPENAI_COMPATIBLE_API_KEY env var.",
                            )
                            config_model_name = gr.Dropdown(
                                choices=config_initial_models_choices,
                                label="Model",
                                value=config_initial_model_name,
                                info="Select the translation model for the chosen provider.",
                                elem_id="config_model_name",
                                allow_custom_value=True,
                            )
                            (
                                _initial_reasoning_effort_visible,
                                _initial_reasoning_effort_choices,
                                _initial_reasoning_effort_default,
                            ) = utils.get_reasoning_effort_config(
                                config_initial_provider, config_initial_model_name
                            )

                            _initial_reasoning_effort_value = saved_settings.get(
                                "reasoning_effort"
                            )
                            if _initial_reasoning_effort_value is None or (
                                _initial_reasoning_effort_choices
                                and _initial_reasoning_effort_value
                                not in _initial_reasoning_effort_choices
                            ):
                                _initial_reasoning_effort_value = (
                                    _initial_reasoning_effort_default
                                )
                            elif not _initial_reasoning_effort_choices:
                                _initial_reasoning_effort_value = None

                            _initial_reasoning_effort_info = (
                                utils.get_reasoning_effort_info_text(
                                    config_initial_provider,
                                    config_initial_model_name,
                                    _initial_reasoning_effort_choices,
                                )
                            )

                            _initial_reasoning_effort_label = (
                                utils.get_reasoning_effort_label(
                                    config_initial_provider,
                                    config_initial_model_name,
                                )
                            )

                            reasoning_effort_dropdown = gr.Radio(
                                choices=_initial_reasoning_effort_choices,
                                label=_initial_reasoning_effort_label,
                                value=_initial_reasoning_effort_value,
                                info=_initial_reasoning_effort_info,
                                visible=_initial_reasoning_effort_visible,
                                elem_id="reasoning_effort_dropdown",
                            )

                            # Effort dropdown (Claude Opus/Sonnet 4.6+, Haiku 5.5+, Fable 5+)
                            (
                                _initial_effort_visible,
                                _initial_effort_choices,
                                _initial_effort_default,
                            ) = utils.get_effort_config(
                                config_initial_provider, config_initial_model_name
                            )
                            _initial_effort_value = saved_settings.get("effort")
                            if _initial_effort_value is None or (
                                _initial_effort_choices
                                and _initial_effort_value not in _initial_effort_choices
                            ):
                                _initial_effort_value = _initial_effort_default
                            elif not _initial_effort_choices:
                                _initial_effort_value = None

                            effort_dropdown = gr.Radio(
                                choices=_initial_effort_choices,
                                label="Effort",
                                value=_initial_effort_value,
                                info="Controls token spending eagerness. Opus/Sonnet 4.6+, Haiku 5.5+, Fable 5+ only.",
                                visible=_initial_effort_visible,
                                elem_id="effort_dropdown",
                            )

                            # Verbosity dropdown (GPT-5 and GPT-6 series)
                            (
                                _initial_verbosity_visible,
                                _initial_verbosity_choices,
                                _initial_verbosity_default,
                            ) = utils.get_verbosity_config(
                                config_initial_provider, config_initial_model_name
                            )
                            _initial_verbosity_value = saved_settings.get("verbosity")
                            if _initial_verbosity_value is None or (
                                _initial_verbosity_choices
                                and _initial_verbosity_value
                                not in _initial_verbosity_choices
                            ):
                                _initial_verbosity_value = _initial_verbosity_default
                            elif not _initial_verbosity_choices:
                                _initial_verbosity_value = None

                            verbosity_dropdown = gr.Radio(
                                choices=_initial_verbosity_choices,
                                label="Verbosity",
                                value=_initial_verbosity_value,
                                info="Controls response verbosity. GPT-5 and GPT-6 series.",
                                visible=_initial_verbosity_visible,
                                elem_id="verbosity_dropdown",
                            )

                            (
                                _initial_service_tier_visible,
                                _initial_service_tier_choices,
                                _initial_service_tier_default,
                                _initial_service_tier_info,
                            ) = utils.get_service_tier_config(
                                config_initial_provider, config_initial_model_name
                            )
                            _initial_service_tier_value = saved_settings.get(
                                "service_tier", _initial_service_tier_default
                            )
                            if (
                                _initial_service_tier_choices
                                and _initial_service_tier_value
                                not in _initial_service_tier_choices
                            ):
                                _initial_service_tier_value = (
                                    _initial_service_tier_default
                                )

                            service_tier_dropdown = gr.Radio(
                                choices=_initial_service_tier_choices,
                                label="Service Tier",
                                value=_initial_service_tier_value,
                                info=_initial_service_tier_info,
                                visible=_initial_service_tier_visible,
                                elem_id="service_tier_dropdown",
                            )

                            _initial_enable_web_search_visible = (
                                config_initial_provider not in NO_WEB_SEARCH_PROVIDERS
                            )
                            (
                                _initial_enable_web_search_label,
                                _initial_enable_web_search_info,
                            ) = utils.get_enable_web_search_label_and_info(
                                config_initial_provider
                                if _initial_enable_web_search_visible
                                else "Google"
                            )

                            enable_web_search_checkbox = gr.Checkbox(
                                label=_initial_enable_web_search_label,
                                value=saved_settings.get("enable_web_search", False),
                                info=_initial_enable_web_search_info,
                                visible=_initial_enable_web_search_visible,
                                elem_id="enable_web_search_checkbox",
                            )

                            _initial_enable_code_execution_visible = (
                                utils.is_code_execution_visible(
                                    config_initial_provider,
                                    config_initial_model_name,
                                )
                            )

                            enable_code_execution_checkbox = gr.Checkbox(
                                label="Enable Code Execution with Images",
                                value=saved_settings.get(
                                    "enable_code_execution", False
                                ),
                                info="Allow Gemini 3+ to zoom and inspect image details using code execution.",
                                visible=_initial_enable_code_execution_visible,
                                interactive=initial_ocr_method not in LOCAL_OCR_METHODS,
                                elem_id="enable_code_execution_checkbox",
                            )

                            (
                                _initial_image_detail_visible,
                                _initial_image_detail_choices,
                                _initial_image_detail_default,
                                _initial_image_detail_info,
                            ) = utils.get_image_detail_config(
                                config_initial_provider, config_initial_model_name
                            )
                            _initial_image_detail_value = saved_settings.get(
                                "image_detail", _initial_image_detail_default
                            )
                            if (
                                _initial_image_detail_choices
                                and _initial_image_detail_value
                                not in _initial_image_detail_choices
                            ):
                                _initial_image_detail_value = (
                                    _initial_image_detail_default
                                )

                            image_detail_dropdown = gr.Radio(
                                label="Image Detail",
                                choices=_initial_image_detail_choices,
                                value=_initial_image_detail_value,
                                info=_initial_image_detail_info,
                                visible=_initial_image_detail_visible,
                                interactive=initial_ocr_method not in LOCAL_OCR_METHODS,
                                elem_id="image_detail_dropdown",
                            )

                            # Compute initial visibility for media_resolution (Google/SpaceXAI providers only)
                            _mr_bubbles_visible_init, _, _ = (
                                utils.get_media_resolution_config(
                                    config_initial_provider,
                                    config_initial_model_name,
                                )
                            )
                            _initial_media_resolution_visible = (
                                config_initial_provider == "Google"
                                and not _mr_bubbles_visible_init
                            )
                            initial_media_resolution_value = saved_settings.get(
                                "media_resolution", "auto"
                            )

                            media_resolution_dropdown = gr.Radio(
                                label="Media Resolution",
                                choices=["auto", "high", "medium", "low"],
                                value=initial_media_resolution_value,
                                info="Resolution for Gemini to process bubble/context images.",
                                visible=_initial_media_resolution_visible,
                                elem_id="media_resolution_dropdown",
                            )

                            # Compute initial visibility for Gemini 3 and SpaceXAI specific media resolution options
                            _mr_bubbles_visible, _mr_choices, _mr_info_base = (
                                utils.get_media_resolution_config(
                                    config_initial_provider, config_initial_model_name
                                )
                            )
                            _mr_bubbles_info = _mr_info_base.replace(
                                "process images", "process bubble images"
                            )
                            _mr_context_info = _mr_info_base.replace(
                                "process images", "process context (full page) images"
                            )

                            initial_media_resolution_bubbles_value = saved_settings.get(
                                "media_resolution_bubbles", "auto"
                            )
                            initial_media_resolution_context_value = saved_settings.get(
                                "media_resolution_context", "auto"
                            )

                            media_resolution_bubbles_dropdown = gr.Radio(
                                label="Media Resolution (Bubbles)",
                                choices=_mr_choices,
                                value=initial_media_resolution_bubbles_value,
                                info=_mr_bubbles_info,
                                visible=_mr_bubbles_visible,
                                elem_id="media_resolution_bubbles_dropdown",
                            )

                            media_resolution_context_dropdown = gr.Radio(
                                label="Media Resolution (Context)",
                                choices=_mr_choices,
                                value=initial_media_resolution_context_value,
                                info=_mr_context_info,
                                visible=_mr_bubbles_visible,
                                elem_id="media_resolution_context_dropdown",
                            )

                            initial_use_custom_sampling_value = saved_settings.get(
                                "use_custom_sampling", True
                            )
                            (
                                initial_temp_interactive,
                                initial_top_p_interactive,
                                initial_top_k_interactive,
                            ) = utils.get_sampling_slider_interactivity(
                                config_initial_provider,
                                config_initial_model_name,
                                # The effort the radio shows, not the raw saved one
                                _initial_reasoning_effort_value,
                                use_custom_sampling=initial_use_custom_sampling_value,
                            )
                            initial_use_custom_sampling_visible = (
                                utils.is_use_custom_sampling_visible(
                                    config_initial_provider,
                                    config_initial_model_name,
                                    _initial_reasoning_effort_value,
                                )
                            )

                            use_custom_sampling_checkbox = gr.Checkbox(
                                label="Use Custom Sampling Parameters",
                                value=initial_use_custom_sampling_value,
                                info=(
                                    "Send custom temperature, top-p, and top-k values. "
                                    "Disabling may improve translation quality for some models."
                                ),
                                visible=initial_use_custom_sampling_visible,
                                elem_id="use_custom_sampling_checkbox",
                            )
                            temperature = gr.Slider(
                                0,
                                2.0,
                                value=saved_settings.get("temperature", 0.1),
                                step=0.05,
                                label="Temperature",
                                info="Controls creativity. Lower = deterministic; higher = random.",
                                interactive=initial_temp_interactive,
                                visible=initial_use_custom_sampling_visible,
                                elem_id="config_temperature",
                            )
                            top_p = gr.Slider(
                                0,
                                1,
                                value=saved_settings.get("top_p", 0.95),
                                step=0.05,
                                label="Top P",
                                info="Controls diversity. Lower = focused; higher = random.",
                                interactive=initial_top_p_interactive,
                                visible=initial_use_custom_sampling_visible,
                                elem_id="config_top_p",
                            )
                            top_k = gr.Slider(
                                0,
                                64,
                                value=saved_settings.get("top_k", 64),
                                step=1,
                                label="Top K",
                                info="Limits sampling pool to top K tokens.",
                                interactive=initial_top_k_interactive,
                                visible=initial_use_custom_sampling_visible,
                                elem_id="config_top_k",
                            )
                            max_tokens = gr.Slider(
                                4096,
                                initial_max_tokens_maximum,
                                value=initial_max_tokens,
                                step=1024,
                                label="Max Tokens",
                                info="Maximum number of tokens in the response.",
                                elem_id="config_max_tokens",
                            )

                            gr.Markdown("### Context & Upscaling")
                            send_full_page_context = gr.Checkbox(
                                value=saved_settings.get(
                                    "send_full_page_context", True
                                ),
                                label="Send Full Page to LLM",
                                info=(
                                    "Include full page image as context. Helps most with sound effects. "
                                    "Disable if encountering refusals or to reduce token usage."
                                ),
                                interactive=initial_ocr_method not in LOCAL_OCR_METHODS,
                            )
                            whiteout_conjoined_bubbles = gr.Checkbox(
                                value=saved_settings.get(
                                    "whiteout_conjoined_bubbles", True
                                ),
                                label="White-out Conjoined Bubbles",
                                info=(
                                    "White-out text from neighboring conjoined bubbles to avoid translating "
                                    "the same text multiple times. Disable if encountering issues."
                                ),
                            )
                            upscale_method = gr.Radio(
                                choices=[
                                    ("Model", "model"),
                                    ("Model (Lite)", "model_lite"),
                                    ("LANCZOS", "lanczos"),
                                    ("None", "none"),
                                ],
                                value=saved_settings.get("resize_method", "model_lite"),
                                label="Bubble/Context Resizing Method",
                                info=(
                                    "Method to resize cropped bubble images/full page before sending to LLM/OCR model. "
                                    "Model is best quality, Model (Lite) is slightly worse quality but faster/less "
                                    "memory, LANCZOS (anti-ringing) is softer than the models but fastest/least memory."
                                ),
                            )
                            initial_upscale_method = saved_settings.get(
                                "resize_method", "model_lite"
                            )
                            sliders_interactive = initial_upscale_method != "none"
                            bubble_min_side_pixels = gr.Slider(
                                64,
                                512,
                                value=saved_settings.get("bubble_min_side_pixels", 128),
                                step=16,
                                label="Bubble Min Side Pixels",
                                info=(
                                    "Target minimum side length for speech bubble resizing. "
                                    "Increase for better OCR quality, but may increase token usage."
                                ),
                                elem_id="config_bubble_min_side_pixels",
                                interactive=sliders_interactive,
                            )
                            context_image_max_side_pixels = gr.Slider(
                                512,
                                2560,
                                value=saved_settings.get(
                                    "context_image_max_side_pixels", 1024
                                ),
                                step=128,
                                label="Context Image Max Side Pixels",
                                info=(
                                    "Target maximum side length for full page image resizing. "
                                    "Increase for better OCR quality, but may increase token usage."
                                ),
                                elem_id="config_context_image_max_side_pixels",
                                interactive=sliders_interactive,
                            )
                            osb_min_side_pixels = gr.Slider(
                                64,
                                512,
                                value=saved_settings.get("osb_min_side_pixels", 128),
                                step=16,
                                label="OSB Text Min Side Pixels",
                                info=(
                                    "Target minimum side length for outside speech bubble resizing. "
                                    "Increase for better OCR quality, but may increase token usage."
                                ),
                                elem_id="config_osb_min_side_pixels",
                                interactive=sliders_interactive,
                            )
                        setting_groups.append(group_translation)

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_rendering:
                            gr.Markdown("### Font Rendering")
                            max_font_size = gr.Slider(
                                5,
                                50,
                                value=saved_settings.get("max_font_size", 32),
                                step=1,
                                label="Max Font Size (px)",
                                info="The largest font size the renderer will attempt to use.",
                            )
                            min_font_size = gr.Slider(
                                4,
                                50,
                                value=saved_settings.get("min_font_size", 8),
                                step=1,
                                label="Min Font Size (px)",
                                info="The smallest font size the renderer will attempt to use before giving up.",
                            )
                            auto_font_size = gr.Checkbox(
                                value=saved_settings.get("auto_font_size", True),
                                label="Auto Font Size",
                                info=(
                                    "Match each page's speech bubble and narration box font sizes to "
                                    "their original lettering, within the Min and Max Font Size "
                                    "limits. Disable to use the largest size that fits each box."
                                ),
                            )
                            auto_font_size_scale = gr.Slider(
                                1.0,
                                1.5,
                                value=saved_settings.get("auto_font_size_scale", 1.1),
                                step=0.05,
                                label="Auto Font Size Scale",
                                info=(
                                    "Multiplier applied to the auto-detected font size "
                                    "(still bounded by Min and Max Font Size)."
                                ),
                                visible=saved_settings.get("auto_font_size", True),
                            )
                            line_spacing_mult = gr.Slider(
                                0.5,
                                2.0,
                                value=saved_settings.get("line_spacing_mult", 1.0),
                                step=0.05,
                                label="Line Spacing Multiplier",
                                info="Adjusts the vertical space between lines of text (1.0 = standard).",
                            )
                            use_ligatures = gr.Checkbox(
                                value=saved_settings.get("use_ligatures", False),
                                label="Use Standard Ligatures (e.g., fi, fl)",
                                info="Enables common letter combinations to be rendered as single glyphs "
                                "(must be supported by the font).",
                            )
                            gr.Markdown("### Text Layout")
                            detach_trailing_punctuation = gr.Checkbox(
                                value=saved_settings.get(
                                    "detach_trailing_punctuation", True
                                ),
                                label="Detach Trailing Punctuation",
                                info=(
                                    "Move trailing punctuation clusters onto a new line "
                                    "for better text wrapping."
                                ),
                            )
                            auto_vertical_text = gr.Checkbox(
                                value=saved_settings.get("auto_vertical_text", True),
                                label="Auto Vertical Text for Tall Bubbles",
                                info=(
                                    "Stack short CJK text or ellipses vertically in tall speech bubbles, "
                                    "and fall back to vertical when horizontal text cannot fit."
                                ),
                            )
                            vertical_line_spacing_mult = gr.Slider(
                                0.5,
                                2.0,
                                value=saved_settings.get(
                                    "vertical_line_spacing_mult", 1.0
                                ),
                                step=0.05,
                                label="Vertical Line Spacing Multiplier",
                                info="Adjusts vertical space between lines when text is stacked vertically.",
                                visible=saved_settings.get("auto_vertical_text", True),
                            )
                            vertical_font_size_mult = gr.Slider(
                                0.1,
                                3.0,
                                value=saved_settings.get(
                                    "vertical_font_size_mult", 1.0
                                ),
                                step=0.05,
                                label="Vertical Font Size Multiplier",
                                info="Multiplier for font size when text is stacked vertically.",
                                visible=saved_settings.get("auto_vertical_text", True),
                            )
                            _saved_hyphenate = saved_settings.get(
                                "hyphenate_before_scaling", True
                            )
                            _text_layout_flags = text_layout_control_interactivity(
                                saved_settings.get("output_language", "English"),
                                saved_settings.get("batch_output_language", "English"),
                                _saved_hyphenate,
                            )
                            # Force off when language-irrelevant: checkboxes do not
                            # visually grey out from interactive=False alone.
                            _hyphenate_relevant = _text_layout_flags[
                                "hyphenate_before_scaling"
                            ]
                            _effective_hyphenate = (
                                _saved_hyphenate if _hyphenate_relevant else False
                            )
                            _text_layout_flags = text_layout_control_interactivity(
                                saved_settings.get("output_language", "English"),
                                saved_settings.get("batch_output_language", "English"),
                                _effective_hyphenate,
                            )
                            hyphenate_before_scaling = gr.Checkbox(
                                value=_effective_hyphenate,
                                label="Hyphenate Long Words",
                                info="Try inserting hyphens when wrapping before reducing font size.",
                                interactive=_hyphenate_relevant,
                            )
                            hyphenation_min_word_length = gr.Slider(
                                4,
                                10,
                                value=saved_settings.get(
                                    "hyphenation_min_word_length", 8
                                ),
                                step=1,
                                label="Min Word Length for Hyphenation",
                                info="Minimum word length required for hyphenation.",
                                interactive=_text_layout_flags[
                                    "hyphenation_min_word_length"
                                ],
                            )
                            badness_exponent = gr.Slider(
                                2.0,
                                4.0,
                                value=saved_settings.get("badness_exponent", 3.0),
                                step=0.5,
                                label="Badness Exponent",
                                info="Exponent for line badness calculation in text layout. "
                                "Increase to avoid loose lines.",
                            )
                            padding_pixels = gr.Slider(
                                2,
                                12,
                                value=saved_settings.get("padding_pixels", 4.0),
                                step=1,
                                label="Padding Pixels",
                                info="Padding between text and the edge of the speech bubble. "
                                "Increase for more space between text and bubble boundaries.",
                            )
                            supersampling_factor = gr.Slider(
                                1,
                                16,
                                value=saved_settings.get("supersampling_factor", 4),
                                step=1,
                                label="Supersampling Factor",
                                info="Render text at Nx resolution then downscale for smoother edges. "
                                "Higher values improve quality but use slightly more memory. 1 = disabled.",
                            )
                        setting_groups.append(group_rendering)

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_outside_text:
                            gr.Markdown("### Outside Speech Bubble Text")
                            outside_text_huggingface_token = gr.Textbox(
                                value=saved_settings.get("huggingface_token", ""),
                                label="HuggingFace Token (Required for certain features)",
                                type="password",
                                info=(
                                    "Required for downloading gated models (Flux.1 Kontext Nunchaku "
                                    "and/or SAM 3) from HuggingFace Hub. "
                                    "Can also set via HF_TOKEN env var."
                                ),
                            )
                            outside_text_enabled = gr.Checkbox(
                                value=saved_settings.get("outside_text_enabled", True),
                                label="Enable OSB Text Detection",
                                info="Detect, inpaint, and translate text outside speech bubbles.",
                            )

                            # Wrap all settings except the enable checkbox and token in a Column with visibility control
                            with gr.Column(
                                visible=saved_settings.get("outside_text_enabled", True)
                            ) as outside_text_settings_wrapper:
                                gr.Markdown("### Detection")
                                outside_text_sfx_confidence = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_sfx_confidence", 0.35
                                    ),
                                    step=0.01,
                                    label="OSB SFX Detection Confidence",
                                    info="Confidence threshold for sound effects and floating text. Lower values detect more SFX, but may add false positives.",
                                    interactive=not saved_settings.get(
                                        "outside_text_caption_boxes_only", False
                                    ),
                                )
                                outside_text_narration_confidence = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_narration_confidence", 0.45
                                    ),
                                    step=0.01,
                                    label="OSB Narration Detection Confidence",
                                    info="Confidence threshold for narration and caption boxes. Higher values help filter out manhwa watermarks and ad banners.",
                                )
                                outside_text_osb_text_free_only = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_caption_boxes_only", False
                                    ),
                                    label="Only Target Caption Boxes",
                                    info=(
                                        "Restricts OSB text detection to 'narration_block' "
                                        "detections from the RF-DETR layout model (narration-style "
                                        "text blocks), ignoring SFX text detections."
                                    ),
                                )
                                _recovery_interactive = _text_segmentation
                                outside_text_osb_recover_missed_text = gr.Checkbox(
                                    value=_recovery_interactive
                                    and saved_settings.get(
                                        "outside_text_recover_missed_text", True
                                    ),
                                    label="Recover Missed Text",
                                    info=(
                                        "Use SAM-TS-L to find OSB text the detection model might "
                                        "have missed. Disable if art gets erased as text."
                                    ),
                                    interactive=_recovery_interactive,
                                )
                                outside_text_min_area_ignore_ratio_percent = gr.Slider(
                                    0.0,
                                    5.0,
                                    value=saved_settings.get(
                                        "outside_text_min_area_ignore_ratio", 0.0
                                    )
                                    * 100.0,
                                    step=0.1,
                                    label="Ignore Regions Below Area (%)",
                                    info=(
                                        "Skip OSB regions whose bounding-box area is below this "
                                        "percentage of the image."
                                    ),
                                )
                                outside_text_bbox_expansion_percent_width = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_bbox_expansion_percent_width", 0.1
                                    ),
                                    step=0.05,
                                    label="Bounding Box Width Expansion",
                                    info=(
                                        "Percentage to expand bounding boxes horizontally for text detection. "
                                        "Higher values capture more context around text."
                                    ),
                                )
                                outside_text_bbox_expansion_percent_height = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_bbox_expansion_percent_height",
                                        0.1,
                                    ),
                                    step=0.05,
                                    label="Bounding Box Height Expansion",
                                    info=(
                                        "Percentage to expand bounding boxes vertically for text detection. "
                                        "Higher values capture more context around text."
                                    ),
                                )
                                outside_text_text_box_proximity_ratio = gr.Slider(
                                    0.01,
                                    0.1,
                                    value=saved_settings.get(
                                        "outside_text_text_box_proximity_ratio", 0.02
                                    ),
                                    step=0.01,
                                    label="Text Box Proximity Ratio",
                                    info=(
                                        "Ratio for grouping nearby text boxes (as fraction of image dimension). "
                                        "Increase to group more distant boxes together."
                                    ),
                                )
                                outside_text_enable_false_positive_filtering = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_enable_false_positive_filtering",
                                        True,
                                    ),
                                    label="Filter False Positives",
                                    info=(
                                        "Use Hayai OCR to drop art false positives, non-text symbols, "
                                        "and margin page numbers."
                                    ),
                                )
                                gr.Markdown("### Inpainting")
                                outside_text_inpainting_method = gr.Radio(
                                    value=saved_settings.get(
                                        "outside_text_inpainting_method",
                                        "lama_manga",
                                    ),
                                    choices=[
                                        ("API", "api"),
                                        (
                                            "Fibo 2.0 Edit Turbo (8B)",
                                            "fibo2_edit_turbo",
                                        ),
                                        ("Flux.3 Image Klein (5.6B)", "flux3_klein"),
                                        (
                                            "Qwen-Image 2.1 Turbo (7B)",
                                            "qwen_image_2_1_turbo",
                                        ),
                                        ("Flux.2 Klein 9B", "flux_klein_9b"),
                                        ("Flux.2 Klein 4B", "flux_klein_4b"),
                                        ("Flux.1 Kontext (12B)", "flux_kontext"),
                                        ("LaMa Manga (51M)", "lama_manga"),
                                        ("OpenCV", "opencv"),
                                        ("None (text background)", "none"),
                                    ],
                                    label="Inpainting Method",
                                    info=(
                                        "API uses a cloud image-editing model. "
                                        "Klein models may introduce minor color shifts. "
                                        "LaMa Manga is very lightweight, but rebuilds less detail."
                                    ),
                                )
                                _initial_method = saved_settings.get(
                                    "outside_text_inpainting_method", "lama_manga"
                                )
                                _is_api = _initial_method == "api"
                                _api_providers = list(
                                    settings_manager.API_INPAINTING_MODELS.keys()
                                )
                                _initial_api_provider = saved_settings.get(
                                    "outside_text_api_provider", "Google"
                                )
                                if _initial_api_provider not in _api_providers:
                                    _initial_api_provider = "Google"
                                _initial_api_model_choices = list(
                                    settings_manager.API_INPAINTING_MODELS.get(
                                        _initial_api_provider, []
                                    )
                                )
                                _initial_api_model = saved_settings.get(
                                    "outside_text_api_model"
                                ) or (
                                    _initial_api_model_choices[0]
                                    if _initial_api_model_choices
                                    else None
                                )
                                if (
                                    _initial_api_model
                                    and _initial_api_model
                                    not in _initial_api_model_choices
                                ):
                                    _initial_api_model_choices.append(
                                        _initial_api_model
                                    )
                                outside_text_api_provider = gr.Radio(
                                    choices=_api_providers,
                                    value=_initial_api_provider,
                                    label="API Provider",
                                    info=(
                                        "Provider for API inpainting. Reuses the API key "
                                        "from Translation or environment variables."
                                    ),
                                    visible=_is_api,
                                )
                                outside_text_api_model = gr.Dropdown(
                                    choices=_initial_api_model_choices,
                                    value=_initial_api_model,
                                    label="API Model",
                                    info=(
                                        "Select the image-editing model for the chosen provider."
                                    ),
                                    allow_custom_value=True,
                                    visible=_is_api,
                                )
                                _initial_backends = flux_method_backends(
                                    _initial_method
                                )
                                _is_kontext = _initial_method == "flux_kontext"
                                _uses_model = _initial_method not in ("opencv", "none")
                                _backend_visible = bool(_initial_backends)
                                _initial_backend = flux_valid_backend(
                                    _initial_method,
                                    saved_settings.get(
                                        "outside_text_inpainting_backend", "sdnq"
                                    ),
                                )
                                outside_text_flux_backend_state = gr.State(
                                    _initial_backend
                                )
                                outside_text_flux_backend = gr.Radio(
                                    choices=utils.flux_backend_choices(_initial_method),
                                    value=_initial_backend,
                                    label="Backend",
                                    info=(
                                        "SDNQ/sd.cpp: cross-platform, no HF token. "
                                        "Nunchaku: CUDA-only, HF token required."
                                    ),
                                    visible=_backend_visible,
                                )
                                outside_text_flux_residual_diff_threshold = gr.Slider(
                                    0.0,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_kontext_residual_diff_threshold",
                                        0.15,
                                    ),
                                    step=0.01,
                                    label="Residual Diff Threshold",
                                    info=(
                                        "First Block Caching threshold for Kontext via Nunchaku. "
                                        "Higher = faster, but lower quality."
                                    ),
                                    interactive=(
                                        _is_kontext and _initial_backend == "nunchaku"
                                    ),
                                    visible=(
                                        _is_kontext and _initial_backend == "nunchaku"
                                    ),
                                )
                                _show_low_vram = (
                                    _backend_visible and _initial_backend == "sdnq"
                                )
                                _show_sdcpp_quant = (
                                    _backend_visible and _initial_backend == "sdcpp"
                                )
                                outside_text_flux_low_vram = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_sdnq_low_vram", False
                                    ),
                                    label="Low VRAM Mode",
                                    info="Force CPU group offload for SDNQ (slower, lower VRAM).",
                                    visible=_show_low_vram,
                                )
                                _available_sdnq_quants = flux_sdnq_quants(
                                    _initial_method
                                )
                                _initial_sdnq_quant = flux_sdnq_valid_quant(
                                    _initial_method,
                                    saved_settings.get(
                                        "outside_text_sdnq_quant", "4bit"
                                    ),
                                )
                                outside_text_flux_sdnq_quant = gr.Radio(
                                    choices=utils.flux_sdnq_quant_choices(
                                        _initial_method
                                    ),
                                    value=_initial_sdnq_quant,
                                    label="SDNQ Quant",
                                    info=(
                                        "Quantization level for the SDNQ model. Ordered from "
                                        "largest/best quality to smallest/lowest quality."
                                    ),
                                    visible=(
                                        _show_low_vram
                                        and len(_available_sdnq_quants) > 1
                                    ),
                                )
                                outside_text_flux_sdnq_quant_state = gr.State(
                                    _initial_sdnq_quant
                                )
                                outside_text_flux_sdcpp_cache_mode = gr.Radio(
                                    choices=[
                                        ("Spectrum", "spectrum"),
                                        ("Step Skip", "step-skip"),
                                        ("None", "none"),
                                    ],
                                    value=saved_settings.get(
                                        "outside_text_sdcpp_cache_mode",
                                        "step-skip",
                                    ),
                                    label="Cache Method",
                                    info=(
                                        "Step caching for sd.cpp. Spectrum predicts skipped steps from earlier ones; "
                                        "Step Skip reuses the last step's change when the image barely moved. "
                                        "Warmup is 25% of the selected step count."
                                    ),
                                    visible=_show_sdcpp_quant,
                                )
                                _diffusion_quants = (
                                    flux_sdcpp_diffusion_quants(_initial_method)
                                    or FLUX_SDCPP_DIFFUSION_QUANTS
                                )
                                _initial_diffusion_quant = (
                                    flux_sdcpp_valid_diffusion_quant(
                                        _initial_method,
                                        saved_settings.get(
                                            "outside_text_sdcpp_diffusion_quant",
                                            "Q4_K_M",
                                        ),
                                    )
                                )
                                outside_text_flux_sdcpp_diffusion_quant = gr.Radio(
                                    choices=[
                                        (quant, quant) for quant in _diffusion_quants
                                    ],
                                    value=_initial_diffusion_quant,
                                    label="Diffusion Model Quant",
                                    info=(
                                        "Quantization level for the model. Ordered from "
                                        "largest/best quality to smallest/lowest quality."
                                    ),
                                    visible=_show_sdcpp_quant,
                                )
                                outside_text_flux_sdcpp_diffusion_quant_state = (
                                    gr.State(_initial_diffusion_quant)
                                )
                                _available_text_encoder_quants = (
                                    flux_sdcpp_text_encoder_quants(_initial_method)
                                )
                                _text_encoder_quants = (
                                    _available_text_encoder_quants
                                    or FLUX_SDCPP_TEXT_ENCODER_QUANTS
                                )
                                _text_encoder_default = flux_sdcpp_text_encoder_default(
                                    _initial_method
                                )
                                _saved_text_encoder_quant = saved_settings.get(
                                    "outside_text_sdcpp_text_encoder_quant",
                                    _text_encoder_default,
                                )
                                _initial_text_encoder_quant = (
                                    flux_sdcpp_valid_text_encoder_quant(
                                        _initial_method, _saved_text_encoder_quant
                                    )
                                )
                                outside_text_flux_sdcpp_text_encoder_quant = gr.Radio(
                                    choices=[
                                        (quant, quant) for quant in _text_encoder_quants
                                    ],
                                    value=_initial_text_encoder_quant,
                                    label="Text Encoder Model Quant",
                                    info=(
                                        "Quantization level for the model. Ordered from "
                                        "largest/best quality to smallest/lowest quality."
                                    ),
                                    visible=(
                                        _show_sdcpp_quant
                                        and bool(_available_text_encoder_quants)
                                    ),
                                )
                                outside_text_flux_sdcpp_text_encoder_quant_state = (
                                    gr.State(_initial_text_encoder_quant)
                                )
                                _default_steps, _max_steps = flux_steps_range(
                                    _initial_method
                                )
                                outside_text_flux_num_inference_steps = gr.Slider(
                                    1,
                                    _max_steps,
                                    value=(
                                        _default_steps
                                        if flux_steps_fixed(_initial_method)
                                        else min(
                                            saved_settings.get(
                                                "outside_text_inpainting_steps",
                                                4,
                                            ),
                                            _max_steps,
                                        )
                                    ),
                                    step=1,
                                    label="Steps",
                                    info=(
                                        "Fibo: 4 is recommended. "
                                        "Flux.3: 16 is recommended. "
                                        "Qwen-Image Turbo: fixed at 8. "
                                        "Klein: 4 is recommended. "
                                        "Kontext: 6-15 is recommended."
                                    ),
                                    visible=_backend_visible,
                                    interactive=(
                                        _backend_visible
                                        and not flux_steps_fixed(_initial_method)
                                    ),
                                )
                                _group_flux_regions_enabled = saved_settings.get(
                                    "outside_text_group_inpainting_regions", False
                                )
                                outside_text_flux_luminance_correction = gr.Checkbox(
                                    value=(
                                        saved_settings.get(
                                            "outside_text_luminance_correction",
                                            True,
                                        )
                                        and not _group_flux_regions_enabled
                                    ),
                                    label="Luminance Correction",
                                    info=(
                                        "Try and match generated patch brightness to surrounding context. "
                                        "Unavailable for grouped regions."
                                    ),
                                    visible=_uses_model,
                                    interactive=(
                                        _uses_model and not _group_flux_regions_enabled
                                    ),
                                )
                                outside_text_flux_upscale_small_crops = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_upscale_small_crops", True
                                    ),
                                    label="Upscale Crops to ~1MP",
                                    info=(
                                        "Scale small inpaint crops before inference for better cleanup "
                                        "(not Kontext or LaMa)."
                                    ),
                                    visible=_uses_model and not _is_api,
                                    interactive=(
                                        _initial_method in KLEIN_PIPELINE_METHODS
                                    ),
                                )
                                outside_text_flux_group_regions = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_group_inpainting_regions", False
                                    ),
                                    label="Group Inpainting Regions",
                                    info=(
                                        "Run one inpainting pass over a combined expanded mask for all non-solid OSB regions."
                                    ),
                                    visible=_uses_model,
                                    interactive=_uses_model,
                                )
                                _preserve_art_offered = (
                                    _uses_model
                                    and _initial_method != "lama_manga"
                                    and _text_segmentation
                                )
                                outside_text_flux_preserve_art = gr.Checkbox(
                                    value=(
                                        _preserve_art_offered
                                        and saved_settings.get(
                                            "outside_text_preserve_art", True
                                        )
                                    )
                                    or (
                                        _initial_method == "lama_manga"
                                        and _text_segmentation
                                    ),
                                    label="Preserve Surrounding Art",
                                    info=(
                                        "Paste the inpainted patch over the letters found by the text "
                                        "segmentation model, preserving the original artwork around them."
                                    ),
                                    visible=_uses_model,
                                    interactive=_preserve_art_offered,
                                )
                                outside_text_seed = gr.Number(
                                    value=saved_settings.get("outside_text_seed", 1),
                                    label="Seed",
                                    info="Seed for reproducible inpainting (-1 = random)",
                                    precision=0,
                                    visible=_backend_visible,
                                    interactive=_backend_visible,
                                )
                                inpaint_colored_bubbles = gr.Checkbox(
                                    value=saved_settings.get(
                                        "inpaint_colored_bubbles", True
                                    ),
                                    label="Use Inpainting Model for Colored Bubbles",
                                    info=(
                                        "Also use the inpainting model above to clean speech bubbles whose interior is not "
                                        "pure white/black (e.g., colored/grayscale)."
                                    ),
                                    visible=_uses_model,
                                    interactive=_uses_model,
                                )

                                gr.Markdown("### Font Rendering")
                                outside_text_sfx_font_pack = gr.Dropdown(
                                    value=saved_sfx_font_pack,
                                    choices=["", *font_choices],
                                    label="SFX Font",
                                    info="Font for rendering OSB SFX translations (leave empty to use main font)",
                                    interactive=not saved_settings.get(
                                        "outside_text_caption_boxes_only", False
                                    ),
                                )
                                outside_text_narration_font_pack = gr.Dropdown(
                                    value=saved_narration_font_pack,
                                    choices=["", *font_choices],
                                    label="Narration Font",
                                    info="Font for rendering OSB narration/caption translations (leave empty to use main font)",
                                )
                                outside_text_osb_max_font_size = gr.Slider(
                                    5,
                                    96,
                                    value=saved_settings.get(
                                        "outside_text_max_font_size", 64
                                    ),
                                    step=1,
                                    label="Max Font Size (px)",
                                    info="The largest font size the renderer will attempt to use for OSB text.",
                                )
                                outside_text_osb_min_font_size = gr.Slider(
                                    5,
                                    96,
                                    value=saved_settings.get(
                                        "outside_text_min_font_size", 10
                                    ),
                                    step=1,
                                    label="Min Font Size (px)",
                                    info="The smallest font size the renderer will attempt to use for OSB text.",
                                )
                                outside_text_osb_line_spacing = gr.Slider(
                                    0.5,
                                    2.0,
                                    value=saved_settings.get(
                                        "outside_text_line_spacing_mult", 1.0
                                    ),
                                    step=0.05,
                                    label="Line Spacing Multiplier",
                                    info="Adjusts the vertical space between lines of text (1.0 = standard).",
                                )
                                outside_text_osb_use_ligatures = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_use_ligatures", False
                                    ),
                                    label="Use Standard Ligatures (e.g., fi, fl)",
                                    info=(
                                        "Enables common letter combinations to be rendered as single glyphs "
                                        "(must be supported by the font)."
                                    ),
                                )
                                outside_text_osb_outline_ratio = gr.Slider(
                                    0,
                                    0.3,
                                    value=saved_settings.get(
                                        "outside_text_outline_ratio", 0.15
                                    ),
                                    step=0.01,
                                    label="Outline Ratio",
                                    info="Outline width for OSB text as fraction of font size.",
                                )

                                gr.Markdown("### Text Layout")
                                outside_text_osb_auto_vertical_text = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_auto_vertical_text", True
                                    ),
                                    label="Auto Vertical OSB Text",
                                    info="Stack short translated OSB text vertically when it improves readability.",
                                )
                                outside_text_osb_vertical_line_spacing_mult = gr.Slider(
                                    0.5,
                                    2.0,
                                    value=saved_settings.get(
                                        "outside_text_vertical_line_spacing_mult",
                                        1.0,
                                    ),
                                    step=0.05,
                                    label="OSB Vertical Line Spacing Multiplier",
                                    info="Adjusts vertical space between lines for vertical OSB text.",
                                    visible=saved_settings.get(
                                        "outside_text_auto_vertical_text", True
                                    ),
                                )
                                outside_text_osb_vertical_font_size_mult = gr.Slider(
                                    0.1,
                                    3.0,
                                    value=saved_settings.get(
                                        "outside_text_vertical_font_size_mult", 1.0
                                    ),
                                    step=0.05,
                                    label="OSB Vertical Font Size Multiplier",
                                    info="Multiplier for font size when OSB text is stacked vertically.",
                                    visible=saved_settings.get(
                                        "outside_text_auto_vertical_text", True
                                    ),
                                )
                                outside_text_osb_follow_tilt = gr.Checkbox(
                                    value=saved_settings.get(
                                        "outside_text_follow_tilt", True
                                    ),
                                    label="Match Original Text Tilt",
                                    info="Render outside-bubble text rotated to match the detected tilt angle of the original text.",
                                )
                                outside_text_osb_padding_pixels = gr.Slider(
                                    2,
                                    12,
                                    value=saved_settings.get(
                                        "outside_text_padding_pixels", 4.0
                                    ),
                                    step=1,
                                    label="Padding Pixels",
                                    info=(
                                        "Padding between text and the edge of the OSB region. "
                                        "Increase for more space between text and region boundaries."
                                    ),
                                )
                                outside_text_osb_render_expansion_narrow_multiplier = gr.Slider(
                                    1.0,
                                    3.0,
                                    value=saved_settings.get(
                                        "outside_text_render_expansion_narrow_multiplier",
                                        1.0,
                                    ),
                                    step=0.1,
                                    label="Narrow/Tall Expansion Multiplier",
                                    info=(
                                        "Expands OSB render boxes whose width/height aspect ratio "
                                        "is at or below the narrow/tall threshold."
                                    ),
                                )
                                outside_text_osb_render_expansion_aspect_ratio_threshold = gr.Slider(
                                    0.05,
                                    1.0,
                                    value=saved_settings.get(
                                        "outside_text_render_expansion_aspect_ratio_threshold",
                                        0.4,
                                    ),
                                    step=0.01,
                                    label="Narrow/Tall Aspect Ratio Threshold",
                                    info=(
                                        "Classifies a box as narrow/tall when width divided by "
                                        "height is at or below this value."
                                    ),
                                )
                                outside_text_osb_render_expansion_tiny_multiplier = gr.Slider(
                                    1.0,
                                    3.0,
                                    value=saved_settings.get(
                                        "outside_text_render_expansion_tiny_multiplier",
                                        1.0,
                                    ),
                                    step=0.1,
                                    label="Tiny Expansion Multiplier",
                                    info=(
                                        "Expands OSB render boxes whose area is below the tiny "
                                        "bubble area threshold."
                                    ),
                                )
                                outside_text_osb_render_expansion_area_threshold_percent = gr.Slider(
                                    0.0,
                                    5.0,
                                    value=saved_settings.get(
                                        "outside_text_render_expansion_area_ratio_threshold",
                                        0.005,
                                    )
                                    * 100.0,
                                    step=0.1,
                                    label="Tiny Area Threshold (%)",
                                    info=(
                                        "Classifies a box as tiny when its area is below this "
                                        "percentage of the full image area."
                                    ),
                                )
                        setting_groups.append(group_outside_text)

                        image_upscale_mode_default = saved_settings.get(
                            "image_upscale_mode", "off"
                        )
                        if image_upscale_mode_default not in {
                            "off",
                            "initial",
                            "final",
                        }:
                            image_upscale_mode_default = "off"
                        image_upscale_factor_default = float(
                            saved_settings.get("image_upscale_factor", 2.0)
                        )

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_output:
                            gr.Markdown("### Output Format")
                            output_format = gr.Radio(
                                choices=["auto", "png", "jpeg"],
                                label="Image Output Format",
                                value=saved_settings.get("output_format", "png"),
                                info="'auto' uses the same format as the input image (defaults to PNG if unknown).",
                            )
                            jpeg_quality = gr.Slider(
                                1,
                                100,
                                value=saved_settings.get("jpeg_quality", 95),
                                step=1,
                                label="JPEG Quality",
                                info="Higher levels result in better quality, but larger file sizes.",
                                interactive=saved_settings.get("output_format", "png")
                                != "png",
                            )
                            png_compression = gr.Slider(
                                0,
                                6,
                                value=saved_settings.get("png_compression", 2),
                                step=1,
                                label="PNG Compression Level",
                                info=(
                                    "Uses OxiPNG. Higher levels result in smaller file sizes, "
                                    "but slower processing times."
                                ),
                                interactive=saved_settings.get("output_format", "png")
                                != "jpeg",
                            )
                            split_long_strips = gr.Checkbox(
                                value=saved_settings.get("split_long_strips", True),
                                label="Split Long Strips",
                                info=(
                                    "Save long manhwa/manhua strips (taller than 8x their width) "
                                    "as separate numbered section images. Uncheck to stitch "
                                    "translated sections back into one long image."
                                ),
                            )
                            gr.Markdown("### Upscaling")
                            image_upscale_mode = gr.Radio(
                                choices=["off", "initial", "final"],
                                value=image_upscale_mode_default,
                                label="Image Upscaling Method",
                                info=(
                                    "Determines whether to upscale the initial untranslated image or the final "
                                    "translated image. 'Initial' may result in cleaner text, but cause inconsistent "
                                    "results compare to 'final'."
                                ),
                            )
                            image_upscale_model = gr.Radio(
                                choices=[
                                    ("Model", "model"),
                                    ("Model (Lite)", "model_lite"),
                                ],
                                value=saved_settings.get(
                                    "image_upscale_model", "model_lite"
                                ),
                                label="Upscaling Model",
                                info=(
                                    "Model to use for image upscaling. Model is best quality, "
                                    "Model (Lite) is slightly worse quality but faster/less memory."
                                ),
                                interactive=image_upscale_mode_default != "off",
                            )
                            image_upscale_factor = gr.Slider(
                                1.0,
                                8.0,
                                value=image_upscale_factor_default,
                                step=0.1,
                                label="Upscale Factor",
                                info=(
                                    "Factor for the selected upscaling mode. "
                                    "The selected model will perform an upscaling pass every 2x, "
                                    "downscaling to meet the target if needed."
                                ),
                                interactive=image_upscale_mode_default != "off",
                            )
                            auto_scale = gr.Checkbox(
                                value=saved_settings.get("auto_scale", True),
                                label="Auto-Scale to Image Size",
                                info=(
                                    "Automatically scale pipeline parameters (fonts, kernels, etc.) "
                                    "to input image size, treating it as 1MP. Ensures consistent behavior "
                                    "across different image resolutions."
                                ),
                            )
                        setting_groups.append(group_output)

                        with gr.Group(
                            visible=False, elem_classes="settings-group"
                        ) as group_other:
                            gr.Markdown("### Other")
                            refresh_resources_button = gr.Button(
                                "Refresh Models / Fonts",
                                variant="secondary",
                                elem_classes="config-button",
                            )
                            unload_models_button = gr.Button(
                                "Force Unload Models",
                                variant="secondary",
                                elem_classes="config-button",
                            )
                            verbose = gr.Checkbox(
                                value=saved_settings.get("verbose", False),
                                label="Verbose Logging",
                                info="Enable verbose logging in console.",
                            )
                            cleaning_only_toggle = gr.Checkbox(
                                value=saved_settings.get("cleaning_only", False),
                                label="Cleaning-only Mode",
                                info="Skip translation and text rendering, output only the cleaned speech bubbles.",
                                interactive=not (
                                    saved_settings.get("test_mode", False)
                                    or saved_settings.get("upscaling_only", False)
                                ),
                            )
                            upscaling_only_toggle = gr.Checkbox(
                                value=saved_settings.get("upscaling_only", False),
                                label="Upscaling-only Mode",
                                info="Skip detection and translation, only upscale the image.",
                                interactive=not (
                                    saved_settings.get("cleaning_only", False)
                                    or saved_settings.get("test_mode", False)
                                ),
                            )
                            test_mode_toggle = gr.Checkbox(
                                value=saved_settings.get("test_mode", False),
                                label="Test Mode",
                                info=(
                                    "Skip translation and render placeholder text (lorem ipsum)."
                                ),
                                interactive=not (
                                    saved_settings.get("cleaning_only", False)
                                    or saved_settings.get("upscaling_only", False)
                                ),
                            )
                        setting_groups.append(group_other)

        save_config_inputs = [
            confidence,
            conjoined_confidence,
            panel_confidence,
            seg_model,
            conjoined_detection_checkbox,
            use_panel_sorting_checkbox,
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
            use_custom_sampling_checkbox,
            max_tokens,
            config_translation_mode,
            ocr_method_radio,
            ocr_correction,
            force_cache_translations,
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
            upscaling_only_toggle,
            test_mode_toggle,
            input_language,
            output_language,
            reading_direction,
            font_dropdown,
            batch_input_language,
            batch_output_language,
            batch_reading_direction,
            batch_font_dropdown,
            enable_web_search_checkbox,
            enable_code_execution_checkbox,
            image_detail_dropdown,
            media_resolution_dropdown,
            media_resolution_bubbles_dropdown,
            media_resolution_context_dropdown,
            reasoning_effort_dropdown,
            effort_dropdown,
            verbosity_dropdown,
            service_tier_dropdown,
            send_full_page_context,
            whiteout_conjoined_bubbles,
            upscale_method,
            bubble_min_side_pixels,
            context_image_max_side_pixels,
            osb_min_side_pixels,
            hyphenate_before_scaling,
            detach_trailing_punctuation,
            auto_vertical_text,
            vertical_line_spacing_mult,
            vertical_font_size_mult,
            special_instructions,
            batch_special_instructions,
            ero_doujinshi_mode,
            batch_ero_doujinshi_mode,
            hyphenation_min_word_length,
            badness_exponent,
            padding_pixels,
            supersampling_factor,
            outside_text_enabled,
            outside_text_seed,
            outside_text_inpainting_method,
            outside_text_api_provider,
            outside_text_api_model,
            outside_text_flux_backend_state,
            outside_text_flux_low_vram,
            outside_text_flux_sdnq_quant_state,
            outside_text_flux_sdcpp_cache_mode,
            outside_text_flux_sdcpp_diffusion_quant_state,
            outside_text_flux_sdcpp_text_encoder_quant_state,
            outside_text_flux_num_inference_steps,
            outside_text_flux_luminance_correction,
            outside_text_flux_upscale_small_crops,
            outside_text_flux_group_regions,
            outside_text_flux_preserve_art,
            outside_text_flux_residual_diff_threshold,
            outside_text_sfx_confidence,
            outside_text_narration_confidence,
            outside_text_osb_text_free_only,
            text_segmentation,
            outside_text_osb_recover_missed_text,
            outside_text_min_area_ignore_ratio_percent,
            outside_text_enable_false_positive_filtering,
            outside_text_huggingface_token,
            outside_text_sfx_font_pack,
            outside_text_narration_font_pack,
            outside_text_osb_max_font_size,
            outside_text_osb_min_font_size,
            outside_text_osb_use_ligatures,
            outside_text_osb_outline_ratio,
            outside_text_osb_line_spacing,
            outside_text_osb_padding_pixels,
            outside_text_osb_auto_vertical_text,
            outside_text_osb_vertical_line_spacing_mult,
            outside_text_osb_vertical_font_size_mult,
            outside_text_bbox_expansion_percent_width,
            outside_text_bbox_expansion_percent_height,
            outside_text_osb_render_expansion_narrow_multiplier,
            outside_text_osb_render_expansion_aspect_ratio_threshold,
            outside_text_osb_render_expansion_tiny_multiplier,
            outside_text_osb_render_expansion_area_threshold_percent,
            outside_text_text_box_proximity_ratio,
            outside_text_osb_follow_tilt,
            image_upscale_mode,
            image_upscale_factor,
            image_upscale_model,
            auto_scale,
            split_long_strips,
            batch_parallel_requests,
            batch_parallel_within_pages,
            overlap_llm_with_inpaint,
            batch_overlap_llm_with_inpaint,
            batch_retry_failed_once,
            batch_previous_context_image_count,
            batch_previous_context_text_count,
            batch_continue_context_across_queue,
            batch_terminology_memory,
            batch_glossary_file,
        ]

        reset_outputs = [
            confidence,
            conjoined_confidence,
            panel_confidence,
            seg_model,
            conjoined_detection_checkbox,
            use_panel_sorting_checkbox,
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
            use_custom_sampling_checkbox,
            max_tokens,
            config_translation_mode,
            ocr_method_radio,
            ocr_correction,
            force_cache_translations,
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
            upscaling_only_toggle,
            test_mode_toggle,
            input_language,
            output_language,
            reading_direction,
            font_dropdown,
            batch_input_language,
            batch_output_language,
            batch_reading_direction,
            batch_font_dropdown,
            enable_web_search_checkbox,
            enable_code_execution_checkbox,
            image_detail_dropdown,
            media_resolution_dropdown,
            media_resolution_bubbles_dropdown,
            media_resolution_context_dropdown,
            reasoning_effort_dropdown,
            effort_dropdown,
            verbosity_dropdown,
            service_tier_dropdown,
            config_status,
            send_full_page_context,
            whiteout_conjoined_bubbles,
            upscale_method,
            bubble_min_side_pixels,
            context_image_max_side_pixels,
            osb_min_side_pixels,
            hyphenate_before_scaling,
            detach_trailing_punctuation,
            auto_vertical_text,
            vertical_line_spacing_mult,
            vertical_font_size_mult,
            hyphenation_min_word_length,
            special_instructions,
            batch_special_instructions,
            ero_doujinshi_mode,
            batch_ero_doujinshi_mode,
            outside_text_enabled,
            outside_text_seed,
            outside_text_inpainting_method,
            outside_text_api_provider,
            outside_text_api_model,
            outside_text_flux_backend,
            outside_text_flux_backend_state,
            outside_text_flux_low_vram,
            outside_text_flux_sdnq_quant,
            outside_text_flux_sdnq_quant_state,
            outside_text_flux_sdcpp_cache_mode,
            outside_text_flux_sdcpp_diffusion_quant,
            outside_text_flux_sdcpp_diffusion_quant_state,
            outside_text_flux_sdcpp_text_encoder_quant,
            outside_text_flux_sdcpp_text_encoder_quant_state,
            outside_text_flux_num_inference_steps,
            outside_text_flux_luminance_correction,
            outside_text_flux_upscale_small_crops,
            outside_text_flux_group_regions,
            outside_text_flux_preserve_art,
            outside_text_flux_residual_diff_threshold,
            outside_text_sfx_confidence,
            outside_text_narration_confidence,
            outside_text_osb_text_free_only,
            text_segmentation,
            outside_text_osb_recover_missed_text,
            outside_text_min_area_ignore_ratio_percent,
            outside_text_enable_false_positive_filtering,
            outside_text_huggingface_token,
            outside_text_sfx_font_pack,
            outside_text_narration_font_pack,
            outside_text_osb_max_font_size,
            outside_text_osb_min_font_size,
            outside_text_osb_use_ligatures,
            outside_text_osb_outline_ratio,
            outside_text_osb_line_spacing,
            outside_text_osb_padding_pixels,
            outside_text_osb_auto_vertical_text,
            outside_text_osb_vertical_line_spacing_mult,
            outside_text_osb_vertical_font_size_mult,
            outside_text_bbox_expansion_percent_width,
            outside_text_bbox_expansion_percent_height,
            outside_text_osb_render_expansion_narrow_multiplier,
            outside_text_osb_render_expansion_aspect_ratio_threshold,
            outside_text_osb_render_expansion_tiny_multiplier,
            outside_text_osb_render_expansion_area_threshold_percent,
            outside_text_text_box_proximity_ratio,
            outside_text_osb_follow_tilt,
            image_upscale_mode,
            image_upscale_factor,
            image_upscale_model,
            auto_scale,
            split_long_strips,
            batch_parallel_requests,
            batch_parallel_within_pages,
            overlap_llm_with_inpaint,
            batch_overlap_llm_with_inpaint,
            batch_retry_failed_once,
            batch_previous_context_image_count,
            batch_previous_context_text_count,
            batch_continue_context_across_queue,
            batch_terminology_memory,
            batch_glossary_file,
        ]

        shared_inputs = [
            confidence,
            conjoined_confidence,
            panel_confidence,
            seg_model,
            conjoined_detection_checkbox,
            use_panel_sorting_checkbox,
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
            use_custom_sampling_checkbox,
            max_tokens,
            config_translation_mode,
            ocr_method_radio,
            ocr_correction,
            force_cache_translations,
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
            upscaling_only_toggle,
            test_mode_toggle,
            enable_web_search_checkbox,
            enable_code_execution_checkbox,
            image_detail_dropdown,
            media_resolution_dropdown,
            media_resolution_bubbles_dropdown,
            media_resolution_context_dropdown,
            reasoning_effort_dropdown,
            effort_dropdown,
            verbosity_dropdown,
            service_tier_dropdown,
            send_full_page_context,
            whiteout_conjoined_bubbles,
            upscale_method,
            bubble_min_side_pixels,
            context_image_max_side_pixels,
            osb_min_side_pixels,
            hyphenate_before_scaling,
            detach_trailing_punctuation,
            auto_vertical_text,
            vertical_line_spacing_mult,
            vertical_font_size_mult,
            hyphenation_min_word_length,
            badness_exponent,
            padding_pixels,
            supersampling_factor,
            outside_text_enabled,
            outside_text_seed,
            outside_text_inpainting_method,
            outside_text_api_provider,
            outside_text_api_model,
            outside_text_flux_backend_state,
            outside_text_flux_low_vram,
            outside_text_flux_sdnq_quant_state,
            outside_text_flux_sdcpp_cache_mode,
            outside_text_flux_sdcpp_diffusion_quant_state,
            outside_text_flux_sdcpp_text_encoder_quant_state,
            outside_text_flux_num_inference_steps,
            outside_text_flux_luminance_correction,
            outside_text_flux_upscale_small_crops,
            outside_text_flux_group_regions,
            outside_text_flux_preserve_art,
            outside_text_flux_residual_diff_threshold,
            outside_text_sfx_confidence,
            outside_text_narration_confidence,
            outside_text_osb_text_free_only,
            text_segmentation,
            outside_text_osb_recover_missed_text,
            outside_text_min_area_ignore_ratio_percent,
            outside_text_enable_false_positive_filtering,
            outside_text_huggingface_token,
            outside_text_sfx_font_pack,
            outside_text_narration_font_pack,
            outside_text_osb_max_font_size,
            outside_text_osb_min_font_size,
            outside_text_osb_use_ligatures,
            outside_text_osb_outline_ratio,
            outside_text_osb_line_spacing,
            outside_text_osb_padding_pixels,
            outside_text_osb_auto_vertical_text,
            outside_text_osb_vertical_line_spacing_mult,
            outside_text_osb_vertical_font_size_mult,
            outside_text_bbox_expansion_percent_width,
            outside_text_bbox_expansion_percent_height,
            outside_text_osb_render_expansion_narrow_multiplier,
            outside_text_osb_render_expansion_aspect_ratio_threshold,
            outside_text_osb_render_expansion_tiny_multiplier,
            outside_text_osb_render_expansion_area_threshold_percent,
            outside_text_text_box_proximity_ratio,
            outside_text_osb_follow_tilt,
            image_upscale_mode,
            image_upscale_factor,
            image_upscale_model,
            auto_scale,
            split_long_strips,
            batch_input_language,
            batch_output_language,
            batch_reading_direction,
            batch_font_dropdown,
            special_instructions,
            batch_special_instructions,
            ero_doujinshi_mode,
            batch_ero_doujinshi_mode,
            batch_parallel_requests,
            batch_parallel_within_pages,
            overlap_llm_with_inpaint,
            batch_overlap_llm_with_inpaint,
            batch_retry_failed_once,
            batch_previous_context_image_count,
            batch_previous_context_text_count,
            batch_continue_context_across_queue,
            batch_terminology_memory,
            batch_glossary_file,
        ]

        translate_inputs = [input_image, *shared_inputs]
        batch_inputs = [
            input_files,
            input_zip,
            batch_queue_state,
            *shared_inputs,
        ]

        output_components_for_switch = setting_groups + nav_buttons
        nav_button_detection.click(
            fn=lambda idx=0: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_cleaning.click(
            fn=lambda idx=1: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_translation.click(
            fn=lambda idx=2: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_rendering.click(
            fn=lambda idx=3: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_outside_text.click(
            fn=lambda idx=4: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_output.click(
            fn=lambda idx=5: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )
        nav_button_other.click(
            fn=lambda idx=6: utils.switch_settings_view(
                idx, setting_groups, nav_buttons
            ),
            outputs=output_components_for_switch,
            queue=False,
        )

        output_format.change(
            fn=callbacks.handle_output_format_change,
            inputs=output_format,
            outputs=[jpeg_quality, png_compression],
            queue=False,
        )

        image_upscale_mode.change(
            fn=lambda mode: (
                gr.update(interactive=mode != "off"),
                gr.update(interactive=mode != "off"),
            ),
            inputs=image_upscale_mode,
            outputs=[image_upscale_factor, image_upscale_model],
            queue=False,
        )

        provider_selector.change(
            fn=callbacks.handle_provider_change,
            inputs=[
                provider_selector,
                ocr_method_radio,
                use_custom_sampling_checkbox,
                opencode_tier,
            ],
            outputs=[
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
                max_tokens,
                use_custom_sampling_checkbox,
                enable_web_search_checkbox,
                enable_code_execution_checkbox,
                image_detail_dropdown,
                media_resolution_dropdown,
                media_resolution_bubbles_dropdown,
                media_resolution_context_dropdown,
                reasoning_effort_dropdown,
                effort_dropdown,
                verbosity_dropdown,
                service_tier_dropdown,
            ],
            queue=False,
        ).then(  # Trigger model fetch *after* provider change updates visibility etc.
            fn=lambda prov, url, comp_key, opencode_tier_val, opencode_key, ocr_method: (
                utils.fetch_and_update_compatible_models(
                    url, comp_key, force_refresh=True
                )
                if prov == "OpenAI-Compatible"
                else (
                    utils.fetch_and_update_openrouter_models(ocr_method=ocr_method)
                    if prov == "OpenRouter"
                    else (
                        utils.fetch_and_update_opencode_models(
                            tier=opencode_tier_val,
                            api_key=opencode_key,
                            force_refresh=True,
                            ocr_method=ocr_method,
                        )
                        if prov == "OpenCode"
                        else gr.update()
                    )
                )
            ),
            inputs=[
                provider_selector,
                openai_compatible_url_input,
                openai_compatible_api_key_input,
                opencode_tier,
                opencode_api_key,
                ocr_method_radio,
            ],
            outputs=[config_model_name],
            queue=True,  # Allow fetching to happen in the background
        )

        opencode_tier.change(
            fn=callbacks.handle_opencode_tier_change,
            inputs=[
                opencode_tier,
                config_model_name,
                temperature,
                use_custom_sampling_checkbox,
                ocr_method_radio,
            ],
            outputs=[
                config_model_name,
                temperature,
                top_p,
                top_k,
                max_tokens,
                use_custom_sampling_checkbox,
                enable_web_search_checkbox,
                enable_code_execution_checkbox,
                image_detail_dropdown,
                media_resolution_dropdown,
                media_resolution_bubbles_dropdown,
                media_resolution_context_dropdown,
                reasoning_effort_dropdown,
                effort_dropdown,
                verbosity_dropdown,
                service_tier_dropdown,
            ],
            queue=False,
        ).then(
            fn=lambda tier_val, key, ocr_method: utils.fetch_and_update_opencode_models(
                tier=tier_val,
                api_key=key,
                force_refresh=True,
                ocr_method=ocr_method,
            ),
            inputs=[opencode_tier, opencode_api_key, ocr_method_radio],
            outputs=[config_model_name],
            queue=True,
        )

        # Keep provider_state in sync with provider_selector for manual changes
        provider_selector.change(
            fn=lambda p: p,
            inputs=[provider_selector],
            outputs=[provider_state],
            queue=False,
        )

        config_model_name.change(
            fn=callbacks.handle_model_change,
            inputs=[
                provider_selector,
                config_model_name,
                temperature,
                use_custom_sampling_checkbox,
                service_tier_dropdown,
            ],
            outputs=[
                temperature,
                top_p,
                top_k,
                max_tokens,
                use_custom_sampling_checkbox,
                enable_web_search_checkbox,
                enable_code_execution_checkbox,
                image_detail_dropdown,
                media_resolution_dropdown,
                media_resolution_bubbles_dropdown,
                media_resolution_context_dropdown,
                reasoning_effort_dropdown,
                effort_dropdown,
                verbosity_dropdown,
                service_tier_dropdown,
            ],
            queue=False,
        )

        # Reasoning effort change → update temp/top_p slider interactivity
        reasoning_effort_dropdown.change(
            fn=callbacks.handle_reasoning_effort_change,
            inputs=[
                provider_selector,
                config_model_name,
                reasoning_effort_dropdown,
                use_custom_sampling_checkbox,
            ],
            outputs=[temperature, top_p, top_k, use_custom_sampling_checkbox],
            queue=False,
        )

        use_custom_sampling_checkbox.change(
            fn=callbacks.handle_use_custom_sampling_change,
            inputs=[
                provider_selector,
                config_model_name,
                reasoning_effort_dropdown,
                use_custom_sampling_checkbox,
            ],
            outputs=[temperature, top_p, top_k],
            queue=False,
        )

        use_otsu_threshold.change(
            fn=callbacks.handle_thresholding_change,
            inputs=use_otsu_threshold,
            outputs=thresholding_value,
            queue=False,
        )

        # Hyphenation / target-language interactivity for Text Layout controls
        hyphenate_before_scaling.change(
            fn=callbacks.handle_hyphenation_change,
            inputs=[
                hyphenate_before_scaling,
                output_language,
                batch_output_language,
            ],
            outputs=[hyphenation_min_word_length],
            queue=False,
        )
        output_language.change(
            fn=callbacks.handle_text_layout_language_change,
            inputs=[output_language, batch_output_language],
            outputs=[
                hyphenate_before_scaling,
                hyphenation_min_word_length,
            ],
            queue=False,
        )
        batch_output_language.change(
            fn=callbacks.handle_text_layout_language_change,
            inputs=[output_language, batch_output_language],
            outputs=[
                hyphenate_before_scaling,
                hyphenation_min_word_length,
            ],
            queue=False,
        )

        # Cleaning-only, Upscaling-only, and Test mode mutual exclusivity handlers
        cleaning_only_toggle.change(
            fn=callbacks.handle_cleaning_only_change,
            inputs=cleaning_only_toggle,
            outputs=[upscaling_only_toggle, test_mode_toggle],
            queue=False,
        )

        upscaling_only_toggle.change(
            fn=callbacks.handle_upscaling_only_change,
            inputs=upscaling_only_toggle,
            outputs=[cleaning_only_toggle, test_mode_toggle],
            queue=False,
        )

        test_mode_toggle.change(
            fn=callbacks.handle_test_mode_change,
            inputs=test_mode_toggle,
            outputs=[cleaning_only_toggle, upscaling_only_toggle],
            queue=False,
        )

        outside_text_enabled.change(
            fn=lambda x: gr.update(visible=x),
            inputs=outside_text_enabled,
            outputs=outside_text_settings_wrapper,
            queue=False,
        )

        auto_font_size.change(
            fn=lambda x: gr.update(visible=x),
            inputs=auto_font_size,
            outputs=auto_font_size_scale,
            queue=False,
        )

        # Vertical-text multipliers hidden until their auto-vertical toggle is on
        auto_vertical_text.change(
            fn=lambda x: (gr.update(visible=x), gr.update(visible=x)),
            inputs=auto_vertical_text,
            outputs=[vertical_line_spacing_mult, vertical_font_size_mult],
            queue=False,
        )

        outside_text_osb_auto_vertical_text.change(
            fn=lambda x: (gr.update(visible=x), gr.update(visible=x)),
            inputs=outside_text_osb_auto_vertical_text,
            outputs=[
                outside_text_osb_vertical_line_spacing_mult,
                outside_text_osb_vertical_font_size_mult,
            ],
            queue=False,
        )

        # Inpainting method change -> enable/disable controls and adjust steps range
        def _preserve_art_interactive(
            method: str,
            text_segmentation: bool,
        ) -> bool:
            """Edit models paste only the letters the text segmentation model finds."""
            return method not in ("opencv", "none", "lama_manga") and text_segmentation

        def _forced_off_checkbox_update(
            setting: str, interactive: bool, default: bool = True, **kwargs
        ):
            """Force the checkbox off while disabled and restore it from saved config
            when enabled, like Hyphenate Long Words."""
            saved = settings_manager.get_saved_settings().get(setting, default)
            return gr.update(
                interactive=interactive, value=interactive and saved, **kwargs
            )

        def _preserve_art_update(
            method: str,
            text_segmentation: bool,
            **kwargs,
        ):
            if method == "lama_manga" and text_segmentation:
                return gr.update(interactive=False, value=True, **kwargs)
            return _forced_off_checkbox_update(
                "outside_text_preserve_art",
                _preserve_art_interactive(method, text_segmentation),
                **kwargs,
            )

        def _update_inpainting_controls(
            method: str,
            current_backend: str,
            current_sdnq_quant: str,
            current_diffusion_quant: str,
            current_text_encoder_quant: str,
            current_steps: int,
            group_regions: bool,
            text_segmentation: bool,
            api_provider: str = "Google",
            current_api_model: str | None = None,
        ):
            """Update controls based on inpainting method selection."""
            uses_model = method not in ("opencv", "none")
            is_api = method == "api"
            has_backend = bool(flux_method_backends(method))
            is_klein = method in KLEIN_PIPELINE_METHODS
            default_steps, max_steps = flux_steps_range(method)

            backend_value = flux_valid_backend(method, current_backend)
            show_low_vram = has_backend and backend_value == "sdnq"
            show_sdcpp_cache = has_backend and backend_value == "sdcpp"
            available_sdnq_quants = flux_sdnq_quants(method)
            sdnq_quant_value = flux_sdnq_valid_quant(method, current_sdnq_quant)
            diffusion_quants = (
                flux_sdcpp_diffusion_quants(method) or FLUX_SDCPP_DIFFUSION_QUANTS
            )
            available_text_encoder_quants = flux_sdcpp_text_encoder_quants(method)
            text_encoder_quants = (
                available_text_encoder_quants or FLUX_SDCPP_TEXT_ENCODER_QUANTS
            )
            diffusion_quant_value = flux_sdcpp_valid_diffusion_quant(
                method, current_diffusion_quant
            )
            text_encoder_quant_value = flux_sdcpp_valid_text_encoder_quant(
                method, current_text_encoder_quant
            )
            residual_interactive = (
                method == "flux_kontext" and backend_value == "nunchaku"
            )
            luminance_interactive = uses_model and not bool(group_regions)
            luminance_update = gr.update(visible=False, interactive=False)
            if uses_model:
                luminance_update = gr.update(
                    visible=True,
                    interactive=luminance_interactive,
                    value=luminance_interactive,
                )

            if is_api and api_provider == "OpenRouter":
                api_model_update = utils.fetch_and_update_openrouter_image_models(
                    current_model=current_api_model
                )
                api_model_update["visible"] = True
            else:
                api_model_update = gr.update(visible=is_api)

            return (
                gr.update(
                    visible=has_backend,
                    choices=utils.flux_backend_choices(method),
                    value=backend_value,
                ),
                gr.update(visible=show_low_vram),
                gr.update(
                    choices=utils.flux_sdnq_quant_choices(method),
                    value=sdnq_quant_value,
                    visible=show_low_vram and len(available_sdnq_quants) > 1,
                ),
                gr.update(visible=show_sdcpp_cache),
                gr.update(
                    choices=[(quant, quant) for quant in diffusion_quants],
                    value=diffusion_quant_value,
                    visible=show_sdcpp_cache,
                ),
                gr.update(
                    choices=[(quant, quant) for quant in text_encoder_quants],
                    value=text_encoder_quant_value,
                    visible=show_sdcpp_cache and bool(available_text_encoder_quants),
                ),
                gr.update(
                    visible=has_backend,
                    interactive=has_backend and not flux_steps_fixed(method),
                    maximum=max_steps,
                    value=default_steps,
                ),
                luminance_update,
                gr.update(visible=uses_model and not is_api, interactive=is_klein),
                gr.update(visible=uses_model, interactive=uses_model),
                _preserve_art_update(
                    method,
                    text_segmentation,
                    visible=uses_model,
                ),
                gr.update(
                    visible=residual_interactive,
                    interactive=residual_interactive,
                ),
                gr.update(
                    visible=has_backend,
                    interactive=has_backend,
                ),
                gr.update(
                    visible=uses_model,
                    interactive=uses_model,
                ),
                gr.update(visible=is_api),
                api_model_update,
            )

        # The states hold the user's backend/quant choices, so a method that forces a
        # value doesn't overwrite them; runs coerce them per method
        outside_text_inpainting_method.change(
            fn=_update_inpainting_controls,
            inputs=[
                outside_text_inpainting_method,
                outside_text_flux_backend_state,
                outside_text_flux_sdnq_quant_state,
                outside_text_flux_sdcpp_diffusion_quant_state,
                outside_text_flux_sdcpp_text_encoder_quant_state,
                outside_text_flux_num_inference_steps,
                outside_text_flux_group_regions,
                text_segmentation,
                outside_text_api_provider,
                outside_text_api_model,
            ],
            outputs=[
                outside_text_flux_backend,
                outside_text_flux_low_vram,
                outside_text_flux_sdnq_quant,
                outside_text_flux_sdcpp_cache_mode,
                outside_text_flux_sdcpp_diffusion_quant,
                outside_text_flux_sdcpp_text_encoder_quant,
                outside_text_flux_num_inference_steps,
                outside_text_flux_luminance_correction,
                outside_text_flux_upscale_small_crops,
                outside_text_flux_group_regions,
                outside_text_flux_preserve_art,
                outside_text_flux_residual_diff_threshold,
                outside_text_seed,
                inpaint_colored_bubbles,
                outside_text_api_provider,
                outside_text_api_model,
            ],
            queue=False,
        )

        outside_text_api_provider.change(
            fn=callbacks.handle_osb_api_provider_change,
            inputs=[outside_text_api_provider, outside_text_api_model],
            outputs=[outside_text_api_model],
            queue=False,
        )

        def _update_recovery_interactivity(text_segmentation: bool):
            """Recovery needs the text segmentation model."""
            return _forced_off_checkbox_update(
                "outside_text_recover_missed_text",
                text_segmentation,
            )

        text_segmentation.change(
            fn=_update_recovery_interactivity,
            inputs=[text_segmentation],
            outputs=[outside_text_osb_recover_missed_text],
            queue=False,
        )

        def _update_sfx_controls_interactivity(text_free_only: bool):
            interactive = not text_free_only
            return (
                gr.update(interactive=interactive),
                gr.update(interactive=interactive),
            )

        outside_text_osb_text_free_only.change(
            fn=_update_sfx_controls_interactivity,
            inputs=[outside_text_osb_text_free_only],
            outputs=[outside_text_sfx_confidence, outside_text_sfx_font_pack],
            queue=False,
        )

        def _update_preserve_art_interactivity(text_segmentation: bool, method: str):
            return _preserve_art_update(method, text_segmentation)

        text_segmentation.change(
            fn=_update_preserve_art_interactivity,
            inputs=[
                text_segmentation,
                outside_text_inpainting_method,
            ],
            outputs=[outside_text_flux_preserve_art],
            queue=False,
        )

        def _update_luminance_interactivity(group_regions: bool, method: str):
            """Luminance correction is calibrated for single-region crops."""
            if method in ("opencv", "none"):
                return gr.update(interactive=False)

            luminance_interactive = not bool(group_regions)
            return gr.update(
                interactive=luminance_interactive,
                value=luminance_interactive,
            )

        outside_text_flux_group_regions.change(
            fn=_update_luminance_interactivity,
            inputs=[outside_text_flux_group_regions, outside_text_inpainting_method],
            outputs=outside_text_flux_luminance_correction,
            queue=False,
        )

        # Flux backend change -> update sd.cpp-specific, Low VRAM, SDNQ quant, and Residual diff visibility
        def _update_flux_backend_controls(
            backend: str,
            method: str,
            current_sdnq_quant: str,
            current_text_encoder_quant: str,
        ):
            """Update controls when Flux backend changes."""
            is_kontext = method == "flux_kontext"
            has_backend = bool(flux_method_backends(method))
            backend_value = flux_valid_backend(method, backend)
            show_low_vram = has_backend and backend_value == "sdnq"
            show_sdcpp_cache = has_backend and backend_value == "sdcpp"
            available_sdnq_quants = flux_sdnq_quants(method)
            sdnq_quant_value = flux_sdnq_valid_quant(method, current_sdnq_quant)
            text_encoder_quants = (
                flux_sdcpp_text_encoder_quants(method) or FLUX_SDCPP_TEXT_ENCODER_QUANTS
            )
            text_encoder_quant_value = flux_sdcpp_valid_text_encoder_quant(
                method, current_text_encoder_quant
            )
            return (
                gr.update(
                    choices=utils.flux_backend_choices(method),
                    value=backend_value,
                    visible=has_backend,
                ),
                backend_value,
                gr.update(visible=show_low_vram),
                gr.update(
                    choices=utils.flux_sdnq_quant_choices(method),
                    value=sdnq_quant_value,
                    visible=show_low_vram and len(available_sdnq_quants) > 1,
                ),
                gr.update(visible=show_sdcpp_cache),
                gr.update(visible=show_sdcpp_cache),
                gr.update(
                    choices=[(quant, quant) for quant in text_encoder_quants],
                    value=text_encoder_quant_value,
                    visible=show_sdcpp_cache and bool(text_encoder_quants),
                ),
                gr.update(
                    visible=(is_kontext and backend_value == "nunchaku"),
                    interactive=(is_kontext and backend_value == "nunchaku"),
                ),
            )

        outside_text_flux_backend.input(
            fn=_update_flux_backend_controls,
            inputs=[
                outside_text_flux_backend,
                outside_text_inpainting_method,
                outside_text_flux_sdnq_quant_state,
                outside_text_flux_sdcpp_text_encoder_quant_state,
            ],
            outputs=[
                outside_text_flux_backend,
                outside_text_flux_backend_state,
                outside_text_flux_low_vram,
                outside_text_flux_sdnq_quant,
                outside_text_flux_sdcpp_cache_mode,
                outside_text_flux_sdcpp_diffusion_quant,
                outside_text_flux_sdcpp_text_encoder_quant,
                outside_text_flux_residual_diff_threshold,
            ],
            queue=False,
        )

        outside_text_flux_sdnq_quant.input(
            fn=lambda quant: quant,
            inputs=outside_text_flux_sdnq_quant,
            outputs=outside_text_flux_sdnq_quant_state,
            queue=False,
        )

        outside_text_flux_sdcpp_diffusion_quant.input(
            fn=lambda quant: quant,
            inputs=outside_text_flux_sdcpp_diffusion_quant,
            outputs=outside_text_flux_sdcpp_diffusion_quant_state,
            queue=False,
        )

        outside_text_flux_sdcpp_text_encoder_quant.input(
            fn=lambda quant, method: flux_sdcpp_valid_text_encoder_quant(method, quant),
            inputs=[
                outside_text_flux_sdcpp_text_encoder_quant,
                outside_text_inpainting_method,
            ],
            outputs=outside_text_flux_sdcpp_text_encoder_quant_state,
            queue=False,
        )

        outside_text_flux_luminance_correction.change(
            fn=callbacks.handle_luminance_correction_change,
            inputs=outside_text_flux_luminance_correction,
            outputs=None,
            queue=False,
        )

        # Clears the SAM cache
        conjoined_detection_checkbox.change(
            fn=callbacks.handle_conjoined_detection_change,
            inputs=conjoined_detection_checkbox,
            outputs=conjoined_confidence,
            queue=False,
        )

        use_panel_sorting_checkbox.change(
            fn=lambda enabled: gr.update(interactive=enabled),
            inputs=use_panel_sorting_checkbox,
            outputs=panel_confidence,
            queue=False,
        )

        batch_terminology_memory.change(
            fn=lambda enabled: gr.update(visible=enabled),
            inputs=batch_terminology_memory,
            outputs=batch_glossary_file,
            queue=False,
        )
        # Pick up glossaries created by batches since the page loaded
        batch_glossary_file.focus(
            fn=lambda: gr.update(choices=_glossary_choices()),
            outputs=batch_glossary_file,
            queue=False,
        )

        # One-step mode hides the OCR selection and correction
        config_translation_mode.change(
            fn=callbacks.handle_translation_mode_change,
            inputs=[config_translation_mode, ocr_method_radio],
            outputs=[ocr_method_radio, ocr_correction],
            queue=False,
        )

        ocr_method_radio.change(
            fn=callbacks.handle_ocr_method_change,
            inputs=[
                ocr_method_radio,
                input_language,
                original_language_state,
                batch_input_language,
                batch_original_language_state,
                provider_state,
                config_model_name,
                openai_compatible_url_input,
                openai_compatible_api_key_input,
                opencode_tier,
                opencode_api_key,
            ],
            outputs=[
                provider_selector,
                input_language,
                original_language_state,
                batch_input_language,
                batch_original_language_state,
                send_full_page_context,
                batch_previous_context_image_count,
                whiteout_conjoined_bubbles,
                enable_code_execution_checkbox,
                image_detail_dropdown,
                media_resolution_dropdown,
                media_resolution_bubbles_dropdown,
                media_resolution_context_dropdown,
                config_model_name,
                provider_state,
            ],
            queue=False,
        )

        send_full_page_context.change(
            fn=lambda enabled: (
                gr.update(interactive=True)
                if enabled
                else gr.update(value=0, interactive=False)
            ),
            inputs=send_full_page_context,
            outputs=batch_previous_context_image_count,
            queue=False,
        )

        upscale_method.change(
            fn=lambda x: [
                gr.update(interactive=x != "none"),
                gr.update(interactive=x != "none"),
                gr.update(interactive=x != "none"),
            ],
            inputs=upscale_method,
            outputs=[
                bubble_min_side_pixels,
                context_image_max_side_pixels,
                osb_min_side_pixels,
            ],
            queue=False,
        )

        save_config_btn.click(
            fn=callbacks.handle_save_config_click,
            inputs=save_config_inputs,
            outputs=[config_status],
            queue=False,
        ).then(fn=None, inputs=None, outputs=None, js=js_status_fade, queue=False)

        reset_defaults_btn.click(
            fn=functools.partial(
                callbacks.handle_reset_defaults_click,
                fonts_base_dir=fonts_base_dir,
            ),
            inputs=[],
            outputs=reset_outputs,
            queue=False,
        ).then(fn=None, inputs=None, outputs=None, js=js_status_fade, queue=False)

        refresh_outputs = [
            font_dropdown,
            batch_font_dropdown,
            outside_text_sfx_font_pack,
            outside_text_narration_font_pack,
        ]
        refresh_resources_button.click(
            fn=functools.partial(
                callbacks.handle_refresh_resources_click,
                fonts_base_dir=fonts_base_dir,
            ),
            inputs=[],
            outputs=refresh_outputs,
            js=js_refresh_button_processing,
        ).then(fn=None, inputs=None, outputs=None, js=js_refresh_button_reset)

        unload_models_button.click(
            fn=callbacks.handle_unload_models_click,
            inputs=[],
            outputs=[],
        )

        clear_button.click(
            fn=lambda: (
                None,
                gr.update(value=None, visible=True),
                gr.update(value=None, visible=False),
                gr.update(value="", lines=1),
            ),
            outputs=[input_image, output_image, output_gallery, status_message],
            queue=False,
        ).then(fn=None, js=js_reset_status_height, queue=False)
        batch_clear_button.click(
            fn=lambda: (None, None, None, gr.update(value="", lines=1)),
            outputs=[
                input_files,
                input_zip,
                batch_output_gallery,
                batch_status_message,
            ],
            queue=False,
        ).then(fn=None, js=js_reset_status_height, queue=False)

        input_zip.change(
            fn=callbacks.handle_zip_or_failed_paths_upload,
            inputs=[input_zip],
            outputs=[input_files, input_zip],
            queue=False,
        )
        batch_add_queue_button.click(
            fn=callbacks.handle_add_to_queue,
            inputs=[
                input_files,
                input_zip,
                batch_queue_state,
                batch_queue_selected_idx,
            ],
            outputs=[
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_group,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
                batch_queue_clear_button,
                input_files,
                input_zip,
            ],
            queue=False,
        )
        batch_queue_table.select(
            fn=callbacks.handle_queue_select,
            inputs=[batch_queue_state],
            outputs=[
                batch_queue_selected_idx,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
            ],
            queue=False,
        )
        batch_queue_up_button.click(
            fn=functools.partial(callbacks.handle_queue_move, direction=-1),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
            ],
            queue=False,
        )
        batch_queue_down_button.click(
            fn=functools.partial(callbacks.handle_queue_move, direction=1),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
            ],
            queue=False,
        )
        batch_queue_remove_button.click(
            fn=callbacks.handle_queue_remove,
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_group,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
                batch_queue_clear_button,
            ],
            queue=False,
        )
        batch_queue_clear_button.click(
            fn=callbacks.handle_queue_clear,
            outputs=[
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_group,
                batch_queue_table,
                batch_queue_up_button,
                batch_queue_down_button,
                batch_queue_remove_button,
                batch_queue_clear_button,
            ],
            queue=False,
        )

        queue_action_buttons = [
            batch_add_queue_button,
            batch_queue_up_button,
            batch_queue_down_button,
            batch_queue_remove_button,
            batch_queue_clear_button,
        ]
        translate_event = translate_button.click(
            fn=functools.partial(
                callbacks.update_process_buttons,
                processing=True,
                button_text_processing="Translating...",
                button_text_idle="Translate",
            ),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                translate_button,
                clear_button,
                cancel_button,
                batch_process_button,
                batch_clear_button,
                batch_cancel_button,
                *queue_action_buttons,
            ],
            queue=False,
        ).then(
            fn=functools.partial(
                callbacks.handle_translate_click,
                models_dir=models_dir,
                fonts_base_dir=fonts_base_dir,
                target_device=target_device,
            ),
            inputs=translate_inputs,
            outputs=[output_image, output_gallery, status_message],
            show_progress_on=[output_image, output_gallery],
        )
        translate_event.then(
            fn=functools.partial(
                callbacks.update_process_buttons,
                processing=False,
                button_text_processing="Translating...",
                button_text_idle="Translate",
            ),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                translate_button,
                clear_button,
                cancel_button,
                batch_process_button,
                batch_clear_button,
                batch_cancel_button,
                *queue_action_buttons,
            ],
            queue=False,
        ).then(fn=None, js=js_reset_status_height, queue=False)

        cancel_button.click(
            fn=callbacks.cancel_process,
            cancels=translate_event,
            queue=False,
        )

        batch_event = batch_process_button.click(
            fn=functools.partial(
                callbacks.update_process_buttons,
                processing=True,
                button_text_processing="Processing...",
                button_text_idle="Start Batch Translating",
            ),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                batch_process_button,
                batch_clear_button,
                batch_cancel_button,
                translate_button,
                clear_button,
                cancel_button,
                *queue_action_buttons,
            ],
            queue=False,
        ).then(
            fn=functools.partial(
                callbacks.handle_batch_click,
                models_dir=models_dir,
                fonts_base_dir=fonts_base_dir,
                target_device=target_device,
            ),
            inputs=batch_inputs,
            outputs=[
                batch_output_gallery,
                batch_status_message,
                batch_queue_state,
                batch_queue_selected_idx,
                batch_queue_group,
                batch_queue_table,
                input_files,
                input_zip,
            ],
            show_progress_on=batch_output_gallery,
        )
        batch_event.then(
            fn=functools.partial(
                callbacks.update_process_buttons,
                processing=False,
                button_text_processing="Processing...",
                button_text_idle="Start Batch Translating",
            ),
            inputs=[batch_queue_state, batch_queue_selected_idx],
            outputs=[
                batch_process_button,
                batch_clear_button,
                batch_cancel_button,
                translate_button,
                clear_button,
                cancel_button,
                *queue_action_buttons,
            ],
            queue=False,
        ).then(fn=None, js=js_reset_status_height, queue=False)

        batch_cancel_button.click(
            fn=callbacks.cancel_process,
            cancels=batch_event,
            queue=False,
        )

        app.load(
            fn=callbacks.handle_app_load,
            inputs=[
                provider_selector,
                openai_compatible_url_input,
                openai_compatible_api_key_input,
                opencode_tier,
                opencode_api_key,
                ocr_method_radio,
                outside_text_inpainting_method,
                outside_text_api_provider,
            ],
            outputs=[config_model_name, outside_text_api_model],
            queue=False,
        )

    return app
