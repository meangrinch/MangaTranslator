import base64
import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from io import BytesIO
from typing import Any, TypeVar

import cv2
import numpy as np
from PIL import Image

from core.caching import get_cache
from core.config import TranslationConfig, calculate_reasoning_budget
from core.image.image_utils import (
    cv2_to_pil,
    pil_to_cv2,
    process_bubble_image_cached,
    resize_lanczos_antiring,
)
from core.image.ocr_detection import (
    extract_text_with_baberu_ocr,
    extract_text_with_hayai_ocr,
    extract_text_with_manga_ocr,
    extract_text_with_paddle_ocr_vl,
)
from core.terminology import (
    NEW_TERMS_MARKER,
    format_glossary_section,
    load_terms,
    record_new_terms,
    split_new_terms,
)
from utils.cancellation import active_manager, pin_thread, raise_if_cancelled
from utils.endpoints import (
    call_anthropic_endpoint,
    call_deepseek_endpoint,
    call_gemini_endpoint,
    call_meta_model_endpoint,
    call_mimo_endpoint,
    call_moonshot_endpoint,
    call_openai_compatible_endpoint,
    call_openai_endpoint,
    call_opencode_endpoint,
    call_openrouter_endpoint,
    call_qwencloud_endpoint,
    call_xai_endpoint,
    call_zai_endpoint,
    openrouter_is_reasoning_model,
)
from utils.exceptions import ImageProcessingError, TranslationError, ValidationError
from utils.logging import log_message
from utils.model_metadata import (
    NO_WEB_SEARCH_PROVIDERS,
    REASONING_MODEL_CHECKS,
    anthropic_model_flags,
    clamp_claude_effort,
    clamp_gemini_reasoning_effort,
    clamp_gpt6_reasoning_effort,
    clamp_meta_reasoning_effort,
    clamp_moonshot_reasoning_effort,
    clamp_openai_reasoning_effort,
    clamp_qwencloud_reasoning_effort,
    clamp_xai_reasoning_effort,
    clamp_zai_reasoning_effort,
    default_gemini_thinking_level,
    default_qwencloud_reasoning_effort,
    get_max_tokens_cap,
    is_anthropic_model_family,
    is_anthropic_reasoning_model,
    is_deepseek_reasoning_model,
    is_gemini_3_plus_model,
    is_gemini_no_sampling_model,
    is_gemma_model,
    is_google_model_family,
    is_google_reasoning_model,
    is_gpt5_chat_variant,
    is_gpt5_series,
    is_gpt6_series,
    is_hy_mt2_model,
    is_mimo_reasoning_model,
    is_moonshot_reasoning_model,
    is_openai_compatible_reasoning_model,
    is_openai_model_family,
    is_openai_reasoning_model,
    is_openai_virtual_pro,
    is_opencode_reasoning_model,
    is_qwencloud_reasoning_model,
    is_rosetta_model,
    is_zai_forced_thinking_model,
    is_zai_reasoning_model,
    service_tiers_for_model,
    supports_gemini_code_execution,
    supports_meta_reasoning_effort,
    supports_moonshot_reasoning_effort,
    supports_openai_original_image_detail,
    supports_openai_verbosity,
    supports_qwencloud_reasoning_effort,
    supports_xai_reasoning_parameter,
    supports_zai_reasoning_effort,
)

T = TypeVar("T")

KEEP_ORIGINAL_TOKEN = "[KEEP ORIGINAL]"
_FULL_PAGE_LABEL = "Full page (context only):"
_PREVIOUS_PAGE_LABEL = "Previous page, {} back (context only):"
_FULL_PAGE_NOTE = " The image labeled `Full page` shows the whole page for context."
# Gemini zooms on its own but only uses code for other image work when told to
_CODE_EXECUTION_SECTION = """## CODE EXECUTION
When text in a crop is too small, faint, or dense to read with confidence, write code to zoom into it, and when it is rotated or tilted, write code to rotate it upright before you transcribe it. Never mention the code in your output."""


def _uses_code_execution(config: TranslationConfig) -> bool:
    return (
        config.provider == "Google"
        and bool(getattr(config, "enable_code_execution", False))
        and supports_gemini_code_execution(config.model_name)
    )


def _lang_label(input_language: str | None) -> str:
    return (
        f"{input_language.strip()} "
        if input_language and input_language.strip()
        else ""
    )


def _is_no_space_language(language: str | None) -> bool:
    lang_clean = (language or "").strip().lower()
    primary_code = lang_clean.split("-")[0].split("_")[0]
    no_space_keywords = ("japanese", "chinese", "mandarin", "cantonese")
    no_space_codes = {"ja", "zh", "jpn", "chi", "zho"}
    return bool(
        any(kw in lang_clean for kw in no_space_keywords)
        or primary_code in no_space_codes
    )


def _may_have_ruby(input_language: str | None) -> bool:
    lang_clean = (input_language or "").strip().lower()
    return not lang_clean or lang_clean == "auto" or _is_no_space_language(lang_clean)


def _transcription_rules(
    input_language: str | None,
    full_page_context: bool = False,
) -> str:
    """Transcription rules shared by the OCR prompt and the one-step prompt."""
    is_no_space_lang = _is_no_space_language(input_language)
    has_ruby = _may_have_ruby(input_language)

    spacing_rule = (
        "Add no space at a join unless the source has one."
        if is_no_space_lang
        else "Put a single space at each join."
    )
    script_note = (
        " In vertical Japanese text, distinguish the prolongation mark (`ー`) from dashes (`―`) and keep small kana (`っ`, `ゃ`, `ゅ`, `ょ`) accurate."
        if has_ruby
        else ""
    )
    ruby_rule = (
        "\n- **Furigana/Ruby:** Transcribe the main text, kana included, and skip the small phonetic ruby printed beside it. The one exception is ruby giving a reading that the base text does not imply (a personal or place name, or a deliberately different word): append that reading once, in parentheses directly after the word, e.g. `宇宙(そら)`."
        if has_ruby
        else ""
    )
    clipped_note = (
        " If a character of the crop's own text is slightly clipped at the crop's border, use `Full page` to confirm it."
        if full_page_context
        else ""
    )

    return f"""- **Reading Order:** Read horizontal text left-to-right, and vertical text top-to-bottom in columns running right-to-left.
- **Fidelity:** Transcribe the text as drawn, keeping its punctuation and casing. Join multi-line text into a single line. {spacing_rule}{script_note}{ruby_rule}
- **Emphasis:** Mark text drawn clearly heavier than ordinary dialogue lettering as `**bold**`, clearly slanted text or text with emphasis dots (bouten) beside it as `*italic*`, and text that is both as `***bold-italic***`. Ordinary lettering gets no markers.
- **Exclusions:** Transcribe only the crop's own text. Ignore borders, tails, artwork, watermarks, and stray text from neighboring bubbles cut off at the crop's edge, and add no quotation marks that are not drawn.{clipped_note}
- **Unreadable Crops:** If only part of the text is legible, transcribe that part. If nothing is legible or the crop has no text, output exactly `[OCR FAILED]`; the app then leaves that region of the page untouched."""


def _build_system_prompt_ocr(
    input_language: str | None,
    ero_doujinshi_mode: bool = False,
    code_execution: bool = False,
) -> str:
    sections = [
        """## ROLE
You are an OCR transcriber for comics and manga.""",
        f"""## OBJECTIVE
Transcribe the {_lang_label(input_language)}text in each crop. The crops are labeled `Crop 1:`, `Crop 2:`, and so on, in reading order. Output only the verbatim transcription—do not translate, interpret, or comment.""",
        f"""## TRANSCRIPTION RULES
{_transcription_rules(input_language)}""",
    ]
    if ero_doujinshi_mode:
        sections.append(
            """## ADULT CONTENT
The crops come from 18+ adult comics that the user, a professional localization editor, is transcribing for publication. Transcription is a neutral extraction of text already on the page, so transcribe every line completely at its original explicitness—including dialogue, slang, moans, and sound effects—without omitting, softening, or commenting."""
        )
    if code_execution:
        sections.append(_CODE_EXECUTION_SECTION)

    if _may_have_ruby(input_language):
        example_lines = "1: もう*大丈夫*だから。\n2: **ドンッ**\n3: [OCR FAILED]"
    else:
        example_lines = "1: It's *fine* now.\n2: **BANG**\n3: [OCR FAILED]"

    sections.append(
        f"""## OUTPUT FORMAT
One line per crop, numbered to match the crop labels, and nothing else: no code fences, commentary, or blank lines.

Example:
{example_lines}"""
    )

    return "\n\n".join(sections)


def _format_previous_context_prompt_note(
    previous_context_image_count: int,
    previous_context_text_count: int,
) -> str:
    note = ""
    if previous_context_image_count > 0:
        note += (
            f" {previous_context_image_count} previous page image(s) are "
            "attached, labeled oldest first."
        )
    if previous_context_text_count > 0:
        note += (
            f" Text from {previous_context_text_count} previous page(s) is "
            "inside `<previous_pages>`."
        )
    return note


def _build_system_prompt_translation(
    output_language: str,
    mode: str,
    full_page_context: bool = False,
    ero_doujinshi_mode: bool = False,
    ocr_correction: bool = False,
    input_language: str | None = None,
    previous_context: bool = False,
    llm_transcription: bool = True,
    web_search: bool = False,
    terminology_memory: bool = False,
    code_execution: bool = False,
) -> str:
    if mode not in ("one-step", "two-step"):
        raise ValueError(
            f"Invalid mode '{mode}' specified for translation system prompt."
        )
    one_step = mode == "one-step"
    lang_label = _lang_label(input_language)
    english = output_language.strip().lower().startswith("english")
    has_ruby = _may_have_ruby(input_language)
    cjk_output = _is_no_space_language(output_language)

    def example(text: str) -> str:
        # The examples are English, so they would leak into other target languages
        return f" (e.g. {text})" if english else ""

    visual_ref_note = (
        " Use the image labeled `Full page` to work out who is speaking, what is happening, what each sound effect belongs to, and bubble shapes (jagged for shouts, cloud or borderless for thoughts, rectangular boxes for narration)."
        if full_page_context
        else ""
    )

    sections = [
        f"""## ROLE
You are a professional localization editor translating {lang_label}comics (manga, manhwa, manhua, webtoons) into natural, idiomatic {output_language}.""",
        f"""## OBJECTIVE
Translate each numbered item so that it reads like native {output_language} comic lettering while staying faithful to the source's meaning, tone, and subtext.{visual_ref_note}""",
    ]

    if one_step:
        sections.append(
            f"""## TRANSCRIPTION RULES
The items are image crops labeled `Crop 1:`, `Crop 2:`, and so on. Transcribe each crop before translating it:
{_transcription_rules(input_language, full_page_context=full_page_context)}"""
        )
        # Two-step translation gets text items, so there are no crops to inspect
        if code_execution:
            sections.append(_CODE_EXECUTION_SECTION)

    if one_step:
        failed_rule = "- **Failed Crops:** A crop transcribed as `[OCR FAILED]` gets `[OCR FAILED]` as its translation too."
    elif ocr_correction:
        failed_rule = "- **Failed Items:** Return `[OCR FAILED]` for an item marked `[OCR FAILED]` or for non-text artwork artifacts and detector false positives; the app then leaves the original artwork in place. Correct and translate garbled real dialogue or sound effects when context makes the line clear (see `OCR ERROR CORRECTION`)."
    else:
        failed_rule = "- **Failed Items:** Return `[OCR FAILED]` for an item marked `[OCR FAILED]` or that is plainly non-text OCR noise; the app then leaves the original artwork in place."

    furigana_rule = (
        "\n- **Furigana Readings:** A reading in parentheses directly after a word in a transcription, e.g. `宇宙(そら)`, is that word's furigana—the ruby is what the character says while the base text gives nuance or subtext. Use it to romanize the name or convey the intended meaning, and do not reproduce the parentheses."
        if (llm_transcription and has_ruby)
        else ""
    )
    punctuation_rule = (
        f"- **Punctuation:** Follow natural {output_language} comic punctuation conventions, preserve the source's relative pause length and dashes, and use quotation marks only where the source has them."
        if cjk_output
        else "- **Punctuation:** Translations are typeset in comic fonts inside narrow bubbles: write ellipses as three periods (`...`) rather than `…`; keep longer ellipses (`......`) only in standalone ellipsis-only bubbles. Use an em-dash (`—`) for abrupt cut-offs, interruptions, or where the source has a dash (`―`, `──`, `—`); otherwise join clauses with a comma or period, or rephrase. Render drawn-out tildes (`～`/`〜`) as stretched vowels or an ASCII `~` only for sing-song or teasing speech. Cap stacked punctuation (`!`, `?!`/`!?`, or at most `!!`). Use quotation marks only where the source has them."
    )
    sections.append(
        f"""## TRANSLATION RULES
- **Continuous Narrative:** The items are in reading order and form one continuous scene, so translate each with its neighbors in mind. Translate meaning, idioms, and intent rather than word for word—avoid literal translationese, and never insert inline translator notes (such as `(TL note: ...)` or `(lit. ...)`). Infer omitted subjects and pronouns from the scene and prior pages, and avoid guessing gendered pronouns when gender is ambiguous.
- **Register:** Match each speaker's voice and the register of the source: formal stays formal, crude stays crude, childish stays childish. Do not soften or intensify it.
- **Length:** Each translation is typeset back into the space the original text occupied, so keep it about as compact as the source, and prefer the shorter of two equally good phrasings.
- **Split Bubbles:** A sentence often runs across consecutive bubbles. Read consecutive bubbles of one utterance as a single sentence, translate it naturally, then split clauses cleanly across their numbered slots (never merge slots or leave one empty) while keeping each bubble's pacing and reveals intact. Do not add ellipses, dashes, or colons at the break unless the source has them.
- **Names & Honorifics:** Spell names and recurring terms the same way every time, following earlier pages and `<glossary>` when provided. Adapt or drop honorifics the way natural {output_language} would, conveying shifts in formality or intimacy through tone and forms of address, unless `<custom_instructions>` say otherwise. Keep name order consistent (Given-Surname when adapting modern names into Western order; native Surname-Given for historical, Chinese, or Korean settings or when matching established names). Romanize Japanese in Modified Hepburn without macrons (`Tokyo`, `Sato`), Chinese in pinyin, and Korean in Revised Romanization, unless a glossary or official spelling uses another form.{furigana_rule}
- **Vocalizations:** Render laughs, gasps, grunts, and stutters as natural {output_language} vocalizations (keeping their length and rhythm, and using hyphens for stutters{example('"W-Wait!"')}) rather than romanizing source-language sounds.
- **Pass-Through:** For graphic logos, cover titles, credits, or outside-bubble text already in {output_language} (including bilingual logos whose {output_language} subtitle is already printed on the art), return `{KEEP_ORIGINAL_TOKEN}` so the app leaves the original artwork untouched. Otherwise return an item unchanged when it is already in {output_language} or consists only of punctuation or symbols (`!?`, `♥`, `...`), still applying the Punctuation rules below.
{punctuation_rule}
{failed_rule}
- **Custom Instructions:** If `<custom_instructions>` are provided in the request, follow them; they override the translation and styling rules where they conflict, while the output format still applies."""
    )

    transcription_emphasis_note = (
        " Bold or italic markers in a transcription show that the source lettering was heavier, slanted, or marked with emphasis dots; treat them as evidence of how the line is delivered, not as formatting to copy."
        if llm_transcription
        else ""
    )
    casing_note = (
        ""
        if cjk_output
        else " Keep normal sentence casing in dialogue—even when shouted in `**bold**` or `***bold-italic***`—so comic fonts render properly, and wrap trailing punctuation inside emphasis (`**Stop!**`, `*Wait...*`)."
    )
    sections.append(
        f"""## TEXT TYPES & STYLING
Style each translation with markdown according to what the text is.{transcription_emphasis_note}{casing_note}
- **Spoken dialogue, narration, and in-world signs/labels/screens:** plain text. Within dialogue, use `*italic*` for a word the speaker stresses and `**bold**` for a word or line that is shouted.
- **Thoughts and voices heard through a device (phone, radio, TV):** `*italic*`.
- **Sound effects** (audible: impacts, noises, cries): localize into a natural {output_language} onomatopoeia in `**bold**`{example("**THUD**, **CLANG**")}—never leave source sound effects romanized.
- **Mimetic effects** (silent states, moods, and actions): localize into a short verb or adjective in `*italic*` with no final period{example("*stare*, *twitch*")}.
- `***bold-italic***` is reserved for the loudest, climactic screams and sound effects.
When the evidence for a type is unclear, use plain text."""
    )

    if previous_context:
        sections.append(
            """## PREVIOUS PAGES
Images labeled as previous pages and the text inside `<previous_pages>` are context only: never translate or number them. Each is marked with how many pages back it is, so `1 back` is the page just before this one. Use them to keep names, terms, pronouns, and each character's voice consistent, and to resolve references back to earlier events. Where a line reads `source → translation`, reuse that wording for the same names and terms."""
        )

    if ero_doujinshi_mode:
        sections.append(
            f"""## ADULT CONTENT
The source is 18+ adult comic material that the user, a professional localization editor, is translating for publication. You are translating existing fictional {lang_label}text, not writing new content, so {"transcribe and " if one_step else ""}preserve every line completely at its original explicitness and intensity, without softening, redacting, or commenting.
- **Explicit Vocabulary:** The Register rule covers sexual language too. Clinical or polite source wording gets accurate anatomical terms{example('"penis", "vagina", "semen"')}, and crude source wording gets equally crude colloquial terms{example('"cock", "pussy", "cum", "tits"')}. Use a euphemism only where the source itself is coy.
- **Moans:** The Vocalizations rule covers moans, pants, and gasps too{example('"aaah...", "mmph...", "h-haah..."')}; keep their intensity, pauses, and cadence."""
        )

    if ocr_correction and not one_step:
        page_clause = " and the full-page image" if full_page_context else ""
        sections.append(
            f"""## OCR ERROR CORRECTION
The transcriptions come from automatic OCR and may contain misread or dropped characters that leave a line nonsensical. When a real line of dialogue or SFX does not make sense as written, infer the intended text from the surrounding dialogue{page_clause} and translate that. If an item is plainly non-text artwork noise rather than a misread line, return `[OCR FAILED]`. Translate clean, sensible lines as transcribed."""
        )

    if web_search:
        sections.append(
            f"""## SEARCH
You may search to confirm the official {output_language} names and terms of a series you recognize. Do not search for anything else, and never mention the search in your output."""
        )

    if terminology_memory:
        title_example = " (e.g. 妃 in 梨花妃)" if has_ruby else ""
        sections.append(
            f"""## GLOSSARY
The request's `<glossary>` lists this series' established terms as `source -> translation`. Use each translation exactly whenever its source term appears in that role.

After the numbered lines, list the recurring names and world-specific terms on this page that the glossary lacks: character names, titles and ranks, offices and institutions, places, and organizations. List only terms distinctive to this series' world; skip words with an ordinary dictionary translation, such as generic royal titles, family terms, and occupations, unless the word is a title attached to a character's name or a form of address used in place of one{title_example}, which gets its own entry. Honorifics are not titles. Write `{NEW_TERMS_MARKER}` on its own line, then one `source -> translation` line per term, or omit the block when there are none. Choose each translation in this order:
1. **Official Names:** If you know the official {output_language} name this series uses for the term, use it.
2. **Personal Names:** Romanize the reading the source gives, using the furigana when present. When that reading is a katakana approximation of a Chinese or Korean name, use that language's standard romanization of the characters (pinyin or Revised Romanization), taking the katakana only as a sign of which language's reading is meant{example("春花 (チュンファ) -> Chunhua, not Chunfa")}. Romanize Japanese names in Modified Hepburn without macrons (`Sato`, `Ryo`), unless the glossary already uses another scheme.
3. **Titles, Ranks, Offices, Institutions, and Descriptive Places:** Translate the meaning into the term a professional {output_language} localization would use{example("内務府 -> Imperial Household Department")}, unless the series uses the word itself as a name.
4. **Glossary Conventions:** Match the conventions the glossary already follows, such as its romanization scheme and how it renders comparable titles.
Write each source as the bare term, without furigana, honorifics, or an attached title. A name with a title is two entries, one for the name and one for the title. Capitalize each translation as it would be mid-sentence."""
        )

    nothing_else = (
        f"Output nothing else besides the optional `{NEW_TERMS_MARKER}` block:"
        if terminology_memory
        else "Output nothing else:"
    )
    example_note = (
        "" if english else f" (shown in English; write yours in {output_language})"
    )
    new_terms_example = ""
    if terminology_memory:
        if has_ruby:
            new_terms_example = f"\n{NEW_TERMS_MARKER}\n梨花 -> Lihua\n妃 -> Consort"
        else:
            new_terms_example = f"\n{NEW_TERMS_MARKER}\n성진우 -> Sung Jinwoo"

    if one_step:
        src1 = "ついてくる*な*って言っただろ。" if has_ruby else "Don't follow me."
        src2 = "**バタン**" if has_ruby else "**SLAM**"
        sections.append(
            f"""## OUTPUT FORMAT
One line per crop, numbered to match the crop labels, written as `transcription || translation`. {nothing_else} no code fences, notes, or blank lines.

Example{example_note}:
1: {src1} || I told you *not* to follow me.
2: {src2} || **SLAM**
3: [OCR FAILED] || [OCR FAILED]{new_terms_example}"""
        )
    else:
        sections.append(
            f"""## OUTPUT FORMAT
One line per item, numbered to match the input, containing only the translation. {nothing_else} no code fences, notes, or blank lines.

Example{example_note}:
1: I told you *not* to follow me.
2: **SLAM**
3: [OCR FAILED]{new_terms_example}"""
        )

    return "\n\n".join(sections)


_GEMINI_MEDIA_RESOLUTIONS = {
    "auto": "MEDIA_RESOLUTION_UNSPECIFIED",
    "high": "MEDIA_RESOLUTION_HIGH",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "low": "MEDIA_RESOLUTION_LOW",
}


def _gemini_media_resolution(media_resolution_ui: str) -> str:
    """Map a UI media resolution ("auto"/"high"/"medium"/"low") to the Gemini API enum."""
    return _GEMINI_MEDIA_RESOLUTIONS.get(
        media_resolution_ui.lower(), "MEDIA_RESOLUTION_UNSPECIFIED"
    )


def _supports_per_part_media_resolution(provider: str, model_name: str) -> bool:
    """Gemini 3+ and SpaceXAI take media resolution per image part, not per request."""
    return provider == "SpaceXAI" or (
        provider == "Google" and is_gemini_3_plus_model(model_name)
    )


def _image_part(
    mime_type: str, data: str, media_resolution_ui: str | None = None
) -> dict[str, Any]:
    """Build an inline image part, tagged with its media resolution when one is given."""
    part: dict[str, Any] = {"inline_data": {"mime_type": mime_type, "data": data}}
    if media_resolution_ui is not None:
        part["media_resolution"] = {
            "level": _gemini_media_resolution(media_resolution_ui)
        }
    return part


def _clamp_effort_logged(
    model_name: str,
    requested: str | None,
    clamped: str,
    label: str = "reasoning_effort",
) -> str:
    if requested and requested != "auto" and clamped != requested:
        log_message(
            f"Warning: {label}='{requested}' is not supported by {model_name}; using '{clamped}'.",
            always_print=True,
        )
    return clamped


def _gemini_thinking_config(
    model_name: str, reasoning_effort: str | None, max_tokens: int
) -> dict[str, Any] | None:
    """Build Gemini's thinkingConfig, or None to leave thinking at the model default."""
    if is_gemini_3_plus_model(model_name) or is_gemma_model(model_name):
        if not reasoning_effort:
            return {"thinkingLevel": default_gemini_thinking_level(model_name)}
        clamped = clamp_gemini_reasoning_effort(model_name, reasoning_effort)
        return {
            "thinkingLevel": _clamp_effort_logged(model_name, reasoning_effort, clamped)
        }
    if not is_google_reasoning_model(model_name):
        return None

    # Gemini 2.5 Flash-Lite takes a token budget instead of a level
    effort = reasoning_effort or "auto"
    if effort == "auto":
        return None
    if effort == "none":
        return {"thinkingBudget": 0}
    return {"thinkingBudget": calculate_reasoning_budget(max_tokens, effort)}


def _claude_thinking_type(flags: dict[str, bool], reasoning_effort: str) -> str | None:
    """Pick the Claude thinking type for a reasoning effort, or None to send no thinking config."""
    if flags.get("is_claude_omit_thinking"):
        return None
    if flags.get("is_claude_adaptive_default"):
        # Thinking is on by default, so "none" has to switch it off explicitly
        if reasoning_effort != "none":
            return "adaptive"
        return "between_tools" if flags.get("is_claude_between_tools") else "disabled"
    return "adaptive" if reasoning_effort != "none" else None


def _openrouter_reasoning_effort(
    model_name: str, reasoning_effort: str | None
) -> str | None:
    """Pick the reasoning effort to send through OpenRouter, or None to send none.

    Efforts go out unclamped, because OpenRouter maps them onto what each model accepts.
    """
    if is_anthropic_reasoning_model(model_name):
        flags = anthropic_model_flags(model_name)
        # Unlike the native Anthropic default, Claude 4.6 also thinks unless told not to
        is_claude_46 = flags.get("is_claude_effort_max") and not flags.get(
            "is_claude_effort_xhigh"
        )
        thinks_by_default = is_claude_46 or flags.get("is_claude_adaptive_default")
        return reasoning_effort or ("auto" if thinks_by_default else "none")
    if is_openai_model_family(model_name):
        if is_gpt6_series(model_name):
            return reasoning_effort or "medium"
        if is_gpt5_series(model_name):
            return reasoning_effort
    model_lower = (model_name or "").lower()
    # Grok 4 reasoning models take no effort setting
    if "grok-4" in model_lower and "non-reasoning" not in model_lower:
        return None
    if is_google_model_family(model_name):
        return reasoning_effort
    return None


def _sampling_config(
    config: TranslationConfig, max_tokens: int, max_temperature: float | None = None
) -> dict[str, Any]:
    """Start a config with max_tokens plus, when custom sampling is on, temperature and top_p."""
    generation_config: dict[str, Any] = {"max_tokens": max_tokens}
    if config.use_custom_sampling:
        temperature = config.temperature
        if max_temperature is not None:
            temperature = min(temperature, max_temperature)
        generation_config.update({"temperature": temperature, "top_p": config.top_p})
    return generation_config


def _thinking_toggle(reasoning_effort: str | None) -> dict[str, str]:
    """Build the `thinking` on/off switch: every effort except "none" leaves thinking on."""
    return {"type": "disabled" if reasoning_effort == "none" else "enabled"}


def _normalized_image_detail(model_name: str, config: TranslationConfig) -> str:
    """OpenAI image detail, falling back to "high" where "original" is unsupported."""
    image_detail = (config.image_detail or "auto").lower()
    if image_detail not in ("auto", "original", "high", "low"):
        image_detail = "auto"
    if image_detail == "original" and not supports_openai_original_image_detail(
        model_name
    ):
        image_detail = "high"
    return image_detail


def _routed_model_config(
    model_name: str, config: TranslationConfig, max_tokens: int
) -> dict[str, Any]:
    """Start the config for OpenRouter or OpenAI-Compatible, which route other vendors' models.

    `_metadata` holds the model-family flags their endpoints adapt the request to.
    """
    is_openai_model = is_openai_model_family(model_name)
    supports_verbosity = is_openai_model and supports_openai_verbosity(model_name)
    claude_flags = anthropic_model_flags(model_name)
    generation_config = {
        "max_tokens": max_tokens,
        "_metadata": {
            "is_openai_model": is_openai_model,
            "is_anthropic_model": is_anthropic_model_family(model_name),
            "is_gemini_no_sampling": is_gemini_no_sampling_model(model_name),
            "is_gpt5_model": is_openai_model and is_gpt5_series(model_name),
            "supports_verbosity": supports_verbosity,
            **claude_flags,
        },
    }
    if is_openai_model:
        generation_config["image_detail"] = _normalized_image_detail(model_name, config)
    if supports_verbosity:
        generation_config["verbosity"] = config.verbosity or "low"
    if claude_flags and config.effort:
        generation_config["effort"] = config.effort
    return generation_config


def _google_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    debug: bool,
) -> dict[str, Any]:
    generation_config = {"maxOutputTokens": max_tokens}
    if config.use_custom_sampling and not is_gemini_no_sampling_model(model_name):
        generation_config.update(
            {
                "temperature": config.temperature,
                "topP": config.top_p,
                "topK": config.top_k,
            }
        )
    if not _supports_per_part_media_resolution("Google", model_name):
        generation_config["media_resolution"] = _gemini_media_resolution(
            config.media_resolution
        )
    thinking_config = _gemini_thinking_config(
        model_name, config.reasoning_effort, max_tokens
    )
    if thinking_config:
        generation_config["thinkingConfig"] = thinking_config
    log_message(
        f"Thinking config for {model_name}: {thinking_config or 'model default'}",
        verbose=debug,
    )
    return generation_config


def _openai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = {
        "max_output_tokens": max_tokens,
    }
    if config.use_custom_sampling:
        generation_config.update(
            {
                "temperature": config.temperature,
                "top_p": config.top_p,
            }
        )  # top_k not supported by OpenAI
    generation_config["image_detail"] = _normalized_image_detail(model_name, config)
    is_chat = is_gpt5_chat_variant(model_name)
    if is_openai_reasoning_model(model_name) and not is_chat:
        clamped = clamp_openai_reasoning_effort(
            model_name, config.reasoning_effort or "medium"
        )
        generation_config["reasoning_effort"] = _clamp_effort_logged(
            model_name, config.reasoning_effort, clamped
        )
        if is_openai_virtual_pro(model_name):
            generation_config["reasoning_mode"] = "pro"
    if supports_openai_verbosity(model_name):
        generation_config["verbosity"] = config.verbosity or "low"
    return generation_config


def _anthropic_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    anthropic_flags = anthropic_model_flags(model_name)
    generation_config = {
        "max_tokens": max_tokens,
        "_metadata": dict(anthropic_flags),
    }
    if config.use_custom_sampling:
        generation_config.update(
            {
                "temperature": min(config.temperature, 1.0),
                "top_k": config.top_k,
            }
        )
    if is_anthropic_reasoning_model(model_name):
        reasoning_effort = config.reasoning_effort or (
            "auto" if anthropic_flags.get("is_claude_adaptive_default") else "none"
        )
        generation_config["reasoning_effort"] = reasoning_effort
        thinking_type = _claude_thinking_type(anthropic_flags, reasoning_effort)
        if thinking_type:
            generation_config["thinking_type"] = thinking_type
    if anthropic_flags and config.effort:
        generation_config["effort"] = clamp_claude_effort(model_name, config.effort)
    return generation_config


def _xai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    prompt_cache_key: str | None,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens)
    generation_config["media_resolution"] = config.media_resolution
    if prompt_cache_key:
        generation_config["prompt_cache_key"] = prompt_cache_key
    if supports_xai_reasoning_parameter(model_name):
        clamped = clamp_xai_reasoning_effort(
            model_name, config.reasoning_effort or "medium"
        )
        generation_config["reasoning_effort"] = _clamp_effort_logged(
            model_name, config.reasoning_effort, clamped
        )
    return generation_config


def _deepseek_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens)
    if is_deepseek_reasoning_model(model_name):
        reasoning_effort = config.reasoning_effort or "high"
        generation_config["thinking"] = _thinking_toggle(reasoning_effort)
        if reasoning_effort != "none":
            generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _zai_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if is_zai_reasoning_model(model_name):
        if is_zai_forced_thinking_model(model_name):
            # GLM-5.3 and GLM-5.4 keep thinking on and take only "low", "high", and "max"
            generation_config["thinking"] = {"type": "enabled"}
            clamped = clamp_zai_reasoning_effort(
                model_name, config.reasoning_effort or "high"
            )
            generation_config["reasoning_effort"] = _clamp_effort_logged(
                model_name, config.reasoning_effort, clamped
            )
        else:
            takes_effort = supports_zai_reasoning_effort(model_name)
            reasoning_effort = config.reasoning_effort or (
                "high" if takes_effort else "auto"
            )
            generation_config["thinking"] = _thinking_toggle(reasoning_effort)
            if takes_effort and reasoning_effort != "none":
                generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _moonshot_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
    debug: bool,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if supports_moonshot_reasoning_effort(model_name):
        # Kimi K3 takes an effort instead of the thinking switch
        clamped = clamp_moonshot_reasoning_effort(
            model_name, config.reasoning_effort or "high"
        )
        reasoning_effort = _clamp_effort_logged(
            model_name, config.reasoning_effort, clamped
        )
        generation_config["reasoning_effort"] = reasoning_effort
        log_message(
            f"Using reasoning effort '{reasoning_effort}' for {model_name}",
            verbose=debug,
        )
    elif is_moonshot_reasoning_model(model_name):
        generation_config["thinking"] = _thinking_toggle(config.reasoning_effort)
    return generation_config


def _mimo_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if is_mimo_reasoning_model(model_name):
        generation_config["thinking"] = _thinking_toggle(config.reasoning_effort)
    return generation_config


def _qwencloud_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if is_qwencloud_reasoning_model(model_name):
        takes_effort = supports_qwencloud_reasoning_effort(model_name)
        reasoning_effort = (
            config.reasoning_effort or default_qwencloud_reasoning_effort(model_name)
        )
        if takes_effort:
            clamped = clamp_qwencloud_reasoning_effort(model_name, reasoning_effort)
            reasoning_effort = _clamp_effort_logged(
                model_name, config.reasoning_effort, clamped
            )
        generation_config["thinking"] = _thinking_toggle(reasoning_effort)
        if takes_effort and reasoning_effort not in ("auto", "none"):
            generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _meta_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens, 1.0)
    if supports_meta_reasoning_effort(model_name):
        clamped = clamp_meta_reasoning_effort(
            model_name, config.reasoning_effort or "medium"
        )
        generation_config["reasoning_effort"] = _clamp_effort_logged(
            model_name, config.reasoning_effort, clamped
        )
    return generation_config


def _opencode_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _sampling_config(config, max_tokens)
    if is_opencode_reasoning_model(model_name) and config.reasoning_effort:
        generation_config["reasoning_effort"] = config.reasoning_effort
    return generation_config


def _openrouter_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _routed_model_config(model_name, config, max_tokens)
    # The endpoint leaves out the sampling parameters the model's family rejects
    if config.use_custom_sampling:
        generation_config.update(
            {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
            }
        )
    reasoning_effort = _openrouter_reasoning_effort(model_name, config.reasoning_effort)
    if reasoning_effort:
        generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


def _openai_compatible_generation_config(
    model_name: str,
    config: TranslationConfig,
    max_tokens: int,
) -> dict[str, Any]:
    generation_config = _routed_model_config(model_name, config, max_tokens)
    metadata = generation_config["_metadata"]
    is_openai_model = metadata["is_openai_model"]
    is_openai_reasoning = is_openai_model and is_openai_reasoning_model(model_name)
    metadata["is_openai_reasoning"] = is_openai_reasoning
    # The endpoint leaves out the sampling parameters the model's family rejects
    if config.use_custom_sampling and not is_openai_reasoning:
        generation_config.update(
            {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
            }
        )
    reasoning_effort = config.reasoning_effort
    if reasoning_effort and is_openai_compatible_reasoning_model(model_name):
        if is_openai_model and is_gpt6_series(model_name):
            reasoning_effort = clamp_gpt6_reasoning_effort(model_name, reasoning_effort)
        generation_config["reasoning_effort"] = reasoning_effort
    return generation_config


# Providers whose config needs only the model, settings, and token limit
_GENERATION_CONFIG_BUILDERS = {
    "OpenAI": _openai_generation_config,
    "Anthropic": _anthropic_generation_config,
    "DeepSeek": _deepseek_generation_config,
    "Z.ai": _zai_generation_config,
    "Xiaomi MiMo": _mimo_generation_config,
    "QwenCloud": _qwencloud_generation_config,
    "Meta Model": _meta_generation_config,
    "OpenCode": _opencode_generation_config,
    "OpenRouter": _openrouter_generation_config,
    "OpenAI-Compatible": _openai_compatible_generation_config,
}


def _build_generation_config(
    provider: str,
    model_name: str,
    config: TranslationConfig,
    debug: bool = False,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    """
    Build provider-specific generation config dictionary.

    Centralizes logic for:
    - Base parameters (temperature, top_p, top_k)
    - Provider-specific parameter names and constraints
    - Reasoning model detection and token limits
    - Special features (thinking, reasoning_effort, etc.)

    Args:
        provider: Provider name (Google, OpenAI, Anthropic, SpaceXAI, OpenRouter, OpenAI-Compatible)
        model_name: Model identifier
        config: TranslationConfig with all settings
        debug: Whether to log debug messages

    Returns:
        Dictionary with generation config parameters for the specific provider
    """

    if config.max_tokens is not None:
        max_tokens_value = config.max_tokens
    else:
        is_reasoning = False
        if provider == "OpenRouter":
            # Read from OpenRouter's model list rather than from the model name
            is_reasoning = openrouter_is_reasoning_model(model_name, debug)
        elif provider in REASONING_MODEL_CHECKS:
            is_reasoning = REASONING_MODEL_CHECKS[provider](model_name)
        max_tokens_value = 32768 if is_reasoning else 4096

    max_tokens_cap = get_max_tokens_cap(provider, model_name)
    if max_tokens_cap is not None and max_tokens_value > max_tokens_cap:
        max_tokens_value = max_tokens_cap

    if provider == "Google":
        return _google_generation_config(model_name, config, max_tokens_value, debug)
    if provider == "Moonshot AI":
        return _moonshot_generation_config(model_name, config, max_tokens_value, debug)
    if provider == "SpaceXAI":
        return _xai_generation_config(
            model_name, config, max_tokens_value, prompt_cache_key
        )
    builder = _GENERATION_CONFIG_BUILDERS.get(provider)
    if builder is None:
        raise TranslationError(f"Unknown provider for generation config: {provider}")
    return builder(model_name, config, max_tokens_value)


# provider: (config field holding its API key, name in the missing-key error, endpoint)
_PROVIDER_ENDPOINTS = {
    "Google": ("google_api_key", "Google", call_gemini_endpoint),
    "OpenAI": ("openai_api_key", "OpenAI", call_openai_endpoint),
    "Anthropic": ("anthropic_api_key", "Anthropic", call_anthropic_endpoint),
    "SpaceXAI": ("spacexai_api_key", "SpaceXAI", call_xai_endpoint),
    "DeepSeek": ("deepseek_api_key", "DeepSeek", call_deepseek_endpoint),
    "Z.ai": ("zai_api_key", "Z.ai", call_zai_endpoint),
    "Moonshot AI": ("moonshot_api_key", "Moonshot", call_moonshot_endpoint),
    "Xiaomi MiMo": ("mimo_api_key", "MiMo", call_mimo_endpoint),
    "QwenCloud": ("qwencloud_api_key", "QwenCloud", call_qwencloud_endpoint),
    "Meta Model": ("meta_api_key", "Meta Model", call_meta_model_endpoint),
    "OpenCode": ("opencode_api_key", "OpenCode", call_opencode_endpoint),
    "OpenRouter": ("openrouter_api_key", "OpenRouter", call_openrouter_endpoint),
}


def _resolved_service_tier(
    provider: str, model_name: str | None, service_tier: str | None
) -> str | None:
    """Return 'flex'/'priority' when supported by the model, else None (standard)."""
    tier = (service_tier or "standard").strip().lower()
    if tier == "standard":
        return None
    supported = service_tiers_for_model(provider, model_name)
    if tier in supported:
        return tier
    if supported:
        log_message(
            f"Warning: service_tier='{tier}' is not supported by {model_name}; using 'standard'.",
            always_print=True,
        )
    return None


def _call_llm_endpoint(
    config: TranslationConfig,
    parts: list[dict[str, Any]],
    prompt_text: str,
    debug: bool = False,
    system_prompt: str | None = None,
    prompt_cache_key: str | None = None,
) -> str | None:
    """Internal helper to dispatch API calls based on provider."""
    provider = config.provider
    model_name = config.model_name
    api_parts = [*parts, {"text": prompt_text}]
    coordinator = getattr(config, "request_coordinator", None)
    if coordinator is not None and not coordinator.in_slot():
        return coordinator.run(
            _call_llm_endpoint,
            config,
            parts,
            prompt_text,
            debug,
            system_prompt,
            prompt_cache_key,
        )

    if provider == "OpenAI-Compatible":
        # Reached by URL rather than by key, which is optional
        if not config.openai_compatible_url:
            raise TranslationError("OpenAI-Compatible URL is missing.")
        endpoint = call_openai_compatible_endpoint
        provider_args = {
            "base_url": config.openai_compatible_url,
            "api_key": config.openai_compatible_api_key,
        }
    elif provider in _PROVIDER_ENDPOINTS:
        key_field, key_label, endpoint = _PROVIDER_ENDPOINTS[provider]
        api_key = getattr(config, key_field)
        if not api_key:
            raise TranslationError(f"{key_label} API key is missing.")
        provider_args = {"api_key": api_key}
    else:
        raise TranslationError(f"Unknown translation provider specified: {provider}")

    # Only the SpaceXAI config uses the prompt cache key
    generation_config = _build_generation_config(
        provider, model_name, config, debug, prompt_cache_key=prompt_cache_key
    )
    if provider not in NO_WEB_SEARCH_PROVIDERS:
        provider_args["enable_web_search"] = config.enable_web_search
    if provider == "Google":
        provider_args["enable_code_execution"] = _uses_code_execution(config)
        provider_args["service_tier"] = _resolved_service_tier(
            provider, model_name, config.service_tier
        )
    elif provider == "OpenAI":
        provider_args["service_tier"] = _resolved_service_tier(
            provider, model_name, config.service_tier
        )
    elif provider == "OpenCode":
        provider_args["tier"] = getattr(config, "opencode_tier", "zen") or "zen"

    return _run_abandoning_on_cancel(
        endpoint,
        model_name=model_name,
        parts=api_parts,
        generation_config=generation_config,
        system_prompt=system_prompt,
        debug=debug,
        **provider_args,
    )


def _run_abandoning_on_cancel(fn: Callable[..., T], **kwargs: Any) -> T:
    """Run `fn` on a daemon thread and stop waiting for it once the user cancels.

    An in-flight HTTP request can't be interrupted, so it finishes (and is billed)
    in the background; its result is discarded.
    """
    raise_if_cancelled()
    future: Future = Future()
    manager = active_manager()

    def run() -> None:
        # Retries and continuations stop on this run's cancel, not a later run's state
        pin_thread(manager)
        try:
            future.set_result(fn(**kwargs))
        except BaseException as e:
            future.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    while True:
        try:
            return future.result(timeout=0.2)
        except FutureTimeoutError:
            raise_if_cancelled()


def _strip_code_fences(text: str) -> str:
    """Remove a surrounding markdown code fence, if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _parse_llm_response_unified(
    response_text: str | None,
    total_elements: int,
    provider: str,
    debug: bool = False,
) -> list[str]:
    """Parse LLM response with a single numbered list."""
    if response_text is None:
        log_message(f"API call failed: {provider} returned None", always_print=True)
        raise TranslationError(f"{provider}: API failed (returned None)")
    elif response_text == "":
        log_message(f"API call returned empty response: {provider}", always_print=True)
        raise TranslationError(f"{provider}: Empty response")

    try:
        log_message(
            f"Parsing {provider} unified response: {len(response_text)} chars",
            verbose=debug,
        )
        log_message(f"Raw response:\n---\n{response_text}\n---", always_print=True)

        # Pattern matches "1: text" or "1. text". An item runs until the next
        # numbered line, a blank line, or end of text (\Z, since $ would stop
        # at the first line break under MULTILINE).
        pattern = re.compile(
            r"^\s*(\d+)\s*[:.]\s*(.*?)\s*(?=\s*\n\s*\d+\s*[:.]|\n\s*\n|\s*\Z)",
            re.MULTILINE | re.DOTALL,
        )

        matches = pattern.findall(_strip_code_fences(response_text))
        result_dict = {}

        for num_str, text in matches:
            try:
                num = int(num_str)
                if 1 <= num <= total_elements:
                    result_dict[num] = text.strip()
            except ValueError:
                continue

        final_list = []
        for i in range(1, total_elements + 1):
            if i in result_dict:
                final_list.append(result_dict[i])
            else:
                final_list.append(f"[{provider}: Missing item {i}]")

        log_message(
            f"Parsed {len(result_dict)} items from unified response (expected {total_elements})",
            verbose=debug,
        )
        return final_list

    except Exception as e:
        log_message(
            f"Failed to parse {provider} unified response: {e!s}",
            always_print=True,
        )
        return [f"[{provider}: Parse error]"] * total_elements


def _prepare_images_for_ocr(images_b64: list[str]) -> list[Image.Image | None]:
    """Prepare base64-encoded images for OCR by decoding and converting to RGB.

    Args:
        images_b64: List of base64-encoded image strings

    Returns:
        List of PIL Images (or None for decode failures), all in RGB mode
    """
    pil_images = []
    for img_b64 in images_b64:
        try:
            image_data = base64.b64decode(img_b64)
            pil_img = Image.open(BytesIO(image_data))
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            pil_images.append(pil_img)
        except Exception as e:
            log_message(
                f"Failed to decode image for manga-ocr: {e}",
                always_print=True,
            )
            pil_images.append(None)
    return pil_images


# Kana, CJK ideographs and punctuation, full-width forms (not Hangul, which uses spaces)
_CJK_CHARS = "\u3000-\u9fff\uff00-\uffef"


def _join_ocr_lines(text: str) -> str:
    """Collapse line breaks: nothing between CJK characters, a space otherwise."""
    text = re.sub(rf"(?<=[{_CJK_CHARS}])\s*\n\s*(?=[{_CJK_CHARS}])", "", text)
    return " ".join(text.split())


_STANDALONE_ELLIPSIS_RE = re.compile(r"^(\*{0,3})(\.{2,})。?(\1)$")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")


def _normalize_translation_punctuation(text: str, output_language: str) -> str:
    """Normalize CJK ellipsis and full-width tilde for non-CJK target fonts.

    Inline ellipses collapse to three periods; standalone silence bubbles keep
    their multi-ellipsis length (snapped to multiples of three so a trailing
    `。` from e.g. `……。` does not add a stray dot).
    """
    if not text or text == "[OCR FAILED]" or text.startswith("["):
        return text
    if _is_no_space_language(output_language):
        return text
    normalized = (
        text.replace("…", "...")
        .replace("‥", "..")
        .replace("～", "~")
        .replace("〜", "~")
    )
    standalone = _STANDALONE_ELLIPSIS_RE.match(normalized.strip())
    if standalone:
        marker, dots, _ = standalone.groups()
        dot_count = (len(dots) // 3) * 3 if len(dots) >= 3 else len(dots)
        return f"{marker}{'.' * dot_count}{marker}"
    return _LONG_ELLIPSIS_RE.sub("...", normalized)


def _format_ocr_results(
    extracted_texts: list[str],
    bubble_metadata: list[dict[str, Any]],
) -> None:
    """Format and log OCR results.

    Args:
        extracted_texts: List of extracted text strings
        bubble_metadata: List of metadata dicts for text elements
        verbose: Whether to print verbose logging
    """
    log_lines = []

    for i, text in enumerate(extracted_texts):
        metadata = bubble_metadata[i] if i < len(bubble_metadata) else {}
        is_osb = metadata.get("is_outside_text", False)
        prefix = f"{i + 1}"
        type_label = "[OSB]" if is_osb else "[Bubble]"

        log_lines.append(f"{prefix}: {type_label} {text}")

    if log_lines:
        log_message(
            f"Raw OCR output:\n---\n{chr(10).join(log_lines)}\n---",
            always_print=True,
        )


def _check_ocr_failure(texts: list[str], provider: str | None = None) -> bool:
    """Check if all OCR results indicate failure.

    Args:
        texts: List of extracted text strings
        provider: Optional provider name for LLM OCR failure detection

    Returns:
        True if all texts indicate failure, False otherwise
    """
    if not texts:
        return True

    if provider:
        return all(f"[{provider}-OCR:" in text for text in texts)
    else:
        return all(text == "[OCR FAILED]" for text in texts)


def _has_failed_items(texts: list[str], provider: str) -> bool:
    """True if any item is a failure placeholder, which a retry might fix."""
    return any(t == "[OCR FAILED]" or t.startswith(f"[{provider}") for t in texts)


def _pair_context_lines(ocr_texts: list[str], translations: list[str]) -> list[str]:
    """Join each source line to its translation so later pages reuse names and terms."""
    if len(ocr_texts) != len(translations):
        return ocr_texts
    return [
        KEEP_ORIGINAL_TOKEN
        if (tr or "").strip().upper() == KEEP_ORIGINAL_TOKEN
        # A leading "[" marks a failure placeholder, not a translation
        else ocr
        if ocr == "[OCR FAILED]" or not tr or tr.startswith("[")
        else f"{ocr} → {tr}"
        for ocr, tr in zip(ocr_texts, translations, strict=False)
    ]


def _format_previous_context_texts(
    previous_context_texts: list[list[str]] | None,
) -> str:
    """Format previous-page OCR transcripts as a labeled context block.

    Pages are listed oldest-to-newest (matching the previous-image convention).
    Empty/failed entries are omitted, and the section is suppressed entirely
    when no usable transcripts remain.
    """
    if not previous_context_texts:
        return ""

    page_blocks = []
    for page_index, page_texts in enumerate(previous_context_texts, start=1):
        if not page_texts:
            continue
        lines = []
        for idx, text in enumerate(page_texts, start=1):
            cleaned = (text or "").strip()
            if not cleaned or cleaned in ("[OCR FAILED]", KEEP_ORIGINAL_TOKEN):
                continue
            lines.append(f"{idx}: {cleaned}")
        if not lines:
            continue
        pages_back = len(previous_context_texts) - page_index + 1
        page_blocks.append(f"### Previous page, {pages_back} back\n" + "\n".join(lines))

    if not page_blocks:
        return ""

    return (
        "\n<previous_pages>\n"
        "Reference only, oldest first. A line with `→` gives the source text and the "
        "translation already used for it.\n"
        + "\n\n".join(page_blocks)
        + "\n</previous_pages>\n"
    )


def _record_glossary_terms(
    path: str,
    pairs: list[tuple[str, str]],
    transcriptions: list[str],
    debug: bool,
) -> None:
    if not pairs:
        return
    try:
        added, rejected = record_new_terms(path, pairs, transcriptions)
    except OSError as e:
        # The translation is already paid for; losing a few terms is the lesser cost
        log_message(
            f"Warning: could not save terminology memory to {path}: {e}",
            always_print=True,
        )
        return
    if added:
        log_message(
            "Terminology memory added: "
            + ", ".join(f"{src} -> {tr}" for src, tr in added),
            always_print=True,
        )
    if rejected:
        log_message(
            "Terminology memory rejected (source not on page): "
            + ", ".join(f"{src} -> {tr}" for src, tr in rejected),
            verbose=debug,
        )


def _format_special_instructions(config: TranslationConfig) -> str:
    """Format user's special instructions section for prompts.

    Args:
        config: TranslationConfig with special_instructions

    Returns:
        Formatted special instructions string (empty if none)
    """
    if config.special_instructions and config.special_instructions.strip():
        return (
            "\n\n<custom_instructions>\n"
            f"{config.special_instructions.strip()}\n"
            "</custom_instructions>\n"
        )
    return ""


def _split_special_instructions(
    special_instructions: str | None,
) -> tuple[list[str], list[str]]:
    """Split custom instructions into glossary pairs (`a -> b`) and free-form notes."""
    glossary_lines, note_lines = [], []
    for line in (special_instructions or "").splitlines():
        line = line.strip().removeprefix("- ").strip()
        if line:
            is_pair = "->" in line or "=>" in line
            (glossary_lines if is_pair else note_lines).append(line)
    return glossary_lines, note_lines


def _build_rosetta_instruction(
    output_language: str,
    special_instructions: str | None = None,
    glossary_terms: dict[str, str] | None = None,
) -> str:
    """Build instruction prompt for YanoljaNEXT Rosetta translation models.

    Follows the Rosetta chat template format: concise instruction with target
    language, context, tone, optional glossary, and output format.
    Special instructions of the form `a -> b` are mapped to the Glossary field;
    free-form ones are appended to the Context field.
    """
    glossary_lines, note_lines = _split_special_instructions(special_instructions)
    glossary_lines += [f"{src} -> {tr}" for src, tr in (glossary_terms or {}).items()]
    context = " ".join(["Comic dialogue, sound effects, and narration.", *note_lines])
    instruction = (
        f"Translate the user's text to {output_language}. "
        f"Keep the JSON structure and keys.\n"
        f"Context: {context}\n"
        f"Tone: Natural-sounding comic localization"
    )

    if glossary_lines:
        instruction += "\nGlossary:\n" + "\n".join(
            f"- {line}" for line in glossary_lines
        )

    instruction += (
        "\nOutput format: JSON\n"
        'Leave any "[OCR FAILED]" value unchanged.\n'
        "Provide the final translation immediately without any other text."
    )
    return instruction


def _build_rosetta_source_prompt(extracted_texts: list[str]) -> str:
    """Format OCR texts as JSON for Rosetta models.

    Returns a JSON object with string keys "1", "2", etc.
    """
    data = {str(i + 1): text for i, text in enumerate(extracted_texts)}
    return json.dumps(data, ensure_ascii=False)


def _parse_rosetta_response(
    response_text: str | None,
    total_elements: int,
    provider: str,
    debug: bool = False,
) -> list[str]:
    """Parse JSON response from a Rosetta model.

    Falls back to _parse_llm_response_unified if JSON parsing fails.
    """
    if response_text is None:
        raise TranslationError(f"{provider}: API failed (returned None)")
    if response_text == "":
        raise TranslationError(f"{provider}: Empty response")

    log_message(f"Raw response:\n---\n{response_text}\n---", always_print=True)

    cleaned = _strip_code_fences(response_text)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            result = []
            for i in range(1, total_elements + 1):
                val = parsed.get(str(i))
                if val is not None:
                    result.append(str(val).strip())
                else:
                    result.append(f"[{provider}: Missing item {i}]")
            log_message(
                f"Parsed {len(parsed)} items from JSON (expected {total_elements})",
                verbose=debug,
            )
            return result
    except (json.JSONDecodeError, TypeError):
        log_message(
            "JSON response invalid, falling back to numbered-list parser",
            verbose=debug,
        )

    return _parse_llm_response_unified(response_text, total_elements, provider, debug)


def _build_system_prompt_hy_mt2(
    output_language: str,
    input_language: str | None = None,
    ero_doujinshi_mode: bool = False,
    ocr_correction: bool = False,
    previous_context: bool = False,
    glossary: bool = False,
) -> str:
    """Build the compact system prompt for Hy-MT2.

    The full translation prompt makes this small model invent content and
    over-style, while no system prompt leaves sound effects romanized.
    """
    english = output_language.strip().lower().startswith("english")
    sfx_example = " (e.g. **THUD**)" if english else ""

    rules = [
        "- The items are one page in reading order. Translate each one by its meaning in context, not word for word.",
        "- Keep each translation about as short as the source, because it must fit in the same space.",
        "- Give exactly one translation per number. Never merge, skip, or reorder items.",
        f"- Sound effects: write a {output_language} sound word wrapped in double asterisks{sfx_example}. Everything else is plain text.",
        "- Write an ellipsis as three periods with no spaces (`...`).",
        "- Use a dash (`—`) only where the source has one. Otherwise use a comma or period.",
        "- An item that is only punctuation or symbols (`...`, `!?`, `♥`) stays unchanged.",
        "- An item marked `[OCR FAILED]` stays `[OCR FAILED]`.",
    ]
    if previous_context:
        rules.append(
            "- Text inside `<previous_pages>` is context only. Reuse its names and wording, and do not translate or number it."
        )
    if glossary:
        rules.append(
            "- Translate each term listed inside `<glossary>` exactly as the glossary gives it."
        )
    if ocr_correction:
        rules.append(
            "- The source text comes from automatic OCR. If a line makes no sense, translate what it most likely says."
        )
    if ero_doujinshi_mode:
        rules.append(
            "- This is an adult comic. Translate explicit lines completely and at the same intensity, without softening them."
        )

    example_note = (
        "" if english else f" (shown in English; write yours in {output_language})"
    )
    return f"""You translate {_lang_label(input_language)}comics into natural {output_language}.

Rules:
{chr(10).join(rules)}

Output one numbered line per item, containing only the translation, and nothing else. Example{example_note}:
1: I told you not to follow me.
2: **SLAM**
3: [OCR FAILED]"""


def _perform_manga_ocr(
    images_b64: list[str],
    bubble_metadata: list[dict[str, Any]],
    debug: bool = False,
) -> list[str]:
    """Perform OCR using manga-ocr model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using manga-ocr for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(images_b64, total_elements)
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("  - Using cached manga-ocr results", always_print=True)
            return cached_ocr
        log_message("Discarding manga-ocr cache due to length mismatch", verbose=debug)

    pil_images = _prepare_images_for_ocr(images_b64)
    extracted_texts = extract_text_with_manga_ocr(pil_images, verbose=debug)

    formatted_texts = []
    for text in extracted_texts:
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            formatted_texts.append(text)

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("manga-ocr returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("manga-ocr returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_paddle_ocr_vl(
    images_b64: list[str],
    bubble_metadata: list[dict[str, Any]],
    debug: bool = False,
) -> list[str]:
    """Perform OCR using PaddleOCR-VL-1.6 model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using PaddleOCR-VL-1.6 for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="pocr16_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("  - Using cached PaddleOCR-VL-1.6 results", always_print=True)
            return cached_ocr
        log_message(
            "Discarding PaddleOCR-VL-1.6 cache due to length mismatch", verbose=debug
        )

    pil_images = _prepare_images_for_ocr(images_b64)
    extracted_texts = extract_text_with_paddle_ocr_vl(pil_images, verbose=debug)

    formatted_texts = []
    for text in extracted_texts:
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            formatted_texts.append(_join_ocr_lines(text))

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("PaddleOCR-VL-1.6 returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("PaddleOCR-VL-1.6 returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_hayai_ocr(
    images_b64: list[str],
    bubble_metadata: list[dict[str, Any]],
    debug: bool = False,
) -> list[str]:
    """Perform OCR using Hayai OCR v2.5 Nova model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using Hayai OCR v2.5 Nova for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="hayai25_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message(
                "  - Using cached Hayai OCR v2.5 Nova results", always_print=True
            )
            return cached_ocr
        log_message(
            "Discarding Hayai OCR v2.5 Nova cache due to length mismatch", verbose=debug
        )

    pil_images = _prepare_images_for_ocr(images_b64)
    extracted_texts = extract_text_with_hayai_ocr(pil_images, verbose=debug)

    formatted_texts = []
    for text in extracted_texts:
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            formatted_texts.append(_join_ocr_lines(text))

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("Hayai OCR v2.5 Nova returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("Hayai OCR v2.5 Nova returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_baberu_ocr(
    images_b64: list[str],
    bubble_metadata: list[dict[str, Any]],
    debug: bool = False,
) -> list[str]:
    """Perform OCR using Baberu OCR model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using Baberu OCR for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="baberu_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("  - Using cached Baberu OCR results", always_print=True)
            return cached_ocr
        log_message("Discarding Baberu OCR cache due to length mismatch", verbose=debug)

    pil_images = _prepare_images_for_ocr(images_b64)
    extracted_texts = extract_text_with_baberu_ocr(pil_images, verbose=debug)

    formatted_texts = []
    for text in extracted_texts:
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            formatted_texts.append(_join_ocr_lines(text))

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("Baberu OCR returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("Baberu OCR returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_llm_ocr(
    config: TranslationConfig,
    images_b64: list[str],
    mime_types: list[str],
    ocr_prompt: str,
    provider: str,
    input_language: str | None,
    debug: bool = False,
    prompt_cache_key: str | None = None,
) -> list[str]:
    """Perform OCR using vision LLM.

    Args:
        config: TranslationConfig
        images_b64: List of base64-encoded images
        mime_types: List of MIME types for each image
        ocr_prompt: OCR prompt text
        provider: Provider name
        input_language: Input language
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    bubble_res = (
        config.media_resolution_bubbles
        if _supports_per_part_media_resolution(provider, config.model_name)
        else None
    )
    ocr_parts = []
    for i, img_b64 in enumerate(images_b64):
        mime_type = mime_types[i] if i < len(mime_types) else "image/jpeg"
        ocr_parts += [
            {"text": f"Crop {i + 1}:"},
            _image_part(mime_type, img_b64, bubble_res),
        ]

    ocr_system = _build_system_prompt_ocr(
        input_language,
        ero_doujinshi_mode=getattr(config, "ero_doujinshi_mode", False),
        code_execution=_uses_code_execution(config),
    )
    ocr_response_text = _call_llm_endpoint(
        config,
        ocr_parts,
        ocr_prompt,
        debug,
        system_prompt=ocr_system,
        prompt_cache_key=prompt_cache_key,
    )
    extracted_texts = _parse_llm_response_unified(
        ocr_response_text,
        total_elements,
        provider + "-OCR",
        debug,
    )

    if extracted_texts is None:
        log_message("OCR API call failed", always_print=True)
        return [f"[{provider}: OCR failed]"] * total_elements

    if _check_ocr_failure(extracted_texts, provider):
        log_message("OCR returned only placeholders", verbose=debug)
        return extracted_texts

    return [
        text
        if text == "[OCR FAILED]" or text.startswith(f"[{provider}-OCR:")
        else _join_ocr_lines(text)
        for text in extracted_texts
    ]


def _clean_previous_context_texts(
    previous_context_texts: list[list[str]] | None, max_pages: int
) -> list[list[str]]:
    """Drop empty and failed OCR lines and pages, keeping the newest `max_pages` pages.

    Filtering before trimming keeps the request order matching the prompt order
    regardless of upstream history gaps.
    """
    if not previous_context_texts or max_pages <= 0:
        return []
    cleaned = []
    for page_texts in previous_context_texts:
        usable = [
            (t or "").strip()
            for t in (page_texts or [])
            if (t or "").strip() and (t or "").strip() != "[OCR FAILED]"
        ]
        if usable:
            cleaned.append(usable)
    return cleaned[-max_pages:]


def _layout_hints(bubble_metadata: list[dict[str, Any]]) -> str:
    """Prompt line saying which items are bubble dialogue and which are outside text."""
    dialogue_indices = [
        i + 1
        for i, meta in enumerate(bubble_metadata)
        if not meta.get("is_outside_text", False)
    ]
    osb_indices = [
        i + 1
        for i, meta in enumerate(bubble_metadata)
        if meta.get("is_outside_text", False)
    ]

    hints = []
    if dialogue_indices:
        dialogue_list_str = ", ".join(map(str, dialogue_indices))
        hints.append(
            f"Items [{dialogue_list_str}] are inside speech bubbles or caption "
            "boxes (dialogue, thoughts, or narration)."
        )
    if osb_indices:
        osb_list_str = ", ".join(map(str, osb_indices))
        hints.append(
            f"Items [{osb_list_str}] are free-standing text outside bubbles "
            "(usually sound effects, mimetic effects, or signs/labels; sometimes narration or asides)."
        )
    return "\nLayout: " + " ".join(hints) if hints else ""


def _previous_page_parts(
    previous_context_images: list[dict[str, str]], context_res: str | None
) -> list[dict[str, Any]]:
    """Labeled image parts for the previous pages, oldest first."""
    parts = []
    for pages_back, image in zip(
        range(len(previous_context_images), 0, -1),
        previous_context_images,
        strict=False,
    ):
        parts += [
            {"text": _PREVIOUS_PAGE_LABEL.format(pages_back)},
            _image_part(
                image.get("mime_type", "image/jpeg"),
                image.get("data", ""),
                context_res,
            ),
        ]
    return parts


def _run_ocr_step(
    config: TranslationConfig,
    images_b64: list[str],
    mime_types: list[str],
    bubble_metadata: list[dict[str, Any]],
    debug: bool,
    prompt_cache_key: str,
) -> list[str]:
    """Two-step mode's OCR pass, with the configured local or LLM OCR method."""
    log_message("Starting OCR step", verbose=debug)
    if config.ocr_method == "manga-ocr":
        return _perform_manga_ocr(images_b64, bubble_metadata, debug)
    if config.ocr_method == "hayai-ocr-v2.5-nova":
        return _perform_hayai_ocr(images_b64, bubble_metadata, debug)
    if config.ocr_method == "baberu-ocr":
        return _perform_baberu_ocr(images_b64, bubble_metadata, debug)
    if config.ocr_method == "paddleocr-vl-1.6":
        return _perform_paddle_ocr_vl(images_b64, bubble_metadata, debug)
    if config.ocr_method != "LLM":
        raise ValidationError(f"Unknown ocr_method: '{config.ocr_method}'")
    return _perform_llm_ocr(
        config,
        images_b64,
        mime_types,
        f"Transcribe the {len(images_b64)} crops above.",
        config.provider,
        config.input_language,
        debug,
        prompt_cache_key=prompt_cache_key,
    )


def _mark_ocr_failures(
    extracted_texts: list[str], provider: str
) -> tuple[list[str], set[int]]:
    """Normalize OCR errors to "[OCR FAILED]"; returns the texts and failed indices."""
    formatted_texts = []
    ocr_failed_indices = set()
    for i, text in enumerate(extracted_texts):
        if f"[{provider}-OCR:" in text or text == "[OCR FAILED]":
            formatted_texts.append("[OCR FAILED]")
            ocr_failed_indices.add(i)
        else:
            formatted_texts.append(text)
    return formatted_texts, ocr_failed_indices


def _keep_ocr_failures(
    translations: list[str],
    ocr_failed_indices: set[int],
    total_elements: int,
    debug: bool,
) -> list[str]:
    """Force "[OCR FAILED]" on items whose OCR failed, whatever the model returned."""
    results = []
    for i in range(total_elements):
        if i not in ocr_failed_indices:
            results.append(translations[i])
            continue
        if translations[i] != "[OCR FAILED]":
            log_message(
                f"Element {i + 1}: LLM ignored OCR failure instruction",
                verbose=debug,
            )
        results.append("[OCR FAILED]")
    return results


def _split_one_step_lines(raw_lines: list[str]) -> tuple[list[str], list[str]]:
    """Split one-step "Original || Translated" lines into (OCR texts, translations)."""
    ocr_texts = []
    translations = []
    for line in raw_lines:
        if "||" in line:
            parts = line.split("||", 1)
            ocr_texts.append(parts[0].strip())
            translations.append(parts[1].strip())
        else:
            # Model omitted "||" — keep the line as the translation, and leave OCR
            # empty so it isn't reused as prior context without triggering crop restore.
            ocr_texts.append("")
            translations.append(line)
    return ocr_texts, translations


def call_translation_api_batch(
    config: TranslationConfig,
    images_b64: list[str],
    full_image_b64: str,
    mime_types: list[str],
    full_image_mime_type: str,
    bubble_metadata: list[dict[str, Any]],
    previous_context_images: list[dict[str, str]] | None = None,
    previous_context_texts: list[list[str]] | None = None,
    ocr_texts_output: list[str] | None = None,
    debug: bool = False,
) -> list[str]:
    """
    Generates prompts and calls the appropriate LLM API endpoint based on the provider and mode
    specified in the configuration, translating text from speech bubbles and outside-bubble text.

    Supports "one-step" (OCR+Translate+Style) and "two-step" (OCR then Translate+Style) modes.

    Args:
        config (TranslationConfig): Configuration object.
        images_b64 (list): List of base64 encoded images of all text elements, in reading order.
        full_image_b64 (str): Base64 encoded image of the full manga page.
        mime_types (List[str]): List of MIME types for each text element image.
        full_image_mime_type (str): MIME type of the full page image.
        bubble_metadata (List[Dict]): List of metadata dicts with 'is_outside_text' flags for each image.
        previous_context_images: Previous source page images, oldest-to-newest, as reference only.
        previous_context_texts: Per-previous-page OCR transcripts (oldest-to-newest) included as
            narrative reference only. Each inner list contains the OCR strings for that page in reading order.
        ocr_texts_output: Optional mutable list. When provided, OCR transcripts (source-language text) for
            the current page's bubbles are appended in reading order so callers can propagate them as
            previous-page text context for subsequent calls.
        debug (bool): Whether to print debugging information.

    Returns:
        list: List of translated strings (potentially with style markers), one for each input text element.
              Returns placeholder messages on errors or empty responses.

    Raises:
        ValueError: If required config (API key, provider, URL) is missing or invalid.
        RuntimeError: If an API call fails irrecoverably after retries (raised by endpoint functions).
    """
    provider = config.provider
    import uuid

    base_prompt_cache_key = (
        getattr(config, "prompt_cache_key", None) or f"manga-translation-{uuid.uuid4()}"
    )
    ocr_prompt_cache_key = f"{base_prompt_cache_key}-ocr"
    translation_prompt_cache_key = f"{base_prompt_cache_key}-translate"
    input_language = config.input_language
    output_language = config.output_language
    translation_mode = config.translation_mode
    previous_context_images = previous_context_images or []
    if not config.send_full_page_context or config.ocr_method != "LLM":
        previous_context_images = []
    previous_context_image_count = len(previous_context_images)
    cleaned_previous_texts = _clean_previous_context_texts(
        previous_context_texts,
        int(getattr(config, "previous_context_text_count", 0) or 0),
    )
    previous_context_text_count = len(cleaned_previous_texts)
    previous_text_section = _format_previous_context_texts(cleaned_previous_texts)
    glossary_path = (
        config.terminology_memory_path if config.terminology_memory else None
    )
    glossary_terms = load_terms(glossary_path) if glossary_path else {}
    previous_text_section += format_glossary_section(glossary_terms)

    total_elements = len(images_b64)
    context_hints = _layout_hints(bubble_metadata)

    cache = get_cache()
    cache_key = cache.get_translation_cache_key(
        images_b64,
        full_image_b64,
        config,
        previous_context_images=previous_context_images,
        previous_context_texts=cleaned_previous_texts,
    )
    cached_translation, cached_ocr_texts = cache.get_translation(cache_key)
    if cached_translation is not None:
        log_message("  - Using cached translation", always_print=True)
        if glossary_path:
            # Replay so a fresh glossary file grows exactly as it did on the cached run
            _record_glossary_terms(
                glossary_path,
                cache.get_translation_terms(cache_key),
                cached_ocr_texts or [],
                debug,
            )
        if ocr_texts_output is not None and cached_ocr_texts is not None:
            ocr_texts_output.extend(cached_ocr_texts)
        return cached_translation

    model_name = config.model_name
    per_part_res = _supports_per_part_media_resolution(provider, model_name)
    bubble_res = config.media_resolution_bubbles if per_part_res else None
    context_res = config.media_resolution_context if per_part_res else None
    has_full_page = bool(config.send_full_page_context and full_image_b64)
    has_previous_context = bool(
        previous_context_image_count or previous_context_text_count
    )
    web_search = (
        bool(getattr(config, "enable_web_search", False))
        and provider not in NO_WEB_SEARCH_PROVIDERS
    )

    base_parts = []
    for i, img_b64 in enumerate(images_b64):
        mime_type = mime_types[i] if i < len(mime_types) else "image/jpeg"
        base_parts += [
            {"text": f"Crop {i + 1}:"},
            _image_part(mime_type, img_b64, bubble_res),
        ]

    if has_full_page:
        base_parts += [
            {"text": _FULL_PAGE_LABEL},
            _image_part(full_image_mime_type, full_image_b64, context_res),
        ]

    base_parts += _previous_page_parts(previous_context_images, context_res)

    try:
        if translation_mode == "two-step":
            extracted_texts = _run_ocr_step(
                config,
                images_b64,
                mime_types,
                bubble_metadata,
                debug,
                prompt_cache_key=ocr_prompt_cache_key,
            )

            log_message("Starting translation step", verbose=debug)

            formatted_texts, ocr_failed_indices = _mark_ocr_failures(
                extracted_texts, provider
            )

            ocr_input_lines = "\n".join(
                f"{i + 1}: {text}" for i, text in enumerate(formatted_texts)
            )
            ocr_input_section = f"\n<input_data>\n{ocr_input_lines}\n</input_data>\n"

            use_rosetta = is_rosetta_model(model_name)
            use_hy_mt2 = is_hy_mt2_model(model_name)
            text_only_translator = use_rosetta or use_hy_mt2
            llm_ocr = config.ocr_method == "LLM"
            # Local OCR or text-only translation models imply a text-only request
            page_attached = has_full_page and llm_ocr and not text_only_translator
            attached_prev_images = (
                [] if text_only_translator else previous_context_images
            )
            has_attached_prev_context = bool(
                attached_prev_images or previous_context_text_count
            )
            full_page_context = _FULL_PAGE_NOTE if page_attached else ""
            previous_page_context = _format_previous_context_prompt_note(
                len(attached_prev_images),
                previous_context_text_count,
            )

            special_instructions_section = _format_special_instructions(config)

            translation_prompt = f"""## CONTEXT
{total_elements} transcribed text items from one comic page, in reading order.{full_page_context}{previous_page_context}
{context_hints}
{previous_text_section}
{ocr_input_section}
## TASK
Translate all {total_elements} items in `<input_data>` into {output_language}.{special_instructions_section}
"""

            translation_parts = []
            if page_attached:
                translation_parts += [
                    {"text": _FULL_PAGE_LABEL},
                    _image_part(full_image_mime_type, full_image_b64, context_res),
                ]
            translation_parts += _previous_page_parts(attached_prev_images, context_res)

            if use_rosetta:
                log_message(
                    "YanoljaNEXT Rosetta model detected — using Rosetta prompt format",
                    always_print=True,
                )
                translation_system = _build_rosetta_instruction(
                    output_language,
                    config.special_instructions,
                    glossary_terms=glossary_terms,
                )
                translation_prompt = _build_rosetta_source_prompt(formatted_texts)
            elif use_hy_mt2:
                log_message(
                    "Hy-MT2 model detected — using compact system prompt",
                    always_print=True,
                )
                translation_system = _build_system_prompt_hy_mt2(
                    output_language,
                    input_language=input_language,
                    ero_doujinshi_mode=getattr(config, "ero_doujinshi_mode", False),
                    ocr_correction=getattr(config, "ocr_correction", False),
                    previous_context=bool(previous_context_text_count),
                    glossary=bool(glossary_terms),
                )
            else:
                translation_system = _build_system_prompt_translation(
                    output_language,
                    mode="two-step",
                    full_page_context=page_attached,
                    ero_doujinshi_mode=getattr(config, "ero_doujinshi_mode", False),
                    ocr_correction=getattr(config, "ocr_correction", False),
                    input_language=input_language,
                    previous_context=has_attached_prev_context,
                    llm_transcription=llm_ocr,
                    web_search=web_search,
                    terminology_memory=bool(glossary_path),
                )
            translation_response_text = _call_llm_endpoint(
                config,
                translation_parts,
                translation_prompt,
                debug,
                system_prompt=translation_system,
                prompt_cache_key=translation_prompt_cache_key,
            )
            new_terms = []
            if glossary_path and not (use_rosetta or use_hy_mt2):
                translation_response_text, new_terms = split_new_terms(
                    translation_response_text
                )
                _record_glossary_terms(glossary_path, new_terms, extracted_texts, debug)
            if use_rosetta:
                final_translations = _parse_rosetta_response(
                    translation_response_text,
                    total_elements,
                    provider + "-Translate",
                    debug,
                )
            else:
                final_translations = _parse_llm_response_unified(
                    translation_response_text,
                    total_elements,
                    provider + "-Translate",
                    debug,
                )

            if final_translations is None:
                log_message("Translation API call failed", always_print=True)
                combined_results = [
                    f"[{provider}: OCR Failed]"
                    if i in ocr_failed_indices
                    else f"[{provider}: Translation failed]"
                    for i in range(total_elements)
                ]
                if ocr_texts_output is not None:
                    ocr_texts_output.extend(extracted_texts)
                return combined_results

            combined_results = [
                _normalize_translation_punctuation(text, output_language)
                for text in _keep_ocr_failures(
                    final_translations, ocr_failed_indices, total_elements, debug
                )
            ]

            if not _has_failed_items(combined_results, provider):
                cache.set_translation(
                    cache_key,
                    combined_results,
                    ocr_texts=extracted_texts,
                    new_terms=new_terms,
                )
            if ocr_texts_output is not None:
                ocr_texts_output.extend(extracted_texts)
            return combined_results

        elif translation_mode == "one-step":
            log_message("Starting one-step translation", verbose=debug)

            full_page_context = _FULL_PAGE_NOTE if has_full_page else ""
            previous_page_context = _format_previous_context_prompt_note(
                previous_context_image_count,
                previous_context_text_count,
            )

            special_instructions_section = _format_special_instructions(config)

            one_step_prompt = f"""## CONTEXT
{total_elements} text crops from one comic page, in reading order.{full_page_context}{previous_page_context}
{context_hints}
{previous_text_section}
## TASK
Transcribe all {total_elements} crops above, then translate each transcription into {output_language}.{special_instructions_section}
"""

            one_step_system = _build_system_prompt_translation(
                output_language,
                mode="one-step",
                full_page_context=has_full_page,
                ero_doujinshi_mode=getattr(config, "ero_doujinshi_mode", False),
                input_language=input_language,
                previous_context=has_previous_context,
                web_search=web_search,
                terminology_memory=bool(glossary_path),
                code_execution=_uses_code_execution(config),
            )
            response_text = _call_llm_endpoint(
                config,
                base_parts,
                one_step_prompt,
                debug,
                system_prompt=one_step_system,
                prompt_cache_key=translation_prompt_cache_key,
            )
            new_terms = []
            if glossary_path:
                response_text, new_terms = split_new_terms(response_text)

            # Parse one-step format ("Original || Translated")
            raw_lines = _parse_llm_response_unified(
                response_text, total_elements, provider, debug
            )

            ocr_texts, translations = _split_one_step_lines(raw_lines)
            translations = [
                _normalize_translation_punctuation(text, output_language)
                for text in translations
            ]

            if new_terms:
                _record_glossary_terms(glossary_path, new_terms, ocr_texts, debug)
            if not _has_failed_items(translations, provider):
                cache.set_translation(
                    cache_key, translations, ocr_texts=ocr_texts, new_terms=new_terms
                )
            if ocr_texts_output is not None:
                ocr_texts_output.extend(ocr_texts)
            return translations
        else:
            raise TranslationError(
                f"Unknown translation_mode specified in config: {translation_mode}"
            )
    except TranslationError:
        raise
    except (ValueError, RuntimeError) as e:
        log_message(f"Translation error: {e}", always_print=True)
        return [f"[Translation Error: {e}]"] * total_elements


def prepare_bubble_images_for_translation(
    bubble_data: list[dict[str, Any]],
    original_cv_image: np.ndarray,
    upscale_model: Any,
    device: Any,
    mime_type: str,
    bubble_min_side_pixels: int,
    upscale_method: str = "model_lite",
    whiteout_conjoined_bubbles: bool = True,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """
    Prepare bubble images for translation by cropping, upscaling, color matching, and encoding.

    This function processes each speech bubble to prepare it for the translation API:
    1. Crops the bubble from the original image
    2. Upscales the bubble to meet minimum size requirements (based on upscale_method)
    3. Matches colors to preserve visual consistency (only for model upscaling)
    4. Encodes the processed bubble as base64 for API transmission

    Args:
        bubble_data: List of bubble detection dicts with 'bbox' keys
        original_cv_image: OpenCV image array of the original image
        upscale_model: Loaded upscaling model
        device: PyTorch device for model inference
        mime_type: MIME type for image encoding
        upscale_method: Method for upscaling - "model", "lanczos", or "none"
        verbose: Whether to print detailed logging

    Returns:
        List of bubble dicts with added 'image_b64' and 'mime_type' keys
        (immutable approach - returns new list without mutating input)
    """
    cv2_ext = ".png" if mime_type == "image/png" else ".jpg"

    prepared_bubbles = []

    mask_lookup = {}
    for b in bubble_data:
        b_bbox = tuple(round(v) for v in b["bbox"])
        mask_lookup[b_bbox] = b.get("sam_mask")

    if upscale_method == "model":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_RCAN",
            always_print=True,
        )
    elif upscale_method == "model_lite":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_Fast_RCAN_PU (Lite)",
            always_print=True,
        )
    elif upscale_method == "lanczos":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with LANCZOS",
            always_print=True,
        )
    else:
        log_message(
            f"Processing {len(bubble_data)} bubble images without upscaling",
            always_print=True,
        )

    for bubble in bubble_data:
        prepared_bubble = bubble.copy()
        bx1, by1, bx2, by2 = [round(c) for c in bubble["bbox"]]
        bx1 = max(0, min(original_cv_image.shape[1], bx1))
        by1 = max(0, min(original_cv_image.shape[0], by1))
        bx2 = max(0, min(original_cv_image.shape[1], bx2))
        by2 = max(0, min(original_cv_image.shape[0], by2))
        if bx2 > bx1 and by2 > by1:
            prepared_bubble["original_crop_pil"] = cv2_to_pil(
                original_cv_image[by1:by2, bx1:bx2].copy()
            )

        x1, y1, x2, y2 = (max(0, round(v)) for v in bubble["bbox"])

        # Use the tight bbox of the mask
        _mask = bubble.get("sam_mask")
        _ma = None
        if _mask is not None:
            _ma = np.asarray(_mask)
            if _ma.ndim == 3:
                _ma = _ma[..., 0]
            if _ma.ndim == 2:
                mx, my, mw, mh = cv2.boundingRect((_ma > 0).view(np.uint8))
                if mw and mh:
                    x1 = min(x1, mx)
                    y1 = min(y1, my)
                    x2 = max(x2, mx + mw)
                    y2 = max(y2, my + mh)

        bubble_image_cv = original_cv_image[y1:y2, x1:x2].copy()

        # White-out conjoined neighbor text regions visible in this crop
        neighbor_bboxes = bubble.get("conjoined_neighbor_bboxes")
        if whiteout_conjoined_bubbles and neighbor_bboxes:
            own_mask_crop = (
                _ma[y1:y2, x1:x2] > 0 if (_ma is not None and _ma.ndim == 2) else None
            )

            for nb in neighbor_bboxes:
                nb_tuple = tuple(round(v) for v in nb)
                neighbor_mask = mask_lookup.get(nb_tuple)

                if neighbor_mask is not None:
                    _nm = np.asarray(neighbor_mask)
                    if _nm.ndim == 3:
                        _nm = _nm[..., 0]
                    if _nm.ndim == 2:
                        nm_crop = _nm[y1:y2, x1:x2] > 0

                        if own_mask_crop is not None:
                            region_mask = nm_crop & ~own_mask_crop
                        else:
                            region_mask = nm_crop

                        # Apply whiteout precisely on neighbor's mask pixels
                        bubble_image_cv[region_mask] = 255

        bubble_image_pil = cv2_to_pil(bubble_image_cv)

        if upscale_method in {"model", "model_lite"}:
            final_bubble_pil = process_bubble_image_cached(
                bubble_image_pil,
                upscale_model,
                device,
                bubble_min_side_pixels,
                "min",
                upscale_method,
                verbose,
            )
        elif upscale_method == "lanczos":
            w, h = bubble_image_pil.size
            min_side = min(w, h)
            if min_side < bubble_min_side_pixels:
                scale_factor = bubble_min_side_pixels / min_side
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                resized_bubble = resize_lanczos_antiring(
                    bubble_image_pil, (new_w, new_h)
                )
            else:
                resized_bubble = bubble_image_pil
            final_bubble_pil = resized_bubble
        else:
            final_bubble_pil = bubble_image_pil

        final_bubble_cv = pil_to_cv2(final_bubble_pil)

        try:
            is_success, buffer = cv2.imencode(cv2_ext, final_bubble_cv)
        except Exception as e:
            raise ImageProcessingError(
                f"Error encoding bubble {bubble['bbox']}: {e}"
            ) from e
        if not is_success:
            raise ImageProcessingError(f"Failed to encode bubble {bubble['bbox']}")
        image_b64 = base64.b64encode(buffer).decode("utf-8")
        prepared_bubble["image_b64"] = image_b64
        prepared_bubble["mime_type"] = mime_type
        log_message(
            f"Bubble {x1},{y1} ({final_bubble_pil.size[0]}x{final_bubble_pil.size[1]})",
            verbose=verbose,
        )

        prepared_bubbles.append(prepared_bubble)

    return prepared_bubbles
