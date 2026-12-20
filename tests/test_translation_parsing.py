import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.services.translation import (
    _build_rosetta_instruction,
    _check_ocr_failure,
    _format_previous_context_texts,
    _join_ocr_lines,
    _pair_context_lines,
    _parse_llm_response_unified,
    _parse_rosetta_response,
    _uses_code_execution,
    prepare_bubble_images_for_translation,
)
from utils.exceptions import TranslationError


def test_parse_numbered_list():
    response = '1: Hello\n2. "Quoted"\n3 : Spaced\n4: "Split start\n5: split end"'
    assert _parse_llm_response_unified(response, 5, "P") == [
        "Hello",
        '"Quoted"',
        "Spaced",
        '"Split start',
        'split end"',
    ]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("1: line one\ncontinued\n2: two", ["line one\ncontinued", "two"]),
        # One-step format with the translation wrapped onto the next line.
        ("1: 原文 ||\nHello there\n2: a || b", ["原文 ||\nHello there", "a || b"]),
        ("1: a\n2: b\n\nLet me know if you need changes.", ["a", "b"]),
        ("```\n1: a\n2: b\n```", ["a", "b"]),
        ("```text\n1: a\n2: b\n```", ["a", "b"]),
    ],
)
def test_parse_multiline_items_and_wrappers(response, expected):
    assert _parse_llm_response_unified(response, 2, "P") == expected


def test_parse_marks_missing_and_ignores_out_of_range():
    response = "1: one\n5: extra"
    assert _parse_llm_response_unified(response, 2, "P") == [
        "one",
        "[P: Missing item 2]",
    ]


@pytest.mark.parametrize("response", [None, ""])
def test_parse_raises_on_empty_response(response):
    with pytest.raises(TranslationError):
        _parse_llm_response_unified(response, 1, "P")


def test_parse_rosetta_json():
    assert _parse_rosetta_response('{"1": "a", "2": " b "}', 2, "P") == ["a", "b"]


def test_parse_rosetta_strips_code_fence_and_marks_missing():
    response = '```json\n{"1": "a"}\n```'
    assert _parse_rosetta_response(response, 2, "P") == ["a", "[P: Missing item 2]"]


def test_parse_rosetta_falls_back_to_numbered_list():
    assert _parse_rosetta_response("1: a\n2: b", 2, "P") == ["a", "b"]


@pytest.mark.parametrize("response", [None, ""])
def test_parse_rosetta_raises_on_empty_response(response):
    with pytest.raises(TranslationError):
        _parse_rosetta_response(response, 1, "P")


@pytest.mark.parametrize(
    ("texts", "provider", "expected"),
    [
        ([], None, True),
        (["[OCR FAILED]", "[OCR FAILED]"], None, True),
        (["[OCR FAILED]", "hello"], None, False),
        (["[Gemini-OCR: timeout]"], "Gemini", True),
        (["[Gemini-OCR: timeout]", "hello"], "Gemini", False),
    ],
)
def test_check_ocr_failure(texts, provider, expected):
    assert _check_ocr_failure(texts, provider) is expected


def test_format_previous_context_skips_empty_and_failed_entries():
    result = _format_previous_context_texts([["a", "[OCR FAILED]", "c"], [], ["  "]])
    assert "### Previous page, 3 back\n1: a\n3: c" in result
    assert "2 back" not in result
    assert "1 back" not in result


@pytest.mark.parametrize("texts", [None, [], [[], ["[OCR FAILED]"]]])
def test_format_previous_context_empty(texts):
    assert _format_previous_context_texts(texts) == ""


def test_pair_context_lines_skips_failures():
    ocr = ["こんにちは", "[OCR FAILED]", "ドン", "やあ"]
    translations = ["Hello", "[OCR FAILED]", "[P: Missing item 3]", ""]
    assert _pair_context_lines(ocr, translations) == [
        "こんにちは → Hello",
        "[OCR FAILED]",
        "ドン",
        "やあ",
    ]
    assert _pair_context_lines(ocr, ["Hello"]) == ocr


def test_keep_original_token_in_prompt_and_excluded_from_context():
    from core.services.translation import (
        KEEP_ORIGINAL_TOKEN,
        _build_system_prompt_translation,
    )

    prompt = _build_system_prompt_translation(
        "English", "one-step", input_language="Japanese"
    )
    assert KEEP_ORIGINAL_TOKEN in prompt

    assert _pair_context_lines(
        ["HKLLI KLAMA", "主義は、素手喧嘩。"],
        [KEEP_ORIGINAL_TOKEN, "My policy is bare-knuckle fighting."],
    ) == [
        KEEP_ORIGINAL_TOKEN,
        "主義は、素手喧嘩。 → My policy is bare-knuckle fighting.",
    ]

    ctx = _format_previous_context_texts([["a", KEEP_ORIGINAL_TOKEN, "c"]])
    assert KEEP_ORIGINAL_TOKEN not in ctx
    assert "1: a\n3: c" in ctx


def test_endpoint_keeps_labels_next_to_their_images(monkeypatch):
    from utils.endpoints import openai_compatible

    sent = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(url, json=None, **kwargs):
        sent.update(json)
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    image = {"inline_data": {"mime_type": "image/png", "data": "AAAA"}}
    openai_compatible.call_openai_compatible_endpoint(
        base_url="http://localhost:1/v1",
        api_key=None,
        model_name="local-model",
        parts=[{"text": "Crop 1:"}, image, {"text": "Crop 2:"}, image, {"text": "go"}],
        generation_config={},
    )
    content = sent["messages"][-1]["content"]
    assert [c.get("text", "<image>") for c in content] == [
        "Crop 1:",
        "<image>",
        "Crop 2:",
        "<image>",
        "go",
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("何やってんだ\n俺は！！？", "何やってんだ俺は！！？"),
        ("Hello\nworld", "Hello world"),
        ("안녕\n하세요", "안녕 하세요"),
    ],
)
def test_join_ocr_lines_adds_spaces_only_outside_cjk(text, expected):
    assert _join_ocr_lines(text) == expected


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("Google", "gemini-4-carbon", True),
        ("OpenRouter", "google/gemini-4-carbon", False),
    ],
)
def test_code_execution_only_reaches_gemini_on_google(provider, model, expected):
    config = SimpleNamespace(
        provider=provider, model_name=model, enable_code_execution=True
    )
    assert _uses_code_execution(config) is expected


def test_rosetta_instruction_merges_glossary_terms():
    instruction = _build_rosetta_instruction(
        "English", "王 -> King", glossary_terms={"猫猫": "Maomao"}
    )
    assert "Glossary:\n- 王 -> King\n- 猫猫 -> Maomao" in instruction


def test_bubble_crop_is_clamped_when_bbox_starts_off_the_page():
    page = np.full((100, 100, 3), 200, np.uint8)
    bubbles = [{"bbox": (-2, -3, 40, 30)}]

    prepared = prepare_bubble_images_for_translation(
        bubbles, page, None, None, "image/png", 0, upscale_method="none"
    )

    png = base64.b64decode(prepared[0]["image_b64"])
    crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert crop.shape[:2] == (30, 40)


def test_run_ocr_step_rejects_unknown_ocr_method():
    from core.config import TranslationConfig
    from core.services.translation import _run_ocr_step
    from utils.exceptions import ValidationError

    config = TranslationConfig(ocr_method="typo-ocr")
    with pytest.raises(ValidationError, match="Unknown ocr_method"):
        _run_ocr_step(config, ["AAAA"], ["image/png"], None, False, None)


def test_split_one_step_lines_missing_separator_keeps_translation_renderable():
    from core import pipeline
    from core.services.translation import _split_one_step_lines

    ocr_texts, translations = _split_one_step_lines(["Hello world"])
    assert translations == ["Hello world"]
    assert ocr_texts == [""]
    bubble = {"ocr_text": ocr_texts[0]}
    assert (
        pipeline._render_action(
            bubble, translations[0], pipeline._provider_error_prefixes("Google")
        )
        == "render"
    )


def test_prepare_bubble_images_raises_on_encode_failure(monkeypatch):
    from utils.exceptions import ImageProcessingError

    monkeypatch.setattr(cv2, "imencode", lambda *a, **k: (False, None))
    page = np.full((100, 100, 3), 200, np.uint8)
    bubbles = [{"bbox": (10, 10, 40, 40)}]

    with pytest.raises(ImageProcessingError, match="Failed to encode bubble"):
        prepare_bubble_images_for_translation(
            bubbles, page, None, None, "image/png", 0, upscale_method="none"
        )


@pytest.mark.parametrize(
    "ocr_method",
    ["manga-ocr", "paddleocr-vl-1.6", "hayai-ocr-v2.5-nova", "baberu-ocr"],
)
def test_local_ocr_methods_skip_full_page_and_llm_transcription_rules(
    monkeypatch, ocr_method
):
    from core.config import TranslationConfig
    from core.services import translation

    captured = {}
    monkeypatch.setattr(translation, "_run_ocr_step", lambda *a, **k: ["こんにちは"])

    def fake_call(config, parts, prompt_text, debug=False, system_prompt=None, **_):
        captured["parts"] = parts
        captured["prompt"] = prompt_text
        captured["system"] = system_prompt
        return "1: Hello."

    monkeypatch.setattr(translation, "_call_llm_endpoint", fake_call)
    config = TranslationConfig(
        translation_mode="two-step",
        ocr_method=ocr_method,
        send_full_page_context=True,
        temperature=0.7,
    )
    result = translation.call_translation_api_batch(
        config,
        [f"crop-{ocr_method}"],
        "FULLPAGEB64",
        ["image/png"],
        "image/png",
        [{}],
    )
    assert result == ["Hello."]
    assert captured["parts"] == []
    assert "Full page" not in captured["prompt"]
    assert "Furigana Readings" not in captured["system"]
    assert "Bold or italic markers in a transcription" not in captured["system"]


def test_hy_mt2_two_step_strips_image_context_notes_and_previous_image_flag(
    monkeypatch,
):
    from core.config import TranslationConfig
    from core.services import translation

    captured = {}
    monkeypatch.setattr(translation, "_run_ocr_step", lambda *a, **k: ["テスト"])

    def fake_call(config, parts, prompt_text, debug=False, system_prompt=None, **_):
        captured["parts"] = parts
        captured["prompt"] = prompt_text
        captured["system"] = system_prompt
        return "1: Test."

    monkeypatch.setattr(translation, "_call_llm_endpoint", fake_call)
    config = TranslationConfig(
        provider="OpenAI-Compatible",
        model_name="HY-MT2-7B",
        translation_mode="two-step",
        ocr_method="LLM",
        send_full_page_context=True,
        previous_context_image_count=1,
        previous_context_text_count=0,
        temperature=0.7,
    )
    result = translation.call_translation_api_batch(
        config,
        ["crop-hymt2"],
        "FULLPAGEB64",
        ["image/png"],
        "image/png",
        [{}],
        previous_context_images=[{"mime_type": "image/png", "data": "PREV"}],
    )
    assert result == ["Test."]
    assert captured["parts"] == []
    assert "Full page" not in captured["prompt"]
    assert "previous page image" not in captured["prompt"].lower()
    assert "Previous pages are context only" not in captured["system"]


def test_prompt_cache_key_reuses_config_key_and_separates_ocr_from_translate(
    monkeypatch,
):
    from core.config import TranslationConfig
    from core.services import translation

    keys = []

    def fake_call(
        config,
        parts,
        prompt_text,
        debug=False,
        system_prompt=None,
        prompt_cache_key=None,
    ):
        keys.append(prompt_cache_key)
        return "1: テスト" if len(keys) % 2 == 1 else "1: Test."

    monkeypatch.setattr(translation, "_call_llm_endpoint", fake_call)
    config = TranslationConfig(
        provider="SpaceXAI",
        model_name="grok-4.7",
        translation_mode="two-step",
        ocr_method="LLM",
        prompt_cache_key="batch-key-123",
        temperature=0.7,
    )
    for idx in (1, 2):
        translation.call_translation_api_batch(
            config,
            [f"crop-cache-{idx}"],
            "",
            ["image/png"],
            "image/png",
            [{}],
        )
    assert keys == [
        "batch-key-123-ocr",
        "batch-key-123-translate",
        "batch-key-123-ocr",
        "batch-key-123-translate",
    ]


def test_llm_ocr_joins_multiline_items(monkeypatch):
    from core.config import TranslationConfig
    from core.services import translation

    monkeypatch.setattr(
        translation,
        "_call_llm_endpoint",
        lambda *a, **k: "1: 何やってんだ\n俺は！！\n2: [OCR FAILED]",
    )
    result = translation._perform_llm_ocr(
        TranslationConfig(),
        ["c1", "c2"],
        ["image/png", "image/png"],
        "Transcribe the 2 crops above.",
        "Google",
        "Japanese",
    )
    assert result == ["何やってんだ俺は！！", "[OCR FAILED]"]


def test_translation_normalizes_unicode_ellipsis_and_fullwidth_tilde_for_non_cjk(
    monkeypatch,
):
    from core.config import TranslationConfig
    from core.services import translation

    monkeypatch.setattr(
        translation,
        "_call_llm_endpoint",
        lambda *a, **k: "1: …… || ……\n2: ねえ～ || Hey～",
    )
    en_result = translation.call_translation_api_batch(
        TranslationConfig(
            translation_mode="one-step", output_language="English", temperature=0.7
        ),
        ["norm-en-1", "norm-en-2"],
        "",
        ["image/png", "image/png"],
        "image/png",
        [{}, {}],
    )
    assert en_result == ["......", "Hey~"]

    ja_result = translation.call_translation_api_batch(
        TranslationConfig(
            translation_mode="one-step", output_language="Japanese", temperature=0.7
        ),
        ["norm-ja-1", "norm-ja-2"],
        "",
        ["image/png", "image/png"],
        "image/png",
        [{}, {}],
    )
    assert ja_result == ["……", "Hey～"]


def test_normalize_translation_punctuation_splits_inline_and_standalone_ellipses():
    from core.services.translation import _normalize_translation_punctuation

    # Inline dialogue/thought ellipses collapse to three periods
    assert _normalize_translation_punctuation("Mm......", "English") == "Mm..."
    assert _normalize_translation_punctuation("Mm……", "English") == "Mm..."
    assert (
        _normalize_translation_punctuation(
            "Mm-hm...... I was a little scared.", "English"
        )
        == "Mm-hm... I was a little scared."
    )
    assert _normalize_translation_punctuation("......Huh?", "English") == "...Huh?"
    assert _normalize_translation_punctuation("*Mm......*", "English") == "*Mm...*"
    assert _normalize_translation_punctuation("......?", "English") == "...?"
    assert _normalize_translation_punctuation("Wait....", "English") == "Wait..."

    # Standalone silence bubbles (including styled thoughts) keep multi-ellipsis length
    assert _normalize_translation_punctuation("...", "English") == "..."
    assert _normalize_translation_punctuation("......", "English") == "......"
    assert _normalize_translation_punctuation("……", "English") == "......"
    assert _normalize_translation_punctuation("………", "English") == "........."
    assert _normalize_translation_punctuation("*......*", "English") == "*......*"
    assert _normalize_translation_punctuation("*……*", "English") == "*......*"
    assert _normalize_translation_punctuation("**......**", "English") == "**......**"

    # Trailing Japanese period / stray dot on standalone bubbles snaps cleanly
    assert _normalize_translation_punctuation("……。", "English") == "......"
    assert _normalize_translation_punctuation("*……。*", "English") == "*......*"
    assert _normalize_translation_punctuation(".......", "English") == "......"
    assert _normalize_translation_punctuation("*.......*", "English") == "*......*"
    assert _normalize_translation_punctuation("….", "English") == "..."

    # CJK target languages stay untouched
    assert _normalize_translation_punctuation("ん……", "Japanese") == "ん……"
    assert _normalize_translation_punctuation("……。", "Chinese") == "……。"


def test_system_prompts_gate_rules_and_include_manga_guidelines():
    from core.services.translation import (
        _build_system_prompt_ocr,
        _build_system_prompt_translation,
    )

    ocr_ja = _build_system_prompt_ocr("Japanese")
    assert "\n\n\n" not in ocr_ja
    assert "bouten" in ocr_ja.lower()
    assert "Furigana/Ruby" in ocr_ja
    assert "<transcription of crop" not in ocr_ja

    ocr_ko = _build_system_prompt_ocr("Korean")
    assert "Furigana/Ruby" not in ocr_ko

    tr_en = _build_system_prompt_translation(
        "English",
        mode="two-step",
        input_language="Japanese",
        terminology_memory=True,
        llm_transcription=True,
        ocr_correction=True,
    )
    assert "<custom_instructions>" in tr_en
    assert "NEW TERMS:" in tr_en.split("## OUTPUT FORMAT", 1)[1]
    assert "→" not in tr_en.split("## GLOSSARY", 1)[1]
    assert "without macrons" in tr_en
    assert "sentence casing" in tr_en.lower() or "sentence case" in tr_en.lower()
    assert "signs" in tr_en.lower()
    assert "standalone ellipsis-only bubbles" in tr_en
    assert "keeping their relative length" not in tr_en

    tr_ja = _build_system_prompt_translation(
        "Japanese",
        mode="two-step",
        input_language="English",
    )
    assert "relative pause length" in tr_ja

    tr_no_mem = _build_system_prompt_translation(
        "English",
        mode="two-step",
        input_language="Korean",
        terminology_memory=False,
        llm_transcription=False,
    )
    assert "without macrons" in tr_no_mem or "romanization" in tr_no_mem.lower()
    assert "Furigana Readings" not in tr_no_mem
    assert "Bold or italic markers in a transcription" not in tr_no_mem
