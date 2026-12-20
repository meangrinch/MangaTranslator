import numpy as np
import pytest
import torch

from core import pipeline
from core.config import MangaTranslatorConfig
from utils.exceptions import CancellationError, TranslationError


def _config() -> MangaTranslatorConfig:
    return MangaTranslatorConfig(device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("exc", "expected_match"),
    [
        (
            TranslationError("Google API HTTP Error: 500 Internal Server Error"),
            r"^All bubbles failed\. Last error: Google API HTTP Error: 500 Internal Server Error$",
        ),
        (
            RuntimeError("socket reset by peer"),
            r"^All bubbles failed\. Last error: RuntimeError: socket reset by peer$",
        ),
        (
            TimeoutError(),
            r"^All bubbles failed\. Last error: TimeoutError$",
        ),
    ],
)
def test_non_critical_exception_surfaces_root_cause(exc, expected_match):
    def fail():
        raise exc

    with pytest.raises(TranslationError, match=expected_match) as exc_info:
        pipeline._translate_or_error_texts(
            fail,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )
    assert exc_info.value.__cause__ is exc


@pytest.mark.parametrize(
    ("returned_texts", "expected_match"),
    [
        (
            ["[Google: Missing item 1]", "[Google: Missing item 2]"],
            r"^All bubbles failed\. Last error: \[Google: Missing item 2\]$",
        ),
        (["", ""], r"^All bubbles failed\.$"),
        (
            ["[Google-Translate: Missing item 1]"],
            r"^All bubbles failed\. Last error: \[Google-Translate: Missing item 1\]$",
        ),
        (
            ["[Google-Translate: Parse error]"],
            r"^All bubbles failed\. Last error: \[Google-Translate: Parse error\]$",
        ),
        (
            ["[Google-OCR: Missing item 1]"],
            r"^All bubbles failed\. Last error: \[Google-OCR: Missing item 1\]$",
        ),
    ],
)
def test_returned_error_or_empty_texts_fail_all_bubbles(returned_texts, expected_match):
    bubbles = [
        {"bbox": (i * 10, 0, (i + 1) * 10, 10)} for i in range(len(returned_texts))
    ]
    with pytest.raises(TranslationError, match=expected_match) as exc_info:
        pipeline._translate_or_error_texts(
            lambda: (returned_texts, []),
            sorted_bubble_data=bubbles,
            image_count=len(returned_texts),
            config=_config(),
            ocr_texts_out=None,
        )
    assert exc_info.value.__cause__ is None


def test_critical_translation_error_and_cancellation_still_reraise_directly():
    def rate_limited():
        raise TranslationError("Google API HTTP Error: 429 Too Many Requests")

    with pytest.raises(
        TranslationError, match=r"^Google API HTTP Error: 429 Too Many Requests$"
    ):
        pipeline._translate_or_error_texts(
            rate_limited,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )

    def cancelled():
        raise CancellationError("Process cancelled by user.")

    with pytest.raises(CancellationError):
        pipeline._translate_or_error_texts(
            cancelled,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )


def test_render_action_skips_two_step_provider_errors_but_allows_normal_brackets():
    prefixes = pipeline._provider_error_prefixes("Meta")
    assert pipeline._render_action({}, "[Meta: Missing item 1]", prefixes) == "invalid"
    assert (
        pipeline._render_action({}, "[Meta-Translate: Missing item 2]", prefixes)
        == "invalid"
    )
    assert (
        pipeline._render_action({}, "[Meta-Translate: Parse error]", prefixes)
        == "invalid"
    )
    assert pipeline._render_action({}, "[Meta-human]", prefixes) == "render"


def test_all_ocr_failed_returns_for_crop_restore_instead_of_raising():
    texts, ocr_texts = pipeline._translate_or_error_texts(
        lambda: (["[OCR FAILED]", "[OCR FAILED]"], ["[OCR FAILED]", "[OCR FAILED]"]),
        sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
        image_count=2,
        config=_config(),
        ocr_texts_out=None,
    )
    assert texts == ["[OCR FAILED]", "[OCR FAILED]"]
    assert ocr_texts == ["[OCR FAILED]", "[OCR FAILED]"]


@pytest.mark.parametrize(
    ("texts", "ocr_texts", "expected_match"),
    [
        (
            ["[OCR FAILED]", "[Google: Missing item 2]"],
            ["[OCR FAILED]", "こんにちは"],
            r"^All bubbles failed\. Last error: \[Google: Missing item 2\]$",
        ),
        (
            ["[Google-Translate: Missing item 1]", "[OCR FAILED]"],
            ["こんにちは", "[OCR FAILED]"],
            r"^All bubbles failed\. Last error: \[Google-Translate: Missing item 1\]$",
        ),
    ],
)
def test_mixed_ocr_failed_and_provider_error_surfaces_provider_error(
    texts, ocr_texts, expected_match
):
    with pytest.raises(TranslationError, match=expected_match):
        pipeline._translate_or_error_texts(
            lambda: (texts, ocr_texts),
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=None,
        )


def test_all_failed_page_does_not_leak_provider_ocr_errors_into_context_out():
    ocr_texts_out: list[str] = []
    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google-OCR: Missing item 2\]$",
    ):
        pipeline._translate_or_error_texts(
            lambda: (
                ["[OCR FAILED]", "[OCR FAILED]"],
                ["[Google-OCR: Missing item 1]", "[Google-OCR: Missing item 2]"],
            ),
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=ocr_texts_out,
        )
    assert ocr_texts_out == []


def test_partial_provider_ocr_error_is_sanitized_in_context_out():
    ocr_texts_out: list[str] = []
    texts, ocr_texts = pipeline._translate_or_error_texts(
        lambda: (
            ["Hello", "[OCR FAILED]"],
            ["こんにちは", "[Google-OCR: Missing item 2]"],
        ),
        sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
        image_count=2,
        config=_config(),
        ocr_texts_out=ocr_texts_out,
    )
    assert texts == ["Hello", "[OCR FAILED]"]
    assert ocr_texts == ["こんにちは", "[Google-OCR: Missing item 2]"]
    assert ocr_texts_out == ["こんにちは → Hello", "[OCR FAILED]"]


def test_detect_page_bubbles_propagates_errors_and_cancellation(monkeypatch):
    from pathlib import Path

    from PIL import Image

    def broken_detect(*_, **__):
        raise RuntimeError("model missing")

    monkeypatch.setattr(pipeline, "detect_speech_bubbles", broken_detect)
    with pytest.raises(RuntimeError, match="model missing"):
        pipeline._detect_page_bubbles(
            Path("p.png"), Image.new("RGB", (8, 8)), _config()
        )

    def cancelled_detect(*_, **__):
        raise CancellationError("cancelled")

    monkeypatch.setattr(pipeline, "detect_speech_bubbles", cancelled_detect)
    with pytest.raises(CancellationError):
        pipeline._detect_page_bubbles(
            Path("p.png"), Image.new("RGB", (8, 8)), _config()
        )


def test_clean_speech_bubbles_for_page_propagates_cleaning_errors(monkeypatch):
    from PIL import Image

    from utils.exceptions import CleaningError

    def broken_clean(*_, **__):
        raise CleaningError("bad mask")

    monkeypatch.setattr(pipeline, "clean_speech_bubbles", broken_clean)
    with pytest.raises(CleaningError, match="bad mask"):
        pipeline._clean_speech_bubbles_for_page(
            Image.new("RGB", (8, 8)),
            [{"bbox": (0, 0, 8, 8)}],
            _config(),
            torch.device("cpu"),
            1.0,
            False,
        )


def test_osb_render_attempts_respects_auto_vertical_text_false():
    config = _config()
    config.outside_text.auto_vertical_text = False
    config.outside_text.follow_tilt = True
    sizes = pipeline._scaled_render_sizes(config, 1.0)
    bubble = {
        "bbox": (0, 0, 100, 50),
        "tilt_deg": 12.0,
        "tilt_conf": 0.9,
    }
    attempts = pipeline._osb_render_attempts(bubble, config, sizes)
    assert all(not vertical for _, vertical, _ in attempts)


def test_osb_render_attempts_caps_horizontal_rotation_for_vertical_axis_only():
    config = _config()
    config.outside_text.follow_tilt = True
    config.outside_text.auto_vertical_text = True
    sizes = pipeline._scaled_render_sizes(config, 1.0)

    horiz_bubble = {
        "bbox": (0, 0, 200, 140),
        "tilt_deg": -37.0,
        "tilt_conf": 1.0,
        "tilt_axis": "horizontal",
    }
    horiz_attempts = pipeline._osb_render_attempts(horiz_bubble, config, sizes)
    assert horiz_attempts[0][0] == pytest.approx(-37.0)
    assert horiz_attempts[0][1] is False

    vert_bubble = {
        "bbox": (0, 0, 120, 180),
        "tilt_deg": -25.0,
        "tilt_conf": 1.0,
        "tilt_axis": "vertical",
    }
    vert_attempts = pipeline._osb_render_attempts(vert_bubble, config, sizes)
    assert vert_attempts[0][0] == pytest.approx(-20.0)
    assert vert_attempts[0][1] is False
    assert vert_attempts[1][0] == pytest.approx(-25.0)
    assert vert_attempts[1][1] is True


def test_text_render_config_tracks_is_outside_text():
    config = _config()
    sizes = pipeline._scaled_render_sizes(config, 1.0)
    bubble_cfg = pipeline._text_render_config(config, sizes, is_outside_text=False)
    osb_cfg = pipeline._text_render_config(config, sizes, is_outside_text=True)
    assert bubble_cfg.is_outside_text is False
    assert osb_cfg.is_outside_text is True


def test_render_outside_text_restores_original_patch_when_all_attempts_fail():
    from PIL import Image

    cleaned_page = Image.new("RGB", (60, 60), "white")
    original_crop = Image.new("RGB", (40, 40), (12, 34, 56))
    bubble = {
        "bbox": (10, 10, 50, 50),
        "is_outside_text": True,
        "original_crop_pil": original_crop,
    }
    config = _config()
    sizes = pipeline._scaled_render_sizes(config, 1.0)
    restored = pipeline._render_outside_text(
        cleaned_page, bubble, "HELLO", "1", config, sizes, []
    )
    assert restored is not None
    assert restored.getpixel((25, 25)) == (12, 34, 56)
    assert restored.getpixel((5, 5)) == (255, 255, 255)

    bubble_without_crop = {"bbox": (10, 10, 50, 50), "is_outside_text": True}
    assert (
        pipeline._render_outside_text(
            cleaned_page, bubble_without_crop, "HELLO", "1", config, sizes, []
        )
        is None
    )


def test_render_osb_attempt_selects_sfx_or_narration_font_with_main_fallback(
    monkeypatch,
):
    from PIL import Image

    seen_font_dirs = []

    def fake_render(**kwargs):
        seen_font_dirs.append(kwargs["font_dir"])
        return kwargs["pil_image"]

    monkeypatch.setattr(pipeline, "render_text_skia", fake_render)
    page = Image.new("RGB", (80, 80), "white")
    attempt = (0.0, False, None)

    config = _config()
    config.rendering.font_dir = "fonts/Main"
    config.outside_text.sfx_font_dir = "fonts/Sfx"
    config.outside_text.narration_font_dir = "fonts/Narration"
    sizes = pipeline._scaled_render_sizes(config, 1.0)

    pipeline._render_osb_attempt(
        page,
        {"bbox": (10, 10, 60, 40), "is_outside_text": True, "osb_type": "sfx"},
        "BAM",
        "1",
        config,
        sizes,
        attempt,
    )
    pipeline._render_osb_attempt(
        page,
        {"bbox": (10, 10, 60, 40), "is_outside_text": True, "osb_type": "narration"},
        "LATER",
        "2",
        config,
        sizes,
        attempt,
    )

    # Unset SFX falls back independently to main font (not narration font)
    config.outside_text.sfx_font_dir = None
    pipeline._render_osb_attempt(
        page,
        {"bbox": (10, 10, 60, 40), "is_outside_text": True, "osb_type": "sfx"},
        "BAM",
        "3",
        config,
        sizes,
        attempt,
    )

    # Unset narration falls back independently to main font (not SFX font)
    config.outside_text.sfx_font_dir = "fonts/Sfx"
    config.outside_text.narration_font_dir = None
    pipeline._render_osb_attempt(
        page,
        {"bbox": (10, 10, 60, 40), "is_outside_text": True, "osb_type": "narration"},
        "LATER",
        "4",
        config,
        sizes,
        attempt,
    )

    assert seen_font_dirs == [
        "fonts/Sfx",
        "fonts/Narration",
        "fonts/Main",
        "fonts/Main",
    ]


def test_generate_test_placeholders_selects_sfx_and_narration_fonts(monkeypatch):
    from types import SimpleNamespace

    from core.text import placeholders

    seen_font_dirs = []

    def fake_render(**kwargs):
        seen_font_dirs.append((kwargs["bubble_id"], kwargs["font_dir"]))
        return SimpleNamespace(info={"font_size": 999})

    monkeypatch.setattr(placeholders, "render_text_skia", fake_render)
    config = _config()
    config.rendering.font_dir = "fonts/Main"
    config.outside_text.sfx_font_dir = "fonts/Sfx"
    config.outside_text.narration_font_dir = "fonts/Narration"

    bubbles = [
        {"bbox": (0, 0, 40, 40), "is_outside_text": False},
        {"bbox": (0, 0, 40, 40), "is_outside_text": True, "osb_type": "sfx"},
        {"bbox": (0, 0, 40, 40), "is_outside_text": True, "osb_type": "narration"},
    ]
    placeholders.generate_test_placeholders(
        bubbles, [], config, 8, 32, 10, 64, verbose=False
    )

    assert seen_font_dirs == [
        ("1", "fonts/Main"),
        ("2", "fonts/Sfx"),
        ("3", "fonts/Narration"),
    ]


def test_cli_parses_separate_osb_sfx_and_narration_font_dirs(monkeypatch, tmp_path):
    import sys

    import main as cli_main

    captured = {}
    img = tmp_path / "page.png"
    img.write_bytes(b"")
    out = tmp_path / "out.png"

    def fake_translate(image_path, config, output_path=None, **kwargs):
        captured["config"] = config

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--input",
            str(img),
            "--output",
            str(out),
            "--test-mode",
            "--font-dir",
            "fonts/Main",
            "--osb-sfx-font-dir",
            "fonts/Sfx",
            "--osb-narration-font-dir",
            "fonts/Narration",
        ],
    )
    cli_main.main()

    assert captured["config"].outside_text.sfx_font_dir == "fonts/Sfx"
    assert captured["config"].outside_text.narration_font_dir == "fonts/Narration"

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--input", str(img), "--osb-font-dir", "fonts/Old"],
    )
    with pytest.raises(SystemExit) as exc:
        cli_main.main()
    assert exc.value.code == 2


def test_render_action_supports_keep_original_token_and_normalized_osb_match():
    from PIL import Image

    crop = Image.new("RGB", (20, 20), (10, 20, 30))
    osb = {"bbox": (0, 0, 20, 20), "is_outside_text": True, "original_crop_pil": crop}
    bubble = {
        "bbox": (0, 0, 20, 20),
        "is_outside_text": False,
        "original_crop_pil": crop,
    }

    assert pipeline._render_action(osb, "[KEEP ORIGINAL]", ()) == "keep_original"
    assert pipeline._render_action(osb, "[keep original]", ()) == "keep_original"
    assert pipeline._render_action(bubble, "[KEEP ORIGINAL]", ()) == "keep_original"
    assert (
        pipeline._render_action({"bbox": (0, 0, 20, 20)}, "[KEEP ORIGINAL]", ())
        == "ocr_failed"
    )

    osb_norm = {**osb, "ocr_text": "ONEPUNCH-MAN"}
    assert pipeline._render_action(osb_norm, "**One Punch-Man**", ()) == "keep_original"
    assert pipeline._render_action(osb_norm, "One Punch Man", ()) == "keep_original"

    assert pipeline._render_action({**osb, "ocr_text": "ドン"}, "BOOM", ()) == "render"
    assert pipeline._render_action({**osb, "ocr_text": "!?"}, "...", ()) == "render"


def test_paste_original_crop_uses_expanded_mask_without_overwriting_neighbors():
    from PIL import Image

    cleaned = Image.new("RGB", (60, 60), (255, 255, 255))
    orig = Image.new("RGB", (30, 30), (12, 34, 56))
    # L-shaped mask: restore expanded top/left halo, leave bottom-right neighbor untouched
    mask_arr = np.zeros((30, 30), dtype=np.uint8)
    mask_arr[:20, :] = 255
    mask_arr[:, :20] = 255
    bubble = {
        "bbox": (15, 15, 35, 35),
        "original_crop_pil": orig,
        "original_crop_bbox": (10, 10, 40, 40),
        "original_crop_mask": Image.fromarray(mask_arr, mode="L"),
    }

    restored = pipeline._paste_original_crop(cleaned, bubble)
    assert restored.getpixel((12, 12)) == (12, 34, 56)  # halo restored outside bbox
    assert restored.getpixel((35, 35)) == (255, 255, 255)  # masked-out neighbor kept


def test_all_keep_original_translations_succeed_and_restore_without_empty_bubbles():
    from PIL import Image

    crop = Image.new("RGB", (20, 20), (44, 55, 66))
    cleaned = Image.new("RGB", (40, 40), (255, 255, 255))
    bubble = {
        "bbox": (10, 10, 30, 30),
        "is_outside_text": True,
        "original_crop_pil": crop,
    }
    config = _config()
    texts, ocr_texts = pipeline._translate_or_error_texts(
        lambda: (["[KEEP ORIGINAL]"], ["HKLLI KLAMA"]),
        [bubble],
        1,
        config,
        ocr_texts_out=None,
    )
    assert texts == ["[KEEP ORIGINAL]"]
    assert ocr_texts == ["HKLLI KLAMA"]

    empty_bubbles = []
    sizes = pipeline._scaled_render_sizes(config, 1.0)
    out = pipeline._render_translations(
        cleaned,
        [bubble],
        texts,
        [],
        np.zeros((40, 40, 3), dtype=np.uint8),
        config,
        sizes,
        1.0,
        empty_bubbles,
        None,
    )
    assert empty_bubbles == []
    assert out.getpixel((20, 20)) == (44, 55, 66)
