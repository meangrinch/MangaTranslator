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
