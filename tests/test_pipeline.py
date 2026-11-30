import pytest
import torch

from core import pipeline
from core.config import MangaTranslatorConfig
from utils.exceptions import CancellationError, TranslationError


def _config() -> MangaTranslatorConfig:
    return MangaTranslatorConfig(yolo_model_path="model.pt", device=torch.device("cpu"))


def test_non_critical_translation_error_surfaces_root_cause():
    def fail():
        raise TranslationError("Google API HTTP Error: 500 Internal Server Error")

    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: Google API HTTP Error: 500 Internal Server Error$",
    ) as exc_info:
        pipeline._translate_or_error_texts(
            fail,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )
    assert isinstance(exc_info.value.__cause__, TranslationError)


def test_generic_exception_surfaces_type_and_message():
    def fail():
        raise RuntimeError("socket reset by peer")

    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: RuntimeError: socket reset by peer$",
    ) as exc_info:
        pipeline._translate_or_error_texts(
            fail,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_empty_message_exception_falls_back_to_type_name():
    def fail():
        raise TimeoutError()

    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: TimeoutError$",
    ) as exc_info:
        pipeline._translate_or_error_texts(
            fail,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}],
            image_count=1,
            config=_config(),
            ocr_texts_out=None,
        )
    assert isinstance(exc_info.value.__cause__, TimeoutError)


def test_returned_error_texts_surface_last_non_empty_error():
    def all_invalid():
        return ["[Google: Missing item 1]", "[Google: Missing item 2]"], []

    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google: Missing item 2\]$",
    ) as exc_info:
        pipeline._translate_or_error_texts(
            all_invalid,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=None,
        )
    assert exc_info.value.__cause__ is None


def test_empty_returned_texts_keep_plain_all_bubbles_failed():
    def all_empty():
        return ["", ""], []

    with pytest.raises(TranslationError, match=r"^All bubbles failed\.$"):
        pipeline._translate_or_error_texts(
            all_empty,
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=None,
        )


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


@pytest.mark.parametrize(
    "placeholder",
    [
        "[Google-Translate: Missing item 1]",
        "[Google-Translate: Parse error]",
        "[Google-OCR: Missing item 1]",
    ],
)
def test_two_step_provider_error_placeholders_fail_all_bubbles(placeholder):
    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google-(Translate|OCR): ",
    ):
        pipeline._translate_or_error_texts(
            lambda: ([placeholder], []),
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


def test_all_ocr_failed_from_provider_ocr_error_still_raises_with_ocr_error():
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
            ocr_texts_out=None,
        )


def test_mixed_ocr_failed_and_provider_error_still_raises():
    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google: Missing item 2\]$",
    ):
        pipeline._translate_or_error_texts(
            lambda: (
                ["[OCR FAILED]", "[Google: Missing item 2]"],
                ["[OCR FAILED]", "こんにちは"],
            ),
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=None,
        )


def test_mixed_provider_error_before_trailing_ocr_failed_surfaces_provider_error():
    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google-Translate: Missing item 1\]$",
    ):
        pipeline._translate_or_error_texts(
            lambda: (
                ["[Google-Translate: Missing item 1]", "[OCR FAILED]"],
                ["こんにちは", "[OCR FAILED]"],
            ),
            sorted_bubble_data=[{"bbox": (0, 0, 10, 10)}, {"bbox": (10, 0, 20, 10)}],
            image_count=2,
            config=_config(),
            ocr_texts_out=None,
        )


def test_all_failed_page_does_not_leak_provider_ocr_errors_into_context_out():
    ocr_texts_out: list[str] = []
    with pytest.raises(
        TranslationError,
        match=r"^All bubbles failed\. Last error: \[Google-OCR: Empty response\]$",
    ):
        pipeline._translate_or_error_texts(
            lambda: (
                ["[OCR FAILED]", "[OCR FAILED]"],
                ["[Google-OCR: Empty response]", "[Google-OCR: Empty response]"],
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
