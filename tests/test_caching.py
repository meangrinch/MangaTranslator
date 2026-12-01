from dataclasses import replace

import pytest
from PIL import Image

from core.caching import UnifiedCache
from core.config import TranslationConfig

RANDOM = TranslationConfig(temperature=0.7, top_k=40, top_p=0.9)
DETERMINISTIC = replace(RANDOM, temperature=0.0)


def _key(cache, config=DETERMINISTIC, **kwargs):
    return cache.get_translation_cache_key(["b1", "b2"], "page", config, **kwargs)


@pytest.fixture
def cache():
    return UnifiedCache()


def test_translation_key_none_when_sampling_is_random(cache):
    assert _key(cache, RANDOM) is None
    assert _key(cache, replace(RANDOM, force_cache_translations=True)) is not None


@pytest.mark.parametrize(
    "overrides", [{"temperature": 0.0}, {"top_k": 1}, {"top_p": 0.0}]
)
def test_translation_key_present_when_deterministic(cache, overrides):
    assert _key(cache, replace(RANDOM, **overrides)) is not None


def test_translation_key_is_stable(cache):
    assert _key(cache) == _key(UnifiedCache())
    assert _key(cache, replace(DETERMINISTIC, special_instructions="x")) == _key(
        cache, replace(DETERMINISTIC, special_instructions="  x \n")
    )


@pytest.mark.parametrize(
    "change",
    [
        {"config": replace(DETERMINISTIC, model_name="other-model")},
        {"config": replace(DETERMINISTIC, output_language="French")},
        {"previous_context_texts": [["earlier line"]]},
        {"previous_context_images": [{"data": "img"}]},
    ],
)
def test_translation_key_changes_with_inputs(cache, change):
    assert _key(cache, **change) != _key(cache)


def test_translation_key_changes_with_glossary_entries(cache, tmp_path):
    path = tmp_path / "g.txt"
    config = replace(
        DETERMINISTIC, terminology_memory=True, terminology_memory_path=str(path)
    )
    empty = _key(cache, config)
    path.write_text("猫猫 -> Maomao\n", encoding="utf-8")
    one_term = _key(cache, config)
    assert empty != one_term
    path.write_text("猫猫 -> Maomao\n# note\n", encoding="utf-8")
    assert _key(cache, config) == one_term


def test_translation_round_trip(cache):
    key = _key(cache)
    cache.set_translation(key, ["hello"], ocr_texts=["こんにちは"])
    assert cache.get_translation(key) == (["hello"], ["こんにちは"])
    assert cache.get_translation(None) == (None, None)


def test_translation_with_failed_items_is_not_cached(cache, monkeypatch):
    from core.services import translation

    calls = []

    def fake_endpoint(*args, **kwargs):
        calls.append(1)
        return "1: 原文 || Hello"

    monkeypatch.setattr(translation, "get_cache", lambda: cache)
    monkeypatch.setattr(translation, "_call_llm_endpoint", fake_endpoint)
    config = replace(DETERMINISTIC, provider="P", translation_mode="one-step")

    def translate():
        return translation.call_translation_api_batch(
            config, ["b1", "b2"], "page", ["image/png"] * 2, "image/png", [{}, {}]
        )

    assert translate() == ["Hello", "[P: Missing item 2]"]
    translate()
    assert len(calls) == 2


def test_layout_key_depends_on_pixels_and_model_path(cache):
    white = Image.new("RGB", (8, 8), "white")
    black = Image.new("RGB", (8, 8), "black")
    base = cache.get_layout_cache_key(white, "layout.safetensors")
    assert base == cache.get_layout_cache_key(white.copy(), "layout.safetensors")
    assert base != cache.get_layout_cache_key(black, "layout.safetensors")
    assert base != cache.get_layout_cache_key(white, "other.safetensors")


def test_layout_detection_round_trip_and_clear(cache):
    white = Image.new("RGB", (8, 8), "white")
    key = cache.get_layout_cache_key(white, "layout.safetensors")
    cache.set_layout_detection(key, (0.25, "payload"))
    assert cache.get_layout_detection(key) == (0.25, "payload")
    assert cache.get_cache_stats()["layout"] == 1
    cache.clear_layout_cache()
    assert cache.get_layout_detection(key) is None


def test_set_current_image_clears_caches_on_new_image(cache):
    white = Image.new("RGB", (8, 8), "white")
    cache.set_current_image(white)
    key = _key(cache)
    cache.set_translation(key, ["hello"])

    cache.set_current_image(white.copy())
    assert cache.get_translation(key)[0] == ["hello"]

    cache.set_current_image(Image.new("RGB", (8, 8), "black"))
    assert cache.get_translation(key) == (None, None)


def test_layout_cache_survives_other_page_and_holds_multiple_pages(cache):
    page1 = Image.new("RGB", (8, 8), "white")
    page2 = Image.new("RGB", (8, 8), "black")
    key1 = cache.get_layout_cache_key(page1, "layout.safetensors")
    key2 = cache.get_layout_cache_key(page2, "layout.safetensors")

    cache.set_current_image(page1)
    cache.set_layout_detection(key1, (0.25, "p1"))
    cache.set_current_image(page2)
    cache.set_layout_detection(key2, (0.25, "p2"))

    # Another worker starting page2 must not evict page1's layout detections
    assert cache.get_layout_detection(key1) == (0.25, "p1")
    assert cache.get_layout_detection(key2) == (0.25, "p2")
    cache.clear_all()
    assert cache.get_layout_detection(key1) is None
