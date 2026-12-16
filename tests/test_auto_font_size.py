import numpy as np
import pytest
import torch

from core import pipeline
from core.config import MangaTranslatorConfig, RenderingConfig, TranslationConfig
from core.image.image_utils import (
    estimate_glyph_size,
    estimate_glyph_size_from_glyph_mask,
)

CAP_HEIGHT_RATIO = 0.5


def _bubble_page(glyph: int, dark: bool = False, glyph_width: int | None = None):
    """A 200x200 page with one bubble holding a column of glyphs plus small ruby marks."""
    paper, ink = (0, 255) if dark else (255, 0)
    gray = np.full((200, 200), 128, dtype=np.uint8)
    mask = np.zeros_like(gray)
    mask[10:190, 40:160] = 255
    gray[mask == 255] = paper
    for i in range(5):
        y = 20 + i * (glyph + 6)
        gray[y : y + glyph, 60 : 60 + (glyph_width or glyph)] = ink
        for x in (120, 140):
            gray[y : y + glyph // 3, x : x + glyph // 3] = ink
    return gray, (40, 10, 160, 190), mask


def _resolve(
    glyph: int | None,
    input_language: str = "Japanese",
    auto_font_size: bool = True,
    auto_font_size_scale: float = 1.0,
    min_font: int = 8,
    max_font: int = 100,
    processing_scale: float = 1.0,
    strip_glyph_size: list[float] | None = None,
) -> int:
    gray, bbox, mask = _bubble_page(glyph or 24)
    if glyph is None:
        gray[mask == 255] = 255
    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        translation=TranslationConfig(input_language=input_language),
        rendering=RenderingConfig(
            auto_font_size=auto_font_size,
            auto_font_size_scale=auto_font_size_scale,
        ),
    )
    return pipeline._resolve_main_max_font(
        config,
        np.dstack([gray] * 3),
        [{"bbox": bbox, "mask": mask}, {"bbox": bbox, "mask": None}],
        min_font,
        max_font,
        processing_scale,
        strip_glyph_size,
        False,
    )


@pytest.fixture(autouse=True)
def fake_font(monkeypatch):
    monkeypatch.setattr(
        pipeline, "find_font_variants", lambda *a, **k: {"regular": "font.ttf"}
    )
    monkeypatch.setattr(pipeline, "get_cap_height_ratio", lambda _: CAP_HEIGHT_RATIO)


@pytest.mark.parametrize("dark", [False, True])
def test_estimate_glyph_size_measures_full_size_glyphs(dark):
    gray, bbox, mask = _bubble_page(24, dark)

    size, parts = estimate_glyph_size(gray, bbox, mask, True)

    assert size == pytest.approx(24, abs=1)
    assert parts == 15


def test_estimate_glyph_size_returns_none_without_text():
    gray, bbox, mask = _bubble_page(24)
    gray[mask == 255] = 255

    assert estimate_glyph_size(gray, bbox, mask, True) is None


def test_estimate_glyph_size_ignores_width_unless_glyphs_are_full_width():
    # Touching letters merge into ink parts much wider than one letter is tall
    gray, bbox, mask = _bubble_page(24, glyph_width=40)

    assert estimate_glyph_size(gray, bbox, mask, False)[0] == pytest.approx(24, abs=1)
    assert estimate_glyph_size(gray, bbox, mask, True)[0] == pytest.approx(40, abs=1)


def _faint_strokes_page(full_width: bool):
    """Glyphs drawn in solid ink apart from a light gray stroke, as in thin JPEG lettering."""
    gray, bbox, mask = _bubble_page(24)
    gray[mask == 255] = 255
    for i in range(5):
        y = 20 + i * 30
        if full_width:
            # Four solid quarters held together only by a faint hairline cross
            gray[y : y + 24, 60:84] = 0
            gray[y + 11 : y + 13, 60:84] = 160
            gray[y : y + 24, 71:73] = 160
        else:
            # A solid letter with a faint anti-aliasing fringe above and below
            gray[y : y + 24, 60:76] = 0
            gray[[y - 1, y + 24], 60:76] = 160
    return gray, bbox, mask


def test_estimate_glyph_size_keeps_faint_strokes_of_full_width_glyphs():
    gray, bbox, mask = _faint_strokes_page(True)

    assert estimate_glyph_size(gray, bbox, mask, True)[0] == pytest.approx(24, abs=1)


def test_estimate_glyph_size_ignores_faint_fringe_around_letters():
    gray, bbox, mask = _faint_strokes_page(False)

    assert estimate_glyph_size(gray, bbox, mask, False)[0] == pytest.approx(24, abs=0.5)


def _page_glyph_size(monkeypatch, *bubbles: tuple[float, int]) -> float | None:
    measured = iter(bubbles)
    monkeypatch.setattr(pipeline, "estimate_glyph_size", lambda *a: next(measured))
    infos = [{"bbox": (0, 0, 1, 1), "mask": np.zeros((1, 1), np.uint8)}] * len(bubbles)
    return pipeline._page_glyph_size(np.zeros((1, 1), np.uint8), infos, True)


@pytest.mark.parametrize(
    "outlier",
    [(5.0, 3), (169.0, 4)],
    ids=["ellipsis-only bubble", "shout in giant lettering"],
)
def test_page_glyph_size_lets_bubbles_with_more_text_outvote_outliers(
    monkeypatch, outlier
):
    assert _page_glyph_size(monkeypatch, outlier, (27.0, 20)) == 27.0
    assert _page_glyph_size(monkeypatch, (27.0, 20), outlier) == 27.0


def test_page_glyph_size_does_not_favor_bubbles_with_denser_text(monkeypatch):
    # Small print packs in more ink parts but is still one bubble's worth of evidence
    assert _page_glyph_size(monkeypatch, (15.0, 99), (20.0, 28), (26.0, 38)) == 20.0
    assert _page_glyph_size(monkeypatch, (22.0, 64), (30.0, 23)) == 26.0


@pytest.mark.parametrize("lone_bubble", [(5.0, 3), (169.0, 4)])
def test_page_glyph_size_needs_enough_ink_to_trust(monkeypatch, lone_bubble):
    assert _page_glyph_size(monkeypatch, lone_bubble) is None


def test_auto_font_size_follows_original_lettering_within_limits():
    expected = round(pipeline.AUTO_FONT_CJK_GLYPH_RATIO * 24 / CAP_HEIGHT_RATIO)

    assert _resolve(24) == expected
    assert _resolve(24, max_font=20) == 20
    assert _resolve(24, min_font=50) == 50


def test_auto_font_size_matches_non_cjk_lettering_at_full_size():
    assert _resolve(24, input_language="English") == round(24 / CAP_HEIGHT_RATIO)


def test_auto_font_size_disabled_keeps_max():
    assert _resolve(24, auto_font_size=False, max_font=16) == 16


def test_auto_font_size_assumes_typical_lettering_when_nothing_is_measurable():
    expected = round(pipeline.AUTO_FONT_TYPICAL_CAP_HEIGHT * 2.0 / CAP_HEIGHT_RATIO)

    assert _resolve(None, processing_scale=2.0) == expected


def test_auto_font_size_is_shared_by_the_sections_of_a_strip():
    strip_glyph_size: list[float] = []

    assert _resolve(None, strip_glyph_size=strip_glyph_size) == _resolve(None)
    assert strip_glyph_size == []
    first = _resolve(24, auto_font_size_scale=1.25, strip_glyph_size=strip_glyph_size)
    assert strip_glyph_size == [pytest.approx(24, abs=1)]
    assert (
        _resolve(12, auto_font_size_scale=1.25, strip_glyph_size=strip_glyph_size)
        == first
    )
    assert (
        _resolve(None, auto_font_size_scale=1.25, strip_glyph_size=strip_glyph_size)
        == first
    )


def test_auto_font_size_scale_multiplies_resolved_and_fallback_within_limits():
    expected = round(pipeline.AUTO_FONT_CJK_GLYPH_RATIO * 24 * 1.25 / CAP_HEIGHT_RATIO)
    expected_fallback = round(
        pipeline.AUTO_FONT_TYPICAL_CAP_HEIGHT * 2.0 * 1.3 / CAP_HEIGHT_RATIO
    )

    assert _resolve(24, auto_font_size_scale=1.25) == expected
    assert _resolve(24, auto_font_size_scale=1.5, max_font=40) == 40
    assert (
        _resolve(None, auto_font_size_scale=1.3, processing_scale=2.0)
        == expected_fallback
    )


def test_estimate_glyph_size_from_glyph_mask_ignores_border_and_splits_touching_blobs():
    # Double-bordered caption box with 5 crisp 24x20 letters whose SAM-TS-L mask bridges
    # adjacent glyphs into one continuous strip.
    gray = np.full((220, 260), 255, dtype=np.uint8)
    # Outer and inner rectangular black borders
    gray[10:210, 10:14] = 0
    gray[10:210, 246:250] = 0
    gray[10:14, 10:250] = 0
    gray[206:210, 10:250] = 0
    gray[22:198, 22:25] = 0
    gray[22:198, 235:238] = 0
    gray[22:25, 22:238] = 0
    gray[195:198, 22:238] = 0

    glyph_mask = np.zeros_like(gray, dtype=bool)
    for i in range(5):
        x = 50 + i * 28
        gray[95:119, x : x + 20] = 0
    # Bridged SAM-TS-L mask spanning all 5 letters (would read width=132 if not split by ink)
    glyph_mask[93:121, 48:184] = True

    measured = estimate_glyph_size_from_glyph_mask(
        gray, (10, 10, 250, 210), glyph_mask, full_width=True
    )

    assert measured is not None
    size, parts = measured
    assert size == pytest.approx(24, abs=1)
    assert parts == 5


def test_resolve_narration_max_fonts_sizes_each_narration_box_and_skips_sfx():
    # Tall page with a quiet 20 px caption, a dramatic 60 px title, an SFX, and a bubble.
    gray = np.full((420, 420), 255, dtype=np.uint8)
    glyph_prob = np.zeros((420, 420), dtype=np.float32)

    # Quiet narration box (10, 10, 410, 150): 6 letters of height 20
    for i in range(6):
        x = 40 + i * 32
        gray[60:80, x : x + 18] = 0
        glyph_prob[58:82, x - 1 : x + 19] = 0.9

    # Giant title narration box (10, 170, 410, 330): 4 letters of height 60
    for i in range(4):
        x = 40 + i * 80
        gray[220:280, x : x + 48] = 0
        glyph_prob[218:282, x - 1 : x + 49] = 0.9

    quiet_narr = {
        "bbox": (10, 10, 410, 150),
        "original_bbox": (10, 10, 410, 150),
        "is_outside_text": True,
        "osb_type": "narration",
    }
    title_narr = {
        "bbox": (10, 170, 410, 330),
        "original_bbox": (10, 170, 410, 330),
        "is_outside_text": True,
        "osb_type": "narration",
    }
    sfx = {
        "bbox": (10, 340, 200, 410),
        "original_bbox": (10, 340, 200, 410),
        "is_outside_text": True,
        "osb_type": "sfx",
    }
    bubble = {"bbox": (220, 340, 410, 410), "is_outside_text": False}

    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        translation=TranslationConfig(input_language="English"),
        rendering=RenderingConfig(auto_font_size=True, auto_font_size_scale=1.1),
    )

    pipeline._resolve_narration_max_fonts(
        config,
        np.dstack([gray] * 3),
        [quiet_narr, title_narr, sfx, bubble],
        min_font=10,
        max_font=180,
        glyph_prob=glyph_prob,
        verbose=False,
    )

    assert quiet_narr["max_font_size"] == round(20 * 1.1 / CAP_HEIGHT_RATIO)
    assert title_narr["max_font_size"] == round(60 * 1.1 / CAP_HEIGHT_RATIO)
    assert "max_font_size" not in sfx
    assert "max_font_size" not in bubble


def test_resolve_narration_max_fonts_skips_when_disabled_or_too_few_parts():
    gray = np.full((200, 200), 255, dtype=np.uint8)
    glyph_prob = np.zeros((200, 200), dtype=np.float32)
    # Only 3 small dots ("...") -> below AUTO_FONT_NARRATION_MIN_PARTS
    for i in range(3):
        x = 50 + i * 20
        gray[90:98, x : x + 8] = 0
        glyph_prob[89:99, x - 1 : x + 9] = 0.9

    ellipsis_narr = {
        "bbox": (10, 10, 190, 190),
        "original_bbox": (10, 10, 190, 190),
        "is_outside_text": True,
        "osb_type": "narration",
    }
    enabled_cfg = MangaTranslatorConfig(
        device=torch.device("cpu"),
        translation=TranslationConfig(input_language="English"),
        rendering=RenderingConfig(auto_font_size=True, auto_font_size_scale=1.1),
    )
    pipeline._resolve_narration_max_fonts(
        enabled_cfg,
        np.dstack([gray] * 3),
        [ellipsis_narr],
        min_font=10,
        max_font=180,
        glyph_prob=glyph_prob,
        verbose=False,
    )
    assert "max_font_size" not in ellipsis_narr

    # Even with plenty of glyphs, disabled auto_font_size must leave narration untouched
    for i in range(6):
        x = 20 + i * 26
        gray[120:140, x : x + 16] = 0
        glyph_prob[119:141, x - 1 : x + 17] = 0.9
    disabled_cfg = MangaTranslatorConfig(
        device=torch.device("cpu"),
        translation=TranslationConfig(input_language="English"),
        rendering=RenderingConfig(auto_font_size=False),
    )
    pipeline._resolve_narration_max_fonts(
        disabled_cfg,
        np.dstack([gray] * 3),
        [ellipsis_narr],
        min_font=10,
        max_font=180,
        glyph_prob=glyph_prob,
        verbose=False,
    )
    assert "max_font_size" not in ellipsis_narr


def test_text_render_config_honors_max_font_size_override():
    config = MangaTranslatorConfig(device=torch.device("cpu"))
    sizes = pipeline._RenderSizes(
        main_min_font=8,
        main_max_font=32,
        osb_min_font=10,
        osb_max_font=174,
        padding_pixels=4.0,
        osb_padding_pixels=4.0,
        osb_outline_ratio=0.15,
    )

    default_cfg = pipeline._text_render_config(config, sizes, is_outside_text=True)
    capped_cfg = pipeline._text_render_config(
        config, sizes, is_outside_text=True, max_font_size_override=66
    )

    assert default_cfg.max_font_size == 174
    assert capped_cfg.max_font_size == 66
    assert capped_cfg.min_font_size == 10
