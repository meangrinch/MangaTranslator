import io
import math

import numpy as np
import pytest
import skia
import uharfbuzz as hb
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from core.text import layout_engine
from utils.exceptions import RenderingError


def test_check_fit_hyphenates_word_at_exactly_min_length(monkeypatch):
    monkeypatch.setattr(
        layout_engine,
        "calculate_styled_line_width",
        lambda text, *args, **kwargs: 10.0 * len(text),
    )
    fit = layout_engine.check_fit(
        font_size=12,
        text="BEAUTIFUL",
        max_render_width=50,
        max_render_height=1000,
        regular_hb_face=hb.Face(b""),
        regular_typeface=skia.Typeface.MakeEmpty(),
        loaded_hb_faces={},
        features_to_enable={},
        line_spacing_mult=1.0,
        hyphenate_before_scaling=True,
        hyphenation_min_word_length=9,
        badness_exponent=3.0,
        hyphenation_language="English",
    )
    assert fit is not None
    assert [line["text_with_markers"] for line in fit["lines"]] == ["BEAU-", "TIFUL"]


class _Metrics:
    fAscent = -15.0
    fDescent = 5.0


def _fixed_ratio_fit(width_ratio: float):
    """check_fit stand-in that lays out one line spanning width_ratio of the offered width."""

    def fit(font_size, text, max_render_width, *args, **kwargs):
        line_width = width_ratio * max_render_width
        return {
            "lines": [{"width": line_width, "text_with_markers": text}],
            "metrics": _Metrics(),
            "max_line_width": line_width,
            "line_height": 20.0,
            "block_height": 20.0,
        }

    return fit


def _layout_in_box(safe_area_mask, box_size=100):
    return layout_engine.find_optimal_layout(
        "Lorem",
        box_size,
        box_size,
        regular_hb_face=hb.Face(b""),
        regular_typeface=skia.Typeface.MakeEmpty(),
        loaded_hb_faces={},
        features_to_enable={},
        min_font_size=12,
        max_font_size=12,
        safe_area_mask=safe_area_mask,
        box_top_left=(0, 0),
    )


def test_layout_rejects_spike_between_line_corners(monkeypatch):
    monkeypatch.setattr(layout_engine, "check_fit", _fixed_ratio_fit(0.8))
    safe_area_mask = np.full((100, 100), 255, dtype=np.uint8)
    # An outline spike reaching into the middle of the line's left edge, clear of its corners
    safe_area_mask[49:52, 0:30] = 0

    with pytest.raises(RenderingError):
        _layout_in_box(safe_area_mask)


def test_layout_checks_squeezed_lines_where_they_are_drawn(monkeypatch):
    monkeypatch.setattr(layout_engine, "check_fit", _fixed_ratio_fit(0.8))
    safe_area_mask = np.zeros((100, 100), dtype=np.uint8)
    safe_area_mask[:, 12:89] = 255

    # Full width (80 px line at x 10-90) collides; the first squeeze (72 px) fits when
    # centered on the box like the drawing does (x 14-86)
    layout = _layout_in_box(safe_area_mask)

    assert layout["lines"][0]["width"] == pytest.approx(72.0)


# Glyph outlines in font units (1000 per em), clockwise from the baseline
BOX_GLYPH = [(50, 0), (50, 700), (550, 700), (550, 0)]
# Fills only the lower-right half of its bounding box, leaving the top-left corner empty
TRIANGLE_GLYPH = [(50, 0), (550, 700), (550, 0)]


def _single_glyph_font_bytes(outline: list[tuple[int, int]]) -> bytes:
    """Font whose only glyph, "A", is the given polygon, with nothing below the baseline."""
    pen = TTGlyphPen(None)
    pen.moveTo(outline[0])
    for point in outline[1:]:
        pen.lineTo(point)
    pen.closePath()

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "A"])
    fb.setupCharacterMap({ord("A"): "A"})
    fb.setupGlyf({".notdef": TTGlyphPen(None).glyph(), "A": pen.glyph()})
    fb.setupHorizontalMetrics({".notdef": (600, 0), "A": (600, 50)})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupOS2(
        sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200
    )
    fb.setupNameTable({"familyName": "Test Glyph", "styleName": "Regular"})
    fb.setupPost()
    buffer = io.BytesIO()
    fb.save(buffer)
    return buffer.getvalue()


def _real_font_layout(font_bytes, text, font_size, safe_area_mask):
    hb_face = hb.Face(font_bytes)
    box_h, box_w = safe_area_mask.shape
    return layout_engine.find_optimal_layout(
        text,
        box_w,
        box_h,
        regular_hb_face=hb_face,
        regular_typeface=_typeface(font_bytes),
        loaded_hb_faces={"regular": hb_face},
        features_to_enable={},
        min_font_size=font_size,
        max_font_size=font_size,
        safe_area_mask=safe_area_mask,
        box_top_left=(0, 0),
    )


def _typeface(font_bytes):
    return skia.Typeface.MakeFromData(skia.Data.MakeWithCopy(font_bytes))


def _single_line_baseline(font_bytes, font_size, box_h):
    """Baseline y of a one-line block centered in a box, as draw_layout places it."""
    metrics = skia.Font(_typeface(font_bytes), font_size).getMetrics()
    line_top = box_h / 2 - (metrics.fDescent - metrics.fAscent) / 2
    return line_top - metrics.fAscent, metrics


def test_layout_allows_empty_descender_strip_inside_padding():
    font_bytes = _single_glyph_font_bytes(BOX_GLYPH)
    font_size = 40
    baseline, metrics = _single_line_baseline(font_bytes, font_size, box_h=100)
    safe_area_mask = np.full((100, 300), 255, dtype=np.uint8)
    # Close the safe area inside the descent strip, below every glyph's ink
    safe_area_mask[math.ceil(baseline + metrics.fDescent / 2) :, :] = 0

    layout = _real_font_layout(font_bytes, "AAA", font_size, safe_area_mask)

    assert layout["font_size"] == font_size


def test_layout_allows_empty_glyph_corner_inside_padding():
    font_bytes = _single_glyph_font_bytes(TRIANGLE_GLYPH)
    font_size = 40
    baseline, _ = _single_line_baseline(font_bytes, font_size, box_h=100)
    # At 40 px the 600-unit advance is 24 px, centered at x=50, so the glyph's
    # 50-550 unit ink spans x 40-60 and its 700-unit height ends 28 px above the baseline
    ink_left, ink_top = 40, math.floor(baseline - 28)
    safe_area_mask = np.full((100, 100), 255, dtype=np.uint8)
    safe_area_mask[ink_top : ink_top + 6, ink_left : ink_left + 6] = 0

    layout = _real_font_layout(font_bytes, "A", font_size, safe_area_mask)

    assert layout["font_size"] == font_size


def test_layout_rejects_glyph_ink_inside_padding():
    font_bytes = _single_glyph_font_bytes(TRIANGLE_GLYPH)
    font_size = 40
    baseline, _ = _single_line_baseline(font_bytes, font_size, box_h=100)
    safe_area_mask = np.full((100, 100), 255, dtype=np.uint8)
    # The triangle's filled bottom-right corner sits at x 60, on the baseline
    safe_area_mask[math.floor(baseline) - 6 : math.floor(baseline), 54:60] = 0

    with pytest.raises(RenderingError):
        _real_font_layout(font_bytes, "A", font_size, safe_area_mask)


def test_find_font_variants_raises_font_error_on_missing_or_empty_dir(tmp_path):
    from core.text.font_manager import find_font_variants
    from utils.exceptions import FontError

    with pytest.raises(FontError, match="Font directory not found"):
        find_font_variants(str(tmp_path / "does_not_exist"))

    empty = tmp_path / "empty_pack"
    empty.mkdir()
    with pytest.raises(FontError, match="No font files found"):
        find_font_variants(str(empty))


def test_render_text_skia_raises_when_all_chars_stripped_by_font(tmp_path):
    from PIL import Image

    from core.text.text_renderer import render_text_skia

    pack = tmp_path / "latin_only"
    pack.mkdir()
    (pack / "Regular.ttf").write_bytes(_single_glyph_font_bytes(BOX_GLYPH))
    page = Image.new("RGB", (200, 200), "white")

    with pytest.raises(RenderingError, match="unsupported by font"):
        render_text_skia(
            pil_image=page,
            text="こんにちは",
            bbox=(20, 20, 180, 180),
            font_dir=str(pack),
        )


def test_check_fit_propagates_unexpected_shaping_errors(monkeypatch):
    monkeypatch.setattr(
        layout_engine,
        "calculate_styled_line_width",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("harfbuzz crash")),
    )
    with pytest.raises(RuntimeError, match="harfbuzz crash"):
        layout_engine.check_fit(
            font_size=12,
            text="Hello\nworld",
            max_render_width=100,
            max_render_height=100,
            regular_hb_face=hb.Face(b""),
            regular_typeface=skia.Typeface.MakeEmpty(),
            loaded_hb_faces={},
            features_to_enable={},
            line_spacing_mult=1.0,
            hyphenate_before_scaling=False,
            hyphenation_min_word_length=8,
            badness_exponent=3.0,
            hyphenation_language="English",
        )


def test_draw_layout_raises_rendering_error_when_segment_shaping_fails(monkeypatch):
    from core.text import drawing_engine

    font_bytes = _single_glyph_font_bytes(BOX_GLYPH)
    hb_face = hb.Face(font_bytes)
    typeface = _typeface(font_bytes)
    metrics = skia.Font(typeface, 20).getMetrics()
    surface = skia.Surface(100, 100)
    layout_data = {
        "font_size": 20,
        "lines": [
            {
                "text_with_markers": "A",
                "width": 20.0,
                "segments": [("A", "regular")],
            }
        ],
        "metrics": metrics,
        "max_line_width": 20.0,
        "line_height": 20.0,
        "block_height": 20.0,
    }
    monkeypatch.setattr(
        drawing_engine,
        "shape_line",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("shape boom")),
    )
    with pytest.raises(RenderingError, match="shape boom"):
        drawing_engine.draw_layout(
            surface=surface,
            layout_data=layout_data,
            target_center_x=50.0,
            target_center_y=50.0,
            loaded_typefaces={"regular": typeface},
            loaded_hb_faces={"regular": hb_face},
            regular_typeface=typeface,
            regular_hb_face=hb_face,
            features_to_enable={},
            text_color=skia.ColorBLACK,
        )


def _multi_glyph_font_bytes(chars: str) -> bytes:
    """Build a minimal TTF supporting every character in `chars`."""
    unique_chars = list(dict.fromkeys(chars))
    glyph_names = [".notdef"]
    cmap: dict[int, str] = {}
    glyf = {".notdef": TTGlyphPen(None).glyph()}
    hmtx = {".notdef": (600, 0)}

    for idx, ch in enumerate(unique_chars):
        name = f"g{idx}"
        glyph_names.append(name)
        cmap[ord(ch)] = name

        pen = TTGlyphPen(None)
        if ch == ".":
            outline = [(200, 0), (200, 140), (340, 140), (340, 0)]
            advance = 300
        elif ch == "…":
            outline = [(50, 0), (50, 140), (850, 140), (850, 0)]
            advance = 900
        else:
            outline = BOX_GLYPH
            advance = 600
        pen.moveTo(outline[0])
        for point in outline[1:]:
            pen.lineTo(point)
        pen.closePath()
        glyf[name] = pen.glyph()
        hmtx[name] = (advance, 50)

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_names)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupOS2(
        sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200
    )
    fb.setupNameTable({"familyName": "Test Multi", "styleName": "Regular"})
    fb.setupPost()
    buffer = io.BytesIO()
    fb.save(buffer)
    return buffer.getvalue()


def _capture_rendered_layout(monkeypatch, tmp_path, text, bbox, config):
    from PIL import Image

    from core.text import text_renderer

    pack = tmp_path / "test_font"
    pack.mkdir(exist_ok=True)
    charset = (
        text
        + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.…!?啊哈哈おっかぁ하"
    )
    (pack / "Regular.ttf").write_bytes(_multi_glyph_font_bytes(charset))

    captured = {}
    real_draw_layout = text_renderer.draw_layout

    def spy_draw_layout(*args, **kwargs):
        captured["layout"] = args[1] if len(args) > 1 else kwargs["layout_data"]
        return real_draw_layout(*args, **kwargs)

    monkeypatch.setattr(text_renderer, "draw_layout", spy_draw_layout)
    page = Image.new("RGB", (max(300, bbox[2] + 20), max(300, bbox[3] + 20)), "white")
    text_renderer.render_text_skia(
        pil_image=page,
        text=text,
        bbox=bbox,
        font_dir=str(pack),
        config=config,
    )
    return captured["layout"]


def test_iter_vertical_units_expands_ellipses_but_groups_exclamation_pairs():
    assert [u for u, _ in layout_engine._iter_vertical_units("...")] == [".", ".", "."]
    assert [u for u, _ in layout_engine._iter_vertical_units("......")] == ["."] * 6
    assert [u for u, _ in layout_engine._iter_vertical_units("……")] == ["."] * 6
    assert [u for u, _ in layout_engine._iter_vertical_units("おっかぁ……")] == [
        "お",
        "っ",
        "か",
        "ぁ",
        ".",
        ".",
        ".",
        ".",
        ".",
        ".",
    ]
    assert [u for u, _ in layout_engine._iter_vertical_units("!?")] == ["!?"]
    assert [u for u, _ in layout_engine._iter_vertical_units("やー!!")] == [
        "や",
        "ー",
        "!!",
    ]
    assert [u for u, _ in layout_engine._iter_vertical_units("Ahaha.")] == [
        "A",
        "h",
        "a",
        "h",
        "a",
        ".",
    ]


@pytest.mark.parametrize("text", ["Ahaha.", "...Ah?", "Hmm..."])
def test_auto_vertical_keeps_english_dialogue_horizontal_in_tall_bubble(
    monkeypatch, tmp_path, text
):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=False,
        supersampling_factor=1,
    )
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, text, bbox=(10, 10, 90, 190), config=cfg
    )
    assert layout["orientation"] == "horizontal"


@pytest.mark.parametrize("text,expected_dots", [("...", 3), ("......", 6), ("……", 6)])
def test_auto_vertical_stacks_pure_ellipsis_vertically_in_tall_bubble(
    monkeypatch, tmp_path, text, expected_dots
):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=False,
        supersampling_factor=1,
    )
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, text, bbox=(10, 10, 62, 160), config=cfg
    )
    assert layout["orientation"] == "vertical"
    assert [line["text_with_markers"] for line in layout["lines"]] == [
        "."
    ] * expected_dots

    cfg_off = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=False,
        is_outside_text=False,
        supersampling_factor=1,
    )
    layout_off = _capture_rendered_layout(
        monkeypatch, tmp_path, text, bbox=(10, 10, 62, 160), config=cfg_off
    )
    assert layout_off["orientation"] == "horizontal"


@pytest.mark.parametrize(
    "text,expected_units",
    [
        ("啊哈哈", ["啊", "哈", "哈"]),
        ("おっかぁ……", ["お", "っ", "か", "ぁ", ".", ".", ".", ".", ".", "."]),
        ("하하하", ["하", "하", "하"]),
    ],
)
def test_auto_vertical_stacks_cjk_dialogue_in_tall_bubble(
    monkeypatch, tmp_path, text, expected_units
):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=False,
        supersampling_factor=1,
    )
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, text, bbox=(10, 10, 82, 210), config=cfg
    )
    assert layout["orientation"] == "vertical"
    assert [line["text_with_markers"] for line in layout["lines"]] == expected_units


def test_auto_vertical_stacks_cjk_even_when_horizontal_wraps_two_lines(
    monkeypatch, tmp_path
):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=False,
        supersampling_factor=1,
    )
    # 80x160 bubble where 3 CJK chars wrap 2+1 horizontally (high horizontal fill),
    # yet single-column vertical fits cleanly at the same max font size.
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, "啊哈哈", bbox=(10, 10, 90, 170), config=cfg
    )
    assert layout["orientation"] == "vertical"
    assert [line["text_with_markers"] for line in layout["lines"]] == ["啊", "哈", "哈"]


def test_auto_vertical_falls_back_to_vertical_for_english_when_horizontal_fails(
    monkeypatch, tmp_path
):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=14,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=False,
        supersampling_factor=1,
    )
    # Width 28px (padded ~23px) cannot fit 5 glyphs of "AAAH!" horizontally at 14px (~42px wide)
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, "AAAH!", bbox=(10, 10, 38, 190), config=cfg
    )
    assert layout["orientation"] == "vertical"

    cfg_off = RenderingConfig(
        min_font_size=14,
        max_font_size=32,
        auto_vertical_text=False,
        is_outside_text=False,
        supersampling_factor=1,
    )
    with pytest.raises(RenderingError):
        _capture_rendered_layout(
            monkeypatch, tmp_path, "AAAH!", bbox=(10, 10, 38, 190), config=cfg_off
        )


def test_auto_vertical_keeps_eager_vertical_for_osb_latin_sfx(monkeypatch, tmp_path):
    from core.config import RenderingConfig

    cfg = RenderingConfig(
        min_font_size=8,
        max_font_size=32,
        auto_vertical_text=True,
        is_outside_text=True,
        supersampling_factor=1,
    )
    layout = _capture_rendered_layout(
        monkeypatch, tmp_path, "STARE", bbox=(10, 10, 76, 210), config=cfg
    )
    assert layout["orientation"] == "vertical"
