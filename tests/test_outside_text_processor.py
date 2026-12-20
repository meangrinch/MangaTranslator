import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from core.outside_text_processor import (
    _border_color,
    _border_pixels,
    _detect_osb_text_color,
    _is_color_page,
    _is_page_number,
)


@pytest.mark.parametrize("text", ["１２", "Ｐａｇｅ２０", "ｐ．２０", "－３５－", "20"])
def test_page_numbers_are_recognized_in_full_width_ocr_output(text):
    assert _is_page_number(text)


@pytest.mark.parametrize("text", ["ノア", "これで３日は食えるな！", ""])
def test_ordinary_text_is_not_a_page_number(text):
    assert not _is_page_number(text)


def test_drop_false_positive_osb_regions_filters_art_symbols_and_margin_page_numbers(
    monkeypatch,
):
    import core.outside_text_processor as otp
    from core.image.ocr_detection import HayaiOcrScore
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK, CLASS_SFX_TEXT

    page = Image.new("RGB", (1000, 1000), "white")
    detections = [
        ([100, 200, 300, 350], 0.85, CLASS_SFX_TEXT),  # real SFX -> keep
        ([100, 400, 200, 500], 0.75, CLASS_SFX_TEXT),  # art hallucination -> drop
        ([100, 550, 180, 620], 0.50, CLASS_SFX_TEXT),  # symbol-only ('〜') -> drop
        ([200, 550, 260, 620], 0.70, CLASS_SFX_TEXT),  # '!?' punctuation SFX -> keep
        ([880, 940, 930, 980], 0.80, CLASS_SFX_TEXT),  # margin page number -> drop
        ([450, 450, 520, 510], 0.80, CLASS_NARRATION_BLOCK),  # in-panel '20' -> keep
        (
            [50, 50, 400, 150],
            0.20,
            CLASS_NARRATION_BLOCK,
        ),  # noisy start, low mean_ent -> keep
        ([600, 600, 700, 700], 0.60, CLASS_SFX_TEXT),  # OCR error (None) -> fail open
    ]
    fake_scores = [
        HayaiOcrScore("ビクッ", 0.0002, 1.5),
        HayaiOcrScore("お", 0.0015, 6.4),  # score=0.0096 >= 0.0032, ent >= 3.0
        HayaiOcrScore("〜", 0.0001, 1.0),  # symbol-only
        HayaiOcrScore("!?", 0.0001, 0.8),  # standalone !/? preserved
        HayaiOcrScore("20", 0.0002, 0.5),  # small margin page number
        HayaiOcrScore("20", 0.0002, 0.5),  # centered in-panel number preserved
        HayaiOcrScore("xx 新井英樹", 0.0019, 2.85),  # score=0.0054 but mean_ent < 3.0
        None,
    ]
    monkeypatch.setattr(
        otp, "score_crops_with_hayai_ocr", lambda crops, verbose=False: fake_scores
    )

    kept = otp._drop_false_positive_osb_regions(page, detections, 1000, 1000, False)

    assert [d[0] for d in kept] == [
        [100, 200, 300, 350],
        [200, 550, 260, 620],
        [450, 450, 520, 510],
        [50, 50, 400, 150],
        [600, 600, 700, 700],
    ]


def _draw_text(page, text, xy, size, fill, stroke=0, stroke_fill=None, margin=6):
    """Draw `text` on `page` and return a detector-like box around it."""
    font = ImageFont.load_default(size=size)
    draw = ImageDraw.Draw(page)
    draw.text(
        xy, text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill
    )
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font, stroke_width=stroke)
    return (x0 - margin, y0 - margin, x1 + margin, y1 + margin)


def _colorful_art():
    rng = np.random.default_rng(0)
    page = Image.new("RGB", (400, 300), "black")
    draw = ImageDraw.Draw(page)
    for _ in range(160):
        x, y = int(rng.integers(0, 400)), int(rng.integers(0, 300))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        w, h = int(rng.integers(10, 60)), int(rng.integers(10, 60))
        draw.rectangle((x, y, x + w, y + h), fill=color)
    for _ in range(400):
        x, y = int(rng.integers(0, 400)), int(rng.integers(0, 300))
        r = int(rng.integers(2, 5))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(10, 10, 10))
    return page


def _hollow_thin_outline():
    page = Image.new("RGB", (400, 300), "white")
    box = _draw_text(page, "WHAM", (40, 100), 90, "white", 2, (80, 80, 80))
    return page.filter(ImageFilter.GaussianBlur(0.6)), box


def _soft_gray_digits():
    page = Image.new("RGB", (400, 300), "white")
    box = _draw_text(page, "272", (140, 110), 60, (55, 55, 55))
    return page.filter(ImageFilter.GaussianBlur(0.6)), box


def _framed_caption():
    page = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(page).rectangle((60, 100, 340, 200), outline="black", width=3)
    _draw_text(page, "LATER", (100, 120), 50, "black")
    return page, (55, 95, 346, 206)


def _black_with_white_outline_on_tone():
    page = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(page)
    for y in range(0, 300, 5):
        for x in range(0, 400, 5):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(30, 30, 30))
    return page, _draw_text(page, "ZAP", (80, 100), 100, "black", 5, "white")


def _white_outlined_on_color_art():
    page = _colorful_art()
    return page, _draw_text(page, "FLY", (90, 90), 110, "white", 3, "black")


def _black_on_yellow_banner():
    page = Image.new("RGB", (400, 300), (255, 230, 0))
    return page, _draw_text(page, "PUNCH", (60, 110), 70, "black")


def _text_color(page, box):
    """Detected text color, with the background sampled the way the pipeline does."""
    bg, _ = _border_color(_border_pixels(page, box, *page.size))
    return _detect_osb_text_color(
        page, box, np.array(bg, dtype=np.uint8), bg, _is_color_page(page)
    )


@pytest.mark.parametrize(
    ("make_page", "is_color", "expected"),
    [
        # Thin outlines fail the glyph border test, so the fill must be found directly
        (_hollow_thin_outline, False, (255, 255, 255)),
        # Soft gray strokes leave the page around them looking like an outlined white glyph
        (_soft_gray_digits, False, (0, 0, 0)),
        # The frame's interior holds the text, so it is a container, not a white glyph
        (_framed_caption, False, (0, 0, 0)),
        # A white outline around black letters is not white text
        (_black_with_white_outline_on_tone, False, (0, 0, 0)),
        # Dark specks in colored art outnumber the letters
        (_white_outlined_on_color_art, True, (255, 255, 255)),
        # Yellow clears the gray cutoff but is not white text
        (_black_on_yellow_banner, True, (0, 0, 0)),
    ],
)
def test_osb_text_color(make_page, is_color, expected):
    page, box = make_page()
    assert _is_color_page(page) is is_color
    assert _text_color(page, box) == expected


def test_page_with_a_small_colored_stamp_is_not_a_color_page():
    page = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(page).rectangle((10, 10, 40, 40), fill=(220, 20, 20))
    assert not _is_color_page(page)


def _letter_prob(page, text, xy, size, stroke, grow=0):
    """A text-model map covering whole letters, outlines included, like SAM-TS-L's."""
    letters = Image.new("L", page.size, 0)
    ImageDraw.Draw(letters).text(
        xy,
        text,
        font=ImageFont.load_default(size=size),
        fill=255,
        stroke_width=stroke,
        stroke_fill=255,
    )
    prob = np.asarray(letters, np.float32) / 255
    if grow:
        prob = cv2.dilate(prob, np.ones((2 * grow + 1,) * 2, np.uint8))
    return prob


def _colored_text_color(page, box, prob):
    bg, _ = _border_color(_border_pixels(page, box, *page.size))
    return _detect_osb_text_color(
        page, box, np.array(bg, dtype=np.uint8), bg, True, glyph_prob=prob
    )


def test_colored_letters_on_a_color_page_keep_their_hue():
    blue = (60, 140, 230)
    page = _colorful_art()
    box = _draw_text(page, "ZAP", (80, 90), 110, blue, 2, "black")

    color = _colored_text_color(page, box, _letter_prob(page, "ZAP", (80, 90), 110, 2))

    assert np.abs(np.subtract(color, blue)).max() <= 10


def test_multicolor_and_gradient_text_picks_dominant_hue_instead_of_muddy_blend():
    # Case A: tri-color/gradient logo like opm pg1 (yellow dominant, green & red mixed in)
    yellow = (240, 225, 16)
    green = (31, 104, 23)
    red = (220, 40, 22)
    page = Image.new("RGB", (400, 300), (20, 20, 20))
    arr = np.asarray(page).copy()
    prob = np.zeros((300, 400), dtype=np.float32)
    # Draw three solid rectangular strokes (45% yellow, 35% green, 20% red)
    arr[80:160, 40:175] = yellow  # 80 * 135 = 10,800 px (45%)
    arr[80:160, 185:290] = green  # 80 * 105 = 8,400 px (35%)
    arr[80:160, 300:360] = red  # 80 * 60 = 4,800 px (20%)
    prob[80:160, 40:175] = 1.0
    prob[80:160, 185:290] = 1.0
    prob[80:160, 300:360] = 1.0
    page = Image.fromarray(arr)
    box = (30, 70, 370, 170)

    color = _colored_text_color(page, box, prob)
    assert np.abs(np.subtract(color, yellow)).max() <= 15

    # Case B: red hue split across OpenCV's 0/179 wrap-around boundary + minority yellow
    red_hi = (220, 10, 25)  # H ≈ 178
    red_lo = (220, 20, 10)  # H ≈ 2
    yellow_minor = (245, 240, 20)
    page_wrap = Image.new("RGB", (400, 300), (20, 20, 20))
    arr_w = np.asarray(page_wrap).copy()
    prob_w = np.zeros((300, 400), dtype=np.float32)
    arr_w[80:160, 40:115] = red_hi  # 6,000 px (30%)
    arr_w[80:160, 125:200] = red_lo  # 6,000 px (30%)
    arr_w[80:160, 210:310] = yellow_minor  # 8,000 px (40%)
    prob_w[80:160, 40:115] = 1.0
    prob_w[80:160, 125:200] = 1.0
    prob_w[80:160, 210:310] = 1.0
    page_wrap = Image.fromarray(arr_w)
    box_w = (30, 70, 320, 170)

    wrap_color = _colored_text_color(page_wrap, box_w, prob_w)
    assert wrap_color[0] >= 200 and wrap_color[1] <= 25


def test_saturated_paper_inside_the_text_map_does_not_tint_black_letters():
    page, box = _black_on_yellow_banner()
    # Text maps of thin strokes spill onto the paper around them
    prob = _letter_prob(page, "PUNCH", (60, 110), 70, 0, grow=2)

    assert _colored_text_color(page, box, prob) == (0, 0, 0)


@pytest.mark.parametrize("use_prob", [False, True])
def test_framed_narration_boxes_on_color_pages_ignore_box_interiors(use_prob):
    # White text (including holed letters like B/O/8) inside a black box on a color page
    dark_page = _colorful_art()
    draw = ImageDraw.Draw(dark_page)
    draw.rectangle((40, 80, 360, 220), fill=(0, 0, 0), outline=(255, 255, 255), width=3)
    _draw_text(dark_page, "BOB88", (65, 115), 60, (255, 255, 255))
    dark_box = (36, 76, 364, 224)
    dark_prob = _letter_prob(dark_page, "BOB88", (65, 115), 60, 0) if use_prob else None
    assert _colored_text_color(dark_page, dark_box, dark_prob) == (255, 255, 255)

    # Black text inside a double-bordered white box on a color page
    light_page = _colorful_art()
    draw = ImageDraw.Draw(light_page)
    draw.rectangle((40, 80, 360, 220), fill=(255, 255, 255), outline=(0, 0, 0), width=3)
    draw.rectangle((48, 88, 352, 212), outline=(0, 0, 0), width=2)
    _draw_text(light_page, "LATER", (95, 120), 55, (0, 0, 0))
    light_box = (36, 76, 364, 224)
    light_prob = (
        _letter_prob(light_page, "LATER", (95, 120), 55, 0) if use_prob else None
    )
    assert _colored_text_color(light_page, light_box, light_prob) == (0, 0, 0)


@pytest.mark.parametrize("with_corner_sfx", [False, True])
def test_white_text_on_blue_system_window_is_not_colored_blue(with_corner_sfx):
    page = Image.new("RGB", (400, 300), (255, 255, 255))
    ImageDraw.Draw(page).rectangle(
        (40, 60, 360, 240), fill=(45, 150, 240), outline=(30, 110, 210), width=4
    )
    _draw_text(page, "ALARM", (130, 125), 40, (255, 255, 255))
    prob = _letter_prob(page, "ALARM", (130, 125), 40, 0)
    if with_corner_sfx:
        # Adjacent blue SFX overlapping the narration box corner should not hijack hue
        _draw_text(page, "DING", (25, 35), 55, (50, 105, 210))
        prob = np.maximum(prob, _letter_prob(page, "DING", (25, 35), 55, 0))
    box = (36, 56, 364, 244)

    assert _colored_text_color(page, box, prob) == (255, 255, 255)


def test_mid_gray_and_off_white_unoutlined_text_on_color_pages():
    page = _colorful_art()
    ImageDraw.Draw(page).rectangle((40, 80, 360, 220), fill=(255, 255, 255))
    _draw_text(page, "TITLE", (75, 115), 65, (80, 80, 80))
    box = (55, 95, 345, 205)
    prob = _letter_prob(page, "TITLE", (75, 115), 65, 0)
    assert _colored_text_color(page, box, prob) == (0, 0, 0)

    dark_page = _colorful_art()
    ImageDraw.Draw(dark_page).rectangle((40, 80, 360, 220), fill=(5, 5, 5))
    _draw_text(dark_page, "WAKE", (85, 120), 50, (205, 195, 195))
    prob_light = _letter_prob(dark_page, "WAKE", (85, 120), 50, 0)
    assert _colored_text_color(dark_page, box, prob_light) == (255, 255, 255)


def test_black_text_with_thick_white_outline_on_color_art_stays_black():
    page = _colorful_art()
    box = _draw_text(
        page, "ROAR", (45, 95), 95, (10, 10, 10), stroke=7, stroke_fill="white"
    )
    prob = _letter_prob(page, "ROAR", (45, 95), 95, stroke=0)

    assert _colored_text_color(page, box, prob) == (0, 0, 0)
    assert _colored_text_color(page, box, None) == (0, 0, 0)


def test_bw_glyph_map_ignores_speedlines_and_keeps_thick_outlined_hollow_sfx():
    # Solid black SFX over dense black-and-white action lines
    page = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(page)
    for x in range(0, 400, 14):
        draw.line((x, 0, x + 30, 300), fill=(0, 0, 0), width=4)
    box = _draw_text(page, "BAM", (70, 90), 110, (0, 0, 0))
    prob = _letter_prob(page, "BAM", (70, 90), 110, 0)
    bg, _ = _border_color(_border_pixels(page, box, *page.size))
    assert _detect_osb_text_color(
        page, box, np.array(bg, dtype=np.uint8), bg, False, prob
    ) == (0, 0, 0)

    # Hollow white SFX whose dark outline is nearly as thick as the white interior
    hollow = Image.new("RGB", (400, 300), "white")
    hbox = _draw_text(
        hollow, "POOF", (45, 100), 95, (255, 255, 255), stroke=4, stroke_fill=(0, 0, 0)
    )
    hprob = _letter_prob(hollow, "POOF", (45, 100), 95, stroke=4)
    hbg, _ = _border_color(_border_pixels(hollow, hbox, *hollow.size))
    assert _detect_osb_text_color(
        hollow, hbox, np.array(hbg, dtype=np.uint8), hbg, False, hprob
    ) == (255, 255, 255)


def test_create_osb_inpainter_propagates_init_failure_and_rejects_unknown_method(
    monkeypatch,
):
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.outside_text.inpainting_method = "lama_manga"
    monkeypatch.setattr(
        otp,
        "make_flux_inpainter",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("weights missing")),
    )
    with pytest.raises(RuntimeError, match="weights missing"):
        otp._create_osb_inpainter(config, verbose=False)

    config.outside_text.inpainting_method = "not_a_method"
    with pytest.raises(ValueError, match="Unknown OSB inpainting method"):
        otp._create_osb_inpainter(config, verbose=False)


def test_prepare_outside_text_work_propagates_errors_and_cancellation(monkeypatch):
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from utils.exceptions import CancellationError

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.outside_text.enabled = True
    page = Image.new("RGB", (64, 64), "white")

    monkeypatch.setattr(
        otp,
        "OutsideTextDetector",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("detector boom")),
    )
    with pytest.raises(RuntimeError, match="detector boom"):
        otp.prepare_outside_text_work(page, config, "page.png", "PNG")

    monkeypatch.setattr(
        otp,
        "OutsideTextDetector",
        lambda *a, **k: (_ for _ in ()).throw(CancellationError("cancelled")),
    )
    with pytest.raises(CancellationError):
        otp.prepare_outside_text_work(page, config, "page.png", "PNG")


def test_build_outside_text_data_raises_on_encode_failure(monkeypatch):
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from core.ml.rfdetr_layout import CLASS_SFX_TEXT
    from utils.exceptions import ImageProcessingError

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.translation.resize_method = "none"
    page = Image.new("RGB", (64, 64), "white")
    monkeypatch.setattr(cv2, "imencode", lambda *a, **k: (False, None))

    with pytest.raises(ImageProcessingError, match="Failed to encode outside text"):
        otp._build_outside_text_data(
            pil_image=page,
            outside_text_results=[([10, 10, 40, 40], 0.9, CLASS_SFX_TEXT)],
            raw_outside_text_results=[([10, 10, 40, 40], 0.9, CLASS_SFX_TEXT)],
            original_text_colors={},
            extracted_text_colors={},
            none_skipped_clip_bboxes=set(),
            mime_type="image/png",
            cv2_ext=".png",
            config=config,
            verbose=False,
            glyph_map=None,
        )


def test_outside_text_data_preserves_narration_and_sfx_osb_type():
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK, CLASS_SFX_TEXT

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.translation.resize_method = "none"
    config.outside_text.follow_tilt = False
    config.outside_text.render_expansion_narrow_multiplier = 1.5
    page = Image.new("RGB", (200, 200), "white")

    raw = [
        ([10, 10, 50, 90], 0.9, CLASS_NARRATION_BLOCK),
        ([100, 10, 150, 50], 0.8, CLASS_SFX_TEXT),
    ]
    kept = otp._drop_small_osb_regions(raw, 0.01, 200, 200, verbose=False)
    expanded = otp._expand_osb_bboxes(kept, config, 200, 200, None, None, verbose=False)
    items = otp._build_outside_text_data(
        pil_image=page,
        outside_text_results=expanded,
        raw_outside_text_results=kept,
        original_text_colors={},
        extracted_text_colors={},
        none_skipped_clip_bboxes=set(),
        mime_type="image/png",
        cv2_ext=".png",
        config=config,
        verbose=False,
        glyph_map=None,
    )

    assert [item["osb_type"] for item in items] == ["narration", "sfx"]


def test_detect_osb_outline_color_finds_colored_outline_and_rejects_aa_and_noise():
    from core.outside_text_processor import _detect_osb_outline_color

    # 1. White-filled SFX with dark-red outline on neutral background -> dark red outline
    page = Image.new("RGB", (400, 250), (112, 112, 109))
    dark_red = (100, 10, 15)
    box = _draw_text(
        page, "BANG", (40, 70), 110, (240, 235, 235), stroke=5, stroke_fill=dark_red
    )
    prob = _letter_prob(page, "BANG", (40, 70), 110, stroke=5)
    outline = _detect_osb_outline_color(page, box, (255, 255, 255), True, prob)
    assert outline is not None
    assert np.abs(np.subtract(outline, dark_red)).max() <= 15

    # 2. Unoutlined white text on a solid blue system box -> None (AA blend rejected)
    sys_page = Image.new("RGB", (400, 250), (255, 255, 255))
    ImageDraw.Draw(sys_page).rectangle((30, 40, 370, 210), fill=(35, 145, 240))
    _draw_text(sys_page, "ALARM", (95, 95), 55, (255, 255, 255))
    sys_prob = _letter_prob(sys_page, "ALARM", (95, 95), 55, stroke=0, grow=2)
    assert (
        _detect_osb_outline_color(
            sys_page, (30, 40, 370, 210), (255, 255, 255), True, sys_prob
        )
        is None
    )

    # 3. White text with black outline on color art -> None (achromatic outline)
    bw_page = _colorful_art()
    bw_box = _draw_text(bw_page, "FLY", (90, 90), 110, "white", 4, "black")
    bw_prob = _letter_prob(bw_page, "FLY", (90, 90), 110, stroke=4)
    assert (
        _detect_osb_outline_color(bw_page, bw_box, (255, 255, 255), True, bw_prob)
        is None
    )


def test_detect_osb_outline_color_detects_monochrome_outlines_on_colored_text():
    from core.outside_text_processor import _detect_osb_outline_color

    # 1. Black-outlined vivid red (lum=71.8 < 80) on light bg: both full & fill-only masks
    red = (216, 8, 22)
    red_page = Image.new("RGB", (400, 250), (240, 240, 240))
    red_box = _draw_text(
        red_page, "BOOM", (40, 70), 100, red, stroke=4, stroke_fill="black"
    )
    red_prob_full = _letter_prob(red_page, "BOOM", (40, 70), 100, stroke=4)
    red_prob_fill = _letter_prob(red_page, "BOOM", (40, 70), 100, stroke=0)
    assert _detect_osb_outline_color(red_page, red_box, red, True, red_prob_full) == (
        0,
        0,
        0,
    )
    assert _detect_osb_outline_color(red_page, red_box, red, True, red_prob_fill) == (
        0,
        0,
        0,
    )

    # 2. Black-outlined colored text on dark bg (prob covers outline)
    dark_page = Image.new("RGB", (400, 250), (20, 20, 20))
    yellow = (206, 204, 15)
    dark_box = _draw_text(
        dark_page, "POW", (50, 70), 100, yellow, stroke=4, stroke_fill="black"
    )
    dark_prob = _letter_prob(dark_page, "POW", (50, 70), 100, stroke=4)
    assert _detect_osb_outline_color(dark_page, dark_box, yellow, True, dark_prob) == (
        0,
        0,
        0,
    )

    # 3. White-outlined dark-purple text on dark bg
    purple = (56, 19, 155)
    wp_page = Image.new("RGB", (400, 250), (40, 40, 40))
    wp_box = _draw_text(
        wp_page, "CRACK", (30, 75), 90, purple, stroke=4, stroke_fill="white"
    )
    wp_prob = _letter_prob(wp_page, "CRACK", (30, 75), 90, stroke=4)
    assert _detect_osb_outline_color(wp_page, wp_box, purple, True, wp_prob) == (
        255,
        255,
        255,
    )

    # 4. Unoutlined colored text on solid white bg -> None
    white_bg = Image.new("RGB", (400, 250), (255, 255, 255))
    lavender = (142, 109, 233)
    w_box = _draw_text(white_bg, "TITLE", (50, 75), 90, lavender)
    w_prob = _letter_prob(white_bg, "TITLE", (50, 75), 90, stroke=0)
    assert _detect_osb_outline_color(white_bg, w_box, lavender, True, w_prob) is None

    # 5. Unoutlined colored text on solid black bg -> None
    black_bg = Image.new("RGB", (400, 250), (10, 10, 10))
    b_box = _draw_text(black_bg, "BOOM", (40, 70), 100, red)
    b_prob = _letter_prob(black_bg, "BOOM", (40, 70), 100, stroke=0)
    assert _detect_osb_outline_color(black_bg, b_box, red, True, b_prob) is None


def test_expand_osb_bboxes_clamps_to_innermost_inset_panel():
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from core.ml.rfdetr_layout import CLASS_SFX_TEXT

    outer_panel = (50, 597, 798, 1122)
    inset_panel = (606, 588, 758, 1039)
    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.outside_text.render_expansion_narrow_multiplier = 2.0
    config.outside_text.render_expansion_tiny_multiplier = 2.0
    config.outside_text.render_expansion_aspect_ratio_threshold = 0.4
    config.outside_text.render_expansion_area_ratio_threshold = 0.01

    expanded = otp._expand_osb_bboxes(
        [([615, 600, 645, 700], 0.8, CLASS_SFX_TEXT)],
        config,
        800,
        1150,
        bubble_data=None,
        panels=[outer_panel, inset_panel],
        verbose=False,
    )

    assert expanded[0][0][0] >= inset_panel[0] + otp.OSB_EXPANSION_PIXEL_BUFFER


def test_outside_text_tilt_excludes_overlapping_bubble_dialogue():
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from core.ml.rfdetr_layout import CLASS_SFX_TEXT

    class _GlyphMapStub:
        def __init__(self, prob):
            self._prob = prob

        def get(self):
            return self._prob

    page = Image.new("RGB", (800, 600), "white")
    prob = np.zeros((600, 800), dtype=np.float32)
    # 4 large diagonal SFX blocks sloping down-and-right across the crop
    for x0, y0, x1, y1 in [
        (30, 40, 160, 170),
        (180, 180, 320, 320),
        (340, 310, 480, 460),
        (500, 440, 680, 570),
    ]:
        prob[y0:y1, x0:x1] = 1.0

    # Overlapping speech bubble in top-right filled with small dialogue characters
    bubble_mask = np.zeros((600, 800), dtype=bool)
    bubble_mask[30:360, 520:780] = True
    for col in range(5):
        for row in range(6):
            bx = 540 + col * 46
            by = 45 + row * 50
            prob[by : by + 26, bx : bx + 22] = 1.0

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.outside_text.follow_tilt = True
    box = [([0, 0, 800, 600], 0.85, CLASS_SFX_TEXT)]

    without_mask = otp._build_outside_text_data(
        pil_image=page,
        outside_text_results=box,
        raw_outside_text_results=box,
        original_text_colors={},
        extracted_text_colors={},
        none_skipped_clip_bboxes=set(),
        mime_type="image/png",
        cv2_ext=".png",
        config=config,
        verbose=False,
        glyph_map=_GlyphMapStub(prob),
    )
    with_mask = otp._build_outside_text_data(
        pil_image=page,
        outside_text_results=box,
        raw_outside_text_results=box,
        original_text_colors={},
        extracted_text_colors={},
        none_skipped_clip_bboxes=set(),
        mime_type="image/png",
        cv2_ext=".png",
        config=config,
        verbose=False,
        glyph_map=_GlyphMapStub(prob),
        bubble_mask=bubble_mask,
    )

    assert without_mask[0]["tilt_deg"] < 25.0
    assert with_mask[0]["tilt_deg"] > 30.0
    assert with_mask[0]["tilt_conf"] >= 0.8


def test_finish_outside_text_work_records_expanded_restore_mask_excluding_bubbles(
    monkeypatch,
):
    import torch

    import core.outside_text_processor as otp
    from core.config import MangaTranslatorConfig
    from core.image.page_glyph_map import PageGlyphMap
    from core.ml.rfdetr_layout import CLASS_SFX_TEXT
    from core.pipeline import _paste_original_crop

    # Non-solid background so finish_outside_text_work uses lama_manga instead of CV2 fill
    bg = np.zeros((120, 120, 3), dtype=np.uint8)
    bg[..., 0] = np.arange(120, dtype=np.uint8)[None, :] * 2
    bg[..., 1] = np.arange(120, dtype=np.uint8)[:, None] * 2
    bg[..., 2] = 160
    page = Image.fromarray(bg, mode="RGB")
    prob = np.zeros((120, 120), dtype=np.float32)
    # Glyph inside the box (20, 30, 80, 70) touching the left edge so spillover reaches x<20
    prob[40:60, 20:55] = 1.0
    # Neighboring bubble covering (70, 25, 110, 75)
    bubble_mask = np.zeros((120, 120), dtype=bool)
    bubble_mask[25:75, 70:110] = True

    class _FakeInpainter:
        def inpaint_mask(self, image, mask, **kwargs):
            out = np.asarray(image).copy()
            out[np.asarray(mask, dtype=bool)] = (0, 255, 0)
            return Image.fromarray(out)

    monkeypatch.setattr(otp, "_create_osb_inpainter", lambda *a, **k: _FakeInpainter())

    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.outside_text.inpainting_method = "lama_manga"
    config.cleaning.text_segmentation = True
    raw_box = ([20, 30, 80, 70], 0.8, CLASS_SFX_TEXT)
    group = {
        "combined_mask": np.pad(
            np.ones((40, 60), dtype=bool), ((30, 50), (20, 40)), constant_values=False
        ),
        "mask_indices": [0],
        "original_bbox": {"x": 20, "y": 30, "width": 60, "height": 40},
    }
    work = otp.OutsideTextWork(
        pil_image=page,
        config=config,
        image_path="cover.png",
        image_format="PNG",
        verbose=False,
        outside_text_results=[raw_box],
        raw_outside_text_results=[raw_box],
        original_text_colors={(20, 30, 80, 70): False},
        total_bubble_mask=bubble_mask,
        outside_detector=None,
        mask_groups=[group],
        img_w=120,
        img_h=120,
        mime_type="image/png",
        cv2_ext=".png",
        outside_text_data=[
            {
                "bbox": (20, 30, 80, 70),
                "original_bbox": (20, 30, 80, 70),
                "original_crop_pil": page.crop((20, 30, 80, 70)),
            }
        ],
        is_color_page=True,
        glyph_map=PageGlyphMap(page, prob=prob),
    )

    inpainted, data = otp.finish_outside_text_work(work)
    item = data[0]
    assert "original_crop_bbox" in item
    assert "original_crop_mask" in item
    assert item["original_crop_bbox"][0] < 20  # covers left spillover halo

    # Simulate rendered bubble pixel inside bubble_mask
    rendered = inpainted.copy()
    rendered.putpixel((75, 50), (255, 0, 255))
    restored = _paste_original_crop(rendered, item)

    assert restored.getpixel((19, 50)) == page.getpixel(
        (19, 50)
    )  # spillover halo restored
    assert restored.getpixel((75, 50)) == (255, 0, 255)  # bubble untouched
