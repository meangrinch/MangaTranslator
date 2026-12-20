from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import core.image.ocr_detection as ocr
from core.caching import UnifiedCache
from core.image.ocr_detection import OutsideTextDetector, _normalize_hayai_ocr_text
from core.ml.model_manager import ModelType
from core.ml.rfdetr_layout import (
    CLASS_FRAME,
    CLASS_NARRATION_BLOCK,
    CLASS_SFX_TEXT,
    CLASS_SPEECH_BUBBLE,
    RFDETRComicLayoutDetector,
)


def _detector() -> OutsideTextDetector:
    # The filter is pure box math; skip loading the model manager and cache
    return object.__new__(OutsideTextDetector)


def _result(box):
    return (np.array(box, dtype=np.float32), 0.9)


def test_text_free_box_inside_bubble_still_drops_the_bubbles_own_text():
    # female_knight_raw_6: the あったかい bubble's box swallows the えへへ… SFX
    bubble = [88, 190, 205, 415]
    sfx_text_free = [82, 332, 123, 418]
    bubble_text = _result([135, 204, 169, 364])
    sfx_text = _result([88, 329, 118, 415])

    kept = _detector().drop_in_bubble_detections(
        [bubble_text, sfx_text], [np.array(bubble)], [np.array(sfx_text_free)]
    )

    assert [r[0].tolist() for r in kept] == [sfx_text[0].tolist()]


def test_text_in_a_bubble_shaped_text_free_region_is_kept():
    # The bubble model mistook a caption for a bubble; its text is outside text
    caption = [400, 100, 520, 220]
    caption_text = _result([420, 120, 500, 200])

    kept = _detector().drop_in_bubble_detections(
        [caption_text], [np.array(caption)], [np.array([402, 98, 518, 222])]
    )

    assert len(kept) == 1


def test_text_in_a_plain_bubble_is_dropped():
    kept = _detector().drop_in_bubble_detections(
        [_result([120, 120, 180, 200])], [np.array([100, 100, 200, 220])], []
    )

    assert kept == []


class _FakeLayoutCropModel:
    """Finds fixed page-space (box, conf, cls_id) detections translated into each crop."""

    def __init__(self, page_detections):
        self.page_detections = page_detections  # (box, conf, cls_id) triples
        self.calls = []
        self.crops = []

    def predict(self, crop, threshold=0.45):
        h, w = (
            crop.shape[:2]
            if isinstance(crop, np.ndarray)
            else (crop.height, crop.width)
        )
        ox, oy = getattr(crop, "origin", (0, 0))
        self.calls.append((h, w, threshold))
        self.crops.append((ox, oy, ox + w, oy + h))
        if not self.page_detections:
            return RFDETRComicLayoutDetector._from_arrays(
                None, None, None, None, orig_shape=(h, w), min_confidence=threshold
            )
        boxes = np.array(
            [
                [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy]
                for b, _, _ in self.page_detections
            ],
            dtype=np.float32,
        )
        confs = np.array([c for _, c, _ in self.page_detections], dtype=np.float32)
        cls_ids = np.array([cid for _, _, cid in self.page_detections], dtype=np.int64)
        return RFDETRComicLayoutDetector._from_arrays(
            boxes,
            confs,
            cls_ids,
            None,
            orig_shape=(h, w),
            min_confidence=threshold,
        )


class _Page(np.ndarray):
    """Image whose crops remember where they were cut from."""

    def __getitem__(self, key):
        crop = np.asarray(self)[key]
        view = crop.view(_Page)
        view.origin = (key[1].start, key[0].start)
        return view


def _detector_with(model, monkeypatch):
    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: model,
    )
    monkeypatch.setattr(ocr, "get_model_manager", lambda: manager)
    monkeypatch.setattr(ocr, "get_cache", lambda: UnifiedCache())
    return OutsideTextDetector(device=torch.device("cpu"))


def test_text_near_boxes_reruns_rfdetr_on_padded_crops(monkeypatch):
    image = np.zeros((1000, 1000, 3), np.uint8).view(_Page)
    first_region = (400, 400, 500, 440)
    small_edge_region = (970, 970, 990, 990)
    near_first = (390, 395, 480, 450)
    # Include a speech_bubble right on top of the second region — must be ignored
    model = _FakeLayoutCropModel(
        [
            (near_first, 0.6, CLASS_SFX_TEXT),
            ((300, 300, 340, 330), 0.9, CLASS_SFX_TEXT),
            ((965, 965, 995, 995), 0.95, CLASS_SPEECH_BUBBLE),
        ]
    )
    detector = _detector_with(model, monkeypatch)

    found = detector.detect_text_near(
        image, [first_region, small_edge_region], confidence=0.2
    )

    first_crops = [c for c in model.crops if c[0] < first_region[0] and c[2] <= 900]
    second_crops = [c for c in model.crops if c[0] > 900]
    # Larger region gets multiple distinct, growing padded crops strictly enclosing it
    assert len(first_crops) > 1
    assert len(set(first_crops)) == len(first_crops)
    for cx0, cy0, cx1, cy1 in first_crops:
        assert 0 <= cx0 < first_region[0] and 0 <= cy0 < first_region[1]
        assert first_region[2] < cx1 <= 1000 and first_region[3] < cy1 <= 1000
    # Small region near the page corner clamps all pads to the same single crop
    assert len(second_crops) == 1
    sx0, sy0, sx1, sy1 = second_crops[0]
    assert 0 <= sx0 < small_edge_region[0] and 0 <= sy0 < small_edge_region[1]
    assert sx1 == 1000 and sy1 == 1000
    # Crop detections translate back to page coordinates and ignore speech bubbles
    assert found == [
        [((390.0, 395.0, 480.0, 450.0), pytest.approx(0.6), CLASS_SFX_TEXT)]
        * len(first_crops),
        [],
    ]


def test_text_near_boxes_skips_degenerate_empty_regions(monkeypatch):
    image = np.zeros((100, 100, 3), np.uint8).view(_Page)
    model = _FakeLayoutCropModel([])
    detector = _detector_with(model, monkeypatch)

    found = detector.detect_text_near(image, [(200, 200, 210, 210)], confidence=0.2)

    assert found == [[]]
    assert model.calls == []


def test_text_near_boxes_requires_multi_scale_and_wide_context_confirmation(
    monkeypatch,
):
    from core.ml.rfdetr_layout import LayoutDetections

    # Mirrors clothing/art FPs: tight crops hallucinate text, or only a single wide crop
    # barely crosses threshold; genuine text confirms on >= 2 scales including the widest.
    image = np.zeros((1000, 1000, 3), np.uint8).view(_Page)
    tight_only_region = (200, 200, 280, 280)
    wide_only_region = (500, 200, 580, 280)
    confirmed_region = (200, 600, 280, 680)

    class _ScaleAwareModel:
        def predict(self, crop, threshold=0.25):
            h, w = crop.shape[:2]
            ox, oy = crop.origin
            dets = []
            # Tight-only FP: fires only on smaller crops (width < 260)
            if ox <= 200 <= ox + w and oy <= 200 <= oy + h and w < 260:
                dets.append(
                    ((200 - ox, 200 - oy, 280 - ox, 280 - oy), 0.76, CLASS_SFX_TEXT)
                )
            # Single wide-only FP: fires only on widest crop (width >= 260)
            if ox <= 500 <= ox + w and oy <= 200 <= oy + h and w >= 260:
                dets.append(
                    (
                        (500 - ox, 200 - oy, 580 - ox, 280 - oy),
                        0.39,
                        CLASS_NARRATION_BLOCK,
                    )
                )
            # Genuine text: fires on tight and wide crops
            if ox <= 200 <= ox + w and oy <= 600 <= oy + h and (w < 190 or w >= 260):
                dets.append(
                    ((200 - ox, 600 - oy, 280 - ox, 680 - oy), 0.41, CLASS_SFX_TEXT)
                )
            if not dets:
                return LayoutDetections(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    confidence=np.empty((0,), dtype=np.float32),
                    class_id=np.empty((0,), dtype=np.int64),
                    masks=None,
                    orig_shape=(h, w),
                )
            return LayoutDetections(
                xyxy=np.asarray([b for b, _, _ in dets], dtype=np.float32),
                confidence=np.asarray([c for _, c, _ in dets], dtype=np.float32),
                class_id=np.asarray([k for _, _, k in dets], dtype=np.int64),
                masks=None,
                orig_shape=(h, w),
            ).filter(min_confidence=threshold)

    detector = _detector_with(_ScaleAwareModel(), monkeypatch)
    found = detector.detect_text_near(
        image,
        [tight_only_region, wide_only_region, confirmed_region],
        confidence=0.35,
    )

    assert found[0] == []
    assert found[1] == []
    assert len(found[2]) == 2


def test_detect_outside_text_routes_narration_and_sfx_and_caption_only_mode(
    monkeypatch,
):
    model = _FakeLayoutCropModel(
        [
            ((10, 10, 90, 90), 0.95, CLASS_SPEECH_BUBBLE),
            ((120, 10, 220, 70), 0.85, CLASS_NARRATION_BLOCK),
            ((10, 120, 80, 170), 0.75, CLASS_SFX_TEXT),
            ((0, 0, 250, 250), 0.99, CLASS_FRAME),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (250, 250), "white")

    all_osb = detector.detect_outside_text(
        "page.png", confidence=0.45, image_override=page, caption_boxes_only=False
    )
    caption_only = detector.detect_outside_text(
        "page.png", confidence=0.45, image_override=page, caption_boxes_only=True
    )

    assert len(model.calls) == 1  # shared layout cache reused between calls
    assert [(tuple(b.tolist()), cls) for b, _, cls in all_osb] == [
        ((120.0, 10.0, 220.0, 70.0), CLASS_NARRATION_BLOCK),
        ((10.0, 120.0, 80.0, 170.0), CLASS_SFX_TEXT),
    ]
    assert [(tuple(b.tolist()), cls) for b, _, cls in caption_only] == [
        ((120.0, 10.0, 220.0, 70.0), CLASS_NARRATION_BLOCK),
    ]


def test_detect_outside_text_drops_narration_overlapping_existing_bubble(monkeypatch):
    # RF-DETR predicts both speech_bubble and narration_block on the same caption box;
    # once claimed as an existing bubble, OSB must drop it instead of double-processing.
    model = _FakeLayoutCropModel(
        [
            ((10, 10, 110, 110), 0.75, CLASS_SPEECH_BUBBLE),
            ((12, 12, 108, 108), 0.65, CLASS_NARRATION_BLOCK),
            ((140, 20, 220, 80), 0.80, CLASS_NARRATION_BLOCK),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (250, 250), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[{"bbox": (10, 10, 110, 110)}],
        text_free_boxes=[[12.0, 12.0, 108.0, 108.0], [140.0, 20.0, 220.0, 80.0]],
    )

    assert [tuple(b.tolist()) for b, _, _ in results] == [(140.0, 20.0, 220.0, 80.0)]


def test_detect_outside_text_respects_empty_existing_bubbles(monkeypatch):
    # An explicit empty existing_bubbles=[] means no bubbles were accepted upstream;
    # OSB must not fall back to weak RF-DETR speech_bubble detections at osb_confidence.
    model = _FakeLayoutCropModel(
        [
            ((10, 10, 110, 110), 0.50, CLASS_SPEECH_BUBBLE),
            ((20, 20, 100, 100), 0.70, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (250, 250), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
    )

    assert [tuple(b.tolist()) for b, _, _ in results] == [(20.0, 20.0, 100.0, 100.0)]


def test_detect_outside_text_merges_split_sfx_with_spanning_detection(monkeypatch):
    # Mirrors female_knight_raw_2.jpg: RF-DETR splits one SFX into two halves above
    # threshold while also predicting the full SFX at lower confidence (>= 0.25).
    model = _FakeLayoutCropModel(
        [
            ((334, 534, 843, 1198), 0.99, CLASS_FRAME),
            ((782, 540, 826, 600), 0.71, CLASS_SFX_TEXT),
            ((751, 576, 783, 630), 0.60, CLASS_SFX_TEXT),
            ((778, 607, 812, 660), 0.51, CLASS_SFX_TEXT),
            ((749, 575, 814, 661), 0.27, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (844, 1200), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.50,
        image_override=page,
        existing_bubbles=[],
        panels=[(334, 534, 843, 1198)],
    )

    by_box = {tuple(b.tolist()): (conf, cls) for b, conf, cls in results}
    assert len(by_box) == 2
    assert (782.0, 540.0, 826.0, 600.0) in by_box
    assert by_box[(751.0, 576.0, 812.0, 660.0)] == (pytest.approx(0.60), CLASS_SFX_TEXT)


def test_detect_outside_text_merges_three_way_split_sfx_transitively(monkeypatch):
    # Three 40x40 boxes (max direct merge gap = 0.65 * 40 = 26 px): box 1 and box 3 are
    # 60 px apart so they cannot merge directly, only transitively through box 2 (10 px gap each).
    box1 = ((100, 650, 140, 690), 0.63, CLASS_SFX_TEXT)
    box2 = ((150, 660, 190, 700), 0.48, CLASS_SFX_TEXT)
    box3 = ((200, 670, 240, 710), 0.52, CLASS_SFX_TEXT)
    span = ((98, 648, 242, 712), 0.34, CLASS_SFX_TEXT)
    frame = ((50, 600, 350, 800), 0.99, CLASS_FRAME)
    page = Image.new("RGB", (500, 900), "white")

    without_bridge = _detector_with(
        _FakeLayoutCropModel([frame, box1, box3, span]), monkeypatch
    ).detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(50, 600, 350, 800)],
    )
    assert len(without_bridge) == 2

    with_bridge = _detector_with(
        _FakeLayoutCropModel([frame, box1, box2, box3, span]), monkeypatch
    ).detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(50, 600, 350, 800)],
    )
    assert len(with_bridge) == 1
    assert tuple(with_bridge[0][0].tolist()) == (100.0, 650.0, 240.0, 710.0)
    assert with_bridge[0][1] == pytest.approx(0.63)


def test_detect_outside_text_does_not_merge_distant_sfx_under_wide_spanning_box(
    monkeypatch,
):
    # Two separate SFX far apart in the same panel wrapped by a noisy low-conf box.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 500, 600), 0.99, CLASS_FRAME),
            ((308, 28, 416, 165), 0.63, CLASS_SFX_TEXT),
            ((182, 350, 315, 501), 0.67, CLASS_SFX_TEXT),
            ((180, 25, 420, 505), 0.40, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (500, 600), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 500, 600)],
    )

    assert len(results) == 2


def test_detect_outside_text_merges_overlapping_sfx_sharing_glyph_group(monkeypatch):
    # No spanning RF-DETR box, but the two overlapping SFX boxes share one GlyphGroup;
    # a third non-overlapping SFX nearby must stay separate even if letters are close.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 400, 400), 0.99, CLASS_FRAME),
            ((100, 100, 150, 150), 0.70, CLASS_SFX_TEXT),
            ((145, 130, 195, 180), 0.60, CLASS_SFX_TEXT),
            ((210, 130, 260, 180), 0.65, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (400, 400), "white")

    glyph_prob = np.zeros((400, 400), dtype=np.float32)
    # Tight chain of letters across box 1 and box 2 (gap <= 0.4 * letter_size)
    glyph_prob[115:145, 115:145] = 1.0  # inside box 1
    glyph_prob[135:165, 150:180] = 1.0  # inside box 2, 5 px right of letter 1
    # Letter inside box 3, 15 px from box 2 (boxes do NOT overlap)
    glyph_prob[140:170, 215:245] = 1.0

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 400, 400)],
        get_glyph_prob=lambda: glyph_prob,
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (100.0, 100.0, 195.0, 180.0),
        (210.0, 130.0, 260.0, 180.0),
    }


def test_detect_outside_text_merges_vertical_sfx_chain_to_fixed_point(monkeypatch):
    # Mirrors female_knight_raw_8.jpg: 5 staggered vertical boxes where char 3 and char 4
    # are > 0.65 * char_size apart, but fall within 0.65 * merged_cluster_size once chars 1-2
    # merge, with a low-conf (0.12) spanning detection covering the full chain.
    model = _FakeLayoutCropModel(
        [
            ((69, 0, 305, 846), 0.98, CLASS_FRAME),
            ((78, 32, 187, 169), 0.59, CLASS_SFX_TEXT),
            ((187, 222, 226, 276), 0.47, CLASS_SFX_TEXT),
            ((135, 314, 174, 364), 0.51, CLASS_SFX_TEXT),
            ((218, 382, 258, 431), 0.47, CLASS_SFX_TEXT),
            ((187, 478, 225, 526), 0.56, CLASS_SFX_TEXT),
            ((77, 29, 229, 282), 0.32, CLASS_SFX_TEXT),
            ((78, 26, 264, 431), 0.18, CLASS_SFX_TEXT),
            ((79, 26, 260, 531), 0.12, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (844, 1200), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(69, 0, 305, 846)],
    )

    assert len(results) == 1
    assert tuple(results[0][0].tolist()) == (78.0, 32.0, 258.0, 526.0)
    assert results[0][1] == pytest.approx(0.59)


def test_detect_outside_text_uses_narration_spanning_box_for_split_sfx(monkeypatch):
    # Mirrors female_knight_raw_2_colorized_nanobanana-pro_3.png: RF-DETR emits a
    # low-conf narration_block spanning multiple high-conf sfx_text pieces.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 1000, 500), 0.99, CLASS_FRAME),
            ((100, 20, 180, 110), 0.40, CLASS_SFX_TEXT),
            ((195, 30, 275, 120), 0.38, CLASS_SFX_TEXT),
            ((95, 15, 280, 125), 0.25, CLASS_NARRATION_BLOCK),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (1000, 500), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 1000, 500)],
    )

    assert len(results) == 1
    assert tuple(results[0][0].tolist()) == (100.0, 20.0, 275.0, 120.0)


def test_detect_outside_text_keeps_separated_higher_conf_columns_over_spanning_box(
    monkeypatch,
):
    # Mirrors one_punch_man_6.jpg: two tall vertical columns framing a face with a
    # wide horizontal gap under a lower-confidence spanning box above threshold.
    model = _FakeLayoutCropModel(
        [
            ((50, 350, 420, 1125), 0.99, CLASS_FRAME),
            ((56, 356, 157, 1119), 0.62, CLASS_NARRATION_BLOCK),
            ((306, 360, 412, 1106), 0.45, CLASS_NARRATION_BLOCK),
            ((54, 359, 416, 1112), 0.43, CLASS_NARRATION_BLOCK),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (800, 1150), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(50, 350, 420, 1125)],
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (56.0, 356.0, 157.0, 1119.0),
        (306.0, 360.0, 412.0, 1106.0),
    }


def test_detect_outside_text_keeps_distant_higher_conf_sfx_over_spanning_box(
    monkeypatch,
):
    # Mirrors imgi_31_29.jpg at default confidence=0.35: two separated footsteps under a
    # lower-conf spanning box that is itself above 0.35, plus a tight legitimate parent
    # whose overlapping children should still collapse into the parent.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 900, 1280), 0.99, CLASS_FRAME),
            ((308, 28, 416, 165), 0.63, CLASS_SFX_TEXT),
            ((182, 350, 315, 501), 0.67, CLASS_SFX_TEXT),
            ((180, 29, 418, 498), 0.41, CLASS_SFX_TEXT),
            # Tight overlapping sub-detections inside a valid parent
            ((600, 600, 720, 740), 0.36, CLASS_SFX_TEXT),
            ((602, 602, 665, 680), 0.42, CLASS_SFX_TEXT),
            ((655, 660, 718, 738), 0.44, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (900, 1280), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 900, 1280)],
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (308.0, 28.0, 416.0, 165.0),
        (182.0, 350.0, 315.0, 501.0),
        (600.0, 600.0, 720.0, 740.0),
    }


def test_detect_outside_text_does_not_chain_split_sfx_across_wide_gap(monkeypatch):
    # Mirrors female_knight_raw_1.jpg: arching wind SFX framing a knight's helmet.
    # Tight pairs (left and right) should merge, but the 125 px gap across the helmet
    # and 68 px gap across the hood must not chain into one full-width box.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 844, 860), 0.99, CLASS_FRAME),
            ((23, 120, 116, 223), 0.63, CLASS_SFX_TEXT),
            ((90, 46, 156, 121), 0.59, CLASS_SFX_TEXT),
            ((224, 0, 359, 89), 0.48, CLASS_SFX_TEXT),
            ((484, 23, 569, 79), 0.351, CLASS_SFX_TEXT),
            ((576, 55, 752, 210), 0.40, CLASS_SFX_TEXT),
            # Low-conf spanning detections emitted by RF-DETR
            ((21, 43, 158, 225), 0.21, CLASS_SFX_TEXT),
            ((480, 18, 755, 211), 0.347, CLASS_SFX_TEXT),
            ((222, 2, 756, 206), 0.21, CLASS_SFX_TEXT),
            ((24, 32, 754, 227), 0.25, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (844, 1200), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 844, 860)],
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (23.0, 46.0, 156.0, 223.0),
        (224.0, 0.0, 359.0, 89.0),
        (484.0, 23.0, 752.0, 210.0),
    }


def test_merge_split_sfx_pass2_requires_exclusive_glyphs_in_both_boxes():
    # Mirrors manhwa/605316266 post-recovery: a large diagonal box clips the corner of
    # an unrelated SFX and encloses another. Pass 2 must not merge them when the glyph
    # group does not have exclusive letters in both boxes.
    detector = _detector()
    big_diag = (np.array([100, 200, 600, 800], dtype=np.float32), 0.92, CLASS_SFX_TEXT)
    corner_thud = (
        np.array([450, 140, 620, 230], dtype=np.float32),
        0.68,
        CLASS_SFX_TEXT,
    )
    nested_bang = (
        np.array([120, 620, 280, 780], dtype=np.float32),
        0.54,
        CLASS_SFX_TEXT,
    )

    glyph_prob = np.zeros((900, 700), dtype=np.float32)
    # Letters of corner_thud: both inside corner_thud, one happens to fall inside big_diag's empty corner
    glyph_prob[155:195, 470:510] = 1.0
    glyph_prob[202:225, 520:560] = 1.0
    # Letters of nested_bang: inside both nested_bang and big_diag
    glyph_prob[650:700, 150:200] = 1.0
    # Separate diagonal letters of big_diag away from corner_thud and nested_bang
    glyph_prob[300:360, 160:220] = 1.0
    glyph_prob[450:510, 350:410] = 1.0

    merged = detector.merge_split_sfx_detections(
        [big_diag, corner_thud, nested_bang],
        np.empty((0, 4), dtype=np.float32),
        panels=[(0, 0, 700, 900)],
        get_glyph_prob=lambda: glyph_prob,
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (100.0, 200.0, 600.0, 800.0),
        (450.0, 140.0, 620.0, 230.0),
        (120.0, 620.0, 280.0, 780.0),
    }


def test_merge_split_sfx_pass2_does_not_absorb_corner_sfx_after_diagonal_merge():
    # Mirrors manhwa/605316266: two diagonal boxes merge in round 1 via a spanning box;
    # an unrelated SFX that only overlaps the empty corner of the merged union box (never
    # either original box) must not be absorbed by Pass 2 in round 2.
    detector = _detector()
    top_left = (np.array([100, 100, 220, 200], dtype=np.float32), 0.81, CLASS_SFX_TEXT)
    bot_right = (np.array([200, 205, 320, 320], dtype=np.float32), 0.66, CLASS_SFX_TEXT)
    corner_bang = (
        np.array([40, 235, 160, 330], dtype=np.float32),
        0.47,
        CLASS_SFX_TEXT,
    )
    span = np.array([[95, 95, 325, 325]], dtype=np.float32)

    glyph_prob = np.zeros((400, 400), dtype=np.float32)
    # Large glyphs so group_glyphs links top_left and corner_bang across the 35 px gap
    glyph_prob[105:195, 105:210] = 1.0
    glyph_prob[210:315, 210:310] = 1.0
    glyph_prob[240:325, 45:155] = 1.0

    merged = detector.merge_split_sfx_detections(
        [top_left, bot_right, corner_bang],
        span,
        panels=[(0, 0, 400, 400)],
        get_glyph_prob=lambda: glyph_prob,
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (100.0, 100.0, 320.0, 320.0),
        (40.0, 235.0, 160.0, 330.0),
    }


def test_detect_cover_fallback_text_rescues_glyph_confirmed_titles(monkeypatch):
    model = _FakeLayoutCropModel(
        [
            ((10, 10, 210, 70), 0.20, CLASS_NARRATION_BLOCK),
            ((10, 200, 310, 260), 0.14, CLASS_NARRATION_BLOCK),
            ((10, 320, 210, 380), 0.18, CLASS_SFX_TEXT),  # no glyphs -> ignored
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (400, 450), "white")
    glyph_prob = np.zeros((450, 400), dtype=np.float32)
    glyph_prob[20:60, 20:180] = 1.0  # covers > 15% of box 1
    glyph_prob[210:250, 20:260] = 1.0  # covers > 15% of box 2

    rescued = detector.detect_cover_fallback_text(page, glyph_prob)

    boxes = {tuple(b.tolist()) for b, _, _ in rescued}
    assert boxes == {(10.0, 10.0, 210.0, 70.0), (10.0, 200.0, 310.0, 260.0)}


def test_detect_cover_fallback_text_tightens_loose_title_boxes_with_glyph_groups(
    monkeypatch,
):
    model = _FakeLayoutCropModel(
        [
            # Loose title box (raw coverage ~11.5% < 15%, dense group + small stray stripe)
            ((30, 1000, 220, 1110), 0.16, CLASS_SFX_TEXT),
            # Loose noise box with only scattered small specks (< 400 px total)
            ((300, 1000, 500, 1100), 0.18, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (800, 1150), "white")
    glyph_prob = np.zeros((1150, 800), dtype=np.float32)
    # 6 vertical letter bars spanning (40, 1005, 160, 1030): 2250 px, 7 px gaps
    for x0 in (40, 62, 84, 106, 128, 145):
        glyph_prob[1005:1030, x0 : x0 + 15] = 1.0
    # Small stray stripe inside loose box (150 px < ~372 px min tight area)
    glyph_prob[1005:1030, 200:206] = 1.0
    # Scattered specks in noise box (10 * 25 = 250 px)
    for i in range(10):
        x0 = 310 + i * 18
        glyph_prob[1020:1025, x0 : x0 + 5] = 1.0

    rescued = detector.detect_cover_fallback_text(page, glyph_prob)

    assert len(rescued) == 1
    box, conf, cls_id = rescued[0]
    x0, y0, x1, y1 = box.tolist()
    assert conf == pytest.approx(0.16)
    assert cls_id == CLASS_SFX_TEXT
    assert x0 <= 40 and y0 <= 1005 and x1 >= 160 and y1 >= 1030
    assert x1 < 180 and y1 < 1050  # tightened away from empty bottom & stray stripe


def test_detect_outside_text_does_not_merge_across_panels_or_narration_blocks(
    monkeypatch,
):
    model = _FakeLayoutCropModel(
        [
            # Two overlapping SFX in different panels (e.g., SFX crossing panel border)
            ((100, 10, 180, 120), 0.75, CLASS_SFX_TEXT),
            ((120, 100, 240, 280), 0.85, CLASS_SFX_TEXT),
            ((95, 8, 245, 285), 0.35, CLASS_SFX_TEXT),
            # Narration block + SFX in the same panel under a spanning SFX box
            ((310, 20, 380, 80), 0.80, CLASS_NARRATION_BLOCK),
            ((370, 50, 430, 110), 0.70, CLASS_SFX_TEXT),
            ((305, 15, 435, 115), 0.35, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (500, 400), "white")
    glyph_prob = np.zeros((400, 500), dtype=np.float32)
    glyph_prob[70:105, 130:165] = 1.0
    glyph_prob[110:145, 135:170] = 1.0

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 290, 110), (0, 115, 290, 390), (300, 0, 490, 390)],
        get_glyph_prob=lambda: glyph_prob,
    )

    by_box = {tuple(b.tolist()): cls for b, _, cls in results}
    assert by_box == {
        (100.0, 10.0, 180.0, 120.0): CLASS_SFX_TEXT,
        (120.0, 100.0, 240.0, 280.0): CLASS_SFX_TEXT,
        (310.0, 20.0, 380.0, 80.0): CLASS_NARRATION_BLOCK,
        (370.0, 50.0, 430.0, 110.0): CLASS_SFX_TEXT,
    }


def test_normalize_hayai_ocr_text_strips_inter_cjk_spaces_and_keeps_hangul_spaces():
    assert (
        _normalize_hayai_ocr_text("  お は よ う ！ 안녕 하세요  ")
        == "おはよう! 안녕 하세요"
    )
    assert (
        _normalize_hayai_ocr_text("漢 字 テスト Hello World")
        == "漢字テスト Hello World"
    )


def test_detect_outside_text_propagates_layout_model_errors(monkeypatch):
    class BrokenLayout:
        def predict(self, *args, **kwargs):
            raise RuntimeError("rfdetr failed")

    detector = _detector_with(BrokenLayout(), monkeypatch)
    with pytest.raises(RuntimeError, match="rfdetr failed"):
        detector.detect_outside_text(
            "page.png",
            image_override=Image.new("RGB", (100, 100), "white"),
        )


@pytest.mark.parametrize(
    ("fn_name", "loader_attr"),
    [
        ("extract_text_with_manga_ocr", "get_manga_ocr"),
        ("extract_text_with_paddle_ocr_vl", "get_paddle_ocr_vl"),
        ("extract_text_with_hayai_ocr", "get_hayai_ocr"),
        ("score_crops_with_hayai_ocr", "get_hayai_ocr"),
        ("extract_text_with_baberu_ocr", "get_baberu_ocr"),
    ],
)
def test_local_ocr_extractors_propagate_model_load_errors(
    monkeypatch, fn_name, loader_attr
):
    manager = SimpleNamespace(
        **{
            loader_attr: lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("ocr weights missing")
            )
        }
    )
    monkeypatch.setattr(ocr, "get_model_manager", lambda: manager)
    extractor = getattr(ocr, fn_name)
    with pytest.raises(RuntimeError, match="ocr weights missing"):
        extractor([Image.new("RGB", (32, 32), "white")])


def test_score_crops_with_hayai_ocr_computes_eos_prob_and_entropy(monkeypatch):
    import math

    import torch

    from core.image.ocr_detection import HayaiOcrScore, score_crops_with_hayai_ocr

    class FakeProcessor:
        def __call__(self, images, max_num_patches, return_tensors):
            return {
                "pixel_values": torch.zeros((1, 4, 3)),
                "pixel_attention_mask": torch.ones((1, 4), dtype=torch.long),
                "spatial_shapes": torch.tensor([[2, 2]], dtype=torch.long),
            }

    class FakeTokenizer:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [3] if text else []

    class FakeModel:
        device = torch.device("cpu")

        def __init__(self):
            self._calls = 0

        def generate(self, **kwargs):
            self._calls += 1
            if self._calls == 1:
                return ["  お は よ う  "]
            if self._calls == 2:
                return [""]
            raise RuntimeError("crop boom")

        def forward(self, text_token_ids, **kwargs):
            seq_len = text_token_ids.shape[1]
            # Vocab size 4: uniform logits -> p=0.25 for every token, entropy=ln(4)
            return torch.zeros((1, seq_len, 4), dtype=torch.float32)

    fake_tuple = (FakeProcessor(), FakeTokenizer(), FakeModel())
    monkeypatch.setattr(
        ocr,
        "get_model_manager",
        lambda: SimpleNamespace(get_hayai_ocr=lambda verbose=False: fake_tuple),
    )

    img = Image.new("RGB", (32, 32), "white")
    scores = score_crops_with_hayai_ocr([img, img, img, None])

    assert len(scores) == 4
    assert isinstance(scores[0], HayaiOcrScore)
    assert scores[0].text == "おはよう"
    assert scores[0].step0_eos_prob == pytest.approx(0.25)
    assert scores[0].mean_entropy == pytest.approx(math.log(4))

    assert isinstance(scores[1], HayaiOcrScore)
    assert scores[1].text == ""
    assert scores[1].step0_eos_prob == pytest.approx(0.25)
    assert scores[1].mean_entropy == pytest.approx(math.log(4))

    assert scores[2] is None
    assert scores[3] is None


def test_detect_outside_text_does_not_merge_staggered_horizontal_sfx_words(monkeypatch):
    # Mirrors manhwa/605316266: two complete, non-overlapping wide horizontal "THUD"
    # boxes stepped vertically onto different baselines under a weak spanning box.
    model = _FakeLayoutCropModel(
        [
            ((0, 0, 1920, 2500), 0.99, CLASS_FRAME),
            ((897, 2020, 1295, 2196), 0.66, CLASS_SFX_TEXT),
            ((1309, 2146, 1710, 2320), 0.64, CLASS_SFX_TEXT),
            ((898, 2023, 1712, 2320), 0.26, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (1920, 2500), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[(0, 0, 1920, 2500)],
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (897.0, 2020.0, 1295.0, 2196.0),
        (1309.0, 2146.0, 1710.0, 2320.0),
    }


def test_merge_split_sfx_blocks_mismatched_chromatic_hue_on_color_page():
    # Mirrors manhwa/605316266 post-recovery: black "THUD" sitting in the corner of a
    # low-conf spanning box around blue "HEON AAAH!" must not merge with the blue SFX.
    detector = _detector()
    rgb = np.full((600, 600, 3), (180, 175, 170), dtype=np.uint8)
    glyph_prob = np.zeros((600, 600), dtype=np.float32)
    # Blue SFX in left box (60..240, 100..260)
    rgb[130:230, 90:210] = (0, 50, 250)
    glyph_prob[130:230, 90:210] = 1.0
    # Black SFX in right box (280..480, 140..230)
    rgb[160:210, 300:460] = (15, 15, 15)
    glyph_prob[160:210, 300:460] = 1.0

    blue_box = (np.array([60, 100, 240, 260], dtype=np.float32), 0.81, CLASS_SFX_TEXT)
    black_box = (
        np.array([280, 140, 480, 230], dtype=np.float32),
        0.70,
        CLASS_SFX_TEXT,
    )
    span = np.array([[55, 95, 485, 265]], dtype=np.float32)

    merged = detector.merge_split_sfx_detections(
        [blue_box, black_box],
        span,
        panels=[(0, 0, 600, 600)],
        get_glyph_prob=lambda: glyph_prob,
        image_pil=Image.fromarray(rgb),
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (60.0, 100.0, 240.0, 260.0),
        (280.0, 140.0, 480.0, 230.0),
    }


def test_detect_outside_text_applies_separate_sfx_and_narration_thresholds(monkeypatch):
    model = _FakeLayoutCropModel(
        [
            ((10, 10, 100, 60), 0.38, CLASS_SFX_TEXT),
            ((120, 10, 220, 60), 0.42, CLASS_NARRATION_BLOCK),
            ((120, 100, 220, 150), 0.55, CLASS_NARRATION_BLOCK),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (300, 300), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        narration_confidence=0.48,
        image_override=page,
        existing_bubbles=[],
    )

    kept = [(tuple(b.tolist()), cls_id) for b, _, cls_id in results]
    assert kept == [
        ((120.0, 100.0, 220.0, 150.0), CLASS_NARRATION_BLOCK),
        ((10.0, 10.0, 100.0, 60.0), CLASS_SFX_TEXT),
    ]


def test_merge_split_sfx_diagonal_union_does_not_drop_unrelated_corner_sfx():
    # Two diagonal SFX pieces merge into a bounding box whose empty top-right corner
    # encloses an unrelated SFX (like "THUD" next to diagonal "ON AAAH!"); post-merge
    # nested filtering must not drop a box that does not overlap the merged members.
    detector = _detector()
    top_left = (np.array([100, 100, 225, 205], dtype=np.float32), 0.51, CLASS_SFX_TEXT)
    bot_right = (np.array([210, 195, 340, 340], dtype=np.float32), 0.44, CLASS_SFX_TEXT)
    corner_thud = (
        np.array([260, 105, 342, 160], dtype=np.float32),
        0.70,
        CLASS_SFX_TEXT,
    )
    glyph_prob = np.zeros((400, 400), dtype=np.float32)
    glyph_prob[110:195, 110:215] = 1.0
    glyph_prob[205:330, 220:330] = 1.0

    merged = detector.merge_split_sfx_detections(
        [top_left, bot_right, corner_thud],
        np.empty((0, 4), dtype=np.float32),
        panels=[(0, 0, 400, 400)],
        get_glyph_prob=lambda: glyph_prob,
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (100.0, 100.0, 340.0, 340.0),
        (260.0, 105.0, 342.0, 160.0),
    }


def test_merge_split_sfx_pass2_blocks_mismatched_chromatic_hue():
    # Pass 2 (overlapping boxes sharing a SAM-TS-L glyph group) must respect the same
    # chromatic hue guard as Pass 1 so a blue shout cannot absorb an overlapping B&W SFX.
    detector = _detector()
    rgb = np.full((400, 400, 3), (180, 175, 170), dtype=np.uint8)
    glyph_prob = np.zeros((400, 400), dtype=np.float32)
    # Blue SFX in right box (150..320, 100..260)
    rgb[110:250, 180:310] = (0, 50, 250)
    glyph_prob[110:250, 180:310] = 1.0
    # Achromatic SFX in left box (40..170, 160..280) overlapping by 20 px
    rgb[170:270, 50:145] = (20, 20, 20)
    glyph_prob[170:270, 50:145] = 1.0

    blue_box = (np.array([150, 100, 320, 260], dtype=np.float32), 0.51, CLASS_SFX_TEXT)
    bw_box = (np.array([40, 160, 170, 280], dtype=np.float32), 0.46, CLASS_SFX_TEXT)

    merged = detector.merge_split_sfx_detections(
        [blue_box, bw_box],
        np.empty((0, 4), dtype=np.float32),
        panels=[(0, 0, 400, 400)],
        get_glyph_prob=lambda: glyph_prob,
        image_pil=Image.fromarray(rgb),
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (150.0, 100.0, 320.0, 260.0),
        (40.0, 160.0, 170.0, 280.0),
    }


def test_merge_post_recovery_sfx_does_not_pass2_merge_pre_recovery_pair(monkeypatch):
    # Pre-recovery boxes already passed round-0 Pass 2; an inflated diagonal union box
    # overlapping a pre-recovery neighbor must not absorb it when merge_post_recovery_sfx
    # runs after recovering an unrelated region elsewhere on the page.
    model = _FakeLayoutCropModel([])
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (400, 500), "white")
    glyph_prob = np.zeros((500, 400), dtype=np.float32)
    glyph_prob[110:250, 180:310] = 1.0
    glyph_prob[170:270, 50:145] = 1.0
    glyph_prob[360:440, 50:140] = 1.0

    inflated_pre = (
        np.array([150, 100, 320, 260], dtype=np.float32),
        0.51,
        CLASS_SFX_TEXT,
    )
    neighbor_pre = (
        np.array([40, 160, 170, 280], dtype=np.float32),
        0.46,
        CLASS_SFX_TEXT,
    )
    recovered_elsewhere = (
        np.array([45, 355, 145, 445], dtype=np.float32),
        0.70,
        CLASS_SFX_TEXT,
    )

    merged = detector.merge_post_recovery_sfx(
        [inflated_pre, neighbor_pre, recovered_elsewhere],
        page,
        panels=[(0, 0, 400, 500)],
        get_glyph_prob=lambda: glyph_prob,
        recovered_start_index=2,
    )

    boxes = {tuple(b.tolist()) for b, _, _ in merged}
    assert boxes == {
        (150.0, 100.0, 320.0, 260.0),
        (40.0, 160.0, 170.0, 280.0),
        (45.0, 355.0, 145.0, 445.0),
    }


def test_detect_outside_text_does_not_merge_sfx_across_nested_inset_panel(monkeypatch):
    # Outer bottom panel listed before its nested inset panel (mirrors one_punch_man_14.jpg).
    outer_panel = (50, 597, 798, 1122)
    inset_panel = (606, 588, 758, 1039)
    model = _FakeLayoutCropModel(
        [
            (outer_panel, 0.96, CLASS_FRAME),
            (inset_panel, 0.91, CLASS_FRAME),
            ((510, 600, 590, 680), 0.70, CLASS_SFX_TEXT),
            ((620, 600, 680, 670), 0.75, CLASS_SFX_TEXT),
            ((505, 595, 685, 685), 0.20, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (800, 1150), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.35,
        image_override=page,
        existing_bubbles=[],
        panels=[outer_panel, inset_panel],
    )

    boxes = {tuple(b.tolist()) for b, _, _ in results}
    assert boxes == {
        (510.0, 600.0, 590.0, 680.0),
        (620.0, 600.0, 680.0, 670.0),
    }


def test_filter_nested_detections_drops_bloated_lower_conf_superset_with_empty_extra_area():
    detector = _detector()
    tight = (np.array([202, 841, 407, 1133], dtype=np.float32), 0.412, CLASS_SFX_TEXT)
    bloated = (np.array([203, 593, 575, 1131], dtype=np.float32), 0.370, CLASS_SFX_TEXT)

    # 1. Empty extra area outside tight child -> drop bloated box, keep tight child
    empty_extra = np.zeros((1150, 800), dtype=np.float32)
    empty_extra[850:1120, 220:390] = 1.0
    kept = detector.filter_nested_detections(
        [bloated, tight], get_glyph_prob=lambda: empty_extra
    )
    assert [tuple(b.tolist()) for b, _, _ in kept] == [(202.0, 841.0, 407.0, 1133.0)]

    # 2. Meaningful extra glyph outside tight child -> keep larger box
    with_extra_char = empty_extra.copy()
    with_extra_char[650:720, 250:320] = 1.0
    kept_extra = detector.filter_nested_detections(
        [bloated, tight], get_glyph_prob=lambda: with_extra_char
    )
    assert [tuple(b.tolist()) for b, _, _ in kept_extra] == [
        (203.0, 593.0, 575.0, 1131.0)
    ]

    # 3. SAM-TS-L saw no text in the child -> keep larger box (no blind drops)
    all_zero = np.zeros((1150, 800), dtype=np.float32)
    kept_blind = detector.filter_nested_detections(
        [bloated, tight], get_glyph_prob=lambda: all_zero
    )
    assert [tuple(b.tolist()) for b, _, _ in kept_blind] == [
        (203.0, 593.0, 575.0, 1131.0)
    ]


def test_drop_in_bubble_detections_uses_bubble_mask_to_keep_sfx_in_spiky_bubble_corner():
    detector = _detector()
    bubble_box = np.array([1, 574, 284, 1002], dtype=np.float32)
    sam_mask = np.zeros((1150, 800), dtype=bool)
    sam_mask[574:1002, 1:210] = True
    sam_mask[574:850, 1:284] = True

    corner_sfx = (
        np.array([202, 841, 407, 1133], dtype=np.float32),
        0.412,
        CLASS_SFX_TEXT,
    )
    in_bubble = (
        np.array([40, 650, 180, 800], dtype=np.float32),
        0.85,
        CLASS_SFX_TEXT,
    )

    kept = detector.drop_in_bubble_detections(
        [corner_sfx, in_bubble],
        [bubble_box],
        [],
        bubble_masks=[sam_mask],
    )

    assert [tuple(b.tolist()) for b, _, _ in kept] == [(202.0, 841.0, 407.0, 1133.0)]
