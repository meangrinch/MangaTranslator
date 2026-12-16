import threading

import cv2
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFont

import core.image.page_glyph_map as pgm
import core.outside_text_processor as otp
from core.config import MangaTranslatorConfig
from core.image.ocr_detection import HayaiOcrScore
from core.image.page_glyph_map import PageGlyphMap
from core.image.tilt_detection import detect_crop_tilt_angle

BOX = (100, 100, 300, 160)  # x0, y0, x1, y1 of the OCR text box
STROKE = (slice(125, 131), slice(140, 220))  # dark text inside the box
# Text inside the box that the fake text model finds only at twice the text scale
FAINT = (slice(145, 149), slice(240, 290))


def _page():
    rng = np.random.default_rng(0)
    # Busy mid-gray texture, so the region is never treated as a solid background
    page = rng.integers(110, 190, size=(300, 400, 3), dtype=np.uint8)
    page[STROKE] = 0
    page[FAINT] = 60
    page[20:26, 140:220] = 0  # dark art outside the box
    return Image.fromarray(page)


class _InlineCoordinator:
    """Runs scheduled per-region jobs immediately, in order."""

    def map_ordered(self, jobs):
        return [job() for job in jobs]


def _work(method, mode="direct", preserve_art=True, text_segmentation=True):
    config = MangaTranslatorConfig()
    config.device = torch.device("cuda")  # never used by the fakes
    config.outside_text.enabled = True
    config.outside_text.inpainting_method = method
    config.outside_text.preserve_art = preserve_art
    config.cleaning.text_segmentation = text_segmentation
    config.outside_text.group_inpainting_regions = mode == "grouped"
    if mode == "waves":
        config.request_coordinator = _InlineCoordinator()
    image = _page()
    x0, y0, x1, y1 = BOX
    # The detector's group mask is wider than the OCR box
    combined = np.zeros((300, 400), bool)
    combined[y0 - 15 : y1 + 15, x0 - 20 : x1 + 20] = True
    return otp.OutsideTextWork(
        pil_image=image,
        config=config,
        image_path="page.png",
        image_format="PNG",
        verbose=False,
        outside_text_results=[],
        raw_outside_text_results=[],
        original_text_colors={},
        total_bubble_mask=np.zeros((300, 400), bool),
        outside_detector=None,
        mask_groups=[
            {
                "combined_mask": combined,
                "original_bbox": {
                    "x": x0,
                    "y": y0,
                    "width": x1 - x0,
                    "height": y1 - y0,
                },
                "mask_indices": [],
            }
        ],
        img_w=400,
        img_h=300,
        mime_type="image/png",
        cv2_ext=".png",
    )


class _FakeInpainter:
    """Paints white over the composite area like an edit model's redraw, which the
    composite is clipped to (the box), or returns the input on failure."""

    def __init__(self, succeed=True):
        self.masks = []
        self.succeed = succeed

    def inpaint_mask(self, image, mask, composite_clip_bbox=None, **kwargs):
        mask = np.asarray(mask, bool).copy()
        self.masks.append(mask.copy())
        if not self.succeed:
            return image
        if composite_clip_bbox is not None:
            x0, y0, x1, y1 = composite_clip_bbox
            clip = np.zeros_like(mask)
            clip[y0:y1, x0:x1] = True
            mask &= clip
        out = np.asarray(image).copy()
        out[mask] = 255
        return Image.fromarray(out)


class _FakeManager:
    """Counts text model loads from disk; like the real manager, a loaded model is reused."""

    def __init__(self, fail=False):
        self.flux_inference_lock = threading.Lock()
        self.fail = fail
        self.loaded = False
        self.loads = 0

    def load_text_sam(self, verbose=False):
        if not self.loaded:
            self.loads += 1
        if self.fail:
            raise OSError("offline")
        self.loaded = True
        return "text-sam"


@pytest.fixture
def patched(monkeypatch):
    """Installs fakes; returns the list of windows the fake text model was run on."""
    windows = []

    def predict(model, window):
        windows.append(window.shape)
        # Windows of the 300 x 400 test pages are bigger only at twice the text scale
        cutoff = 80 if window.shape[0] > 300 else 40
        return (window.mean(axis=2) < cutoff).astype(np.float32)

    def setup(inpainter, manager):
        monkeypatch.setattr(
            otp, "_create_osb_inpainter", lambda config, verbose: inpainter
        )
        monkeypatch.setattr(otp, "get_model_manager", lambda: manager)
        monkeypatch.setattr(pgm, "get_model_manager", lambda: manager)
        monkeypatch.setattr(pgm, "predict_text_probability", predict)
        monkeypatch.setattr(
            otp,
            "score_crops_with_hayai_ocr",
            lambda crops, verbose=False: [
                HayaiOcrScore("TEXT", 0.0, 0.1) for _ in crops
            ],
        )
        return windows

    return setup


def _box_mask():
    x0, y0, x1, y1 = BOX
    mask = np.zeros((300, 400), bool)
    mask[y0:y1, x0:x1] = True
    return mask


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_lama_gets_glyph_masks_clipped_to_the_text_box(patched, mode):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    windows = patched(inpainter, manager)
    work = _work("lama_manga", mode)

    otp.finish_outside_text_work(work)

    (mask,) = inpainter.masks
    assert mask[128, 180]  # page-scale stroke
    assert mask[122, 180]  # its dilated edge
    assert mask[147, 265]  # faint text found only at twice the scale
    assert not mask[150, 120]  # box pixels away from the text
    assert not mask[~_box_mask()].any()  # nothing outside the OCR box, art included
    assert manager.loads == 1
    assert work.glyph_map.prob is not None
    assert work.glyph_map.prob[147, 265] < 0.5  # the shared page map is left alone
    assert windows == [(300, 400, 3), (600, 800, 3)]


def test_lama_keeps_the_page_map_when_the_upscaled_pass_fails(patched, monkeypatch):
    inpainter = _FakeInpainter()
    patched(inpainter, _FakeManager())
    page_predict = pgm.predict_text_probability

    def predict(model, window):
        if window.shape[0] > 300:
            raise RuntimeError("CUDA out of memory")
        return page_predict(model, window)

    monkeypatch.setattr(pgm, "predict_text_probability", predict)

    otp.finish_outside_text_work(_work("lama_manga"))

    (mask,) = inpainter.masks
    assert mask[128, 180] and not mask[147, 265]


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_lama_allows_tight_box_glyph_dilation_to_clear_edge_outlines(patched, mode):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    patched(inpainter, manager)
    work = _work("lama_manga", mode)
    # Paint a letter touching the top edge (y=100) of BOX=(100, 100, 300, 160),
    # plus a speech bubble immediately above its right half so spillover stays out of it
    arr = np.asarray(work.pil_image).copy()
    arr[100:108, 120:200] = 0
    work.pil_image = Image.fromarray(arr)
    work.glyph_map = PageGlyphMap.for_page(work.pil_image, work.config, verbose=False)
    work.total_bubble_mask[90:100, 170:220] = True

    result, _ = otp.finish_outside_text_work(work)

    out = np.asarray(result)
    assert (out[99, 140] == 255).all()  # 1 px above tight box edge is erased
    assert not (out[99, 185] == 255).all()  # speech bubble stays untouched
    assert not (out[95, 140] == 255).all()  # capped to the small spillover margin


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_edit_models_see_the_whole_box_and_composite_page_and_upscaled_glyphs(
    patched, mode
):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    windows = patched(inpainter, manager)
    work = _work("flux_klein_4b", mode)
    original = np.asarray(work.pil_image).copy()

    result, _ = otp.finish_outside_text_work(work)

    (mask,) = inpainter.masks
    expected_mask = (
        _box_mask() if mode == "grouped" else work.mask_groups[0]["combined_mask"]
    )
    np.testing.assert_array_equal(mask, expected_mask)
    assert manager.loads == 1
    assert windows == [(300, 400, 3), (600, 800, 3)]
    assert work.glyph_map.prob is not None
    assert work.glyph_map.prob[147, 265] < 0.5  # the shared page map is left alone

    out = np.asarray(result)
    assert (out[STROKE] == 255).all()  # page-scale text is replaced by the redraw
    assert (out[FAINT] == 255).all()  # 2x-only faint text is also replaced
    # Art inside the box away from both texts, and everything outside it, is original
    np.testing.assert_array_equal(out[145:160, 100:220], original[145:160, 100:220])
    np.testing.assert_array_equal(out[~_box_mask()], original[~_box_mask()])


def test_edit_models_keep_the_page_map_when_the_upscaled_pass_fails(
    patched, monkeypatch
):
    inpainter = _FakeInpainter()
    patched(inpainter, _FakeManager())
    page_predict = pgm.predict_text_probability

    def predict(model, window):
        if window.shape[0] > 300:
            raise RuntimeError("CUDA out of memory")
        return page_predict(model, window)

    monkeypatch.setattr(pgm, "predict_text_probability", predict)
    work = _work("flux_klein_4b")

    result, _ = otp.finish_outside_text_work(work)

    out = np.asarray(result)
    assert (out[STROKE] == 255).all()
    assert (out[FAINT] == 60).all()


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_edit_models_prepare_upscaled_boxes_before_parking_and_inpainting(
    patched, monkeypatch, mode
):
    events = []

    class _ParkingManager(_FakeManager):
        def load_text_sam(self, verbose=False):
            events.append("load_text_sam")
            return super().load_text_sam(verbose=verbose)

        def park_text_sam(self, verbose=False):
            events.append("park_text_sam")

    class _ParkingInpainter(_FakeInpainter):
        def __init__(self, mgr):
            super().__init__()
            self._mgr = mgr

        def inpaint_mask(self, image, mask, composite_clip_bbox=None, **kwargs):
            self._mgr.park_text_sam()
            events.append("inpaint_mask")
            return super().inpaint_mask(
                image, mask, composite_clip_bbox=composite_clip_bbox, **kwargs
            )

    manager = _ParkingManager()
    inpainter = _ParkingInpainter(manager)
    patched(inpainter, manager)
    base_predict = pgm.predict_text_probability

    def tracking_predict(model, window):
        events.append(("predict", window.shape[0]))
        return base_predict(model, window)

    monkeypatch.setattr(pgm, "predict_text_probability", tracking_predict)

    work = _work("flux_klein_4b", mode)
    # Add a second OSB region lower on the page with its own 2x-only faint stroke
    arr = np.asarray(work.pil_image).copy()
    arr[220:226, 60:140] = 0
    arr[240:244, 180:230] = 60
    work.pil_image = Image.fromarray(arr)
    work.glyph_map = PageGlyphMap.for_page(work.pil_image, work.config, verbose=False)
    box2 = (40, 200, 250, 260)
    combined2 = np.zeros((300, 400), bool)
    combined2[190:270, 30:260] = True
    work.mask_groups.append(
        {
            "combined_mask": combined2,
            "original_bbox": {
                "x": box2[0],
                "y": box2[1],
                "width": box2[2] - box2[0],
                "height": box2[3] - box2[1],
            },
            "mask_indices": [],
        }
    )

    result, _ = otp.finish_outside_text_work(work)

    first_park = events.index("park_text_sam")
    # Every SAM-TS-L load and prediction (1x + 2x) finished before diffusion parked it
    assert all(
        e not in ("load_text_sam",) and not (isinstance(e, tuple) and e[0] == "predict")
        for e in events[first_park:]
    )
    out = np.asarray(result)
    assert (out[FAINT] == 255).all()
    assert (out[240:244, 180:230] == 255).all()


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_edit_models_paste_the_whole_box_without_preserve_art(patched, mode):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    patched(inpainter, manager)
    work = _work("flux_klein_4b", mode, preserve_art=False)

    result, _ = otp.finish_outside_text_work(work)

    assert (np.asarray(result)[_box_mask()] == 255).all()
    assert manager.loads == 0  # the text model isn't needed


def test_lama_keeps_glyph_masks_without_preserve_art(patched):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    patched(inpainter, manager)
    work = _work("lama_manga", preserve_art=False)

    otp.finish_outside_text_work(work)

    (mask,) = inpainter.masks
    assert mask[128, 180] and not mask[150, 120]


def test_edit_models_raise_when_the_text_model_fails(patched):
    patched(_FakeInpainter(), _FakeManager(fail=True))
    work = _work("flux_klein_4b")

    with pytest.raises(OSError, match="offline"):
        otp.finish_outside_text_work(work)


def test_lama_raises_when_the_text_model_fails(patched):
    inpainter, manager = _FakeInpainter(), _FakeManager(fail=True)
    patched(inpainter, manager)
    work = _work("lama_manga")

    with pytest.raises(OSError, match="offline"):
        otp.finish_outside_text_work(work)


def test_lama_inpaints_whole_boxes_with_text_segmentation_off(patched):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    patched(inpainter, manager)

    otp.finish_outside_text_work(_work("lama_manga", text_segmentation=False))

    (mask,) = inpainter.masks
    np.testing.assert_array_equal(mask, _box_mask())
    assert manager.loads == 0


def test_edit_models_paste_the_whole_box_with_text_segmentation_off(patched):
    manager = _FakeManager()
    patched(_FakeInpainter(), manager)

    result, _ = otp.finish_outside_text_work(
        _work("flux_klein_4b", text_segmentation=False)
    )

    assert (np.asarray(result)[_box_mask()] == 255).all()
    assert manager.loads == 0


@pytest.mark.parametrize("mode", ["direct", "grouped", "waves"])
def test_failed_lama_raises_instead_of_falling_back_to_solid_fill(patched, mode):
    inpainter, manager = _FakeInpainter(succeed=False), _FakeManager()
    patched(inpainter, manager)
    work = _work("lama_manga", mode)

    with pytest.raises(RuntimeError, match="original image"):
        otp.finish_outside_text_work(work)


TILT_RAW_BOX = (80, 100, 320, 200)


def _tilted_text_page():
    """Black glyphs on a +12 degree line inside TILT_RAW_BOX, crossed by gray art lines
    that the fake text model ignores but the ink heuristic sees."""
    page = np.full((300, 400, 3), 235, np.uint8)
    for x in range(-200, 400, 45):
        cv2.line(page, (x, 300), (x + 160, 0), (70, 70, 70), 7)
    t = np.radians(12)
    for k in range(7):
        offset = (k - 3) * 28
        center = (200 + offset * np.cos(t), 150 + offset * np.sin(t))
        box = cv2.boxPoints((center, (12, 17), 12)).astype(np.int32)
        cv2.fillPoly(page, [box], (0, 0, 0))
    return Image.fromarray(page)


_AUTO_GLYPH_MAP = object()


def _tilt_data(
    image,
    method="lama_manga",
    follow_tilt=True,
    glyph_map=_AUTO_GLYPH_MAP,
    text_segmentation=True,
):
    config = MangaTranslatorConfig()
    config.outside_text.enabled = True
    config.outside_text.inpainting_method = method
    config.outside_text.follow_tilt = follow_tilt
    config.cleaning.text_segmentation = text_segmentation
    config.translation.resize_method = "none"
    config.device = torch.device("cuda")  # never used by the fakes
    if glyph_map is _AUTO_GLYPH_MAP:
        glyph_map = PageGlyphMap.for_page(image, config, verbose=False)
    (item,) = otp._build_outside_text_data(
        pil_image=image,
        outside_text_results=[(list(TILT_RAW_BOX), 0.9, 2)],
        raw_outside_text_results=[(list(TILT_RAW_BOX), 0.9, 2)],
        original_text_colors={},
        extracted_text_colors={},
        none_skipped_clip_bboxes=set(),
        mime_type="image/png",
        cv2_ext=".png",
        config=config,
        verbose=False,
        glyph_map=glyph_map,
    )
    return item, glyph_map


def _heuristic_tilt(image):
    x0, y0, x1, y1 = TILT_RAW_BOX
    crop = cv2.cvtColor(np.asarray(image)[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
    return detect_crop_tilt_angle(crop, max_side=256)


def test_tilt_is_measured_on_the_glyph_map(patched):
    manager = _FakeManager()
    patched(_FakeInpainter(), manager)
    image = _tilted_text_page()

    item, _ = _tilt_data(image)

    assert item["tilt_deg"] == pytest.approx(12, abs=2)
    assert item["tilt_conf"] >= 0.5
    assert item["tilt_axis"] == "horizontal"
    assert manager.loads == 1


@pytest.mark.parametrize("reason", ["segmentation_off", "no_map"])
def test_tilt_falls_back_to_the_ink_heuristic(patched, reason):
    manager = _FakeManager()
    patched(_FakeInpainter(), manager)
    image = _tilted_text_page()

    item, _ = _tilt_data(
        image,
        text_segmentation=(reason != "segmentation_off"),
        glyph_map=None if reason == "no_map" else _AUTO_GLYPH_MAP,
    )

    angle, conf, _, axis = _heuristic_tilt(image)
    assert (item["tilt_deg"], item["tilt_conf"], item["tilt_axis"]) == (
        angle,
        conf,
        axis,
    )
    assert manager.loads == 0


def test_tilt_propagates_text_model_failure(patched):
    patched(_FakeInpainter(), _FakeManager(fail=True))
    image = _tilted_text_page()

    with pytest.raises(OSError, match="offline"):
        _tilt_data(image)


def test_page_map_is_built_once_for_tilt_and_lama(patched):
    inpainter, manager = _FakeInpainter(), _FakeManager()
    windows = patched(inpainter, manager)
    work = _work("lama_manga")

    _tilt_data(work.pil_image, glyph_map=work.glyph_map)
    otp.finish_outside_text_work(work)

    assert len(inpainter.masks) == 1
    assert manager.loads == 1
    assert windows == [(300, 400, 3), (600, 800, 3)]  # the page map, then the box pass


class _SignalingLock:
    """A lock that reports when a second thread starts waiting on it."""

    def __init__(self):
        self._lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self):
        if self._lock.locked():
            self.contended.set()
        self._lock.acquire()

    def __exit__(self, *exc):
        self._lock.release()


def test_concurrent_first_calls_build_the_map_once(patched, monkeypatch):
    manager = _FakeManager()
    windows = patched(_FakeInpainter(), manager)
    manager.flux_inference_lock = _SignalingLock()
    predict = pgm.predict_text_probability

    def predict_once_the_other_caller_waits(model, window):
        # Hold the lock until the second caller is queued on it
        assert manager.flux_inference_lock.contended.wait(timeout=5)
        return predict(model, window)

    monkeypatch.setattr(
        pgm, "predict_text_probability", predict_once_the_other_caller_waits
    )
    glyph_map = PageGlyphMap(_page())
    first = threading.Thread(target=glyph_map.get)
    first.start()
    while not manager.loaded:  # the first caller holds the lock
        threading.Event().wait(0.01)

    second = glyph_map.get()
    first.join(timeout=5)

    assert second is glyph_map.prob is not None
    assert len(windows) == 1


def test_no_map_is_built_without_tilt_for_other_methods(patched):
    manager = _FakeManager()
    windows = patched(_FakeInpainter(), manager)

    item, _ = _tilt_data(_tilted_text_page(), method="flux_klein_4b", follow_tilt=False)

    assert item["tilt_deg"] == 0.0
    assert manager.loads == 0
    assert windows == []


SFX_BLUE = (60, 140, 230)


def _color_sfx_work():
    """A color page with blue outlined SFX in BOX, and a text map covering its letters."""
    rng = np.random.default_rng(0)
    page = Image.fromarray(
        np.repeat(np.repeat(rng.integers(0, 256, (30, 40, 3), np.uint8), 10, 0), 10, 1)
    )
    x0, y0, x1, y1 = BOX
    font = ImageFont.load_default(size=50)
    ImageDraw.Draw(page).text(
        (x0 + 10, y0), "ZAP", font=font, fill=SFX_BLUE, stroke_width=2, stroke_fill=0
    )
    letters = Image.new("L", page.size, 0)
    ImageDraw.Draw(letters).text(
        (x0 + 10, y0), "ZAP", font=font, fill=255, stroke_width=2, stroke_fill=255
    )
    config = MangaTranslatorConfig()
    config.device = torch.device("cpu")
    work = otp.OutsideTextWork(
        pil_image=page,
        config=config,
        image_path="page.png",
        image_format="PNG",
        verbose=False,
        outside_text_results=[],
        raw_outside_text_results=[],
        original_text_colors={},
        total_bubble_mask=np.zeros((300, 400), bool),
        outside_detector=None,
        mask_groups=[],
        img_w=400,
        img_h=300,
        mime_type="image/png",
        cv2_ext=".png",
        is_color_page=True,
    )
    work.glyph_map.prob = np.asarray(letters, np.float32) / 255
    group = {
        "original_bbox": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
        "mask_indices": [],
    }
    return work, group


def test_color_page_sfx_keep_their_hue():
    work, group = _color_sfx_work()

    color = otp._decide_osb_region_fill(work, work.pil_image, group, 1).text_color

    assert np.abs(np.subtract(color, SFX_BLUE)).max() <= 10


def test_bw_page_color_detection_reuses_glyph_map_when_inpainting_uses_it():
    page = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(page)
    for x in range(0, 400, 14):
        draw.line((x, 0, x + 30, 300), fill=(0, 0, 0), width=4)
    font = ImageFont.load_default(size=100)
    draw.text((70, 90), "BAM", font=font, fill=(0, 0, 0))
    x0, y0, x1, y1 = draw.textbbox((70, 90), "BAM", font=font)
    box = (x0 - 6, y0 - 6, x1 + 6, y1 + 6)
    letters = Image.new("L", page.size, 0)
    ImageDraw.Draw(letters).text((70, 90), "BAM", font=font, fill=255)

    config = MangaTranslatorConfig()
    config.device = torch.device("cpu")
    config.outside_text.inpainting_method = "lama_manga"
    work = otp.OutsideTextWork(
        pil_image=page,
        config=config,
        image_path="page.png",
        image_format="PNG",
        verbose=False,
        outside_text_results=[],
        raw_outside_text_results=[],
        original_text_colors={},
        total_bubble_mask=np.zeros((300, 400), bool),
        outside_detector=None,
        mask_groups=[],
        img_w=400,
        img_h=300,
        mime_type="image/png",
        cv2_ext=".png",
        is_color_page=False,
    )
    work.glyph_map.prob = np.asarray(letters, np.float32) / 255
    group = {
        "original_bbox": {
            "x": box[0],
            "y": box[1],
            "width": box[2] - box[0],
            "height": box[3] - box[1],
        },
        "mask_indices": [],
    }

    assert otp._decide_osb_region_fill(work, work.pil_image, group, 1).text_color == (
        0,
        0,
        0,
    )


MISSED_LETTERS = [(50, 200, 62, 220), (66, 200, 78, 220), (82, 200, 94, 220)]
BUBBLE_BOX = (240, 30, 300, 80)
YOLO_BOX = (295, 195, 365, 220)


def _missed_text_page(letters=MISSED_LETTERS):
    page = np.full((300, 400, 3), 255, np.uint8)
    for x0, y0, x1, y1 in letters:
        page[y0:y1, x0:x1] = 0
    page[40:60, 250:280] = 0  # dialogue inside the bubble
    page[200:215, 300:360] = 0  # text the OSB model found
    return Image.fromarray(page)


class _FakeOsbDetector:
    def __init__(self, near_detection=None, near_class_id=2):
        self.near_calls = []
        # The detection reported for regions left of x=100; the region itself by default
        self.near_detection = near_detection
        self.near_class_id = near_class_id
        # Optional explicit list of (box_or_None, conf, class_id) per region left of x=100
        self.near_detections = None
        # A page-level detection scored 0.6, which a higher OSB confidence drops
        self.weak_detection = None
        # Optional page-level SFX detection (class 2) ignored by caption_boxes_only
        self.page_sfx = None
        self.page_confidences = []
        self.near_confidences = []

    def detect_outside_text(
        self,
        *args,
        confidence=0.5,
        narration_confidence=None,
        caption_boxes_only=False,
        log_info=True,
        **kwargs,
    ):
        from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK, CLASS_SFX_TEXT

        narr_conf = confidence if narration_confidence is None else narration_confidence
        self.page_confidences.append((confidence, narr_conf))
        # Keep YOLO_BOX as narration when caption_boxes_only is enabled so baseline
        # page-level narration stays present in caption-only recovery tests.
        base_cls = CLASS_NARRATION_BLOCK if caption_boxes_only else CLASS_SFX_TEXT
        eff_conf = narr_conf if caption_boxes_only else confidence
        found = [(np.array(YOLO_BOX, np.float32), 0.8, base_cls)]
        if self.weak_detection is not None and eff_conf <= 0.6:
            found.append((np.array(self.weak_detection, np.float32), 0.6, base_cls))
        if self.page_sfx is not None and not caption_boxes_only and confidence <= 0.5:
            found.append((np.array(self.page_sfx, np.float32), 0.5, CLASS_SFX_TEXT))
        return found

    def get_text_masks(self, *args, **kwargs):
        return [], None

    def detect_text_near(self, image_cv, boxes, confidence, narration_confidence=None):
        self.near_confidences.append((confidence, narration_confidence))
        self.near_calls += [tuple(box) for box in boxes]
        out = []
        for b in boxes:
            if b[0] >= 100:
                out.append([])
                continue
            if self.near_detections is not None:
                out.append(
                    [
                        (det or tuple(float(c) for c in b), conf, cls_id)
                        for det, conf, cls_id in self.near_detections
                    ]
                )
            else:
                out.append(
                    [
                        (
                            self.near_detection or tuple(float(c) for c in b),
                            0.7,
                            self.near_class_id,
                        )
                    ]
                )
        return out


@pytest.fixture
def recovery(patched, monkeypatch):
    patched(_FakeInpainter(), _FakeManager())
    detector = _FakeOsbDetector()
    monkeypatch.setattr(otp, "OutsideTextDetector", lambda **kwargs: detector)

    def run(
        letters=MISSED_LETTERS,
        near=None,
        weak=None,
        near_class_id=2,
        near_detections=None,
        page_sfx=None,
        **settings,
    ):
        detector.near_detection = near
        detector.near_class_id = near_class_id
        detector.near_detections = near_detections
        detector.weak_detection = weak
        detector.page_sfx = page_sfx
        config = MangaTranslatorConfig()
        config.device = torch.device("cuda")  # never used by the fakes
        config.outside_text.enabled = True
        config.outside_text.inpainting_method = "lama_manga"
        config.translation.resize_method = "none"
        for name, value in settings.items():
            section, field = name.split(".")
            setattr(getattr(config, section), field, value)
        work = otp.prepare_outside_text_work(
            _missed_text_page(letters),
            config,
            "page.png",
            "PNG",
            bubble_data=[{"bbox": list(BUBBLE_BOX)}],
            text_free_boxes=[],
        )
        run.last_work = work
        boxes = [tuple(int(c) for c in b) for b, _, _ in work.raw_outside_text_results]
        return boxes, detector.near_calls

    run.detector = detector
    run.last_work = None
    return run


def test_text_the_osb_model_missed_is_recovered_from_the_glyph_map(recovery):
    boxes, near_calls = recovery()

    # Only the letters outside every bubble and OSB box are checked, as one group
    assert near_calls == [(50, 200, 94, 220)]
    assert boxes == [YOLO_BOX, (50, 200, 94, 220)]


def test_recovered_words_of_one_caption_become_one_region(recovery):
    # Two words, a word space apart: too far for the letters to group as one region
    second_word = [(90, 200, 102, 220), (106, 200, 118, 220)]
    letters = MISSED_LETTERS[:2] + second_word

    boxes, near_calls = recovery(letters=letters, near=(45.0, 195.0, 125.0, 225.0))

    assert near_calls == [(50, 200, 78, 220), (90, 200, 118, 220)]
    assert boxes == [YOLO_BOX, (50, 200, 118, 220)]


@pytest.mark.parametrize(
    "settings",
    [
        {"outside_text.recover_missed_text": False},
        {
            "outside_text.caption_boxes_only": True,
            "outside_text.recover_missed_text": False,
        },
        {"cleaning.text_segmentation": False},
    ],
)
def test_missed_text_recovery_is_skipped(recovery, settings):
    boxes, near_calls = recovery(**settings)

    assert near_calls == []
    assert boxes == [YOLO_BOX]


def test_caption_boxes_only_recovers_missed_narration_text(recovery):
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK

    boxes, near_calls = recovery(
        near_class_id=CLASS_NARRATION_BLOCK,
        **{"outside_text.caption_boxes_only": True},
    )

    assert near_calls == [(50, 200, 94, 220)]
    assert boxes == [YOLO_BOX, (50, 200, 94, 220)]
    assert [item["osb_type"] for item in recovery.last_work.outside_text_data] == [
        "narration",
        "narration",
    ]


def test_caption_boxes_only_ignores_sfx_and_sfx_winning_recoveries(recovery):
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK, CLASS_SFX_TEXT

    boxes, near_calls = recovery(
        near_detections=[
            (None, 0.85, CLASS_SFX_TEXT),
            (None, 0.55, CLASS_NARRATION_BLOCK),
        ],
        **{"outside_text.caption_boxes_only": True},
    )

    assert near_calls == [(50, 200, 94, 220)]
    assert boxes == [YOLO_BOX]


def test_caption_boxes_only_excludes_page_level_sfx_from_recovery(recovery):
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK

    boxes, near_calls = recovery(
        near_class_id=CLASS_NARRATION_BLOCK,
        page_sfx=(50, 200, 94, 220),
        **{"outside_text.caption_boxes_only": True},
    )

    assert recovery.detector.page_confidences == [(0.35, 0.45), (0.35, 0.45)]
    assert near_calls == []
    assert boxes == [YOLO_BOX]


WEAK_TEXT = (50, 200, 94, 220)  # where MISSED_LETTERS are


def test_text_a_raised_osb_confidence_drops_is_not_recovered(recovery):
    # The page model saw it and scored it 0.6, so the user's 0.8 rejected it
    boxes, near_calls = recovery(weak=WEAK_TEXT, **{"outside_text.sfx_confidence": 0.8})

    assert recovery.detector.page_confidences == [(0.8, 0.45), (0.35, 0.45)]
    assert near_calls == []
    assert boxes == [YOLO_BOX]


def test_default_osb_confidence_runs_one_page_pass(recovery):
    boxes, near_calls = recovery(weak=WEAK_TEXT)

    assert recovery.detector.page_confidences == [(0.35, 0.45)]
    assert near_calls == []  # the weak detection is kept, so nothing is left to recover
    assert boxes == [YOLO_BOX, WEAK_TEXT]


def test_text_the_page_model_never_saw_is_still_recovered_at_a_raised_confidence(
    recovery,
):
    boxes, near_calls = recovery(
        **{
            "outside_text.sfx_confidence": 0.7,
            "outside_text.narration_confidence": 0.75,
        }
    )

    assert near_calls == [(50, 200, 94, 220)]
    assert len(recovery.detector.near_confidences) == 1
    sfx_near, narr_near = recovery.detector.near_confidences[0]
    assert sfx_near > otp.OSB_RECOVERY_CONFIDENCE
    assert narr_near > otp.OSB_RECOVERY_NARRATION_CONFIDENCE
    assert boxes == [YOLO_BOX, (50, 200, 94, 220)]


def test_recovered_text_carries_confirming_rfdetr_class(recovery):
    from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK

    boxes, _ = recovery(near_class_id=CLASS_NARRATION_BLOCK)

    assert boxes == [YOLO_BOX, (50, 200, 94, 220)]
    assert [item["osb_type"] for item in recovery.last_work.outside_text_data] == [
        "sfx",
        "narration",
    ]


def test_censor_bar_guard_masks_tilted_parallel_bars_and_preserves_adjacent_sfx():
    # Synthetic white manga page with 4 parallel tilted solid-black censor bars
    # crossed by a thin 2 px pen line, plus an adjacent SFX stroke on the left.
    img = np.full((600, 600, 3), 255, dtype=np.uint8)
    angle_deg = -22.0
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    # Draw 4 parallel bars (160x22 px) spaced 44 px apart perpendicular to the bar axis
    for k in range(4):
        cx = 320 + k * (-sin_a * 44.0)
        cy = 180 + k * (cos_a * 44.0)
        hw, hh = 80.0, 11.0
        pts = np.array(
            [
                [cx - hw * cos_a + hh * sin_a, cy - hw * sin_a - hh * cos_a],
                [cx + hw * cos_a + hh * sin_a, cy + hw * sin_a - hh * cos_a],
                [cx + hw * cos_a - hh * sin_a, cy + hw * sin_a + hh * cos_a],
                [cx - hw * cos_a - hh * sin_a, cy - hw * sin_a + hh * cos_a],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], (0, 0, 0))
    # Thin pen line crossing the bars
    cv2.line(img, (200, 100), (420, 420), (0, 0, 0), 2)
    # Adjacent SFX stroke well to the left of the bars
    cv2.putText(img, "SFX", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)

    mask = otp.detect_censor_bar_mask(img)
    assert mask[180, 320]  # center of bar 0 is masked
    assert mask[180 + int(3 * cos_a * 44), 320 - int(3 * sin_a * 44)]  # bar 3 masked
    assert not mask[250, 90]  # adjacent SFX is NOT masked
    assert not mask[110, 207]  # thin pen line away from bars is NOT masked

    # PageGlyphMap with exclude_mask zeroes out censor bars in get() and lama_mask()
    glyph_prob = np.zeros((600, 600), dtype=np.float32)
    glyph_prob[mask] = 1.0
    glyph_prob[230:270, 60:150] = 1.0
    gmap = PageGlyphMap(
        Image.fromarray(img),
        upscale_boxes=False,
        enabled=True,
        prob=glyph_prob,
        exclude_mask=mask,
    )
    assert not (gmap.get()[mask] > 0.0).any()
    assert gmap.get()[250, 90] == pytest.approx(1.0)
    box_mask = np.zeros((600, 600), dtype=bool)
    box_mask[150:380, 50:420] = True
    lama = gmap.lama_mask(box_mask)
    assert not (lama & mask).any()
    assert lama[250, 90]


def test_zero_glyph_filter_drops_mid_conf_box_without_text_support(
    patched, monkeypatch
):
    # One real OSB box with glyphs, one mid-conf (0.40) false positive with zero glyphs,
    # and one high-conf (0.80) box with zero glyphs (preserved to stay conservative).
    class _StubDetector:
        def detect_outside_text(self, *args, **kwargs):
            return [
                (np.array([100.0, 100.0, 180.0, 140.0], dtype=np.float32), 0.45, 2),
                (np.array([220.0, 100.0, 270.0, 150.0], dtype=np.float32), 0.40, 2),
                (np.array([300.0, 100.0, 350.0, 150.0], dtype=np.float32), 0.80, 2),
            ]

        def detect_text_near(
            self, image_cv, boxes, confidence, narration_confidence=None
        ):
            return [[] for _ in boxes]

        def get_text_masks(self, *args, existing_results=None, **kwargs):
            return [], None

    patched(_FakeInpainter(), _FakeManager())
    monkeypatch.setattr(otp, "OutsideTextDetector", lambda **kwargs: _StubDetector())
    arr = np.full((300, 400, 3), 255, dtype=np.uint8)
    arr[115:125, 115:165] = 0  # dark stroke only in box 1
    page = Image.fromarray(arr)
    config = MangaTranslatorConfig()
    config.device = torch.device("cuda")
    config.outside_text.enabled = True
    config.outside_text.inpainting_method = "lama_manga"
    config.translation.resize_method = "none"

    work = otp.prepare_outside_text_work(page, config, "page.png", "PNG")
    boxes = [tuple(int(c) for c in b) for b, _, _ in work.raw_outside_text_results]
    assert boxes == [(100, 100, 180, 140), (300, 100, 350, 150)]


def test_prepare_outside_text_work_runs_post_recovery_sfx_merge_and_cover_fallback(
    patched, monkeypatch
):
    merged_calls = []

    class _StubDetector:
        def __init__(self, primary, cover):
            self._primary = primary
            self._cover = cover

        def detect_outside_text(self, *args, **kwargs):
            return list(self._primary)

        def detect_text_near(
            self, image_cv, boxes, confidence, narration_confidence=None
        ):
            return [
                [((float(b[0]), float(b[1]), float(b[2]), float(b[3])), 0.85, 2)]
                for b in boxes
            ]

        def merge_post_recovery_sfx(self, results, *args, **kwargs):
            merged_calls.append(len(results))
            if len(results) >= 2:
                xs0 = min(float(r[0][0]) for r in results)
                ys0 = min(float(r[0][1]) for r in results)
                xs1 = max(float(r[0][2]) for r in results)
                ys1 = max(float(r[0][3]) for r in results)
                return [(np.array([xs0, ys0, xs1, ys1], dtype=np.float32), 0.85, 2)]
            return results

        def detect_cover_fallback_text(self, *args, **kwargs):
            return list(self._cover)

        def get_text_masks(self, *args, existing_results=None, **kwargs):
            return [], None

    patched(_FakeInpainter(), _FakeManager())
    arr = np.full((300, 400, 3), 255, dtype=np.uint8)
    arr[40:60, 40:100] = 0  # primary SFX
    arr[40:60, 120:180] = 0  # recovered SFX
    page = Image.fromarray(arr)
    config = MangaTranslatorConfig()
    config.device = torch.device("cuda")
    config.outside_text.enabled = True
    config.outside_text.inpainting_method = "lama_manga"
    config.translation.resize_method = "none"

    # Case 1: primary + recovered SFX get merged post-recovery
    primary = [(np.array([35.0, 35.0, 105.0, 65.0], dtype=np.float32), 0.60, 2)]
    monkeypatch.setattr(
        otp, "OutsideTextDetector", lambda **kwargs: _StubDetector(primary, [])
    )
    work = otp.prepare_outside_text_work(page, config, "page.png", "PNG")
    assert merged_calls == [2]
    assert len(work.raw_outside_text_results) == 1

    # Case 2: zero-OSB single-panel cover triggers fallback when recovery finds nothing
    cover_box = [(np.array([35.0, 35.0, 185.0, 65.0], dtype=np.float32), 0.18, 1)]
    stub_cover = _StubDetector([], cover_box)
    stub_cover.detect_text_near = (
        lambda image_cv, boxes, confidence, narration_confidence=None: [
            [] for _ in boxes
        ]
    )
    monkeypatch.setattr(otp, "OutsideTextDetector", lambda **kwargs: stub_cover)
    work2 = otp.prepare_outside_text_work(
        page, config, "page.png", "PNG", bubble_data=[], panels=[(0, 0, 400, 300)]
    )
    assert work2 is not None
    assert len(work2.raw_outside_text_results) == 1
    assert tuple(int(c) for c in work2.raw_outside_text_results[0][0]) == (
        35,
        35,
        185,
        65,
    )
