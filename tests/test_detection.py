import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from core.caching import UnifiedCache
from core.image.detection import (
    _pad_parent_mask_with_uncovered_boxes,
    _remove_contained_boxes,
    detect_panels,
    detect_speech_bubbles,
)
from core.ml.model_manager import ModelType, get_model_manager
from core.ml.rfdetr_layout import (
    CLASS_FRAME,
    CLASS_NARRATION_BLOCK,
    CLASS_SFX_TEXT,
    CLASS_SPEECH_BUBBLE,
    RFDETR_COMIC_LAYOUT_CLASS_NAMES,
    RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE,
    RFDETR_COMIC_LAYOUT_RESOLUTION,
    RFDETRComicLayoutDetector,
    build_rfdetr_comic_layout_predictor,
    detect_comic_layout,
    resolve_rfdetr_inference_dtype,
)
from core.ml.rtdetr_adapter import RTDetrYOLOAdapter


def test_conjoined_child_box_is_padded_only_when_parent_mask_barely_covers_it():
    parent = np.zeros((100, 200), np.uint8)
    cv2.ellipse(parent, (50, 50), (40, 40), 0, 0, 360, 255, -1)
    covered_box = [10, 10, 90, 90]
    uncovered_box = [120, 10, 190, 90]

    padded = _pad_parent_mask_with_uncovered_boxes(
        parent, [covered_box, uncovered_box], 100, 200
    )

    assert padded[50, 50]
    assert not padded[12, 12]
    assert padded[50, 150]


def test_near_duplicate_boxes_keep_the_earlier_higher_confidence_one():
    boxes = torch.tensor(
        [
            [10.0, 10.0, 110.0, 110.0],
            [11.0, 11.0, 111.0, 111.0],
            [20.0, 20.0, 40.0, 40.0],
        ]
    )

    _, kept = _remove_contained_boxes(boxes, [("secondary", i) for i in range(3)])

    assert kept == [("secondary", 0)]


def test_rfdetr_inference_dtype_uses_fp16_on_accelerators_and_fp32_on_cpu():
    assert resolve_rfdetr_inference_dtype("cuda") is torch.float16
    assert resolve_rfdetr_inference_dtype("cuda:0") is torch.float16
    assert resolve_rfdetr_inference_dtype("mps") is torch.float16
    assert resolve_rfdetr_inference_dtype("cpu") is torch.float32


def test_build_rfdetr_predictor_enforces_resolution_1056_and_fp16(
    monkeypatch, tmp_path
):
    import safetensors.torch as st

    captured = {}

    class FakeInnerModel:
        def load_state_dict(self, state, strict=True):
            captured["state"] = state
            captured["strict"] = strict

    class FakeBase:
        def __init__(self, **kwargs):
            captured["init_kwargs"] = kwargs
            self.model = SimpleNamespace(model=FakeInnerModel(), class_names=None)

        def inference(self, *, compile=True, batch_size=1, dtype=torch.float32):
            captured["inference_kwargs"] = {
                "compile": compile,
                "batch_size": batch_size,
                "dtype": dtype,
            }
            captured["class_names"] = list(self.model.class_names)
            return SimpleNamespace(tag="predictor")

    monkeypatch.setitem(
        sys.modules, "rfdetr", SimpleNamespace(RFDETRSeg2XLarge=FakeBase)
    )
    monkeypatch.setattr(st, "load_file", lambda path, device="cpu": {"w": path})

    weights = tmp_path / "model.safetensors"
    detector = build_rfdetr_comic_layout_predictor(weights, torch.device("cuda"))

    assert captured["init_kwargs"] == {
        "pretrain_weights": None,
        "num_classes": 4,
        "resolution": RFDETR_COMIC_LAYOUT_RESOLUTION,
        "positional_encoding_size": RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE,
        "device": "cuda",
    }
    assert captured["strict"] is True
    assert captured["class_names"] == list(RFDETR_COMIC_LAYOUT_CLASS_NAMES)
    assert captured["inference_kwargs"] == {
        "compile": False,
        "batch_size": 1,
        "dtype": torch.float16,
    }
    assert detector.dtype is torch.float16
    assert detector.resolution == 1056


def test_rfdetr_detector_clips_boxes_sorts_by_confidence_and_filters():
    mask0 = np.zeros((100, 80), dtype=bool)
    mask0[10:20, 10:20] = True
    mask1 = np.zeros((100, 80), dtype=bool)
    mask1[30:50, 20:40] = True

    class FakePredictor:
        def __init__(self):
            self.calls = []

        def predict(self, image, threshold=0.45, include_source_image=False):
            self.calls.append((image.size, threshold, include_source_image))
            return SimpleNamespace(
                xyxy=np.array(
                    [[-5.0, -2.0, 95.0, 120.0], [10.0, 20.0, 40.0, 50.0]],
                    dtype=np.float32,
                ),
                confidence=np.array([0.45, 0.90], dtype=np.float32),
                class_id=np.array(
                    [CLASS_SFX_TEXT, CLASS_SPEECH_BUBBLE], dtype=np.int64
                ),
                mask=np.stack([mask0, mask1], axis=0),
            )

    predictor = FakePredictor()
    detector = RFDETRComicLayoutDetector(
        predictor=predictor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        resolution=1056,
    )

    result = detector.predict(Image.new("RGB", (80, 100), "white"), threshold=0.45)

    assert predictor.calls[0][0] == (80, 100)
    assert predictor.calls[0][2] is False
    assert result.class_id.tolist() == [CLASS_SPEECH_BUBBLE, CLASS_SFX_TEXT]
    assert result.confidence.tolist() == pytest.approx([0.90, 0.45])
    assert result.xyxy.tolist() == [[10.0, 20.0, 40.0, 50.0], [0.0, 0.0, 80.0, 100.0]]
    assert result.masks is not None and result.masks[0, 35, 25]
    bubbles = result.filter(class_ids=(CLASS_SPEECH_BUBBLE,), min_confidence=0.5)
    assert len(bubbles) == 1
    assert bubbles.class_id.tolist() == [CLASS_SPEECH_BUBBLE]


def test_detect_comic_layout_reuses_shared_cache_and_reruns_below_floor():
    calls = []

    class FakeDetector:
        def predict(self, image, threshold=0.45):
            calls.append(threshold)
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array(
                    [
                        [1.0, 2.0, 20.0, 30.0],
                        [5.0, 6.0, 40.0, 50.0],
                        [0.0, 0.0, 80.0, 90.0],
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.80, 0.50, 0.15], dtype=np.float32),
                class_id=np.array(
                    [CLASS_SPEECH_BUBBLE, CLASS_NARRATION_BLOCK, CLASS_FRAME],
                    dtype=np.int64,
                ),
                masks=None,
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    fake_detector = FakeDetector()
    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: fake_detector,
    )
    cache = UnifiedCache()
    img = Image.new("RGB", (80, 100), "white")

    first = detect_comic_layout(img, manager, cache, confidence=0.45)
    second = detect_comic_layout(img, manager, cache, confidence=0.60)
    third = detect_comic_layout(img, manager, cache, confidence=0.10)

    assert calls == [0.25, 0.10]
    assert first.class_id.tolist() == [CLASS_SPEECH_BUBBLE, CLASS_NARRATION_BLOCK]
    assert second.class_id.tolist() == [CLASS_SPEECH_BUBBLE]
    assert third.class_id.tolist() == [
        CLASS_SPEECH_BUBBLE,
        CLASS_NARRATION_BLOCK,
        CLASS_FRAME,
    ]


def test_detect_speech_bubbles_uses_rfdetr_with_ogkalu_conjoined_and_fallback(
    monkeypatch,
):
    import core.image.detection as det_mod

    parent_mask = np.zeros((200, 200), dtype=bool)
    parent_mask[20:100, 10:150] = True
    narration_mask = np.zeros((200, 200), dtype=bool)
    narration_mask[130:180, 10:100] = True

    class FakeLayoutDetector:
        def __init__(self):
            self.calls = 0

        def predict(self, image, threshold=0.45):
            self.calls += 1
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array(
                    [
                        [10.0, 20.0, 150.0, 100.0],
                        [10.0, 130.0, 100.0, 180.0],
                        [150.0, 150.0, 190.0, 190.0],
                        [0.0, 0.0, 200.0, 200.0],
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.90, 0.85, 0.80, 0.75], dtype=np.float32),
                class_id=np.array(
                    [
                        CLASS_SPEECH_BUBBLE,
                        CLASS_NARRATION_BLOCK,
                        CLASS_SFX_TEXT,
                        CLASS_FRAME,
                    ],
                    dtype=np.int64,
                ),
                masks=np.stack(
                    [parent_mask, narration_mask, narration_mask, narration_mask],
                    axis=0,
                ),
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    class FakeOgkalu:
        def __init__(self):
            self.names = {0: "bubble", 1: "text_bubble", 2: "text_free"}

        def __call__(self, _image_cv, conf=0.35, device=None, verbose=False, imgsz=640):
            # - Two child bubbles inside primary (conjoined split)
            # - One high-conf missed bubble outside (0.95 >= 0.45 -> must be rescued)
            # - One low-conf bubble outside (0.40 < 0.45 -> must NOT be rescued)
            # - One bubble overlapping RF-DETR narration_block (must NOT hijack narration)
            # - Two text_bubble boxes for text-safe splitting
            # - One text_free overlapping primary (must NOT drop primary)
            xyxy = torch.tensor(
                [
                    [12.0, 22.0, 82.0, 98.0],
                    [78.0, 22.0, 148.0, 98.0],
                    [160.0, 10.0, 195.0, 45.0],
                    [160.0, 60.0, 195.0, 95.0],
                    [10.0, 130.0, 100.0, 180.0],
                    [20.0, 30.0, 65.0, 85.0],
                    [95.0, 30.0, 140.0, 85.0],
                    [10.0, 20.0, 150.0, 100.0],
                ],
                dtype=torch.float32,
            )
            confs = torch.tensor(
                [0.9, 0.88, 0.95, 0.40, 0.96, 0.9, 0.9, 0.95], dtype=torch.float32
            )
            cls = torch.tensor([0, 0, 0, 0, 0, 1, 1, 2], dtype=torch.float32)
            from core.ml.rtdetr_adapter import _RTDetrBoxes

            return [
                SimpleNamespace(
                    boxes=_RTDetrBoxes(xyxy=xyxy, conf=confs, cls=cls),
                    names=self.names,
                )
            ]

    layout_detector = FakeLayoutDetector()
    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: layout_detector,
        load_rtdetr_conjoined_bubble=lambda: FakeOgkalu(),
    )
    cache = UnifiedCache()
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: cache)

    page = Image.new("RGB", (200, 200), "white")
    detections, text_free = detect_speech_bubbles(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        device=torch.device("cpu"),
        seg_model="rfdetr",
        conjoined_detection=True,
        conjoined_confidence=0.35,
        image_override=page,
    )

    assert len(detections) == 3
    assert {d["bbox"] for d in detections} == {
        (12, 22, 82, 98),
        (78, 22, 148, 98),
        (160, 10, 195, 45),
    }
    assert all(d["sam_mask"].shape == (200, 200) for d in detections)
    assert all(np.any(d["sam_mask"] > 0) for d in detections)
    assert text_free == [[10.0, 130.0, 100.0, 180.0]]

    # Panel detection reuses the cached RF-DETR layout pass with zero extra forward calls
    panels = detect_panels(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        device=torch.device("cpu"),
        image_override=page,
    )
    assert panels == [(0, 0, 200, 200)]
    assert layout_detector.calls == 1


def test_detect_speech_bubbles_rescues_missed_bubble_when_rfdetr_finds_none(
    monkeypatch,
):
    import core.image.detection as det_mod
    from core.ml.rtdetr_adapter import _RTDetrBoxes

    class EmptyLayoutDetector:
        def predict(self, image, threshold=0.45):
            return RFDETRComicLayoutDetector._from_arrays(
                None, None, None, None, orig_shape=(image.height, image.width)
            )

    class SingleBubbleOgkalu:
        def __init__(self):
            self.names = {0: "bubble", 1: "text_bubble", 2: "text_free"}

        def __call__(self, _image_cv, conf=0.35, device=None, verbose=False, imgsz=640):
            return [
                SimpleNamespace(
                    boxes=_RTDetrBoxes(
                        xyxy=torch.tensor([[30.0, 40.0, 120.0, 110.0]]),
                        conf=torch.tensor([0.92]),
                        cls=torch.tensor([0.0]),
                    ),
                    names=self.names,
                )
            ]

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: (
            EmptyLayoutDetector()
        ),
        load_rtdetr_conjoined_bubble=lambda: SingleBubbleOgkalu(),
    )
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: UnifiedCache())

    detections, text_free = detect_speech_bubbles(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        device=torch.device("cpu"),
        seg_model="rfdetr",
        conjoined_detection=True,
        conjoined_confidence=0.35,
        image_override=Image.new("RGB", (200, 200), "white"),
    )

    assert [d["bbox"] for d in detections] == [(30, 40, 120, 110)]
    assert text_free == []


def test_rtdetr_boxes_are_clipped_to_the_image_like_yolo():
    class FakeProcessor:
        def __call__(self, **_kwargs):
            return {"pixel_values": torch.zeros(1)}

        def post_process_object_detection(self, *_args, **_kwargs):
            return [
                {
                    "boxes": torch.tensor([[-2.4, -1.0, 50.0, 130.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ]

    class FakeModel:
        training = False
        config = SimpleNamespace(id2label={0: "bubble"})

        def eval(self):
            pass

        def __call__(self, **_kwargs):
            return None

    adapter = RTDetrYOLOAdapter(FakeModel(), FakeProcessor(), torch.device("cpu"))

    boxes = adapter(np.zeros((120, 80, 3), np.uint8))[0].boxes

    assert boxes.xyxy.tolist() == [[0.0, 0.0, 50.0, 120.0]]


def test_rtdetr_conjoined_download_skips_onnx_files(monkeypatch, tmp_path):
    import core.ml.model_manager as mm

    manager = get_model_manager()
    hf_info = manager.model_hf_repos[ModelType.RTDETR_CONJOINED_BUBBLE]
    ignore_patterns = hf_info.get("ignore_patterns", [])
    assert "*.onnx" in ignore_patterns
    assert "onnx/*" in ignore_patterns

    captured = {}

    def fake_ensure_hf_repo(repo_id, target_dir, **kwargs):
        captured["repo_id"] = repo_id
        captured["target_dir"] = target_dir
        captured["ignore_patterns"] = kwargs.get("ignore_patterns")
        return tmp_path

    class FakeModel:
        config = SimpleNamespace(id2label={0: "bubble"})

        def to(self, *args, **kwargs):
            captured["to_args"] = args
            captured["to_kwargs"] = kwargs
            return self

        def eval(self):
            return self

    monkeypatch.setattr(manager, "_ensure_hf_repo", fake_ensure_hf_repo)
    monkeypatch.setattr(
        mm.RTDetrImageProcessor, "from_pretrained", staticmethod(lambda _p: object())
    )
    monkeypatch.setattr(
        mm.RTDetrV2ForObjectDetection,
        "from_pretrained",
        staticmethod(lambda _p: FakeModel()),
    )

    previous = manager.models.get(ModelType.RTDETR_CONJOINED_BUBBLE)
    manager.models[ModelType.RTDETR_CONJOINED_BUBBLE] = None
    try:
        adapter = manager.load_rtdetr_conjoined_bubble()
        assert isinstance(adapter, RTDetrYOLOAdapter)
        assert captured["repo_id"] == "ogkalu/comic-text-and-bubble-detector"
        assert captured["ignore_patterns"] == ignore_patterns
        expected_dtype = (
            torch.float16 if manager.device.type in ("cuda", "mps") else torch.float32
        )
        assert captured["to_kwargs"]["dtype"] is expected_dtype
    finally:
        manager.models[ModelType.RTDETR_CONJOINED_BUBBLE] = previous


def test_rtdetr_adapter_casts_inputs_to_fp16_and_postprocesses_in_fp32():
    seen = {}

    class FakeProcessor:
        def __call__(self, **_kwargs):
            return {"pixel_values": torch.ones((1, 3, 4, 4), dtype=torch.float32)}

        def post_process_object_detection(self, outputs, **_kwargs):
            seen["post_logits_dtype"] = outputs.logits.dtype
            seen["post_boxes_dtype"] = outputs.pred_boxes.dtype
            return [
                {
                    "boxes": torch.tensor([[10.0, 20.0, 50.0, 60.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ]

    class FakeFP16Model:
        training = False
        dtype = torch.float16
        config = SimpleNamespace(id2label={0: "bubble"})

        def eval(self):
            pass

        def __call__(self, pixel_values, **_kwargs):
            seen["input_dtype"] = pixel_values.dtype
            return SimpleNamespace(
                logits=torch.ones((1, 1, 1), dtype=torch.float16),
                pred_boxes=torch.ones((1, 1, 4), dtype=torch.float16),
            )

    adapter = RTDetrYOLOAdapter(FakeFP16Model(), FakeProcessor(), torch.device("cpu"))
    boxes = adapter(np.zeros((100, 100, 3), np.uint8))[0].boxes

    assert seen["input_dtype"] is torch.float16
    assert seen["post_logits_dtype"] is torch.float32
    assert seen["post_boxes_dtype"] is torch.float32
    assert boxes.xyxy.dtype is torch.float32


class _FakeLayoutCropModel:
    """Finds fixed page-space (box, conf, cls_id) detections translated into each crop."""

    def __init__(self, page_detections):
        self.page_detections = page_detections  # (box, conf, cls_id) triples
        self.calls = []

    def predict(self, crop, threshold=0.45):
        h, w = (
            crop.shape[:2]
            if isinstance(crop, np.ndarray)
            else (crop.height, crop.width)
        )
        self.calls.append((h, w, threshold))
        ox, oy = getattr(crop, "origin", (0, 0))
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
    import core.image.ocr_detection as ocr

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: model,
    )
    monkeypatch.setattr(ocr, "get_model_manager", lambda: manager)
    monkeypatch.setattr(ocr, "get_cache", lambda: UnifiedCache())
    return ocr.OutsideTextDetector(device=torch.device("cpu"))


def test_text_near_boxes_reruns_rfdetr_on_padded_crops_without_near_crop_sizes(
    monkeypatch,
):
    import core.image.ocr_detection as ocr

    assert not hasattr(ocr, "NEAR_CROP_SIZES")

    image = np.zeros((1000, 1000, 3), np.uint8).view(_Page)
    near_first = (390, 395, 480, 450)
    # Include a speech_bubble right on top of the second region — must be ignored
    model = _FakeLayoutCropModel(
        [
            (near_first, 0.6, CLASS_SFX_TEXT),
            ((300, 300, 340, 330), 0.9, CLASS_SFX_TEXT),
            ((695, 695, 725, 725), 0.95, CLASS_SPEECH_BUBBLE),
        ]
    )
    detector = _detector_with(model, monkeypatch)

    found = detector.detect_text_near(
        image, [(400, 400, 500, 440), (700, 700, 720, 720)], confidence=0.2
    )

    # Three pads (0.25, 0.5, 1.5 of the long side, at least 48 px) around each region,
    # single pass per unique crop (the small second region clamps all 3 pads to 48 px)
    assert len(model.calls) == 4
    assert [(h, w) for h, w, _ in model.calls[:3]] == [
        (136, 196),
        (140, 200),
        (340, 400),
    ]
    assert model.calls[3][:2] == (116, 116)
    assert found == [[((390.0, 395.0, 480.0, 450.0), pytest.approx(0.6))] * 3, []]


def test_text_near_boxes_drops_weak_detections(monkeypatch):
    image = np.zeros((1000, 1000, 3), np.uint8).view(_Page)
    weak = _FakeLayoutCropModel([((400, 400, 500, 440), 0.1, CLASS_SFX_TEXT)])

    found = _detector_with(weak, monkeypatch).detect_text_near(
        image, [(400, 400, 500, 440)], 0.2
    )

    assert found == [[]]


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
    assert [tuple(b.tolist()) for b, _ in all_osb] == [
        (120.0, 10.0, 220.0, 70.0),
        (10.0, 120.0, 80.0, 170.0),
    ]
    assert [tuple(b.tolist()) for b, _ in caption_only] == [
        (120.0, 10.0, 220.0, 70.0),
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

    assert [tuple(b.tolist()) for b, _ in results] == [(140.0, 20.0, 220.0, 80.0)]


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

    assert [tuple(b.tolist()) for b, _ in results] == [(20.0, 20.0, 100.0, 100.0)]


def test_detect_outside_text_log_info_false_suppresses_info_logs(monkeypatch):
    import core.image.ocr_detection as ocr_mod

    model = _FakeLayoutCropModel([((10, 10, 80, 60), 0.85, CLASS_SFX_TEXT)])
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (200, 200), "white")

    logged = []
    monkeypatch.setattr(
        ocr_mod,
        "log_message",
        lambda msg, verbose=False, always_print=False: logged.append(
            (msg, always_print)
        ),
    )

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        log_info=False,
    )

    assert [tuple(b.tolist()) for b, _ in results] == [(10.0, 10.0, 80.0, 60.0)]
    assert not any(always_print for _, always_print in logged)
    assert not any(
        "Running RF-DETR OSB text detection" in msg or "outside text regions" in msg
        for msg, _ in logged
    )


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

    by_box = {tuple(b.tolist()): conf for b, conf in results}
    assert len(by_box) == 2
    assert (782.0, 540.0, 826.0, 600.0) in by_box
    assert by_box[(751.0, 576.0, 812.0, 660.0)] == pytest.approx(0.60)


def test_detect_outside_text_merges_three_way_split_sfx_transitively(monkeypatch):
    model = _FakeLayoutCropModel(
        [
            ((100, 600, 400, 800), 0.99, CLASS_FRAME),
            ((156, 650, 195, 702), 0.63, CLASS_SFX_TEXT),
            ((198, 673, 219, 705), 0.45, CLASS_SFX_TEXT),
            ((226, 700, 273, 730), 0.52, CLASS_SFX_TEXT),
            ((154, 648, 275, 732), 0.34, CLASS_SFX_TEXT),
        ]
    )
    detector = _detector_with(model, monkeypatch)
    page = Image.new("RGB", (500, 900), "white")

    results = detector.detect_outside_text(
        "page.png",
        confidence=0.45,
        image_override=page,
        existing_bubbles=[],
        panels=[(100, 600, 400, 800)],
    )

    assert len(results) == 1
    assert tuple(results[0][0].tolist()) == (156.0, 650.0, 273.0, 730.0)
    assert results[0][1] == pytest.approx(0.63)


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

    boxes = {tuple(b.tolist()) for b, _ in results}
    assert boxes == {
        (100.0, 100.0, 195.0, 180.0),
        (210.0, 130.0, 260.0, 180.0),
    }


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

    boxes = {tuple(b.tolist()) for b, _ in results}
    assert boxes == {
        (100.0, 10.0, 180.0, 120.0),
        (120.0, 100.0, 240.0, 280.0),
        (310.0, 20.0, 380.0, 80.0),
        (370.0, 50.0, 430.0, 110.0),
    }


def test_rfdetr_detector_drops_out_of_range_background_class_id():
    mask0 = np.ones((40, 40), dtype=bool)
    mask1 = np.zeros((40, 40), dtype=bool)

    result = RFDETRComicLayoutDetector._from_arrays(
        xyxy=np.array([[1, 1, 20, 20], [5, 5, 30, 30]], dtype=np.float32),
        confidence=np.array([0.85, 0.90], dtype=np.float32),
        class_id=np.array([CLASS_SPEECH_BUBBLE, 4], dtype=np.int64),
        masks=np.stack([mask0, mask1], axis=0),
        orig_shape=(40, 40),
        min_confidence=0.25,
    )

    assert len(result) == 1
    assert result.class_id.tolist() == [CLASS_SPEECH_BUBBLE]
    assert result.masks is not None and result.masks.shape == (1, 40, 40)


def test_detect_panels_deduplicates_overlapping_frames(monkeypatch):
    import core.image.detection as det_mod

    model = _FakeLayoutCropModel(
        [
            ((10, 10, 190, 100), 0.90, CLASS_FRAME),
            ((12, 12, 188, 99), 0.70, CLASS_FRAME),
            ((10, 110, 190, 195), 0.85, CLASS_FRAME),
        ]
    )
    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: model,
    )
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: UnifiedCache())

    panels = detect_panels(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        image_override=Image.new("RGB", (200, 200), "white"),
    )

    assert panels == [(10, 10, 190, 100), (10, 110, 190, 195)]


def test_synthetic_conjoined_groups_union_rfdetr_masks_when_sam_disabled(monkeypatch):
    import core.image.detection as det_mod

    # Two overlapping primary bubbles forming a synthetic conjoined group; their RF-DETR
    # masks are circles/ellipses that leave the outer corners of the union bbox empty.
    mask_a = np.zeros((200, 200), dtype=bool)
    cv2.circle(mask_a.view(np.uint8), (60, 100), 40, 1, -1)
    mask_b = np.zeros((200, 200), dtype=bool)
    cv2.circle(mask_b.view(np.uint8), (110, 100), 40, 1, -1)

    class FakeLayout:
        def predict(self, image, threshold=0.45):
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array(
                    [[20.0, 60.0, 100.0, 140.0], [70.0, 60.0, 150.0, 140.0]],
                    dtype=np.float32,
                ),
                confidence=np.array([0.92, 0.88], dtype=np.float32),
                class_id=np.array(
                    [CLASS_SPEECH_BUBBLE, CLASS_SPEECH_BUBBLE], dtype=np.int64
                ),
                masks=np.stack([mask_a, mask_b], axis=0),
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: FakeLayout(),
    )
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: UnifiedCache())

    detections, _ = detect_speech_bubbles(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        device=torch.device("cpu"),
        seg_model="rfdetr",
        conjoined_detection=False,
        image_override=Image.new("RGB", (200, 200), "white"),
    )

    assert len(detections) == 2
    combined = (detections[0]["sam_mask"] > 0) | (detections[1]["sam_mask"] > 0)
    # Corner (22, 62) is inside the union bbox [20, 60, 150, 140] but outside both circles;
    # a rectangular fallback would mark it foreground, whereas unioning RF-DETR masks won't.
    assert not combined[62, 22]
    assert combined[100, 60] and combined[100, 110]


def test_text_near_boxes_skips_degenerate_empty_regions(monkeypatch):
    image = np.zeros((100, 100, 3), np.uint8).view(_Page)
    model = _FakeLayoutCropModel([])
    detector = _detector_with(model, monkeypatch)

    found = detector.detect_text_near(image, [(200, 200, 210, 210)], confidence=0.2)

    assert found == [[]]
    assert model.calls == []
