from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from core.caching import UnifiedCache
from core.image.detection import (
    OVERLAP_NUDGE_INSET_RATIO,
    _pad_parent_mask_with_uncovered_boxes,
    _remove_contained_boxes,
    _split_overlap_zone_with_box_diagonal,
    _split_overlap_zone_with_line,
    detect_panels,
    detect_speech_bubbles,
)
from core.ml.model_manager import ModelType
from core.ml.rfdetr_layout import (
    CLASS_FRAME,
    CLASS_NARRATION_BLOCK,
    CLASS_SFX_TEXT,
    CLASS_SPEECH_BUBBLE,
    RFDETRComicLayoutDetector,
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


def test_rfdetr_detector_caps_oversized_input_to_resolution_and_rescales():
    import core.image.detection as det_mod

    mask_small = np.zeros((100, 100), dtype=bool)
    mask_small[25:75, 10:60] = True

    class FakePredictor:
        def __init__(self):
            self.seen_sizes = []

        def predict(self, image, threshold=0.35, include_source_image=False):
            self.seen_sizes.append(image.size)
            return SimpleNamespace(
                xyxy=np.array([[10.0, 25.0, 60.0, 75.0]], dtype=np.float32),
                confidence=np.array([0.85], dtype=np.float32),
                class_id=np.array([CLASS_SPEECH_BUBBLE], dtype=np.int64),
                mask=mask_small[None, ...],
            )

    predictor = FakePredictor()
    detector = RFDETRComicLayoutDetector(
        predictor=predictor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        resolution=100,
    )

    result = detector.predict(Image.new("RGB", (200, 400), "white"), threshold=0.35)

    assert predictor.seen_sizes == [(100, 100)]
    assert result.orig_shape == (400, 200)
    assert result.xyxy.tolist() == [[20.0, 100.0, 120.0, 300.0]]
    assert result.masks is not None and result.masks.shape == (1, 100, 100)

    extracted = det_mod._extract_layout_mask(result, 0)
    assert extracted is not None
    assert extracted.shape == (400, 200)
    assert extracted.dtype == np.uint8
    assert extracted[200, 70] == 255
    assert extracted[10, 10] == 0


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

    class FakeLayout:
        def predict(self, image, threshold=0.45):
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array(
                    [
                        [10.0, 10.0, 190.0, 100.0],
                        [12.0, 12.0, 188.0, 99.0],
                        [10.0, 110.0, 190.0, 195.0],
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.90, 0.70, 0.85], dtype=np.float32),
                class_id=np.array(
                    [CLASS_FRAME, CLASS_FRAME, CLASS_FRAME], dtype=np.int64
                ),
                masks=None,
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: FakeLayout(),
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


def test_get_detection_metadata_raises_on_out_of_bounds_index():
    from core.image.detection import _get_detection_metadata

    layout = RFDETRComicLayoutDetector._from_arrays(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([CLASS_SPEECH_BUBBLE], dtype=np.int64),
        masks=None,
        orig_shape=(100, 100),
        min_confidence=0.45,
    )
    with pytest.raises(IndexError):
        _get_detection_metadata("primary", 5, layout, None, 0.35)


def test_detect_speech_bubbles_propagates_secondary_rtdetr_and_sam_failures(
    monkeypatch,
):
    import core.image.detection as det_mod

    mask_a = np.zeros((200, 200), dtype=bool)
    mask_a[20:100, 20:100] = True

    class FakeLayout:
        def predict(self, image, threshold=0.45):
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array([[20.0, 20.0, 100.0, 100.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([CLASS_SPEECH_BUBBLE], dtype=np.int64),
                masks=np.stack([mask_a], axis=0),
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: FakeLayout(),
        load_rtdetr_conjoined_bubble=lambda: (_ for _ in ()).throw(
            RuntimeError("rtdetr broken")
        ),
        load_sam2=lambda verbose=False: (_ for _ in ()).throw(
            RuntimeError("sam2 broken")
        ),
    )
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: UnifiedCache())

    page = Image.new("RGB", (200, 200), "white")
    with pytest.raises(RuntimeError, match="rtdetr broken"):
        detect_speech_bubbles(
            image_path=det_mod.Path("page.png"),
            confidence=0.45,
            device=torch.device("cpu"),
            seg_model="rfdetr",
            conjoined_detection=True,
            image_override=page,
        )

    with pytest.raises(RuntimeError, match="sam2 broken"):
        detect_speech_bubbles(
            image_path=det_mod.Path("page.png"),
            confidence=0.45,
            device=torch.device("cpu"),
            seg_model="sam2",
            conjoined_detection=False,
            image_override=page,
        )


def test_detect_panels_drops_thin_edge_sliver_false_positives(monkeypatch):
    import core.image.detection as det_mod

    class FakeLayout:
        def predict(self, image, threshold=0.45):
            return RFDETRComicLayoutDetector._from_arrays(
                xyxy=np.array(
                    [
                        [10.0, 10.0, 190.0, 180.0],
                        [0.0, 198.0, 200.0, 200.0],  # 2 px tall bottom sliver
                        [0.0, 0.0, 10.0, 200.0],  # 10 px wide side sliver
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.92, 0.65, 0.70], dtype=np.float32),
                class_id=np.array(
                    [CLASS_FRAME, CLASS_FRAME, CLASS_FRAME], dtype=np.int64
                ),
                masks=None,
                orig_shape=(image.height, image.width),
                min_confidence=threshold,
            )

    manager = SimpleNamespace(
        model_paths={ModelType.RFDETR_COMIC_LAYOUT: "models/layout.safetensors"},
        load_rfdetr_comic_layout=lambda token=None, verbose=False: FakeLayout(),
    )
    monkeypatch.setattr(det_mod, "get_model_manager", lambda: manager)
    monkeypatch.setattr(det_mod, "get_cache", lambda: UnifiedCache())

    panels = detect_panels(
        image_path=det_mod.Path("page.png"),
        confidence=0.45,
        image_override=Image.new("RGB", (200, 200), "white"),
    )

    assert panels == [(10, 10, 190, 180)]


def test_infer_positional_encoding_size_supports_v1_and_v2_checkpoints():
    from core.ml.rfdetr_layout import (
        _POSITION_EMBEDDINGS_KEY,
        RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE,
        _infer_positional_encoding_size,
    )

    assert (
        _infer_positional_encoding_size(
            {_POSITION_EMBEDDINGS_KEY: torch.empty(1, 4097, 384)}
        )
        == 64
    )
    assert (
        _infer_positional_encoding_size(
            {_POSITION_EMBEDDINGS_KEY: torch.empty(1, 5185, 384)}
        )
        == 72
    )
    assert (
        _infer_positional_encoding_size({})
        == RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE
    )


def test_split_overlap_zone_uses_soft_text_midpoint_when_text_boxes_slightly_overlap():
    box_a = [261.5, 373.7, 454.9, 713.4]
    box_b = [261.0, 663.6, 390.2, 809.9]
    text_a = [[294.6, 419.9, 414.8, 678.5]]
    text_b = [[294.8, 673.9, 349.3, 790.6]]

    overlap_mask = np.zeros((850, 500), dtype=bool)
    overlap_mask[664:714, 262:391] = True

    mask_a, mask_b = _split_overlap_zone_with_box_diagonal(
        overlap_mask,
        box_a,
        box_b,
        text_boxes_a=text_a,
        text_boxes_b=text_b,
        group_arrangement="vertical",
    )

    assert mask_a[665, 320] and not mask_b[665, 320]
    assert mask_b[685, 320] and not mask_a[685, 320]
    ya = np.where(mask_a)[0]
    yb = np.where(mask_b)[0]
    assert 673 <= int(ya.max()) <= 679
    assert 673 <= int(yb.min()) <= 679


def test_split_overlap_zone_geometric_fallback_insets_out_of_bounds_center_midpoint():
    box_a = [261.5, 373.7, 454.9, 713.4]
    box_b = [261.0, 663.6, 390.2, 809.9]

    overlap_mask = np.zeros((850, 500), dtype=bool)
    overlap_mask[664:714, 262:391] = True

    mask_a, mask_b = _split_overlap_zone_with_box_diagonal(
        overlap_mask,
        box_a,
        box_b,
        text_boxes_a=None,
        text_boxes_b=None,
        group_arrangement="vertical",
    )

    total = int(overlap_mask.sum())
    assert int(mask_a.sum()) >= total * OVERLAP_NUDGE_INSET_RATIO
    assert int(mask_b.sum()) >= total * OVERLAP_NUDGE_INSET_RATIO


def test_split_overlap_zone_soft_text_split_rejects_nested_or_heavily_overlapping_text():
    box_a = [261.5, 373.7, 454.9, 713.4]
    box_b = [261.0, 663.6, 390.2, 809.9]
    text_a = [[294.6, 419.9, 414.8, 678.5]]
    text_b = [[294.8, 673.9, 349.3, 790.6]]

    overlap_mask = np.zeros((850, 500), dtype=bool)
    overlap_mask[664:714, 262:391] = True

    center_a = ((box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0)
    center_b = ((box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0)
    ox0, oy0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ox1 = min(box_a[2], box_b[2])
    oy1 = min(box_a[3], box_b[3])
    mid_x = float(np.clip((center_a[0] + center_b[0]) / 2.0, ox0, ox1))

    result = _split_overlap_zone_with_line(
        overlap_mask,
        center_a,
        center_b,
        (mid_x, oy0),
        (mid_x, oy1),
        text_boxes_a=text_a,
        text_boxes_b=text_b,
        require_text_safe_split=True,
        allow_text_overlap=True,
    )

    assert result is None
