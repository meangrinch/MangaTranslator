from __future__ import annotations

import logging
import threading
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from utils.logging import log_message

RFDETR_COMIC_LAYOUT_REPO_ID = "meangrinch/rfdetr-seg-2xlarge-comic-layout"
RFDETR_COMIC_LAYOUT_WEIGHTS_FILENAME = "model.safetensors"
RFDETR_COMIC_LAYOUT_RESOLUTION = 1056
RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE = 72
_POSITION_EMBEDDINGS_KEY = "backbone.0.encoder.encoder.embeddings.position_embeddings"
RFDETR_COMIC_LAYOUT_CLASS_NAMES: tuple[str, ...] = (
    "speech_bubble",
    "narration_block",
    "sfx_text",
    "frame",
)

CLASS_SPEECH_BUBBLE = 0
CLASS_NARRATION_BLOCK = 1
CLASS_SFX_TEXT = 2
CLASS_FRAME = 3

# Shared floor for page-level cached inference so bubbles, panels, and OSB reuse one pass
DEFAULT_LAYOUT_CACHE_FLOOR = 0.25


def resolve_rfdetr_inference_dtype(device: torch.device | str) -> torch.dtype:
    """Return FP16 on accelerators (never BF16) and FP32 on CPU.

    Pure BF16 postprocessing quantizes RF-DETR box coordinates to 4-8 px steps,
    costing ~5 Box AP; FP16 matches FP32 precision at virtually the same speed.
    """
    dev = torch.device(device)
    if dev.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32


@dataclass(frozen=True)
class LayoutDetections:
    """Normalized comic layout predictions for a single image or crop."""

    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    masks: np.ndarray | None
    orig_shape: tuple[int, int]
    class_names: tuple[str, ...] = RFDETR_COMIC_LAYOUT_CLASS_NAMES

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def filter(
        self,
        class_ids: Iterable[int] | None = None,
        min_confidence: float = 0.0,
    ) -> LayoutDetections:
        """Return a subset matching `class_ids` and `confidence >= min_confidence`."""
        n = len(self)
        if n == 0:
            return self

        keep = self.confidence >= float(min_confidence)
        if class_ids is not None:
            allowed = np.asarray(tuple(class_ids), dtype=np.int64)
            keep &= np.isin(self.class_id, allowed)

        if keep.all():
            return self

        return LayoutDetections(
            xyxy=self.xyxy[keep],
            confidence=self.confidence[keep],
            class_id=self.class_id[keep],
            masks=self.masks[keep] if self.masks is not None else None,
            orig_shape=self.orig_shape,
            class_names=self.class_names,
        )

    def class_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self.class_names):
            return self.class_names[cls_id]
        return str(cls_id)

    def extract_mask(self, index: int) -> np.ndarray | None:
        """Return the 0/255 uint8 mask for detection `index` at `orig_shape`."""
        if self.masks is None or index < 0 or index >= len(self.masks):
            return None
        mask_u8 = np.asarray(self.masks[index], dtype=np.uint8) * 255
        orig_h, orig_w = self.orig_shape
        if mask_u8.shape[:2] != (orig_h, orig_w):
            resized = cv2.resize(
                mask_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            return np.where(resized >= 128, np.uint8(255), np.uint8(0))
        return mask_u8


class RFDETRComicLayoutDetector:
    """Wrapper around an owned RF-DETR-Seg 2XLarge inference snapshot."""

    def __init__(
        self,
        predictor: Any,
        device: torch.device,
        dtype: torch.dtype,
        resolution: int = RFDETR_COMIC_LAYOUT_RESOLUTION,
        class_names: tuple[str, ...] = RFDETR_COMIC_LAYOUT_CLASS_NAMES,
    ):
        self.predictor = predictor
        self.device = device
        self.dtype = dtype
        self.resolution = resolution
        self.class_names = tuple(class_names)
        self._predict_lock = threading.Lock()

    def predict(
        self,
        source: Image.Image | np.ndarray,
        threshold: float = 0.35,
    ) -> LayoutDetections:
        """Run RF-DETR-Seg inference and return clipped, confidence-sorted detections."""
        image_pil, orig_h, orig_w = self._to_pil(source)
        # RF-DETR always runs at (resolution, resolution) internally, but postprocess()
        # upsamples every kept mask to the input size in FP32 on GPU. Pre-resizing
        # oversized pages (e.g. tall manhwa strips) caps GPU/pinned-RAM mask allocations
        # without losing encoder detail; bubble masks are upsampled on demand in extract_mask().
        res = self.resolution
        scale_x = 1.0
        scale_y = 1.0
        predict_image = image_pil
        if orig_h * orig_w > res * res:
            predict_image = Image.fromarray(
                cv2.resize(
                    np.asarray(image_pil),
                    (res, res),
                    interpolation=cv2.INTER_LINEAR,
                )
            )
            scale_x = orig_w / float(res)
            scale_y = orig_h / float(res)

        # rfdetr filters with strict `scores > threshold`; nudge down so exact matches survive
        query_threshold = max(0.0, float(threshold) - 1e-6)
        with self._predict_lock:
            raw = self.predictor.predict(
                predict_image,
                threshold=query_threshold,
                include_source_image=False,
            )
        xyxy = getattr(raw, "xyxy", None)
        if xyxy is not None and len(xyxy) > 0 and (scale_x != 1.0 or scale_y != 1.0):
            xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4).copy()
            xyxy[:, 0::2] *= scale_x
            xyxy[:, 1::2] *= scale_y
        confidence = getattr(raw, "confidence", None)
        class_id = getattr(raw, "class_id", None)
        masks = getattr(raw, "mask", None)
        return self._from_arrays(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            masks=masks,
            orig_shape=(orig_h, orig_w),
            min_confidence=float(threshold),
            class_names=self.class_names,
        )

    @staticmethod
    def _from_arrays(
        xyxy: np.ndarray | None,
        confidence: np.ndarray | None,
        class_id: np.ndarray | None,
        masks: np.ndarray | None,
        orig_shape: tuple[int, int],
        min_confidence: float = 0.0,
        class_names: tuple[str, ...] = RFDETR_COMIC_LAYOUT_CLASS_NAMES,
    ) -> LayoutDetections:
        orig_h, orig_w = orig_shape
        if xyxy is None or len(xyxy) == 0:
            return LayoutDetections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                confidence=np.empty((0,), dtype=np.float32),
                class_id=np.empty((0,), dtype=np.int64),
                masks=None,
                orig_shape=(orig_h, orig_w),
                class_names=class_names,
            )

        boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4).copy()
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(orig_w))
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(orig_h))

        confs = (
            np.asarray(confidence, dtype=np.float32).reshape(-1)
            if confidence is not None
            else np.ones((boxes.shape[0],), dtype=np.float32)
        )
        cls_ids = (
            np.asarray(class_id, dtype=np.int64).reshape(-1)
            if class_id is not None
            else np.zeros((boxes.shape[0],), dtype=np.int64)
        )
        masks_arr = np.asarray(masks, dtype=bool) if masks is not None else None

        keep = confs >= float(min_confidence)
        if class_names:
            # Drop the no-object/background logit slot (class_id == len(class_names))
            # which scalar-threshold rfdetr.predict() does not exclude.
            keep &= (cls_ids >= 0) & (cls_ids < len(class_names))
        if not keep.all():
            boxes = boxes[keep]
            confs = confs[keep]
            cls_ids = cls_ids[keep]
            if masks_arr is not None:
                masks_arr = masks_arr[keep]

        if len(confs) > 1:
            order = np.argsort(-confs, kind="stable")
            boxes = boxes[order]
            confs = confs[order]
            cls_ids = cls_ids[order]
            if masks_arr is not None:
                masks_arr = masks_arr[order]

        return LayoutDetections(
            xyxy=boxes,
            confidence=confs,
            class_id=cls_ids,
            masks=masks_arr,
            orig_shape=(orig_h, orig_w),
            class_names=class_names,
        )

    @staticmethod
    def _to_pil(source: Image.Image | np.ndarray) -> tuple[Image.Image, int, int]:
        if isinstance(source, Image.Image):
            image = source.convert("RGB") if source.mode != "RGB" else source
            w, h = image.size
            return image, h, w

        arr = np.asarray(source)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(arr)
        h, w = arr.shape[:2]
        return image, h, w


def _infer_positional_encoding_size(state_dict: dict[str, torch.Tensor]) -> int:
    """Infer DINOv2 patch-grid side length from `position_embeddings` (1 + side^2 tokens)."""
    pos_embed = state_dict.get(_POSITION_EMBEDDINGS_KEY)
    if pos_embed is not None and pos_embed.ndim >= 2 and pos_embed.shape[1] > 1:
        tokens = int(pos_embed.shape[1]) - 1
        side = round(tokens**0.5)
        if side * side == tokens:
            return side
    return RFDETR_COMIC_LAYOUT_POSITIONAL_ENCODING_SIZE


def build_rfdetr_comic_layout_predictor(
    weights_path: Path | str,
    device: torch.device | str,
) -> RFDETRComicLayoutDetector:
    """Instantiate RF-DETR-Seg 2XLarge comic layout model with FP16 GPU inference."""
    # rfdetr eagerly scripts training losses with torch.jit.script at import time
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*deprecated.*",
            category=FutureWarning,
        )
        from rfdetr import RFDETRSeg2XLarge
    from safetensors.torch import load_file

    dev = torch.device(device)
    inference_dtype = resolve_rfdetr_inference_dtype(dev)
    state_dict = load_file(str(weights_path), device="cpu")
    pos_enc_size = _infer_positional_encoding_size(state_dict)
    # Suppress expected random-init warnings while constructing the empty architecture
    # immediately before loading our strict safetensors checkpoint.
    rfdetr_logger = logging.getLogger("rf-detr")
    prev_log_level = rfdetr_logger.level
    try:
        rfdetr_logger.setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*pretrain_weights=None.*")
            base = RFDETRSeg2XLarge(
                pretrain_weights=None,
                num_classes=len(RFDETR_COMIC_LAYOUT_CLASS_NAMES),
                resolution=RFDETR_COMIC_LAYOUT_RESOLUTION,
                positional_encoding_size=pos_enc_size,
                device=str(dev),
            )
    finally:
        rfdetr_logger.setLevel(prev_log_level)
    base.model.model.load_state_dict(state_dict, strict=True)
    base.model.class_names = list(RFDETR_COMIC_LAYOUT_CLASS_NAMES)
    predictor = base.inference(compile=False, batch_size=1, dtype=inference_dtype)
    del base
    return RFDETRComicLayoutDetector(
        predictor=predictor,
        device=dev,
        dtype=inference_dtype,
        resolution=RFDETR_COMIC_LAYOUT_RESOLUTION,
    )


def detect_comic_layout(
    image_pil: Image.Image,
    model_manager: Any,
    cache: Any,
    confidence: float,
    *,
    token: str | None = None,
    verbose: bool = False,
) -> LayoutDetections:
    """Run (or reuse cached) full-page RF-DETR comic layout detection."""
    from core.ml.model_manager import ModelType

    model_path = str(model_manager.model_paths[ModelType.RFDETR_COMIC_LAYOUT])
    cache_key = cache.get_layout_cache_key(image_pil, model_path)
    cached = cache.get_layout_detection(cache_key)

    if cached is not None:
        cached_floor, cached_detections = cached
        if cached_floor <= float(confidence):
            log_message("  - Using cached RF-DETR layout detections", verbose=verbose)
            return cached_detections.filter(min_confidence=float(confidence))

    score_floor = min(float(confidence), DEFAULT_LAYOUT_CACHE_FLOOR)
    detector = model_manager.load_rfdetr_comic_layout(token=token, verbose=verbose)
    raw_detections = detector.predict(image_pil, threshold=score_floor)
    cache.set_layout_detection(
        cache_key, (score_floor, raw_detections), verbose=verbose
    )
    return raw_detections.filter(min_confidence=float(confidence))
