import os
import re
import unicodedata
from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.caching import get_cache
from core.device import get_best_device
from core.image.glyph_mask import (
    MIN_LETTER_AREA,
    REFERENCE_SHORT_SIDE,
    VERIFIED_LETTER_OVERLAP,
    _area_scale,
    group_glyphs,
    lama_box_margin,
)
from core.image.glyph_mask import (
    THRESHOLD as GLYPH_THRESHOLD,
)
from core.ml.model_manager import get_model_manager
from core.ml.rfdetr_layout import (
    CLASS_FRAME,
    CLASS_NARRATION_BLOCK,
    CLASS_SFX_TEXT,
    CLASS_SPEECH_BUBBLE,
    DEFAULT_LAYOUT_CACHE_FLOOR,
    detect_comic_layout,
)
from utils.exceptions import CancellationError, ImageProcessingError
from utils.logging import log_message

OSB_BUBBLE_MATCH_IOA_THRESHOLD = (
    0.2  # Minimum text-box overlap ratio for OSB assignment
)
TEXT_FREE_BUBBLE_IOA_THRESHOLD = (
    0.5  # Bubble treated as narration_block only with substantial overlap
)
OSB_CLASS_IDS = (CLASS_NARRATION_BLOCK, CLASS_SFX_TEXT)
CAPTION_ONLY_CLASS_IDS = (CLASS_NARRATION_BLOCK,)
# Split-SFX merging: RF-DETR sometimes splits one SFX across multiple queries while
# also emitting a lower-confidence spanning OSB detection in the same pass
SPLIT_SFX_SPAN_IOA_THRESHOLD = 0.7
# Max axis-normalized gap between two split pieces (dx / max_w, dy / max_h); keeps
# noisy wide spanning detections from fusing unrelated SFX or columns across art
SPLIT_SFX_MAX_SPAN_GAP_RATIO = 0.42
# Two non-overlapping wide horizontal boxes (w/h >= 1.6) stepped vertically by >= 65%
# of their height are distinct staggered SFX (e.g. repeated "THUD"), not one split line
SPLIT_SFX_WIDE_HORIZ_ASPECT = 1.6
SPLIT_SFX_STAGGER_CY_RATIO = 0.65
# Chromatic hue mismatch guard for Pass-1 merges on color pages
SPLIT_SFX_HUE_MIN_SHARE = 0.60
SPLIT_SFX_HUE_MIN_BG_LAB_DIST = 55.0
SPLIT_SFX_HUE_MAX_LAB_DIFF = 55.0
SPLIT_SFX_SPAN_FLOOR = 0.10
SPLIT_SFX_MAX_ROUNDS = 6
# Bloated superset guard in filter_nested_detections: drop a lower-confidence box
# >=1.5x larger than its enclosed higher-confidence child(ren) when its extra area
# outside padded children contains no meaningful SAM-TS-L glyph pixels.
BLOATED_SUPERSET_MIN_AREA_RATIO = 1.5
BLOATED_SUPERSET_CHILD_PAD_PX = 4
# Single-panel full-bleed cover fallback when page-level OSB + recovery find nothing
COVER_FALLBACK_MIN_CONFIDENCE = 0.12
COVER_FALLBACK_MIN_GLYPH_COVERAGE = 0.15
COVER_FALLBACK_MIN_TIGHT_GLYPH_PX = 400
# Rechecking a region on crops: the page-level pass misses text the model finds once
# the crop changes the scale it sees. Pads are shares of the region's long side
NEAR_CROP_PADS = (0.25, 0.5, 1.5)
NEAR_CROP_MIN_PAD = 48
# A detection belongs to the region when this share of either box lies in the other
NEAR_REGION_IN_DETECTION = 0.4
NEAR_DETECTION_IN_REGION = 0.3


class OutsideTextDetector:
    """Detects text outside speech bubbles to isolate SFX/captions from dialogue."""

    def __init__(
        self,
        device: torch.device | None = None,
        hf_token: str | None = None,
    ):
        """Initialize the outside text detector.

        Args:
            device: PyTorch device to use. Auto-detects if None.
            hf_token: Hugging Face token for gated repo access.
        """
        self.device = device if device is not None else get_best_device()
        self.hf_token = hf_token
        self.manager = get_model_manager()
        self.cache = get_cache()

    def boxes_overlap(self, box1, box2):
        """Check if two bounding boxes overlap (have non-zero intersection).

        Args:
            box1: Bounding box in [x_min, y_min, x_max, y_max] format.
            box2: Bounding box in [x_min, y_min, x_max, y_max] format.

        Returns:
            bool: True if boxes overlap, False otherwise.
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        return not (
            x1_max <= x2_min or x2_max <= x1_min or y1_max <= y2_min or y2_max <= y1_min
        )

    def box_intersection_area(self, box1, box2) -> float:
        """Return the intersection area between two xyxy boxes."""
        x_min = max(box1[0], box2[0])
        y_min = max(box1[1], box2[1])
        x_max = min(box1[2], box2[2])
        y_max = min(box1[3], box2[3])
        return max(0.0, x_max - x_min) * max(0.0, y_max - y_min)

    def box_area(self, box) -> float:
        """Return the area of an xyxy box."""
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    def point_in_box(self, point_x: float, point_y: float, box) -> bool:
        """Return True if a point lies inside an xyxy box."""
        return box[0] <= point_x <= box[2] and box[1] <= point_y <= box[3]

    def text_box_meaningfully_matches_bubble(self, text_box, bubble_box) -> bool:
        """Return True when a text box meaningfully belongs to a bubble box."""
        intersection = self.box_intersection_area(text_box, bubble_box)
        if intersection <= 0.0:
            return False

        text_area = self.box_area(text_box)
        if text_area <= 0.0:
            return False

        center_x = (text_box[0] + text_box[2]) / 2.0
        center_y = (text_box[1] + text_box[3]) / 2.0
        return (
            intersection / text_area >= OSB_BUBBLE_MATCH_IOA_THRESHOLD
            or self.point_in_box(center_x, center_y, bubble_box)
        )

    def box_is_inside(self, box1, box2, threshold=0.9):
        """Check if box1 is significantly contained inside box2 (IoA > threshold).

        Args:
            box1: Inner bounding box [x1, y1, x2, y2].
            box2: Outer bounding box [x1, y1, x2, y2].
            threshold: Intersection over Area threshold (default 0.9).

        Returns:
            bool: True if box1 is contained in box2, False otherwise.
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_w = max(0, inter_x_max - inter_x_min)
        inter_h = max(0, inter_y_max - inter_y_min)
        intersection = inter_w * inter_h

        area1 = (x1_max - x1_min) * (y1_max - y1_min)

        if area1 <= 0:
            return False

        ioa = intersection / area1
        return ioa > threshold

    def box_ioa(self, box_inner, box_outer) -> float:
        """IoA = intersection_area / area_of_inner_box."""
        area_inner = self.box_area(box_inner)
        if area_inner <= 0.0:
            return 0.0
        return self.box_intersection_area(box_inner, box_outer) / area_inner

    def bubble_is_text_free_region(self, bubble_box, text_box, text_free_boxes) -> bool:
        """Return True if, for `text_box`, a bubble box is really a text_free box.

        Requires real IoA overlap, not a one-pixel touch. Adjacent dialogue
        bubbles must still suppress in-bubble OSB text detections. Only text_free
        boxes the text belongs to count, so outside text caught in a bubble's box
        doesn't exempt the bubble's own text.
        """
        if not text_free_boxes:
            return False
        for tf_box in text_free_boxes:
            tf = list(map(float, tf_box[:4]))
            if not self.text_box_meaningfully_matches_bubble(text_box, tf):
                continue
            bubble = list(map(float, bubble_box[:4]))
            if (
                self.box_ioa(bubble, tf) > TEXT_FREE_BUBBLE_IOA_THRESHOLD
                or self.box_ioa(tf, bubble) > TEXT_FREE_BUBBLE_IOA_THRESHOLD
            ):
                return True
        return False

    @staticmethod
    def _normalize_bubble_mask(mask, img_h: int, img_w: int) -> np.ndarray | None:
        if mask is None:
            return None
        mask_np = np.asarray(mask)
        if mask_np.ndim == 3:
            mask_np = mask_np[..., 0]
        if mask_np.ndim != 2 or mask_np.shape != (img_h, img_w):
            return None
        return mask_np > 0

    @staticmethod
    def _bubble_mask_overlap(text_box, mask: np.ndarray) -> tuple[float, float, bool]:
        img_h, img_w = mask.shape
        x0 = max(0, min(img_w, round(float(text_box[0]))))
        y0 = max(0, min(img_h, round(float(text_box[1]))))
        x1 = max(0, min(img_w, round(float(text_box[2]))))
        y1 = max(0, min(img_h, round(float(text_box[3]))))
        if x1 <= x0 or y1 <= y0:
            return 0.0, 0.0, False
        box_area = float((x1 - x0) * (y1 - y0))
        overlap = float(np.count_nonzero(mask[y0:y1, x0:x1]))
        cx = round((float(text_box[0]) + float(text_box[2])) / 2.0)
        cy = round((float(text_box[1]) + float(text_box[3])) / 2.0)
        center_in_mask = bool(0 <= cx < img_w and 0 <= cy < img_h and mask[cy, cx])
        return overlap, box_area, center_in_mask

    def drop_in_bubble_detections(
        self, results, bubble_boxes, text_free_boxes, bubble_masks=None
    ):
        """Keep the OSB detections that don't belong to a speech bubble."""
        kept = []
        for result in results:
            bbox = result[0]
            best_bubble = None
            best_match = False
            best_intersection = 0.0
            for idx, bubble_box in enumerate(bubble_boxes):
                if not self.boxes_overlap(bbox, bubble_box):
                    continue
                if self.bubble_is_text_free_region(bubble_box, bbox, text_free_boxes):
                    continue
                mask = (
                    bubble_masks[idx]
                    if bubble_masks is not None and idx < len(bubble_masks)
                    else None
                )
                if mask is not None:
                    intersection, box_area, center_in_mask = self._bubble_mask_overlap(
                        bbox, mask
                    )
                    matched = (
                        box_area > 0.0
                        and intersection / box_area >= OSB_BUBBLE_MATCH_IOA_THRESHOLD
                    ) or center_in_mask
                else:
                    intersection = self.box_intersection_area(bbox, bubble_box)
                    matched = self.text_box_meaningfully_matches_bubble(
                        bbox, bubble_box
                    )
                if intersection > best_intersection:
                    best_intersection = intersection
                    best_bubble = bubble_box
                    best_match = matched
            if best_bubble is None or not best_match:
                kept.append(result)
        return kept

    @staticmethod
    def _result_confidence(result) -> float | None:
        if len(result) >= 2 and isinstance(result[1], (int, float)):
            return float(result[1])
        return None

    def _spans_separated_higher_conf_children(
        self, candidate, smaller_results: list
    ) -> bool:
        """True if `candidate` encloses >=2 higher-conf detections with a wide empty gap."""
        cand_conf = self._result_confidence(candidate)
        if cand_conf is None or len(smaller_results) < 2:
            return False
        cand_box = candidate[0]
        children = [
            res[0]
            for res in smaller_results
            if (conf := self._result_confidence(res)) is not None
            and conf > cand_conf
            and self.box_is_inside(res[0], cand_box)
        ]
        if len(children) < 2:
            return False

        # Connected components under the same axis-gap limit used for split-SFX merging
        visited = [False] * len(children)
        stack = [0]
        visited[0] = True
        while stack:
            cur = stack.pop()
            for nxt in range(len(children)):
                if (
                    not visited[nxt]
                    and self._axis_gap_ratio(children[cur], children[nxt])
                    <= SPLIT_SFX_MAX_SPAN_GAP_RATIO
                ):
                    visited[nxt] = True
                    stack.append(nxt)
        return not all(visited)

    def _is_bloated_superset_of_higher_conf_children(
        self,
        candidate,
        smaller_results: list,
        get_glyph_prob: Callable[[], np.ndarray | None] | None,
    ) -> bool:
        """True if `candidate` is a much larger lower-conf box whose area outside its
        padded higher-conf child(ren) contains no meaningful SAM-TS-L glyph pixels."""
        if get_glyph_prob is None or not smaller_results:
            return False
        cand_conf = self._result_confidence(candidate)
        if cand_conf is None:
            return False
        cand_box = candidate[0]
        children = [
            res[0]
            for res in smaller_results
            if (conf := self._result_confidence(res)) is not None
            and conf > cand_conf
            and self.box_is_inside(res[0], cand_box)
        ]
        if not children:
            return False
        if len(children) == 1 and self.box_area(
            cand_box
        ) < BLOATED_SUPERSET_MIN_AREA_RATIO * self.box_area(children[0]):
            return False
        glyph_prob = get_glyph_prob()
        if glyph_prob is None:
            return False
        img_h, img_w = glyph_prob.shape[:2]
        cx0 = max(0, min(img_w, int(np.floor(cand_box[0]))))
        cy0 = max(0, min(img_h, int(np.floor(cand_box[1]))))
        cx1 = max(0, min(img_w, int(np.ceil(cand_box[2]))))
        cy1 = max(0, min(img_h, int(np.ceil(cand_box[3]))))
        ch, cw = cy1 - cy0, cx1 - cx0
        if ch <= 0 or cw <= 0:
            return False
        pad = max(
            1,
            round(
                BLOATED_SUPERSET_CHILD_PAD_PX * min(img_w, img_h) / REFERENCE_SHORT_SIDE
            ),
        )
        children_mask = np.zeros((ch, cw), dtype=bool)
        padded_children_mask = np.zeros((ch, cw), dtype=bool)
        for child in children:
            x0 = max(0, min(cw, int(np.floor(child[0])) - cx0))
            y0 = max(0, min(ch, int(np.floor(child[1])) - cy0))
            x1 = max(0, min(cw, int(np.ceil(child[2])) - cx0))
            y1 = max(0, min(ch, int(np.ceil(child[3])) - cy0))
            if x1 > x0 and y1 > y0:
                children_mask[y0:y1, x0:x1] = True
                py0, py1 = max(0, y0 - pad), min(ch, y1 + pad)
                px0, px1 = max(0, x0 - pad), min(cw, x1 + pad)
                padded_children_mask[py0:py1, px0:px1] = True
        children_union_area = int(children_mask.sum())
        if (
            children_union_area == 0
            or ch * cw < BLOATED_SUPERSET_MIN_AREA_RATIO * children_union_area
        ):
            return False
        min_glyph_px = MIN_LETTER_AREA * (min(img_w, img_h) / REFERENCE_SHORT_SIDE) ** 2
        glyphs = glyph_prob[cy0:cy1, cx0:cx1] > GLYPH_THRESHOLD
        if int((glyphs & children_mask).sum()) < min_glyph_px:
            return False
        return int((glyphs & ~padded_children_mask).sum()) < min_glyph_px

    def filter_nested_detections(
        self,
        results,
        get_glyph_prob: Callable[[], np.ndarray | None] | None = None,
    ):
        """Remove detections fully contained in larger ones to avoid duplicates.

        Drops a larger lower-confidence box instead when it spans multiple
        well-separated higher-confidence detections (e.g. text columns or SFX
        framing artwork) or adds no meaningful glyph pixels outside its enclosed
        higher-confidence child(ren).

        Args:
            results: List of detection results (bbox, confidence, ...).
            get_glyph_prob: Optional lazy provider for the page SAM-TS-L map.

        Returns:
            list: Filtered results with nested detections removed.
        """
        if len(results) <= 1:
            return results

        glyph_prob_loaded = False
        glyph_prob_value: np.ndarray | None = None

        def cached_get_glyph_prob() -> np.ndarray | None:
            nonlocal glyph_prob_loaded, glyph_prob_value
            if not glyph_prob_loaded:
                glyph_prob_value = get_glyph_prob() if get_glyph_prob else None
                glyph_prob_loaded = True
            return glyph_prob_value

        # Prioritize larger detections to avoid removing important text
        def get_area(result):
            bbox = result[0]
            x_min, y_min, x_max, y_max = bbox
            return (x_max - x_min) * (y_max - y_min)

        sorted_results = sorted(results, key=get_area, reverse=True)
        filtered_results = []

        for idx, current_result in enumerate(sorted_results):
            current_bbox = current_result[0]
            if any(
                self.box_is_inside(current_bbox, kept[0]) for kept in filtered_results
            ):
                continue
            if self._spans_separated_higher_conf_children(
                current_result, sorted_results[idx + 1 :]
            ):
                continue
            if (
                get_glyph_prob is not None
                and self._is_bloated_superset_of_higher_conf_children(
                    current_result, sorted_results[idx + 1 :], cached_get_glyph_prob
                )
            ):
                continue
            filtered_results.append(current_result)

        return filtered_results

    def unload_models(self):
        """Unload OCR models via model manager to free GPU/CPU memory."""
        self.manager.unload_ocr_models()

    @staticmethod
    def _axis_gap_ratio(box1, box2) -> float:
        """Axis-normalized edge gap between two xyxy boxes (<= 0 when overlapping)."""
        dx = float(max(box1[0], box2[0]) - min(box1[2], box2[2]))
        dy = float(max(box1[1], box2[1]) - min(box1[3], box2[3]))
        max_w = max(1.0, float(box1[2] - box1[0]), float(box2[2] - box2[0]))
        max_h = max(1.0, float(box1[3] - box1[1]), float(box2[3] - box2[1]))
        return max(dx / max_w, dy / max_h)

    @staticmethod
    def _panel_index(box, panels) -> int | None:
        """Index of the smallest (innermost) panel containing `box`'s center, or None."""
        if not panels:
            return None
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        best_idx = None
        best_area = float("inf")
        for idx, panel in enumerate(panels):
            if panel[0] <= cx <= panel[2] and panel[1] <= cy <= panel[3]:
                area = (panel[2] - panel[0]) * (panel[3] - panel[1])
                if area < best_area:
                    best_area = area
                    best_idx = idx
        return best_idx

    @staticmethod
    def _is_staggered_horizontal_pair(box1, box2) -> bool:
        """True when two non-overlapping wide horizontal boxes sit on different baselines."""
        dx = float(max(box1[0], box2[0]) - min(box1[2], box2[2]))
        if dx <= 0.0:
            return False
        w1, h1 = float(box1[2] - box1[0]), float(box1[3] - box1[1])
        w2, h2 = float(box2[2] - box2[0]), float(box2[3] - box2[1])
        if min(h1, h2) <= 0.0:
            return False
        if (
            w1 / h1 < SPLIT_SFX_WIDE_HORIZ_ASPECT
            or w2 / h2 < SPLIT_SFX_WIDE_HORIZ_ASPECT
        ):
            return False
        cy_shift = abs(((box1[1] + box1[3]) - (box2[1] + box2[3])) / 2.0) / min(h1, h2)
        return cy_shift >= SPLIT_SFX_STAGGER_CY_RATIO

    @staticmethod
    def _sfx_box_chromatic_hue(
        image_rgb: np.ndarray, box, glyph_prob: np.ndarray
    ) -> np.ndarray | None:
        """Median LAB of a box's glyph cores if strongly colored and distinct from local bg."""
        img_h, img_w = image_rgb.shape[:2]
        x0 = max(0, min(img_w, int(box[0])))
        y0 = max(0, min(img_h, int(box[1])))
        x1 = max(0, min(img_w, int(box[2])))
        y1 = max(0, min(img_h, int(box[3])))
        if x1 <= x0 or y1 <= y0:
            return None
        letters = (glyph_prob[y0:y1, x0:x1] > GLYPH_THRESHOLD).astype(np.uint8)
        core = cv2.erode(letters, np.ones((3, 3), np.uint8)) > 0
        if core.sum() < 30:
            return None
        rgb = image_rgb[y0:y1, x0:x1]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        colored = core & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 60)
        if colored.sum() < SPLIT_SFX_HUE_MIN_SHARE * core.sum():
            return None
        hue_med = np.median(rgb[colored], axis=0).astype(np.uint8)
        hue_lab = cv2.cvtColor(np.uint8([[hue_med]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
            np.float32
        )
        bg_mask = letters == 0
        if bg_mask.sum() >= 30:
            bg_med = np.median(rgb[bg_mask], axis=0).astype(np.uint8)
            bg_lab = cv2.cvtColor(np.uint8([[bg_med]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
                np.float32
            )
            if float(np.linalg.norm(hue_lab - bg_lab)) < SPLIT_SFX_HUE_MIN_BG_LAB_DIST:
                return None
        return hue_lab

    def _filter_nested_after_merge(
        self,
        results: list,
        merged_members: dict[int, np.ndarray],
    ) -> list:
        """Drop boxes nested inside kept detections without letting a diagonal merge
        union's empty corners swallow unrelated boxes outside its merged members."""
        if len(results) <= 1:
            return results

        indexed = sorted(
            enumerate(results),
            key=lambda item: self.box_area(item[1][0]),
            reverse=True,
        )
        kept: list[tuple[int, object]] = []
        for orig_idx, current_result in indexed:
            current_bbox = current_result[0]
            current_area = self.box_area(current_bbox)
            is_nested = False
            for kept_idx, kept_result in kept:
                if not self.box_is_inside(current_bbox, kept_result[0]):
                    continue
                members = merged_members.get(kept_idx)
                if members is not None:
                    member_overlap = sum(
                        self.box_intersection_area(current_bbox, m) for m in members
                    )
                    if current_area <= 0.0 or member_overlap < 0.5 * current_area:
                        continue
                is_nested = True
                break
            if is_nested:
                continue
            kept.append((orig_idx, current_result))

        return [res for _, res in kept]

    def _merge_split_sfx_once(
        self,
        results: list,
        spanning_sfx_boxes: np.ndarray,
        panels: list | None = None,
        bubble_boxes: np.ndarray | None = None,
        get_glyph_prob: Callable[[], np.ndarray | None] | None = None,
        allow_glyph_overlap: bool = True,
        image_rgb: np.ndarray | None = None,
        pass2_min_pair_index: int | None = None,
    ) -> list:
        sfx_indices = [
            i for i, (_, _, cls_id) in enumerate(results) if cls_id == CLASS_SFX_TEXT
        ]
        if len(sfx_indices) < 2:
            return results

        panel_ids = {i: self._panel_index(results[i][0], panels) for i in sfx_indices}

        def same_panel(i: int, j: int) -> bool:
            pi, pj = panel_ids[i], panel_ids[j]
            return pi is None or pj is None or pi == pj

        parent = {i: i for i in sfx_indices}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        # Pass 1: cached RF-DETR spanning OSB detections
        glyph_prob_cache = None
        box_hues: dict[int, np.ndarray | None] = {}

        def hues_compatible(i: int, j: int) -> bool:
            nonlocal glyph_prob_cache
            if image_rgb is None or get_glyph_prob is None:
                return True
            if glyph_prob_cache is None:
                glyph_prob_cache = get_glyph_prob()
            if glyph_prob_cache is None:
                return True
            if i not in box_hues:
                box_hues[i] = self._sfx_box_chromatic_hue(
                    image_rgb, results[i][0], glyph_prob_cache
                )
            if j not in box_hues:
                box_hues[j] = self._sfx_box_chromatic_hue(
                    image_rgb, results[j][0], glyph_prob_cache
                )
            hi, hj = box_hues[i], box_hues[j]
            if hi is None and hj is None:
                return True
            if (hi is None) != (hj is None):
                return False
            return float(np.linalg.norm(hi - hj)) < SPLIT_SFX_HUE_MAX_LAB_DIFF

        if len(spanning_sfx_boxes) > 0:
            for a_pos, i in enumerate(sfx_indices):
                box_i = results[i][0]
                for j in sfx_indices[a_pos + 1 :]:
                    if find(i) == find(j) or not same_panel(i, j):
                        continue
                    box_j = results[j][0]
                    if (
                        self._axis_gap_ratio(box_i, box_j)
                        > SPLIT_SFX_MAX_SPAN_GAP_RATIO
                        or self._is_staggered_horizontal_pair(box_i, box_j)
                    ):
                        continue
                    for span in spanning_sfx_boxes:
                        if (
                            self.box_ioa(box_i, span) >= SPLIT_SFX_SPAN_IOA_THRESHOLD
                            and self.box_ioa(box_j, span)
                            >= SPLIT_SFX_SPAN_IOA_THRESHOLD
                        ):
                            if hues_compatible(i, j):
                                union(i, j)
                            break

        # Pass 2: overlapping same-panel SFX pairs sharing one SAM-TS-L glyph group
        # (round 0 only so inflated corners of diagonal round-1 unions cannot absorb
        # unrelated SFX that never overlapped the original boxes)
        overlapping_pairs = (
            [
                (i, j)
                for a_pos, i in enumerate(sfx_indices)
                for j in sfx_indices[a_pos + 1 :]
                if find(i) != find(j)
                and (
                    pass2_min_pair_index is None
                    or i >= pass2_min_pair_index
                    or j >= pass2_min_pair_index
                )
                and same_panel(i, j)
                and self.boxes_overlap(results[i][0], results[j][0])
            ]
            if allow_glyph_overlap
            else []
        )
        if overlapping_pairs and get_glyph_prob is not None:
            glyph_prob = get_glyph_prob()
            if glyph_prob is not None:
                h, w = glyph_prob.shape[:2]
                bubble_covered = np.zeros((h, w), dtype=bool)
                if bubble_boxes is not None:
                    for bb in bubble_boxes:
                        bx0 = max(0, min(w, int(bb[0])))
                        by0 = max(0, min(h, int(bb[1])))
                        bx1 = max(0, min(w, int(bb[2])))
                        by1 = max(0, min(h, int(bb[3])))
                        if bx1 > bx0 and by1 > by0:
                            bubble_covered[by0:by1, bx0:bx1] = True
                glyph_groups = group_glyphs(
                    (glyph_prob > GLYPH_THRESHOLD) & ~bubble_covered
                )
                for i, j in overlapping_pairs:
                    if find(i) == find(j) or not hues_compatible(i, j):
                        continue
                    box_i, box_j = results[i][0], results[j][0]
                    for group in glyph_groups:
                        # Require exclusive letters in both boxes so an unrelated box's
                        # corner overlap or containment does not absorb another SFX
                        has_i_only = False
                        has_j_only = False
                        for comp in group.components:
                            in_i = self.box_ioa(comp, box_i) > VERIFIED_LETTER_OVERLAP
                            in_j = self.box_ioa(comp, box_j) > VERIFIED_LETTER_OVERLAP
                            if in_i and not in_j:
                                has_i_only = True
                            elif in_j and not in_i:
                                has_j_only = True
                            if has_i_only and has_j_only:
                                union(i, j)
                                break
                        if find(i) == find(j):
                            break

        grouped: dict[int, list[int]] = {}
        for i in sfx_indices:
            grouped.setdefault(find(i), []).append(i)
        if all(len(members) == 1 for members in grouped.values()):
            return results

        merged_results = []
        merged_members: dict[int, np.ndarray] = {}
        emitted_roots: set[int] = set()
        for i, res in enumerate(results):
            if i not in parent:
                merged_results.append(res)
                continue
            root = find(i)
            if root in emitted_roots:
                continue
            emitted_roots.add(root)
            members = grouped[root]
            if len(members) == 1:
                merged_results.append(res)
                continue
            member_boxes = np.asarray(
                [results[m][0] for m in members], dtype=np.float32
            )
            union_box = np.array(
                [
                    member_boxes[:, 0].min(),
                    member_boxes[:, 1].min(),
                    member_boxes[:, 2].max(),
                    member_boxes[:, 3].max(),
                ],
                dtype=np.float32,
            )
            merged_conf = max(float(results[m][1]) for m in members)
            merged_members[len(merged_results)] = member_boxes
            merged_results.append((union_box, merged_conf, CLASS_SFX_TEXT))

        return self._filter_nested_after_merge(merged_results, merged_members)

    def merge_split_sfx_detections(
        self,
        results: list,
        spanning_sfx_boxes: np.ndarray,
        panels: list | None = None,
        bubble_boxes: np.ndarray | None = None,
        get_glyph_prob: Callable[[], np.ndarray | None] | None = None,
        verbose: bool = False,
        image_pil: Image.Image | None = None,
        pass2_min_pair_index: int | None = None,
    ) -> list:
        """Merge `sfx_text` detections that split a single SFX across multiple queries.

        Iterates to a fixed point so newly merged multi-character clusters can absorb
        adjacent spaced characters under the same spanning detection without relaxing
        the pairwise gap ratio.
        """
        image_rgb = (
            np.asarray(image_pil.convert("RGB")) if image_pil is not None else None
        )
        current = results
        for round_idx in range(SPLIT_SFX_MAX_ROUNDS):
            merged = self._merge_split_sfx_once(
                current,
                spanning_sfx_boxes,
                panels=panels,
                bubble_boxes=bubble_boxes,
                get_glyph_prob=get_glyph_prob,
                allow_glyph_overlap=round_idx == 0,
                image_rgb=image_rgb,
                pass2_min_pair_index=(pass2_min_pair_index if round_idx == 0 else None),
            )
            if len(merged) == len(current):
                break
            current = merged

        if len(current) < len(results):
            log_message(
                f"Merged {len(results) - len(current)} split SFX detection(s); "
                f"{len(current)} remaining",
                verbose=verbose,
            )
        return current

    def detect_outside_text(
        self,
        image_path: str,
        confidence: float = 0.35,
        verbose: bool = False,
        image_override: Image.Image | None = None,
        existing_bubbles: list | None = None,
        text_free_boxes: list | None = None,
        min_area_ignore_ratio: float = 0.0,
        caption_boxes_only: bool = False,
        panels: list | None = None,
        get_glyph_prob: Callable[[], np.ndarray | None] | None = None,
        log_info: bool = True,
        narration_confidence: float | None = None,
    ):
        """Detect non-dialogue text (`narration_block` and `sfx_text`) from RF-DETR layout.

        Args:
            image_path: Path to the input image.
            confidence: Confidence threshold for RF-DETR OSB detections.
            verbose: If True, logs intermediate steps.
            image_override: Optional PIL image to run on instead of loading from disk.
            existing_bubbles: Optional speech-bubble detections used to suppress in-bubble hits.
            text_free_boxes: Optional narration/caption boxes exempt from bubble suppression.
            min_area_ignore_ratio: Minimum area ratio used for logging filtered count.
            caption_boxes_only: When True, only target `narration_block` detections (caption boxes).

        Returns:
            list: Detected regions outside bubbles as (bbox, confidence, class_id).
        """
        if image_override is None and not os.path.exists(image_path):
            raise FileNotFoundError(f"Error: The file '{image_path}' was not found.")

        try:
            if image_override is not None:
                image_pil = (
                    image_override
                    if image_override.mode == "RGB"
                    else image_override.convert("RGB")
                )
            else:
                image_cv = cv2.imread(str(image_path))
                if image_cv is None:
                    raise ImageProcessingError(f"Could not read image at {image_path}")
                image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
            image_name = image_path if image_override is None else "override"
            log_message(
                f"Processing image: {image_name} ({image_pil.width}x{image_pil.height})",
                verbose=verbose,
            )
        except Exception as e:
            raise ImageProcessingError(f"Error loading image: {e}") from e

        provided_bubble_boxes = None
        provided_bubble_masks = None
        if existing_bubbles is not None:
            try:
                provided_bubble_boxes = []
                provided_bubble_masks = []
                for b in existing_bubbles:
                    bbox = b.get("bbox") if isinstance(b, dict) else b
                    if bbox is None or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = bbox
                    provided_bubble_boxes.append(
                        [float(x0), float(y0), float(x1), float(y1)]
                    )
                    sam_mask = b.get("sam_mask") if isinstance(b, dict) else None
                    provided_bubble_masks.append(
                        self._normalize_bubble_mask(
                            sam_mask, image_pil.height, image_pil.width
                        )
                    )
                if provided_bubble_boxes:
                    log_message(
                        f"Using {len(provided_bubble_boxes)} provided bubble boxes for OSB filtering",
                        verbose=verbose,
                    )
            except Exception as e:
                log_message(
                    f"Warning: Failed to parse provided bubbles: {e}. Falling back to RF-DETR bubbles.",
                    always_print=True,
                )
                provided_bubble_boxes = None
                provided_bubble_masks = None

        sfx_conf = float(confidence)
        narr_conf = (
            sfx_conf if narration_confidence is None else float(narration_confidence)
        )
        min_query_conf = narr_conf if caption_boxes_only else min(sfx_conf, narr_conf)
        if log_info:
            if caption_boxes_only:
                log_message(
                    "Using RF-DETR narration_block detections as OSB regions (caption-only mode)",
                    always_print=True,
                )
            else:
                log_message("Running RF-DETR OSB text detection...", always_print=True)

        floor_confidence = min(min_query_conf, DEFAULT_LAYOUT_CACHE_FLOOR)
        layout_floor = detect_comic_layout(
            image_pil,
            self.manager,
            self.cache,
            floor_confidence,
            token=self.hf_token,
            verbose=verbose,
        )

        if provided_bubble_boxes is not None:
            bubble_boxes_np = np.asarray(
                provided_bubble_boxes, dtype=np.float32
            ).reshape(-1, 4)
            bubble_masks = provided_bubble_masks
            # Bubbles passed from detect_speech_bubbles are already being processed as
            # speech bubbles, so do not exempt them via narration_block overlaps.
            exempt_narration_boxes = []
        else:
            bubble_layout = layout_floor.filter(
                class_ids=(CLASS_SPEECH_BUBBLE,), min_confidence=min_query_conf
            )
            bubble_boxes_np = bubble_layout.xyxy
            bubble_masks = (
                [
                    self._normalize_bubble_mask(
                        bubble_layout.extract_mask(i),
                        image_pil.height,
                        image_pil.width,
                    )
                    for i in range(len(bubble_layout))
                ]
                if bubble_layout.masks is not None
                else None
            )
            narration_layout = layout_floor.filter(
                class_ids=(CLASS_NARRATION_BLOCK,), min_confidence=narr_conf
            )
            exempt_narration_boxes = list(text_free_boxes) if text_free_boxes else []
            if len(narration_layout) > 0:
                exempt_narration_boxes.extend(narration_layout.xyxy)

        narr_osb = layout_floor.filter(
            class_ids=CAPTION_ONLY_CLASS_IDS, min_confidence=narr_conf
        )
        base_results = [
            (box.copy(), float(conf), int(cls_id))
            for box, conf, cls_id in zip(
                narr_osb.xyxy, narr_osb.confidence, narr_osb.class_id, strict=True
            )
        ]
        if not caption_boxes_only:
            sfx_osb = layout_floor.filter(
                class_ids=(CLASS_SFX_TEXT,), min_confidence=sfx_conf
            )
            base_results.extend(
                (box.copy(), float(conf), int(cls_id))
                for box, conf, cls_id in zip(
                    sfx_osb.xyxy, sfx_osb.confidence, sfx_osb.class_id, strict=True
                )
            )
            base_results.sort(key=lambda item: item[1], reverse=True)

        final_results = list(base_results)

        log_message("Filtering out nested detections...", verbose=verbose)
        before_nested_filter = len(final_results)
        final_results = self.filter_nested_detections(
            final_results, get_glyph_prob=get_glyph_prob
        )
        after_nested_filter = len(final_results)
        nested_removed = before_nested_filter - after_nested_filter
        log_message(
            f"Nested detections removed: {nested_removed}. Remaining detections: {after_nested_filter}.",
            verbose=verbose,
        )

        if len(bubble_boxes_np) > 0:
            log_message(
                "Filtering OCR results to keep text outside speech bubbles...",
                verbose=verbose,
            )
            filtered_results = self.drop_in_bubble_detections(
                final_results,
                bubble_boxes_np,
                exempt_narration_boxes,
                bubble_masks=bubble_masks,
            )
            filtered_out = len(final_results) - len(filtered_results)
            log_message(
                f"Filtered out {filtered_out} OCR results that meaningfully overlapped speech bubbles",
                verbose=verbose,
            )
            final_results = filtered_results

        if not caption_boxes_only and (
            sum(1 for _, _, cls_id in final_results if cls_id == CLASS_SFX_TEXT) >= 2
        ):
            effective_panels = (
                panels
                if panels is not None
                else layout_floor.filter(
                    class_ids=(CLASS_FRAME,), min_confidence=min_query_conf
                ).xyxy.tolist()
            )
            span_floor = min(floor_confidence, SPLIT_SFX_SPAN_FLOOR)
            span_layout = (
                layout_floor
                if span_floor >= floor_confidence
                else detect_comic_layout(
                    image_pil,
                    self.manager,
                    self.cache,
                    span_floor,
                    token=self.hf_token,
                    verbose=verbose,
                )
            )
            spanning_sfx_boxes = span_layout.filter(
                class_ids=OSB_CLASS_IDS, min_confidence=span_floor
            ).xyxy
            final_results = self.merge_split_sfx_detections(
                final_results,
                spanning_sfx_boxes,
                panels=effective_panels,
                bubble_boxes=bubble_boxes_np,
                get_glyph_prob=get_glyph_prob,
                verbose=verbose,
                image_pil=image_pil,
            )

        if log_info:
            found_count = len(final_results)
            min_ignore = max(0.0, min(0.05, min_area_ignore_ratio))
            if min_ignore > 0.0:
                image_area = float(image_pil.width * image_pil.height)
                ignored_count = sum(
                    1
                    for bbox, _, _ in final_results
                    if ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                    / max(1.0, image_area)
                    < min_ignore
                )
                found_count -= ignored_count

            log_message(f"Found {found_count} outside text regions", always_print=True)

        return final_results

    def merge_post_recovery_sfx(
        self,
        results: list,
        image_pil: Image.Image,
        *,
        panels: list | None = None,
        bubble_boxes: np.ndarray | None = None,
        get_glyph_prob: Callable[[], np.ndarray | None] | None = None,
        verbose: bool = False,
        recovered_start_index: int | None = None,
    ) -> list:
        """Re-run split-SFX merging after missed-text recovery appends new SFX boxes."""
        if sum(1 for _, _, cls_id in results if cls_id == CLASS_SFX_TEXT) < 2:
            return results
        image_rgb = image_pil if image_pil.mode == "RGB" else image_pil.convert("RGB")
        span_floor = min(DEFAULT_LAYOUT_CACHE_FLOOR, SPLIT_SFX_SPAN_FLOOR)
        span_layout = detect_comic_layout(
            image_rgb,
            self.manager,
            self.cache,
            span_floor,
            token=self.hf_token,
            verbose=verbose,
        )
        effective_panels = (
            panels
            if panels is not None
            else span_layout.filter(
                class_ids=(CLASS_FRAME,), min_confidence=0.45
            ).xyxy.tolist()
        )
        spanning_boxes = span_layout.filter(
            class_ids=OSB_CLASS_IDS, min_confidence=span_floor
        ).xyxy
        return self.merge_split_sfx_detections(
            results,
            spanning_boxes,
            panels=effective_panels,
            bubble_boxes=bubble_boxes,
            get_glyph_prob=get_glyph_prob,
            verbose=verbose,
            image_pil=image_rgb,
            pass2_min_pair_index=recovered_start_index,
        )

    def detect_cover_fallback_text(
        self,
        image_pil: Image.Image,
        glyph_prob: np.ndarray,
        *,
        verbose: bool = False,
    ) -> list:
        """Rescue low-confidence cover/title OSB detections confirmed by SAM-TS-L glyphs."""
        image_rgb = image_pil if image_pil.mode == "RGB" else image_pil.convert("RGB")
        floor = min(DEFAULT_LAYOUT_CACHE_FLOOR, SPLIT_SFX_SPAN_FLOOR)
        layout = detect_comic_layout(
            image_rgb,
            self.manager,
            self.cache,
            floor,
            token=self.hf_token,
            verbose=verbose,
        )
        osb_low = layout.filter(
            class_ids=OSB_CLASS_IDS, min_confidence=COVER_FALLBACK_MIN_CONFIDENCE
        )
        if len(osb_low) == 0:
            return []
        img_h, img_w = glyph_prob.shape[:2]
        glyph_mask = glyph_prob > GLYPH_THRESHOLD
        min_tight_px = COVER_FALLBACK_MIN_TIGHT_GLYPH_PX * _area_scale((img_w, img_h))
        pad = lama_box_margin((img_w, img_h))
        rescued = []
        for box, conf, cls_id in zip(
            osb_low.xyxy, osb_low.confidence, osb_low.class_id, strict=True
        ):
            x0 = max(0, int(box[0]))
            y0 = max(0, int(box[1]))
            x1 = min(img_w, int(box[2]))
            y1 = min(img_h, int(box[3]))
            if x1 <= x0 or y1 <= y0:
                continue
            sub_mask = glyph_mask[y0:y1, x0:x1]
            coverage = float(sub_mask.mean())
            if coverage >= COVER_FALLBACK_MIN_GLYPH_COVERAGE:
                rescued.append((box.copy(), float(conf), int(cls_id)))
            elif int(sub_mask.sum()) >= min_tight_px:
                cand_mask = np.zeros((img_h, img_w), dtype=bool)
                cand_mask[y0:y1, x0:x1] = sub_mask
                for group in group_glyphs(cand_mask):
                    gx0, gy0, gx1, gy1 = group.box
                    g_area = max(1, (gx1 - gx0) * (gy1 - gy0))
                    g_px = int(cand_mask[gy0:gy1, gx0:gx1].sum())
                    if (
                        g_px >= min_tight_px
                        and g_px / g_area >= COVER_FALLBACK_MIN_GLYPH_COVERAGE
                    ):
                        tight_box = np.array(
                            [
                                max(x0, gx0 - pad),
                                max(y0, gy0 - pad),
                                min(x1, gx1 + pad),
                                min(y1, gy1 + pad),
                            ],
                            dtype=box.dtype,
                        )
                        rescued.append((tight_box, float(conf), int(cls_id)))
        if not rescued:
            return []
        rescued = self.filter_nested_detections(
            rescued, get_glyph_prob=lambda: glyph_prob
        )
        log_message(
            f"Cover fallback rescued {len(rescued)} low-confidence OSB text region(s)",
            always_print=True,
            verbose=verbose,
        )
        return rescued

    def detect_text_near(
        self,
        image_cv: np.ndarray,
        boxes: list,
        confidence: float,
        narration_confidence: float | None = None,
    ) -> list[list[tuple[tuple[float, float, float, float], float, int]]]:
        """OSB text detections for each region, from padded crops around it using RF-DETR,
        as (page box, confidence, class_id) tuples.

        When a region yields multiple distinct crop scales, it must be confirmed on at
        least two scales including the widest context crop so tight-crop art/clothing
        hallucinations are filtered out.
        """
        sfx_conf = float(confidence)
        narr_conf = (
            sfx_conf if narration_confidence is None else float(narration_confidence)
        )
        query_conf = min(sfx_conf, narr_conf)
        detector = self.manager.load_rfdetr_comic_layout(token=self.hf_token)
        img_h, img_w = image_cv.shape[:2]
        regions = [tuple(int(c) for c in box) for box in boxes]
        crops = []  # (region index, crop ordinal, crop origin, crop)
        crop_counts = [0] * len(regions)
        for index, (x0, y0, x1, y1) in enumerate(regions):
            if x1 <= x0 or y1 <= y0 or x1 <= 0 or y1 <= 0 or x0 >= img_w or y0 >= img_h:
                continue
            side = max(x1 - x0, y1 - y0)
            seen_rects: set[tuple[int, int, int, int]] = set()
            for pad_share in NEAR_CROP_PADS:
                pad = max(NEAR_CROP_MIN_PAD, int(side * pad_share))
                cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                cx1, cy1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
                rect = (cx0, cy0, cx1, cy1)
                if cx1 <= cx0 or cy1 <= cy0 or rect in seen_rects:
                    continue
                seen_rects.add(rect)
                ordinal = crop_counts[index]
                crop_counts[index] += 1
                crops.append((index, ordinal, (cx0, cy0), image_cv[cy0:cy1, cx0:cx1]))

        found = [[] for _ in regions]
        hit_ordinals: list[set[int]] = [set() for _ in regions]
        for index, ordinal, origin, crop in crops:
            result = detector.predict(crop, threshold=query_conf).filter(
                class_ids=OSB_CLASS_IDS, min_confidence=query_conf
            )
            dets = self._near_detections(
                result, origin, regions[index], sfx_conf, narr_conf
            )
            if dets:
                hit_ordinals[index].add(ordinal)
                found[index] += dets

        for index, count in enumerate(crop_counts):
            if count >= 2:
                widest_ordinal = count - 1
                if (
                    len(hit_ordinals[index]) < 2
                    or widest_ordinal not in hit_ordinals[index]
                ):
                    found[index] = []
        return found

    def _near_detections(
        self,
        result,
        origin,
        region,
        confidence: float,
        narration_confidence: float | None = None,
    ):
        if len(result) == 0:
            return []
        ox, oy = origin
        narr_conf = confidence if narration_confidence is None else narration_confidence
        kept = []
        for det, conf, cls_id in zip(
            result.xyxy, result.confidence, result.class_id, strict=True
        ):
            conf = float(conf)
            cls_id_int = int(cls_id)
            min_conf = narr_conf if cls_id_int == CLASS_NARRATION_BLOCK else confidence
            det = (
                float(det[0]) + ox,
                float(det[1]) + oy,
                float(det[2]) + ox,
                float(det[3]) + oy,
            )
            if conf < min_conf or not (
                self.box_ioa(region, det) > NEAR_REGION_IN_DETECTION
                or self.box_ioa(det, region) > NEAR_DETECTION_IN_REGION
            ):
                continue
            kept.append((det, conf, cls_id_int))
        return kept

    def get_text_masks(
        self,
        image_path: str,
        bbox_expansion_percent_width: float = 0.0,
        bbox_expansion_percent_height: float = 0.0,
        text_box_proximity_ratio: float = 0.02,
        verbose: bool = False,
        image_override: Image.Image | None = None,
        existing_results: list | None = None,
    ) -> tuple[list | None, Image.Image | None]:
        """Create rectangular masks from OCR bounding boxes for inpainting.

        Args:
            image_path: Path to the input image.
            bbox_expansion_percent_width: Percentage to expand bounding boxes horizontally.
            bbox_expansion_percent_height: Percentage to expand bounding boxes vertically.
            text_box_proximity_ratio: Ratio for grouping nearby text boxes (as fraction of image dimension).
            verbose: Whether to print verbose output.

        Returns:
            tuple: (groups, image_pil) where groups is a list of dicts with:
                {
                    'combined_mask': np.array[H,W,bool],
                    'bbox': dict,
                    'individual_masks': [np.array],
                    'mask_indices': [int],
                    'confidence': float,
                }.
        """
        results = (
            existing_results
            if existing_results is not None
            else self.detect_outside_text(
                image_path,
                verbose=verbose,
                image_override=image_override,
            )
        )

        if not results:
            return None, None

        if image_override is not None:
            image_pil = (
                image_override.convert("RGB")
                if image_override.mode != "RGB"
                else image_override
            )
        else:
            image_pil = Image.open(image_path).convert("RGB")
        img_w, img_h = image_pil.size

        log_message("Converting OCR results to axis-aligned boxes...", verbose=verbose)
        boxes = [[int(c) for c in result[0]] for result in results]

        expanded_boxes = []
        kept_results = []
        kept_indices = []
        for index, (box, result) in enumerate(zip(boxes, results, strict=True)):
            x0, y0, x1, y1 = box
            width = x1 - x0
            height = y1 - y0
            expand_x = width * bbox_expansion_percent_width
            expand_y = height * bbox_expansion_percent_height
            x0e = int(np.floor(max(0, x0 - expand_x)))
            y0e = int(np.floor(max(0, y0 - expand_y)))
            x1e = int(np.ceil(min(img_w, x1 + expand_x)))
            y1e = int(np.ceil(min(img_h, y1 + expand_y)))
            # Keep each box's result and original index with it, so dropping a
            # degenerate box doesn't shift later boxes onto the wrong results
            if x1e > x0e and y1e > y0e:
                expanded_boxes.append([x0e, y0e, x1e, y1e])
                kept_results.append(result)
                kept_indices.append(index)

        log_message(
            f"Grouping {len(expanded_boxes)} text boxes spatially...",
            verbose=verbose,
        )

        grouped_boxes = [
            (group_boxes, group_results, [kept_indices[i] for i in group_indices])
            for group_boxes, group_results, group_indices in (
                self._group_text_boxes_spatially(
                    expanded_boxes,
                    kept_results,
                    img_w,
                    img_h,
                    text_box_proximity_ratio,
                    verbose,
                )
            )
        ]

        groups = []
        for group_boxes, group_results, global_indices in grouped_boxes:
            combined_mask = np.zeros((img_h, img_w), dtype=bool)
            individual_masks = []
            mask_indices = []
            avg_confidence = 0.0

            min_x = min(box[0] for box in group_boxes)
            min_y = min(box[1] for box in group_boxes)
            max_x = max(box[2] for box in group_boxes)
            max_y = max(box[3] for box in group_boxes)

            # Ensure combined region doesn't exceed Flux Kontext preferred resolutions
            max_dimension = 1568
            if max_x - min_x > max_dimension or max_y - min_y > max_dimension:
                log_message(
                    f"  - Group too large ({max_x - min_x}x{max_y - min_y}), splitting...",
                    verbose=verbose,
                )
                for box, result, g_idx in zip(
                    group_boxes, group_results, global_indices, strict=False
                ):
                    x0, y0, x1, y1 = box
                    mask = np.zeros((img_h, img_w), dtype=bool)
                    mask[y0:y1, x0:x1] = True

                    bbox = {
                        "x": int(x0),
                        "y": int(y0),
                        "width": int(x1 - x0),
                        "height": int(y1 - y0),
                    }

                    raw_box = [int(c) for c in result[0]]
                    raw_x0, raw_y0, raw_x1, raw_y1 = raw_box
                    original_bbox = {
                        "x": raw_x0,
                        "y": raw_y0,
                        "width": raw_x1 - raw_x0,
                        "height": raw_y1 - raw_y0,
                    }

                    conf = result[1]

                    groups.append(
                        {
                            "combined_mask": mask,
                            "bbox": bbox,
                            "original_bbox": original_bbox,
                            "individual_masks": [mask],
                            "mask_indices": [g_idx],
                            "confidence": conf,
                        }
                    )
                continue

            raw_boxes = [[int(c) for c in res[0]] for res in group_results]

            for box, result, g_idx in zip(
                group_boxes, group_results, global_indices, strict=False
            ):
                x0, y0, x1, y1 = box
                mask = np.zeros((img_h, img_w), dtype=bool)
                mask[y0:y1, x0:x1] = True

                combined_mask |= mask
                individual_masks.append(mask)
                mask_indices.append(g_idx)

                avg_confidence += result[1]

            raw_min_x = min(box[0] for box in raw_boxes)
            raw_min_y = min(box[1] for box in raw_boxes)
            raw_max_x = max(box[2] for box in raw_boxes)
            raw_max_y = max(box[3] for box in raw_boxes)

            bbox = {
                "x": int(min_x),
                "y": int(min_y),
                "width": int(max_x - min_x),
                "height": int(max_y - min_y),
            }

            original_bbox = {
                "x": int(raw_min_x),
                "y": int(raw_min_y),
                "width": int(raw_max_x - raw_min_x),
                "height": int(raw_max_y - raw_min_y),
            }

            groups.append(
                {
                    "combined_mask": combined_mask,
                    "bbox": bbox,
                    "original_bbox": original_bbox,
                    "individual_masks": individual_masks,
                    "mask_indices": mask_indices,
                    "confidence": avg_confidence / len(group_results),
                }
            )

        log_message(
            f"Created {len(groups)} grouped text regions for inpainting",
            verbose=verbose,
        )

        return groups, image_pil

    def _group_text_boxes_spatially(
        self, boxes, results, img_w, img_h, text_box_proximity_ratio=0.02, verbose=False
    ):
        """
        Group nearby text boxes based on spatial proximity.

        Args:
            boxes: List of bounding boxes [x0, y0, x1, y1]
            results: List of OCR results corresponding to boxes
            img_w: Image width
            img_h: Image height
            text_box_proximity_ratio: Ratio for grouping nearby text boxes (as fraction of image dimension).
            verbose: Whether to print detailed logs

        Returns:
            List of tuples (group_boxes, group_results) where each group contains
            spatially related text boxes
        """
        if not boxes:
            return []

        proximity_threshold = min(img_w, img_h) * text_box_proximity_ratio

        parent = list(range(len(boxes)))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if self._boxes_are_nearby(boxes[i], boxes[j], proximity_threshold):
                    union(i, j)

        groups = {}
        for i in range(len(boxes)):
            root = find(i)
            if root not in groups:
                groups[root] = ([], [], [])
            groups[root][0].append(boxes[i])
            groups[root][1].append(results[i])
            groups[root][2].append(i)

        grouped_boxes = list(groups.values())

        log_message(
            f"  - Grouped {len(boxes)} boxes into {len(grouped_boxes)} spatial groups",
            verbose=verbose,
        )

        return grouped_boxes

    def _boxes_are_nearby(self, box1, box2, threshold):
        """
        Check if two bounding boxes are spatially close enough to be grouped.

        Args:
            box1: First bounding box [x0, y0, x1, y1]
            box2: Second bounding box [x0, y0, x1, y1]
            threshold: Maximum distance for boxes to be considered nearby

        Returns:
            True if boxes are nearby, False otherwise
        """
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        cx1 = (x1_min + x1_max) / 2
        cy1 = (y1_min + y1_max) / 2
        cx2 = (x2_min + x2_max) / 2
        cy2 = (y2_min + y2_max) / 2

        distance = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

        return distance <= threshold


def extract_text_with_manga_ocr(
    images: list[Image.Image], verbose: bool = False
) -> list[str]:
    """Extract text from images using manga-ocr library.

    Args:
        images: List of PIL Images to process
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    model_manager = get_model_manager()
    manga_ocr_instance = model_manager.get_manga_ocr(verbose=verbose)

    extracted_texts = []
    for i, img in enumerate(images):
        try:
            if img is None:
                log_message(
                    f"Image {i + 1} is None (decode failure), skipping",
                    always_print=True,
                )
                extracted_texts.append("[OCR FAILED]")
                continue

            log_message(
                f"Processing image {i + 1}/{len(images)} with manga-ocr",
                verbose=verbose,
            )
            text = manga_ocr_instance(img)

            extracted_texts.append(text.strip() if text else "")

        except CancellationError:
            raise
        except Exception as e:
            log_message(f"manga-ocr failed for image {i + 1}: {e}", always_print=True)
            extracted_texts.append("[OCR FAILED]")

    return extracted_texts


def _get_image_size_value(size_config, key: str):
    if isinstance(size_config, dict):
        return size_config.get(key)
    return getattr(size_config, key, None)


def _get_paddle_ocr_vl_size(processor, max_pixels: int) -> dict:
    image_processor = processor.image_processor
    size_config = getattr(image_processor, "size", {}) or {}

    shortest_edge = getattr(image_processor, "min_pixels", None)
    if shortest_edge is None:
        shortest_edge = _get_image_size_value(size_config, "shortest_edge")
    if shortest_edge is None:
        shortest_edge = _get_image_size_value(size_config, "min_pixels")
    if shortest_edge is None:
        shortest_edge = 28 * 28 * 130

    return {
        "shortest_edge": shortest_edge,
        "longest_edge": max_pixels,
    }


def extract_text_with_paddle_ocr_vl(
    images: list[Image.Image], verbose: bool = False
) -> list[str]:
    """Extract text from images using PaddleOCR-VL-1.6.

    Args:
        images: List of PIL Images to process (RGB)
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    model_manager = get_model_manager()
    processor, model = model_manager.get_paddle_ocr_vl(verbose=verbose)

    max_pixels = 1280 * 28 * 28
    image_size = _get_paddle_ocr_vl_size(processor, max_pixels)

    extracted_texts = []
    for i, img in enumerate(images):
        try:
            if img is None:
                log_message(
                    f"Image {i + 1} is None (decode failure), skipping",
                    always_print=True,
                )
                extracted_texts.append("[OCR FAILED]")
                continue

            log_message(
                f"Processing image {i + 1}/{len(images)} with PaddleOCR-VL-1.6",
                verbose=verbose,
            )

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": "OCR:"},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={
                    "images_kwargs": {
                        "size": image_size,
                    },
                },
            ).to(model.device)

            # The checkpoint's generation config ships use_cache=False
            outputs = model.generate(**inputs, max_new_tokens=1024, use_cache=True)

            text = processor.decode(outputs[0][inputs["input_ids"].shape[-1] : -1])
            extracted_texts.append(text.strip() if text else "")

        except CancellationError:
            raise
        except Exception as e:
            log_message(
                f"PaddleOCR-VL-1.6 failed for image {i + 1}: {e}",
                always_print=True,
            )
            extracted_texts.append("[OCR FAILED]")

    return extracted_texts


# Kana, CJK ideographs, CJK punctuation, and fullwidth forms (excluding Hangul \uac00-\ud7af so Korean word spaces are kept)
_HAYAI_CJK_KANA = "\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef"


def _normalize_hayai_ocr_text(text: str) -> str:
    text = re.sub(
        rf"(?<=[{_HAYAI_CJK_KANA}])\s+(?=[{_HAYAI_CJK_KANA}])",
        "",
        text,
    )
    text = unicodedata.normalize("NFKC", text)
    return text.strip()


def extract_text_with_hayai_ocr(
    images: list[Image.Image], verbose: bool = False
) -> list[str]:
    """Extract text from images using Hayai OCR v2.5 Nova.

    Args:
        images: List of PIL Images to process (RGB)
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    model_manager = get_model_manager()
    image_processor, tokenizer, model = model_manager.get_hayai_ocr(verbose=verbose)

    extracted_texts = []
    for i, img in enumerate(images):
        try:
            if img is None:
                log_message(
                    f"Image {i + 1} is None (decode failure), skipping",
                    always_print=True,
                )
                extracted_texts.append("[OCR FAILED]")
                continue

            log_message(
                f"Processing image {i + 1}/{len(images)} with Hayai OCR v2.5 Nova",
                verbose=verbose,
            )

            rgb_img = img.convert("RGB") if img.mode != "RGB" else img
            processed = image_processor(
                images=[rgb_img],
                max_num_patches=512,
                return_tensors="pt",
            )
            pixel_values = processed["pixel_values"].to(model.device)
            pixel_attention_mask = processed["pixel_attention_mask"].to(model.device)
            spatial_shapes = processed["spatial_shapes"].to(model.device)

            with torch.inference_mode():
                outputs = model.generate(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                    spatial_shapes=spatial_shapes,
                    tokenizer=tokenizer,
                    max_new_tokens=128,
                )

            raw_text = outputs[0] if outputs else ""
            extracted_texts.append(
                _normalize_hayai_ocr_text(raw_text) if raw_text else ""
            )

        except CancellationError:
            raise
        except Exception as e:
            log_message(
                f"Hayai OCR v2.5 Nova failed for image {i + 1}: {e}",
                always_print=True,
            )
            extracted_texts.append("[OCR FAILED]")

    return extracted_texts


class HayaiOcrScore(NamedTuple):
    """Hayai OCR transcription paired with step-0 EOS probability and token entropy."""

    text: str
    step0_eos_prob: float
    mean_entropy: float


def score_crops_with_hayai_ocr(
    images: list[Image.Image], verbose: bool = False
) -> list[HayaiOcrScore | None]:
    """Transcribe crops with Hayai OCR v2.5 Nova and score decoder uncertainty.

    Returns one ``HayaiOcrScore`` per image, or ``None`` for any crop that fails
    so callers can fail open without dropping real detections.
    """
    if not images:
        return []

    model_manager = get_model_manager()
    image_processor, tokenizer, model = model_manager.get_hayai_ocr(verbose=verbose)
    bos_id = tokenizer.bos_token_id or 1
    eos_id = tokenizer.eos_token_id or 2

    scores: list[HayaiOcrScore | None] = []
    for i, img in enumerate(images):
        try:
            if img is None:
                log_message(
                    f"Image {i + 1} is None (decode failure), skipping",
                    always_print=True,
                )
                scores.append(None)
                continue

            rgb_img = img.convert("RGB") if img.mode != "RGB" else img
            processed = image_processor(
                images=[rgb_img],
                max_num_patches=512,
                return_tensors="pt",
            )
            pixel_values = processed["pixel_values"].to(model.device)
            pixel_attention_mask = processed["pixel_attention_mask"].to(model.device)
            spatial_shapes = processed["spatial_shapes"].to(model.device)

            with torch.inference_mode():
                outputs = model.generate(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                    spatial_shapes=spatial_shapes,
                    tokenizer=tokenizer,
                    max_new_tokens=32,
                )
                raw_text = outputs[0] if outputs else ""
                gen_ids = (
                    tokenizer.encode(raw_text, add_special_tokens=False)
                    if raw_text
                    else []
                )
                # Teacher-force BOS + generated tokens to read step-0 EOS prob and per-token entropy
                text_token_ids = torch.tensor(
                    [[bos_id] + gen_ids], dtype=torch.long, device=model.device
                )
                logits = model.forward(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                    spatial_shapes=spatial_shapes,
                    text_token_ids=text_token_ids,
                )[0].float()

                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                step_entropies = -(probs * log_probs).sum(dim=-1)

                step0_eos_prob = float(probs[0, eos_id].item())
                if gen_ids:
                    mean_entropy = float(step_entropies[: len(gen_ids)].mean().item())
                else:
                    mean_entropy = float(step_entropies[0].item())

            norm_text = _normalize_hayai_ocr_text(raw_text) if raw_text else ""
            scores.append(HayaiOcrScore(norm_text, step0_eos_prob, mean_entropy))

        except CancellationError:
            raise
        except Exception as e:
            log_message(
                f"Hayai OCR v2.5 Nova scoring failed for image {i + 1}: {e}",
                always_print=True,
            )
            scores.append(None)

    return scores


def extract_text_with_baberu_ocr(
    images: list[Image.Image], verbose: bool = False
) -> list[str]:
    """Extract text from images using Baberu OCR.

    Args:
        images: List of PIL Images to process (RGB)
        verbose: Whether to print verbose output

    Returns:
        List of extracted text strings (one per image). Returns [OCR FAILED] on errors.
    """
    if not images:
        return []

    from transformers import LogitsProcessor, LogitsProcessorList

    class _CapContentRun(LogitsProcessor):
        """Symbol-aware run cap from Baberu OCR's canonical inference script."""

        def __init__(
            self,
            content_ids: set[int],
            max_run: int = 12,
            max_symbol_run: int = 16,
        ):
            self.content_ids = content_ids
            self.max_run = max_run
            self.max_symbol_run = max_symbol_run

        def __call__(self, input_ids, scores):
            for b in range(input_ids.shape[0]):
                t = int(input_ids[b, -1])
                cap = (
                    self.max_run
                    if t in self.content_ids
                    else self.max_symbol_run
                    if t > 3
                    else 0
                )
                if not cap:
                    continue
                run, j = 0, input_ids.shape[1] - 1
                while j >= 0 and int(input_ids[b, j]) == t:
                    run += 1
                    j -= 1
                    if run >= cap:
                        break
                if run >= cap:
                    scores[b, t] = float("-inf")
            return scores

    model_manager = get_model_manager()
    image_processor, tokenizer, model, content_ids = model_manager.get_baberu_ocr(
        verbose=verbose
    )
    logits_processor = LogitsProcessorList(
        [_CapContentRun(content_ids, max_run=12, max_symbol_run=16)]
    )

    extracted_texts = []
    for i, img in enumerate(images):
        try:
            if img is None:
                log_message(
                    f"Image {i + 1} is None (decode failure), skipping",
                    always_print=True,
                )
                extracted_texts.append("[OCR FAILED]")
                continue

            log_message(
                f"Processing image {i + 1}/{len(images)} with Baberu OCR",
                verbose=verbose,
            )

            rgb_img = img.convert("RGB") if img.mode != "RGB" else img
            pixel_values = image_processor(rgb_img, return_tensors="pt")[
                "pixel_values"
            ].to(model.device)
            input_ids = torch.tensor([[tokenizer.bos_token_id]], device=model.device)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    max_new_tokens=256,
                    do_sample=False,
                    repetition_penalty=1.2,
                    logits_processor=logits_processor,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    bos_token_id=tokenizer.bos_token_id,
                    use_cache=True,
                )

            pred_ids = output_ids[0, input_ids.shape[1] :].detach().cpu().tolist()
            text = tokenizer.decode(pred_ids, skip_special_tokens=True)
            extracted_texts.append(text.strip() if text else "")

        except CancellationError:
            raise
        except Exception as e:
            log_message(
                f"Baberu OCR failed for image {i + 1}: {e}",
                always_print=True,
            )
            extracted_texts.append("[OCR FAILED]")

    return extracted_texts
