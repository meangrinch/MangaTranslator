from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from core.caching import get_cache
from core.device import get_best_device
from core.ml.model_manager import get_model_manager
from core.ml.rfdetr_layout import (
    CLASS_FRAME,
    CLASS_NARRATION_BLOCK,
    CLASS_SPEECH_BUBBLE,
    LayoutDetections,
    detect_comic_layout,
)
from utils.exceptions import ImageProcessingError, ModelError
from utils.logging import log_message

IOA_THRESHOLD = 0.50  # 50% IoA threshold for conjoined bubble detection
SAM_MASK_THRESHOLD = 0.5  # SAM2 mask binarization threshold
IOA_OVERLAP_THRESHOLD = 0.5  # IoA threshold for fallback bubble overlap checks
IOU_DUPLICATE_THRESHOLD = 0.7  # IoU threshold for duplicate primary detection
OSB_TEXT_MATCH_IOA_THRESHOLD = (
    0.2  # Minimum text-box overlap ratio for bubble assignment
)
AMBIGUOUS_TEXT_MATCH_RATIO = (
    0.85  # Skip nudge boxes that match sibling bubbles nearly equally
)
OSB_TEXT_CONTAIN_IOA_THRESHOLD = (
    0.9  # Drop larger OSB boxes that nearly contain a smaller one
)
OVERLAP_NUDGE_INSET_RATIO = 0.08  # Keep cut slightly inside the overlap-zone edges
MIN_OVERLAP_SPLIT_SHARE = 0.08  # Minimum share of overlap zone kept by each child
SYNTHETIC_CONJOINED_IOA_THRESHOLD = (
    0.15  # Primary bbox overlap signaling a split conjoined bubble
)
AXIS_DOMINANCE_RATIO = (
    3.0  # Center-offset ratio to classify a box pair as axis-aligned (~18° cone)
)
CONJOINED_BOX_PAD_MIN_COVERAGE = (
    0.3  # Parent-mask share of a child box below which the whole box is added
)
MIN_PANEL_SIDE_PX = 16  # Drop thin page-edge sliver frame false positives


def _box_intersection_area(box_a, box_b) -> float:
    """Return the intersection area between two xyxy boxes."""
    x0 = max(box_a[0], box_b[0])
    y0 = max(box_a[1], box_b[1])
    x1 = min(box_a[2], box_b[2])
    y1 = min(box_a[3], box_b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _box_area(box) -> float:
    """Return the area of an xyxy box."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _point_in_box(point_x: float, point_y: float, box) -> bool:
    """Return True if a point lies inside an xyxy box."""
    return box[0] <= point_x <= box[2] and box[1] <= point_y <= box[3]


def _text_box_meaningfully_matches_box(t_box, b_box) -> bool:
    """Return True when a text box meaningfully belongs to a bubble box."""
    intersection = _box_intersection_area(t_box, b_box)
    if intersection <= 0.0:
        return False

    text_area = _box_area(t_box)
    if text_area <= 0.0:
        return False

    text_center_x = (t_box[0] + t_box[2]) / 2.0
    text_center_y = (t_box[1] + t_box[3]) / 2.0
    text_ioa = intersection / text_area
    return text_ioa >= OSB_TEXT_MATCH_IOA_THRESHOLD or _point_in_box(
        text_center_x, text_center_y, b_box
    )


def _get_text_box_corners(t_box) -> list[tuple[float, float]]:
    """Return the four corners of an OSB text box (full box, no inset)."""
    x0, y0, x1, y1 = [float(v) for v in t_box[:4]]
    return [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
    ]


def _calculate_ioa(box_inner, box_outer):
    """IoA = intersection_area / area_of_inner_box."""
    area_inner = _box_area(box_inner)
    if area_inner <= 0:
        return 0.0
    return _box_intersection_area(box_inner, box_outer) / area_inner


def _calculate_iou(box_a, box_b):
    """IoU = intersection_area / union_area."""
    intersection = _box_intersection_area(box_a, box_b)
    union = _box_area(box_a) + _box_area(box_b) - intersection
    return intersection / union if union > 0 else 0.0


def _deduplicate_primary_boxes(
    boxes: torch.Tensor, confidences: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, list[int]]:
    """Remove duplicate primary detections using IoU-based NMS.

    When two boxes have IoU > threshold, keeps the one with higher confidence.

    Args:
        boxes: Tensor of bounding boxes (N, 4)
        confidences: Tensor of confidence scores (N,)
        threshold: IoU threshold above which boxes are considered duplicates

    Returns:
        Tuple of (deduplicated boxes tensor, indices of kept boxes)
    """
    if len(boxes) <= 1:
        return boxes, list(range(len(boxes)))

    boxes_list = boxes.tolist()
    confs_list = confidences.tolist()
    n = len(boxes_list)

    indices = sorted(range(n), key=lambda i: confs_list[i], reverse=True)
    keep = []

    for i in indices:
        is_duplicate = False
        for k in keep:
            if _calculate_iou(boxes_list[i], boxes_list[k]) > threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep.append(i)

    return boxes[keep], keep


def _remove_contained_boxes(
    boxes: torch.Tensor,
    indices: list[tuple[str, int]] | None = None,
    threshold: float = 0.9,
) -> tuple[torch.Tensor, list[tuple[str, int]]]:
    """Remove boxes that are fully or almost fully contained within other boxes.

    Args:
        boxes: Tensor of bounding boxes (N, 4)
        indices: Source/index mapping for each box position
        threshold: IoA threshold above which inner boxes are considered contained

    Returns:
        Tuple of filtered bounding boxes and retained source/index mappings
    """
    if indices is None:
        indices = [("primary", i) for i in range(len(boxes))]

    if len(boxes) <= 1:
        return boxes, indices

    boxes_list = boxes.tolist()
    n = len(boxes_list)
    keep = [True] * n

    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue

            if _calculate_ioa(boxes_list[i], boxes_list[j]) > threshold:
                # Near-duplicate pair: boxes arrive sorted by confidence, so
                # keep the earlier one and let the later one be dropped instead
                if j > i and _calculate_ioa(boxes_list[j], boxes_list[i]) > threshold:
                    continue
                keep[i] = False
                break

    kept_indices = [indices[i] for i, keep_box in enumerate(keep) if keep_box]
    return boxes[keep], kept_indices


def _match_text_boxes_to_bubbles(osb_text_boxes, boxes):
    """Associate each OSB text box with the bubble box it overlaps most.

    Returns:
        dict mapping bubble index → list of text box arrays
    """
    text_boxes_for = {i: [] for i in range(len(boxes))}
    for t_box in osb_text_boxes:
        meaningful_matches = []
        for i, b_box in enumerate(boxes):
            box_list = b_box if not hasattr(b_box, "tolist") else b_box.tolist()
            area = _box_intersection_area(t_box[:4], box_list)
            if area <= 0.0:
                continue
            if _text_box_meaningfully_matches_box(t_box[:4], box_list):
                meaningful_matches.append((i, area))

        meaningful_matches.sort(key=lambda item: item[1], reverse=True)
        ambiguous = (
            len(meaningful_matches) > 1
            and meaningful_matches[1][1] / meaningful_matches[0][1]
            >= AMBIGUOUS_TEXT_MATCH_RATIO
        )
        if meaningful_matches and not ambiguous:
            text_boxes_for[meaningful_matches[0][0]].append(t_box)
    return text_boxes_for


def _categorize_detections(primary_boxes, secondary_boxes, ioa_threshold=IOA_THRESHOLD):
    """Categorize detections into simple and conjoined bubbles.

    Args:
        primary_boxes: Tensor of primary detection boxes (N, 4)
        secondary_boxes: Tensor of secondary RT-DETR detection boxes (M, 4)
        ioa_threshold: Threshold for determining if a secondary box is contained in a primary box

    Returns:
        tuple: (conjoined_indices, simple_indices)
            - conjoined_indices: List of tuples (primary_idx, [secondary_indices])
            - simple_indices: List of primary indices that are simple bubbles
    """
    # Handle cases where one bubble is detected on the page and is conjoined
    if primary_boxes.ndim == 1 and primary_boxes.numel() == 4:
        primary_boxes = primary_boxes.unsqueeze(0)
    if secondary_boxes.ndim == 1 and secondary_boxes.numel() == 4:
        secondary_boxes = secondary_boxes.unsqueeze(0)

    conjoined_indices = []
    processed_secondary_indices = set()

    for i, p_box in enumerate(primary_boxes):
        contained_indices = []
        for j, s_box in enumerate(secondary_boxes):
            if j in processed_secondary_indices:
                continue
            ioa = _calculate_ioa(s_box.tolist(), p_box.tolist())
            if ioa > ioa_threshold:
                contained_indices.append(j)

        if len(contained_indices) >= 2:
            conjoined_indices.append((i, contained_indices))
            processed_secondary_indices.update(contained_indices)

    primary_simple_indices = []
    conjoined_primary_indices = {c[0] for c in conjoined_indices}

    for i in range(len(primary_boxes)):
        if i in conjoined_primary_indices:
            continue

        is_duplicate = False
        p_box_list = primary_boxes[i].tolist()

        for s_idx in processed_secondary_indices:
            s_box_list = secondary_boxes[s_idx].tolist()
            if _calculate_ioa(s_box_list, p_box_list) > ioa_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            primary_simple_indices.append(i)

    return conjoined_indices, primary_simple_indices


def _detect_overlapping_primaries(
    primary_boxes,
    simple_indices,
    ioa_threshold=SYNTHETIC_CONJOINED_IOA_THRESHOLD,
    verbose=False,
):
    """Detect primary boxes that significantly overlap each other, indicating
    the primary detector split a conjoined bubble into per-section bboxes.

    Uses union-find for transitive grouping (A↔B + B↔C → {A,B,C}).

    Returns:
        synthetic_groups: list of sorted member-index lists (each len ≥ 2)
        updated_simple_indices: simple_indices with grouped members removed
    """
    if len(simple_indices) < 2:
        return [], simple_indices

    parent_map: dict[int, int] = {}

    def find(x):
        while parent_map.get(x, x) != x:
            parent_map[x] = parent_map.get(parent_map[x], parent_map[x])
            x = parent_map[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent_map[ry] = rx

    has_overlap = False
    for a_pos in range(len(simple_indices)):
        for b_pos in range(a_pos + 1, len(simple_indices)):
            idx_a = simple_indices[a_pos]
            idx_b = simple_indices[b_pos]
            box_a = primary_boxes[idx_a].tolist()
            box_b = primary_boxes[idx_b].tolist()

            if (
                _calculate_ioa(box_a, box_b) > ioa_threshold
                or _calculate_ioa(box_b, box_a) > ioa_threshold
            ):
                union(idx_a, idx_b)
                has_overlap = True

    if not has_overlap:
        return [], simple_indices

    group_map: dict[int, list[int]] = {}
    for idx in simple_indices:
        root = find(idx)
        group_map.setdefault(root, []).append(idx)

    synthetic_groups = [
        sorted(members) for members in group_map.values() if len(members) >= 2
    ]
    if not synthetic_groups:
        return [], simple_indices

    grouped_set = {idx for grp in synthetic_groups for idx in grp}
    updated_simple = [idx for idx in simple_indices if idx not in grouped_set]

    total_members = sum(len(g) for g in synthetic_groups)
    log_message(
        f"Detected {len(synthetic_groups)} synthetic conjoined group(s) "
        f"from {total_members} overlapping primary detections",
        always_print=True,
    )
    return synthetic_groups, updated_simple


def _process_simple_bubbles(
    image, primary_boxes, simple_indices, processor, sam_model, device
):
    """Process simple (non-conjoined) speech bubbles using SAM2.

    Args:
        image: PIL Image
        primary_boxes: Tensor of primary detection boxes
        simple_indices: List of indices for simple bubbles
        processor: SAM2 processor
        sam_model: SAM2 model
        device: PyTorch device

    Returns:
        list: List of numpy boolean masks for simple bubbles
    """
    if not simple_indices:
        return []

    simple_boxes_to_sam = primary_boxes[simple_indices].unsqueeze(0).cpu()
    inputs = processor(image, input_boxes=simple_boxes_to_sam, return_tensors="pt")

    for key in inputs:
        if isinstance(inputs[key], torch.Tensor) and inputs[key].is_floating_point():
            inputs[key] = inputs[key].to(sam_model.dtype)

    inputs = inputs.to(device)

    with torch.no_grad():
        outputs = sam_model(multimask_output=False, **inputs)

    masks_tensor = processor.post_process_masks(
        outputs.pred_masks, inputs["original_sizes"]
    )[0][:, 0]
    simple_masks_np = (masks_tensor > SAM_MASK_THRESHOLD).cpu().numpy()
    return [mask for mask in simple_masks_np]


def _extract_layout_mask(primary_layout: LayoutDetections | None, i: int):
    """Extract a 0/255 uint8 segmentation mask from RF-DETR layout results."""
    if primary_layout is None or primary_layout.masks is None:
        return None

    try:
        return primary_layout.extract_mask(i)
    except (IndexError, AttributeError) as e:
        log_message(
            f"Could not extract RF-DETR mask for detection {i}: {e}",
            always_print=True,
        )
        return None


def _build_rect_mask_from_box(box, img_h: int, img_w: int) -> np.ndarray:
    """Create a full-image rectangular mask from a bounding box."""
    x0_f, y0_f, x1_f, y1_f = box.tolist() if hasattr(box, "tolist") else box
    x0 = int(np.floor(max(0, min(x0_f, img_w))))
    y0 = int(np.floor(max(0, min(y0_f, img_h))))
    x1 = int(np.ceil(max(0, min(x1_f, img_w))))
    y1 = int(np.ceil(max(0, min(y1_f, img_h))))

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 255
    return mask


def _pad_parent_mask_with_uncovered_boxes(
    parent_mask: np.ndarray, group_boxes: list, img_h: int, img_w: int
) -> np.ndarray:
    """Add the box of any child the parent mask barely covers, so no split mask is empty.

    Well-covered children keep the parent's outline: padding them out to their
    box lets the cleaning fill leak past the bubble outline into the box corners.
    """
    parent = parent_mask > 0
    padded = parent.copy()
    for box in group_boxes:
        box_mask = _build_rect_mask_from_box(box, img_h, img_w) > 0
        box_area = np.count_nonzero(box_mask)
        covered = np.count_nonzero(np.logical_and(parent, box_mask))
        if box_area and covered / box_area < CONJOINED_BOX_PAD_MIN_COVERAGE:
            padded |= box_mask
    return padded


def _filter_encompassing_osb_text_boxes(
    osb_text_boxes: np.ndarray,
    contain_threshold: float = OSB_TEXT_CONTAIN_IOA_THRESHOLD,
) -> np.ndarray:
    """Drop larger OSB boxes that nearly contain a smaller, more precise box.

    Spanning detections over both lobes of a conjoined bubble block text-safe
    split gaps; prefer the nested smaller boxes when present.
    """
    if osb_text_boxes is None or len(osb_text_boxes) <= 1:
        return osb_text_boxes

    boxes = [np.asarray(tb)[:4] for tb in osb_text_boxes]
    n = len(boxes)
    keep = [True] * n

    for i in range(n):
        if not keep[i]:
            continue
        area_i = _box_area(boxes[i])
        if area_i <= 0.0:
            keep[i] = False
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            area_j = _box_area(boxes[j])
            if area_j <= 0.0 or area_i <= area_j:
                continue
            # j is smaller and mostly inside i → drop the encompassing box i
            if _calculate_ioa(boxes[j], boxes[i]) > contain_threshold:
                keep[i] = False
                break

    kept = [osb_text_boxes[i] for i in range(n) if keep[i]]
    if not kept:
        return osb_text_boxes
    return np.asarray(kept)


def _get_group_osb_text_boxes(
    osb_text_boxes: np.ndarray | None, primary_box
) -> np.ndarray | None:
    """Scope OSB text boxes to those intersecting a primary bubble box."""
    if osb_text_boxes is None or len(osb_text_boxes) == 0:
        return None

    px0, py0, px1, py1 = (
        primary_box.tolist() if hasattr(primary_box, "tolist") else primary_box
    )
    hits = []
    for tb in osb_text_boxes:
        if tb[0] < px1 and tb[2] > px0 and tb[1] < py1 and tb[3] > py0:
            hits.append(tb)
    if not hits:
        return None
    return _filter_encompassing_osb_text_boxes(np.asarray(hits))


def _seed_mask_from_box(parent_mask: np.ndarray, box) -> np.ndarray:
    """Create a seed mask by clipping the parent mask to a child bounding box."""
    img_h, img_w = parent_mask.shape
    box_mask = _build_rect_mask_from_box(box, img_h, img_w) > 0
    seed_mask = np.logical_and(parent_mask, box_mask)
    if np.any(seed_mask):
        return seed_mask

    if not np.any(parent_mask):
        return seed_mask

    x0_f, y0_f, x1_f, y1_f = box.tolist() if hasattr(box, "tolist") else box
    center_x = (x0_f + x1_f) / 2.0
    center_y = (y0_f + y1_f) / 2.0

    parent_coords = np.column_stack(np.where(parent_mask))
    if parent_coords.size == 0:
        return seed_mask

    distances = (parent_coords[:, 1] - center_x) ** 2 + (
        parent_coords[:, 0] - center_y
    ) ** 2
    nearest_y, nearest_x = parent_coords[int(np.argmin(distances))]
    seed_mask[nearest_y, nearest_x] = True
    return seed_mask


def _split_overlap_zone_with_line(
    overlap_mask: np.ndarray,
    center_a: tuple[float, float],
    center_b: tuple[float, float],
    line_start: tuple[float, float],
    line_end: tuple[float, float],
    text_boxes_a: list | None = None,
    text_boxes_b: list | None = None,
    require_text_safe_split: bool = False,
    allow_text_overlap: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split an overlap zone along a line, optionally requiring a text-safe offset."""
    line_vec_x = line_end[0] - line_start[0]
    line_vec_y = line_end[1] - line_start[1]
    line_length = np.hypot(line_vec_x, line_vec_y)
    if line_length < 1e-6:
        return None

    normal_x = line_vec_y / line_length
    normal_y = -line_vec_x / line_length

    def _signed_distance(point_x, point_y):
        return (point_x - line_start[0]) * normal_x + (
            point_y - line_start[1]
        ) * normal_y

    pixel_y, pixel_x = np.where(overlap_mask)
    if len(pixel_x) == 0:
        return None

    pixel_dist = _signed_distance(pixel_x, pixel_y)
    dx = center_b[0] - center_a[0]
    dy = center_b[1] - center_a[1]
    text_boxes_a = text_boxes_a or []
    text_boxes_b = text_boxes_b or []
    require_text_safe_split = (
        require_text_safe_split and bool(text_boxes_a) and bool(text_boxes_b)
    )

    offset = 0.0
    if require_text_safe_split:
        raw_lower_bound = float(np.min(pixel_dist))
        raw_upper_bound = float(np.max(pixel_dist))
        nudge_inset = max(
            1.0, (raw_upper_bound - raw_lower_bound) * OVERLAP_NUDGE_INSET_RATIO
        )
        lower_bound = raw_lower_bound + nudge_inset
        upper_bound = raw_upper_bound - nudge_inset

        if lower_bound > upper_bound:
            lower_bound = raw_lower_bound
            upper_bound = raw_upper_bound

        def _corner_distances(text_boxes):
            return [
                _signed_distance(cx, cy)
                for t_box in text_boxes
                for cx, cy in _get_text_box_corners(t_box)
            ]

        center_a_dist = _signed_distance(center_a[0], center_a[1])
        center_b_dist = _signed_distance(center_b[0], center_b[1])
        if center_a_dist * center_b_dist >= 0:
            return None

        dists_a = _corner_distances(text_boxes_a)
        dists_b = _corner_distances(text_boxes_b)
        if not dists_a or not dists_b:
            return None

        if center_a_dist > 0:
            pos_min, pos_max = min(dists_a), max(dists_a)
            neg_min, neg_max = min(dists_b), max(dists_b)
        else:
            pos_min, pos_max = min(dists_b), max(dists_b)
            neg_min, neg_max = min(dists_a), max(dists_a)

        # Strict: every text-box corner on its section's side. The feasible
        # [lo, hi] is the gap between the two texts; place the cut in its middle
        # (not at the geometric section midpoint, which often sits on ink).
        lo = max(lower_bound, neg_max)
        hi = min(upper_bound, pos_min)
        if lo <= hi:
            offset = (lo + hi) / 2.0
        elif not allow_text_overlap:
            return None
        else:
            # Soft fallback for slightly overlapping text boxes: cut midway between
            # their facing edges when properly ordered and overlap is moderate.
            overlap_span = neg_max - pos_min
            min_span = min(pos_max - pos_min, neg_max - neg_min)
            cut = (pos_min + neg_max) / 2.0
            if (
                neg_min >= pos_min
                or neg_max >= pos_max
                or overlap_span > 0.5 * min_span
                or not (lower_bound <= cut <= upper_bound)
            ):
                return None
            offset = cut

    def _classify_pixels(split_offset: float):
        side_a = _signed_distance(center_a[0], center_a[1]) - split_offset
        side_b = _signed_distance(center_b[0], center_b[1]) - split_offset
        pixel_side = pixel_dist - split_offset

        if side_a * side_b > 0 or abs(side_a - side_b) < 1e-6:
            signed_projection = (pixel_x - (center_a[0] + center_b[0]) / 2.0) * dx + (
                pixel_y - (center_a[1] + center_b[1]) / 2.0
            ) * dy
            mask_a_pixels = signed_projection <= 0
            mask_b_pixels = signed_projection > 0
        else:
            if side_a < side_b:
                mask_a_pixels = pixel_side <= 0
                mask_b_pixels = pixel_side > 0
            else:
                mask_a_pixels = pixel_side >= 0
                mask_b_pixels = pixel_side < 0

        return mask_a_pixels, mask_b_pixels

    mask_a_pixels, mask_b_pixels = _classify_pixels(offset)
    if require_text_safe_split:
        total_overlap_pixels = len(pixel_x)
        min_pixels = max(
            1, int(np.ceil(total_overlap_pixels * MIN_OVERLAP_SPLIT_SHARE))
        )
        if (
            np.count_nonzero(mask_a_pixels) < min_pixels
            or np.count_nonzero(mask_b_pixels) < min_pixels
        ):
            return None

    mask_a = np.zeros_like(overlap_mask, dtype=bool)
    mask_b = np.zeros_like(overlap_mask, dtype=bool)
    mask_a[pixel_y[mask_a_pixels], pixel_x[mask_a_pixels]] = True
    mask_b[pixel_y[mask_b_pixels], pixel_x[mask_b_pixels]] = True
    return mask_a, mask_b


def _detect_group_arrangement(group_boxes: list) -> str | None:
    """Determine if all boxes in a group are arranged along a single axis.

    Returns "horizontal" when every pair of box centres has a dominant
    horizontal offset (|dx| > AXIS_DOMINANCE_RATIO * |dy|), "vertical" when
    the dominant offset is vertical, or None for mixed/diagonal layouts.
    """
    if len(group_boxes) < 2:
        return None

    def _center(box):
        b = box.tolist() if hasattr(box, "tolist") else box
        return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0

    arrangement: str | None = None
    for i in range(len(group_boxes)):
        ci = _center(group_boxes[i])
        for j in range(i + 1, len(group_boxes)):
            cj = _center(group_boxes[j])
            dx = abs(cj[0] - ci[0])
            dy = abs(cj[1] - ci[1])

            if dx > AXIS_DOMINANCE_RATIO * max(dy, 1e-6):
                pair_arr = "horizontal"
            elif dy > AXIS_DOMINANCE_RATIO * max(dx, 1e-6):
                pair_arr = "vertical"
            else:
                return None

            if arrangement is None:
                arrangement = pair_arr
            elif arrangement != pair_arr:
                return None

    return arrangement


def _split_overlap_zone_with_box_diagonal(
    overlap_mask: np.ndarray,
    box_a,
    box_b,
    text_boxes_a: list | None = None,
    text_boxes_b: list | None = None,
    group_arrangement: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an overlap zone, choosing axis-aligned or diagonal lines.

    When *group_arrangement* is ``"horizontal"`` or ``"vertical"`` (all group
    members share that axis), the corresponding axis-aligned split is tried
    first.  Otherwise the diagonal is preferred, matching the previous default.
    """
    box_a = box_a.tolist() if hasattr(box_a, "tolist") else box_a
    box_b = box_b.tolist() if hasattr(box_b, "tolist") else box_b

    ox0 = max(box_a[0], box_b[0])
    oy0 = max(box_a[1], box_b[1])
    ox1 = min(box_a[2], box_b[2])
    oy1 = min(box_a[3], box_b[3])

    if ox1 <= ox0 or oy1 <= oy0 or not np.any(overlap_mask):
        return np.zeros_like(overlap_mask, dtype=bool), np.zeros_like(
            overlap_mask, dtype=bool
        )

    center_a = ((box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0)
    center_b = ((box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0)
    dx = center_b[0] - center_a[0]
    dy = center_b[1] - center_a[1]

    # Same-sign diagonal offsets mean the boxes are NW/SE or SE/NW relative to
    # each other, so the desired split is the overlap anti-diagonal. Otherwise,
    # use the main diagonal.
    if dx * dy >= 0:
        line_start = (ox1, oy0)
        line_end = (ox0, oy1)
    else:
        line_start = (ox0, oy0)
        line_end = (ox1, oy1)

    # Centre-based midpoint prevents asymmetric bubbles from claiming
    # junction text that belongs to the smaller neighbor.
    center_mid_x = (center_a[0] + center_b[0]) / 2.0
    center_mid_y = (center_a[1] + center_b[1]) / 2.0
    inset_x = min((ox1 - ox0) * 0.5, (ox1 - ox0) * OVERLAP_NUDGE_INSET_RATIO)
    inset_y = min((oy1 - oy0) * 0.5, (oy1 - oy0) * OVERLAP_NUDGE_INSET_RATIO)
    overlap_mid_x = float(np.clip(center_mid_x, ox0 + inset_x, ox1 - inset_x))
    overlap_mid_y = float(np.clip(center_mid_y, oy0 + inset_y, oy1 - inset_y))
    diag_line = (line_start, line_end)
    h_line = ((ox0, overlap_mid_y), (ox1, overlap_mid_y))
    v_line = ((overlap_mid_x, oy0), (overlap_mid_x, oy1))

    # Horizontal arrangement → boxes side-by-side → vertical split preferred.
    # Vertical arrangement   → boxes stacked      → horizontal split preferred.
    if group_arrangement == "horizontal":
        split_candidates = [v_line, diag_line, h_line]
    elif group_arrangement == "vertical":
        split_candidates = [h_line, diag_line, v_line]
    else:
        split_candidates = [diag_line, h_line, v_line]

    text_boxes_a = text_boxes_a or []
    text_boxes_b = text_boxes_b or []
    if text_boxes_a and text_boxes_b:
        for allow_text_overlap in (False, True):
            for candidate_start, candidate_end in split_candidates:
                split_masks = _split_overlap_zone_with_line(
                    overlap_mask,
                    center_a,
                    center_b,
                    candidate_start,
                    candidate_end,
                    text_boxes_a=text_boxes_a,
                    text_boxes_b=text_boxes_b,
                    require_text_safe_split=True,
                    allow_text_overlap=allow_text_overlap,
                )
                if split_masks is not None:
                    return split_masks

    # Non-text-safe fallback: try preferred candidate first, then diagonal.
    preferred_start, preferred_end = split_candidates[0]
    fallback_lines = [(preferred_start, preferred_end)]
    if (preferred_start, preferred_end) != (line_start, line_end):
        fallback_lines.append((line_start, line_end))
    for fallback_start, fallback_end in fallback_lines:
        split_masks = _split_overlap_zone_with_line(
            overlap_mask,
            center_a,
            center_b,
            fallback_start,
            fallback_end,
            text_boxes_a=text_boxes_a,
            text_boxes_b=text_boxes_b,
            require_text_safe_split=False,
        )
        if split_masks is not None:
            return split_masks

    return np.zeros_like(overlap_mask, dtype=bool), np.zeros_like(
        overlap_mask, dtype=bool
    )


def _expand_resolved_masks_within_parent(
    parent_mask: np.ndarray,
    resolved_masks: list[np.ndarray],
) -> list[np.ndarray]:
    """Grow resolved seed masks to cover the remaining parent-mask pixels."""
    if len(resolved_masks) == 0:
        return []

    assigned = np.zeros_like(parent_mask, dtype=bool)
    seed_masks = []
    distance_maps = []

    for mask in resolved_masks:
        seed = np.asarray(mask, dtype=bool)
        seed_masks.append(seed)
        assigned |= seed

        if np.any(seed):
            inv_seed = np.where(seed, 0, 1).astype(np.uint8)
            distance_maps.append(
                cv2.distanceTransform(inv_seed, cv2.DIST_L2, 5).astype(np.float32)
            )
        else:
            distance_maps.append(np.full(parent_mask.shape, np.inf, dtype=np.float32))

    remaining = np.logical_and(parent_mask, ~assigned)
    if not np.any(remaining):
        return [seed.astype(np.uint8) * 255 for seed in seed_masks]

    nearest_seed = np.argmin(np.stack(distance_maps, axis=0), axis=0)
    expanded_masks = []
    for idx, seed in enumerate(seed_masks):
        expanded = seed.copy()
        expanded[np.logical_and(remaining, nearest_seed == idx)] = True
        expanded_masks.append(expanded.astype(np.uint8) * 255)

    return expanded_masks


def _split_conjoined_mask(
    primary_mask,
    group_boxes: list,
    verbose: bool = False,
    osb_text_boxes: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Partition one mask into per-secondary masks for a conjoined group."""
    if primary_mask is None or len(group_boxes) == 0:
        return []

    base_mask = np.asarray(primary_mask) > 0
    if not np.any(base_mask):
        return [np.zeros_like(primary_mask, dtype=np.uint8) for _ in group_boxes]

    if len(group_boxes) == 1:
        return [base_mask.astype(np.uint8) * 255]

    img_h, img_w = base_mask.shape
    box_masks = [
        _build_rect_mask_from_box(box, img_h, img_w) > 0 for box in group_boxes
    ]
    resolved_masks = [np.logical_and(base_mask, box_mask) for box_mask in box_masks]
    text_boxes_for = None
    if osb_text_boxes is not None and len(osb_text_boxes) > 0:
        text_boxes_for = _match_text_boxes_to_bubbles(osb_text_boxes, group_boxes)

    for idx, mask in enumerate(resolved_masks):
        if not np.any(mask):
            resolved_masks[idx] = _seed_mask_from_box(base_mask, group_boxes[idx])

    group_arrangement = _detect_group_arrangement(group_boxes)

    overlap_count = 0
    for i in range(len(group_boxes)):
        for j in range(i + 1, len(group_boxes)):
            overlap_zone = np.logical_and(
                base_mask, np.logical_and(box_masks[i], box_masks[j])
            )
            if not np.any(overlap_zone):
                continue

            overlap_count += 1
            tba = text_boxes_for.get(i, []) if text_boxes_for else None
            tbb = text_boxes_for.get(j, []) if text_boxes_for else None
            split_i, split_j = _split_overlap_zone_with_box_diagonal(
                overlap_zone,
                group_boxes[i],
                group_boxes[j],
                text_boxes_a=tba,
                text_boxes_b=tbb,
                group_arrangement=group_arrangement,
            )

            resolved_masks[i][overlap_zone] = False
            resolved_masks[j][overlap_zone] = False
            resolved_masks[i] = np.logical_or(resolved_masks[i], split_i)
            resolved_masks[j] = np.logical_or(resolved_masks[j], split_j)

    if overlap_count > 0:
        log_message(
            f"Resolved {overlap_count} conjoined overlap zone(s)",
            verbose=verbose,
        )

    return _expand_resolved_masks_within_parent(base_mask, resolved_masks)


def _get_detection_metadata(
    source: str,
    orig_idx: int,
    primary_layout: LayoutDetections | None,
    secondary_results,
    conjoined_confidence: float,
):
    """Return confidence/class metadata for a detection source."""
    if source == "primary" and primary_layout is not None and len(primary_layout) > 0:
        if not 0 <= orig_idx < len(primary_layout):
            raise IndexError(
                f"Primary detection index {orig_idx} out of bounds for {len(primary_layout)} detections"
            )
        conf = float(primary_layout.confidence[orig_idx])
        cls_id = int(primary_layout.class_id[orig_idx])
        return conf, primary_layout.class_name(cls_id)

    if (
        source == "secondary"
        and secondary_results is not None
        and len(secondary_results.boxes) > 0
    ):
        if not 0 <= orig_idx < len(secondary_results.boxes.conf):
            raise IndexError(
                f"Secondary detection index {orig_idx} out of bounds for {len(secondary_results.boxes.conf)} detections"
            )
        conf = float(secondary_results.boxes.conf[orig_idx])
        cls_id = int(secondary_results.boxes.cls[orig_idx])
        cls_name = (
            secondary_results.names.get(cls_id, "speech_bubble")
            if hasattr(secondary_results, "names")
            else "speech_bubble"
        )
        return conf, cls_name

    return conjoined_confidence, "speech_bubble"


def _build_segmentation_detections(
    primary_boxes,
    grouping_primary_boxes,
    primary_sources,
    primary_layout: LayoutDetections | None,
    secondary_boxes,
    secondary_sources,
    secondary_results,
    simple_indices,
    conjoined_indices,
    img_h: int,
    img_w: int,
    conjoined_confidence: float,
    osb_text_boxes_np: np.ndarray | None = None,
    verbose: bool = False,
    sam_masks: list | None = None,
    synthetic_conjoined_groups: list | None = None,
):
    """Build final detections from masks, including conjoined-mask partitioning."""
    detections = []

    for idx in simple_indices:
        source, orig_idx = primary_sources[idx]
        box = primary_boxes[idx]
        conf, cls_name = _get_detection_metadata(
            source,
            orig_idx,
            primary_layout,
            secondary_results,
            conjoined_confidence,
        )

        sam_mask = None
        if sam_masks is not None and sam_masks[idx] is not None:
            sam_mask = sam_masks[idx]
        elif source == "primary":
            sam_mask = _extract_layout_mask(primary_layout, orig_idx)

        if sam_mask is None:
            sam_mask = _build_rect_mask_from_box(box, img_h, img_w)

        x0_f, y0_f, x1_f, y1_f = box.tolist()
        detections.append(
            {
                "bbox": (
                    round(x0_f),
                    round(y0_f),
                    round(x1_f),
                    round(y1_f),
                ),
                "confidence": conf,
                "class": cls_name,
                "sam_mask": sam_mask,
            }
        )

    for p_idx, s_indices in conjoined_indices:
        parent_source, parent_orig_idx = primary_sources[p_idx]

        # The parent box must enclose all children for correct mask splitting
        group_stack = torch.cat(
            [primary_boxes[p_idx].unsqueeze(0)]
            + [secondary_boxes[s_idx].unsqueeze(0) for s_idx in s_indices],
            dim=0,
        )
        combined_parent_box = torch.cat(
            [
                group_stack[:, :2].min(dim=0).values,
                group_stack[:, 2:].max(dim=0).values,
            ]
        )

        parent_box = combined_parent_box
        grouping_parent_box = combined_parent_box
        parent_mask = None

        if sam_masks is not None and sam_masks[p_idx] is not None:
            parent_mask = sam_masks[p_idx]
        elif parent_source == "primary":
            parent_mask = _extract_layout_mask(primary_layout, parent_orig_idx)

        if parent_mask is None:
            parent_mask = _build_rect_mask_from_box(parent_box, img_h, img_w)

        group_boxes = [secondary_boxes[s_idx] for s_idx in s_indices]
        group_osb = _get_group_osb_text_boxes(osb_text_boxes_np, grouping_parent_box)

        parent_mask = _pad_parent_mask_with_uncovered_boxes(
            parent_mask, group_boxes, img_h, img_w
        )

        split_masks = _split_conjoined_mask(
            parent_mask,
            group_boxes,
            verbose=verbose,
            osb_text_boxes=group_osb,
        )

        group_bboxes = []
        for b in group_boxes:
            bx0, by0, bx1, by1 = b.tolist() if hasattr(b, "tolist") else b
            group_bboxes.append((round(bx0), round(by0), round(bx1), round(by1)))

        for local_idx, s_idx in enumerate(s_indices):
            source, orig_idx = secondary_sources[s_idx]
            box = secondary_boxes[s_idx]
            conf, cls_name = _get_detection_metadata(
                source,
                orig_idx,
                primary_layout,
                secondary_results,
                conjoined_confidence,
            )
            detection = {
                "bbox": group_bboxes[local_idx],
                "confidence": conf,
                "class": cls_name,
                "sam_mask": split_masks[local_idx],
            }
            detection["conjoined_neighbor_bboxes"] = [
                bbox for idx, bbox in enumerate(group_bboxes) if idx != local_idx
            ]
            detections.append(detection)

    # Synthetic conjoined groups (primary-only, no parent detection)
    for sg in synthetic_conjoined_groups or []:
        parent_mask = sg.get("parent_mask")
        parent_box = sg["parent_box"]
        member_indices = sg["member_indices"]

        if parent_mask is None and primary_layout is not None:
            union_mask = None
            for p_idx in member_indices:
                member_source, member_orig_idx = primary_sources[p_idx]
                if member_source != "primary":
                    continue
                member_mask = _extract_layout_mask(primary_layout, member_orig_idx)
                if member_mask is not None:
                    union_mask = (
                        member_mask
                        if union_mask is None
                        else np.maximum(union_mask, member_mask)
                    )
            parent_mask = union_mask

        if parent_mask is None:
            parent_mask = _build_rect_mask_from_box(parent_box, img_h, img_w)

        group_boxes = [grouping_primary_boxes[idx] for idx in member_indices]
        group_osb = _get_group_osb_text_boxes(osb_text_boxes_np, parent_box)

        parent_mask = _pad_parent_mask_with_uncovered_boxes(
            parent_mask, group_boxes, img_h, img_w
        )

        split_masks = _split_conjoined_mask(
            parent_mask,
            group_boxes,
            verbose=verbose,
            osb_text_boxes=group_osb,
        )

        group_bboxes = []
        for b in group_boxes:
            bx0, by0, bx1, by1 = b.tolist() if hasattr(b, "tolist") else b
            group_bboxes.append((round(bx0), round(by0), round(bx1), round(by1)))

        for local_idx, p_idx in enumerate(member_indices):
            source, orig_idx = primary_sources[p_idx]
            conf, cls_name = _get_detection_metadata(
                source,
                orig_idx,
                primary_layout,
                secondary_results,
                conjoined_confidence,
            )
            detection = {
                "bbox": group_bboxes[local_idx],
                "confidence": conf,
                "class": cls_name,
                "sam_mask": split_masks[local_idx],
                "conjoined_neighbor_bboxes": [
                    bbox for idx, bbox in enumerate(group_bboxes) if idx != local_idx
                ],
            }
            detections.append(detection)

    return detections


def _split_secondary_classes(
    names: dict,
    secondary_cls,
    secondary_boxes,
    secondary_sources: list,
):
    """Extract RT-DETR `bubble` boxes for conjoined splitting and `text_bubble` boxes
    for text-safe split cuts, ignoring `text_free`."""
    bubble_id = None
    text_bubble_id = None
    for cid, cname in names.items():
        if cname == "bubble":
            bubble_id = cid
        elif cname == "text_bubble":
            text_bubble_id = cid

    filtered_boxes = []
    filtered_sources = []
    text_bubble_boxes = []
    for i, s_box in enumerate(secondary_boxes):
        _, secondary_idx = secondary_sources[i]
        cls_id = int(secondary_cls[secondary_idx])
        if text_bubble_id is not None and cls_id == text_bubble_id:
            text_bubble_boxes.append(s_box.detach().cpu().numpy())
            continue
        if bubble_id is None or cls_id == bubble_id:
            filtered_boxes.append(s_box)
            filtered_sources.append(secondary_sources[i])

    bubble_boxes = (
        torch.stack(filtered_boxes) if filtered_boxes else secondary_boxes[:0]
    )
    text_bubble_np = (
        np.asarray(text_bubble_boxes, dtype=np.float32) if text_bubble_boxes else None
    )
    return bubble_boxes, filtered_sources, text_bubble_np


def _add_missed_secondary_boxes(
    primary_boxes: torch.Tensor,
    primary_sources: list,
    secondary_boxes: torch.Tensor,
    secondary_sources: list,
    secondary_confs: torch.Tensor | None,
    narration_boxes: list[list[float]],
    min_confidence: float,
):
    """Append high-confidence secondary bubbles uncovered by RF-DETR bubbles or narrations."""
    new_boxes = []
    new_box_sources = []
    existing_boxes = (primary_boxes.tolist() if len(primary_boxes) > 0 else []) + list(
        narration_boxes
    )

    for i, s_box in enumerate(secondary_boxes):
        _, orig_idx = secondary_sources[i]
        if (
            secondary_confs is not None
            and float(secondary_confs[orig_idx]) < min_confidence
        ):
            continue

        s_box_list = s_box.tolist()
        is_covered = False
        for existing in existing_boxes:
            if (
                _calculate_ioa(s_box_list, existing) > IOA_OVERLAP_THRESHOLD
                or _calculate_ioa(existing, s_box_list) > IOA_OVERLAP_THRESHOLD
            ):
                is_covered = True
                break

        if not is_covered:
            new_boxes.append(s_box)
            new_box_sources.append(secondary_sources[i])

    if new_boxes:
        log_message(
            f"Found {len(new_boxes)} missed bubbles from secondary RT-DETR model",
            always_print=True,
        )
        new_boxes_tensor = torch.stack(new_boxes).to(
            device=primary_boxes.device, dtype=primary_boxes.dtype
        )
        if len(primary_boxes) > 0:
            primary_boxes = torch.cat((primary_boxes, new_boxes_tensor), dim=0)
        else:
            primary_boxes = new_boxes_tensor
        primary_sources.extend(new_box_sources)
    return primary_boxes, primary_sources


def _sam_masks_for_boxes(
    image_pil: Image.Image,
    primary_boxes,
    secondary_boxes,
    simple_indices: list,
    conjoined_indices: list,
    synthetic_conjoined_groups: list[dict],
    processor,
    sam_model_instance,
    device,
    img_h: int,
    img_w: int,
    sam_model_name: str,
    verbose: bool,
) -> list:
    """Run SAM on simple, conjoined-parent, and synthetic-parent boxes in one batch.

    Returns per-primary-box masks (None where not prompted); synthetic group parent
    masks are stored on the groups in place."""
    boxes_to_process = []
    process_indices = []

    for idx in simple_indices:
        boxes_to_process.append(primary_boxes[idx])
        process_indices.append(idx)

    for p_idx, s_indices in conjoined_indices:
        # SAM needs the prompt box to cover all children for a usable mask
        group_stack = torch.cat(
            [primary_boxes[p_idx].unsqueeze(0)]
            + [secondary_boxes[s_idx].unsqueeze(0) for s_idx in s_indices],
            dim=0,
        )
        combined_parent_box = torch.cat(
            [
                group_stack[:, :2].min(dim=0).values,
                group_stack[:, 2:].max(dim=0).values,
            ]
        )
        boxes_to_process.append(combined_parent_box)
        process_indices.append(p_idx)

    # Append synthetic conjoined parent boxes to the same SAM batch
    synth_start_idx = len(boxes_to_process)
    for sg in synthetic_conjoined_groups:
        boxes_to_process.append(sg["parent_box"])

    sam_masks_for_primary = [None] * len(primary_boxes)
    if boxes_to_process:
        all_boxes_tensor = torch.stack(boxes_to_process)

        total_boxes = len(boxes_to_process)
        simple_count = len(simple_indices)
        conjoined_parent_count = len(conjoined_indices)
        synth_parent_count = len(synthetic_conjoined_groups)

        parts = []
        if simple_count:
            parts.append(f"{simple_count} simple")
        if conjoined_parent_count:
            parts.append(f"{conjoined_parent_count} conjoined parents")
        if synth_parent_count:
            parts.append(f"{synth_parent_count} synthetic conjoined parents")
        if len(parts) > 1:
            log_message(
                f"Processing {total_boxes} bubbles ({' + '.join(parts)})...",
                verbose=verbose,
            )
        else:
            log_message(
                f"Processing {total_boxes} simple bubbles...",
                verbose=verbose,
            )

        all_masks_bool = _process_simple_bubbles(
            image_pil,
            all_boxes_tensor,
            list(range(len(boxes_to_process))),
            processor,
            sam_model_instance,
            device,
        )

        for i, (mask_bool, box) in enumerate(
            zip(all_masks_bool, boxes_to_process, strict=False)
        ):
            x0_f, y0_f, x1_f, y1_f = box.tolist()
            x0 = int(np.floor(max(0, min(x0_f, img_w))))
            y0 = int(np.floor(max(0, min(y0_f, img_h))))
            x1 = int(np.ceil(max(0, min(x1_f, img_w))))
            y1 = int(np.ceil(max(0, min(y1_f, img_h))))

            if x1 > x0 and y1 > y0:
                clipped_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                clipped_mask[y0:y1, x0:x1] = mask_bool[y0:y1, x0:x1] * np.uint8(255)
            else:
                clipped_mask = mask_bool.astype(np.uint8) * 255

            if i < synth_start_idx:
                sam_masks_for_primary[process_indices[i]] = clipped_mask
            else:
                sg_idx = i - synth_start_idx
                synthetic_conjoined_groups[sg_idx]["parent_mask"] = clipped_mask

        log_message(
            f"Generated {len(all_masks_bool)} primary masks with {sam_model_name}",
            always_print=True,
        )
    return sam_masks_for_primary


def detect_speech_bubbles(
    image_path: Path,
    confidence: float = 0.40,
    verbose: bool = False,
    device=None,
    seg_model: str = "rfdetr",
    conjoined_detection: bool = True,
    conjoined_confidence: float = 0.65,
    image_override: Image.Image | None = None,
    hf_token: str = "",
    narration_confidence: float | None = None,
):
    """Detect speech bubbles using RF-DETR-Seg 2XL and optional RT-DETR conjoined/fallback + SAM refinement.

    Args:
        image_path (Path): Path to the input image
        confidence (float): Confidence threshold for speech bubble detections (also gates RT-DETR fallback rescues)
        verbose (bool): Whether to show detailed processing information
        device (torch.device, optional): The device to run the model on. Autodetects if None.
        seg_model (str): Segmentation model ("rfdetr", "sam2", "sam3")
        conjoined_detection (bool): Whether to enable secondary RT-DETR for conjoined splitting and missed-bubble fallback
        conjoined_confidence (float): Confidence threshold for secondary RT-DETR model (conjoined bubble splitting)
        image_override (Image.Image, optional): PIL Image to use instead of loading from path
        hf_token (str): Optional Hugging Face token for gated/private model downloads

    Returns:
        tuple[list, list]: (speech bubble detections, narration_block boxes from RF-DETR)
    """
    detections = []
    text_free_boxes: list[list[float]] = []

    _device = device if device is not None else get_best_device()
    try:
        if image_override is not None:
            image_pil = (
                image_override
                if image_override.mode == "RGB"
                else image_override.convert("RGB")
            )
            image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        else:
            image_cv = cv2.imread(str(image_path))
            if image_cv is None:
                raise ImageProcessingError(f"Could not read image at {image_path}")
            image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        log_message(
            f"Processing image: {image_path.name} ({image_cv.shape[1]}x{image_cv.shape[0]})",
            verbose=verbose,
        )
    except Exception as e:
        raise ImageProcessingError(f"Error loading image: {e}") from e

    model_manager = get_model_manager()
    cache = get_cache()
    narr_conf = (
        float(confidence)
        if narration_confidence is None
        else float(narration_confidence)
    )
    query_conf = min(float(confidence), narr_conf)
    try:
        layout = detect_comic_layout(
            image_pil,
            model_manager,
            cache,
            query_conf,
            token=hf_token or None,
            verbose=verbose,
        )
    except Exception as e:
        raise ModelError(f"Error running RF-DETR layout detection: {e}") from e

    primary_layout = layout.filter(
        class_ids=(CLASS_SPEECH_BUBBLE,), min_confidence=confidence
    )
    narration_layout = layout.filter(
        class_ids=(CLASS_NARRATION_BLOCK,), min_confidence=narr_conf
    )
    text_free_boxes = [box.tolist() for box in narration_layout.xyxy]

    if len(primary_layout) > 0:
        primary_boxes = torch.from_numpy(primary_layout.xyxy).to(
            device=_device, dtype=torch.float32
        )
        primary_confs = torch.from_numpy(primary_layout.confidence).to(
            device=_device, dtype=torch.float32
        )
    else:
        primary_boxes = torch.empty((0, 4), device=_device, dtype=torch.float32)
        primary_confs = torch.empty((0,), device=_device, dtype=torch.float32)

    primary_sources = [("primary", idx) for idx in range(len(primary_boxes))]

    if len(primary_boxes) > 1:
        original_count = len(primary_boxes)
        primary_boxes, keep_indices = _deduplicate_primary_boxes(
            primary_boxes, primary_confs, IOU_DUPLICATE_THRESHOLD
        )
        primary_sources = [primary_sources[idx] for idx in keep_indices]
        if len(primary_boxes) < original_count:
            log_message(
                f"Removed {original_count - len(primary_boxes)} duplicate detections",
                verbose=verbose,
            )

    if len(primary_boxes) > 1:
        original_count = len(primary_boxes)
        primary_boxes, primary_sources = _remove_contained_boxes(
            primary_boxes, primary_sources
        )
        if len(primary_boxes) < original_count:
            log_message(
                f"Removed {original_count - len(primary_boxes)} contained detections",
                verbose=verbose,
            )

    if len(primary_boxes) > 0:
        log_message(
            f"Detected {len(primary_boxes)} speech bubbles with RF-DETR",
            always_print=True,
        )

    secondary_boxes = torch.tensor([])
    secondary_sources = []
    secondary_results = None
    split_text_boxes_np: np.ndarray | None = None
    use_sam = seg_model in ("sam2", "sam3")
    if conjoined_detection:
        secondary_model = model_manager.load_rtdetr_conjoined_bubble()
        log_message(
            "Loaded secondary RT-DETR model for conjoined/fallback detection",
            verbose=verbose,
        )

        # RT-DETR-v2 (ogkalu) was trained at 640; handles conjoined splitting + missed-bubble fallback.
        secondary_results = secondary_model(
            image_cv,
            conf=conjoined_confidence,
            device=_device,
            verbose=False,
            imgsz=640,
        )[0]
        raw_secondary_boxes = (
            secondary_results.boxes.xyxy
            if secondary_results.boxes is not None
            else torch.tensor([])
        )
        raw_secondary_sources = [
            ("secondary", idx) for idx in range(len(raw_secondary_boxes))
        ]

        if len(raw_secondary_boxes) > 0 and hasattr(secondary_model, "names"):
            secondary_boxes, secondary_sources, split_text_boxes_np = (
                _split_secondary_classes(
                    secondary_model.names,
                    secondary_results.boxes.cls,
                    raw_secondary_boxes,
                    raw_secondary_sources,
                )
            )
        else:
            secondary_boxes = raw_secondary_boxes
            secondary_sources = raw_secondary_sources

        if len(secondary_boxes) > 1:
            orig_sec_count = len(secondary_boxes)
            secondary_boxes, secondary_sources = _remove_contained_boxes(
                secondary_boxes, secondary_sources
            )
            if len(secondary_boxes) < orig_sec_count:
                log_message(
                    f"Removed {orig_sec_count - len(secondary_boxes)} contained secondary detections",
                    verbose=verbose,
                )

        if len(secondary_boxes) > 0:
            secondary_confs = (
                secondary_results.boxes.conf
                if secondary_results is not None and secondary_results.boxes is not None
                else None
            )
            primary_boxes, primary_sources = _add_missed_secondary_boxes(
                primary_boxes,
                primary_sources,
                secondary_boxes,
                secondary_sources,
                secondary_confs,
                text_free_boxes,
                min_confidence=confidence,
            )

    if len(primary_boxes) == 0:
        log_message("No detections found", verbose=verbose)
        return detections, text_free_boxes

    grouping_primary_boxes = primary_boxes.clone()

    conjoined_indices = []
    simple_indices = list(range(len(primary_boxes)))
    if len(secondary_boxes) > 0 and conjoined_detection:
        log_message("Categorizing detections (simple vs conjoined)...", verbose=verbose)
        conjoined_indices, simple_indices = _categorize_detections(
            grouping_primary_boxes, secondary_boxes, ioa_threshold=IOA_THRESHOLD
        )
        log_message(
            f"Found {len(simple_indices)} simple bubbles and {len(conjoined_indices)} conjoined groups",
            verbose=verbose,
        )
        if len(conjoined_indices) > 0:
            log_message(
                f"Detected {len(conjoined_indices)} conjoined speech bubbles with RT-DETR",
                always_print=True,
            )
    else:
        log_message(
            f"No secondary detections, processing all {len(simple_indices)} as simple bubbles",
            verbose=verbose,
        )

    # Detect primary boxes that overlap each other — likely per-section bboxes
    # for a conjoined bubble that the primary detector split into separate boxes.
    synthetic_conjoined_groups: list[dict] = []
    if len(simple_indices) > 1:
        synth_groups, simple_indices = _detect_overlapping_primaries(
            grouping_primary_boxes, simple_indices, verbose=verbose
        )
        for member_indices in synth_groups:
            member_stack = grouping_primary_boxes[member_indices]
            parent_box = torch.cat(
                [
                    member_stack[:, :2].min(dim=0).values,
                    member_stack[:, 2:].max(dim=0).values,
                ]
            )
            synthetic_conjoined_groups.append(
                {
                    "member_indices": member_indices,
                    "parent_box": parent_box,
                    "parent_mask": None,
                }
            )

    img_h, img_w = image_cv.shape[:2]

    def build_detections(sam_masks=None):
        return _build_segmentation_detections(
            primary_boxes,
            grouping_primary_boxes,
            primary_sources,
            primary_layout,
            secondary_boxes,
            secondary_sources,
            secondary_results,
            simple_indices,
            conjoined_indices,
            img_h,
            img_w,
            conjoined_confidence,
            osb_text_boxes_np=split_text_boxes_np,
            verbose=verbose,
            sam_masks=sam_masks,
            synthetic_conjoined_groups=synthetic_conjoined_groups,
        )

    if not use_sam:
        log_message("SAM disabled, using RF-DETR segmentation masks", verbose=verbose)
        return build_detections(), text_free_boxes

    sam_model_name = "SAM 3" if seg_model == "sam3" else "SAM 2.1"
    log_message(f"Applying {sam_model_name} segmentation refinement", verbose=verbose)
    sam_cache_key = cache.get_sam_cache_key(
        image_pil,
        primary_boxes,
        seg_model,
        conjoined_detection,
        conjoined_confidence,
    )
    cached_sam = cache.get_sam_masks(sam_cache_key)

    if cached_sam is not None:
        log_message("  - Using cached SAM masks", always_print=True)
        return cached_sam, text_free_boxes

    if seg_model == "sam3":
        processor, sam_model_instance = model_manager.load_sam3(
            token=hf_token, verbose=verbose
        )
    else:
        processor, sam_model_instance = model_manager.load_sam2(verbose=verbose)

    sam_masks_for_primary = _sam_masks_for_boxes(
        image_pil,
        primary_boxes,
        secondary_boxes,
        simple_indices,
        conjoined_indices,
        synthetic_conjoined_groups,
        processor,
        sam_model_instance,
        _device,
        img_h,
        img_w,
        sam_model_name,
        verbose,
    )
    detections = build_detections(sam_masks_for_primary)

    log_message(
        f"{sam_model_name} segmentation completed successfully", verbose=verbose
    )
    cache.set_sam_masks(sam_cache_key, detections)

    return detections, text_free_boxes


def detect_panels(
    image_path: Path,
    confidence: float = 0.45,
    device=None,
    verbose: bool = False,
    image_override: Image.Image | None = None,
    hf_token: str = "",
) -> list[tuple[int, int, int, int]]:
    """Detect manga/comic panels using the RF-DETR layout model (`frame` class).

    Args:
        image_path (Path): Path to the input image
        confidence (float): Confidence threshold for panel detections
        device (torch.device, optional): Unused (model manager owns device); kept for call clarity.
        verbose (bool): Whether to show detailed processing information
        image_override (Image.Image, optional): PIL Image to use instead of loading from path
        hf_token (str): Optional Hugging Face token for private model downloads

    Returns:
        list: List of tuples (x1, y1, x2, y2) representing panel bounding boxes.
    """
    del device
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
        log_message(
            f"Processing image for panel detection: {image_path.name if image_path else 'override'} "
            f"({image_pil.width}x{image_pil.height})",
            verbose=verbose,
        )
    except Exception as e:
        raise ImageProcessingError(f"Error loading image: {e}") from e

    model_manager = get_model_manager()
    cache = get_cache()
    try:
        layout = detect_comic_layout(
            image_pil,
            model_manager,
            cache,
            confidence,
            token=hf_token or None,
            verbose=verbose,
        )
        frames = layout.filter(class_ids=(CLASS_FRAME,), min_confidence=confidence)
        if len(frames) == 0:
            log_message("No panels detected", verbose=verbose)
            return []

        frame_boxes = frames.xyxy
        frame_confs = frames.confidence
        valid_mask = (frame_boxes[:, 2] - frame_boxes[:, 0] >= MIN_PANEL_SIDE_PX) & (
            frame_boxes[:, 3] - frame_boxes[:, 1] >= MIN_PANEL_SIDE_PX
        )
        if not valid_mask.all():
            frame_boxes = frame_boxes[valid_mask]
            frame_confs = frame_confs[valid_mask]
            if len(frame_boxes) == 0:
                log_message("No valid panels after size filtering", verbose=verbose)
                return []

        if len(frame_boxes) > 1:
            deduped, _ = _deduplicate_primary_boxes(
                torch.from_numpy(frame_boxes),
                torch.from_numpy(frame_confs),
                IOU_DUPLICATE_THRESHOLD,
            )
            frame_boxes = deduped.numpy()

        return [
            (
                round(float(box[0])),
                round(float(box[1])),
                round(float(box[2])),
                round(float(box[3])),
            )
            for box in frame_boxes
        ]
    except Exception as e:
        log_message(
            f"Panel detection failed: {e}. Proceeding without panel information.",
            always_print=True,
        )
        return []
