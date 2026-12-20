import base64
import math
import random
import re
import unicodedata
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from core.batch_coordinator import (
    expanded_mask_bbox,
    partition_non_overlapping_waves,
    paste_image_region,
)
from core.config import MangaTranslatorConfig, get_provider_api_key
from core.image.glyph_mask import THRESHOLD as GLYPH_THRESHOLD
from core.image.glyph_mask import (
    VERIFIED_LETTER_OVERLAP,
    _overlap_share,
    glyph_dilation_radius,
    group_glyphs,
    lama_box_margin,
    texts_sharing_detections,
    verified_glyph_boxes,
)
from core.image.image_utils import (
    cv2_to_pil,
    pil_to_cv2,
    process_bubble_image_cached,
    resize_lanczos_antiring,
)
from core.image.inpainting import make_flux_inpainter
from core.image.ocr_detection import (
    HayaiOcrScore,
    OutsideTextDetector,
    score_crops_with_hayai_ocr,
)
from core.image.page_glyph_map import PageGlyphMap
from core.image.tilt_detection import (
    compute_effective_tilt_angle,
    detect_crop_tilt_angle,
)
from core.ml.model_manager import get_model_manager
from core.ml.rfdetr_layout import CLASS_NARRATION_BLOCK
from utils.cancellation import raise_if_cancelled
from utils.exceptions import CancellationError, ImageProcessingError
from utils.logging import log_message
from utils.model_metadata import (
    FLUX_SDNQ_QUANT_LABELS,
    flux_method_backends,
)

OSB_EXPANSION_PIXEL_BUFFER = 5  # for bubbles, nearby OSB regions, panels
OSB_SOLID_RATIO_THRESHOLD = (
    0.95  # Stricter than interior sampling because border ring has no text mask noise
)
OSB_COLOR_TOLERANCE = 15
OSB_EXPANSION_PX = 2
OSB_WHITE_SNAP_THRESH = 245
OSB_BLACK_SNAP_THRESH = 10
# Share of strongly colored pixels that marks a color page; B/W scans with stray tints
# measured at most 1%, color pages 8% or more
OSB_COLOR_PAGE_MIN_FRACTION = 0.05
# Share of a color page's glyph cores that must be strongly colored for the letters to
# keep that hue; colored SFX measured 0.79-0.99, black text whose glyph map spills onto
# tinted paper, and mixed red and black captions, at most 0.36
OSB_GLYPH_HUE_MIN_SHARE = 0.6
# Minimum LAB contrast between a colored glyph hue and the region's non-letter background;
# real colored SFX measured >=78, while blue system-box backgrounds bleeding in measured <=42
OSB_GLYPH_HUE_MIN_BG_LAB_DIST = 55.0
# Half-width (OpenCV 0..179 hue units, i.e. ±12°) of the circular window used to
# isolate the dominant hue cluster when a text box mixes multiple colors or gradients
OSB_GLYPH_HUE_WINDOW_HALF_WIDTH = 6
# OSB model confidence on crops that confirms a text region the page-level pass missed
OSB_RECOVERY_CONFIDENCE = 0.35
# The page-level SFX OSB confidence (the default) that OSB_RECOVERY_CONFIDENCE was tuned at
OSB_RECOVERY_REFERENCE_CONFIDENCE = 0.35
OSB_RECOVERY_NARRATION_CONFIDENCE = 0.45
OSB_RECOVERY_NARRATION_REFERENCE_CONFIDENCE = 0.45
# Drop mid/low-confidence OSB detections where SAM-TS-L sees no text at all
OSB_ZERO_GLYPH_MAX_CONF = 0.60
OSB_ZERO_GLYPH_MAX_PROB = 0.30
# Hayai OCR false-positive filtering thresholds, tuned on 289 OSB detections across
# 100 manga/manhwa/comic pages (10/12 art FPs dropped, 0/277 real texts dropped)
OSB_FP_SCORE_THRESHOLD = 0.0032
OSB_FP_MIN_ENTROPY = 3.0
OSB_PAGE_NUMBER_MARGIN_RATIO = 0.10
OSB_PAGE_NUMBER_MAX_AREA_RATIO = 0.05


def _composites_glyphs(config: MangaTranslatorConfig) -> bool:
    """Whether edit-model inpaints are pasted only over the letters."""
    return config.outside_text.inpainting_method not in (
        "lama_manga",
        "opencv",
        "none",
    ) and bool(config.outside_text.preserve_art)


@dataclass
class OutsideTextWork:
    """Prepared outside-text state: translation data ready, inpaint still pending."""

    pil_image: Image.Image
    config: MangaTranslatorConfig
    image_path: str | Path
    image_format: str | None
    verbose: bool
    outside_text_results: list
    raw_outside_text_results: list
    original_text_colors: dict
    total_bubble_mask: Any
    outside_detector: Any
    mask_groups: list
    img_w: int
    img_h: int
    mime_type: str
    cv2_ext: str
    outside_text_data: list[dict[str, Any]] = field(default_factory=list)
    is_color_page: bool = False
    glyph_map: PageGlyphMap | None = None

    def __post_init__(self):
        if self.glyph_map is None:
            self.glyph_map = PageGlyphMap.for_page(
                self.pil_image, self.config, self.verbose
            )


def _build_outside_text_data(
    pil_image: Image.Image,
    outside_text_results,
    raw_outside_text_results,
    original_text_colors,
    extracted_text_colors,
    none_skipped_clip_bboxes,
    mime_type: str,
    cv2_ext: str,
    config: MangaTranslatorConfig,
    verbose: bool,
    glyph_map: PageGlyphMap | None,
    extracted_outline_colors: dict | None = None,
    bubble_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    outside_text_data = []
    original_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    for expanded_res, raw_res in zip(
        outside_text_results, raw_outside_text_results, strict=False
    ):
        bbox_coords, conf, cls_id = expanded_res
        raw_coords, _, _ = raw_res

        x1, y1, x2, y2 = [int(c) for c in bbox_coords]
        bbox_tuple = (x1, y1, x2, y2)
        raw_bbox_tuple = tuple(int(c) for c in raw_coords)
        rx1, ry1, rx2, ry2 = raw_bbox_tuple

        rx1 = max(0, min(original_cv_image.shape[1], rx1))
        ry1 = max(0, min(original_cv_image.shape[0], ry1))
        rx2 = max(0, min(original_cv_image.shape[1], rx2))
        ry2 = max(0, min(original_cv_image.shape[0], ry2))
        if rx2 > rx1 and ry2 > ry1:
            outside_text_image_cv = original_cv_image[ry1:ry2, rx1:rx2].copy()
        else:
            outside_text_image_cv = original_cv_image[y1:y2, x1:x2].copy()
        outside_text_image_pil = cv2_to_pil(outside_text_image_cv)
        original_crop_pil = cv2_to_pil(original_cv_image[y1:y2, x1:x2].copy())

        osb_resize_method = (
            "none" if config.test_mode else config.translation.resize_method
        )

        if osb_resize_method == "model":
            model_manager = get_model_manager()
            upscale_model = model_manager.load_upscale(verbose=verbose)
            final_text_pil = process_bubble_image_cached(
                outside_text_image_pil,
                upscale_model,
                config.device,
                config.translation.osb_min_side_pixels,
                "min",
                "model",
                verbose,
            )
            model_manager.clear_cache()
        elif osb_resize_method == "model_lite":
            model_manager = get_model_manager()
            upscale_model = model_manager.load_upscale_lite(verbose=verbose)
            final_text_pil = process_bubble_image_cached(
                outside_text_image_pil,
                upscale_model,
                config.device,
                config.translation.osb_min_side_pixels,
                "min",
                "model_lite",
                verbose,
            )
            model_manager.clear_cache()
        elif osb_resize_method == "lanczos":
            w, h = outside_text_image_pil.size
            min_side = min(w, h)
            if min_side < config.translation.osb_min_side_pixels:
                scale_factor = config.translation.osb_min_side_pixels / min_side
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                resized_text = resize_lanczos_antiring(
                    outside_text_image_pil, (new_w, new_h)
                )
            else:
                resized_text = outside_text_image_pil
            final_text_pil = resized_text
        else:
            final_text_pil = outside_text_image_pil

        outside_text_image_cv = pil_to_cv2(final_text_pil)

        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        aspect_ratio = float(h) / float(w)

        needs_text_bg = False
        if none_skipped_clip_bboxes:
            bcx = (x1 + x2) / 2
            bcy = (y1 + y2) / 2
            for clip_bbox in none_skipped_clip_bboxes:
                cx1, cy1, cx2, cy2 = clip_bbox
                if cx1 <= bcx <= cx2 and cy1 <= bcy <= cy2:
                    needs_text_bg = True
                    break

        angle_deg, tilt_conf, obb_dims, tilt_axis = (
            0.0,
            0.0,
            (float(w), float(h)),
            "none",
        )
        osb_tilt_estimation_side_pixels = 256
        if config.outside_text.follow_tilt and rx2 > rx1 and ry2 > ry1:
            glyph_prob = None if glyph_map is None else glyph_map.get()
            ink_mask = None
            if glyph_prob is not None:
                ink_mask = glyph_prob[ry1:ry2, rx1:rx2] > GLYPH_THRESHOLD
                if (
                    bubble_mask is not None
                    and bubble_mask.shape == glyph_prob.shape[:2]
                ):
                    ink_mask = ink_mask & ~bubble_mask[ry1:ry2, rx1:rx2]
            angle_deg, tilt_conf, obb_dims, tilt_axis = detect_crop_tilt_angle(
                crop_cv=original_cv_image[ry1:ry2, rx1:rx2],
                # original_text_colors flags a dark background, i.e. light ink
                is_dark_text=not original_text_colors.get(raw_bbox_tuple, False),
                max_side=osb_tilt_estimation_side_pixels,
                ink_mask=ink_mask,
            )

        try:
            is_success, buffer = cv2.imencode(cv2_ext, outside_text_image_cv)
        except Exception as e:
            raise ImageProcessingError(
                f"Error encoding outside text bbox {(x1, y1, x2, y2)}: {e}"
            ) from e
        if not is_success:
            raise ImageProcessingError(
                f"Failed to encode outside text bbox {(x1, y1, x2, y2)}"
            )
        image_b64 = base64.b64encode(buffer).decode("utf-8")
        outside_text_data.append(
            {
                "bbox": bbox_tuple,
                "original_bbox": raw_bbox_tuple,
                "confidence": conf,
                "is_outside_text": True,
                "osb_type": ("narration" if cls_id == CLASS_NARRATION_BLOCK else "sfx"),
                "image_b64": image_b64,
                "mime_type": mime_type,
                "is_dark_text": original_text_colors.get(raw_bbox_tuple, True),
                "text_color_rgb": extracted_text_colors.get(raw_bbox_tuple),
                "outline_color_rgb": (
                    extracted_outline_colors.get(raw_bbox_tuple)
                    if extracted_outline_colors
                    else None
                ),
                "aspect_ratio": aspect_ratio,
                "needs_text_background": needs_text_bg,
                "original_crop_pil": original_crop_pil,
                "tilt_deg": angle_deg,
                "tilt_conf": tilt_conf,
                "tilt_axis": tilt_axis,
                "oriented_dimensions": obb_dims,
            }
        )

    return outside_text_data


def _apply_inpaint_render_metadata(
    outside_text_data: list[dict[str, Any]],
    extracted_text_colors: dict,
    none_skipped_clip_bboxes: set,
    extracted_outline_colors: dict | None = None,
) -> None:
    """Update existing OSB entries in-place with render-only fields from inpainting."""
    for item in outside_text_data:
        raw_bbox_tuple = item.get("original_bbox")
        bbox = item.get("bbox")
        if raw_bbox_tuple is not None and raw_bbox_tuple in extracted_text_colors:
            item["text_color_rgb"] = extracted_text_colors[raw_bbox_tuple]
        elif item.get("text_color_rgb") is None and extracted_text_colors and bbox:
            x1, y1, x2, y2 = bbox
            bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
            for key, color in extracted_text_colors.items():
                if key in (raw_bbox_tuple, bbox):
                    item["text_color_rgb"] = color
                    break
                if (
                    isinstance(key, tuple)
                    and len(key) == 4
                    and key[0] <= bcx <= key[2]
                    and key[1] <= bcy <= key[3]
                ):
                    item["text_color_rgb"] = color
                    break

        if extracted_outline_colors:
            if (
                raw_bbox_tuple is not None
                and raw_bbox_tuple in extracted_outline_colors
            ):
                item["outline_color_rgb"] = extracted_outline_colors[raw_bbox_tuple]
            elif item.get("outline_color_rgb") is None and bbox:
                x1, y1, x2, y2 = bbox
                bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
                for key, color in extracted_outline_colors.items():
                    if key in (raw_bbox_tuple, bbox):
                        item["outline_color_rgb"] = color
                        break
                    if (
                        isinstance(key, tuple)
                        and len(key) == 4
                        and key[0] <= bcx <= key[2]
                        and key[1] <= bcy <= key[3]
                    ):
                        item["outline_color_rgb"] = color
                        break

        needs_text_bg = False
        if none_skipped_clip_bboxes and bbox is not None:
            x1, y1, x2, y2 = bbox
            bcx, bcy = (x1 + x2) / 2, (y1 + y2) / 2
            for clip_bbox in none_skipped_clip_bboxes:
                cx1, cy1, cx2, cy2 = clip_bbox
                if cx1 <= bcx <= cx2 and cy1 <= bcy <= cy2:
                    needs_text_bg = True
                    break
        item["needs_text_background"] = needs_text_bg


def _fill_mask(image: Image.Image, mask: np.ndarray, color) -> Image.Image:
    """Copy of `image` with `color` painted wherever `mask` is set."""
    filled = image.copy()
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return filled
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    region = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8), mode="L")
    filled.paste(Image.new("RGB", (x1 - x0, y1 - y0), color), (x0, y0), mask=region)
    return filled


def _results_bounds(results: list, indices: list[int]) -> tuple[int, int, int, int]:
    """Union (x0, y0, x1, y1) of the boxes of `results[i]` for each index."""
    boxes = [results[i][0] for i in indices]
    return (
        int(min(box[0] for box in boxes)),
        int(min(box[1] for box in boxes)),
        int(max(box[2] for box in boxes)),
        int(max(box[3] for box in boxes)),
    )


def _border_color(pixels: np.ndarray) -> tuple[tuple[int, int, int], float]:
    """Median RGB of border pixels (snapped to pure white/black) and the share near it."""
    median = np.median(pixels, axis=0).astype(int)
    diffs = np.max(np.abs(pixels.astype(int) - median), axis=1)
    solid_ratio = float(np.mean(diffs <= OSB_COLOR_TOLERANCE))
    if np.all(median >= OSB_WHITE_SNAP_THRESH):
        color = (255, 255, 255)
    elif np.all(median <= OSB_BLACK_SNAP_THRESH):
        color = (0, 0, 0)
    else:
        color = (int(median[0]), int(median[1]), int(median[2]))
    return color, solid_ratio


class _Glyph(NamedTuple):
    """A solid component whose border mostly contrasts."""

    area: int
    ratio: float  # share of the border that contrasts
    on_frame: bool  # touches the crop edge, so it may be background
    x: int
    y: int
    mask: np.ndarray  # component pixels within its bounding box at (x, y)


def _outlined_glyph_components(
    crop_gray: np.ndarray,
    glyph_mask: np.ndarray,
    is_contrasting,
    min_core_ratio: float = 0.0,
) -> list[_Glyph]:
    """Each solid glyph in `glyph_mask` whose border mostly contrasts."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(glyph_mask)
    height, width = crop_gray.shape
    found = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        # Work inside the component's own box, padded for the 5x5 dilation; scanning
        # the whole region per component takes seconds on screentone
        x, y, w, h = (int(v) for v in stats[label, :4])
        y0, y1 = max(0, y - 3), min(height, y + h + 3)
        x0, x1 = max(0, x - 3), min(width, x + w + 3)
        comp = (labels[y0:y1, x0:x1] == label).astype(np.uint8) * 255
        core = np.count_nonzero(cv2.erode(comp, np.ones((2, 2), np.uint8)))
        if core == 0 or core / area < min_core_ratio:
            continue
        dilated = cv2.dilate(comp, np.ones((5, 5), np.uint8))
        boundary = cv2.bitwise_and(dilated, cv2.bitwise_not(comp))
        border = crop_gray[y0:y1, x0:x1][boundary == 255]
        if len(border) == 0:
            continue
        ratio = np.count_nonzero(is_contrasting(border)) / len(border)
        if ratio >= 0.40:
            on_frame = x == 0 or y == 0 or x + w >= width or y + h >= height
            mask = labels[y : y + h, x : x + w] == label
            found.append(_Glyph(area, ratio, on_frame, x, y, mask))
    return found


def _is_page_number(text: str) -> bool:
    """Match digits, "Page 20", "p. 20", "- 20 -", etc."""
    text = unicodedata.normalize("NFKC", text)
    return bool(
        re.match(
            r"^\s*[-–—―ー]?\s*(?:page\.?|p\.?)?\s*\d+\s*[-–—―ー]?\s*$",
            text,
            re.IGNORECASE,
        )
    )


def _has_readable_osb_text(text: str) -> bool:
    """True if OCR text has a letter/number or standalone !/? reaction punctuation."""
    normalized = unicodedata.normalize("NFKC", text)
    for ch in normalized:
        if unicodedata.category(ch)[0] in ("L", "N") or ch in ("!", "?"):
            return True
    return False


def _is_false_positive_ocr_result(
    score: HayaiOcrScore | None, bbox, img_w: int, img_h: int
) -> str | None:
    """Return a drop reason if Hayai OCR marks a detection as a false positive, else None."""
    if score is None:
        return None
    if not _has_readable_osb_text(score.text):
        return "no readable text"

    x1, y1, x2, y2 = (int(c) for c in bbox)
    cy = (y1 + y2) / 2.0
    is_in_margin = (cy < img_h * OSB_PAGE_NUMBER_MARGIN_RATIO) or (
        cy > img_h * (1.0 - OSB_PAGE_NUMBER_MARGIN_RATIO)
    )
    area = max(0, x2 - x1) * max(0, y2 - y1)
    is_small = area < (img_w * img_h * OSB_PAGE_NUMBER_MAX_AREA_RATIO)
    if is_in_margin and is_small and _is_page_number(score.text):
        return "page number"

    fp_score = score.step0_eos_prob * score.mean_entropy
    if fp_score >= OSB_FP_SCORE_THRESHOLD and score.mean_entropy >= OSB_FP_MIN_ENTROPY:
        return f"uncertain OCR (score={fp_score:.4f}, entropy={score.mean_entropy:.2f})"
    return None


def _drop_small_osb_regions(
    outside_text_results: list, min_ignore: float, img_w: int, img_h: int, verbose: bool
) -> list:
    """Drop OSB detections smaller than `min_ignore` of the image area."""
    image_area = float(img_w * img_h)
    kept_results = []
    removed_count = 0
    for bbox, conf, cls_id in outside_text_results:
        x1, y1, x2, y2 = bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, image_area)
        if area_ratio < min_ignore:
            removed_count += 1
            log_message(
                f"Skipping small OSB region (area {area_ratio:.4%} < {min_ignore:.4%})",
                verbose=verbose,
            )
            continue
        kept_results.append((bbox, conf, cls_id))
    outside_text_results = kept_results
    if removed_count:
        log_message(
            f"Filtered {removed_count} OSB region(s) below min area threshold "
            f"({min_ignore:.2%} of image); {len(outside_text_results)} remaining",
            verbose=verbose,
        )
    return outside_text_results


def _drop_false_positive_osb_regions(
    pil_image: Image.Image,
    outside_text_results: list,
    img_w: int,
    img_h: int,
    verbose: bool,
) -> list:
    """Drop OSB detections that Hayai OCR scores as art, non-text symbols, or page numbers."""
    crops = []
    crop_indices = []
    kept_results = []

    for i, res in enumerate(outside_text_results):
        x1, y1, x2, y2 = (int(c) for c in res[0])
        x1 = max(0, min(img_w, x1))
        y1 = max(0, min(img_h, y1))
        x2 = max(0, min(img_w, x2))
        y2 = max(0, min(img_h, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        crops.append(pil_image.crop((x1, y1, x2, y2)))
        crop_indices.append(i)

    if not crops:
        return []

    log_message(
        f"Checking {len(crops)} OSB region(s) for false positives with Hayai OCR...",
        verbose=verbose,
    )
    scores = score_crops_with_hayai_ocr(crops, verbose=verbose)

    dropped = 0
    for idx, score in zip(crop_indices, scores, strict=True):
        res = outside_text_results[idx]
        reason = _is_false_positive_ocr_result(score, res[0], img_w, img_h)
        if reason is None:
            kept_results.append(res)
        else:
            dropped += 1
            text_preview = score.text if score is not None else ""
            log_message(
                f"Filtered out OSB false positive ({reason}): '{text_preview}'",
                verbose=verbose,
            )

    if dropped:
        log_message(
            f"Filtered out {dropped} OSB false positive(s); "
            f"{len(kept_results)} remaining",
            verbose=verbose,
        )
    return kept_results


def _expand_osb_bboxes(
    outside_text_results: list,
    config: MangaTranslatorConfig,
    img_w: int,
    img_h: int,
    bubble_data: list[dict[str, Any]] | None,
    panels: list[tuple[int, int, int, int]] | None,
    verbose: bool,
) -> list:
    """Grow narrow/tall and tiny OSB boxes (which render too small) within their
    panel, without overlapping bubbles or other OSB boxes."""
    narrow_expansion_mult = getattr(
        config.outside_text, "render_expansion_narrow_multiplier", 1.0
    )
    tiny_expansion_mult = getattr(
        config.outside_text, "render_expansion_tiny_multiplier", 1.0
    )
    aspect_ratio_threshold = getattr(
        config.outside_text, "render_expansion_aspect_ratio_threshold", 0.4
    )
    area_ratio_threshold = getattr(
        config.outside_text, "render_expansion_area_ratio_threshold", 0.005
    )
    if max(narrow_expansion_mult, tiny_expansion_mult) <= 1.0:
        return outside_text_results
    log_message(
        "Expanding OSB bboxes "
        f"(narrow/tall: {narrow_expansion_mult}x, tiny: {tiny_expansion_mult}x)...",
        verbose=verbose,
    )
    expanded_results = []
    for i, res in enumerate(outside_text_results):
        bbox, conf, cls_id = res
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        aspect_ratio = float(w) / float(max(1, h))
        area_ratio = (w * h) / float(max(1, img_w * img_h))
        is_narrow_tall = aspect_ratio <= aspect_ratio_threshold
        is_tiny = area_ratio < area_ratio_threshold

        expansion_mult = 1.0
        if is_narrow_tall:
            expansion_mult = max(expansion_mult, narrow_expansion_mult)
        if is_tiny:
            expansion_mult = max(expansion_mult, tiny_expansion_mult)

        if expansion_mult <= 1.0:
            expanded_results.append(
                ([int(x1), int(y1), int(x2), int(y2)], conf, cls_id)
            )
            continue

        cx = x1 + w / 2
        cy = y1 + h / 2

        new_w = w * expansion_mult
        new_h = h * expansion_mult

        nx1 = int(cx - new_w / 2)
        ny1 = int(cy - new_h / 2)
        nx2 = int(cx + new_w / 2)
        ny2 = int(cy + new_h / 2)

        nx1 = max(0, nx1)
        ny1 = max(0, ny1)
        nx2 = min(img_w, nx2)
        ny2 = min(img_h, ny2)

        if panels:
            associated_panel = None
            associated_area = float("inf")
            for p in panels:
                px1, py1, px2, py2 = p
                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    area = (px2 - px1) * (py2 - py1)
                    if area < associated_area:
                        associated_area = area
                        associated_panel = p
            if associated_panel:
                px1, py1, px2, py2 = associated_panel
                panel_buffer = OSB_EXPANSION_PIXEL_BUFFER
                c_px1 = min(int(px1) + panel_buffer, int(px2))
                c_py1 = min(int(py1) + panel_buffer, int(py2))
                c_px2 = max(int(px2) - panel_buffer, int(px1))
                c_py2 = max(int(py2) - panel_buffer, int(py1))

                nx1 = max(c_px1, nx1)
                ny1 = max(c_py1, ny1)
                nx2 = min(c_px2, nx2)
                ny2 = min(c_py2, ny2)

        buffer = OSB_EXPANSION_PIXEL_BUFFER
        obstacles = []
        if bubble_data:
            for b in bubble_data:
                bb = b.get("bbox")
                if bb and len(bb) == 4:
                    bx1, by1, bx2, by2 = [int(c) for c in bb]
                    obstacles.append(
                        (
                            max(0, bx1 - buffer),
                            max(0, by1 - buffer),
                            min(img_w, bx2 + buffer),
                            min(img_h, by2 + buffer),
                        )
                    )

        for j, other_res in enumerate(outside_text_results):
            if i == j:
                continue

            if j < i:
                ob = expanded_results[j][0]
            else:
                ob = other_res[0]
            obx1, oby1, obx2, oby2 = [int(c) for c in ob]

            obstacles.append(
                (
                    max(0, obx1 - buffer),
                    max(0, oby1 - buffer),
                    min(img_w, obx2 + buffer),
                    min(img_h, oby2 + buffer),
                )
            )

        for ox1, oy1, ox2, oy2 in obstacles:
            if not (nx2 <= ox1 or nx1 >= ox2 or ny2 <= oy1 or ny1 >= oy2):
                can_retract_nx2 = (nx2 - ox1) if (ox1 >= x2) else float("inf")
                can_retract_nx1 = (ox2 - nx1) if (ox2 <= x1) else float("inf")
                can_retract_ny2 = (ny2 - oy1) if (oy1 >= y2) else float("inf")
                can_retract_ny1 = (oy2 - ny1) if (oy2 <= y1) else float("inf")

                min_retract = min(
                    can_retract_nx2,
                    can_retract_nx1,
                    can_retract_ny2,
                    can_retract_ny1,
                )
                if min_retract != float("inf"):
                    if min_retract == can_retract_nx2:
                        nx2 = ox1
                    elif min_retract == can_retract_nx1:
                        nx1 = ox2
                    elif min_retract == can_retract_ny2:
                        ny2 = oy1
                    elif min_retract == can_retract_ny1:
                        ny1 = oy2

        nx1 = min(nx1, int(x1))
        ny1 = min(ny1, int(y1))
        nx2 = max(nx2, int(x2))
        ny2 = max(ny2, int(y2))

        expanded_results.append(([nx1, ny1, nx2, ny2], conf, cls_id))

    outside_text_results = expanded_results
    return outside_text_results


def _dilate_bubble_mask(mask: np.ndarray) -> np.ndarray:
    """Dilate a boolean bubble mask to add a safe buffer for OSB inpainting/fill."""
    if not np.any(mask):
        return mask
    kernel = np.ones((11, 11), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def _build_total_bubble_mask(
    bubble_data: list[dict[str, Any]] | None,
    img_w: int,
    img_h: int,
    verbose: bool,
    dilate: bool = True,
) -> np.ndarray:
    """Mask of all detected speech bubbles (optionally dilated), so OSB avoids them."""
    total_bubble_mask = np.zeros((img_h, img_w), dtype=bool)
    if bubble_data:
        for bubble in bubble_data:
            try:
                mask = bubble.get("sam_mask") if isinstance(bubble, dict) else None
                if mask is not None:
                    mask_np = np.asarray(mask)
                    if mask_np.ndim == 3:
                        mask_np = mask_np[..., 0]
                    mask_bool = mask_np > 0
                    if mask_bool.shape[0] == img_h and mask_bool.shape[1] == img_w:
                        total_bubble_mask |= mask_bool
                        continue

                bbox = bubble.get("bbox") if isinstance(bubble, dict) else None
                if bbox and len(bbox) == 4:
                    x0, y0, x1, y1 = [int(c) for c in bbox]
                    x0 = max(0, min(img_w, x0))
                    x1 = max(0, min(img_w, x1))
                    y0 = max(0, min(img_h, y0))
                    y1 = max(0, min(img_h, y1))
                    if x1 > x0 and y1 > y0:
                        total_bubble_mask[y0:y1, x0:x1] = True
            except Exception as e:
                log_message(
                    f"Warning: Failed to apply bubble mask for OSB exclusion: {e}",
                    verbose=verbose,
                )

        if dilate:
            total_bubble_mask = _dilate_bubble_mask(total_bubble_mask)
    return total_bubble_mask


def _probe_original_text_colors(
    pil_image: Image.Image, raw_outside_text_results: list, verbose: bool
) -> dict:
    """Map each OSB box to whether its background is dark (via 2-color K-Means)."""
    original_text_colors = {}
    for ocr_result in raw_outside_text_results:
        bbox_coords = ocr_result[0]
        x1, y1, x2, y2 = [int(c) for c in bbox_coords]
        bbox_tuple = (x1, y1, x2, y2)

        bbox_area_img = pil_image.crop((x1, y1, x2, y2))
        bbox_array = np.array(bbox_area_img)

        if bbox_array.shape[-1] == 4:
            bbox_array = bbox_array[..., :3]

        pixels = bbox_array.reshape(-1, 3)
        # Every 4th pixel is plenty to find two colors, at a tenth of the cost
        if len(pixels) >= 8:
            pixels = pixels[::4]

        if (pixels == pixels[0]).all():
            # A uniform crop has only one color; KMeans can't split it into two
            bg_color_rgb = pixels[0].astype(np.float64)
        else:
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=1)
            kmeans.fit(pixels)

            labels = kmeans.labels_
            centers = kmeans.cluster_centers_

            unique, counts = np.unique(labels, return_counts=True)
            dominant_cluster_idx = unique[np.argmax(counts)]

            # Dominant cluster is usually the background (text pixels are sparse)
            bg_color_rgb = centers[dominant_cluster_idx]
        # Use proper luminance calculation (ITU-R BT.601)
        bg_brightness = (
            0.299 * bg_color_rgb[0] + 0.587 * bg_color_rgb[1] + 0.114 * bg_color_rgb[2]
        )
        is_dark_text = (
            bg_brightness < 128
        )  # passed downstream; renderer inverts for text color
        original_text_colors[bbox_tuple] = is_dark_text

        log_message(
            f"OSB bbox {bbox_tuple}: "
            f"{'Dark' if is_dark_text else 'Light'} background detected "
            f"(luminance={bg_brightness:.1f})",
            verbose=verbose,
        )
    return original_text_colors


def _recovers_missed_text(config: MangaTranslatorConfig) -> bool:
    return bool(
        config.outside_text.recover_missed_text and config.cleaning.text_segmentation
    )


def _recovery_confidence(
    osb_confidence: float,
    *,
    base: float = OSB_RECOVERY_CONFIDENCE,
    reference: float = OSB_RECOVERY_REFERENCE_CONFIDENCE,
) -> float:
    """Crop confidence that confirms recovered text for a page-level `osb_confidence`.

    Above the reference it keeps the same share of the distance to 1.0, so raising OSB
    confidence also tightens recovery; below it, lower crop scores would mostly add art.
    """
    raised = max(0.0, osb_confidence - reference)
    headroom = (1.0 - base) / (1.0 - reference)
    return min(1.0, base + raised * headroom)


def _recover_missed_osb_text(
    pil_image: Image.Image,
    outside_text_results: list,
    bubble_data: list[dict[str, Any]] | None,
    glyph_prob: np.ndarray,
    detector: OutsideTextDetector,
    verbose: bool,
    confidence: float = OSB_RECOVERY_CONFIDENCE,
    rejected_results: list | None = None,
    caption_boxes_only: bool = False,
    narration_confidence: float | None = None,
) -> list:
    """OSB results for text the OSB model missed: glyph-map letters outside every
    bubble and OSB box, kept where the OSB model finds text on crops around them at
    `confidence`, and joined where one of its boxes spans several of them, like the
    words of a caption.

    `rejected_results` are the page-level detections at the reference confidence (and
    page-level SFX in `caption_boxes_only` mode), so text already classified as SFX or
    filtered out by a raised OSB confidence isn't recovered."""
    img_w, img_h = pil_image.size
    radius = glyph_dilation_radius((img_w, img_h))
    covered = np.zeros((img_h, img_w), bool)
    for bubble in bubble_data or []:
        mask = bubble.get("sam_mask")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.ndim == 3:
                mask = mask[..., 0]
            if mask.shape == covered.shape:
                covered |= mask > 0
    covered = cv2.dilate(
        covered.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)
    ).astype(bool)
    for bubble in bubble_data or []:
        bbox = bubble.get("bbox")
        if bbox is None or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (int(c) for c in bbox)
        covered[max(0, y0) : y1, max(0, x0) : x1] = True
    # Glyphs of found text spill past its box, so pad the box by the glyph dilation
    pad = 2 * radius
    for res in [*outside_text_results, *(rejected_results or [])]:
        x0, y0, x1, y1 = (int(c) for c in res[0])
        covered[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad] = True

    groups = group_glyphs((glyph_prob > GLYPH_THRESHOLD) & ~covered)
    if not groups:
        return []
    image_cv = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    words = []
    near_kwargs = (
        {"narration_confidence": narration_confidence}
        if narration_confidence is not None
        else {}
    )
    near = detector.detect_text_near(
        image_cv, [group.box for group in groups], confidence, **near_kwargs
    )
    for group, detections in zip(groups, near, strict=True):
        if not detections:
            continue
        _, best_conf, best_cls = max(detections, key=lambda item: item[1])
        # Let SFX compete on crops so SFX-dominated regions don't leak into caption mode
        if caption_boxes_only and best_cls != CLASS_NARRATION_BLOCK:
            continue
        confirm_dets = [
            item
            for item in detections
            if not caption_boxes_only or item[2] == CLASS_NARRATION_BLOCK
        ]
        confirm_boxes = [d for d, _, _ in confirm_dets]
        sub_boxes = verified_glyph_boxes(group, confirm_boxes)
        for box in sub_boxes:
            if len(sub_boxes) == 1:
                words.append((box, best_conf, best_cls))
                continue
            matching = [
                item
                for item in confirm_dets
                if _overlap_share(box, item[0]) > VERIFIED_LETTER_OVERLAP
                or _overlap_share(item[0], box) > VERIFIED_LETTER_OVERLAP
            ]
            _, sub_conf, sub_cls = max(
                matching or confirm_dets, key=lambda item: item[1]
            )
            words.append((box, sub_conf, sub_cls))
    recovered = []
    all_detections = [
        d
        for detections in near
        for d, _, cls_id in detections
        if not caption_boxes_only or cls_id == CLASS_NARRATION_BLOCK
    ]
    for text in texts_sharing_detections([box for box, _, _ in words], all_detections):
        boxes = np.array([words[i][0] for i in text], dtype=np.float32)
        best_word = max((words[i] for i in text), key=lambda item: item[1])
        recovered.append(
            (
                np.concatenate([boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]),
                best_word[1],
                best_word[2],
            )
        )
    log_message(
        f"Recovered {len(recovered)} OSB text region(s) the OSB model missed "
        f"({len(groups)} checked)",
        always_print=bool(recovered),
        verbose=verbose,
    )
    return recovered


def detect_censor_bar_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Return a boolean mask covering groups of >=3 parallel solid-black censor bars.

    Morphological opening removes thin crossing pen lines before rotated-rectangle
    fitting, so censor bars drawn over line art stay isolated without catching panel
    borders or regular manga shading.
    """
    h, w = image_rgb.shape[:2]
    short_side = min(h, w)
    gray = (
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        if image_rgb.ndim == 3
        else image_rgb
    )
    dark = (gray < 40).astype(np.uint8)
    k_open = max(5, round(short_side * 0.006) | 1)
    opened = cv2.morphologyEx(
        dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
    )
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

    min_len = max(25.0, short_side * 0.03)
    min_thick = max(7.0, short_side * 0.008)
    max_thick = short_side * 0.08

    candidates = []
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_len * min_thick * 0.7:
            continue
        x = int(stats[k, cv2.CC_STAT_LEFT])
        y = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        if bw > w * 0.55 or bh > h * 0.55:
            continue
        sub = (labels[y : y + bh, x : x + bw] == k).astype(np.uint8)
        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(cnt)
        long_s, short_s = (rw, rh) if rw >= rh else (rh, rw)
        if short_s < min_thick or short_s > max_thick or long_s < min_len:
            continue
        aspect = long_s / max(1.0, short_s)
        if aspect < 2.2 or aspect > 18.0:
            continue
        if area / max(1.0, rw * rh) < 0.78:
            continue
        orient = (angle if rw >= rh else angle + 90.0) % 180.0
        candidates.append(
            {
                "label": k,
                "cx": x + rcx,
                "cy": y + rcy,
                "long": long_s,
                "short": short_s,
                "orient": orient,
            }
        )

    n = len(candidates)
    if n < 3:
        return np.zeros((h, w), dtype=bool)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        ci = candidates[i]
        rad = math.radians(ci["orient"])
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        for j in range(i + 1, n):
            cj = candidates[j]
            da = abs(ci["orient"] - cj["orient"])
            if min(da, 180.0 - da) > 8.0:
                continue
            if (
                max(ci["short"], cj["short"]) / max(1.0, min(ci["short"], cj["short"]))
                > 1.8
            ):
                continue
            if (
                max(ci["long"], cj["long"]) / max(1.0, min(ci["long"], cj["long"]))
                > 3.5
            ):
                continue
            dx, dy = cj["cx"] - ci["cx"], cj["cy"] - ci["cy"]
            along = abs(dx * cos_a + dy * sin_a)
            perp = abs(-dx * sin_a + dy * cos_a)
            if (
                perp <= 0.5 * (ci["short"] + cj["short"]) * 5.0
                and along <= max(ci["long"], cj["long"]) * 0.70
            ):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[dict[str, Any]]] = {}
    for i, cand in enumerate(candidates):
        groups.setdefault(find(i), []).append(cand)

    mask = np.zeros((h, w), dtype=bool)
    for members in groups.values():
        if len(members) >= 3:
            for m in members:
                mask |= labels == m["label"]
    if mask.any():
        d_k = max(5, k_open + 6)
        mask = cv2.dilate(
            mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_k, d_k)),
        ).astype(bool)
    return mask


def _drop_zero_glyph_osb_results(
    results: list, glyph_prob: np.ndarray, verbose: bool
) -> list:
    """Drop mid/low-confidence OSB boxes where SAM-TS-L sees no text at all."""
    img_h, img_w = glyph_prob.shape[:2]
    kept = []
    for res in results:
        x0 = max(0, int(res[0][0]))
        y0 = max(0, int(res[0][1]))
        x1 = min(img_w, int(res[0][2]))
        y1 = min(img_h, int(res[0][3]))
        if (
            x1 > x0
            and y1 > y0
            and float(res[1]) < OSB_ZERO_GLYPH_MAX_CONF
            and float(glyph_prob[y0:y1, x0:x1].max()) < OSB_ZERO_GLYPH_MAX_PROB
        ):
            continue
        kept.append(res)
    dropped = len(results) - len(kept)
    if dropped:
        log_message(
            f"Filtered out {dropped} low-confidence OSB detection(s) with no text glyphs",
            verbose=verbose,
        )
    return kept


def _filter_censor_bar_osb_results(
    results: list,
    censor_mask: np.ndarray,
    glyph_prob: np.ndarray | None,
    verbose: bool,
) -> list:
    """Drop censor-bar-only OSB detections, or trim bars off boxes with adjacent text."""
    img_h, img_w = censor_mask.shape
    cleaned = []
    dropped = 0
    trimmed = 0
    for res in results:
        x0 = max(0, int(res[0][0]))
        y0 = max(0, int(res[0][1]))
        x1 = min(img_w, int(res[0][2]))
        y1 = min(img_h, int(res[0][3]))
        if x1 <= x0 or y1 <= y0:
            continue
        cm_crop = censor_mask[y0:y1, x0:x1]
        if not cm_crop.any():
            cleaned.append(res)
            continue
        if glyph_prob is None:
            if float(cm_crop.mean()) >= 0.35:
                dropped += 1
                continue
            cleaned.append(res)
            continue
        real_glyphs = (glyph_prob[y0:y1, x0:x1] > GLYPH_THRESHOLD) & ~cm_crop
        if not real_glyphs.any():
            dropped += 1
            continue
        ys, xs = np.where(real_glyphs)
        pad = 8
        nx0 = max(x0, x0 + int(xs.min()) - pad)
        ny0 = max(y0, y0 + int(ys.min()) - pad)
        nx1 = min(x1, x0 + int(xs.max()) + 1 + pad)
        ny1 = min(y1, y0 + int(ys.max()) + 1 + pad)
        trimmed_box = np.array([nx0, ny0, nx1, ny1], dtype=np.float32)
        if len(res) >= 3:
            cleaned.append((trimmed_box, res[1], res[2]))
        else:
            cleaned.append((trimmed_box, res[1]))
        trimmed += 1
    if dropped or trimmed:
        log_message(
            f"Censor-bar guard: dropped {dropped}, trimmed {trimmed} OSB detection(s)",
            verbose=verbose,
        )
    return cleaned


def prepare_outside_text_work(
    pil_image: Image.Image,
    config: MangaTranslatorConfig,
    image_path: str | Path,
    image_format: str | None,
    verbose: bool = False,
    bubble_data: list[dict[str, Any]] | None = None,
    text_free_boxes: list[list[float]] | None = None,
    panels: list[tuple[int, int, int, int]] | None = None,
    glyph_map: PageGlyphMap | None = None,
) -> OutsideTextWork | None:
    """Detect outside text and build translation crops without inpainting.

    `glyph_map` is the original page's text map, shared with bubble cleaning; one is
    made for `pil_image` without it.
    """
    if not config.outside_text.enabled:
        return None

    log_message("Detecting text outside speech bubbles...", verbose=verbose)

    if glyph_map is None:
        glyph_map = PageGlyphMap.for_page(pil_image, config, verbose)

    censor_mask = detect_censor_bar_mask(np.asarray(pil_image.convert("RGB")))
    if censor_mask.any():
        glyph_map.exclude_mask = censor_mask

    outside_detector = OutsideTextDetector(
        device=config.device, hf_token=config.huggingface_token
    )
    detect = partial(
        outside_detector.detect_outside_text,
        str(image_path),
        verbose=verbose,
        image_override=pil_image,
        existing_bubbles=bubble_data,
        text_free_boxes=text_free_boxes,
        min_area_ignore_ratio=config.outside_text.min_area_ignore_ratio,
        caption_boxes_only=config.outside_text.caption_boxes_only,
        panels=panels,
        get_glyph_prob=glyph_map.get,
    )
    sfx_confidence = config.outside_text.sfx_confidence
    narration_confidence = config.outside_text.narration_confidence
    outside_text_results = list(
        detect(
            confidence=sfx_confidence,
            narration_confidence=narration_confidence,
        )
    )

    glyph_prob = glyph_map.get() if config.cleaning.text_segmentation else None
    if glyph_prob is not None and outside_text_results:
        outside_text_results = _drop_zero_glyph_osb_results(
            outside_text_results, glyph_prob, verbose
        )
    if censor_mask.any() and outside_text_results:
        outside_text_results = _filter_censor_bar_osb_results(
            outside_text_results, censor_mask, glyph_prob, verbose
        )

    if _recovers_missed_text(config):
        if glyph_prob is None:
            glyph_prob = glyph_map.get()
        if glyph_prob is not None:
            try:
                # Text a raised OSB confidence filtered out — or page-level SFX in
                # caption-only mode — stays out of missed-text recovery
                rejected = []
                caption_only = config.outside_text.caption_boxes_only
                sfx_raised = (
                    not caption_only
                    and sfx_confidence > OSB_RECOVERY_REFERENCE_CONFIDENCE
                )
                narr_raised = (
                    narration_confidence > OSB_RECOVERY_NARRATION_REFERENCE_CONFIDENCE
                )
                if sfx_raised or narr_raised or caption_only:
                    ref_sfx = min(sfx_confidence, OSB_RECOVERY_REFERENCE_CONFIDENCE)
                    ref_narr = min(
                        narration_confidence,
                        OSB_RECOVERY_NARRATION_REFERENCE_CONFIDENCE,
                    )
                    log_message(
                        f"Checking reference OSB detections at "
                        f"sfx={ref_sfx}, narration={ref_narr} confidence to "
                        f"exclude from missed-text recovery...",
                        verbose=verbose,
                    )
                    rejected = detect(
                        confidence=ref_sfx,
                        narration_confidence=ref_narr,
                        caption_boxes_only=False,
                        log_info=False,
                    )
                recovered = _recover_missed_osb_text(
                    pil_image,
                    outside_text_results,
                    bubble_data,
                    glyph_prob,
                    outside_detector,
                    verbose,
                    confidence=_recovery_confidence(sfx_confidence),
                    narration_confidence=_recovery_confidence(
                        narration_confidence,
                        base=OSB_RECOVERY_NARRATION_CONFIDENCE,
                        reference=OSB_RECOVERY_NARRATION_REFERENCE_CONFIDENCE,
                    ),
                    rejected_results=rejected,
                    caption_boxes_only=caption_only,
                )
                pre_recovery_count = len(outside_text_results)
                outside_text_results = list(outside_text_results) + list(recovered)
                if (
                    recovered
                    and not config.outside_text.caption_boxes_only
                    and len(outside_text_results) >= 2
                    and hasattr(outside_detector, "merge_post_recovery_sfx")
                ):
                    bubble_boxes_np = np.asarray(
                        [
                            b["bbox"]
                            for b in (bubble_data or [])
                            if isinstance(b, dict) and b.get("bbox") is not None
                        ],
                        dtype=np.float32,
                    ).reshape(-1, 4)
                    outside_text_results = outside_detector.merge_post_recovery_sfx(
                        outside_text_results,
                        pil_image,
                        panels=panels,
                        bubble_boxes=bubble_boxes_np,
                        get_glyph_prob=glyph_map.get,
                        verbose=verbose,
                        recovered_start_index=pre_recovery_count,
                    )
            except CancellationError:
                raise
            except Exception as e:
                # The OSB model's own results are still usable
                log_message(f"Missed OSB text recovery failed: {e}", always_print=True)

    if (
        not outside_text_results
        and not bubble_data
        and (panels is None or len(panels) <= 1)
        and not config.outside_text.caption_boxes_only
        and glyph_prob is not None
        and hasattr(outside_detector, "detect_cover_fallback_text")
    ):
        try:
            outside_text_results = outside_detector.detect_cover_fallback_text(
                pil_image, glyph_prob, verbose=verbose
            )
        except CancellationError:
            raise
        except Exception as e:
            log_message(f"Cover fallback OSB detection failed: {e}", verbose=verbose)

    if not outside_text_results:
        log_message("No outside text regions found", verbose=verbose)
        return None

    img_w, img_h = pil_image.size

    min_ignore = max(0.0, min(0.05, config.outside_text.min_area_ignore_ratio))
    if min_ignore > 0.0:
        outside_text_results = _drop_small_osb_regions(
            outside_text_results, min_ignore, img_w, img_h, verbose
        )
        if not outside_text_results:
            log_message(
                "No outside text regions remaining after min area filter",
                verbose=verbose,
            )
            return None

    if config.outside_text.enable_false_positive_filtering and outside_text_results:
        outside_text_results = _drop_false_positive_osb_regions(
            pil_image, outside_text_results, img_w, img_h, verbose
        )
        if not outside_text_results:
            log_message(
                "No outside text regions remaining after false-positive filter",
                verbose=verbose,
            )
            return None

    raw_outside_text_results = outside_text_results.copy()

    outside_text_results = _expand_osb_bboxes(
        outside_text_results, config, img_w, img_h, bubble_data, panels, verbose
    )
    raw_bubble_mask = _build_total_bubble_mask(
        bubble_data, img_w, img_h, verbose, dilate=False
    )
    total_bubble_mask = _dilate_bubble_mask(raw_bubble_mask)

    mime_type = (
        "image/png" if image_format and image_format.upper() == "PNG" else "image/jpeg"
    )
    cv2_ext = ".png" if image_format and image_format.upper() == "PNG" else ".jpg"

    original_text_colors = _probe_original_text_colors(
        pil_image, raw_outside_text_results, verbose
    )

    mask_groups, _ = outside_detector.get_text_masks(
        str(image_path),
        bbox_expansion_percent_width=config.outside_text.bbox_expansion_percent_width,
        bbox_expansion_percent_height=config.outside_text.bbox_expansion_percent_height,
        text_box_proximity_ratio=config.outside_text.text_box_proximity_ratio,
        verbose=verbose,
        image_override=pil_image,
        existing_results=raw_outside_text_results,
    )

    outside_text_data = _build_outside_text_data(
        pil_image=pil_image,
        outside_text_results=outside_text_results,
        raw_outside_text_results=raw_outside_text_results,
        original_text_colors=original_text_colors,
        extracted_text_colors={},
        none_skipped_clip_bboxes=set(),
        mime_type=mime_type,
        cv2_ext=cv2_ext,
        config=config,
        verbose=verbose,
        glyph_map=glyph_map,
        bubble_mask=raw_bubble_mask,
    )

    return OutsideTextWork(
        pil_image=pil_image,
        config=config,
        image_path=image_path,
        image_format=image_format,
        verbose=verbose,
        outside_text_results=outside_text_results,
        raw_outside_text_results=raw_outside_text_results,
        original_text_colors=original_text_colors,
        total_bubble_mask=total_bubble_mask,
        outside_detector=outside_detector,
        mask_groups=mask_groups,
        img_w=img_w,
        img_h=img_h,
        mime_type=mime_type,
        cv2_ext=cv2_ext,
        outside_text_data=outside_text_data,
        is_color_page=_is_color_page(pil_image),
        glyph_map=glyph_map,
    )


def _effective_osb_tilt(item: dict[str, Any], config: MangaTranslatorConfig) -> float:
    return compute_effective_tilt_angle(
        tilt_deg=item.get("tilt_deg", 0.0),
        tilt_conf=item.get("tilt_conf", 0.0),
        follow_tilt=config.outside_text.follow_tilt,
    )


def _osb_fill_box_mask(
    img_w: int, img_h: int, box: tuple[int, int, int, int], rot_deg: float
) -> np.ndarray:
    """Boolean mask of `box`, or of a shrunken copy turned by `rot_deg` when tilted.

    The turned copy is clipped to `box`: its corners can reach past it, onto art the
    solid-background check never sampled, such as a panel border."""
    bx0, by0, bx1, by1 = box
    mask = np.zeros((img_h, img_w), dtype=bool)
    if abs(rot_deg) <= 0.01:
        mask[by0:by1, bx0:bx1] = True
        return mask
    bcx = (bx0 + bx1) / 2.0
    bcy = (by0 + by1) / 2.0
    shrink = max(0.70, math.cos(math.radians(rot_deg)))
    hw = (bx1 - bx0) * shrink / 2.0
    hh = (by1 - by0) * shrink / 2.0
    rad = math.radians(rot_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    corners = np.array(
        [
            [bcx - hw * cos_t + hh * sin_t, bcy - hw * sin_t - hh * cos_t],
            [bcx + hw * cos_t + hh * sin_t, bcy + hw * sin_t - hh * cos_t],
            [bcx + hw * cos_t - hh * sin_t, bcy + hw * sin_t + hh * cos_t],
            [bcx - hw * cos_t - hh * sin_t, bcy - hw * sin_t + hh * cos_t],
        ],
        dtype=np.int32,
    )
    mask_uint8 = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask_uint8, [corners], 255)
    mask[by0:by1, bx0:bx1] = mask_uint8[by0:by1, bx0:bx1] > 0
    return mask


@dataclass(frozen=True)
class _PendingOsbFill:
    """A solid fill for one OSB text box, painted once its render angle is known."""

    color: tuple[int, int, int]
    box: tuple[int, int, int, int]
    tilt_deg: float  # the detected tilt, for text that is never rendered
    bubble_mask: np.ndarray | None
    glyph_mask: np.ndarray | None = None


def paint_pending_osb_fill(
    image: Image.Image, item: dict[str, Any], rotation_deg: float | None = None
) -> Image.Image:
    """Paint and clear `item`'s pending solid fill, turned by `rotation_deg` (default:
    the detected tilt). Returns `image` itself when nothing is pending."""
    fill = item.pop("pending_fill", None)
    if fill is None:
        return image
    if fill.glyph_mask is not None:
        mask = fill.glyph_mask.copy()
    else:
        rot = fill.tilt_deg if rotation_deg is None else rotation_deg
        mask = _osb_fill_box_mask(image.width, image.height, fill.box, rot)
    if fill.bubble_mask is not None:
        mask &= ~fill.bubble_mask
    return _fill_mask(image, mask, fill.color)


def paint_pending_osb_fills(
    image: Image.Image, items: list[dict[str, Any]]
) -> Image.Image:
    """Paint every pending solid fill in `items` at its detected tilt."""
    for item in items:
        image = paint_pending_osb_fill(image, item)
    return image


def _osb_fill_boxes(
    mask_indices: list[int], outside_text_results: list, img_w: int, img_h: int
) -> list[tuple[int, tuple[int, int, int, int]]]:
    """(index, box clipped to the page) for each of the group's non-empty text boxes."""
    boxes = []
    for idx in mask_indices:
        if idx >= len(outside_text_results):
            continue
        coords = outside_text_results[idx][0]
        if (
            isinstance(coords, (list, tuple))
            and len(coords) == 1
            and isinstance(coords[0], (list, tuple))
        ):
            coords = coords[0]
        bx0 = max(0, int(coords[0]))
        by0 = max(0, int(coords[1]))
        bx1 = min(img_w, int(coords[2]))
        by1 = min(img_h, int(coords[3]))
        if bx1 > bx0 and by1 > by0:
            boxes.append((idx, (bx0, by0, bx1, by1)))
    return boxes


def _build_osb_simple_fill_mask(
    img_w: int,
    img_h: int,
    mask_indices: list[int],
    outside_text_results: list,
    outside_text_data: list[dict[str, Any]],
    config: MangaTranslatorConfig,
    fallback_bounds: tuple[int | None, int | None, int | None, int | None]
    | None = None,
    total_bubble_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build a 2D boolean mask for solid-fill inpainting, respecting detected OSB text tilt."""
    rect_mask = np.zeros((img_h, img_w), dtype=bool)
    has_drawn = False

    if mask_indices and outside_text_results:
        for idx, box in _osb_fill_boxes(
            mask_indices, outside_text_results, img_w, img_h
        ):
            rot_deg = 0.0
            if idx < len(outside_text_data):
                rot_deg = _effective_osb_tilt(outside_text_data[idx], config)
            rect_mask |= _osb_fill_box_mask(img_w, img_h, box, rot_deg)
            has_drawn = True

    elif fallback_bounds:
        b_ox0, b_oy0, b_ox1, b_oy1 = fallback_bounds
        if (
            b_ox0 is not None
            and b_oy0 is not None
            and b_ox1 is not None
            and b_oy1 is not None
            and b_ox1 > b_ox0
            and b_oy1 > b_oy0
        ):
            rect_mask[b_oy0:b_oy1, b_ox0:b_ox1] = True
            has_drawn = True

    if not has_drawn:
        return None

    if total_bubble_mask is not None:
        rect_mask = np.logical_and(rect_mask, np.logical_not(total_bubble_mask))

    return rect_mask if np.any(rect_mask) else None


def _create_osb_inpainter(config: MangaTranslatorConfig, verbose: bool):
    """Create the inpainter for the configured OSB method, or None for OpenCV/none."""
    inpainting_method = config.outside_text.inpainting_method
    inpainter = None
    model_labels = {
        "flux_klein_9b": "Flux.2 Klein 9B",
        "flux_klein_4b": "Flux.2 Klein 4B",
        "flux_kontext": "Flux.1 Kontext",
        "flux3_klein": "Flux.3 Image Klein",
        "fibo2_edit_turbo": "Fibo 2.0 Edit Turbo",
        "qwen_image_2_1_turbo": "Qwen-Image 2.1 Turbo",
        "lama_manga": "LaMa Manga",
    }
    if inpainting_method in model_labels:
        osb = config.outside_text
        label = model_labels[inpainting_method]
        inpainter = make_flux_inpainter(
            inpainting_method,
            device=config.device,
            huggingface_token=config.huggingface_token,
            num_inference_steps=osb.inpainting_steps,
            backend=osb.inpainting_backend,
            low_vram=osb.sdnq_low_vram,
            sdnq_quant=osb.sdnq_quant,
            residual_diff_threshold=osb.kontext_residual_diff_threshold,
            luminance_correction=osb.luminance_correction,
            upscale_small_crops=osb.upscale_small_crops,
            sdcpp_cache_mode=osb.sdcpp_cache_mode,
            sdcpp_diffusion_quant=osb.sdcpp_diffusion_quant,
            sdcpp_text_encoder_quant=osb.sdcpp_text_encoder_quant,
            verbose=verbose,
        )
        if flux_method_backends(inpainting_method):
            backend_label = {
                "sdnq": "SDNQ",
                "sdcpp": "sd.cpp",
                "nunchaku": "Nunchaku",
            }.get(osb.inpainting_backend, osb.inpainting_backend)
            sdnq_quant = getattr(inpainter, "sdnq_quant", "")
            if osb.inpainting_backend == "sdnq" and sdnq_quant:
                quant_label = FLUX_SDNQ_QUANT_LABELS.get(sdnq_quant, sdnq_quant)
                backend_label = f"{backend_label} {quant_label}"
            label = f"{label} ({backend_label})"
        log_message(f"Using {label} for inpainting", verbose=verbose)
        return inpainter
    if inpainting_method == "api":
        osb = config.outside_text
        api_provider = osb.api_provider
        api_model = (osb.api_model or "").strip()
        api_key = get_provider_api_key(config.translation, api_provider)
        inpainter = make_flux_inpainter(
            inpainting_method,
            device=config.device,
            huggingface_token=config.huggingface_token,
            num_inference_steps=osb.inpainting_steps,
            backend=osb.inpainting_backend,
            low_vram=osb.sdnq_low_vram,
            sdnq_quant=osb.sdnq_quant,
            residual_diff_threshold=osb.kontext_residual_diff_threshold,
            luminance_correction=osb.luminance_correction,
            upscale_small_crops=osb.upscale_small_crops,
            sdcpp_cache_mode=osb.sdcpp_cache_mode,
            sdcpp_diffusion_quant=osb.sdcpp_diffusion_quant,
            sdcpp_text_encoder_quant=osb.sdcpp_text_encoder_quant,
            api_provider=api_provider,
            api_model=api_model,
            api_key=api_key,
            verbose=verbose,
        )
        log_message(
            f"Using {api_provider} ({api_model}) API for OSB inpainting",
            verbose=verbose,
        )
        return inpainter
    if inpainting_method == "none":
        log_message(
            "Using text background mode (no inpainting for non-solid regions)",
            verbose=verbose,
        )
        return None
    if inpainting_method == "opencv":
        log_message("Using OpenCV simple fill for inpainting", verbose=verbose)
        return None
    raise ValueError(f"Unknown OSB inpainting method: '{inpainting_method}'")


def _border_pixels(
    image: Image.Image, bounds: tuple[int, int, int, int], img_w: int, img_h: int
) -> np.ndarray | None:
    """RGB pixels in an OSB_EXPANSION_PX ring around `bounds`, or None if off-image."""
    x0, y0, x1, y1 = bounds
    sx1 = max(0, x0 - OSB_EXPANSION_PX)
    sy1 = max(0, y0 - OSB_EXPANSION_PX)
    sx2 = min(img_w, x1 + OSB_EXPANSION_PX)
    sy2 = min(img_h, y1 + OSB_EXPANSION_PX)
    if sx2 <= sx1 or sy2 <= sy1:
        return None
    crop_np = np.array(image.crop((sx1, sy1, sx2, sy2)).convert("RGB"))
    ring = np.ones(crop_np.shape[:2], dtype=bool)
    ix1 = max(0, x0 - sx1)
    iy1 = max(0, y0 - sy1)
    ix2 = min(crop_np.shape[1], x1 - sx1)
    iy2 = min(crop_np.shape[0], y1 - sy1)
    if ix2 > ix1 and iy2 > iy1:
        ring[iy1:iy2, ix1:ix2] = False
    return crop_np[ring]


def _is_color_page(image: Image.Image) -> bool:
    """Whether enough of the page is strongly colored to use the color-page text detector."""
    hsv = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    colorful = (hsv[..., 1] > 60) & (hsv[..., 2] > 40)
    return bool(colorful.mean() >= OSB_COLOR_PAGE_MIN_FRACTION)


def _has_glyph_evidence(glyphs: list[_Glyph]) -> bool:
    total = sum(g.area for g in glyphs)
    return len(glyphs) >= 2 or (len(glyphs) == 1 and total >= 30) or total >= 50


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m8)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


def _overlap(a: np.ndarray, ax: int, ay: int, b: np.ndarray, bx: int, by: int) -> int:
    """Pixels set in both masks, each placed with its top-left corner at (x, y)."""
    x0, y0 = max(ax, bx), max(ay, by)
    x1 = min(ax + a.shape[1], bx + b.shape[1])
    y1 = min(ay + a.shape[0], by + b.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0
    return int(
        np.count_nonzero(
            a[y0 - ay : y1 - ay, x0 - ax : x1 - ax]
            & b[y0 - by : y1 - by, x0 - bx : x1 - bx]
        )
    )


def _lab_distance(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    lab_a = cv2.cvtColor(np.uint8([[rgb_a]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )
    lab_b = cv2.cvtColor(np.uint8([[rgb_b]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )
    return float(np.linalg.norm(lab_a - lab_b))


def _is_stroke_shaped(mask: np.ndarray, area: int) -> bool:
    """Whether `mask` is elongated like a letter stroke rather than a compact counter."""
    radius = float(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3).max())
    return radius > 0 and (area / (4.0 * radius * radius)) >= 2.2


def _drop_containers(own: list[_Glyph], other: list[_Glyph]) -> list[_Glyph]:
    """Drop glyphs whose interior holds several crisp opposing glyphs.

    A caption frame or box interior is not a glyph. Only crisp opposing glyphs
    (`ratio >= 0.6`) count as enclosed content so low-contrast outline specks inside
    a single character aren't mistaken for text inside a box."""
    if not own or not other:
        return own
    crisp_other = [o for o in other if o.ratio >= 0.6]
    if len(crisp_other) < 3:
        return own
    total = sum(o.area for o in crisp_other)
    kept = []
    dropped_area = 0
    for glyph in own:
        h, w = glyph.mask.shape
        nearby = [
            o
            for o in crisp_other
            if o.x < glyph.x + w
            and glyph.x < o.x + o.mask.shape[1]
            and o.y < glyph.y + h
            and glyph.y < o.y + o.mask.shape[0]
        ]
        if len(nearby) < 3:
            kept.append(glyph)
            continue
        solid = _fill_holes(glyph.mask)
        inside = enclosing = n_inside = 0
        for o in nearby:
            if _overlap(o.mask, o.x, o.y, solid, glyph.x, glyph.y) >= 0.5 * o.area:
                inside += o.area
                n_inside += 1
            elif (
                _overlap(glyph.mask, glyph.x, glyph.y, _fill_holes(o.mask), o.x, o.y)
                >= 0.5 * glyph.area
            ):
                enclosing += o.area
        is_dominant = inside >= 0.5 * (total - enclosing)
        is_box = glyph.area >= 5 * inside and inside > 0 and n_inside >= 4
        if n_inside < 3 or (not is_dominant and not is_box):
            kept.append(glyph)
        else:
            dropped_area += glyph.area
    # Once a dominant box interior is removed, remaining low-contrast strips of the
    # same polarity are typically outer double-border frame bands rather than letters
    if dropped_area >= 5 * max(1, sum(g.area for g in kept)):
        kept = [g for g in kept if g.ratio >= 0.6]
    return kept


def _drop_outline_rings(own: list[_Glyph], other: list[_Glyph]) -> list[_Glyph]:
    """Drop rings wrapping stroke-shaped opposing glyphs (e.g. white halos around dark text).

    Compact counters inside white letters ('O', 'B', '8') are not stroke-shaped, so
    white letters on dark boxes stay intact."""
    if not own or not other:
        return own
    stroke_other = [o for o in other if _is_stroke_shaped(o.mask, o.area)]
    if not stroke_other:
        return own
    kept = []
    for glyph in own:
        solid = _fill_holes(glyph.mask)
        hole_mask = solid & ~glyph.mask
        hole_area = int(hole_mask.sum())
        if hole_area < 0.45 * glyph.area:
            kept.append(glyph)
            continue
        opp_inside = sum(
            o.area
            for o in stroke_other
            if _overlap(o.mask, o.x, o.y, hole_mask, glyph.x, glyph.y) >= 0.5 * o.area
        )
        if opp_inside >= 0.30 * glyph.area and opp_inside >= 0.45 * hole_area:
            continue
        kept.append(glyph)
    return kept


def _filter_to_letters(
    glyphs: list[_Glyph], letters: np.ndarray, min_overlap: float = 0.30
) -> list[_Glyph]:
    kept = []
    for glyph in glyphs:
        sub = letters[
            glyph.y : glyph.y + glyph.mask.shape[0],
            glyph.x : glyph.x + glyph.mask.shape[1],
        ]
        if (glyph.mask & sub).sum() >= min_overlap * glyph.area:
            kept.append(glyph)
    return kept


def _hollow_fill_area(
    gray: np.ndarray,
    letters: np.ndarray | None = None,
    require_outline_in_letters: bool = False,
    dark_glyph_area: int = 0,
) -> int:
    """Area of white regions shaped like the fills of hollow (outlined white) letters.

    A fill is a solid, stroke-shaped white region ringed by clearly darker pixels. Compact
    regions (counters), rings around dark letters (white outlines) and interiors holding most
    of the ink (caption frames) are not fills. Unlike the glyph border test, the 1px ring
    still catches outlines too thin or gray to pass it."""
    height, width = gray.shape
    ink = gray < 128
    ink_labels = None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray > 200).astype(np.uint8), connectivity=4
    )
    total = 0
    for label in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 20 or x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        y0, y1 = max(0, y - 2), min(height, y + h + 2)
        x0, x1 = max(0, x - 2), min(width, x + w + 2)
        m = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
        sub = gray[y0:y1, x0:x1]
        ring = cv2.dilate(m, np.ones((3, 3), np.uint8)) & (1 - m)
        fill_median = float(np.median(sub[m == 1]))
        if np.mean(sub[ring == 1] <= fill_median - 80) < 0.6:
            continue
        radius = float(cv2.distanceTransform(m, cv2.DIST_L2, 3).max())
        if area / (4 * radius * radius) < 2.5:
            continue
        solid = _fill_holes(m)
        if solid.sum() - area >= 0.5 * area:
            continue
        sub_ink = ink[y0:y1, x0:x1]
        enclosed = int((sub_ink & solid & (m == 0)).sum())
        if enclosed >= 0.15 * area:
            continue
        _, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = int((hierarchy[0][:, 3] >= 0).sum()) if hierarchy is not None else 0
        if holes > 2:
            if ink_labels is None:
                _, ink_labels = cv2.connectedComponents(ink.astype(np.uint8))
            # Ink just outside the region (its frame, or its own outline) is not its content
            outside = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool) & ~solid
            border_ids = np.unique(ink_labels[y0:y1, x0:x1][outside & sub_ink])
            border_ids = border_ids[border_ids > 0]
            border = (
                int(np.isin(ink_labels, border_ids).sum()) if border_ids.size else 0
            )
            if (dark_glyph_area > 0 and enclosed >= 0.5 * dark_glyph_area) or (
                enclosed >= 0.5 * max(1, int(ink.sum()) - border)
            ):
                continue
        if letters is not None:
            sub_l = letters[y0:y1, x0:x1]
            solid_u8 = solid.astype(np.uint8)
            outer_ring = cv2.dilate(solid_u8, np.ones((3, 3), np.uint8)) & (
                1 - solid_u8
            )
            out_ov = (
                float((sub_l & (outer_ring == 1)).sum() / int(outer_ring.sum()))
                if outer_ring.any()
                else 0.0
            )
            if require_outline_in_letters:
                # A hollow letter's dark outline lies in the text map; a white halo's
                # outer edge touches non-text background
                if out_ov < 0.65:
                    continue
            else:
                in_ov = float((sub_l & (m == 1)).sum() / max(1, area))
                if max(in_ov, out_ov) < 0.35:
                    continue
        total += area
    return total


def _hole_test_text_color(rgb: np.ndarray) -> tuple[int, int, int]:
    """Text color from an Otsu split: ink enclosing large holes is an outline around the text."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, light = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    frame = np.concatenate([light[0], light[-1], light[:, 0], light[:, -1]])
    bg_cls = int(frame.mean() >= 0.5)
    min_area = max(8, gray.size // 2000)

    # Background-class regions not connected to the frame: counters or outlined fills
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (light == bg_cls).astype(np.uint8), connectivity=4
    )
    is_hole = stats[:, cv2.CC_STAT_AREA] >= min_area
    is_hole[0] = False
    is_hole[
        np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ] = False
    holes = is_hole[labels]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (light != bg_cls).astype(np.uint8), connectivity=8
    )
    is_ink = stats[:, cv2.CC_STAT_AREA] >= min_area
    is_ink[0] = False
    ink = is_ink[labels]

    use_holes = holes.sum() / max(1, ink.sum()) >= 0.4
    text_mask = holes if use_holes else ink
    text_cls = bg_cls if use_holes else 1 - bg_cls
    core = cv2.erode(text_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pixels = rgb[core] if core.sum() >= 10 else rgb[text_mask]
    if len(pixels):
        median = np.median(pixels, axis=0).astype(int)
        if cv2.cvtColor(np.uint8([[median]]), cv2.COLOR_RGB2HSV)[0][0][1] >= 25:
            return tuple(int(c) for c in median)
    # Snap by Otsu class, not luminance: small JPEG text is often mid-gray
    return (255, 255, 255) if text_cls == 1 else (0, 0, 0)


def _glyph_contrast_polarity(
    rgb: np.ndarray,
    inner_slice: tuple[slice, slice],
    letters: np.ndarray,
) -> tuple[int, int, int] | None:
    """Black or white polarity for unoutlined text by contrasting `letters` against local bg."""
    inner_rgb = rgb[inner_slice]
    inner_letters = letters[inner_slice]
    if inner_letters.sum() < 20:
        return None
    inner_bg = ~inner_letters
    if inner_bg.sum() < 20:
        return None
    bg_med = np.median(inner_rgb[inner_bg], axis=0).astype(np.uint8)
    bg_lab = cv2.cvtColor(np.uint8([[bg_med]]), cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )

    core = cv2.erode(inner_letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fg_mask = core if core.sum() >= 30 else inner_letters
    fg_pixels = inner_rgb[fg_mask]
    fg_lab = (
        cv2.cvtColor(fg_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    dists = np.linalg.norm(fg_lab - bg_lab, axis=1)
    p95 = float(np.percentile(dists, 95))
    if p95 < 25.0:
        return None
    far = fg_pixels[dists >= max(25.0, 0.65 * p95)]
    if len(far) < 10:
        far = fg_pixels[dists >= 0.5 * p95]
    if len(far) == 0:
        return None
    med = np.median(far, axis=0)
    lum = 0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2]
    return (0, 0, 0) if lum < 128 else (255, 255, 255)


def _glyph_hue(
    pil_image: Image.Image,
    text_bounds: tuple[int, int, int, int],
    glyph_prob: np.ndarray,
) -> tuple[int, int, int] | None:
    """The hue of letters the text model marks, if most of their cores are colored.

    The map covers whole letters, outlines included, so the colored fill of an outlined
    SFX dominates its cores, while black text keeps them mostly dark. Taking the median
    within the dominant circular hue cluster prevents multi-color or gradient logos from
    blending into a muddy off-hue color."""
    x0, y0, x1, y1 = text_bounds
    img_w, img_h = pil_image.size
    pad = 4
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
    letters = (glyph_prob[py0:py1, px0:px1] > GLYPH_THRESHOLD).astype(np.uint8)
    core = cv2.erode(letters, np.ones((3, 3), np.uint8)) > 0
    if core.sum() < 30:
        return None
    rgb = np.array(pil_image.crop((px0, py0, px1, py1)).convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colored = core & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 60)
    if colored.sum() < OSB_GLYPH_HUE_MIN_SHARE * core.sum():
        return None
    hues = hsv[..., 0][colored]
    hist = np.bincount(hues, minlength=180)
    half_w = OSB_GLYPH_HUE_WINDOW_HALF_WIDTH
    padded = np.concatenate([hist[-half_w:], hist, hist[:half_w]])
    csum = np.cumsum(np.insert(padded, 0, 0))
    win_sums = csum[2 * half_w + 1 :] - csum[: -(2 * half_w + 1)]
    peak_h = int(np.argmax(win_sums))
    dh = np.abs(hues.astype(np.int16) - peak_h)
    in_peak = np.minimum(dh, 180 - dh) <= half_w
    hue_med = np.median(rgb[colored][in_peak], axis=0).astype(np.uint8)

    inner_rgb = rgb[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
    inner_bg = letters[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] == 0
    if inner_bg.sum() >= 30:
        bg_med = np.median(inner_rgb[inner_bg], axis=0).astype(np.uint8)
        if _lab_distance(hue_med, bg_med) < OSB_GLYPH_HUE_MIN_BG_LAB_DIST:
            return None

    return tuple(int(c) for c in hue_med)


def _detect_osb_text_color(
    pil_image: Image.Image,
    text_bounds: tuple[int, int, int, int],
    ref_bg_rgb: np.ndarray,
    fallback_fill_color: tuple[int, int, int] | None,
    is_color_page: bool,
    glyph_prob: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Text color of an OSB region, using the text map when available."""
    if is_color_page and glyph_prob is not None:
        # The outline heuristics only tell dark from light, so colored letters with
        # dark outlines would come out black
        hue = _glyph_hue(pil_image, text_bounds, glyph_prob)
        if hue is not None:
            return hue

    x0, y0, x1, y1 = text_bounds
    img_w, img_h = pil_image.size
    pad = 4
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
    rgb = np.array(pil_image.crop((px0, py0, px1, py1)).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    letters = None
    if glyph_prob is not None:
        sub_l = glyph_prob[py0:py1, px0:px1] > GLYPH_THRESHOLD
        # Skip text-map filtering when the page-scale pass barely found text (e.g. faint
        # thin-outlined hollow SFX that only appear clearly at 2x)
        if sub_l.sum() >= 30 and (sub_l.sum() >= 400 or sub_l.mean() >= 0.03):
            letters = sub_l

    if is_color_page:
        # Light saturated colors (a yellow banner) clear the gray cutoff but aren't white text
        neutral = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] <= 40
        white_src = ((gray > 200) & neutral).astype(np.uint8) * 255
    else:
        white_src = (gray > 200).astype(np.uint8) * 255

    all_dark = _outlined_glyph_components(
        gray, (gray < 50).astype(np.uint8) * 255, lambda border: border > 150
    )
    all_white = _outlined_glyph_components(
        gray, white_src, lambda border: border < 90, min_core_ratio=0.05
    )

    if letters is not None:
        dark = _filter_to_letters(all_dark, letters)
        white = _filter_to_letters(all_white, letters)
        dark_nf = [g for g in dark if not g.on_frame]
        white_nf = [g for g in white if not g.on_frame]
        if dark_nf:
            dark = dark_nf
        if white_nf:
            white = white_nf
    else:
        # Glyphs touching the padded crop edge are background, not text
        dark = [g for g in all_dark if not g.on_frame]
        white = [g for g in all_white if not g.on_frame]

    white = _drop_outline_rings(white, dark)
    dark, white = _drop_containers(dark, white), _drop_containers(white, dark)

    if not is_color_page:
        # Strict borders on B/W pages keep enclosed patches of art from passing as glyphs;
        # on color pages thin dark outlines around white letters sit around 0.50-0.58
        dark = [g for g in dark if g.ratio >= 0.6]
        white = [g for g in white if g.ratio >= 0.6]

    dark_area = sum(g.area for g in dark)
    white_area = sum(g.area for g in white)
    min_area = 0.02 * gray.size
    has_dark = len(dark) >= 2 or dark_area >= min_area
    has_white = len(white) >= 2 or white_area >= min_area

    if letters is not None and has_dark:
        outlined_hollow = _hollow_fill_area(
            gray,
            letters=letters,
            require_outline_in_letters=True,
            dark_glyph_area=dark_area,
        )
        if outlined_hollow >= 0.01 * gray.size and outlined_hollow >= 0.55 * dark_area:
            return (255, 255, 255)
    else:
        outlined_hollow = None

    if has_dark and not has_white:
        return (0, 0, 0)
    if has_white and not has_dark:
        return (255, 255, 255)

    if has_dark and has_white:
        fill_area = (
            outlined_hollow
            if outlined_hollow is not None
            else _hollow_fill_area(gray, letters=letters, dark_glyph_area=dark_area)
        )
        if len(white) == 1 and len(dark) >= 3 and fill_area < 0.01 * gray.size:
            return (0, 0, 0)
        return (0, 0, 0) if dark_area >= max(white_area, fill_area) else (255, 255, 255)

    fill_area = _hollow_fill_area(
        gray,
        letters=letters,
        require_outline_in_letters=False,
        dark_glyph_area=dark_area,
    )
    if fill_area >= 0.01 * gray.size:
        return (255, 255, 255)

    if is_color_page:
        if letters is not None:
            inner_slice = (slice(y0 - py0, y1 - py0), slice(x0 - px0, x1 - px0))
            polarity = _glyph_contrast_polarity(rgb, inner_slice, letters)
            if polarity is not None:
                return polarity
        return _general_text_color(
            pil_image, text_bounds, ref_bg_rgb, fallback_fill_color
        )

    return _hole_test_text_color(rgb)


def _general_text_color(
    pil_image: Image.Image,
    text_bounds: tuple[int, int, int, int],
    ref_bg_rgb: np.ndarray,
    fallback_fill_color: tuple[int, int, int] | None,
) -> tuple[int, int, int]:
    """Text color of an OSB region: outlined monochrome, then chromatic, then contrast."""
    bg_lab = cv2.cvtColor(np.uint8([[ref_bg_rgb]]), cv2.COLOR_RGB2LAB)[0][0]
    crop_rgb = np.array(pil_image.crop(text_bounds).convert("RGB"))
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)

    detected_text_color = None

    # Glyph cores whose border contrasts: dark text with a light outline, and the reverse
    dark_glyph_comps = _outlined_glyph_components(
        crop_gray,
        (crop_gray < 50).astype(np.uint8) * 255,
        lambda border: border > 150,
    )
    white_glyph_comps = _outlined_glyph_components(
        crop_gray,
        (crop_gray > 200).astype(np.uint8) * 255,
        lambda border: border < 90,
        min_core_ratio=0.05,
    )
    has_dark_outlines = _has_glyph_evidence(dark_glyph_comps)
    has_white_outlines = _has_glyph_evidence(white_glyph_comps)

    if has_dark_outlines and not has_white_outlines:
        detected_text_color = (0, 0, 0)
    elif has_white_outlines and not has_dark_outlines:
        detected_text_color = (255, 255, 255)
    elif has_dark_outlines and has_white_outlines:
        avg_dark_ratio = float(np.mean([g.ratio for g in dark_glyph_comps]))
        avg_white_ratio = float(np.mean([g.ratio for g in white_glyph_comps]))
        if (
            len(dark_glyph_comps) > len(white_glyph_comps)
            and avg_dark_ratio >= avg_white_ratio * 0.8
        ):
            detected_text_color = (0, 0, 0)
        elif (
            len(white_glyph_comps) > len(dark_glyph_comps)
            and avg_white_ratio >= avg_dark_ratio * 0.8
        ):
            detected_text_color = (255, 255, 255)
        elif avg_dark_ratio > avg_white_ratio:
            detected_text_color = (0, 0, 0)
        else:
            detected_text_color = (255, 255, 255)

    # Chromatic text: LAB contrast against the background
    if detected_text_color is None:
        crop_lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        dist_map = np.linalg.norm(crop_lab - bg_lab.astype(np.float32), axis=2)

        robust_max_dist = np.percentile(dist_map, 95)
        CONTRAST_THRESHOLD = max(30, robust_max_dist * 0.6)
        contrast_mask = (dist_map > CONTRAST_THRESHOLD).astype(np.uint8) * 255

        kernel_3 = np.ones((3, 3), np.uint8)
        contrast_mask = cv2.morphologyEx(contrast_mask, cv2.MORPH_CLOSE, kernel_3)
        contrast_mask = cv2.erode(
            contrast_mask,
            np.ones((2, 2), np.uint8),
            iterations=1,
        )

        contours, _ = cv2.findContours(
            contrast_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        clean_mask = np.zeros_like(contrast_mask)
        MIN_COMPONENT_AREA = 4
        for cnt in contours:
            if cv2.contourArea(cnt) >= MIN_COMPONENT_AREA:
                cv2.drawContours(
                    clean_mask,
                    [cnt],
                    -1,
                    255,
                    cv2.FILLED,
                )

        text_pixels_rgb = crop_rgb[clean_mask == 255]
        if len(text_pixels_rgb) >= 10:
            sampled_rgb = tuple(int(c) for c in np.median(text_pixels_rgb, axis=0))
            hsv = cv2.cvtColor(
                np.uint8([[sampled_rgb]]),
                cv2.COLOR_RGB2HSV,
            )[0][0]
            if hsv[1] >= 25:
                detected_text_color = sampled_rgb

    # Non-outlined monochrome text: contrast against the fill
    if detected_text_color is None:
        fill_for_contrast = (
            fallback_fill_color if fallback_fill_color is not None else (0, 0, 0)
        )
        fill_lum = (
            0.299 * fill_for_contrast[0]
            + 0.587 * fill_for_contrast[1]
            + 0.114 * fill_for_contrast[2]
        )
        detected_text_color = (0, 0, 0) if fill_lum >= 128 else (255, 255, 255)
    return detected_text_color


def _detect_monochrome_outline_for_colored_text(
    pil_image: Image.Image,
    text_bounds: tuple[int, int, int, int],
    glyph_prob: np.ndarray,
) -> tuple[int, int, int] | None:
    """Detect a black or white outline wrapping colored-filled OSB letters."""
    x0, y0, x1, y1 = text_bounds
    img_w, img_h = pil_image.size
    pad = 12
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
    if px1 <= px0 or py1 <= py0:
        return None
    rgb = np.array(pil_image.crop((px0, py0, px1, py1)).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    letters = glyph_prob[py0:py1, px0:px1] > GLYPH_THRESHOLD
    if letters.sum() < 100:
        return None
    fill = letters & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 60)
    if fill.sum() < 40:
        return None

    ring_r = max(3, min(10, round(min(img_w, img_h) * 0.004)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    outline_ring = (cv2.dilate(fill.astype(np.uint8), k) > 0) & (~fill)
    ring_area = float(outline_ring.sum())
    if ring_area < 40:
        return None

    k_far = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (4 * ring_r + 1, 4 * ring_r + 1)
    )
    far_bg = ~(cv2.dilate(fill.astype(np.uint8), k_far) > 0)
    far_bg_gray = float(np.median(gray[far_bg])) if far_bg.sum() >= 20 else None

    # Do not filter dark_ring by HSV saturation: near-black JPEG pixels around vivid
    # red/yellow fills still carry high HSV saturation.
    dark_ring = outline_ring & (gray < 75)
    white_ring = outline_ring & (gray > 190) & (hsv[..., 1] <= 55)
    dark_share = float(dark_ring.sum()) / ring_area
    white_share = float(white_ring.sum()) / ring_area
    dark_in_letters = float((dark_ring & letters).sum()) / ring_area
    white_in_letters = float((white_ring & letters).sum()) / ring_area

    if dark_share >= 0.55 and (
        (far_bg_gray is not None and far_bg_gray >= 100.0) or dark_in_letters >= 0.30
    ):
        return (0, 0, 0)
    if white_share >= 0.55 and (
        (far_bg_gray is not None and far_bg_gray <= 155.0) or white_in_letters >= 0.30
    ):
        return (255, 255, 255)
    return None


def _detect_osb_outline_color(
    pil_image: Image.Image,
    text_bounds: tuple[int, int, int, int],
    text_color_rgb: tuple[int, int, int],
    is_color_page: bool,
    glyph_prob: np.ndarray | None,
) -> tuple[int, int, int] | None:
    """Detect a chromatic outline on neutral OSB letters or a black/white outline on colored ones."""
    if not is_color_page or glyph_prob is None:
        return None
    if text_color_rgb not in ((255, 255, 255), (0, 0, 0)):
        return _detect_monochrome_outline_for_colored_text(
            pil_image, text_bounds, glyph_prob
        )

    x0, y0, x1, y1 = text_bounds
    img_w, img_h = pil_image.size
    pad = 8
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
    if px1 <= px0 or py1 <= py0:
        return None
    rgb = np.array(pil_image.crop((px0, py0, px1, py1)).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    letters = glyph_prob[py0:py1, px0:px1] > GLYPH_THRESHOLD
    if letters.sum() < 100:
        return None

    if text_color_rgb == (255, 255, 255):
        fill = letters & (gray > 190) & (hsv[..., 1] <= 45)
    else:
        fill = letters & (gray < 65) & (hsv[..., 1] <= 45)
    if fill.sum() < 40:
        return None

    ring_r = max(3, min(10, round(min(img_w, img_h) * 0.004)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    outline_ring = (cv2.dilate(fill.astype(np.uint8), k) > 0) & (~fill)
    if outline_ring.sum() < 40:
        return None

    colored = outline_ring & letters & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
    if float(colored.sum()) / float(outline_ring.sum()) < 0.40:
        return None

    outline_rgb = np.median(rgb[colored], axis=0).astype(np.uint8)
    outline_hsv = cv2.cvtColor(np.uint8([[outline_rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
    if int(outline_hsv[1]) < 75:
        return None

    # Require coherent hue around the outline (rejects chromatic aberration fringes)
    h_vals = hsv[..., 0][colored].astype(np.int16)
    dh = np.abs(h_vals - int(outline_hsv[0]))
    if float((np.minimum(dh, 180 - dh) <= 20).mean()) < 0.70:
        return None

    # Reject anti-aliased blends lying on the RGB segment between fill and exterior bg
    ext_ring = (cv2.dilate(letters.astype(np.uint8), k) > 0) & (~letters)
    if ext_ring.sum() < 30:
        ext_ring = ~letters
    if ext_ring.sum() >= 30:
        ext_bg = np.median(rgb[ext_ring], axis=0).astype(np.float32)
        p = outline_rgb.astype(np.float32)
        a = np.array(text_color_rgb, dtype=np.float32)
        ab = ext_bg - a
        t = float(
            np.clip(np.dot(p - a, ab) / max(1e-6, float(np.dot(ab, ab))), 0.0, 1.0)
        )
        if float(np.linalg.norm(p - (a + t * ab))) < 40.0:
            return None
        if (
            _lab_distance(outline_rgb, ext_bg.astype(np.uint8)) < 45.0
            or _lab_distance(outline_rgb, np.array(text_color_rgb, dtype=np.uint8))
            < 45.0
        ):
            return None

    return tuple(int(c) for c in outline_rgb)


class _RegionFill(NamedTuple):
    """How to fill one OSB region, from `_decide_osb_region_fill`."""

    composite_clip_bbox: tuple[int, int, int, int] | None
    original_bounds: tuple[int | None, int | None, int | None, int | None]
    fill_color: tuple[int, int, int] | None  # None: the region needs inpainting
    fallback_fill_color: tuple[int, int, int] | None
    text_color: tuple[int, int, int] | None
    outline_color: tuple[int, int, int] | None = None


def _glyph_prob_for_text_color(work: OutsideTextWork) -> np.ndarray | None:
    """Return the page text map for color detection without loading the text model
    solely for B/W color detection when inpainting does not use it."""
    if work.glyph_map is None:
        return None
    if (
        work.is_color_page
        or work.glyph_map.prob is not None
        or work.config.outside_text.inpainting_method == "lama_manga"
        or _composites_glyphs(work.config)
    ):
        return work.glyph_map.get()
    return None


def _decide_osb_region_fill(
    work: OutsideTextWork,
    current_image: Image.Image,
    group: dict[str, Any],
    region_number: int,
) -> _RegionFill:
    """Sample an OSB region's background and text colors to choose how to fill it."""
    img_w, img_h = work.img_w, work.img_h
    verbose = work.verbose
    composite_clip_bbox = None
    fill_color = None
    fallback_fill_color = None
    text_color = None
    bounds = (None, None, None, None)
    original_bbox_dict = group.get("original_bbox")
    if not original_bbox_dict:
        return _RegionFill(
            composite_clip_bbox, bounds, fill_color, fallback_fill_color, text_color
        )
    ox = int(original_bbox_dict.get("x", 0))
    oy = int(original_bbox_dict.get("y", 0))
    ow = int(original_bbox_dict.get("width", 0))
    oh = int(original_bbox_dict.get("height", 0))
    if ow <= 0 or oh <= 0:
        return _RegionFill(
            composite_clip_bbox, bounds, fill_color, fallback_fill_color, text_color
        )
    bounds = (
        max(0, min(img_w, ox)),
        max(0, min(img_h, oy)),
        max(0, min(img_w, ox + ow)),
        max(0, min(img_h, oy + oh)),
    )
    composite_clip_bbox = (ox, oy, ox + ow, oy + oh)

    # Determine detected text color for this region to ensure contrast
    if work.original_text_colors:
        votes_dark = 0
        votes_light = 0
        gx1, gy1, gx2, gy2 = composite_clip_bbox
        for (bx1, by1, bx2, by2), t_dark in work.original_text_colors.items():
            bcx = (bx1 + bx2) / 2
            bcy = (by1 + by2) / 2
            if gx1 <= bcx <= gx2 and gy1 <= bcy <= gy2:
                if t_dark:
                    votes_dark += 1
                else:
                    votes_light += 1
        if votes_dark > 0 or votes_light > 0:
            group_bg_is_dark = votes_dark >= votes_light

            # Detected value represents background brightness
            fallback_fill_color = (0, 0, 0) if group_bg_is_dark else (255, 255, 255)

            t_type = "Dark" if group_bg_is_dark else "Light"
            f_col = "White" if fallback_fill_color == (255, 255, 255) else "Black"
            log_message(
                f"OSB Region {region_number}: Detected {t_type} background. "
                f"Fallback fill: {f_col}.",
                verbose=verbose,
            )

    # Expanded sampling around the original bbox to find background color
    mask_indices = group.get("mask_indices", [])
    if mask_indices and work.raw_outside_text_results:
        text_bounds = _results_bounds(work.raw_outside_text_results, mask_indices)
    else:
        text_bounds = composite_clip_bbox
    border_pixels = _border_pixels(current_image, text_bounds, img_w, img_h)
    if border_pixels is None or len(border_pixels) < 20:
        return _RegionFill(
            composite_clip_bbox, bounds, fill_color, fallback_fill_color, text_color
        )

    detected_color, solid_ratio = _border_color(border_pixels)
    is_border_solid = solid_ratio >= OSB_SOLID_RATIO_THRESHOLD
    if is_border_solid or fallback_fill_color is None:
        fallback_fill_color = detected_color

    ref_bg_rgb = np.array(
        detected_color
        if is_border_solid
        else (fallback_fill_color if fallback_fill_color is not None else (0, 0, 0)),
        dtype=np.uint8,
    )
    glyph_prob_for_color = _glyph_prob_for_text_color(work)
    text_color = _detect_osb_text_color(
        work.pil_image,
        text_bounds,
        ref_bg_rgb,
        fallback_fill_color,
        work.is_color_page,
        glyph_prob_for_color,
    )
    outline_color = _detect_osb_outline_color(
        work.pil_image,
        text_bounds,
        text_color,
        work.is_color_page,
        glyph_prob_for_color,
    )

    force_fill = work.config.outside_text.inpainting_method == "opencv"

    # Get expanded bounds for this group to check solid color and for cv2 fill
    p_x0, p_y0, p_x1, p_y1 = composite_clip_bbox
    if mask_indices and work.outside_text_results:
        p_x0, p_y0, p_x1, p_y1 = _results_bounds(
            work.outside_text_results, mask_indices
        )
        p_x0, p_y0 = max(0, p_x0), max(0, p_y0)
        p_x1, p_y1 = min(img_w, p_x1), min(img_h, p_y1)

    expanded_is_solid = is_border_solid
    if not force_fill:
        eborder_pixels = _border_pixels(
            current_image, (p_x0, p_y0, p_x1, p_y1), img_w, img_h
        )
        if eborder_pixels is not None and eborder_pixels.size > 0:
            edetected_color, esolid_ratio = _border_color(eborder_pixels)
            if esolid_ratio >= OSB_SOLID_RATIO_THRESHOLD:
                expanded_is_solid = True
                fallback_fill_color = edetected_color

    if expanded_is_solid or force_fill:
        fill_color = (
            fallback_fill_color if fallback_fill_color is not None else detected_color
        )
        if force_fill:
            log_message(
                f"Using OpenCV simple fill for OSB region: {fill_color} background",
                verbose=verbose,
            )
        else:
            log_message(
                f"Skipping Flux for OSB region: detected solid {fill_color} background",
                verbose=verbose,
            )

    return _RegionFill(
        composite_clip_bbox,
        bounds,
        fill_color,
        fallback_fill_color,
        text_color,
        outline_color,
    )


def _clip_mask_to_bbox(
    mask: np.ndarray, bbox: tuple[int, int, int, int] | None
) -> np.ndarray:
    """Copy of `mask` with everything outside `bbox` cleared; a plain copy without one."""
    if bbox is None:
        return mask.copy()
    img_h, img_w = mask.shape
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, min(img_w, x1)), max(0, min(img_w, x2))
    y1, y2 = max(0, min(img_h, y1)), max(0, min(img_h, y2))
    clipped = np.zeros_like(mask)
    if x2 > x1 and y2 > y1:
        clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return clipped


def _glyph_inpaint_mask(
    work: OutsideTextWork,
    combined_mask: np.ndarray,
    composite_clip_bbox: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """The region's mask clipped to its text box, then shrunk to the dilated glyphs,
    allowing edge glyphs up to `lama_box_margin` past a tight box to clear outlines."""
    box_mask = _clip_mask_to_bbox(combined_mask, composite_clip_bbox)
    if composite_clip_bbox is None:
        return work.glyph_map.lama_mask(box_mask), None
    margin = lama_box_margin((work.img_w, work.img_h))
    x1, y1, x2, y2 = composite_clip_bbox
    expanded_bbox = (
        max(0, x1 - margin),
        max(0, y1 - margin),
        min(work.img_w, x2 + margin),
        min(work.img_h, y2 + margin),
    )
    spill_mask = np.zeros_like(box_mask, dtype=bool)
    spill_mask[
        expanded_bbox[1] : expanded_bbox[3], expanded_bbox[0] : expanded_bbox[2]
    ] = True
    if work.total_bubble_mask is not None:
        spill_mask &= ~work.total_bubble_mask
    refined = work.glyph_map.lama_mask(box_mask, spill_mask=spill_mask)
    if work.total_bubble_mask is not None:
        refined = refined & ~work.total_bubble_mask
    if refined.any():
        ry, rx = np.where(refined)
        expanded_bbox = (
            min(expanded_bbox[0], int(rx.min())),
            min(expanded_bbox[1], int(ry.min())),
            max(expanded_bbox[2], int(rx.max()) + 1),
            max(expanded_bbox[3], int(ry.max()) + 1),
        )
    return refined, expanded_bbox


def _composite_to_glyphs(
    work: OutsideTextWork,
    before: Image.Image,
    after: Image.Image,
    box_mask: np.ndarray,
) -> Image.Image:
    """Keep the original art between and around the letters of an edit-model inpaint.

    The edit models redraw their whole crop, so pasting the box would replace art
    the text never covered. LaMa already inpaints only the glyphs.
    """
    if not _composites_glyphs(work.config):
        return after
    return work.glyph_map.composite(before, after, box_mask)


def _run_grouped_flux(
    image: Image.Image,
    candidates: list[dict[str, Any]],
    inpainter,
    seed: int,
    request_coordinator,
    img_w: int,
    img_h: int,
    verbose: bool,
) -> tuple[Image.Image, int, int]:
    """Inpaint all queued OSB regions in one Flux pass, falling back to CV2 fills.

    Returns the image and the number of regions done by Flux and by CV2.
    """
    grouped_mask = np.zeros((img_h, img_w), dtype=bool)
    for candidate in candidates:
        grouped_mask = np.logical_or(grouped_mask, candidate["mask"])

    if np.any(grouped_mask):
        log_message(
            f"Running grouped Flux inpainting for {len(candidates)} OSB regions",
            verbose=verbose,
        )
        inpaint_kwargs = {
            "seed": seed,
            "verbose": verbose,
            "strict_mask_clipping": True,
            "ocr_params": {
                "type": "outside_text_group",
                "regions": len(candidates),
            },
        }
        if request_coordinator is not None:
            inpainted_image = request_coordinator.run(
                inpainter.inpaint_mask,
                image,
                grouped_mask,
                **inpaint_kwargs,
            )
        else:
            inpainted_image = inpainter.inpaint_mask(
                image,
                grouped_mask,
                **inpaint_kwargs,
            )
        if inpainted_image is image:
            raise RuntimeError("Flux returned original image (no inpaint)")
        return inpainted_image, len(candidates), 0
    return image, 0, 0


def _try_flux_inpaint(
    inpainter,
    image: Image.Image,
    mask: np.ndarray,
    seed: int,
    composite_clip_bbox,
    verbose: bool,
) -> Image.Image:
    """Inpaint one OSB region with Flux; raises on failure."""
    if inpainter is None:
        raise RuntimeError("Flux inpainter unavailable")
    inpainted_image = inpainter.inpaint_mask(
        image,
        mask,
        seed=seed,
        verbose=verbose,
        strict_mask_clipping=True,
        composite_clip_bbox=composite_clip_bbox,
    )
    if inpainted_image is image:
        raise RuntimeError("Flux returned original image (no inpaint)")
    return inpainted_image


def _run_flux_waves(
    image: Image.Image,
    candidates: list[dict[str, Any]],
    inpainter,
    request_coordinator,
    composite_candidate,
    verbose: bool,
) -> tuple[Image.Image, int]:
    """Run queued per-region Flux jobs in non-overlapping waves via the coordinator.

    Each result goes through `composite_candidate(before, after, candidate)`.
    Returns the image and the number of regions done by Flux.
    """
    flux_count = 0
    waves = partition_non_overlapping_waves(
        candidates,
        lambda candidate: candidate["context_bbox"],
    )
    log_message(
        f"Scheduling OSB Flux in {len(waves)} wave(s)",
        verbose=verbose,
    )

    for wave in waves:
        base_image = image

        def make_job(candidate, base_img=base_image):
            def job():
                image_for_job = base_img.copy()
                result_image = inpainter.inpaint_mask(
                    image_for_job,
                    candidate["mask"],
                    seed=candidate["seed"],
                    verbose=verbose,
                    strict_mask_clipping=True,
                    composite_clip_bbox=candidate["composite_clip_bbox"],
                )
                if result_image is image_for_job:
                    raise RuntimeError("Flux returned original image (no inpaint)")
                return {
                    "candidate": candidate,
                    "image": result_image,
                }

            return job

        results = request_coordinator.map_ordered(
            [make_job(candidate) for candidate in wave]
        )
        for result in results:
            candidate = result["candidate"]
            result_image = composite_candidate(base_image, result["image"], candidate)
            context_bbox = candidate["context_bbox"]
            if context_bbox is None:
                image = result_image
            else:
                image = paste_image_region(
                    image,
                    result_image,
                    context_bbox,
                )
            flux_count += 1
    return image, flux_count


def finish_outside_text_work(
    work: OutsideTextWork,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Run OSB inpainting for prepared work and attach render metadata."""
    pil_image = work.pil_image
    config = work.config
    verbose = work.verbose
    outside_text_results = work.outside_text_results
    total_bubble_mask = work.total_bubble_mask
    mask_groups = work.mask_groups
    img_w = work.img_w
    img_h = work.img_h
    outside_text_data = work.outside_text_data

    extracted_text_colors = {}
    extracted_outline_colors = {}
    none_skipped_clip_bboxes = set()
    current_image = pil_image

    log_message("Inpainting outside text regions...", verbose=verbose)

    inpainting_method = config.outside_text.inpainting_method
    inpainter = _create_osb_inpainter(config, verbose)
    if mask_groups:
        base_seed = (
            random.randint(1, 999999)
            if config.outside_text.seed == -1
            else config.outside_text.seed
        )

        flux_inpaints = 0
        cv2_inpaints = 0
        none_skips = 0
        group_flux_regions = bool(config.outside_text.group_inpainting_regions)
        grouped_flux_candidates = []
        request_coordinator = getattr(config, "request_coordinator", None)
        pending_flux_candidates = []

        def simple_fill(
            image,
            color,
            group,
            combined_mask,
            original_bbox_dict,
            bounds,
            *,
            clamp_to_glyphs: bool = False,
        ):
            """Fill the group's (tilt-aware) text boxes, else its whole mask.

            Boxes whose text gets rendered are left to the renderer, which paints
            them at the angle the translation is drawn at. On solid-background fast
            paths with text segmentation enabled, fills clamp to SAM-TS-L glyph masks
            so rectangular narration borders inside the box stay intact.
            """
            mask_indices = group.get("mask_indices", [])
            rect_mask = _build_osb_simple_fill_mask(
                img_w=img_w,
                img_h=img_h,
                mask_indices=mask_indices,
                outside_text_results=outside_text_results,
                outside_text_data=outside_text_data,
                config=config,
                fallback_bounds=bounds if original_bbox_dict else None,
                total_bubble_mask=total_bubble_mask,
            )
            boxes = _osb_fill_boxes(mask_indices, outside_text_results, img_w, img_h)
            glyph_prob = (
                work.glyph_map.get()
                if clamp_to_glyphs and work.glyph_map is not None
                else None
            )
            if (
                rect_mask is not None
                and boxes
                and all(idx < len(outside_text_data) for idx, _ in boxes)
            ):
                for idx, box in boxes:
                    item = outside_text_data[idx]
                    gmask = None
                    if glyph_prob is not None:
                        bx0, by0, bx1, by1 = box
                        if (glyph_prob[by0:by1, bx0:bx1] > GLYPH_THRESHOLD).any():
                            box_mask = np.zeros((img_h, img_w), dtype=bool)
                            box_mask[by0:by1, bx0:bx1] = True
                            if total_bubble_mask is not None:
                                box_mask &= ~total_bubble_mask
                            candidate_mask, _ = _glyph_inpaint_mask(work, box_mask, box)
                            if candidate_mask.any():
                                gmask = candidate_mask
                    item["pending_fill"] = _PendingOsbFill(
                        color,
                        box,
                        _effective_osb_tilt(item, config),
                        total_bubble_mask,
                        glyph_mask=gmask,
                    )
                return image
            fill_target = combined_mask if rect_mask is None else rect_mask
            if (
                glyph_prob is not None
                and (glyph_prob[fill_target] > GLYPH_THRESHOLD).any()
            ):
                candidate_mask, _ = _glyph_inpaint_mask(work, fill_target, bounds)
                if candidate_mask.any():
                    fill_target = candidate_mask
            return _fill_mask(image, fill_target, color)

        def flush_pending_flux_candidates():
            nonlocal current_image, flux_inpaints
            if not pending_flux_candidates:
                return

            candidates = list(pending_flux_candidates)
            pending_flux_candidates.clear()
            if request_coordinator is not None:
                current_image, flux_done = _run_flux_waves(
                    current_image,
                    candidates,
                    inpainter,
                    request_coordinator,
                    lambda before, after, candidate: _composite_to_glyphs(
                        work, before, after, candidate["box_mask"]
                    ),
                    verbose,
                )
                flux_inpaints += flux_done
                return

            for candidate in candidates:
                raise_if_cancelled()
                inpainted_image = _try_flux_inpaint(
                    inpainter,
                    current_image,
                    candidate["mask"],
                    candidate["seed"],
                    candidate["composite_clip_bbox"],
                    verbose,
                )
                flux_inpaints += 1
                current_image = _composite_to_glyphs(
                    work, current_image, inpainted_image, candidate["box_mask"]
                )

        for i, group in enumerate(mask_groups):
            raise_if_cancelled()
            log_message(
                f"Inpainting outside text region {i + 1}/{len(mask_groups)}",
                verbose=verbose,
            )
            combined_mask = group["combined_mask"]
            combined_mask = np.logical_and(
                combined_mask, np.logical_not(total_bubble_mask)
            )
            if not np.any(combined_mask):
                log_message(
                    "Skipping outside text region after bubble masking (no remaining area)",
                    verbose=verbose,
                )
                continue
            region_seed = base_seed + i if base_seed > 0 else base_seed

            original_bbox_dict = group.get("original_bbox")
            region = _decide_osb_region_fill(
                work, current_image, group, region_number=i + 1
            )
            composite_clip_bbox = region.composite_clip_bbox
            fill_color = region.fill_color
            fallback_fill_color = region.fallback_fill_color
            if region.text_color is not None:
                extracted_text_colors[composite_clip_bbox] = region.text_color
            if region.outline_color is not None:
                extracted_outline_colors[composite_clip_bbox] = region.outline_color

            region_fill_args = (
                group,
                combined_mask,
                original_bbox_dict,
                region.original_bounds,
            )

            if fill_color is not None:
                flush_pending_flux_candidates()
                current_image = simple_fill(
                    current_image,
                    fill_color,
                    *region_fill_args,
                    clamp_to_glyphs=(
                        inpainting_method != "opencv"
                        and bool(config.cleaning.text_segmentation)
                    ),
                )
                cv2_inpaints += 1
                continue

            if inpainting_method == "none":
                if composite_clip_bbox:
                    none_skipped_clip_bboxes.add(composite_clip_bbox)
                none_skips += 1
                log_message(
                    f"Skipping inpaint for non-solid OSB region {i + 1} (none mode)",
                    verbose=verbose,
                )
                continue

            if inpainting_method == "opencv":
                flush_pending_flux_candidates()
                current_image = simple_fill(
                    current_image,
                    fallback_fill_color if fallback_fill_color else (255, 255, 255),
                    *region_fill_args,
                )
                cv2_inpaints += 1
                continue

            # LaMa erases every masked pixel, so give it only the letters. The edit
            # models still see the box; when they are composited through the
            # glyphs, the page map and 2x box windows are built here, before their
            # weights load and park SAM-TS-L.
            inpaint_mask = combined_mask
            inpaint_clip_bbox = composite_clip_bbox
            box_mask = _clip_mask_to_bbox(combined_mask, composite_clip_bbox)
            if inpainting_method == "lama_manga":
                inpaint_mask, inpaint_clip_bbox = _glyph_inpaint_mask(
                    work, combined_mask, composite_clip_bbox
                )
            elif _composites_glyphs(config) and not group_flux_regions:
                work.glyph_map.prepare_composite(box_mask)

            mask_indices = group.get("mask_indices", [])
            if len(mask_indices) == 1 and mask_indices[0] < len(outside_text_data):
                item = outside_text_data[mask_indices[0]]
                restore_mask_full = _clip_mask_to_bbox(
                    inpaint_mask, inpaint_clip_bbox
                ).astype(bool)
                ix0, iy0, ix1, iy1 = (round(c) for c in item["bbox"])
                ix0, ix1 = max(0, min(img_w, ix0)), max(0, min(img_w, ix1))
                iy0, iy1 = max(0, min(img_h, iy0)), max(0, min(img_h, iy1))
                if ix1 > ix0 and iy1 > iy0:
                    restore_mask_full[iy0:iy1, ix0:ix1] = True
                if total_bubble_mask is not None:
                    restore_mask_full &= ~total_bubble_mask
                if restore_mask_full.any():
                    ry, rx = np.where(restore_mask_full)
                    rx0, ry0 = int(rx.min()), int(ry.min())
                    rx1, ry1 = int(rx.max()) + 1, int(ry.max()) + 1
                    item["original_crop_bbox"] = (rx0, ry0, rx1, ry1)
                    item["original_crop_pil"] = work.pil_image.crop(
                        (rx0, ry0, rx1, ry1)
                    )
                    item["original_crop_mask"] = Image.fromarray(
                        restore_mask_full[ry0:ry1, rx0:rx1].astype(np.uint8) * 255,
                        mode="L",
                    )

            if group_flux_regions:
                flush_pending_flux_candidates()
                grouped_mask = _clip_mask_to_bbox(inpaint_mask, inpaint_clip_bbox)

                if not np.any(grouped_mask):
                    log_message(
                        f"Skipping OSB region {i + 1} after grouped clip (no remaining area)",
                        verbose=verbose,
                    )
                    continue

                grouped_flux_candidates.append(
                    {
                        "index": i + 1,
                        "mask": grouped_mask,
                        "fill_mask": box_mask,
                    }
                )
                log_message(
                    f"Queued OSB region {i + 1} for grouped Flux inpainting",
                    verbose=verbose,
                )
                continue

            pending_flux_candidates.append(
                {
                    "index": i + 1,
                    "mask": inpaint_mask.copy(),
                    "fill_mask": combined_mask.copy(),
                    "box_mask": box_mask,
                    "seed": region_seed,
                    "composite_clip_bbox": inpaint_clip_bbox,
                    "group": group,
                    "original_bbox_dict": original_bbox_dict,
                    "original_bounds": region.original_bounds,
                    "context_bbox": expanded_mask_bbox(
                        inpaint_mask, current_image.size
                    ),
                }
            )
            if request_coordinator is not None:
                log_message(
                    f"Queued OSB region {i + 1} for intra-page Flux scheduling",
                    verbose=verbose,
                )

        flush_pending_flux_candidates()

        if grouped_flux_candidates:
            grouped_box_mask = np.logical_or.reduce(
                [c["fill_mask"] for c in grouped_flux_candidates]
            )
            if _composites_glyphs(config):
                work.glyph_map.prepare_composite(grouped_box_mask)
            before_grouped = current_image
            current_image, grouped_flux, grouped_cv2 = _run_grouped_flux(
                current_image,
                grouped_flux_candidates,
                inpainter,
                base_seed,
                request_coordinator,
                img_w,
                img_h,
                verbose,
            )
            flux_inpaints += grouped_flux
            cv2_inpaints += grouped_cv2
            if grouped_flux:
                current_image = _composite_to_glyphs(
                    work,
                    before_grouped,
                    current_image,
                    grouped_box_mask,
                )

        log_message("Outside text inpainting completed", verbose=verbose)
        parts = [
            f"Model: {flux_inpaints}",
            f"CV2: {cv2_inpaints}",
        ]
        if none_skips:
            parts.append(f"Skipped (none): {none_skips}")
        log_message(
            f"Inpainted {len(mask_groups)} outside text regions ({', '.join(parts)})",
            always_print=True,
        )

    _apply_inpaint_render_metadata(
        outside_text_data,
        extracted_text_colors,
        none_skipped_clip_bboxes,
        extracted_outline_colors=extracted_outline_colors,
    )
    return current_image, outside_text_data


def process_outside_text(
    pil_image: Image.Image,
    config: MangaTranslatorConfig,
    image_path: str | Path,
    image_format: str | None,
    verbose: bool = False,
    bubble_data: list[dict[str, Any]] | None = None,
    text_free_boxes: list[list[float]] | None = None,
    panels: list[tuple[int, int, int, int]] | None = None,
    glyph_map: PageGlyphMap | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """
    Process outside text detection, inpainting, and prepare data for translation.

    This function handles the complete outside text processing pipeline:
    1. Detects text outside speech bubbles using OCR
    2. Inpaints the detected text regions using FluxKontext
    3. Prepares the outside text data for translation API calls

    Args:
        pil_image: The PIL image to process
        config: MangaTranslatorConfig containing all settings
        image_path: Path to the original image file
        image_format: Original image format (PNG, JPEG, etc.)
        processing_scale: The scale factor for image processing
        verbose: Whether to print detailed logging
        glyph_map: The page's text map, shared with bubble cleaning

    Returns:
        Tuple containing:
        - processed_pil_image: The image after outside text inpainting
        - outside_text_data: List of dicts with outside text information for translation
    """
    work = prepare_outside_text_work(
        pil_image,
        config,
        image_path,
        image_format,
        verbose=verbose,
        bubble_data=bubble_data,
        text_free_boxes=text_free_boxes,
        panels=panels,
        glyph_map=glyph_map,
    )
    if work is None:
        return pil_image, []
    return finish_outside_text_work(work)
