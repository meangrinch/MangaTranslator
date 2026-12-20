from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from utils.cancellation import raise_if_cancelled

Box = tuple[int, int, int, int]

# SAM-TS-L was tuned on Manga109, whose single pages are ~830 px wide; pages are
# shrunk toward that scale but never enlarged. At 2x it gave crisper strokes but
# masked sweat marks and screentone as text, and LaMa results were no better
REFERENCE_SHORT_SIDE = 830
WINDOW = 1024
STRIDE = 768
# At the reference scale, 7 px covers white letter outlines and anti-aliasing
REFERENCE_DILATION = 7
MIN_DILATION = 2
THRESHOLD = 0.5
# LaMa masks and edit-model composites also take glyphs the model finds inside each
# text box at twice its text scale. Hollow and outlined SFX that the reference scale
# half-misses come out whole there, while outside text boxes that scale marks hair and
# hatching
UPSCALED_FACTOR = 2
# Composites also take fainter glyph parts connected to confident ones: a missed
# outline tail would survive the paste, while extra coverage only costs a little art
COMPOSITE_LOW_THRESHOLD = 0.15
# LaMa smears unmasked outline/shadow fragments back into the hole, so its glyph
# masks also keep connected fainter strokes above this floor
LAMA_LOW_THRESHOLD = 0.2
# Tight OSB boxes often touch or clip a letter's white outline or JPEG ringing;
# allowing edge glyphs to dilate up to 4 px past the box (at reference scale) clears
# that halo without chewing into surrounding art away from the letters
REFERENCE_LAMA_BOX_MARGIN = 4
# Tone matching of edit-model redraws samples flat pixels (level range within the
# window) where the redraw is within the tolerance of the original, and smooths the
# offset over a scale in dilation radii
TONE_FLAT_RANGE = 12
TONE_FLAT_WINDOW = 7
TONE_MATCH_TOLERANCE = 24
TONE_MATCH_MIN_SAMPLES = 16
TONE_SIGMA_RADII = 3
# Text the OSB model missed: letters merge into one region when the gap between them
# is within this share of the larger one's letter size. Wider gaps reach art beside
# the text, and verifying merged regions as one lets that art through
TEXT_GROUP_GAP = 0.4
# Specks and regions smaller than these areas (pixels at the reference scale) are noise
MIN_LETTER_AREA = 20
MIN_TEXT_AREA = 150
# A letter, or a verified word, belongs to a detection when this share of its box
# lies inside it
VERIFIED_LETTER_OVERLAP = 0.5
# Split a recovered GlyphGroup along disjoint detections only when the combined sub-box
# area is at most this share of the single enclosing box (e.g. a sparse diagonal shout
# wrapping artwork, never a straight word split into halves)
SPARSE_GROUP_SPLIT_MAX_FILL = 0.60
# Text covers at most 22% of a bubble's fill on 376 sample bubbles, and all of the
# fill of an SFX letter detected as a bubble
FILL_TEXT_MAX_SHARE = 0.5
# Bubble fills keep ink the model doesn't take for text (blush hatching, screentone,
# frames) from this many dilation radii away from the text. On 380 sample bubbles the
# nearest blush stroke was 1.57 away, and the one missed letter (a 。) was 1.31 away
ART_MIN_TEXT_DISTANCE = 1.5


def glyph_scale(size: tuple[int, int]) -> float:
    """Scale that brings a (width, height) page to the model's text size."""
    return min(1.0, REFERENCE_SHORT_SIDE / min(size))


def glyph_dilation_radius(size: tuple[int, int]) -> int:
    """Glyph mask dilation in page pixels for a (width, height) page."""
    return max(
        MIN_DILATION, round(REFERENCE_DILATION * min(size) / REFERENCE_SHORT_SIDE)
    )


def lama_box_margin(size: tuple[int, int]) -> int:
    """Allowed glyph-dilation spillover past a tight OSB box, in page pixels."""
    return max(1, round(REFERENCE_LAMA_BOX_MARGIN * min(size) / REFERENCE_SHORT_SIDE))


def _area_scale(size: tuple[int, int]) -> float:
    """Scale of areas on a (width, height) page relative to the reference scale."""
    return (min(size) / REFERENCE_SHORT_SIDE) ** 2


def _window_starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, STRIDE))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return starts


def page_glyph_probability(
    image: Image.Image, predict: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Per-pixel text probability for the whole page, at the page's resolution."""
    width, height = image.size
    rgb = np.asarray(image.convert("RGB"))
    scale = glyph_scale(image.size)
    if scale < 1.0:
        scaled_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, scaled_size, interpolation=cv2.INTER_AREA)

    rows, cols = rgb.shape[:2]
    total = np.zeros((rows, cols), np.float32)
    counts = np.zeros((rows, cols), np.float32)
    for y in _window_starts(rows):
        for x in _window_starts(cols):
            # A window takes up to ~30 s on the CPU
            raise_if_cancelled()
            window = rgb[y : y + WINDOW, x : x + WINDOW]
            h, w = window.shape[:2]
            total[y : y + h, x : x + w] += predict(window)
            counts[y : y + h, x : x + w] += 1
    prob = total / counts
    if scale < 1.0:
        prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
    return prob


class UpscaledGlyphMap:
    """Text probability of a page at UPSCALED_FACTOR times the model's text scale.

    It is computed only in the windows that cover requested boxes, each at most once, so
    a box's values match those of the whole page at that scale.
    """

    def __init__(self, image: Image.Image):
        self.size = image.size
        width, height = image.size
        scale = UPSCALED_FACTOR * glyph_scale(image.size)
        scaled_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        self._rgb = cv2.resize(
            np.asarray(image.convert("RGB")), scaled_size, interpolation=interpolation
        )
        rows, cols = self._rgb.shape[:2]
        self._total = np.zeros((rows, cols), np.float32)
        self._counts = np.zeros((rows, cols), np.float32)
        self._done: set[tuple[int, int]] = set()

    def _box_bounds(self, box: Box) -> tuple[int, int, int, int, float, float]:
        x0, y0, x1, y1 = box
        width, height = self.size
        rows, cols = self._total.shape
        sx, sy = cols / width, rows / height
        # Scaled pixels that linear interpolation back to the box reads
        lo_x = max(0, int(np.floor((x0 + 0.5) * sx - 0.5)) - 1)
        hi_x = min(cols, int(np.ceil((x1 - 0.5) * sx - 0.5)) + 2)
        lo_y = max(0, int(np.floor((y0 + 0.5) * sy - 0.5)) - 1)
        hi_y = min(rows, int(np.ceil((y1 - 0.5) * sy - 0.5)) + 2)
        return lo_x, hi_x, lo_y, hi_y, sx, sy

    def covers(self, box: Box) -> bool:
        """Whether every 2x window intersecting `box` has already been computed."""
        lo_x, hi_x, lo_y, hi_y, _, _ = self._box_bounds(box)
        rows, cols = self._total.shape
        return all(
            (y, x) in self._done
            for y in _window_starts(rows)
            if y < hi_y and y + WINDOW > lo_y
            for x in _window_starts(cols)
            if x < hi_x and x + WINDOW > lo_x
        )

    def box_probability(
        self, box: Box, predict: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> np.ndarray:
        """Probability inside `box` (x0, y0, x1, y1), at the page's resolution."""
        x0, y0, x1, y1 = box
        rows, cols = self._total.shape
        lo_x, hi_x, lo_y, hi_y, sx, sy = self._box_bounds(box)
        for y in _window_starts(rows):
            if y >= hi_y or y + WINDOW <= lo_y:
                continue
            for x in _window_starts(cols):
                if x >= hi_x or x + WINDOW <= lo_x or (y, x) in self._done:
                    continue
                if predict is None:
                    raise RuntimeError("Missing predictor for uncached 2x window")
                raise_if_cancelled()
                window = self._rgb[y : y + WINDOW, x : x + WINDOW]
                h, w = window.shape[:2]
                self._total[y : y + h, x : x + w] += predict(window)
                self._counts[y : y + h, x : x + w] += 1
                self._done.add((y, x))
        prob = self._total[lo_y:hi_y, lo_x:hi_x] / self._counts[lo_y:hi_y, lo_x:hi_x]
        # Sampled like resizing the whole scaled map back to the page
        to_scaled = np.float32(
            [
                [sx, 0, (x0 + 0.5) * sx - 0.5 - lo_x],
                [0, sy, (y0 + 0.5) * sy - 0.5 - lo_y],
            ]
        )
        return cv2.warpAffine(
            prob,
            to_scaled,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )


def _glyph_pixels(prob: np.ndarray, low_threshold: float | None) -> np.ndarray:
    """Pixels above THRESHOLD, plus weaker ones connected to them if `low_threshold`."""
    strong = prob > THRESHOLD
    if low_threshold is None or not strong.any():
        return strong
    _, labels = cv2.connectedComponents(
        (prob > low_threshold).astype(np.uint8), connectivity=8
    )
    return np.isin(labels, np.unique(labels[strong]))


def refine_mask_to_glyphs(
    box_mask: np.ndarray,
    glyph_prob: np.ndarray,
    radius: int,
    low_threshold: float | None = None,
    spill_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shrink each region of `box_mask` to its dilated glyphs.

    With `low_threshold`, faint glyph parts connected to confident ones count too.
    With `spill_mask`, glyphs overlapping a region may dilate into `spill_mask` to
    clear outlines clipped by a tight box, without selecting outside marks or expanding
    whole-box fallbacks. A region where the model finds no text keeps its whole box,
    so text the model misses is still erased.
    """
    box_mask = np.asarray(box_mask, dtype=bool)
    spill_bool = None if spill_mask is None else np.asarray(spill_mask, dtype=bool)
    img_h, img_w = box_mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        box_mask.astype(np.uint8), connectivity=8
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    refined = np.zeros_like(box_mask)
    for label in range(1, count):
        x, y, w, h = stats[label, :4]
        # Glyphs cut by the box edge still dilate into it, so look past the edge
        x0, y0 = max(0, x - radius), max(0, y - radius)
        x1, y1 = min(img_w, x + w + radius), min(img_h, y + h + radius)
        region = labels[y0:y1, x0:x1] == label
        glyphs = _glyph_pixels(glyph_prob[y0:y1, x0:x1], low_threshold)
        if spill_bool is not None:
            _, cc = cv2.connectedComponents(glyphs.astype(np.uint8), connectivity=8)
            hit = np.unique(cc[glyphs & region])
            hit = hit[hit > 0]
            if hit.size == 0:
                refined[y0:y1, x0:x1] |= region
                continue
            selected = np.isin(cc, hit).astype(np.uint8)
            clip = region | spill_bool[y0:y1, x0:x1]
            refined[y0:y1, x0:x1] |= cv2.dilate(selected, kernel).astype(bool) & clip
        else:
            glyphs = cv2.dilate(glyphs.astype(np.uint8), kernel).astype(bool) & region
            refined[y0:y1, x0:x1] |= glyphs if glyphs.any() else region
    return refined


def refine_box_mask_to_glyphs(
    box_mask: np.ndarray,
    glyph_prob: np.ndarray,
    box: Box,
    box_prob: np.ndarray,
    radius: int,
    low_threshold: float | None = None,
    spill_mask: np.ndarray | None = None,
) -> np.ndarray:
    """refine_mask_to_glyphs for a mask inside `box`, where `box_prob` (another pass's
    probability over the box) raises the page map. `glyph_prob` is not changed."""
    x0, y0, x1, y1 = box
    img_h, img_w = box_mask.shape
    # refine_mask_to_glyphs looks `radius` past each region, so this crop is exact
    cx0, cy0 = max(0, x0 - radius), max(0, y0 - radius)
    cx1, cy1 = min(img_w, x1 + radius), min(img_h, y1 + radius)
    prob = glyph_prob[cy0:cy1, cx0:cx1].copy()
    inside = prob[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0]
    np.maximum(inside, box_prob, out=inside)
    spill_crop = None if spill_mask is None else spill_mask[cy0:cy1, cx0:cx1]
    refined = np.zeros_like(box_mask, dtype=bool)
    refined[cy0:cy1, cx0:cx1] = refine_mask_to_glyphs(
        box_mask[cy0:cy1, cx0:cx1],
        prob,
        radius,
        low_threshold=low_threshold,
        spill_mask=spill_crop,
    )
    return refined


# Thick-outline halo absorption for LaMa masks: only triggers when the immediate
# boundary outside the dilated glyph mask is predominantly neutral white while the
# wider context is non-white art (never on plain white paper).
_HALO_INNER_WHITE_MIN = 0.70
_HALO_OUTER_WHITE_MAX = 0.60
_HALO_MIN_LUM_DROP = 25.0
_HALO_PURE_LUM = 232
_HALO_PURE_CHROMA = 22
_HALO_NEAR_LUM = 218
_HALO_NEAR_CHROMA = 28


def expand_mask_through_white_halo(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Expand each component of `mask` through an unmasked thick white text outline.

    When SAM-TS-L segments only the colored letter core and `radius` stops inside a
    wider white outline, LaMa sees pure white all around the boundary and fills the
    hole solid white. Each component is checked independently so mixed boxes (e.g.
    outlined and unoutlined glyphs) only expand where a white halo actually exists.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m.copy()

    r_ch = image_rgb[..., 0].astype(np.int16)
    g_ch = image_rgb[..., 1].astype(np.int16)
    b_ch = image_rgb[..., 2].astype(np.int16)
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(
        np.minimum(r_ch, g_ch), b_ch
    )
    is_white = (lum >= _HALO_PURE_LUM) & (chroma <= _HALO_PURE_CHROMA)
    near_white = (lum >= _HALO_NEAR_LUM) & (chroma <= _HALO_NEAR_CHROMA)

    max_extra = max(6, radius)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_outer_in = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max_extra + 1, 2 * max_extra + 1)
    )
    k_outer_out = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * (max_extra + radius) + 1, 2 * (max_extra + radius) + 1)
    )
    aa_r = max(2, min(4, radius // 5))
    k_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * aa_r + 1, 2 * aa_r + 1))

    n_cc, labels = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    out = m.copy()
    for cid in range(1, n_cc):
        comp = labels == cid
        if comp.sum() < 40:
            continue
        c_u8 = comp.astype(np.uint8)
        inner_ring = (cv2.dilate(c_u8, k3) > 0) & (~m)
        if inner_ring.sum() < 20:
            continue
        outer_band = (
            (cv2.dilate(c_u8, k_outer_out) > 0)
            & (cv2.dilate(c_u8, k_outer_in) == 0)
            & (~m)
        )
        if outer_band.sum() < 30:
            continue
        if (
            float(is_white[inner_ring].mean()) < _HALO_INNER_WHITE_MIN
            or float(is_white[outer_band].mean()) > _HALO_OUTER_WHITE_MAX
            or float(np.median(lum[inner_ring])) - float(np.median(lum[outer_band]))
            < _HALO_MIN_LUM_DROP
        ):
            continue
        reach = (cv2.dilate(c_u8, k_outer_in) > 0) & (~comp)
        cand = near_white & reach
        if not cand.any():
            continue
        _, hcc = cv2.connectedComponents((cand | comp).astype(np.uint8), connectivity=8)
        seeds = np.unique(hcc[comp])
        seeds = seeds[seeds > 0]
        absorbed = np.isin(hcc, seeds)
        out |= cv2.dilate(absorbed.astype(np.uint8), k_aa) > 0
    return out


def glyphs_missed_by_fill(
    prob: np.ndarray,
    region: np.ndarray,
    filled: np.ndarray,
    size: tuple[int, int],
    measure_region: np.ndarray | None = None,
) -> np.ndarray:
    """Dilated letters inside `region` that `filled` leaves partly uncovered, clipped
    to `region`, on a crop of a (width, height) page.

    Bubble fills skip letters that touch the outline, since those don't enclose paper.
    Letters the fill covers are left out, so it doesn't grow around them. Component
    areas are measured within `measure_region` (defaulting to `region`) so conjoined
    seams can preserve split strokes without exterior false positives or adjacent
    outside text inflating border cusps. Only the in-region portion is dilated so
    exterior pixels cannot bridge back into unrelated border edges. A fill that is
    mostly text is the inside of a hollow letter detected as a bubble, so it gets
    nothing.
    """
    above = prob > THRESHOLD
    glyphs_in_region = above & region
    if (glyphs_in_region & filled).sum() > FILL_TEXT_MAX_SHARE * filled.sum():
        return np.zeros_like(region, dtype=bool)
    scope = region if measure_region is None else (region | measure_region)
    measured_glyphs = above & scope
    count, labels = cv2.connectedComponents(
        measured_glyphs.astype(np.uint8), connectivity=8
    )
    uncovered = np.bincount(labels[measured_glyphs & ~filled], minlength=count)
    uncovered_in_region = np.bincount(
        labels[glyphs_in_region & ~filled], minlength=count
    )
    keep = (uncovered >= MIN_LETTER_AREA * _area_scale(size)) & (
        uncovered_in_region > 0
    )
    keep[0] = False
    if not keep.any():
        return np.zeros_like(region, dtype=bool)
    radius = glyph_dilation_radius(size)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    kept_in_region = keep[labels] & region
    return cv2.dilate(kept_in_region.astype(np.uint8), kernel).astype(bool) & region


def art_in_fill(
    prob: np.ndarray,
    ink: np.ndarray,
    filled: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """Ink inside `filled` away from all text, with its anti-aliased edge, on a crop
    of a (width, height) page.

    Marks a few pixels apart form one group, which counts as text if any part of it
    is near a letter. Specks are left to the fill, and a fill without text gets
    nothing, since the model misses lone ellipses and small kana.
    """
    glyphs = prob > THRESHOLD
    if not (glyphs & filled).any():
        return np.zeros_like(filled, dtype=bool)
    radius = glyph_dilation_radius(size)
    edge = max(1, radius // 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
    ink = ink & filled
    groups = cv2.dilate(ink.astype(np.uint8), kernel).astype(bool) & filled
    count, labels = cv2.connectedComponents(groups.astype(np.uint8), connectivity=8)
    text_distance = cv2.distanceTransform(
        (~glyphs).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5
    )
    nearest = np.full(count, np.inf, np.float32)
    np.minimum.at(nearest, labels[ink], text_distance[ink])
    area = np.bincount(labels[ink], minlength=count)
    keep = (nearest >= ART_MIN_TEXT_DISTANCE * radius) & (
        area >= MIN_LETTER_AREA * _area_scale(size)
    )
    keep[0] = False
    return keep[labels]


def _is_flat(image: np.ndarray) -> np.ndarray:
    kernel = np.ones((TONE_FLAT_WINDOW, TONE_FLAT_WINDOW), np.uint8)
    spread = (cv2.dilate(image, kernel) - cv2.erode(image, kernel)).reshape(
        image.shape[0], image.shape[1], -1
    )
    return spread.max(axis=2) < TONE_FLAT_RANGE


def _match_tone(
    before: np.ndarray, after: np.ndarray, samples: np.ndarray, sigma: float
) -> np.ndarray:
    """`after` shifted by the smoothed before-after offset measured at `samples`.

    Edit models redraw the paper a few levels off, which glyph-shaped composites would
    show as ghosts on flat areas. Only flat pixels where the redraw agrees with the
    original are sampled, since redrawn lines and texture sit slightly off and would
    bias the offset.
    """
    flat = samples & _is_flat(before) & _is_flat(after)
    after = after.astype(np.float32)
    diff = before.astype(np.float32) - after
    weight = (flat & (np.abs(diff).max(axis=2) < TONE_MATCH_TOLERANCE)).astype(
        np.float32
    )
    if weight.sum() < TONE_MATCH_MIN_SAMPLES:
        return after
    global_offset = (diff * weight[..., None]).sum(axis=(0, 1)) / weight.sum()
    density = cv2.GaussianBlur(weight, (0, 0), sigma)
    local = cv2.GaussianBlur(diff * weight[..., None], (0, 0), sigma)
    local = local / np.maximum(density, 1e-6)[..., None]
    # Far from any sample the local estimate is noise, so ease to the global offset
    trust = np.clip(density / 0.05, 0.0, 1.0)[..., None]
    return after + trust * local + (1 - trust) * global_offset


def composite_glyphs(
    before: np.ndarray,
    after: np.ndarray,
    box_mask: np.ndarray,
    glyph_prob: np.ndarray,
    radius: int,
    box_probability: Callable[[Box], np.ndarray | None] | None = None,
) -> np.ndarray:
    """Paste the inpainted `after` over `before` only on each box region's glyphs.

    Inside a region, art away from the dilated glyphs keeps its original pixels. The
    glyph edge fades back to the original over half the dilation, and the redraw is
    tone-matched to the original art it replaces. When `box_probability` is given, it
    raises `glyph_prob` inside each connected region's bounding box without mutating
    `glyph_prob`. A region where the model finds no text takes `after` across its whole
    box, as before glyph masks.
    """
    box_mask = np.asarray(box_mask, dtype=bool)
    img_h, img_w = box_mask.shape
    out = before.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        box_mask.astype(np.uint8), connectivity=8
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    feather = max(1, radius // 2)
    for label in range(1, count):
        x, y, w, h = stats[label, :4]
        crop = (slice(y, y + h), slice(x, x + w))
        region = labels[crop] == label
        x0, y0 = max(0, x - radius), max(0, y - radius)
        x1, y1 = min(img_w, x + w + radius), min(img_h, y + h + radius)
        prob_crop = glyph_prob[y0:y1, x0:x1]
        if box_probability is not None:
            box_prob = box_probability((int(x), int(y), int(x + w), int(y + h)))
            if box_prob is not None:
                prob_crop = prob_crop.copy()
                inside = prob_crop[y - y0 : y + h - y0, x - x0 : x + w - x0]
                np.maximum(inside, box_prob, out=inside)
        glyphs_ext = _glyph_pixels(prob_crop, COMPOSITE_LOW_THRESHOLD)
        glyphs_ext = cv2.dilate(glyphs_ext.astype(np.uint8), kernel).astype(bool)
        glyphs = glyphs_ext[y - y0 : y + h - y0, x - x0 : x + w - x0] & region
        if not glyphs.any():
            glyphs = region
        if (glyphs == region).all():
            alpha = region.astype(np.float32)
            redraw = after[crop].astype(np.float32)
        else:
            # Distance to the kept art inside the region, so glyphs cut by the box
            # edge stay fully redrawn there
            inside = distance_transform_edt(glyphs | ~region)
            alpha = np.clip(inside / feather, 0.0, 1.0) * glyphs
            redraw = _match_tone(
                before[crop], after[crop], region & ~glyphs, TONE_SIGMA_RADII * radius
            )
        a = alpha[..., None]
        blended = redraw * a + before[crop].astype(np.float32) * (1 - a)
        out[crop] = np.where(
            region[..., None], np.clip(blended, 0, 255).round(), out[crop]
        ).astype(out.dtype)
    return out


class GlyphGroup(NamedTuple):
    """Bounds (x0, y0, x1, y1) of a text region and of each of its letters."""

    box: Box
    components: list[Box]


def _letter_size(box: Box) -> int:
    # Long strokes are measured by their width, so a line doesn't reach far letters
    w, h = box[2] - box[0], box[3] - box[1]
    return min(max(w, h), 2 * min(w, h) + 2)


def _gap(a: Box, b: Box) -> int:
    return max(max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3]))


def group_glyphs(glyph: np.ndarray) -> list[GlyphGroup]:
    """Connected glyph pixels grouped into text regions by the gaps between them."""
    area_scale = _area_scale(glyph.shape)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(glyph, np.uint8), connectivity=8
    )
    letters = [
        (int(x), int(y), int(x + w), int(y + h), int(area))
        for x, y, w, h, area in stats[1:count]
        if area >= MIN_LETTER_AREA * area_scale
    ]
    letters.sort()
    sizes = [_letter_size(letter[:4]) for letter in letters]
    reach = TEXT_GROUP_GAP * max(sizes, default=0)
    parent = list(range(len(letters)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(letters):
        for j in range(i + 1, len(letters)):
            b = letters[j]
            # Sorted by left edge, so no later letter can be within reach
            if b[0] - a[2] > reach:
                break
            if _gap(a[:4], b[:4]) <= TEXT_GROUP_GAP * max(sizes[i], sizes[j]):
                parent[root(i)] = root(j)

    members: dict[int, list[int]] = {}
    for i in range(len(letters)):
        members.setdefault(root(i), []).append(i)
    groups = []
    for indices in members.values():
        if sum(letters[i][4] for i in indices) < MIN_TEXT_AREA * area_scale:
            continue
        boxes = [letters[i][:4] for i in indices]
        groups.append(GlyphGroup(_bounds(boxes), boxes))
    return groups


def _bounds(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _overlap_share(inner: Box, outer) -> float:
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0, w) * max(0, h) / max(1, area)


def verified_glyph_box(group: GlyphGroup, detections: list) -> Box | None:
    """Bounds of the group's letters that lie inside a detection box, or None.

    Art merged into the group, such as a censor bar beside the letters, stays out.
    """
    kept = [
        box
        for box in group.components
        if any(_overlap_share(box, d) > VERIFIED_LETTER_OVERLAP for d in detections)
    ]
    return _bounds(kept) if kept else None


def verified_glyph_boxes(group: GlyphGroup, detections: list) -> list[Box]:
    """Bounds of the group's confirmed letters, split along disjoint detections when
    one enclosing box would wrap mostly empty art (e.g. a curved/diagonal shout).
    """
    kept = [
        box
        for box in group.components
        if any(_overlap_share(box, d) > VERIFIED_LETTER_OVERLAP for d in detections)
    ]
    if not kept:
        return []
    outer = _bounds(kept)
    clusters = texts_sharing_detections(kept, detections)
    if len(clusters) < 2:
        return [outer]
    sub_boxes = [_bounds([kept[i] for i in cluster]) for cluster in clusters]
    outer_area = max(1, (outer[2] - outer[0]) * (outer[3] - outer[1]))
    sub_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in sub_boxes)
    if sub_area > SPARSE_GROUP_SPLIT_MAX_FILL * outer_area:
        return [outer]
    return sub_boxes


def texts_sharing_detections(boxes: list[Box], detections: list) -> list[list[int]]:
    """Indices of `boxes` grouped into texts: boxes join when one detection holds most
    of each, directly or through a chain of such boxes.

    Word spaces split a caption into regions; the OSB model's box spans the caption.
    """
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for detection in detections:
        inside = [
            i
            for i, box in enumerate(boxes)
            if _overlap_share(box, detection) > VERIFIED_LETTER_OVERLAP
        ]
        for i in inside[1:]:
            parent[root(i)] = root(inside[0])

    texts: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        texts.setdefault(root(i), []).append(i)
    return list(texts.values())
