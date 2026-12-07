import threading
from dataclasses import dataclass, field
from functools import partial

import cv2
import numpy as np
from PIL import Image

from core.config import MangaTranslatorConfig
from core.image.glyph_mask import (
    LAMA_LOW_THRESHOLD,
    UpscaledGlyphMap,
    composite_glyphs,
    expand_mask_through_white_halo,
    glyph_dilation_radius,
    page_glyph_probability,
    refine_box_mask_to_glyphs,
    refine_mask_to_glyphs,
)
from core.ml.hi_sam import predict_text_probability
from core.ml.model_manager import get_model_manager
from utils.exceptions import CancellationError
from utils.logging import log_message


@dataclass
class PageGlyphMap:
    """Text probability of the original page, computed on first use.

    Bubble cleaning, OSB tilt detection, LaMa's glyph masks, and the edit models' glyph
    composites share it, so the text segmentation model runs at most once per page, and
    not at all on pages that need none of them. The model stays on the device like the
    app's other models until a diffusion inpainter parks it to make room.
    """

    image: Image.Image
    verbose: bool = False
    # LaMa masks and edit-model composites add text found in each box at twice the text scale
    upscale_boxes: bool = False
    # Off by the user's choice; consumers then get no map, as when the model fails
    enabled: bool = True
    prob: np.ndarray | None = None
    failed: bool = False
    # Page-resolution boolean mask of non-text regions (e.g. parallel censor bars)
    # excluded from glyph probabilities, LaMa masks, and edit-model composites
    exclude_mask: np.ndarray | None = None
    _upscaled: UpscaledGlyphMap | None = field(default=None, init=False, repr=False)
    _upscaled_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    @classmethod
    def for_page(
        cls, image: Image.Image, config: MangaTranslatorConfig, verbose: bool
    ) -> "PageGlyphMap":
        method = config.outside_text.inpainting_method
        upscale_boxes = method == "lama_manga" or (
            method not in ("opencv", "none") and bool(config.outside_text.preserve_art)
        )
        return cls(
            image,
            verbose=verbose,
            upscale_boxes=upscale_boxes,
            enabled=config.cleaning.text_segmentation,
        )

    def get(self) -> np.ndarray | None:
        """The probability map, or None when the text model can't be loaded or run."""
        if self.prob is None and self.enabled and not self.failed:
            manager = get_model_manager()
            with manager.flux_inference_lock:
                # Another caller may have built it while this one waited
                if self.prob is None and not self.failed:
                    self._compute(manager)
        if self.prob is not None and self.exclude_mask is not None:
            return np.where(self.exclude_mask, 0.0, self.prob).astype(
                self.prob.dtype, copy=False
            )
        return self.prob

    def _compute(self, manager) -> None:
        # No local reference to the model, so unloading it frees its memory
        self.prob = page_glyph_probability(
            self.image,
            partial(
                predict_text_probability,
                manager.load_text_sam(verbose=self.verbose),
            ),
        )

    def box_probability(self, box: tuple[int, int, int, int]) -> np.ndarray | None:
        """Text probability inside `box` at twice the text scale, or None when that
        pass doesn't run for this page."""
        if not self.upscale_boxes or self.get() is None:
            return None
        # Cached reads skip flux_inference_lock and load_text_sam so post-diffusion
        # composites never reload a parked text model
        with self._upscaled_lock:
            if self._upscaled is not None and self._upscaled.covers(box):
                prob = self._upscaled.box_probability(box)
                if self.exclude_mask is not None:
                    x0, y0, x1, y1 = box
                    prob = np.where(self.exclude_mask[y0:y1, x0:x1], 0.0, prob)
                return prob
        manager = get_model_manager()
        with manager.flux_inference_lock, self._upscaled_lock:
            try:
                if self._upscaled is None:
                    self._upscaled = UpscaledGlyphMap(self.image)
                if self._upscaled.covers(box):
                    prob = self._upscaled.box_probability(box)
                else:
                    prob = self._upscaled.box_probability(
                        box,
                        lambda window: predict_text_probability(
                            manager.load_text_sam(verbose=self.verbose), window
                        ),
                    )
                if self.exclude_mask is not None:
                    x0, y0, x1, y1 = box
                    prob = np.where(self.exclude_mask[y0:y1, x0:x1], 0.0, prob)
                return prob
            except CancellationError:
                raise
            except Exception as e:
                self.upscale_boxes = False
                self._upscaled = None
                log_message(
                    f"Upscaled text segmentation failed ({e}); masks use the "
                    "page map alone",
                    always_print=True,
                )
                return None

    def prepare_composite(self, box_mask: np.ndarray) -> None:
        """Build the page map and any 2x windows covering `box_mask` before an edit
        model loads and parks the text model."""
        if self.get() is None or not self.upscale_boxes:
            return
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            np.asarray(box_mask, dtype=np.uint8), connectivity=8
        )
        for label in range(1, count):
            x, y, w, h = stats[label, :4]
            if w and h:
                self.box_probability((int(x), int(y), int(x + w), int(y + h)))

    def lama_mask(
        self, box_mask: np.ndarray, spill_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """`box_mask` shrunk to its dilated glyphs, including those found inside its
        bounds at twice the text scale; `box_mask` itself without a map."""
        glyph_prob = self.get()
        if glyph_prob is None:
            return (
                box_mask
                if self.exclude_mask is None
                else (np.asarray(box_mask, bool) & ~self.exclude_mask)
            )
        if self.exclude_mask is not None:
            box_mask = np.asarray(box_mask, bool) & ~self.exclude_mask
            if spill_mask is not None:
                spill_mask = np.asarray(spill_mask, bool) & ~self.exclude_mask
        radius = glyph_dilation_radius(self.image.size)
        bounds_mask = (
            box_mask
            if spill_mask is None
            else (np.asarray(box_mask, bool) | np.asarray(spill_mask, bool))
        )
        x, y, w, h = cv2.boundingRect(np.asarray(bounds_mask, np.uint8))
        box = (x, y, x + w, y + h)
        box_prob = self.box_probability(box) if w and h else None
        if box_prob is None:
            refined = refine_mask_to_glyphs(
                box_mask,
                glyph_prob,
                radius,
                low_threshold=LAMA_LOW_THRESHOLD,
                spill_mask=spill_mask,
            )
        else:
            refined = refine_box_mask_to_glyphs(
                box_mask,
                glyph_prob,
                box,
                box_prob,
                radius,
                low_threshold=LAMA_LOW_THRESHOLD,
                spill_mask=spill_mask,
            )
        if refined.any():
            rx, ry, rw, rh = cv2.boundingRect(refined.astype(np.uint8))
            pad = max(16, 3 * radius)
            img_w, img_h = self.image.size
            cx0, cy0 = max(0, rx - pad), max(0, ry - pad)
            cx1, cy1 = min(img_w, rx + rw + pad), min(img_h, ry + rh + pad)
            crop_rgb = np.asarray(self.image.crop((cx0, cy0, cx1, cy1)).convert("RGB"))
            refined[cy0:cy1, cx0:cx1] = expand_mask_through_white_halo(
                crop_rgb, refined[cy0:cy1, cx0:cx1], radius
            )
        return (
            refined & ~self.exclude_mask if self.exclude_mask is not None else refined
        )

    def composite(
        self, before: Image.Image, after: Image.Image, box_mask: np.ndarray
    ) -> Image.Image:
        """`after` pasted over `before` only on the glyphs of each `box_mask` region;
        `after` itself without a map."""
        glyph_prob = self.get()
        if glyph_prob is None:
            return after
        effective_mask = (
            box_mask
            if self.exclude_mask is None
            else (np.asarray(box_mask, bool) & ~self.exclude_mask)
        )
        out = composite_glyphs(
            np.asarray(before),
            np.asarray(after),
            effective_mask,
            glyph_prob,
            glyph_dilation_radius(self.image.size),
            box_probability=self.box_probability if self.upscale_boxes else None,
        )
        return Image.fromarray(out)
