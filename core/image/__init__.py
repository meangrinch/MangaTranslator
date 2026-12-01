"""
Image processing and analysis modules for MangaTranslator.

This subpackage contains modules for:
- Speech bubble, panel, and layout detection (RF-DETR-Seg, RT-DETR-v2, SAM)
- OCR text detection outside bubbles
- Image cleaning and preprocessing
- Inpainting for text removal
- General image utilities
"""

from .cleaning import clean_speech_bubbles
from .detection import detect_speech_bubbles
from .image_utils import (
    calculate_centroid_expansion_box,
    convert_image_to_target_mode,
    cv2_to_pil,
    pil_to_cv2,
    process_bubble_image_cached,
    resize_to_max_side,
    save_image_with_compression,
    upscale_image,
    upscale_image_to_dimension,
)
from .inpainting import FluxKontextInpainter
from .ocr_detection import OutsideTextDetector
from .tilt_detection import compute_effective_tilt_angle, detect_crop_tilt_angle

__all__ = [
    "FluxKontextInpainter",
    "OutsideTextDetector",
    "calculate_centroid_expansion_box",
    "clean_speech_bubbles",
    "compute_effective_tilt_angle",
    "convert_image_to_target_mode",
    "cv2_to_pil",
    "detect_crop_tilt_angle",
    "detect_speech_bubbles",
    "pil_to_cv2",
    "process_bubble_image_cached",
    "resize_to_max_side",
    "save_image_with_compression",
    "upscale_image",
    "upscale_image_to_dimension",
]
