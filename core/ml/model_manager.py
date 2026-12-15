import contextlib
import fnmatch
import hashlib
import logging
import os
import shutil
import threading
from enum import Enum
from pathlib import Path

import torch
from huggingface_hub import (
    get_hf_file_metadata,
    hf_hub_download,
    hf_hub_url,
    snapshot_download,
)
from spandrel import ModelLoader
from transformers import (
    RTDetrImageProcessor,
    RTDetrV2ForObjectDetection,
    Sam2Model,
    Sam2Processor,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
)

from core.device import (
    empty_cache,
    get_best_device,
    get_best_dtype,
    get_device_info,
    is_pre_ampere_cuda,
)
from core.ml.rfdetr_layout import (
    RFDETR_COMIC_LAYOUT_REPO_ID,
    RFDETR_COMIC_LAYOUT_WEIGHTS_FILENAME,
    build_rfdetr_comic_layout_predictor,
)
from core.ml.rtdetr_adapter import RTDetrYOLOAdapter
from core.ml.sdcpp_server import SDCppServerManager
from utils.cancellation import raise_if_cancelled
from utils.exceptions import ModelError
from utils.logging import log_message
from utils.model_metadata import (
    FLUX_SDCPP_QUANT_FILES,
    FLUX_SDNQ_QUANT_REPOS,
    flux_sdnq_quant_default,
)

FLUX_KONTEXT_DEFAULT_PROMPT = "Remove all text."
FLUX_EDIT_DEFAULT_PROMPT = (
    "Erase only the Japanese lettering and sound effect characters. "
    "Do not remove or alter any other lines or marks in the artwork."
)


def _add_cancel_check_to_denoise_loops(blocks) -> None:
    """Raise CancellationError after each denoising step of a modular pipeline.

    Modular pipelines have no step callback or interrupt flag; a raising block is the
    documented way to stop them, and the pipeline stays usable afterwards.
    """
    from diffusers.modular_pipelines import (
        LoopSequentialPipelineBlocks,
        ModularPipelineBlocks,
    )

    class CancelCheck(ModularPipelineBlocks):
        @property
        def inputs(self):
            return []

        def __call__(self, components, block_state, i, t):
            raise_if_cancelled()
            return components, block_state

    def denoise_loops(block):
        if (
            isinstance(block, LoopSequentialPipelineBlocks)
            and "denoiser" in block.sub_blocks
        ):
            yield block
        for sub_block in getattr(block, "sub_blocks", {}).values():
            yield from denoise_loops(sub_block)

    for loop in denoise_loops(blocks):
        loop.sub_blocks["cancel_check"] = CancelCheck()


def _wrap_fp32_vae(vae, *, encode_output_dtype: torch.dtype | None = None) -> None:
    """Cast FP16 inputs to float32 at the FLUX VAE boundary to prevent FP16 overflow/banding.

    When `encode_output_dtype` is set (FluxKontextPipeline concatenates encoded image
    latents straight into the FP16 transformer), the posterior is cast back afterwards.
    """
    orig_encode = vae.encode
    orig_decode = vae.decode

    def _fp32_encode(x, *args, **kwargs):
        out = orig_encode(x.to(dtype=torch.float32), *args, **kwargs)
        if encode_output_dtype is not None:
            dist = out.latent_dist if hasattr(out, "latent_dist") else out[0]
            dist.parameters = dist.parameters.to(encode_output_dtype)
            dist.mean = dist.mean.to(encode_output_dtype)
            dist.logvar = dist.logvar.to(encode_output_dtype)
            dist.std = dist.std.to(encode_output_dtype)
            dist.var = dist.var.to(encode_output_dtype)
        return out

    def _fp32_decode(z, *args, **kwargs):
        return orig_decode(z.to(dtype=torch.float32), *args, **kwargs)

    vae.encode = _fp32_encode
    vae.decode = _fp32_decode


def _wrap_encode_prompt_dtype(pipeline, target_dtype: torch.dtype) -> None:
    """Cast prompt_embeds from an FP32 Qwen3 text encoder to the DiT's compute dtype."""
    orig_encode_prompt = pipeline.encode_prompt

    def _encode_prompt(*args, **kwargs):
        prompt_embeds, *rest = orig_encode_prompt(*args, **kwargs)
        return (prompt_embeds.to(dtype=target_dtype), *rest)

    pipeline.encode_prompt = _encode_prompt


class ModelType(Enum):
    """Enumeration of available model types."""

    UPSCALE = "upscale"
    UPSCALE_LITE = "upscale_lite"
    RFDETR_COMIC_LAYOUT = "rfdetr_comic_layout"
    RTDETR_CONJOINED_BUBBLE = "rtdetr_conjoined_bubble"
    SAM2 = "sam2"
    SAM3 = "sam3"
    MANGA_OCR = "manga_ocr"
    HAYAI_OCR = "hayai_ocr"
    BABERU_OCR = "baberu_ocr"
    PADDLE_OCR_VL = "paddle_ocr_vl"
    FLUX_TRANSFORMER = "flux_transformer"
    FLUX_TEXT_ENCODER = "flux_text_encoder"
    FLUX_PIPELINE = "flux_pipeline"
    FLUX_KONTEXT_SDNQ_PIPELINE = "flux_kontext_sdnq_pipeline"
    FLUX_KLEIN_9B_PIPELINE = "flux_klein_9b_pipeline"
    FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE = "flux_klein_4b_sdnq_8bit_pipeline"
    FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE = "flux_klein_4b_sdnq_4bit_pipeline"
    FLUX3_KLEIN_SDNQ_8BIT_PIPELINE = "flux3_klein_sdnq_8bit_pipeline"
    FLUX3_KLEIN_SDNQ_4BIT_PIPELINE = "flux3_klein_sdnq_4bit_pipeline"
    FIBO2_SDNQ_8BIT_PIPELINE = "fibo2_sdnq_8bit_pipeline"
    FIBO2_SDNQ_4BIT_PIPELINE = "fibo2_sdnq_4bit_pipeline"
    QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE = "qwen_image_21_sdnq_8bit_pipeline"
    QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE = "qwen_image_21_sdnq_4bit_pipeline"
    LAMA_MANGA = "lama_manga"
    TEXT_SAM = "text_sam"
    SDCPP_SERVER = "sdcpp_server"
    FLUX2_SDCPP_VAE = "flux2_sdcpp_vae"
    QWEN_IMAGE_21_SDCPP_VAE = "qwen_image_21_sdcpp_vae"
    FLUX_KONTEXT_SDCPP_CLIP_L = "flux_kontext_sdcpp_clip_l"
    FLUX_KONTEXT_SDCPP_VAE = "flux_kontext_sdcpp_vae"


# Old flat folder -> its place in the task-grouped layout (flux/sdcpp moves before flux)
_LEGACY_MODEL_DIRS = (
    ("flux/sdcpp", "inpainting/sdcpp"),
    ("flux", "inpainting/diffusers"),
    ("lama", "inpainting/lama"),
    ("rtdetr", "detection/rtdetr"),
    ("sam", "detection/sam"),
    ("manga-ocr-base", "ocr/manga-ocr-base"),
    ("paddleocr-vl-1.6", "ocr/paddleocr-vl-1.6"),
    ("sdcpp", "runtime/sdcpp"),
)

# Known retired YOLO weight files and folders cleaned up on startup
_RETIRED_YOLO_DIRS = (
    "yolo",
    "detection/yolo",
)
_RETIRED_YOLO_FILES = (
    "yolov8m_seg-speech-bubble.pt",
    "manga109-segmentation-bubble.pt",
    "animetext_yolov12x.pt",
    "manga109_v2023.12.07_l_yolov11.pt",
)


def migrate_model_dirs(models_dir: Path | str = "./models") -> None:
    """Move downloads from the old flat models/ layout into the task-grouped one
    and remove known retired model files (leaving unknown/custom files intact).

    A migrated folder is left where it is when its new location already exists.
    """
    models_dir = Path(models_dir)
    for old, new in _LEGACY_MODEL_DIRS:
        src, dst = models_dir / old, models_dir / new
        if not src.is_dir() or dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            src.rename(dst)
        except OSError as e:
            log_message(
                f"Could not move {src} to {dst} ({e}). Move it by hand to avoid "
                "downloading its models again.",
                always_print=True,
            )
            continue
        log_message(f"Moved {src} to {dst}", always_print=True)

    for rel in _RETIRED_YOLO_DIRS:
        target = models_dir / rel
        if not target.is_dir():
            continue
        removed_any = False
        for filename in _RETIRED_YOLO_FILES:
            retired_file = target / filename
            if not retired_file.is_file():
                continue
            try:
                retired_file.unlink()
                removed_any = True
            except OSError as e:
                log_message(
                    f"Could not remove retired model file {retired_file} ({e}).",
                    always_print=True,
                )
        cache_dir = target / ".cache"
        if cache_dir.is_dir():
            try:
                shutil.rmtree(cache_dir)
                removed_any = True
            except OSError as e:
                log_message(
                    f"Could not remove retired model cache {cache_dir} ({e}).",
                    always_print=True,
                )
        try:
            if not any(target.iterdir()):
                target.rmdir()
                log_message(f"Removed retired model folder {target}", always_print=True)
            elif removed_any:
                log_message(
                    f"Removed retired model files from {target} (kept remaining files)",
                    always_print=True,
                )
        except OSError as e:
            log_message(
                f"Could not remove retired model folder {target} ({e}).",
                always_print=True,
            )


class ModelManager:
    """Singleton model manager for MangaTranslator."""

    _instance = None
    _lock = threading.RLock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the model manager (only once due to singleton pattern)."""
        with self._lock:
            if self._initialized:
                return

            self.device = get_best_device()
            self.dtype = get_best_dtype(self.device)

            self.models = {}
            self._apply_models_dir(Path("./models"))
            self.model_urls = self._init_model_urls()
            self.model_hf_repos = self._init_hf_repos()

            self.use_hf_cache = False
            self.hf_token = None
            self.flux_hf_token = None
            self.flux_residual_diff_threshold = 0.15
            self.sdcpp_server_manager = SDCppServerManager(
                self.model_paths[ModelType.SDCPP_SERVER]
            )

            # Serializes Flux pipeline inference across threads (CPU offload is not thread-safe)
            self.flux_inference_lock = threading.Lock()
            # SAM-TS-L sits in RAM after park_text_sam until load_text_sam returns it
            self._text_sam_parked = False
            # Active (low_vram, prompt) state and pre-encoded CPU prompt embeddings per SDNQ model
            self._sdnq_load_state: dict[ModelType, tuple[bool, str | None]] = {}
            self._sdnq_prompt_embeds: dict[ModelType, object] = {}

            self._initialized = True
            log_message(
                f"Model Manager initialized on device: {self.device}", always_print=True
            )

    def _apply_models_dir(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir).resolve()
        self.diffusers_cache_dir = self.models_dir / "inpainting" / "diffusers"
        self.sam_cache_dir = self.models_dir / "detection" / "sam"
        self.model_paths = self._init_model_paths()

    def _flux_sdcpp_base_dir(self) -> Path:
        """Base directory for sd.cpp model weights."""
        return self.models_dir / "inpainting" / "sdcpp"

    def _init_model_paths(self):
        """Initialize model file paths."""
        model_dir = self.models_dir
        detection_dir = model_dir / "detection"
        flux_sdcpp_dir = self._flux_sdcpp_base_dir()
        flux_kontext_sdcpp_dir = flux_sdcpp_dir / "kontext"
        return {
            ModelType.UPSCALE: (
                model_dir / "upscale" / "2x-AnimeSharpV4_RCAN.safetensors"
            ),
            ModelType.UPSCALE_LITE: (
                model_dir / "upscale" / "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors"
            ),
            ModelType.RFDETR_COMIC_LAYOUT: (
                detection_dir / "rfdetr" / "rfdetr-seg-2xlarge-comic-layout.safetensors"
            ),
            ModelType.RTDETR_CONJOINED_BUBBLE: (
                detection_dir / "rtdetr" / "comic-text-and-bubble-detector"
            ),
            ModelType.LAMA_MANGA: (
                model_dir / "inpainting" / "lama" / "lama-manga.safetensors"
            ),
            ModelType.TEXT_SAM: (
                detection_dir / "text_sam" / "koharu-text-sam-ts-l.safetensors"
            ),
            ModelType.MANGA_OCR: (model_dir / "ocr" / "manga-ocr-base"),
            ModelType.HAYAI_OCR: (model_dir / "ocr" / "hayai-ocr-v2.5-nova"),
            ModelType.BABERU_OCR: (model_dir / "ocr" / "baberu-ocr"),
            ModelType.PADDLE_OCR_VL: (model_dir / "ocr" / "paddleocr-vl-1.6"),
            ModelType.SDCPP_SERVER: (
                model_dir / "runtime" / "sdcpp" / SDCppServerManager.RELEASE_TAG
            ),
            ModelType.FLUX2_SDCPP_VAE: (flux_sdcpp_dir / "flux2-vae.safetensors"),
            ModelType.QWEN_IMAGE_21_SDCPP_VAE: (
                flux_sdcpp_dir / "qwen_image_2.1_vae_bf16.safetensors"
            ),
            ModelType.FLUX_KONTEXT_SDCPP_CLIP_L: (
                flux_kontext_sdcpp_dir / "clip_l.safetensors"
            ),
            ModelType.FLUX_KONTEXT_SDCPP_VAE: (
                flux_kontext_sdcpp_dir / "ae.safetensors"
            ),
        }

    def _init_model_urls(self):
        """Initialize model download URLs."""
        return {
            ModelType.UPSCALE: (
                "https://huggingface.co/Kim2091/2x-AnimeSharpV4/resolve/main/"
                "2x-AnimeSharpV4_RCAN.safetensors"
            ),
            ModelType.UPSCALE_LITE: (
                "https://huggingface.co/Kim2091/2x-AnimeSharpV4/resolve/main/"
                "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors"
            ),
            ModelType.FLUX2_SDCPP_VAE: (
                "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/"
                "split_files/vae/flux2-vae.safetensors"
            ),
            ModelType.QWEN_IMAGE_21_SDCPP_VAE: (
                "https://huggingface.co/unsloth/Qwen-Image-2.1-FP8/resolve/main/"
                "vae/qwen_image_2.1_vae_bf16.safetensors"
            ),
            ModelType.FLUX_KONTEXT_SDCPP_CLIP_L: (
                "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/"
                "clip_l.safetensors"
            ),
            ModelType.FLUX_KONTEXT_SDCPP_VAE: (
                "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/"
                "split_files/vae/ae.safetensors"
            ),
        }

    def _init_hf_repos(self):
        """Initialize Hugging Face repository information."""
        repos = {
            ModelType.UPSCALE: {
                "repo_id": "Kim2091/2x-AnimeSharpV4",
                "filename": "2x-AnimeSharpV4_RCAN.safetensors",
            },
            ModelType.UPSCALE_LITE: {
                "repo_id": "Kim2091/2x-AnimeSharpV4",
                "filename": "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors",
            },
            ModelType.RFDETR_COMIC_LAYOUT: {
                "repo_id": RFDETR_COMIC_LAYOUT_REPO_ID,
                "filename": RFDETR_COMIC_LAYOUT_WEIGHTS_FILENAME,
            },
            ModelType.RTDETR_CONJOINED_BUBBLE: {
                "repo_id": "ogkalu/comic-text-and-bubble-detector",
                "ignore_patterns": ["onnx/*", "*.onnx"],
            },
            ModelType.SAM2: {
                "repo_id": "facebook/sam2.1-hiera-large",
            },
            ModelType.SAM3: {
                "repo_id": "facebook/sam3",
                "requires_token": True,
            },
            ModelType.FLUX_PIPELINE: {
                "repo_id": "black-forest-labs/FLUX.1-Kontext-dev",
                "filename": None,  # Pipeline loaded via from_pretrained
            },
        }

        repos[ModelType.FLUX_TRANSFORMER] = {
            "repo_id": "nunchaku-tech/nunchaku-flux.1-kontext-dev",
            "filename": None,  # Will be constructed dynamically in load_flux_models()
        }
        repos[ModelType.FLUX_TEXT_ENCODER] = {
            "repo_id": "nunchaku-tech/nunchaku-t5",
            "filename": "awq-int4-flux.1-t5xxl.safetensors",
        }
        repos[ModelType.MANGA_OCR] = {
            "repo_id": "kha-white/manga-ocr-base",
            "revision": "refs/pr/4",
        }
        repos[ModelType.HAYAI_OCR] = {
            "repo_id": "JustANormalTinkerer/hayai-ocr-v2.5-nova",
        }
        repos[ModelType.BABERU_OCR] = {
            "repo_id": "genshiai-daichi/baberu-ocr",
            "ignore_patterns": ["onnx/*", "*.onnx", "assets/*"],
        }
        repos[ModelType.PADDLE_OCR_VL] = {
            "repo_id": "PaddlePaddle/PaddleOCR-VL-1.6",
        }
        # Flux.1 Kontext SDNQ (cross-platform, no token required)
        repos[ModelType.FLUX_KONTEXT_SDNQ_PIPELINE] = {
            "repo_id": "Disty0/FLUX.1-Kontext-dev-SDNQ-uint4-svd-r32",
        }
        # Flux.2 Klein models (SDNQ quantized, public)
        repos[ModelType.FLUX_KLEIN_9B_PIPELINE] = {
            "repo_id": "Disty0/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32",
        }
        flux_klein_4b_sdnq_repos = FLUX_SDNQ_QUANT_REPOS["flux_klein_4b"]["repos"]
        repos[ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE] = {
            "repo_id": flux_klein_4b_sdnq_repos["8bit"],
            "modular": True,
        }
        repos[ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE] = {
            "repo_id": flux_klein_4b_sdnq_repos["4bit"],
        }
        flux3_klein_sdnq_repos = FLUX_SDNQ_QUANT_REPOS["flux3_klein"]["repos"]
        repos[ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE] = {
            "repo_id": flux3_klein_sdnq_repos["8bit"],
        }
        repos[ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE] = {
            "repo_id": flux3_klein_sdnq_repos["4bit"],
        }
        fibo2_sdnq_repos = FLUX_SDNQ_QUANT_REPOS["fibo2_edit_turbo"]["repos"]
        repos[ModelType.FIBO2_SDNQ_8BIT_PIPELINE] = {
            "repo_id": fibo2_sdnq_repos["8bit"],
        }
        repos[ModelType.FIBO2_SDNQ_4BIT_PIPELINE] = {
            "repo_id": fibo2_sdnq_repos["4bit"],
        }
        qwen_image_21_sdnq_repos = FLUX_SDNQ_QUANT_REPOS["qwen_image_2_1_turbo"][
            "repos"
        ]
        repos[ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE] = {
            "repo_id": qwen_image_21_sdnq_repos["8bit"],
            "vae_repo_id": "madebyollin/texture-fix-vae-for-qwen-image-2.1",
        }
        repos[ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE] = {
            "repo_id": qwen_image_21_sdnq_repos["4bit"],
        }
        repos[ModelType.LAMA_MANGA] = {
            "repo_id": "mayocream/lama-manga",
            "filename": "lama-manga.safetensors",
        }
        repos[ModelType.TEXT_SAM] = {
            "repo_id": "mayocream/koharu-text-sam-ts-l",
            "filename": "model.safetensors",
        }
        # The FLUX.2 VAE, shared by Flux.2 Klein, Flux.3 Image Klein, and Fibo 2.0
        repos[ModelType.FLUX2_SDCPP_VAE] = {
            "repo_id": "Comfy-Org/flux2-dev",
            "filename": "split_files/vae/flux2-vae.safetensors",
        }
        repos[ModelType.QWEN_IMAGE_21_SDCPP_VAE] = {
            "repo_id": "unsloth/Qwen-Image-2.1-FP8",
            "filename": "vae/qwen_image_2.1_vae_bf16.safetensors",
        }
        repos[ModelType.FLUX_KONTEXT_SDCPP_CLIP_L] = {
            "repo_id": "comfyanonymous/flux_text_encoders",
            "filename": "clip_l.safetensors",
        }
        repos[ModelType.FLUX_KONTEXT_SDCPP_VAE] = {
            "repo_id": "Comfy-Org/Lumina_Image_2.0_Repackaged",
            "filename": "split_files/vae/ae.safetensors",
        }

        return repos

    def _enable_hf_xet_high_performance(self) -> None:
        if "HF_XET_HIGH_PERFORMANCE" not in os.environ:
            os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    def _hf_cache_dir(self, local_dir: Path | str) -> str | None:
        """cache_dir for from_pretrained; None selects the default HF cache."""
        return None if self.use_hf_cache else str(local_dir)

    def _remove_empty_child_dirs(self, root: Path, verbose: bool = False) -> None:
        if not root.exists():
            return
        for path in sorted(
            (child for child in root.rglob("*") if child.is_dir()),
            key=lambda child: len(child.parts),
            reverse=True,
        ):
            try:
                path.rmdir()
                log_message(
                    f"Removed empty download directory {path}.", verbose=verbose
                )
            except OSError:
                pass

    def _prune_ignored_repo_files(
        self,
        target_dir: Path,
        ignore_patterns: list[str] | str | None,
        verbose: bool = False,
    ) -> None:
        if not ignore_patterns or not target_dir.is_dir():
            return
        target_resolved = target_dir.resolve()
        try:
            target_resolved.relative_to(self.models_dir)
        except ValueError:
            return
        if target_resolved == self.models_dir:
            return

        patterns = (
            [ignore_patterns] if isinstance(ignore_patterns, str) else ignore_patterns
        )
        normalized_patterns = [
            f"{p}*" if p.endswith("/") else p
            for p in (pattern.replace("\\", "/") for pattern in patterns)
        ]

        removed = 0
        metadata_root = target_dir / ".cache" / "huggingface" / "download"
        for path in list(target_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(target_dir)
            if rel.parts and rel.parts[0] == ".cache":
                continue
            rel_posix = rel.as_posix()
            if not any(
                fnmatch.fnmatchcase(rel_posix, pattern)
                for pattern in normalized_patterns
            ):
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as e:
                log_message(
                    f"Warning: Could not prune ignored model file {path}: {e}",
                    verbose=verbose,
                )
                continue
            metadata_path = metadata_root / f"{rel_posix}.metadata"
            with contextlib.suppress(OSError):
                metadata_path.unlink(missing_ok=True)

        if removed:
            self._remove_empty_child_dirs(target_dir, verbose=verbose)
            log_message(
                f"Pruned {removed} ignored file(s) from {target_dir.name}.",
                always_print=True,
            )

    def _flux_sdcpp_quant_asset(
        self, model_key: str, asset_key: str, quant: str
    ) -> dict:
        quant_spec = FLUX_SDCPP_QUANT_FILES[model_key][asset_key]
        selected_quant = quant or quant_spec["default"]
        filenames = quant_spec["filenames"]
        if selected_quant not in filenames:
            options = ", ".join(filenames)
            raise ModelError(
                f"Invalid sd.cpp quant '{selected_quant}' for {model_key} "
                f"{asset_key}. Choose one of: {options}."
            )

        base_dir = self._flux_sdcpp_base_dir()
        if quant_spec.get("subdir"):
            base_dir = base_dir / quant_spec["subdir"]
        filename = filenames[selected_quant]
        asset = {
            "repo_id": quant_spec.get("quant_repos", {}).get(
                selected_quant, quant_spec["repo_id"]
            ),
            "filename": filename,
            "path": base_dir / Path(filename).name,
            "quant": selected_quant,
        }
        vision = quant_spec.get("vision")
        if vision is not None and filename.endswith(".gguf"):
            asset["vision"] = {
                "repo_id": vision["repo_id"],
                "filename": vision["filename"],
                "path": base_dir / vision["local_name"],
            }
        return asset

    def _flux_sdcpp_asset_spec(
        self,
        model_key: str,
        diffusion_quant: str = "",
        text_encoder_quant: str = "",
    ) -> dict:
        qwen_llm_models = {
            "diffusion_model": diffusion_quant,
            "llm": text_encoder_quant,
        }
        specs = {
            "flux_klein_4b": {
                "label": "Flux.2 Klein 4B",
                "quant_models": qwen_llm_models,
                "fixed_model_types": {"vae": ModelType.FLUX2_SDCPP_VAE},
                "server_args": ("--llm", "llm"),
            },
            "flux_klein_9b": {
                "label": "Flux.2 Klein 9B",
                "quant_models": qwen_llm_models,
                "fixed_model_types": {"vae": ModelType.FLUX2_SDCPP_VAE},
                "server_args": ("--llm", "llm"),
            },
            "flux_kontext": {
                "label": "Flux.1 Kontext",
                "quant_models": {
                    "diffusion_model": diffusion_quant,
                    "t5xxl": text_encoder_quant,
                },
                "fixed_model_types": {
                    "clip_l": ModelType.FLUX_KONTEXT_SDCPP_CLIP_L,
                    "vae": ModelType.FLUX_KONTEXT_SDCPP_VAE,
                },
                "server_args": ("--clip_l", "clip_l", "--t5xxl", "t5xxl"),
            },
            "flux3_klein": {
                "label": "Flux.3 Image Klein",
                "quant_models": qwen_llm_models,
                "fixed_model_types": {"vae": ModelType.FLUX2_SDCPP_VAE},
                "server_args": ("--llm", "llm"),
            },
            "fibo2_edit_turbo": {
                "label": "Fibo 2.0 Edit Turbo",
                "quant_models": qwen_llm_models,
                "fixed_model_types": {"vae": ModelType.FLUX2_SDCPP_VAE},
                "server_args": ("--llm", "llm"),
            },
            "qwen_image_2_1_turbo": {
                "label": "Qwen-Image 2.1 Turbo",
                "quant_models": qwen_llm_models,
                "fixed_model_types": {"vae": ModelType.QWEN_IMAGE_21_SDCPP_VAE},
                "server_args": ("--llm", "llm"),
                "extra_args": ("--sigmas", "qwen-image-2.1-turbo"),
            },
        }
        if model_key not in specs:
            raise ModelError(f"Unknown sd.cpp Flux model key: {model_key}")
        spec = specs[model_key]
        spec["quant_assets"] = {
            key: self._flux_sdcpp_quant_asset(model_key, key, quant)
            for key, quant in spec["quant_models"].items()
        }
        spec["extra_assets"] = {}
        vision = spec["quant_assets"].get("llm", {}).get("vision")
        if vision is not None:
            spec["extra_assets"]["llm_vision"] = vision
            spec["server_args"] = (*spec["server_args"], "--llm_vision", "llm_vision")
        return spec

    def ensure_flux_sdcpp_assets(
        self,
        model_key: str = "flux_klein_4b",
        diffusion_quant: str = "",
        text_encoder_quant: str = "",
        verbose: bool = False,
    ) -> dict:
        """Ensure sd.cpp server and Flux GGUF assets are available."""
        with self._lock:
            spec = self._flux_sdcpp_asset_spec(
                model_key,
                diffusion_quant=diffusion_quant,
                text_encoder_quant=text_encoder_quant,
            )
            quant_label = "/".join(
                asset["quant"] for asset in spec["quant_assets"].values()
            )
            server_quant_key = "-".join(
                asset["quant"] for asset in spec["quant_assets"].values()
            )
            log_message(
                f"Preparing {spec['label']} sd.cpp assets ({quant_label})...",
                verbose=verbose,
            )
            assets = {
                "executable": self.sdcpp_server_manager.ensure_server_executable(
                    verbose=verbose
                ),
                "model_key": model_key,
                "label": spec["label"],
                "server_args": spec["server_args"],
                "extra_args": spec.get("extra_args", ()),
                "server_model_key": f"{model_key}-{server_quant_key}",
            }
            for key, asset in (
                *spec["quant_assets"].items(),
                *spec["extra_assets"].items(),
            ):
                assets[key] = self._ensure_hf_file(
                    asset["repo_id"],
                    asset["filename"],
                    asset["path"],
                    token=self.flux_hf_token,
                    verbose=verbose,
                )

            for key, model_type in spec["fixed_model_types"].items():
                hf_info = self.model_hf_repos[model_type]
                assets[key] = self._ensure_hf_file(
                    hf_info["repo_id"],
                    hf_info["filename"],
                    self.model_paths[model_type],
                    token=self.flux_hf_token,
                    verbose=verbose,
                )

            return assets

    def ensure_flux_sdcpp_server(
        self,
        model_key: str = "flux_klein_4b",
        cache_mode: str = "none",
        diffusion_quant: str = "",
        text_encoder_quant: str = "",
        num_inference_steps: int = 4,
        verbose: bool = False,
    ) -> dict:
        """Start or reuse a persistent sd.cpp server for a Flux model."""
        assets = self.ensure_flux_sdcpp_assets(
            model_key,
            diffusion_quant=diffusion_quant,
            text_encoder_quant=text_encoder_quant,
            verbose=verbose,
        )
        return self.sdcpp_server_manager.ensure_flux_server(
            model_key,
            assets,
            cache_mode=cache_mode,
            num_inference_steps=num_inference_steps,
            verbose=verbose,
        )

    def shutdown_sdcpp_server(self, model_key: str, verbose: bool = False) -> None:
        with self.flux_inference_lock:
            self.sdcpp_server_manager.shutdown_server(model_key, verbose=verbose)

    def shutdown_sdcpp_servers(self, verbose: bool = False) -> None:
        with self.flux_inference_lock:
            self.sdcpp_server_manager.shutdown_servers(verbose=verbose)

    @staticmethod
    def _read_hf_download_etag(target_dir: Path, filename: str) -> str | None:
        """Read the ETag recorded by huggingface_hub in `<target_dir>/.cache/huggingface/download/`."""
        meta_path = (
            target_dir / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
        )
        if not meta_path.is_file():
            return None
        try:
            lines = meta_path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= 2:
                return lines[1].strip().strip('"') or None
        except OSError:
            pass
        return None

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _has_newer_hf_file(
        self,
        repo_id: str,
        filename: str,
        target: Path,
        token: str | None = None,
        verbose: bool = False,
    ) -> bool:
        """Return True if the remote Hugging Face file differs from the local `target`."""
        try:
            url = hf_hub_url(repo_id=repo_id, filename=filename)
            metadata = get_hf_file_metadata(url, token=token, timeout=5)
            remote_etag = (getattr(metadata, "etag", None) or "").strip().strip('"')
        except Exception as e:
            log_message(
                f"Could not check Hugging Face for updates to {target.name} ({e}); "
                "using cached local weights.",
                verbose=verbose,
            )
            return False

        if not remote_etag:
            return False

        local_etag = self._read_hf_download_etag(target.parent, filename)
        if local_etag and local_etag == remote_etag:
            return False

        # For LFS files (64-char SHA256 ETag), verify the file content itself so a
        # manually replaced local file isn't re-downloaded when .metadata is stale.
        if len(remote_etag) == 64:
            try:
                if self._sha256_file(target) == remote_etag.lower():
                    return False
            except OSError:
                return True

        return True

    def _ensure_hf_file(
        self,
        repo_id: str,
        filename: str,
        target: Path,
        token: str | None = None,
        verbose: bool = False,
        check_updates: bool = False,
    ) -> Path:
        """Download file from Hugging Face if it doesn't exist (or changed when `check_updates=True`).

        Args:
            repo_id: Hugging Face repository ID
            filename: Name of file to download
            target: Path where file should be saved
            token: Optional Hugging Face token
            verbose: Whether to print verbose logging
            check_updates: When True, compare local ETag/hash against Hugging Face and
                automatically re-download if the repo file was updated in-place.

        Returns:
            Path to the file (inside the HF cache when use_hf_cache is set)
        """
        effective_token = token or self.hf_token or os.environ.get("HF_TOKEN")
        if self.use_hf_cache:
            self._enable_hf_xet_high_performance()
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    token=effective_token,
                )
            )
        needs_update = False
        if target.exists():
            self._remove_empty_child_dirs(target.parent, verbose=verbose)
            if not check_updates or not self._has_newer_hf_file(
                repo_id, filename, target, token=effective_token, verbose=verbose
            ):
                return target
            needs_update = True
        target.parent.mkdir(parents=True, exist_ok=True)
        log_message(
            (
                f"Newer version of {target.name} available on Hugging Face ({repo_id}); "
                "downloading update..."
                if needs_update
                else f"Downloading {target.name} from Hugging Face ({repo_id})..."
            ),
            always_print=needs_update,
            verbose=verbose,
        )
        self._enable_hf_xet_high_performance()
        if effective_token:
            os.environ["HF_TOKEN"] = effective_token
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target.parent),
            token=effective_token,
            force_download=needs_update,
        )
        downloaded_path = Path(downloaded)
        if downloaded_path != target:
            try:
                downloaded_path.replace(target)
            except Exception:
                shutil.copyfile(downloaded_path, target)
                with contextlib.suppress(Exception):
                    downloaded_path.unlink()

            self._remove_empty_child_dirs(target.parent, verbose=verbose)
        log_message(f"Downloaded {target.name} successfully.", verbose=verbose)
        return target

    def _ensure_hf_repo(
        self,
        repo_id: str,
        target_dir: Path,
        token: str | None = None,
        revision: str | None = None,
        ignore_patterns: list[str] | None = None,
        verbose: bool = False,
    ) -> Path:
        """Download entire repository from Hugging Face if it doesn't exist.

        Args:
            repo_id: Hugging Face repository ID
            target_dir: Directory where repository should be saved
            token: Optional Hugging Face token
            revision: Optional git revision (branch, tag, commit hash)
            ignore_patterns: Optional glob patterns of files to skip downloading
            verbose: Whether to print verbose logging

        Returns:
            Path to the downloaded repository directory
        """
        if self.use_hf_cache:
            self._enable_hf_xet_high_performance()
            return Path(
                snapshot_download(
                    repo_id=repo_id,
                    token=token or self.hf_token or os.environ.get("HF_TOKEN"),
                    revision=revision,
                    ignore_patterns=ignore_patterns,
                )
            )
        # Check for safetensors for transformers v5+
        safetensors_file = target_dir / "model.safetensors"
        bin_file = target_dir / "pytorch_model.bin"

        is_downloaded = False
        if target_dir.exists() and (
            safetensors_file.exists() or (bin_file.exists() and revision is None)
        ):
            is_downloaded = True

        if is_downloaded:
            self._prune_ignored_repo_files(target_dir, ignore_patterns, verbose=verbose)
            return target_dir

        target_dir.mkdir(parents=True, exist_ok=True)
        log_message(
            (
                f"Downloading repository {repo_id} (revision: {revision})..."
                if revision
                else f"Downloading repository {repo_id}..."
            ),
            verbose=verbose,
        )
        self._enable_hf_xet_high_performance()
        effective_token = token or self.hf_token or os.environ.get("HF_TOKEN")
        if effective_token:
            os.environ["HF_TOKEN"] = effective_token
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                token=effective_token,
                revision=revision,
                ignore_patterns=ignore_patterns,
            )
            log_message(
                f"Downloaded repository {repo_id} successfully.", verbose=verbose
            )
        except Exception as e:
            if target_dir.exists():
                target_resolved = target_dir.resolve()
                try:
                    target_resolved.relative_to(self.models_dir)
                    with contextlib.suppress(Exception):
                        shutil.rmtree(target_dir)
                except ValueError:
                    # target_dir is not within models/, skip deletion for safety
                    log_message(
                        f"Warning: Skipping deletion of {target_dir} as it is outside models/ directory",
                        always_print=True,
                    )
            raise ModelError(f"Failed to download repository {repo_id}: {e}") from e
        return target_dir

    def is_loaded(self, model_type: ModelType) -> bool:
        """Check if a model is currently loaded."""
        with self._lock:
            return model_type in self.models and self.models[model_type] is not None

    def load_upscale(self, verbose: bool = False):
        """Load upscale model (AnimeSharpV4 RCAN)."""
        with self._lock:
            if self.is_loaded(ModelType.UPSCALE):
                return self.models[ModelType.UPSCALE]

            log_message(
                "Loading upscale model (2x-AnimeSharpV4_RCAN)...", verbose=verbose
            )
            path = self.model_paths[ModelType.UPSCALE]

            hf_info = self.model_hf_repos[ModelType.UPSCALE]
            path = self._ensure_hf_file(
                hf_info["repo_id"], hf_info["filename"], path, verbose=verbose
            )

            if path.suffix == ".safetensors":
                from safetensors import safe_open

                state_dict = {}
                with safe_open(path, framework="pt", device=str(self.device)) as f:
                    for key in f.keys():  # noqa: SIM118
                        state_dict[key] = f.get_tensor(key)
            else:
                state_dict = torch.load(
                    path, map_location=self.device, weights_only=False
                )

            model = (
                ModelLoader().load_from_state_dict(state_dict).to(self.device).eval()
            )
            self.models[ModelType.UPSCALE] = model
            log_message("Upscale model loaded.", verbose=verbose)
            return model

    def load_upscale_lite(self, verbose: bool = False):
        """Load upscale lite model (AnimeSharpV4 Fast RCAN PU)."""
        with self._lock:
            if self.is_loaded(ModelType.UPSCALE_LITE):
                return self.models[ModelType.UPSCALE_LITE]

            log_message(
                "Loading upscale lite model (2x-AnimeSharpV4_Fast_RCAN_PU)...",
                verbose=verbose,
            )
            path = self.model_paths[ModelType.UPSCALE_LITE]

            hf_info = self.model_hf_repos[ModelType.UPSCALE_LITE]
            path = self._ensure_hf_file(
                hf_info["repo_id"], hf_info["filename"], path, verbose=verbose
            )

            if path.suffix == ".safetensors":
                from safetensors import safe_open

                state_dict = {}
                with safe_open(path, framework="pt", device=str(self.device)) as f:
                    for key in f.keys():  # noqa: SIM118
                        state_dict[key] = f.get_tensor(key)
            else:
                state_dict = torch.load(
                    path, map_location=self.device, weights_only=False
                )

            model = (
                ModelLoader().load_from_state_dict(state_dict).to(self.device).eval()
            )
            self.models[ModelType.UPSCALE_LITE] = model
            log_message("Upscale lite model loaded.", verbose=verbose)
            return model

    def load_rfdetr_comic_layout(self, token: str | None = None, verbose: bool = False):
        """Load RF-DETR-Seg 2XLarge comic layout model (speech bubbles, narration, SFX, frames)."""
        with self._lock:
            if self.is_loaded(ModelType.RFDETR_COMIC_LAYOUT):
                return self.models[ModelType.RFDETR_COMIC_LAYOUT]

            log_message(
                "Loading RF-DETR-Seg 2XLarge comic layout detection model...",
                verbose=verbose,
            )
            path = self.model_paths[ModelType.RFDETR_COMIC_LAYOUT]
            hf_info = self.model_hf_repos[ModelType.RFDETR_COMIC_LAYOUT]
            path = self._ensure_hf_file(
                hf_info["repo_id"],
                hf_info["filename"],
                path,
                token=token,
                verbose=verbose,
                check_updates=True,
            )

            try:
                detector = build_rfdetr_comic_layout_predictor(path, self.device)
            except Exception as e:
                raise ModelError(
                    f"Failed to load RF-DETR comic layout model: {e}"
                ) from e

            self.models[ModelType.RFDETR_COMIC_LAYOUT] = detector
            log_message("RF-DETR comic layout model loaded.", verbose=verbose)
            return detector

    def load_rtdetr_conjoined_bubble(self, verbose: bool = False):
        """Load RT-DETR-v2 model for conjoined bubble splitting and missed-bubble fallback.

        Returns a YOLO-compatible adapter exposing ``.names`` and a callable
        predict API used by the detection pipeline.
        """
        with self._lock:
            if self.is_loaded(ModelType.RTDETR_CONJOINED_BUBBLE):
                return self.models[ModelType.RTDETR_CONJOINED_BUBBLE]

            log_message(
                "Loading RT-DETR conjoined bubble detection model...", verbose=verbose
            )
            path = self.model_paths[ModelType.RTDETR_CONJOINED_BUBBLE]
            hf_info = self.model_hf_repos[ModelType.RTDETR_CONJOINED_BUBBLE]
            path = self._ensure_hf_repo(
                hf_info["repo_id"],
                path,
                revision=hf_info.get("revision"),
                ignore_patterns=hf_info.get("ignore_patterns"),
                verbose=verbose,
            )

            try:
                # FP16 on accelerators avoids BF16 box quantization while halving VRAM; FP32 on CPU.
                rtdetr_dtype = (
                    torch.float16
                    if self.device.type in ("cuda", "mps")
                    else torch.float32
                )
                processor = RTDetrImageProcessor.from_pretrained(str(path))
                model = RTDetrV2ForObjectDetection.from_pretrained(str(path))
                model.to(device=self.device, dtype=rtdetr_dtype)
                model.eval()
                adapter = RTDetrYOLOAdapter(
                    model=model,
                    processor=processor,
                    device=self.device,
                    names=getattr(model.config, "id2label", None),
                )
            except Exception as e:
                raise ModelError(f"Failed to load RT-DETR conjoined model: {e}") from e

            self.models[ModelType.RTDETR_CONJOINED_BUBBLE] = adapter
            log_message("RT-DETR conjoined bubble model loaded.", verbose=verbose)
            return adapter

    def load_manga_ocr(self, verbose: bool = False) -> Path:
        """Ensure manga-ocr model repository is downloaded.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Path to the downloaded manga-ocr model directory
        """
        with self._lock:
            model_path = self.model_paths[ModelType.MANGA_OCR]
            hf_info = self.model_hf_repos[ModelType.MANGA_OCR]
            model_path = self._ensure_hf_repo(
                hf_info["repo_id"],
                model_path,
                revision=hf_info.get("revision"),
                ignore_patterns=hf_info.get("ignore_patterns"),
                verbose=verbose,
            )
            log_message("manga-ocr model repository ready.", verbose=verbose)
            return model_path

    def get_manga_ocr(self, verbose: bool = False):
        """Get manga-ocr instance, loading it if necessary.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            MangaOcr instance
        """
        with self._lock:
            if self.is_loaded(ModelType.MANGA_OCR):
                return self.models[ModelType.MANGA_OCR]

            log_message("Initializing manga-ocr...", verbose=verbose)

            # Fix for MeCab/Fugashi on non-Windows systems
            try:
                import os

                import unidic_lite

                os.environ["MECABRC"] = os.path.join(unidic_lite.DICDIR, "mecabrc")
            except ImportError:
                log_message(
                    "Warning: unidic_lite not found, skipping MeCab fix",
                    verbose=verbose,
                )
            except Exception as e:
                log_message(f"Warning: Failed to apply MeCab fix: {e}", verbose=verbose)

            from manga_ocr import MangaOcr
            from transformers import logging as transformers_logging

            model_path = self.load_manga_ocr(verbose=verbose)

            # Suppress loading warnings (specifically for position_ids mismatch in transformers v5)
            previous_level = transformers_logging.get_verbosity()
            transformers_logging.set_verbosity_error()
            try:
                manga_ocr_instance = MangaOcr(
                    pretrained_model_name_or_path=str(model_path),
                    force_cpu=self.device.type == "cpu",
                )
            finally:
                transformers_logging.set_verbosity(previous_level)

            self.models[ModelType.MANGA_OCR] = manga_ocr_instance
            log_message("manga-ocr initialized", verbose=verbose)
            return manga_ocr_instance

    def load_hayai_ocr(self, verbose: bool = False) -> Path:
        """Ensure Hayai OCR v2.5 Nova model repository is downloaded.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Path to the downloaded Hayai OCR v2.5 Nova model directory
        """
        with self._lock:
            model_path = self.model_paths[ModelType.HAYAI_OCR]
            hf_info = self.model_hf_repos[ModelType.HAYAI_OCR]
            model_path = self._ensure_hf_repo(
                hf_info["repo_id"],
                model_path,
                revision=hf_info.get("revision"),
                ignore_patterns=hf_info.get("ignore_patterns"),
                verbose=verbose,
            )
            log_message("Hayai OCR v2.5 Nova model repository ready.", verbose=verbose)
            return model_path

    def get_hayai_ocr(self, verbose: bool = False):
        """Get Hayai OCR v2.5 Nova (image_processor, tokenizer, model) tuple.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Tuple of (Siglip2ImageProcessor, PreTrainedTokenizerFast, HayaiModel)
        """
        with self._lock:
            if self.is_loaded(ModelType.HAYAI_OCR):
                return self.models[ModelType.HAYAI_OCR]

            log_message("Initializing Hayai OCR v2.5 Nova...", verbose=verbose)

            from transformers import (
                AutoConfig,
                AutoModel,
                PreTrainedTokenizerFast,
                Siglip2ImageProcessor,
                Siglip2VisionConfig,
            )
            from transformers import logging as transformers_logging

            model_path = self.load_hayai_ocr(verbose=verbose)
            model_path_str = str(model_path)
            token = self.hf_token or os.environ.get("HF_TOKEN")

            previous_level = None
            if not verbose:
                previous_level = transformers_logging.get_verbosity()
                transformers_logging.set_verbosity_error()
            try:
                config = AutoConfig.from_pretrained(
                    model_path_str, trust_remote_code=True, token=token
                )
                # Populate vision_config locally so HayaiModel.__init__ skips a Hub fetch
                config.vision_config = Siglip2VisionConfig()

                image_processor = Siglip2ImageProcessor()
                tokenizer = PreTrainedTokenizerFast.from_pretrained(
                    model_path_str, token=token
                )
                model = (
                    AutoModel.from_pretrained(
                        model_path_str,
                        config=config,
                        trust_remote_code=True,
                        token=token,
                    )
                    .to(self.device)
                    .eval()
                )
            finally:
                if previous_level is not None:
                    transformers_logging.set_verbosity(previous_level)

            self.models[ModelType.HAYAI_OCR] = (image_processor, tokenizer, model)
            log_message("Hayai OCR v2.5 Nova initialized.", verbose=verbose)
            return self.models[ModelType.HAYAI_OCR]

    def load_baberu_ocr(self, verbose: bool = False) -> Path:
        """Ensure Baberu OCR model repository is downloaded.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Path to the downloaded Baberu OCR model directory
        """
        with self._lock:
            model_path = self.model_paths[ModelType.BABERU_OCR]
            hf_info = self.model_hf_repos[ModelType.BABERU_OCR]
            model_path = self._ensure_hf_repo(
                hf_info["repo_id"],
                model_path,
                revision=hf_info.get("revision"),
                ignore_patterns=hf_info.get("ignore_patterns"),
                verbose=verbose,
            )
            log_message("Baberu OCR model repository ready.", verbose=verbose)
            return model_path

    def get_baberu_ocr(self, verbose: bool = False):
        """Get Baberu OCR (image_processor, tokenizer, model, content_ids) tuple.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Tuple of (BitImageProcessor, BaberuTokenizer, BaberuOCRModel, set[int])
        """
        with self._lock:
            if self.is_loaded(ModelType.BABERU_OCR):
                return self.models[ModelType.BABERU_OCR]

            log_message("Initializing Baberu OCR...", verbose=verbose)

            import importlib.util
            import sys
            import unicodedata
            from unittest.mock import patch

            from transformers import BitImageProcessor, Dinov2Config
            from transformers import logging as transformers_logging

            model_path = self.load_baberu_ocr(verbose=verbose)
            model_path_str = str(model_path)

            def _load_baberu_module(mod_name: str, file_name: str):
                spec = importlib.util.spec_from_file_location(
                    mod_name, model_path / file_name
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not load {file_name} from {model_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = module
                spec.loader.exec_module(module)
                return module

            cfg_mod = _load_baberu_module(
                "configuration_baberu", "configuration_baberu.py"
            )
            mod_mod = _load_baberu_module("modeling_baberu", "modeling_baberu.py")
            tok_mod = _load_baberu_module(
                "tokenization_baberu", "tokenization_baberu.py"
            )

            previous_level = None
            if not verbose:
                previous_level = transformers_logging.get_verbosity()
                transformers_logging.set_verbosity_error()
            try:
                config = cfg_mod.BaberuOCRConfig.from_pretrained(model_path_str)
                dtype = (
                    torch.bfloat16
                    if self.device.type == "cuda" and self.dtype == torch.bfloat16
                    else torch.float32
                )
                # Checkpoint position_embeddings have shape [1, 1370, 768] (518x518 / patch 14);
                # supply Dinov2Config locally so BaberuOCRModel.__init__ makes no Hub call
                vision_cfg = Dinov2Config(image_size=518, patch_size=14)
                with patch.object(
                    mod_mod.AutoConfig, "from_pretrained", return_value=vision_cfg
                ):
                    model = (
                        mod_mod.BaberuOCRModel.from_pretrained(
                            model_path_str,
                            config=config,
                            dtype=dtype,
                        )
                        .to(device=self.device, dtype=dtype)
                        .eval()
                    )

                tok_dir = model_path / "tokenizer"
                tokenizer = tok_mod.BaberuTokenizer.from_pretrained(
                    str(tok_dir if tok_dir.exists() else model_path)
                )
                image_processor = BitImageProcessor(
                    do_resize=True,
                    size={"height": 224, "width": 224},
                    resample=3,
                    do_center_crop=False,
                    do_rescale=True,
                    rescale_factor=1 / 255.0,
                    do_normalize=True,
                    image_mean=[0.485, 0.456, 0.406],
                    image_std=[0.229, 0.224, 0.225],
                )

                def _is_content(ch: str) -> bool:
                    if not ch or len(ch) != 1 or ch in "ーｰ〜~":
                        return False
                    return unicodedata.category(ch)[0] in "LN"

                vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
                content_ids = {
                    i
                    for i in range(vocab_size)
                    if _is_content(tokenizer.decode([i], skip_special_tokens=False))
                }
            finally:
                if previous_level is not None:
                    transformers_logging.set_verbosity(previous_level)

            self.models[ModelType.BABERU_OCR] = (
                image_processor,
                tokenizer,
                model,
                content_ids,
            )
            log_message("Baberu OCR initialized.", verbose=verbose)
            return self.models[ModelType.BABERU_OCR]

    def load_paddle_ocr_vl(self, verbose: bool = False) -> Path:
        """Ensure PaddleOCR-VL-1.6 model repository is downloaded.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Path to the downloaded PaddleOCR-VL-1.6 model directory
        """
        with self._lock:
            model_path = self.model_paths[ModelType.PADDLE_OCR_VL]
            hf_info = self.model_hf_repos[ModelType.PADDLE_OCR_VL]
            model_path = self._ensure_hf_repo(
                hf_info["repo_id"],
                model_path,
                revision=hf_info.get("revision"),
                ignore_patterns=hf_info.get("ignore_patterns"),
                verbose=verbose,
            )
            log_message("PaddleOCR-VL-1.6 model repository ready.", verbose=verbose)
            return model_path

    def get_paddle_ocr_vl(self, verbose: bool = False):
        """Get PaddleOCR-VL-1.6 (processor, model) tuple, loading if necessary.

        Args:
            verbose: Whether to print verbose logging

        Returns:
            Tuple of (AutoProcessor, AutoModelForImageTextToText)
        """
        with self._lock:
            if self.is_loaded(ModelType.PADDLE_OCR_VL):
                return self.models[ModelType.PADDLE_OCR_VL]

            log_message("Initializing PaddleOCR-VL-1.6...", verbose=verbose)

            from transformers import (
                AutoConfig,
                AutoModelForImageTextToText,
                AutoProcessor,
            )
            from transformers import logging as transformers_logging

            model_path = self.load_paddle_ocr_vl(verbose=verbose)
            model_path_str = str(model_path)
            token = self.hf_token or os.environ.get("HF_TOKEN")

            # Suppress upstream config, RoPE, and processor deprecation warnings from normal logs
            previous_level = None
            if not verbose:
                previous_level = transformers_logging.get_verbosity()
                transformers_logging.set_verbosity_error()
            try:
                config = AutoConfig.from_pretrained(model_path_str, token=token)
                config.tie_word_embeddings = False
                if hasattr(config, "text_config"):
                    config.text_config.tie_word_embeddings = False

                processor = AutoProcessor.from_pretrained(
                    model_path_str, token=token, backend="torchvision"
                )

                # Prefer flash_attention_2 on CUDA, fall back to sdpa on Windows/CPU
                dtype = self.dtype if self.device.type == "cuda" else None
                for attn_impl in ("flash_attention_2", "sdpa", "eager"):
                    try:
                        model = (
                            AutoModelForImageTextToText.from_pretrained(
                                model_path_str,
                                config=config,
                                dtype=dtype,
                                attn_implementation=attn_impl,
                                token=token,
                            )
                            .to(self.device)
                            .eval()
                        )
                        log_message(
                            f"PaddleOCR-VL-1.6 loaded with {attn_impl}", verbose=verbose
                        )
                        break
                    except (ImportError, ValueError, RuntimeError):
                        if attn_impl == "eager":
                            raise
                        log_message(
                            f"PaddleOCR-VL-1.6: {attn_impl} unavailable, trying fallback",
                            verbose=verbose,
                        )
            finally:
                if previous_level is not None:
                    transformers_logging.set_verbosity(previous_level)

            self.models[ModelType.PADDLE_OCR_VL] = (processor, model)
            log_message("PaddleOCR-VL-1.6 initialized.", verbose=verbose)
            return self.models[ModelType.PADDLE_OCR_VL]

    def load_sam2(self, verbose: bool = False):
        """Load SAM 2.1 model and processor.

        Returns:
            tuple: (processor, model) - SAM2 processor and model instances
        """
        with self._lock:
            if self.is_loaded(ModelType.SAM2):
                return self.models[ModelType.SAM2]

            log_message("Loading SAM 2.1 model...", verbose=verbose)
            hf_info = self.model_hf_repos[ModelType.SAM2]
            cache_dir = self._hf_cache_dir(self.sam_cache_dir)

            processor = Sam2Processor.from_pretrained(
                hf_info["repo_id"], cache_dir=cache_dir, token=self.hf_token
            )
            model = Sam2Model.from_pretrained(
                hf_info["repo_id"],
                torch_dtype=self.dtype,
                cache_dir=cache_dir,
                token=self.hf_token,
            ).to(self.device)
            model.eval()

            self.models[ModelType.SAM2] = (processor, model)
            log_message("SAM 2.1 model loaded.", verbose=verbose)
            return self.models[ModelType.SAM2]

    def load_sam3(self, token: str | None = None, verbose: bool = False):
        """Load SAM 3 Tracker (PVS) model and processor.

        SAM 3 requires a HuggingFace token with access to the gated facebook/sam3 repo.

        Args:
            token: HuggingFace token for gated model access
            verbose: Whether to print verbose logging

        Returns:
            tuple: (processor, model) - SAM3 Tracker processor and model instances
        """
        with self._lock:
            if self.is_loaded(ModelType.SAM3):
                return self.models[ModelType.SAM3]

            log_message("Loading SAM 3 Tracker model...", verbose=verbose)
            hf_info = self.model_hf_repos[ModelType.SAM3]
            cache_dir = self._hf_cache_dir(self.sam_cache_dir)

            effective_token = token if token is not None else self.hf_token
            processor = Sam3TrackerProcessor.from_pretrained(
                hf_info["repo_id"], cache_dir=cache_dir, token=effective_token
            )
            model = Sam3TrackerModel.from_pretrained(
                hf_info["repo_id"],
                torch_dtype=self.dtype,
                cache_dir=cache_dir,
                token=effective_token,
            ).to(self.device)
            model.eval()

            self.models[ModelType.SAM3] = (processor, model)
            log_message("SAM 3 Tracker model loaded.", verbose=verbose)
            return self.models[ModelType.SAM3]

    def set_device(self, device: torch.device):
        """Override the auto-detected device (e.g. --cpu). Call before loading models."""
        with self._lock:
            self.device = device
            self.dtype = get_best_dtype(device)

    def set_models_dir(self, models_dir: Path | str):
        """Store downloads under `models_dir` (e.g. --models). Call before loading models."""
        with self._lock:
            self._apply_models_dir(Path(models_dir))
            self.sdcpp_server_manager.install_dir = self.model_paths[
                ModelType.SDCPP_SERVER
            ]

    def set_hf_token(self, token: str, enable_fast_download: bool = True):
        """Set the global HuggingFace token for model downloads.

        Args:
            token: HuggingFace API token
            enable_fast_download: If True, enables HF_XET_HIGH_PERFORMANCE for faster downloads
        """
        with self._lock:
            self.hf_token = token if token else None
            if self.hf_token:
                os.environ["HF_TOKEN"] = self.hf_token
                if enable_fast_download:
                    self._enable_hf_xet_high_performance()
            elif "HF_TOKEN" in os.environ:
                del os.environ["HF_TOKEN"]

    def set_flux_hf_token(self, token: str):
        """Set the HuggingFace token for Flux model downloads.

        Args:
            token: HuggingFace API token
        """
        with self._lock:
            self.flux_hf_token = token if token else None
            if self.flux_hf_token:
                os.environ["HF_TOKEN"] = self.flux_hf_token
            self._enable_hf_xet_high_performance()

    def set_flux_residual_diff_threshold(self, threshold: float):
        """Set the residual diff threshold for Flux caching.

        Args:
            threshold: Residual diff threshold (0.0-1.0)
        """
        self.flux_residual_diff_threshold = max(0.0, min(1.0, threshold))

    def load_flux_models(self, verbose: bool = False):
        """Load all Flux Kontext inpainting models (transformer, text encoder, pipeline).

        Returns:
            tuple: (transformer, text_encoder, pipeline)
        """
        with self._lock:
            if self.is_loaded(ModelType.FLUX_PIPELINE):
                return (
                    self.models[ModelType.FLUX_TRANSFORMER],
                    self.models[ModelType.FLUX_TEXT_ENCODER],
                    self.models[ModelType.FLUX_PIPELINE],
                )

            log_message("Loading Flux Kontext inpainting models...", verbose=verbose)
            try:
                # Lazy imports for Nunchaku and diffusers
                from diffusers import FluxKontextPipeline
                from nunchaku.caching.diffusers_adapters import apply_cache_on_pipe
                from nunchaku.models.text_encoders.t5_encoder import (
                    NunchakuT5EncoderModel,
                )
                from nunchaku.models.transformers.transformer_flux import (
                    NunchakuFluxTransformer2dModel,
                )
                from nunchaku.utils import get_precision

                hf_info = self.model_hf_repos[ModelType.FLUX_TRANSFORMER]
                if hf_info["filename"] is None:
                    hf_info["filename"] = (
                        f"svdq-{get_precision()}_r32-flux.1-kontext-dev.safetensors"
                    )
                transformer_path = self._ensure_hf_file(
                    hf_info["repo_id"],
                    hf_info["filename"],
                    self.diffusers_cache_dir / hf_info["filename"],
                    verbose=verbose,
                )
                transformer = NunchakuFluxTransformer2dModel.from_pretrained(
                    str(transformer_path),
                    torch_dtype=self.dtype,
                    offload=True,
                    precision="int4",
                    set_attention_impl="nunchaku-fp16",
                )
                self.models[ModelType.FLUX_TRANSFORMER] = transformer

                hf_info = self.model_hf_repos[ModelType.FLUX_TEXT_ENCODER]
                text_encoder_path = self._ensure_hf_file(
                    hf_info["repo_id"],
                    hf_info["filename"],
                    self.diffusers_cache_dir / hf_info["filename"],
                    verbose=verbose,
                )
                text_encoder = NunchakuT5EncoderModel.from_pretrained(
                    str(text_encoder_path),
                    torch_dtype=self.dtype,
                )
                self.models[ModelType.FLUX_TEXT_ENCODER] = text_encoder

                pipeline_repo = self.model_hf_repos[ModelType.FLUX_PIPELINE]["repo_id"]
                effective_token = (
                    self.flux_hf_token if self.flux_hf_token else self.hf_token
                )
                pipeline_dtype = (
                    {"vae": torch.float32, "default": self.dtype}
                    if self.dtype == torch.float16
                    else self.dtype
                )
                pipeline = FluxKontextPipeline.from_pretrained(
                    pipeline_repo,
                    transformer=transformer,
                    text_encoder_2=text_encoder,
                    dtype=pipeline_dtype,
                    cache_dir=self._hf_cache_dir(self.diffusers_cache_dir),
                    token=effective_token,
                ).to(self.device)
                if self.dtype == torch.float16:
                    _wrap_fp32_vae(pipeline.vae, encode_output_dtype=self.dtype)

                apply_cache_on_pipe(
                    pipeline, residual_diff_threshold=self.flux_residual_diff_threshold
                )
                self.models[ModelType.FLUX_PIPELINE] = pipeline

                log_message("Flux Kontext models loaded successfully.", verbose=verbose)
                return transformer, text_encoder, pipeline
            except ImportError as e:
                raise ModelError(
                    "Nunchaku not installed or incompatible. Inpainting requires Nunchaku."
                ) from e
            except Exception as e:
                raise ModelError(
                    f"Failed to load Flux/Nunchaku inpainting models: {e}"
                ) from e

    def get_sdnq_prompt_embeds(self, model_type: ModelType):
        """Return cached CPU prompt embeddings for a loaded text-only SDNQ model, or None."""
        with self._lock:
            return self._sdnq_prompt_embeds.get(model_type)

    def _get_cached_sdnq_pipeline(
        self,
        model_type: ModelType,
        low_vram: bool,
        prompt: str | None = None,
        verbose: bool = False,
    ):
        """Return a cached SDNQ pipeline when its load state matches; otherwise unload it."""
        if not self.is_loaded(model_type):
            return None
        if self._sdnq_load_state.get(model_type) == (low_vram, prompt):
            return self.models[model_type]
        self.unload_model(model_type, verbose=verbose)
        return None

    @staticmethod
    def _detach_to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to("cpu")
        if isinstance(value, tuple):
            return tuple(ModelManager._detach_to_cpu(item) for item in value)
        if isinstance(value, list):
            return [ModelManager._detach_to_cpu(item) for item in value]
        return value

    def _prepare_modules_for_device(self, modules, *, low_vram: bool) -> None:
        """Place modules on the accelerator directly or via leaf-level CPU group offload."""
        if self.device.type == "cpu":
            return
        if low_vram:
            self._group_offload(*modules)
        else:
            for module in modules:
                module.to(self.device)

    def _place_sdnq_dit_and_vae(
        self, pipeline, *, low_vram: bool, verbose: bool = False
    ) -> None:
        """Place DiT and VAE on device after text encoders have been freed."""
        if self.device.type == "cpu":
            return
        if low_vram:
            log_message("Using group offload (low VRAM mode)...", verbose=verbose)
            self._group_offload(pipeline.transformer)
            pipeline.vae.to(self.device)
        else:
            pipeline.transformer.to(self.device)
            pipeline.vae.to(self.device)

    def load_flux_kontext_sdnq(
        self,
        low_vram: bool = False,
        prompt: str = FLUX_KONTEXT_DEFAULT_PROMPT,
        verbose: bool = False,
    ):
        """Load Flux.1 Kontext pipeline using SDNQ quantization (cross-platform).

        Encodes the prompt once, frees both text encoders, and loads DiT + VAE
        directly onto GPU (or via CPU group offload when `low_vram` is True).

        Args:
            low_vram: If True, force leaf-level CPU group offload (slower, lower VRAM)
            prompt: Fixed prompt to pre-encode before freeing the text encoders
            verbose: Whether to print verbose logging

        Returns:
            FluxKontextPipeline instance
        """
        model_type = ModelType.FLUX_KONTEXT_SDNQ_PIPELINE
        with self._lock:
            cached = self._get_cached_sdnq_pipeline(
                model_type, low_vram, prompt=prompt, verbose=verbose
            )
            if cached is not None:
                return cached

            log_message(
                "Loading Flux.1 Kontext SDNQ model (cross-platform)...", verbose=verbose
            )

            try:
                from diffusers import FluxKontextPipeline

                self._import_sdnq(verbose=verbose)

                hf_info = self.model_hf_repos[model_type]
                repo_id = hf_info["repo_id"]
                fp16 = self.dtype == torch.float16
                pipeline_dtype = (
                    {"vae": torch.float32, "default": self.dtype}
                    if fp16
                    else self.dtype
                )

                log_message(f"Loading SDNQ pipeline from {repo_id}...", verbose=verbose)
                pipeline = FluxKontextPipeline.from_pretrained(
                    repo_id,
                    dtype=pipeline_dtype,
                    cache_dir=self._hf_cache_dir(self.diffusers_cache_dir),
                )
                if fp16:
                    _wrap_fp32_vae(pipeline.vae, encode_output_dtype=self.dtype)

                self._apply_sdnq_options(
                    (pipeline.transformer, pipeline.text_encoder_2), verbose=verbose
                )
                self._prepare_modules_for_device(
                    (pipeline.text_encoder, pipeline.text_encoder_2),
                    low_vram=low_vram,
                )
                with torch.inference_mode():
                    prompt_embeds, pooled_prompt_embeds, *_ = pipeline.encode_prompt(
                        prompt=prompt, prompt_2=None, device=self.device
                    )
                cached_embeds = self._detach_to_cpu(
                    (prompt_embeds, pooled_prompt_embeds)
                )
                pipeline.text_encoder = None
                pipeline.text_encoder_2 = None
                pipeline.tokenizer = None
                pipeline.tokenizer_2 = None
                empty_cache(self.device)

                self._place_sdnq_dit_and_vae(
                    pipeline, low_vram=low_vram, verbose=verbose
                )

                self.models[model_type] = pipeline
                self._sdnq_load_state[model_type] = (low_vram, prompt)
                self._sdnq_prompt_embeds[model_type] = cached_embeds
                log_message(
                    "Flux.1 Kontext SDNQ model loaded successfully.",
                    verbose=verbose,
                )
                return pipeline

            except ImportError as e:
                raise ModelError(
                    "diffusers or sdnq not installed or incompatible. "
                    "Flux.1 Kontext SDNQ requires diffusers and sdnq."
                ) from e
            except Exception as e:
                raise ModelError(
                    f"Failed to load Flux.1 Kontext SDNQ model: {e}"
                ) from e

    def _resolve_sdnq_quant_model_type(
        self, model_key: str, quant: str, quant_types: dict[str, ModelType]
    ) -> tuple[str, ModelType, tuple[ModelType, ...]]:
        """Resolve an SDNQ quant key to its ModelType and sibling quant ModelTypes."""
        selected_quant = quant or flux_sdnq_quant_default(model_key)
        if selected_quant not in quant_types:
            options = ", ".join(quant_types)
            raise ModelError(
                f"Invalid SDNQ quant '{selected_quant}' for {model_key}. "
                f"Choose one of: {options}."
            )
        model_type = quant_types[selected_quant]
        other_types = tuple(t for q, t in quant_types.items() if q != selected_quant)
        return selected_quant, model_type, other_types

    def _load_flux_klein(
        self,
        model_type: ModelType,
        variant: str,
        low_vram: bool = False,
        prompt: str = FLUX_EDIT_DEFAULT_PROMPT,
        verbose: bool = False,
        other_types: tuple[ModelType, ...] = (),
        quant_label: str = "",
    ):
        """Load a Flux.2 Klein model pipeline using SDNQ quantization.

        Encodes the prompt once, frees the text encoder, and loads DiT + VAE
        directly onto GPU (or via CPU group offload when `low_vram` is True).

        Args:
            model_type: ModelType for the Klein pipeline variant/quant
            variant: "9b" or "4b" for logging
            low_vram: If True, force leaf-level CPU group offload (slower, lower VRAM)
            prompt: Fixed prompt to pre-encode before freeing the text encoder
            verbose: Whether to print verbose logging
            other_types: Sibling quant ModelTypes to unload before loading
            quant_label: Optional quant label (e.g. "8bit", "4bit") for logging

        Returns:
            The loaded Flux2KleinPipeline
        """
        label = (
            f"Flux.2 Klein {variant.upper()} ({quant_label})"
            if quant_label
            else f"Flux.2 Klein {variant.upper()}"
        )
        with self._lock:
            cached = self._get_cached_sdnq_pipeline(
                model_type, low_vram, prompt=prompt, verbose=verbose
            )
            if cached is not None:
                return cached

            self._unload_models(other_types, verbose=verbose)
            log_message(f"Loading {label} model...", verbose=verbose)

            try:
                from diffusers import Flux2KleinPipeline

                self._import_sdnq(verbose=verbose)

                hf_info = self.model_hf_repos[model_type]
                repo_id = hf_info["repo_id"]
                cache_dir = self._hf_cache_dir(self.diffusers_cache_dir)
                fp16 = self.dtype == torch.float16
                te_dtype = torch.float32 if fp16 else self.dtype

                log_message(f"Loading SDNQ pipeline from {repo_id}...", verbose=verbose)
                if hf_info.get("modular"):
                    from diffusers import ModularPipeline

                    te_required = ("text_encoder", "tokenizer")
                    dit_required = ("scheduler", "vae", "transformer")
                    dit_dtype = (
                        {"vae": torch.float32, "default": self.dtype}
                        if fp16
                        else self.dtype
                    )
                    modular = ModularPipeline.from_pretrained(
                        repo_id, cache_dir=cache_dir
                    )
                    modular.load_components(
                        names=list(te_required),
                        dtype=te_dtype,
                        cache_dir=cache_dir,
                    )
                    missing = [
                        name
                        for name in te_required
                        if getattr(modular, name, None) is None
                    ]
                    if missing:
                        raise ModelError(
                            f"Failed to load {label} components from {repo_id}: "
                            f"{', '.join(missing)}"
                        )
                    self._apply_sdnq_options(
                        (modular.text_encoder,), dtype=te_dtype, verbose=verbose
                    )
                    self._prepare_modules_for_device(
                        (modular.text_encoder,), low_vram=low_vram
                    )
                    te_pipeline = Flux2KleinPipeline(
                        scheduler=None,
                        vae=None,
                        text_encoder=modular.text_encoder,
                        tokenizer=modular.tokenizer,
                        transformer=None,
                        is_distilled=getattr(modular.config, "is_distilled", True),
                    )
                    with torch.inference_mode():
                        prompt_embeds, *_ = te_pipeline.encode_prompt(
                            prompt=prompt, device=self.device
                        )
                    if fp16:
                        prompt_embeds = prompt_embeds.to(dtype=self.dtype)
                    cached_embeds = self._detach_to_cpu(prompt_embeds)
                    del te_pipeline
                    modular.text_encoder = None
                    modular.tokenizer = None
                    empty_cache(self.device)

                    modular.load_components(
                        names=list(dit_required),
                        dtype=dit_dtype,
                        cache_dir=cache_dir,
                    )
                    missing = [
                        name
                        for name in dit_required
                        if getattr(modular, name, None) is None
                    ]
                    if missing:
                        raise ModelError(
                            f"Failed to load {label} components from {repo_id}: "
                            f"{', '.join(missing)}"
                        )
                    pipeline = Flux2KleinPipeline(
                        scheduler=modular.scheduler,
                        vae=modular.vae,
                        text_encoder=None,
                        tokenizer=None,
                        transformer=modular.transformer,
                        is_distilled=getattr(modular.config, "is_distilled", True),
                    )
                    self._apply_sdnq_options(
                        (pipeline.transformer,), dtype=self.dtype, verbose=verbose
                    )
                else:
                    pipeline_dtype = (
                        {
                            "text_encoder": torch.float32,
                            "vae": torch.float32,
                            "default": self.dtype,
                        }
                        if fp16
                        else self.dtype
                    )
                    pipeline = Flux2KleinPipeline.from_pretrained(
                        repo_id,
                        dtype=pipeline_dtype,
                        cache_dir=cache_dir,
                    )
                    self._apply_sdnq_options(
                        (pipeline.text_encoder,), dtype=te_dtype, verbose=verbose
                    )
                    self._apply_sdnq_options(
                        (pipeline.transformer,), dtype=self.dtype, verbose=verbose
                    )
                    self._prepare_modules_for_device(
                        (pipeline.text_encoder,), low_vram=low_vram
                    )
                    with torch.inference_mode():
                        prompt_embeds, *_ = pipeline.encode_prompt(
                            prompt=prompt, device=self.device
                        )
                    if fp16:
                        prompt_embeds = prompt_embeds.to(dtype=self.dtype)
                    cached_embeds = self._detach_to_cpu(prompt_embeds)
                    pipeline.text_encoder = None
                    pipeline.tokenizer = None
                    empty_cache(self.device)

                self._place_sdnq_dit_and_vae(
                    pipeline, low_vram=low_vram, verbose=verbose
                )

                self.models[model_type] = pipeline
                self._sdnq_load_state[model_type] = (low_vram, prompt)
                self._sdnq_prompt_embeds[model_type] = cached_embeds
                log_message(
                    f"{label} model loaded successfully.",
                    verbose=verbose,
                )
                return pipeline

            except ModelError:
                raise
            except ImportError as e:
                raise ModelError(
                    "diffusers or sdnq not installed or incompatible. Flux.2 Klein requires diffusers and sdnq."
                ) from e
            except Exception as e:
                raise ModelError(f"Failed to load {label} model: {e}") from e

    def load_flux_klein_9b(
        self,
        low_vram: bool = False,
        prompt: str = FLUX_EDIT_DEFAULT_PROMPT,
        verbose: bool = False,
    ):
        """Load Flux.2 Klein 9B SDNQ 4-bit pipeline.

        Args:
            low_vram: If True, force leaf-level CPU group offload (slower, lower VRAM)
            prompt: Fixed prompt to pre-encode before freeing the text encoder
            verbose: Whether to print verbose logging

        Returns:
            Flux2KleinPipeline instance
        """
        return self._load_flux_klein(
            ModelType.FLUX_KLEIN_9B_PIPELINE,
            "9b",
            low_vram=low_vram,
            prompt=prompt,
            verbose=verbose,
        )

    def load_flux_klein_4b(
        self,
        quant: str = "",
        low_vram: bool = False,
        prompt: str = FLUX_EDIT_DEFAULT_PROMPT,
        verbose: bool = False,
    ):
        """Load Flux.2 Klein 4B SDNQ pipeline (8-bit or 4-bit).

        Args:
            quant: SDNQ quant variant ("8bit" or "4bit", defaults to model default)
            low_vram: If True, force leaf-level CPU group offload (slower, lower VRAM)
            prompt: Fixed prompt to pre-encode before freeing the text encoder
            verbose: Whether to print verbose logging

        Returns:
            Flux2KleinPipeline instance
        """
        quant_types = {
            "8bit": ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE,
            "4bit": ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE,
        }
        selected_quant, model_type, other_types = self._resolve_sdnq_quant_model_type(
            "flux_klein_4b", quant, quant_types
        )
        return self._load_flux_klein(
            model_type,
            "4b",
            low_vram=low_vram,
            prompt=prompt,
            verbose=verbose,
            other_types=other_types,
            quant_label=selected_quant,
        )

    def _import_sdnq(self, verbose: bool = False) -> None:
        """Disable SDNQ Triton kernels on pre-Ampere CUDA (cc < 8.0) before importing sdnq."""
        logging.getLogger("sdnq").setLevel(
            logging.WARNING if verbose else logging.ERROR
        )
        if is_pre_ampere_cuda(self.device):
            os.environ.setdefault("SDNQ_USE_TRITON_MM", "0")
            os.environ.setdefault("SDNQ_USE_TORCH_COMPILE", "0")
        from sdnq import SDNQConfig  # noqa: F401 - registers into diffusers

    def _apply_sdnq_options(
        self, models, *, dtype: torch.dtype | None = None, verbose: bool = False
    ) -> None:
        """Apply SDNQ runtime dtype and enable INT8 MatMul on Ampere+ GPUs with Triton."""
        from sdnq.common import use_torch_compile as triton_is_available
        from sdnq.loader import apply_sdnq_options_to_model

        target_dtype = self.dtype if dtype is None else dtype
        has_gpu = (self.device.type == "cuda" and torch.cuda.is_available()) or (
            self.device.type == "xpu"
            and hasattr(torch, "xpu")
            and torch.xpu.is_available()
        )
        use_quantized_matmul = (
            triton_is_available and has_gpu and not is_pre_ampere_cuda(self.device)
        )
        if use_quantized_matmul:
            log_message("Applying SDNQ INT8 MatMul optimization...", verbose=verbose)
        for model in models:
            apply_sdnq_options_to_model(
                model, dtype=target_dtype, use_quantized_matmul=use_quantized_matmul
            )

    def _group_offload(self, *modules) -> None:
        """Leaf-level group offload, the lowest-VRAM diffusers option (streamed on CUDA)."""
        from diffusers.hooks import apply_group_offloading

        for module in modules:
            apply_group_offloading(
                module,
                onload_device=self.device,
                offload_device=torch.device("cpu"),
                offload_type="leaf_level",
                use_stream=self.device.type == "cuda",
            )

    def load_flux3_klein_sdnq(
        self,
        quant: str = "",
        low_vram: bool = False,
        prompt: str = FLUX_EDIT_DEFAULT_PROMPT,
        verbose: bool = False,
    ):
        """Load the Flux.3 Image Klein SDNQ modular pipeline (8-bit or 4-bit).

        Encodes the prompt once in the popped text_encoder block, frees the text
        encoder before loading DiT + VAE, and places DiT + VAE on GPU (or via CPU
        group offload when `low_vram` is True).

        Args:
            quant: SDNQ quant variant ("8bit" or "4bit", defaults to model default)
            low_vram: If True, force leaf-level CPU group offload (slower, lower VRAM)
            prompt: Fixed prompt to pre-encode before freeing the text encoder
            verbose: Whether to print verbose logging

        Returns:
            Flux3DistilledModularPipeline instance
        """
        quant_types = {
            "8bit": ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE,
            "4bit": ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE,
        }
        selected_quant, model_type, other_types = self._resolve_sdnq_quant_model_type(
            "flux3_klein", quant, quant_types
        )

        with self._lock:
            cached = self._get_cached_sdnq_pipeline(
                model_type, low_vram, prompt=prompt, verbose=verbose
            )
            if cached is not None:
                return cached

            self._unload_models(other_types, verbose=verbose)
            log_message(
                f"Loading Flux.3 Image Klein SDNQ ({selected_quant}) model...",
                verbose=verbose,
            )
            try:
                from diffusers import ModularPipeline

                self._import_sdnq(verbose=verbose)

                flux3_dtype = (
                    torch.float32 if self.dtype == torch.float16 else self.dtype
                )
                if self.dtype == torch.float16:
                    log_message(
                        "Forcing float32 for Flux.3 Image Klein on FP16 device to avoid activation overflow...",
                        verbose=verbose,
                    )

                repo_id = self.model_hf_repos[model_type]["repo_id"]
                cache_dir = self._hf_cache_dir(self.diffusers_cache_dir)
                log_message(f"Loading SDNQ pipeline from {repo_id}...", verbose=verbose)
                source = ModularPipeline.from_pretrained(repo_id, cache_dir=cache_dir)
                blocks = source.blocks
                # The app sends its own prompt, so BFL's 9B prompt upsampler is never loaded
                blocks.sub_blocks.pop("prompt_upsampler")
                te_block = blocks.sub_blocks.pop("text_encoder")
                _add_cancel_check_to_denoise_loops(blocks)

                # blocks.init_pipeline() accepts no cache_dir; instantiate directly so index fetches stay in cache_dir
                pipeline_cls = type(source)
                te_pipeline = pipeline_cls(
                    blocks=te_block,
                    pretrained_model_name_or_path=repo_id,
                    cache_dir=cache_dir,
                )
                te_pipeline.load_components(dtype=flux3_dtype, cache_dir=cache_dir)
                # Flux.3 encodes text only (the reference goes through the VAE), so
                # Qwen3-VL's vision tower would just hold memory and, under group
                # offload, trigger diffusers' "layers were not executed" warning
                del te_pipeline.text_encoder.model.visual
                self._apply_sdnq_options(
                    (te_pipeline.text_encoder,), dtype=flux3_dtype, verbose=verbose
                )
                self._prepare_modules_for_device(
                    (te_pipeline.text_encoder,), low_vram=low_vram
                )
                with torch.inference_mode():
                    prompt_embeds = te_pipeline(prompt=prompt, output="prompt_embeds")
                cached_embeds = self._detach_to_cpu(prompt_embeds)
                del te_pipeline
                empty_cache(self.device)

                pipeline = pipeline_cls(
                    blocks=blocks,
                    pretrained_model_name_or_path=repo_id,
                    cache_dir=cache_dir,
                )
                pipeline.load_components(dtype=flux3_dtype, cache_dir=cache_dir)
                self._apply_sdnq_options(
                    (pipeline.transformer,), dtype=flux3_dtype, verbose=verbose
                )
                self._place_sdnq_dit_and_vae(
                    pipeline, low_vram=low_vram, verbose=verbose
                )

                self.models[model_type] = pipeline
                self._sdnq_load_state[model_type] = (low_vram, prompt)
                self._sdnq_prompt_embeds[model_type] = cached_embeds
                log_message(
                    f"Flux.3 Image Klein SDNQ ({selected_quant}) model loaded successfully.",
                    verbose=verbose,
                )
                return pipeline

            except ImportError as e:
                raise ModelError(
                    "diffusers or sdnq not installed or incompatible. "
                    "Flux.3 Image Klein requires diffusers>=0.42.0 and sdnq>=0.2.8."
                ) from e
            except Exception as e:
                raise ModelError(
                    f"Failed to load Flux.3 Image Klein SDNQ ({selected_quant}) model: {e}"
                ) from e

    def load_fibo2_sdnq(
        self,
        quant: str = "",
        low_vram: bool = False,
        verbose: bool = False,
    ):
        """Load the Fibo 2.0 Edit Turbo SDNQ pipeline (8-bit or 4-bit).

        Args:
            quant: SDNQ quant variant ("8bit" or "4bit", defaults to model default)
            low_vram: If True, use leaf-level group offload (slower but lower VRAM)
            verbose: Whether to print verbose logging

        Returns:
            BriaFibo2Pipeline instance
        """
        quant_types = {
            "8bit": ModelType.FIBO2_SDNQ_8BIT_PIPELINE,
            "4bit": ModelType.FIBO2_SDNQ_4BIT_PIPELINE,
        }
        selected_quant, model_type, other_types = self._resolve_sdnq_quant_model_type(
            "fibo2_edit_turbo", quant, quant_types
        )

        with self._lock:
            cached = self._get_cached_sdnq_pipeline(
                model_type, low_vram, verbose=verbose
            )
            if cached is not None:
                return cached

            self._unload_models(other_types, verbose=verbose)
            log_message(
                f"Loading Fibo 2.0 Edit Turbo SDNQ ({selected_quant}) model...",
                verbose=verbose,
            )
            try:
                from diffusers import BriaFibo2Pipeline

                self._import_sdnq(verbose=verbose)

                repo_id = self.model_hf_repos[model_type]["repo_id"]
                fp16 = self.dtype == torch.float16
                te_dtype = torch.float32 if fp16 else self.dtype
                pipeline_dtype = (
                    {
                        "text_encoder": torch.float32,
                        "vae": torch.float32,
                        "default": self.dtype,
                    }
                    if fp16
                    else self.dtype
                )
                log_message(f"Loading SDNQ pipeline from {repo_id}...", verbose=verbose)
                pipeline = BriaFibo2Pipeline.from_pretrained(
                    repo_id,
                    dtype=pipeline_dtype,
                    cache_dir=self._hf_cache_dir(self.diffusers_cache_dir),
                )
                if fp16:
                    _wrap_encode_prompt_dtype(pipeline, self.dtype)
                self._apply_sdnq_options(
                    (pipeline.text_encoder,), dtype=te_dtype, verbose=verbose
                )
                self._apply_sdnq_options(
                    (pipeline.transformer,), dtype=self.dtype, verbose=verbose
                )

                if self.device.type != "cpu":
                    if low_vram:
                        log_message(
                            "Using group offload (low VRAM mode)...", verbose=verbose
                        )
                        self._group_offload(pipeline.transformer, pipeline.text_encoder)
                        pipeline.vae.to(self.device)
                    else:
                        pipeline.enable_model_cpu_offload()

                self.models[model_type] = pipeline
                self._sdnq_load_state[model_type] = (low_vram, None)
                log_message(
                    f"Fibo 2.0 Edit Turbo SDNQ ({selected_quant}) model loaded successfully.",
                    verbose=verbose,
                )
                return pipeline

            except ImportError as e:
                raise ModelError(
                    "diffusers or sdnq not installed or incompatible. "
                    "Fibo 2.0 Edit Turbo SDNQ requires diffusers>=0.42.0 and sdnq>=0.2.8."
                ) from e
            except Exception as e:
                raise ModelError(
                    f"Failed to load Fibo 2.0 Edit Turbo SDNQ ({selected_quant}) model: {e}"
                ) from e

    def load_qwen_image_21_sdnq(
        self,
        quant: str = "",
        low_vram: bool = False,
        verbose: bool = False,
    ):
        """Load the Qwen-Image 2.1 Turbo SDNQ pipeline (8-bit or 4-bit).

        Args:
            quant: SDNQ quant variant ("8bit" or "4bit", defaults to model default)
            low_vram: If True, use leaf-level group offload and VAE tiling
            verbose: Whether to print verbose logging

        Returns:
            QwenImage21Pipeline instance
        """
        quant_types = {
            "8bit": ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE,
            "4bit": ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE,
        }
        selected_quant, model_type, other_types = self._resolve_sdnq_quant_model_type(
            "qwen_image_2_1_turbo", quant, quant_types
        )

        with self._lock:
            cached = self._get_cached_sdnq_pipeline(
                model_type, low_vram, verbose=verbose
            )
            if cached is not None:
                return cached

            self._unload_models(other_types, verbose=verbose)
            log_message(
                f"Loading Qwen-Image 2.1 Turbo SDNQ ({selected_quant}) model...",
                verbose=verbose,
            )
            try:
                from diffusers import QwenImage21Pipeline

                self._import_sdnq(verbose=verbose)

                hf_info = self.model_hf_repos[model_type]
                repo_id = hf_info["repo_id"]
                cache_dir = self._hf_cache_dir(self.diffusers_cache_dir)
                fp16 = self.dtype == torch.float16
                te_dtype = torch.float32 if fp16 else self.dtype
                pipeline_dtype = (
                    {"text_encoder": torch.float32, "default": self.dtype}
                    if fp16
                    else self.dtype
                )
                load_kwargs = {}
                vae_repo_id = hf_info.get("vae_repo_id")
                if vae_repo_id:
                    from diffusers import AutoencoderKLQwenImage21

                    log_message(
                        f"Loading Qwen-Image 2.1 texture-fix VAE from {vae_repo_id}...",
                        verbose=verbose,
                    )
                    load_kwargs["vae"] = AutoencoderKLQwenImage21.from_pretrained(
                        vae_repo_id,
                        dtype=self.dtype,
                        cache_dir=cache_dir,
                    )
                log_message(f"Loading SDNQ pipeline from {repo_id}...", verbose=verbose)
                pipeline = QwenImage21Pipeline.from_pretrained(
                    repo_id,
                    dtype=pipeline_dtype,
                    cache_dir=cache_dir,
                    **load_kwargs,
                )
                if fp16:
                    _wrap_encode_prompt_dtype(pipeline, self.dtype)
                self._apply_sdnq_options(
                    (pipeline.text_encoder,), dtype=te_dtype, verbose=verbose
                )
                self._apply_sdnq_options(
                    (pipeline.transformer,), dtype=self.dtype, verbose=verbose
                )

                if self.device.type != "cpu":
                    if low_vram:
                        log_message(
                            "Using group offload (low VRAM mode)...", verbose=verbose
                        )
                        self._group_offload(pipeline.transformer, pipeline.text_encoder)
                        pipeline.vae.to(self.device)
                        # An untiled ~1MP decode alone peaks above 8 GB
                        pipeline.vae.enable_tiling(
                            tile_sample_min_height=512, tile_sample_min_width=512
                        )
                    else:
                        pipeline.enable_model_cpu_offload()

                self.models[model_type] = pipeline
                self._sdnq_load_state[model_type] = (low_vram, None)
                log_message(
                    f"Qwen-Image 2.1 Turbo SDNQ ({selected_quant}) model loaded successfully.",
                    verbose=verbose,
                )
                return pipeline

            except ImportError as e:
                raise ModelError(
                    "diffusers or sdnq not installed or incompatible. "
                    "Qwen-Image 2.1 Turbo requires diffusers>=0.41.0 and sdnq."
                ) from e
            except Exception as e:
                raise ModelError(
                    f"Failed to load Qwen-Image 2.1 Turbo SDNQ ({selected_quant}) model: {e}"
                ) from e

    def load_lama_manga(self, verbose: bool = False):
        """Load the manga-finetuned Big-LaMa inpainting model through spandrel."""
        with self._lock:
            if self.is_loaded(ModelType.LAMA_MANGA):
                return self.models[ModelType.LAMA_MANGA]

            log_message("Loading LaMa manga inpainting model...", verbose=verbose)
            from safetensors.torch import load_file

            hf_info = self.model_hf_repos[ModelType.LAMA_MANGA]
            path = self._ensure_hf_file(
                hf_info["repo_id"],
                hf_info["filename"],
                self.model_paths[ModelType.LAMA_MANGA],
                verbose=verbose,
            )
            # The checkpoint dropped the "generator." prefix that spandrel detects LaMa by
            state_dict = {
                f"generator.{key}": tensor
                for key, tensor in load_file(str(path)).items()
            }
            model = (
                ModelLoader()
                .load_from_state_dict(state_dict)
                .to(self.device)
                .float()
                .eval()
            )
            self.models[ModelType.LAMA_MANGA] = model
            log_message("LaMa manga inpainting model loaded.", verbose=verbose)
            return model

    def load_text_sam(self, verbose: bool = False):
        """Load Koharu's manga-tuned SAM-TS-L, which segments text pixels on a page."""
        with self._lock:
            if self.is_loaded(ModelType.TEXT_SAM):
                # A no-op unless park_text_sam moved it to RAM
                self._text_sam_parked = False
                return self.models[ModelType.TEXT_SAM].to(self.device)

            log_message("Loading SAM-TS-L text segmentation model...", verbose=verbose)
            from safetensors.torch import load_file

            from core.ml.hi_sam import build_text_sam_ts_l, to_inference_device

            hf_info = self.model_hf_repos[ModelType.TEXT_SAM]
            path = self._ensure_hf_file(
                hf_info["repo_id"],
                hf_info["filename"],
                self.model_paths[ModelType.TEXT_SAM],
                verbose=verbose,
            )
            model = build_text_sam_ts_l()
            model.load_state_dict(load_file(str(path)), strict=True)
            model = to_inference_device(model, self.device).eval()
            self.models[ModelType.TEXT_SAM] = model
            self._text_sam_parked = False
            log_message("SAM-TS-L text segmentation model loaded.", verbose=verbose)
            return model

    def unload_model(
        self, model_type: ModelType, force_gc: bool = True, verbose: bool = False
    ):
        """Unload a specific model and free memory.

        Args:
            model_type: Type of model to unload
            force_gc: Whether to force garbage collection
            verbose: Whether to print verbose logging
        """
        with self._lock:
            if not self.is_loaded(model_type):
                return

            log_message(f"Unloading {model_type.value}...", verbose=verbose)
            del self.models[model_type]
            self.models[model_type] = None
            self._sdnq_load_state.pop(model_type, None)
            self._sdnq_prompt_embeds.pop(model_type, None)
            if model_type == ModelType.TEXT_SAM:
                self._text_sam_parked = False

            if force_gc:
                empty_cache(self.device)

    def _unload_models(self, model_types, verbose: bool = False) -> bool:
        """Unload each loaded model in `model_types`; True if any was loaded."""
        loaded = [
            model_type for model_type in model_types if self.is_loaded(model_type)
        ]
        for model_type in loaded:
            self.unload_model(model_type, force_gc=False, verbose=verbose)
        if loaded:
            empty_cache(self.device)
        return bool(loaded)

    def unload_upscale_models(self, verbose: bool = False):
        """Unload upscale models (both regular and lite)."""
        self._unload_models((ModelType.UPSCALE, ModelType.UPSCALE_LITE), verbose)
        log_message("Upscale models unloaded.", verbose=verbose)

    def unload_ocr_models(self, verbose: bool = False):
        """Unload OCR and layout detection models (RF-DETR, RT-DETR, SAM2/SAM3, local OCR)."""
        ocr_models = (
            ModelType.RFDETR_COMIC_LAYOUT,
            ModelType.RTDETR_CONJOINED_BUBBLE,
            ModelType.SAM2,
            ModelType.SAM3,
            ModelType.MANGA_OCR,
            ModelType.HAYAI_OCR,
            ModelType.BABERU_OCR,
            ModelType.PADDLE_OCR_VL,
        )
        if self._unload_models(ocr_models, verbose):
            log_message("OCR models unloaded.", verbose=verbose)

    def unload_flux_kontext_models(self, verbose: bool = False):
        """Unload all Flux.1 Kontext models."""
        unloaded = self._unload_models(
            (
                ModelType.FLUX_TRANSFORMER,
                ModelType.FLUX_TEXT_ENCODER,
                ModelType.FLUX_PIPELINE,
            ),
            verbose,
        )
        self.shutdown_sdcpp_server("flux_kontext", verbose=verbose)
        if unloaded:
            log_message("Flux.1 Kontext models unloaded.", verbose=verbose)

    def unload_flux_kontext_sdnq_models(self, verbose: bool = False):
        """Unload Flux.1 Kontext SDNQ model."""
        if self._unload_models((ModelType.FLUX_KONTEXT_SDNQ_PIPELINE,), verbose):
            log_message("Flux.1 Kontext SDNQ model unloaded.", verbose=verbose)

    def unload_flux_klein_models(self, verbose: bool = False):
        """Unload all Flux.2 Klein models."""
        unloaded = self._unload_models(
            (
                ModelType.FLUX_KLEIN_9B_PIPELINE,
                ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE,
                ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE,
            ),
            verbose,
        )
        self.shutdown_sdcpp_server("flux_klein_9b", verbose=verbose)
        self.shutdown_sdcpp_server("flux_klein_4b", verbose=verbose)
        if unloaded:
            log_message("Flux.2 Klein models unloaded.", verbose=verbose)

    def unload_flux3_klein_models(self, verbose: bool = False):
        """Unload Flux.3 Image Klein (SDNQ pipelines and sd.cpp server)."""
        unloaded = self._unload_models(
            (
                ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE,
                ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE,
            ),
            verbose,
        )
        self.shutdown_sdcpp_server("flux3_klein", verbose=verbose)
        if unloaded:
            log_message("Flux.3 Image Klein model unloaded.", verbose=verbose)

    def unload_fibo2_models(self, verbose: bool = False):
        """Unload Fibo 2.0 Edit Turbo (SDNQ pipelines and sd.cpp server)."""
        unloaded = self._unload_models(
            (
                ModelType.FIBO2_SDNQ_8BIT_PIPELINE,
                ModelType.FIBO2_SDNQ_4BIT_PIPELINE,
            ),
            verbose,
        )
        self.shutdown_sdcpp_server("fibo2_edit_turbo", verbose=verbose)
        if unloaded:
            log_message("Fibo 2.0 Edit Turbo model unloaded.", verbose=verbose)

    def unload_qwen_image_21_models(self, verbose: bool = False):
        """Unload Qwen-Image 2.1 Turbo (SDNQ pipelines and sd.cpp server)."""
        unloaded = self._unload_models(
            (
                ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE,
                ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE,
            ),
            verbose,
        )
        self.shutdown_sdcpp_server("qwen_image_2_1_turbo", verbose=verbose)
        if unloaded:
            log_message("Qwen-Image 2.1 Turbo model unloaded.", verbose=verbose)

    def unload_lama_manga(self, verbose: bool = False):
        """Unload the LaMa manga inpainting model and the text segmenter it uses."""
        if self._unload_models((ModelType.LAMA_MANGA, ModelType.TEXT_SAM), verbose):
            log_message("LaMa manga inpainting model unloaded.", verbose=verbose)

    def park_text_sam(self, verbose: bool = False):
        """Free the SAM-TS-L text model's VRAM for a diffusion inpainter, keeping it in
        RAM (~0.7 GB) for the next page; a no-op once parked.

        Moving it back takes ~0.15 s on CUDA, against ~2.2 s to reload it from disk. On
        the CPU it is unloaded instead, since there it would stay in fp32 (~1.4 GB) while
        the diffusion inpainter needs the RAM.
        """
        if self.device.type == "cpu":
            if self._unload_models((ModelType.TEXT_SAM,), verbose):
                log_message(
                    "SAM-TS-L text segmentation model unloaded.", verbose=verbose
                )
            return
        with self._lock:
            if not self.is_loaded(ModelType.TEXT_SAM) or self._text_sam_parked:
                return
            self.models[ModelType.TEXT_SAM].to("cpu")
            self._text_sam_parked = True
            empty_cache(self.device)
        log_message("SAM-TS-L text segmentation model moved to RAM.", verbose=verbose)

    def unload_all(self, verbose: bool = False):
        """Unload all models and free all GPU memory."""
        log_message("Unloading all models...", verbose=verbose)
        self.shutdown_sdcpp_servers(verbose=verbose)
        with self._lock:
            for model_type in list(self.models.keys()):
                if self.is_loaded(model_type):
                    del self.models[model_type]
                    self.models[model_type] = None
            self._sdnq_load_state.clear()
            self._sdnq_prompt_embeds.clear()
            self._text_sam_parked = False

            empty_cache(self.device)
            log_message("All models unloaded.", verbose=verbose)

    def get_memory_stats(self):
        """Get current GPU memory usage statistics."""
        return get_device_info(self.device)

    def print_memory_stats(self):
        """Print current GPU memory usage."""
        stats = self.get_memory_stats()
        if stats["memory"] == "N/A":
            log_message(f"Device: {stats['device']}", always_print=True)
        else:
            log_message(
                f"GPU Memory - Allocated: {stats['allocated_gb']} GB, "
                f"Reserved: {stats['reserved_gb']} GB",
                always_print=True,
            )

    def clear_cache(self):
        """Release unused GPU memory from PyTorch's CUDA cache."""
        empty_cache(self.device)


_model_manager = None


def get_model_manager() -> ModelManager:
    """Get the global model manager instance."""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
