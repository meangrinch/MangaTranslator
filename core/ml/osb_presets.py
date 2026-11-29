"""Load presets for the OSB SDNQ inpainters (Flux.2 Klein 4B/9B, Flux.3 Image Klein).

NVIDIA GPUs are split into two classes: "t4" (Turing and older: no BF16, FP16
only) and "a10" (Ampere and newer: BF16). Each load is planned GPU-first:

- The text encoder always loads alone on the GPU, encodes the fixed prompt and
  is freed before the transformer loads, so peak VRAM is the larger of the two
  instead of their sum.
- Every component loads straight into VRAM (no full copy in system RAM).
- The best repo that fits in VRAM wins (8-bit before 4-bit).
- Weights only go to system RAM (CPU offload; compute stays on the GPU) when
  the user turns Low VRAM Mode "on", or in "auto" when the weights alone do not
  fit in VRAM or an out-of-memory error is left after every GPU-resident
  fallback. Each such case is logged as a warning. Mode "off" never offloads.

Other hardware (AMD, Intel ARC, Apple, CPU) keeps the legacy load.
"""

import torch

from utils.exceptions import CancellationError

FP16 = torch.float16
BF16 = torch.bfloat16
FP32 = torch.float32
FP16_MAX = 65504.0

LOW_VRAM_MODES = ("auto", "on", "off")
OFFLOAD_ORDER = ("none", "model", "lowest")
OFFLOAD_LABELS = {
    "none": "fully on GPU",
    "model": "model CPU offload",
    "lowest": "CPU offload, lowest VRAM",
}

# Highest bit width first. Sizes are the on-disk weights in GB, which is also
# their VRAM footprint in the half-precision preset.
REPOS = {
    "flux_klein_4b": (
        {
            "repo_id": "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256",
            "bits": 8,
            "dit": 4.08,
            "te": 4.42,
            "vae": 0.17,
        },
        {
            "repo_id": "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic",
            "bits": 4,
            "dit": 2.47,
            "te": 2.82,
            "vae": 0.17,
        },
    ),
    "flux_klein_9b": (
        {
            "repo_id": "Disty0/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32",
            "bits": 4,
            "dit": 5.68,
            "te": 6.74,
            "vae": 0.17,
        },
    ),
    "flux3_klein": (
        {
            "repo_id": "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit",
            "bits": 8,
            "dit": 5.64,
            "te": 4.84,
            "vae": 0.34,
        },
        {
            "repo_id": "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit",
            "bits": 4,
            "dit": 3.24,
            "te": 3.06,
            "vae": 0.34,
        },
    ),
}

# Per-component dtypes. The VAE stays FP32 everywhere (FP16/BF16 decodes band and
# can overflow). Flux.2 clips its FP16 activations to the FP16 range, so FP16
# works on T4; Flux.3 has no clip and its activations reach ~1e7 (measured), so
# T4 runs it in FP32. T4 also keeps the Qwen3 text encoder in FP32: it runs once
# per load and Qwen3 overflows in FP16.
DTYPES = {
    ("t4", "flux2"): {"default": FP16, "text_encoder": FP32, "vae": FP32},
    ("t4", "flux3"): {"default": FP32},
    ("a10", "flux2"): {"default": BF16, "vae": FP32},
    ("a10", "flux3"): {"default": BF16, "vae": FP32},
}

_FP32_GROWTH = {"dit": 1.15, "te": 1.4, "vae": 2.0}
# Activations, VAE encode/decode and the CUDA context for a ~1MP crop (measured
# ~3.6 GB/MP for both families in BF16 on real weights)
_HEADROOM_GB = {"half": 3.5, "fp32": 6.0}
_VRAM_BUDGET = 0.9
_RAM_MARGIN_GB = 2.0
_TE_GPU_MARGIN_GB = 1.0


def model_family(model_key: str) -> str:
    return "flux3" if model_key.startswith("flux3") else "flux2"


def low_vram_mode(value) -> str:
    """Normalize Low VRAM Mode: None means "auto", booleans mean "on"/"off"."""
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value).strip().lower()
    if mode not in LOW_VRAM_MODES:
        raise ValueError(
            f"Invalid Low VRAM mode {value!r}; expected one of "
            f"{', '.join(LOW_VRAM_MODES)}."
        )
    return mode


def _component_gb(repo: dict, dtypes: dict) -> tuple[float, float, float]:
    """(transformer, text encoder, VAE) GB on the GPU with these dtypes."""

    def size(key, name):
        dtype = dtypes.get(name, dtypes["default"])
        return repo[key] * (_FP32_GROWTH[key] if dtype == FP32 else 1.0)

    return size("dit", "transformer"), size("te", "text_encoder"), size("vae", "vae")


def _later_offload(a: str, b: str) -> str:
    return max(a, b, key=OFFLOAD_ORDER.index)


def plan_osb_load(
    model_key: str,
    profile: dict | None,
    low_vram,
    overrides: dict | None = None,
    *,
    quant_matmul_ok: bool,
    generic_dtype,
) -> dict:
    """Pick repo, dtypes, placement and SDNQ options for one OSB load.

    Args:
        model_key: "flux_klein_4b", "flux_klein_9b" or "flux3_klein"
        profile: core.device.gpu_profile() result, None off NVIDIA
        low_vram: Low VRAM Mode ("auto"/"on"/"off" or a legacy bool)
        overrides: fallback state from next_osb_fallback()
        quant_matmul_ok: Triton is available for SDNQ's INT8 MatMul
        generic_dtype: the manager's dtype, used off NVIDIA

    Returns:
        dict with model_key, repo_id, bits, dtypes, offload ("none", "model" or
        "lowest"), te_offload, split_text_encoder, vae_tiling, sdnq, gpu_class
        and warnings (strings to log).
    """
    overrides = overrides or {}
    mode = low_vram_mode(low_vram)
    max_bits = overrides.get("max_bits", 8)
    candidates = [r for r in REPOS[model_key] if r["bits"] <= max_bits] or [
        REPOS[model_key][-1]
    ]
    quant_matmul = quant_matmul_ok and not overrides.get("no_compile")
    plan = {
        "model_key": model_key,
        "vae_tiling": bool(overrides.get("vae_tiling")),
        "warnings": [],
    }

    if profile is None:
        repo = candidates[-1]
        offload = "model" if mode == "off" else "lowest"
        return plan | {
            "repo_id": repo["repo_id"],
            "bits": repo["bits"],
            "dtypes": {
                "default": FP32 if overrides.get("force_fp32") else generic_dtype
            },
            "offload": _later_offload(offload, overrides.get("offload", "none")),
            "te_offload": False,
            "split_text_encoder": False,
            "sdnq": {"dequantize_fp32": None, "use_quantized_matmul": quant_matmul},
            "gpu_class": None,
        }

    gpu_class = profile["cls"]
    if overrides.get("force_fp32"):
        dtypes = {"default": FP32}
    else:
        dtypes = dict(DTYPES[(gpu_class, model_family(model_key))])
    headroom = _HEADROOM_GB["fp32" if dtypes["default"] == FP32 else "half"]
    budget = profile["free_vram_gb"] * _VRAM_BUDGET

    def fits(repo, margin=headroom):
        dit, _, vae = _component_gb(repo, dtypes)
        return dit + vae + margin <= budget

    if mode == "on":
        repo, offload = candidates[-1], "lowest"
    else:
        repo = next((r for r in candidates if fits(r)), None)
        offload = "none"
        if repo is None:
            repo = candidates[-1]
            free = f"{profile['free_vram_gb']:.1f} GB of free VRAM"
            # Weights that fit stay on the GPU even without full activation
            # headroom: an out-of-memory error walks the GPU-resident fallbacks
            # (VAE tiling) before anything is offloaded
            if mode == "auto" and not fits(repo, _TE_GPU_MARGIN_GB):
                offload = "lowest"
                plan["warnings"].append(
                    f"{model_key} does not fit in {free}; offloading its weights "
                    "to system RAM (slower)"
                )
            elif mode == "auto":
                plan["warnings"].append(
                    f"{model_key} barely fits in {free}; keeping it on the GPU and "
                    "offloading only if it runs out of memory"
                )
            else:
                plan["warnings"].append(
                    f"{model_key} may not fit in {free} and Low VRAM Mode is Off; "
                    "set it to Auto or On if it runs out of memory"
                )
    if mode != "off" and overrides.get("offload"):
        offload = _later_offload(offload, overrides["offload"])

    dit_gb, te_gb, _ = _component_gb(repo, dtypes)
    te_fits = te_gb + _TE_GPU_MARGIN_GB <= budget
    te_offload = mode == "on" or (mode == "auto" and not te_fits)
    if not te_fits:
        plan["warnings"].append(
            f"the {model_key} text encoder ({te_gb:.1f} GB) does not fit in free VRAM"
            + ("; offloading it to system RAM" if te_offload else "")
        )

    ram_needed = max(
        dit_gb if offload == "lowest" else 0.0, te_gb if te_offload else 0.0
    )
    free_ram = profile.get("free_ram_gb")
    if ram_needed and free_ram is not None and free_ram < ram_needed + _RAM_MARGIN_GB:
        plan["warnings"].append(
            f"offloading needs ~{ram_needed + _RAM_MARGIN_GB:.1f} GB of system RAM "
            f"but only {free_ram:.1f} GB is free; loading may run out of RAM"
        )

    return plan | {
        "repo_id": repo["repo_id"],
        "bits": repo["bits"],
        "dtypes": dtypes,
        "offload": offload,
        "te_offload": te_offload,
        "split_text_encoder": True,
        "sdnq": {
            "dequantize_fp32": True,
            # INT8 MatMul needs Ampere+ tensor cores; T4 falls back to dequantize
            "use_quantized_matmul": quant_matmul and gpu_class == "a10",
        },
        "gpu_class": gpu_class,
    }


def describe_plan(plan: dict) -> str:
    """One-line summary of a plan for the log."""
    names = {FP16: "FP16", BF16: "BF16", FP32: "FP32"}
    dtypes = plan["dtypes"]
    default = dtypes["default"]
    parts = [names.get(default, str(default).replace("torch.", "").upper())]
    for name, label in (("text_encoder", "TE"), ("vae", "VAE")):
        if name in dtypes and dtypes[name] != default:
            parts.append(f"{label} {names[dtypes[name]]}")
    text = (
        f"{plan['repo_id']} ({plan['bits']}-bit, {', '.join(parts)}, "
        f"{OFFLOAD_LABELS[plan['offload']]}"
    )
    if plan["sdnq"]["use_quantized_matmul"]:
        text += ", INT8 MatMul"
    if plan["vae_tiling"]:
        text += ", VAE tiling"
    if plan["split_text_encoder"]:
        text += ", prompt encoded first with the text encoder " + (
            "offloaded" if plan["te_offload"] else "on GPU"
        )
    if plan["gpu_class"]:
        return text + f"; NVIDIA {plan['gpu_class'].upper()}-class preset)"
    return text + "; generic)"


def classify_osb_error(error: BaseException | None) -> str | None:
    """Map an exception (or its cause chain) to a fallback kind, or None."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, CancellationError):
            return "cancel"
        if isinstance(error, FloatingPointError):
            return "nan"
        message = str(error).lower()
        if (
            isinstance(error, torch.cuda.OutOfMemoryError)
            or "out of memory" in message
            or "cublas_status_alloc_failed" in message
        ):
            return "oom"
        module = type(error).__module__ or ""
        # Triton MLIR failure seen on Colab T4: "PassManager::run failed"
        if module.startswith(("torch._dynamo", "torch._inductor", "triton")) or any(
            word in message for word in ("triton", "inductor", "passmanager")
        ):
            return "compile"
        error = error.__cause__ or error.__context__
    return None


def next_osb_fallback(kind: str | None, plan: dict, overrides: dict | None, low_vram):
    """Next overrides after an error of `kind`: (overrides, description) or None.

    Out-of-memory tries GPU-resident fixes first (4-bit model, VAE tiling); only
    then, and never in mode "off", does it offload the weights to system RAM.
    """
    overrides = dict(overrides or {})
    mode = low_vram_mode(low_vram)
    if kind == "nan":
        if all(dtype == FP32 for dtype in plan["dtypes"].values()):
            return None
        overrides["force_fp32"] = True
        return overrides, "NaN/Inf output; reloading in FP32"
    if kind == "compile":
        if overrides.get("no_compile"):
            return None
        overrides["no_compile"] = True
        return (
            overrides,
            "torch.compile/Triton error; reloading without compiled kernels",
        )
    if kind == "load":
        if plan["bits"] <= 4:
            return None
        overrides["max_bits"] = 4
        return overrides, "8-bit model failed to load; falling back to the 4-bit model"
    if kind == "oom":
        if plan["bits"] > 4:
            overrides["max_bits"] = 4
            return overrides, "out of VRAM; switching to the 4-bit model"
        if not plan["vae_tiling"]:
            overrides["vae_tiling"] = True
            return overrides, "out of VRAM; enabling VAE tiling"
        if mode != "off" and plan["offload"] != "lowest":
            overrides["offload"] = "lowest"
            return overrides, (
                "out of VRAM; offloading the weights to system RAM (compute stays "
                "on the GPU, slower)"
            )
    return None
