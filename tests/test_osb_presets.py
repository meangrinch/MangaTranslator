import numpy as np
import pytest
import torch
from PIL import Image

from core.ml.osb_presets import (
    BF16,
    FP16,
    FP16_MAX,
    FP32,
    classify_osb_error,
    describe_plan,
    low_vram_mode,
    next_osb_fallback,
    plan_osb_load,
)
from utils.exceptions import CancellationError, ModelError

# Free memory as seen right after startup on each platform
COLAB_T4 = {
    "cls": "t4",
    "capability": (7, 5),
    "free_vram_gb": 14.5,
    "free_ram_gb": 11.0,
}
MODELSCOPE_A10 = {
    "cls": "a10",
    "capability": (8, 6),
    "free_vram_gb": 22.0,
    "free_ram_gb": 29.0,
}


def _plan(model_key, profile, low_vram="auto", overrides=None, quant_matmul_ok=True):
    return plan_osb_load(
        model_key,
        profile,
        low_vram,
        overrides,
        quant_matmul_ok=quant_matmul_ok,
        generic_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(
    ("value", "mode"),
    [(None, "auto"), (True, "on"), (False, "off"), ("AUTO", "auto"), (" off ", "off")],
)
def test_low_vram_mode_accepts_legacy_booleans(value, mode):
    assert low_vram_mode(value) == mode


def test_low_vram_mode_rejects_unknown_values():
    with pytest.raises(ValueError):
        low_vram_mode("fast")


@pytest.mark.parametrize(
    ("model_key", "bits"),
    [("flux_klein_4b", 8), ("flux_klein_9b", 4), ("flux3_klein", 4)],
)
def test_t4_keeps_everything_on_the_gpu_without_bf16(model_key, bits):
    plan = _plan(model_key, COLAB_T4)

    assert plan["bits"] == bits
    assert plan["offload"] == "none"
    assert not plan["te_offload"]
    assert plan["warnings"] == []
    assert BF16 not in plan["dtypes"].values()
    assert plan["sdnq"] == {"dequantize_fp32": True, "use_quantized_matmul": False}


def test_t4_flux2_keeps_the_text_encoder_and_vae_in_fp32():
    plan = _plan("flux_klein_4b", COLAB_T4)

    assert plan["dtypes"] == {"default": FP16, "text_encoder": FP32, "vae": FP32}


def test_t4_flux3_runs_fully_in_fp32():
    # Flux.3 has no FP16 activation clamp, so FP16 would overflow
    assert _plan("flux3_klein", COLAB_T4)["dtypes"] == {"default": FP32}


@pytest.mark.parametrize("profile", [COLAB_T4, MODELSCOPE_A10])
@pytest.mark.parametrize("model_key", ["flux_klein_4b", "flux_klein_9b", "flux3_klein"])
def test_nvidia_encodes_the_prompt_before_loading_the_transformer(profile, model_key):
    plan = _plan(model_key, profile)

    assert plan["split_text_encoder"]
    assert not plan["te_offload"]


@pytest.mark.parametrize(
    ("model_key", "repo_id"),
    [
        ("flux_klein_4b", "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256"),
        ("flux_klein_9b", "Disty0/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32"),
        ("flux3_klein", "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit"),
    ],
)
def test_a10_keeps_the_best_model_on_the_gpu(model_key, repo_id):
    plan = _plan(model_key, MODELSCOPE_A10)

    assert plan["repo_id"] == repo_id
    assert plan["offload"] == "none"
    assert plan["dtypes"]["default"] == BF16
    assert plan["dtypes"]["vae"] == FP32
    assert plan["sdnq"]["use_quantized_matmul"]


def test_a10_skips_int8_matmul_without_triton():
    plan = _plan("flux_klein_4b", MODELSCOPE_A10, quant_matmul_ok=False)

    assert not plan["sdnq"]["use_quantized_matmul"]


def test_a10_falls_back_to_4bit_on_the_gpu_when_8bit_does_not_fit():
    busy = dict(MODELSCOPE_A10, free_vram_gb=8.0)
    plan = _plan("flux_klein_4b", busy)

    assert (plan["bits"], plan["offload"]) == (4, "none")


@pytest.mark.parametrize("profile", [COLAB_T4, MODELSCOPE_A10])
def test_low_vram_on_offloads_everything_with_4bit(profile):
    plan = _plan("flux_klein_4b", profile, low_vram="on")

    assert (plan["bits"], plan["offload"]) == (4, "lowest")
    assert plan["te_offload"]


def test_auto_offloads_only_when_nothing_fits_in_vram():
    tiny = dict(COLAB_T4, free_vram_gb=4.0, free_ram_gb=20.0)
    plan = _plan("flux_klein_9b", tiny, low_vram="auto")

    assert (plan["offload"], plan["te_offload"]) == ("lowest", True)
    assert any("offloading" in warning for warning in plan["warnings"])


def test_auto_keeps_weights_that_fit_on_the_gpu_without_full_headroom():
    # RTX 3050 6 GB: the 4-bit 4B weights fit; real runs peak at ~3.6 GB
    small = dict(MODELSCOPE_A10, free_vram_gb=5.0, free_ram_gb=4.4)
    plan = _plan("flux_klein_4b", small, low_vram="auto")

    assert (plan["bits"], plan["offload"], plan["te_offload"]) == (4, "none", False)
    assert any("barely fits" in warning for warning in plan["warnings"])
    assert not any("system RAM" in warning for warning in plan["warnings"])


def test_low_vram_off_never_offloads():
    tiny = dict(COLAB_T4, free_vram_gb=4.0, free_ram_gb=20.0)
    plan = _plan("flux_klein_9b", tiny, low_vram="off")

    assert (plan["offload"], plan["te_offload"]) == ("none", False)
    assert any("Low VRAM Mode is Off" in warning for warning in plan["warnings"])
    # A stale offload override is ignored once the user turns offload off
    plan = _plan("flux_klein_9b", COLAB_T4, "off", {"offload": "lowest"})
    assert plan["offload"] == "none"


def test_generic_hardware_keeps_the_legacy_load():
    on = _plan("flux_klein_4b", None, low_vram=True)
    off = _plan("flux_klein_4b", None, low_vram=False)

    assert on["repo_id"] == "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic"
    assert (on["offload"], off["offload"]) == ("lowest", "model")
    assert on["dtypes"] == {"default": torch.bfloat16}
    assert on["sdnq"]["dequantize_fp32"] is None
    assert on["gpu_class"] is None
    assert not on["split_text_encoder"]


def test_offload_warns_when_ram_is_low():
    starved = dict(COLAB_T4, free_vram_gb=4.0, free_ram_gb=5.0)

    assert any("system RAM" in w for w in _plan("flux_klein_9b", starved)["warnings"])
    # GPU-resident loads do not need system RAM, so low RAM is fine
    assert _plan("flux_klein_9b", dict(COLAB_T4, free_ram_gb=1.0))["warnings"] == []


def test_describe_plan_names_the_choices():
    text = describe_plan(_plan("flux_klein_9b", COLAB_T4))

    assert "FP16" in text and "TE FP32" in text and "fully on GPU" in text
    assert "text encoder on GPU" in text
    assert "T4-class" in text


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (torch.cuda.OutOfMemoryError("CUDA out of memory."), "oom"),
        (RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"), "oom"),
        (FloatingPointError("NaN"), "nan"),
        (RuntimeError("triton kernel compilation failed"), "compile"),
        (RuntimeError("PassManager::run failed"), "compile"),
        (CancellationError("stop"), "cancel"),
        (ValueError("bad input"), None),
    ],
)
def test_classify_osb_error(error, kind):
    assert classify_osb_error(error) == kind


def test_classify_osb_error_follows_the_cause_chain():
    try:
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        except Exception as inner:
            raise ModelError("Failed to load Flux.2 Klein") from inner
    except ModelError as error:
        assert classify_osb_error(error) == "oom"


def _walk_fallbacks(model_key, profile, kind, low_vram="auto"):
    """Apply fallbacks of one kind until none is left; returns the plans."""
    overrides, plans = None, []
    for _ in range(10):
        plan = _plan(model_key, profile, low_vram, overrides)
        plans.append(plan)
        step = next_osb_fallback(kind, plan, overrides, low_vram)
        if step is None:
            return plans
        overrides = step[0]
    raise AssertionError("fallbacks did not terminate")


def test_oom_tries_gpu_resident_fixes_before_offloading():
    plans = _walk_fallbacks("flux_klein_4b", MODELSCOPE_A10, "oom")

    assert [(p["bits"], p["vae_tiling"], p["offload"]) for p in plans] == [
        (8, False, "none"),
        (4, False, "none"),
        (4, True, "none"),
        (4, True, "lowest"),
    ]


def test_oom_with_low_vram_off_never_offloads():
    plans = _walk_fallbacks("flux_klein_4b", COLAB_T4, "oom", low_vram="off")

    assert [p["offload"] for p in plans] == ["none", "none", "none"]
    assert plans[-1]["bits"] == 4 and plans[-1]["vae_tiling"]


def test_nan_reloads_once_in_fp32():
    plans = _walk_fallbacks("flux_klein_4b", COLAB_T4, "nan")

    assert len(plans) == 2
    assert set(plans[1]["dtypes"].values()) == {FP32}


def test_compile_error_disables_quantized_matmul_once():
    plans = _walk_fallbacks("flux_klein_4b", MODELSCOPE_A10, "compile")

    assert [p["sdnq"]["use_quantized_matmul"] for p in plans] == [True, False]


def test_8bit_load_failure_falls_back_to_4bit():
    plans = _walk_fallbacks("flux3_klein", MODELSCOPE_A10, "load")

    assert [p["bits"] for p in plans] == [8, 4]


@pytest.mark.parametrize("kind", ["cancel", None])
def test_cancel_and_unknown_errors_are_not_retried(kind):
    plan = _plan("flux_klein_4b", MODELSCOPE_A10)

    assert next_osb_fallback(kind, plan, None, "auto") is None


def test_fp16_embeddings_saturate_instead_of_overflowing():
    from core.image.inpainting import _embeds_for_dtype

    embeds = torch.tensor([1.0e6, -1.0e6, 2.0], dtype=torch.float32)
    out = _embeds_for_dtype(embeds, torch.float16)

    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    assert out.tolist() == [FP16_MAX, -FP16_MAX, 2.0]
    assert _embeds_for_dtype(embeds, torch.bfloat16).dtype == torch.bfloat16


def test_non_finite_output_raises_floating_point_error():
    from core.image.inpainting import _check_finite

    _check_finite(torch.zeros(2), "ok")
    with pytest.raises(FloatingPointError):
        _check_finite(torch.tensor([float("nan")]), "Flux")


def _klein(low_vram="auto"):
    from core.image.inpainting import make_flux_inpainter

    return make_flux_inpainter(
        "flux_klein_4b",
        device=torch.device("cpu"),
        huggingface_token="",
        num_inference_steps=4,
        backend="sdnq",
        low_vram=low_vram,
        residual_diff_threshold=0.15,
        luminance_correction=False,
        upscale_small_crops=True,
        sdcpp_cache_mode="none",
        sdcpp_diffusion_quant="",
        sdcpp_text_encoder_quant="",
    )


def test_osb_models_get_the_tri_state_and_others_a_bool():
    from core.image.inpainting import make_flux_inpainter

    kwargs = {
        "device": torch.device("cpu"),
        "huggingface_token": "",
        "num_inference_steps": 4,
        "backend": "sdnq",
        "residual_diff_threshold": 0.15,
        "luminance_correction": False,
        "upscale_small_crops": True,
        "sdcpp_cache_mode": "none",
        "sdcpp_diffusion_quant": "",
        "sdcpp_text_encoder_quant": "",
    }
    assert _klein("auto").low_vram == "auto"
    assert make_flux_inpainter("flux3_klein", low_vram=True, **kwargs).low_vram == "on"
    qwen = make_flux_inpainter("qwen_image_2_1_turbo", low_vram="auto", **kwargs)
    assert qwen.low_vram is True
    kontext = make_flux_inpainter("flux_kontext", low_vram="off", **kwargs)
    assert kontext.low_vram is False


def test_inpaint_mask_retries_with_the_fallback(monkeypatch):
    inpainter = _klein()
    events = []
    monkeypatch.setattr(inpainter.manager, "park_text_sam", lambda verbose=False: None)

    def load():
        events.append("load")
        inpainter.pipeline = object()

    def generate(image, mask, width, height, seed, verbose):
        if events.count("load") == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return Image.new("RGB", (width, height), "white")

    def fallback(model_key, error, low_vram, during_load=False):
        events.append(("fallback", model_key, classify_osb_error(error), during_load))
        return "out of memory; reloading with model CPU offload"

    monkeypatch.setattr(inpainter, "load_models", load)
    monkeypatch.setattr(inpainter, "_generate_patch", generate)
    monkeypatch.setattr(inpainter, "unload_models", lambda: events.append("unload"))
    monkeypatch.setattr(inpainter.manager, "osb_fallback", fallback)
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    result = inpainter.inpaint_mask(page, mask, seed=-1)

    assert events == [
        "load",
        ("fallback", "flux_klein_4b", "oom", False),
        "unload",
        "load",
    ]
    assert np.asarray(result)[120, 200].tolist() == [255, 255, 255]


def test_fallback_unload_does_not_deadlock_on_the_inference_lock(monkeypatch):
    import threading

    inpainter = _klein()
    manager = inpainter.manager
    monkeypatch.setattr(manager, "park_text_sam", lambda verbose=False: None)
    monkeypatch.setattr(manager, "_unload_models", lambda *args, **kwargs: True)
    monkeypatch.setattr(manager, "osb_fallback", lambda *args, **kwargs: "retry")
    loads = []

    def load():
        loads.append(1)
        inpainter.pipeline = object()

    def generate(image, mask, width, height, seed, verbose):
        if len(loads) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return Image.new("RGB", (width, height), "white")

    monkeypatch.setattr(inpainter, "load_models", load)
    monkeypatch.setattr(inpainter, "_generate_patch", generate)
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True
    # The real unload stops the sd.cpp server under flux_inference_lock
    worker = threading.Thread(
        target=inpainter.inpaint_mask, args=(page, mask), kwargs={"seed": -1}
    )
    worker.start()
    worker.join(timeout=30)

    assert not worker.is_alive(), "fallback unload deadlocked"
    assert len(loads) == 2


def test_inpaint_mask_reraises_when_no_fallback_is_left(monkeypatch):
    inpainter = _klein()
    monkeypatch.setattr(inpainter.manager, "park_text_sam", lambda verbose=False: None)
    monkeypatch.setattr(inpainter, "load_models", lambda: None)
    inpainter.pipeline = object()

    def generate(*args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(inpainter, "_generate_patch", generate)
    monkeypatch.setattr(inpainter.manager, "osb_fallback", lambda *args, **kwargs: None)
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    with pytest.raises(torch.cuda.OutOfMemoryError):
        inpainter.inpaint_mask(page, mask, seed=-1)


def test_manager_fallback_uses_the_last_plan(monkeypatch):
    from core.ml.model_manager import get_model_manager

    manager = get_model_manager()
    monkeypatch.setattr(manager, "_osb_overrides", {})
    monkeypatch.setattr(manager, "_osb_plans", {})
    monkeypatch.setattr(
        "core.ml.model_manager.gpu_profile", lambda device: MODELSCOPE_A10
    )

    manager._plan_osb_load("flux_klein_4b", "auto", quant_matmul_ok=True)
    step = manager.osb_fallback(
        "flux_klein_4b", RuntimeError("weights missing"), "auto", during_load=True
    )

    assert step == "8-bit model failed to load; falling back to the 4-bit model"
    assert manager._plan_osb_load("flux_klein_4b", "auto", True)["bits"] == 4
    assert manager.osb_fallback("flux3_klein", RuntimeError("x"), "auto") is None


def test_manager_oom_with_low_vram_off_gives_up_instead_of_offloading(monkeypatch):
    from core.ml.model_manager import get_model_manager

    manager = get_model_manager()
    monkeypatch.setattr(
        manager,
        "_osb_overrides",
        {"flux_klein_4b": {"max_bits": 4, "vae_tiling": True}},
    )
    monkeypatch.setattr(manager, "_osb_plans", {})
    monkeypatch.setattr("core.ml.model_manager.gpu_profile", lambda device: COLAB_T4)

    manager._plan_osb_load("flux_klein_4b", "off", quant_matmul_ok=False)
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory.")

    assert manager.osb_fallback("flux_klein_4b", oom, "off") is None
    assert manager.osb_fallback("flux_klein_4b", oom, "auto") == (
        "out of VRAM; offloading the weights to system RAM (compute stays on the "
        "GPU, slower)"
    )
