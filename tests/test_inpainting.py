import numpy as np
import pytest
import torch
from PIL import Image

from core.image.inpainting import (
    FluxKleinInpainter,
    _match_luminance,
    _suppress_lama_boundary_ringing,
    make_flux_inpainter,
)
from core.image.ocr_detection import OutsideTextDetector
from utils.exceptions import ModelError


def test_klein_inpaints_masks_wider_than_its_max_resolution(monkeypatch):
    inpainter = FluxKleinInpainter(
        backend="sdcpp", device=torch.device("cpu"), luminance_correction=False
    )
    inpainter.pipeline = inpainter.sdcpp_assets = {}
    monkeypatch.setattr(inpainter, "load_models", lambda: None)
    monkeypatch.setattr(
        inpainter,
        "_run_sdcpp_inference",
        lambda image, width, height, seed, verbose=False: Image.new(
            "RGB", (width, height), "white"
        ),
    )
    page = Image.new("RGB", (2600, 200), "black")
    mask = np.zeros((200, 2600), dtype=bool)
    mask[50:150, 20:2580] = True

    result = np.asarray(inpainter.inpaint_mask(page, mask, seed=7))

    assert result[100, 40].min() > 200
    assert result[100, 2560].min() > 200


@pytest.mark.parametrize("upscale_small_crops", [True, False])
@pytest.mark.parametrize("size", [(3000, 400), (400, 3000), (2600, 200)])
def test_klein_inference_keeps_the_crop_shape(upscale_small_crops, size):
    inpainter = FluxKleinInpainter(
        device=torch.device("cpu"), upscale_small_crops=upscale_small_crops
    )
    width, height = size

    prepared, _, _ = inpainter._prepare_image_for_inference(Image.new("RGB", size))
    new_w, new_h = prepared.size

    long_side, short_side = max(width, height), min(width, height)
    new_long, new_short = max(new_w, new_h), min(new_w, new_h)
    assert new_long <= inpainter.MAX_RESOLUTION
    # The short side is snapped down to a multiple of 16, so allow that much drift
    expected_short = short_side * new_long / long_side
    assert abs(new_short - expected_short) <= inpainter.RESOLUTION_MULTIPLE


def test_osb_groups_keep_results_aligned_after_a_degenerate_box():
    results = [((10, 10, 10, 30), 0.9, 2), ((100, 100, 140, 120), 0.5, 2)]
    groups, _ = OutsideTextDetector(device=torch.device("cpu")).get_text_masks(
        "unused.png",
        image_override=Image.new("RGB", (200, 200), "white"),
        existing_results=results,
    )

    assert len(groups) == 1
    assert groups[0]["mask_indices"] == [1]
    assert groups[0]["confidence"] == 0.5
    assert groups[0]["original_bbox"]["x"] == 100


def _make(method, **overrides):
    kwargs = {
        "device": torch.device("cpu"),
        "huggingface_token": "",
        "num_inference_steps": 4,
        "backend": "sdcpp",
        "low_vram": True,
        "residual_diff_threshold": 0.15,
        "luminance_correction": False,
        "upscale_small_crops": True,
        "sdcpp_cache_mode": "none",
        "sdcpp_diffusion_quant": "",
        "sdcpp_text_encoder_quant": "",
    }
    kwargs.update(overrides)
    return make_flux_inpainter(method, **kwargs)


def _white_patch_inpainter(method, monkeypatch, luminance_correction):
    """An inpainter whose model paints the whole crop white."""
    inpainter = _make(method, luminance_correction=luminance_correction)
    if method == "lama_manga":

        def fake_model(image, mask):
            return torch.ones_like(image)

        fake_model.device = torch.device("cpu")
        monkeypatch.setattr(
            inpainter, "load_models", lambda: setattr(inpainter, "pipeline", fake_model)
        )
    else:
        inpainter.pipeline = object()
        monkeypatch.setattr(inpainter, "load_models", lambda: None)
        monkeypatch.setattr(
            inpainter,
            "_generate_patch",
            lambda image, width, height, seed, verbose: Image.new(
                "RGB", (width, height), "white"
            ),
        )
    return inpainter


@pytest.mark.parametrize("method", ["lama_manga", "flux_kontext"])
@pytest.mark.parametrize("luminance_correction", [True, False])
def test_luminance_correction_matches_the_patch_to_its_context(
    method, luminance_correction, monkeypatch
):
    inpainter = _white_patch_inpainter(method, monkeypatch, luminance_correction)
    page = Image.new("RGB", (400, 300), (128, 128, 128))
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    result = np.asarray(inpainter.inpaint_mask(page, mask, seed=-1))

    if luminance_correction:
        assert abs(int(result[120, 200].mean()) - 128) <= 3
    else:
        assert result[120, 200].min() > 250


def test_fibo_rejects_nunchaku_backend():
    with pytest.raises(ValueError):
        _make("fibo2_edit_turbo", backend="nunchaku")


def test_sdnq_quant_cache_options_for_multi_and_single_quant_models():
    klein_4b = _make("flux_klein_4b", backend="sdnq")
    assert klein_4b.sdnq_quant == "4bit"
    assert klein_4b._cache_options(False, None, None) == {"sdnq_quant": "4bit"}

    klein_4b_8bit = _make("flux_klein_4b", backend="sdnq", sdnq_quant="8bit")
    assert klein_4b_8bit.sdnq_quant == "8bit"
    assert klein_4b_8bit._cache_options(False, None, None) == {"sdnq_quant": "8bit"}

    klein_9b = _make("flux_klein_9b", backend="sdnq", sdnq_quant="8bit")
    assert klein_9b.sdnq_quant == ""
    assert klein_9b._cache_options(False, None, None) == {}


def test_qwen_runs_its_fixed_steps_on_a_32px_grid():
    inpainter = _make("qwen_image_2_1_turbo", num_inference_steps=3)
    assert inpainter.num_inference_steps == 8

    prepared, _, _ = inpainter._prepare_image_for_inference(
        Image.new("RGB", (700, 300))
    )
    assert prepared.size[0] % 32 == 0
    assert prepared.size[1] % 32 == 0


def test_lama_gets_the_crop_mask_at_native_size(monkeypatch):
    inpainter = _make("lama_manga", upscale_small_crops=True)
    seen = {}

    def fake_model(image, mask):
        seen["image"] = tuple(image.shape)
        seen["mask"] = tuple(mask.shape)
        seen["mask_sum"] = float(mask.sum())
        return torch.ones_like(image)

    fake_model.device = torch.device("cpu")
    monkeypatch.setattr(
        inpainter, "load_models", lambda: setattr(inpainter, "pipeline", fake_model)
    )
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    result = np.asarray(inpainter.inpaint_mask(page, mask, seed=-1))

    # No ~1MP upscale: LaMa sees the padded crop itself, mask channel included
    _, _, height, width = seen["image"]
    assert seen["mask"] == (1, 1, height, width)
    assert width * height < 400 * 300 + 1
    assert seen["mask_sum"] == mask.sum()
    assert result[120, 200].min() > 200
    assert result[10, 10].max() == 0


def test_lama_only_erases_inside_the_composite_clip_box(monkeypatch):
    inpainter = _make("lama_manga")
    seen = {}

    def fake_model(image, mask):
        seen["mask_sum"] = float(mask.sum())
        return torch.ones_like(image)

    fake_model.device = torch.device("cpu")
    monkeypatch.setattr(
        inpainter, "load_models", lambda: setattr(inpainter, "pipeline", fake_model)
    )
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    inpainter.inpaint_mask(page, mask, seed=-1, composite_clip_bbox=(170, 90, 230, 150))

    # LaMa fills whatever it is told to erase, so the margin beyond the text box stays
    assert seen["mask_sum"] == 40 * 60


@pytest.mark.parametrize("method", ["lama_manga", "flux_klein_4b"])
def test_crop_inpainters_do_not_drop_edge_mask_pixels_on_non_multiple_pages(
    monkeypatch, method
):
    inpainter = _make(method, luminance_correction=False)
    if method == "lama_manga":

        def fake_model(image, mask):
            return torch.ones_like(image)

        fake_model.device = torch.device("cpu")
        monkeypatch.setattr(
            inpainter, "load_models", lambda: setattr(inpainter, "pipeline", fake_model)
        )
    else:
        inpainter.pipeline = inpainter.sdcpp_assets = {}
        monkeypatch.setattr(inpainter, "load_models", lambda: None)
        monkeypatch.setattr(
            inpainter,
            "_run_sdcpp_inference",
            lambda image, width, height, seed, verbose=False: Image.new(
                "RGB", (width, height), "white"
            ),
        )

    # 764x308 is not divisible by 16 on either axis; masks touch right and bottom edges
    page = Image.new("RGB", (764, 308), "black")
    for mask in (
        np.pad(np.ones((38, 74), dtype=bool), ((120, 150), (680, 10))),
        np.pad(np.ones((40, 80), dtype=bool), ((268, 0), (300, 384))),
        np.pad(np.ones((40, 764), dtype=bool), ((100, 168), (0, 0))),
    ):
        result = np.asarray(
            inpainter.inpaint_mask(page, mask, seed=-1, strict_mask_clipping=True)
        )
        assert result[mask].min() > 200


def test_lama_pads_non_mod8_crops_to_mod8_without_resizing(monkeypatch):
    inpainter = _make("lama_manga", luminance_correction=False)
    seen = {}

    def fake_model(image, mask):
        seen["shape"] = tuple(image.shape)
        return torch.ones_like(image)

    fake_model.device = torch.device("cpu")
    monkeypatch.setattr(
        inpainter, "load_models", lambda: setattr(inpainter, "pipeline", fake_model)
    )
    # Full-width mask on a 301x203 page: neither side is a multiple of 8
    page = Image.new("RGB", (301, 203), "black")
    mask = np.zeros((203, 301), dtype=bool)
    mask[80:120, :] = True

    result = np.asarray(inpainter.inpaint_mask(page, mask, seed=-1))

    _, _, h, w = seen["shape"]
    assert (h % 8, w % 8) == (0, 0)
    assert h >= 203 and w >= 301
    assert result[mask].min() > 200
    assert result[~mask].max() == 0


def test_lama_uses_raw_generator_for_luminance_matching_without_bleeding_outside_mask(
    monkeypatch,
):
    import types

    inpainter = _make("lama_manga", luminance_correction=True)
    raw_calls = []

    class FakeGenerator:
        def __call__(self, masked_img, mask):
            raw_calls.append(tuple(masked_img.shape))
            # Uniform +0.16 brightness shift across the whole crop (both inside & outside mask)
            return torch.full_like(masked_img, 128 / 255.0 + 0.16)

    class FakeSpandrelLama:
        device = torch.device("cpu")
        model = types.SimpleNamespace(model=FakeGenerator())

        def __call__(self, image, mask):
            # Mirrors spandrel's LaMa.forward: hides raw shift outside mask
            pred = self.model.model(image * (1.0 - mask), mask)
            return mask * pred + (1.0 - mask) * image

    monkeypatch.setattr(
        inpainter,
        "load_models",
        lambda: setattr(inpainter, "pipeline", FakeSpandrelLama()),
    )
    page = Image.new("RGB", (300, 300), (128, 128, 128))
    mask = np.zeros((300, 300), dtype=bool)
    mask[100:150, 100:180] = True

    # Call with strict_mask_clipping=False (colored-bubble path)
    result = np.asarray(
        inpainter.inpaint_mask(page, mask, seed=-1, strict_mask_clipping=False)
    )

    assert raw_calls
    # Raw shift (+41 levels) is measured outside the mask and cancelled inside it
    assert abs(int(result[125, 140].mean()) - 128) <= 3
    # Pixels outside the mask stay untouched even when strict_mask_clipping=False
    assert np.array_equal(result[~mask], np.full(((~mask).sum(), 3), 128, np.uint8))


def test_lama_downscales_thin_masks_conservatively():
    inpainter = _make("lama_manga", luminance_correction=False)
    seen = {}

    def fake_model(image, mask):
        seen["mask"] = mask.clone()
        return torch.ones_like(image)

    fake_model.device = torch.device("cpu")
    inpainter.pipeline = fake_model

    # 1 px horizontal stroke on odd row 51: INTER_NEAREST at 0.5x drops it completely
    mask = np.zeros((200, 200), dtype=bool)
    mask[51, 40:160] = True
    inpainter._generate_patch(
        Image.new("RGB", (100, 100), "black"), mask, 100, 100, seed=1, verbose=False
    )

    assert seen["mask"][0, 0, 25, 20:80].min() == 1.0


def test_lama_checkpoint_loads_through_spandrel(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from spandrel.architectures.LaMa import LaMa

    from core.ml.model_manager import ModelType, get_model_manager

    # mayocream/lama-manga stores the generator's own keys ("model.1.ffc...")
    state_dict = {
        key.removeprefix("model."): tensor.half().contiguous()
        for key, tensor in LaMa(in_nc=4, out_nc=3).state_dict().items()
    }
    checkpoint = tmp_path / "lama-manga.safetensors"
    save_file(state_dict, str(checkpoint))
    manager = get_model_manager()
    monkeypatch.setattr(manager, "_ensure_hf_file", lambda *args, **kwargs: checkpoint)
    monkeypatch.setitem(manager.models, ModelType.LAMA_MANGA, None)

    model = manager.load_lama_manga()

    assert model.architecture.id == "LaMa"
    assert model.dtype == torch.float32
    manager.unload_lama_manga()


class _DeviceRecorder:
    def __init__(self):
        self.moves = []

    def to(self, device):
        self.moves.append(str(device))
        return self


def test_text_sam_is_unloaded_instead_of_parked_on_cpu(monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    monkeypatch.setattr(manager, "device", torch.device("cpu"))
    monkeypatch.setitem(manager.models, ModelType.TEXT_SAM, _DeviceRecorder())
    lama = object()
    monkeypatch.setitem(manager.models, ModelType.LAMA_MANGA, lama)

    manager.park_text_sam()

    assert not manager.is_loaded(ModelType.TEXT_SAM)
    assert manager.models[ModelType.LAMA_MANGA] is lama


@pytest.mark.parametrize(
    ("method", "parks"),
    [
        ("flux_klein_4b", True),
        ("flux_kontext", True),
        ("qwen_image_2_1_turbo", True),
        ("lama_manga", False),
    ],
)
def test_only_diffusion_inpainters_park_the_text_model_before_loading(
    monkeypatch, method, parks
):
    inpainter = _make(method)
    calls = []
    monkeypatch.setattr(
        inpainter.manager, "park_text_sam", lambda verbose=False: calls.append("park")
    )
    monkeypatch.setattr(inpainter, "load_models", lambda: calls.append("load"))
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    with pytest.raises(ModelError):
        inpainter.inpaint_mask(page, mask, seed=-1)

    assert calls == (["park", "load"] if parks else ["load"])


def test_parking_twice_moves_the_text_sam_once(monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    model = _DeviceRecorder()
    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "_ensure_hf_file", lambda *a, **k: pytest.fail())
    monkeypatch.setitem(manager.models, ModelType.TEXT_SAM, model)
    monkeypatch.setattr(manager, "_text_sam_parked", False)

    manager.park_text_sam()
    manager.park_text_sam()  # every diffusion job parks it
    assert manager.load_text_sam() is model
    manager.park_text_sam()

    assert model.moves == ["cpu", "cuda", "cpu"]


def test_pre_ampere_cuda_and_best_dtype(monkeypatch):
    from core.device import get_best_dtype, is_pre_ampere_cuda

    cuda = torch.device("cuda")
    cpu = torch.device("cpu")

    # Turing / T4 (cc 7.5): emulated bf16 must NOT be selected
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )
    assert is_pre_ampere_cuda(cuda) is True
    assert get_best_dtype(cuda) == torch.float16

    # Ampere (cc 8.0): native bf16 supported
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: True
    )
    assert is_pre_ampere_cuda(cuda) is False
    assert get_best_dtype(cuda) == torch.bfloat16

    # ROCm (hip set): never treated as pre-Ampere NVIDIA CUDA
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    assert is_pre_ampere_cuda(cuda) is False
    assert get_best_dtype(cuda) == torch.bfloat16

    # CPU: never pre-Ampere CUDA, always float32
    assert is_pre_ampere_cuda(cpu) is False
    assert get_best_dtype(cpu) == torch.float32


def test_sdnq_disables_triton_and_quantized_matmul_on_pre_ampere_cuda(monkeypatch):
    import os

    import sdnq.common
    import sdnq.loader

    from core.ml.model_manager import get_model_manager

    manager = get_model_manager()
    calls = []

    def fake_apply(model, dtype=None, dequantize_fp32=None, use_quantized_matmul=None):
        calls.append((model, dtype, use_quantized_matmul))
        return model

    monkeypatch.setattr(sdnq.common, "use_torch_compile", True)
    monkeypatch.setattr(sdnq.loader, "apply_sdnq_options_to_model", fake_apply)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("SDNQ_USE_TRITON_MM", raising=False)
    monkeypatch.delenv("SDNQ_USE_TORCH_COMPILE", raising=False)

    # Pre-Ampere (T4, cc 7.5): disables Triton env vars and quantized matmul
    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    manager._import_sdnq()
    assert os.environ["SDNQ_USE_TRITON_MM"] == "0"
    assert os.environ["SDNQ_USE_TORCH_COMPILE"] == "0"

    m_te, m_dit = object(), object()
    manager._apply_sdnq_options((m_te,), dtype=torch.float32)
    manager._apply_sdnq_options((m_dit,), dtype=torch.float16)
    assert calls == [(m_te, torch.float32, False), (m_dit, torch.float16, False)]

    # Ampere (cc 8.6): keeps quantized matmul enabled
    calls.clear()
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 6))
    manager._apply_sdnq_options((m_dit,))
    assert calls == [(m_dit, torch.bfloat16, True)]

    # CPU device on a CUDA host: quantized matmul stays off
    calls.clear()
    monkeypatch.setattr(manager, "device", torch.device("cpu"))
    monkeypatch.setattr(manager, "dtype", torch.float32)
    manager._apply_sdnq_options((m_dit,))
    assert calls == [(m_dit, torch.float32, False)]


def test_wrap_fp32_vae_casts_boundary_and_is_idempotent():
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from diffusers.models.modeling_outputs import AutoencoderKLOutput

    from core.ml.model_manager import _wrap_fp32_vae

    class FakeVae:
        def __init__(self):
            self.encode_dtypes = []
            self.decode_dtypes = []

        def encode(self, x, *args, **kwargs):
            self.encode_dtypes.append(x.dtype)
            params = torch.zeros(x.shape[0], 4, 2, 2, dtype=x.dtype)
            return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(params))

        def decode(self, z, *args, **kwargs):
            self.decode_dtypes.append(z.dtype)
            return (torch.zeros_like(z),)

    vae = FakeVae()
    _wrap_fp32_vae(vae, encode_output_dtype=torch.float16)

    enc_out = vae.encode(torch.ones(1, 3, 8, 8, dtype=torch.float16))
    dec_out = vae.decode(torch.ones(1, 16, 4, 4, dtype=torch.float16))
    assert vae.encode_dtypes == [torch.float32]
    assert vae.decode_dtypes == [torch.float32]
    assert enc_out.latent_dist.mode().dtype == torch.float16
    assert enc_out.latent_dist.sample().dtype == torch.float16
    assert dec_out[0].dtype == torch.float32

    # Wrapping a second time keeps the same FP16 <-> FP32 boundary behavior
    _wrap_fp32_vae(vae, encode_output_dtype=torch.float16)
    enc_out2 = vae.encode(torch.ones(1, 3, 8, 8, dtype=torch.float16))
    dec_out2 = vae.decode(torch.ones(1, 16, 4, 4, dtype=torch.float16))
    assert vae.encode_dtypes == [torch.float32, torch.float32]
    assert vae.decode_dtypes == [torch.float32, torch.float32]
    assert enc_out2.latent_dist.mode().dtype == torch.float16
    assert dec_out2[0].dtype == torch.float32


def test_wrap_encode_prompt_dtype_casts_prompt_embeds_only():
    from core.ml.model_manager import _wrap_encode_prompt_dtype

    class FakePipe:
        def encode_prompt(self, *args, **kwargs):
            return (
                torch.ones(1, 4, 8, dtype=torch.float32),
                torch.ones(1, 4, dtype=torch.long),
                torch.zeros(1, 4, dtype=torch.bool),
            )

    pipe = FakePipe()
    _wrap_encode_prompt_dtype(pipe, torch.float16)

    embeds, mask, img_mask = pipe.encode_prompt("erase text")
    assert embeds.dtype == torch.float16
    assert mask.dtype == torch.long
    assert img_mask.dtype == torch.bool


def test_flux_klein_inpainter_casts_latents_for_fp32_vae_decode(monkeypatch):
    import types

    from core.ml.model_manager import ModelType

    klein = _make("flux_klein_4b", backend="sdnq", sdnq_quant="4bit", low_vram=False)
    seen = {}

    class FakeFp32Vae:
        dtype = torch.float32
        device = torch.device("cpu")

        def decode(self, z, return_dict=False):
            seen["decode_dtype"] = z.dtype
            seen["decode_return_dict"] = return_dict
            return (torch.zeros(1, 3, 16, 16, dtype=z.dtype),)

    class FakeImageProcessor:
        def postprocess(self, tensor, output_type="pil"):
            seen["postprocess_dtype"] = tensor.dtype
            seen["postprocess_output_type"] = output_type
            return [Image.new("RGB", (16, 16), color="red")]

    class FakeKleinPipeline:
        vae = FakeFp32Vae()
        image_processor = FakeImageProcessor()

        def __call__(self, **kwargs):
            seen["pipe_output_type"] = kwargs.get("output_type")
            return types.SimpleNamespace(
                images=torch.ones(1, 32, 4, 4, dtype=torch.float16)
            )

    klein.pipeline = FakeKleinPipeline()
    monkeypatch.setitem(
        klein.manager._sdnq_prompt_embeds,
        ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE,
        torch.ones(1, 3, 4, dtype=torch.float16),
    )

    result = klein._run_sdnq_inference(
        Image.new("RGB", (16, 16)), 16, 16, seed=1, verbose=False
    )

    assert isinstance(result, Image.Image)
    assert seen["pipe_output_type"] == "latent"
    assert seen["decode_dtype"] == torch.float32
    assert seen["decode_return_dict"] is False
    assert seen["postprocess_dtype"] == torch.float32
    assert seen["postprocess_output_type"] == "pil"


def test_make_flux_inpainter_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown inpainting method"):
        _make("not_a_real_method")


@pytest.mark.parametrize("method", ["flux_kontext", "flux_klein_4b"])
def test_inpaint_mask_raises_model_error_when_pipeline_unavailable(monkeypatch, method):
    from utils.exceptions import ModelError

    inpainter = _make(method)
    monkeypatch.setattr(inpainter, "load_models", lambda: None)
    inpainter.pipeline = None
    page = Image.new("RGB", (400, 300), "black")
    mask = np.zeros((300, 400), dtype=bool)
    mask[100:140, 150:250] = True

    with pytest.raises(ModelError, match="pipeline"):
        inpainter.inpaint_mask(page, mask, seed=-1)


def test_match_luminance_preserves_subtle_color_and_neutralizes_true_bw():
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:70, 30:70] = True

    # White background + brown corner art: mean LAB |a-128| and |b-128| stay < 3.0,
    # yet the brown region is genuinely colored and must NOT be desaturated to gray
    mixed_orig = np.full((100, 100, 3), 245, dtype=np.uint8)
    mixed_orig[55:, 62:] = (105, 80, 68)
    mixed_gen = mixed_orig.copy()
    corrected_mixed = np.asarray(
        _match_luminance(Image.fromarray(mixed_gen), Image.fromarray(mixed_orig), mask)
    )
    brown_mean = corrected_mixed[55:70, 62:70].mean(axis=(0, 1))
    assert float(brown_mean[0] - brown_mean[2]) >= 30.0

    # Pure grayscale B/W context with a tinted generated patch must neutralize to R == G == B
    bw_orig = np.full((100, 100, 3), 200, dtype=np.uint8)
    bw_gen = np.full((100, 100, 3), (196, 204, 194), dtype=np.uint8)
    corrected_bw = np.asarray(
        _match_luminance(Image.fromarray(bw_gen), Image.fromarray(bw_orig), mask)
    )
    spread = np.ptp(corrected_bw[mask], axis=1)
    assert spread.max() <= 1


def test_match_luminance_rejects_erased_adjacent_text_outliers_in_ring():
    orig = np.full((120, 120, 3), 245, dtype=np.uint8)
    # Dark adjacent text sitting in ~12% of the outer boundary ring
    orig[28:38, 30:90] = 10
    # Model erased the adjacent text and shifted white slightly to 240
    gen = np.full((120, 120, 3), 240, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True

    corrected = np.asarray(
        _match_luminance(Image.fromarray(gen), Image.fromarray(orig), mask)
    )
    # Should recover ~245 (true background), not get pulled dark by the erased ring text
    assert abs(float(corrected[mask].mean()) - 245.0) <= 3.0


def test_match_luminance_recovers_large_global_shift_despite_partial_outliers():
    orig = np.full((120, 120, 3), 120, dtype=np.uint8)
    orig[:35, :35] = 200  # 15% bright outlier patch in corner
    gen = np.full((120, 120, 3), 185, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True

    corrected = np.asarray(
        _match_luminance(Image.fromarray(gen), Image.fromarray(orig), mask)
    )
    assert abs(float(corrected[mask].mean()) - 120.0) <= 3.0


def test_match_luminance_adapts_across_dark_and_light_split_regions():
    orig = np.zeros((120, 160, 3), dtype=np.uint8)
    orig[:, :80] = 30  # dark left half
    orig[:, 80:] = 220  # light right half

    # Typical LaMa-like contrast compression: darks lifted +10, lights darkened -10
    gen = np.zeros_like(orig)
    gen[:, :80] = 40
    gen[:, 80:] = 210

    mask = np.zeros((120, 160), dtype=bool)
    mask[35:85, 40:120] = True

    corrected = np.asarray(
        _match_luminance(Image.fromarray(gen), Image.fromarray(orig), mask)
    )
    left_mean = float(corrected[35:85, 40:75].mean())
    right_mean = float(corrected[35:85, 85:120].mean())
    assert abs(left_mean - 30.0) <= 3.5
    assert abs(right_mean - 220.0) <= 3.5


def test_match_luminance_closes_flat_interior_seam_sag():
    orig = np.full((120, 120, 3), 200, dtype=np.uint8)
    gen = orig.copy()
    mask = np.zeros((120, 120), dtype=bool)
    mask[35:85, 35:85] = True
    # Outside mask matches orig perfectly, but masked interior sags darker by 8 RGB levels
    gen[mask] = 192

    corrected = np.asarray(
        _match_luminance(Image.fromarray(gen), Image.fromarray(orig), mask)
    )
    # Boundary ring inside mask should smoothly recover close to 200
    inner_edge_mean = float(corrected[35:38, 40:80].mean())
    assert inner_edge_mean >= 198.0


def test_suppress_lama_boundary_ringing_cleans_flat_jpeg_halos_and_preserves_art():
    # Flat cream paper with faint JPEG ringing just outside the mask, plus dark line art
    # and a checkerboard screentone block that must stay intact
    paper = np.array([242, 236, 224], dtype=np.uint8)
    crop = np.broadcast_to(paper, (120, 120, 3)).copy()
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True
    crop[mask] = 0  # black text inside the mask

    # Faint 6-level ringing on the 1-2 px rim along the top edge of the mask
    crop[38:40, 44:76] = paper - 6
    # High-contrast dark stroke touching the bottom edge of the mask
    crop[80:84, 50:70] = 30
    # Screentone pattern touching the right edge of the mask
    tone = crop[40:80, 80:110]
    tone[::2, ::2] = 160
    tone[1::2, 1::2] = 160

    cleaned = _suppress_lama_boundary_ringing(crop, mask)

    # Ringing on flat paper snaps to the local cream tone (not forced to 255)
    assert np.array_equal(cleaned[38:40, 44:76], np.broadcast_to(paper, (2, 32, 3)))
    # Dark line art and screentone next to the mask remain untouched
    assert np.array_equal(cleaned[80:84, 50:70], crop[80:84, 50:70])
    assert np.array_equal(cleaned[40:80, 80:110], crop[40:80, 80:110])


def test_lama_generate_patch_suppresses_boundary_ringing_before_inference():
    inpainter = _make("lama_manga", luminance_correction=False)
    seen = {}

    def fake_model(image, mask):
        seen["image"] = image.clone()
        return torch.ones_like(image)

    fake_model.device = torch.device("cpu")
    inpainter.pipeline = fake_model

    crop = np.full((120, 120, 3), 255, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:80, 40:80] = True
    crop[mask] = 0
    # Subtle 249 JPEG ringing sitting 1 px outside the mask on pure white paper
    crop[39, 44:76] = 249

    inpainter._generate_patch(
        Image.fromarray(crop), mask, 120, 120, seed=1, verbose=False
    )

    rim = seen["image"][0, :, 39, 44:76]
    assert float(rim.min()) == pytest.approx(1.0)
