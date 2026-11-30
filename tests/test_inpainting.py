import numpy as np
import pytest
import torch
from PIL import Image

from core.image.inpainting import (
    Fibo2Inpainter,
    Flux3KleinInpainter,
    FluxKleinInpainter,
    FluxKontextInpainter,
    LamaInpainter,
    QwenImage21Inpainter,
    make_flux_inpainter,
)
from core.image.ocr_detection import OutsideTextDetector
from utils.model_metadata import FLUX_SDCPP_INT8_CONVROT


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
    results = [((10, 10, 10, 30), 0.9), ((100, 100, 140, 120), 0.5)]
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


@pytest.mark.parametrize(
    ("method", "cls"),
    [
        ("flux_klein_4b", FluxKleinInpainter),
        ("flux3_klein", Flux3KleinInpainter),
        ("fibo2_edit_turbo", Fibo2Inpainter),
        ("qwen_image_2_1_turbo", QwenImage21Inpainter),
        ("lama_manga", LamaInpainter),
        ("flux_kontext", FluxKontextInpainter),
    ],
)
def test_make_flux_inpainter_dispatches_each_method(method, cls):
    assert type(_make(method)) is cls


@pytest.mark.parametrize(
    "method",
    [
        "flux_klein_4b",
        "flux3_klein",
        "fibo2_edit_turbo",
        "qwen_image_2_1_turbo",
        "lama_manga",
        "flux_kontext",
    ],
)
def test_every_model_takes_the_luminance_correction_setting(method):
    assert _make(method, luminance_correction=True).luminance_correction is True
    assert _make(method, luminance_correction=False).luminance_correction is False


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


@pytest.mark.parametrize(
    "method",
    ["flux_klein_4b", "flux3_klein", "fibo2_edit_turbo", "qwen_image_2_1_turbo"],
)
def test_multi_quant_sdnq_defaults_and_cache_options(method):
    default_inpainter = _make(method, backend="sdnq")
    assert default_inpainter.sdnq_quant == "4bit"
    assert default_inpainter._cache_options(False, None, None) == {"sdnq_quant": "4bit"}

    inpainter_8bit = _make(method, backend="sdnq", sdnq_quant="8bit")
    assert inpainter_8bit.sdnq_quant == "8bit"
    assert inpainter_8bit._cache_options(False, None, None) == {"sdnq_quant": "8bit"}


def test_single_quant_sdnq_model_ignores_stale_sdnq_quant():
    klein_9b = _make("flux_klein_9b", backend="sdnq", sdnq_quant="8bit")
    assert klein_9b.sdnq_quant == ""
    assert klein_9b._cache_options(False, None, None) == {}


def test_fibo_sdnq_inference_passes_expected_pipeline_kwargs():
    inpainter = _make(
        "fibo2_edit_turbo", backend="sdnq", sdnq_quant="8bit", num_inference_steps=6
    )
    seen = {}

    class FakeOut:
        def __init__(self):
            self.images = [Image.new("RGBA", (64, 64), (255, 255, 255, 255))]

    def fake_pipeline(**kwargs):
        seen.update(kwargs)
        return FakeOut()

    inpainter.pipeline = fake_pipeline
    src = Image.new("RGB", (64, 64), "black")
    out = inpainter._run_sdnq_inference(src, 64, 64, seed=42, verbose=False)

    assert out.mode == "RGB"
    assert seen["prompt"] == inpainter.PROMPT
    assert seen["image"] is src
    assert seen["width"] == 64
    assert seen["height"] == 64
    assert seen["num_inference_steps"] == 6
    assert seen["guidance_scale"] == 1.0
    assert seen["render_text_images"] is False
    assert seen["callback_on_step_end"] is not None
    assert isinstance(seen["generator"], torch.Generator)


def test_fibo_sdnq_loader_selects_repo_and_unloads_other_quant(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    loaded_repos = []
    offload_calls = []

    class FakePipe:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.transformer = object()
            self.text_encoder = object()
            self.vae = _DeviceRecorder()

        def enable_model_cpu_offload(self):
            offload_calls.append(("model_cpu_offload", self.repo_id))

    def fake_from_pretrained(repo_id, **kwargs):
        loaded_repos.append(repo_id)
        return FakePipe(repo_id)

    monkeypatch.setattr(
        diffusers.BriaFibo2Pipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(manager.models, ModelType.FIBO2_SDNQ_4BIT_PIPELINE, None)
    monkeypatch.setitem(manager.models, ModelType.FIBO2_SDNQ_8BIT_PIPELINE, None)

    pipe4 = manager.load_fibo2_sdnq(quant="4bit", low_vram=True)
    assert pipe4.repo_id == "OzzyGT/fibo_2_0_edit_turbo_sdnq_dynamic_4bit"
    assert manager.is_loaded(ModelType.FIBO2_SDNQ_4BIT_PIPELINE)
    assert ("group_offload", 2) in offload_calls

    pipe8 = manager.load_fibo2_sdnq(quant="8bit", low_vram=False)
    assert pipe8.repo_id == "OzzyGT/fibo_2_0_edit_turbo_sdnq_dynamic_8bit"
    assert manager.is_loaded(ModelType.FIBO2_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.FIBO2_SDNQ_4BIT_PIPELINE)
    assert ("model_cpu_offload", pipe8.repo_id) in offload_calls

    manager.unload_fibo2_models()
    assert not manager.is_loaded(ModelType.FIBO2_SDNQ_8BIT_PIPELINE)


def test_flux_klein_4b_sdnq_loader_handles_4bit_and_modular_8bit(monkeypatch):
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager
    from utils.exceptions import ModelError

    manager = get_model_manager()
    offload_calls = []
    modular_calls = []

    class FakeFlux2KleinPipe:
        def __init__(
            self,
            scheduler=None,
            vae=None,
            text_encoder=None,
            tokenizer=None,
            transformer=None,
            is_distilled=False,
            repo_id=None,
        ):
            self.scheduler = scheduler or object()
            self.vae = vae or object()
            self.text_encoder = text_encoder or object()
            self.tokenizer = tokenizer or object()
            self.transformer = transformer or object()
            self.is_distilled = is_distilled
            self.repo_id = repo_id

        @classmethod
        def from_pretrained(cls, repo_id, **kwargs):
            return cls(repo_id=repo_id, is_distilled=True)

        def enable_sequential_cpu_offload(self):
            offload_calls.append(("sequential", self.repo_id))

        def enable_model_cpu_offload(self):
            offload_calls.append(("model", self.repo_id))

    missing_component = False

    class FakeModular:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.config = types.SimpleNamespace(is_distilled=True)
            self.scheduler = None
            self.vae = None
            self.text_encoder = None
            self.tokenizer = None
            self.transformer = None

        def load_components(self, names=None, **kwargs):
            modular_calls.append((self.repo_id, list(names) if names else None, kwargs))
            self.scheduler = object()
            self.vae = object()
            self.text_encoder = object()
            self.tokenizer = object()
            self.transformer = None if missing_component else object()

    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", FakeFlux2KleinPipe)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(lambda repo_id, **kwargs: FakeModular(repo_id)),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, verbose=False: None
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE, None
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE, None
    )

    pipe4 = manager.load_flux_klein_4b(quant="4bit", low_vram=True)
    assert pipe4.repo_id == "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic"
    assert manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert ("sequential", pipe4.repo_id) in offload_calls

    pipe8 = manager.load_flux_klein_4b(quant="8bit", low_vram=False)
    assert isinstance(pipe8, FakeFlux2KleinPipe)
    assert pipe8.is_distilled is True
    assert manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert ("model", None) in offload_calls
    assert modular_calls == [
        (
            "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256",
            ["scheduler", "vae", "text_encoder", "tokenizer", "transformer"],
            {
                "dtype": manager.dtype,
                "cache_dir": manager._hf_cache_dir(manager.diffusers_cache_dir),
            },
        )
    ]

    manager.unload_flux_klein_models()
    assert not manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)

    missing_component = True
    with pytest.raises(ModelError, match="transformer"):
        manager.load_flux_klein_4b(quant="8bit", low_vram=False)


def test_flux3_klein_sdnq_loader_selects_repo_and_unloads_other_quant(monkeypatch):
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    loaded_repos = []
    offload_calls = []

    class FakeComponentsManager:
        def enable_auto_cpu_offload(self, device):
            offload_calls.append(("auto_cpu_offload", str(device)))

    class FakePipe:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.transformer = object()
            self.text_encoder = types.SimpleNamespace(
                model=types.SimpleNamespace(visual=object())
            )
            self.vae = _DeviceRecorder()

        def load_components(self, **kwargs):
            pass

    class FakeBlocks:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.sub_blocks = {"prompt_upsampler": object()}

        def init_pipeline(self, repo_id, components_manager=None):
            return FakePipe(repo_id)

    def fake_modular_from_pretrained(repo_id, **kwargs):
        loaded_repos.append(repo_id)
        return types.SimpleNamespace(blocks=FakeBlocks(repo_id))

    monkeypatch.setattr(diffusers, "ComponentsManager", FakeComponentsManager)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(fake_modular_from_pretrained),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE, None)
    monkeypatch.setitem(manager.models, ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE, None)

    pipe4 = manager.load_flux3_klein_sdnq(quant="4bit", low_vram=True)
    assert pipe4.repo_id == "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit"
    assert not hasattr(pipe4.text_encoder.model, "visual")
    assert manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert ("group_offload", 2) in offload_calls

    pipe8 = manager.load_flux3_klein_sdnq(quant="8bit", low_vram=False)
    assert pipe8.repo_id == "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit"
    assert manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert ("auto_cpu_offload", str(manager.device)) in offload_calls

    manager.unload_flux3_klein_models()
    assert not manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE)


def test_qwen_image_21_sdnq_loader_selects_repo_and_uses_texture_fix_vae_for_8bit(
    monkeypatch,
):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    vae_calls = []
    pipe_calls = []
    offload_calls = []

    class FakeVae(_DeviceRecorder):
        def __init__(self, label):
            super().__init__()
            self.label = label
            self.tiled = False

        def enable_tiling(self, **kwargs):
            self.tiled = True

    class FakePipe:
        def __init__(self, repo_id, vae=None):
            self.repo_id = repo_id
            self.transformer = object()
            self.text_encoder = object()
            self.vae = vae or FakeVae("bundled")

        def enable_model_cpu_offload(self):
            offload_calls.append(("model_cpu_offload", self.repo_id))

    texture_fix_vae = FakeVae("texture-fix")

    def fake_vae_from_pretrained(repo_id, **kwargs):
        vae_calls.append((repo_id, kwargs))
        return texture_fix_vae

    def fake_pipe_from_pretrained(repo_id, **kwargs):
        pipe_calls.append((repo_id, kwargs))
        return FakePipe(repo_id, vae=kwargs.get("vae"))

    monkeypatch.setattr(
        diffusers.AutoencoderKLQwenImage21,
        "from_pretrained",
        staticmethod(fake_vae_from_pretrained),
    )
    monkeypatch.setattr(
        diffusers.QwenImage21Pipeline,
        "from_pretrained",
        staticmethod(fake_pipe_from_pretrained),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(
        manager.models, ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE, None
    )
    monkeypatch.setitem(
        manager.models, ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE, None
    )

    pipe4 = manager.load_qwen_image_21_sdnq(quant="4bit", low_vram=True)
    assert (
        pipe4.repo_id
        == "SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256"
    )
    assert vae_calls == []
    assert "vae" not in pipe_calls[0][1]
    assert pipe4.vae.tiled is True
    assert manager.is_loaded(ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE)

    pipe8 = manager.load_qwen_image_21_sdnq(quant="8bit", low_vram=False)
    assert pipe8.repo_id == "OzzyGT/Qwen_Image_2_1_Turbo_sdnq_dynamic_8bit"
    assert pipe8.vae is texture_fix_vae
    assert vae_calls == [
        (
            "madebyollin/texture-fix-vae-for-qwen-image-2.1",
            {
                "dtype": manager.dtype,
                "cache_dir": manager._hf_cache_dir(manager.diffusers_cache_dir),
            },
        )
    ]
    assert pipe_calls[1][1]["vae"] is texture_fix_vae
    assert manager.is_loaded(ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE)
    assert ("model_cpu_offload", pipe8.repo_id) in offload_calls

    manager.unload_qwen_image_21_models()
    assert not manager.is_loaded(ModelType.QWEN_IMAGE_21_SDNQ_8BIT_PIPELINE)


@pytest.mark.parametrize(
    ("method", "loader_name"),
    [
        ("flux_klein_4b", "load_flux_klein_4b"),
        ("flux3_klein", "load_flux3_klein_sdnq"),
        ("fibo2_edit_turbo", "load_fibo2_sdnq"),
        ("qwen_image_2_1_turbo", "load_qwen_image_21_sdnq"),
    ],
)
def test_multi_quant_inpainters_forward_sdnq_quant_to_manager(
    monkeypatch, method, loader_name
):
    inpainter = _make(method, backend="sdnq", sdnq_quant="8bit", low_vram=False)
    seen = {}

    def fake_loader(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(inpainter.manager, loader_name, fake_loader)
    inpainter.load_models()

    assert seen["quant"] == "8bit"
    assert seen["low_vram"] is False


def test_new_models_default_to_their_own_quants():
    fibo = _make("fibo2_edit_turbo")
    assert fibo.sdcpp_diffusion_quant == FLUX_SDCPP_INT8_CONVROT
    assert fibo.sdcpp_text_encoder_quant == "Q4_K_XL"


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


def test_lama_checkpoint_loads_through_spandrel(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from spandrel.architectures.LaMa import LaMa

    from core.ml.model_manager import ModelType, get_model_manager

    # mayocream/lama-manga stores the generator's own keys ("model.1.ffc...")
    state_dict = {
        key.removeprefix("model."): tensor.contiguous()
        for key, tensor in LaMa(in_nc=4, out_nc=3).state_dict().items()
    }
    checkpoint = tmp_path / "lama-manga.safetensors"
    save_file(state_dict, str(checkpoint))
    manager = get_model_manager()
    monkeypatch.setattr(manager, "_ensure_hf_file", lambda *args, **kwargs: checkpoint)
    monkeypatch.setitem(manager.models, ModelType.LAMA_MANGA, None)

    model = manager.load_lama_manga()

    assert model.architecture.id == "LaMa"
    manager.unload_lama_manga()


class _DeviceRecorder:
    def __init__(self):
        self.moves = []

    def to(self, device):
        self.moves.append(str(device))
        return self


def test_parked_text_sam_returns_from_ram_without_reloading(monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    model = _DeviceRecorder()
    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "_ensure_hf_file", lambda *a, **k: pytest.fail())
    monkeypatch.setitem(manager.models, ModelType.TEXT_SAM, model)

    manager.park_text_sam()
    assert manager.load_text_sam() is model

    assert model.moves == ["cpu", "cuda"]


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

    inpainter.inpaint_mask(page, mask, seed=-1)

    assert calls == (["park", "load"] if parks else ["load"])


def test_parking_twice_moves_the_text_sam_once(monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    model = _DeviceRecorder()
    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setitem(manager.models, ModelType.TEXT_SAM, model)
    monkeypatch.setattr(manager, "_text_sam_parked", False)

    manager.park_text_sam()
    manager.park_text_sam()  # every diffusion job parks it
    manager.load_text_sam()
    manager.park_text_sam()

    assert model.moves == ["cpu", "cuda", "cpu"]
