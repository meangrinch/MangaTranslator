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
            self.transformer = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
            self.vae = _DeviceRecorder()

        def enable_model_cpu_offload(self):
            offload_calls.append(("model_cpu_offload", self.repo_id))

    def fake_from_pretrained(repo_id, **kwargs):
        loaded_repos.append(repo_id)
        return FakePipe(repo_id)

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
    monkeypatch.setattr(
        diffusers.BriaFibo2Pipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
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

    # Toggling low_vram reloads the same quant in the new mode
    pipe8_low = manager.load_fibo2_sdnq(quant="8bit", low_vram=True)
    assert pipe8_low is not pipe8
    assert offload_calls.count(("group_offload", 2)) == 2

    manager.unload_fibo2_models()
    assert not manager.is_loaded(ModelType.FIBO2_SDNQ_8BIT_PIPELINE)


def test_flux_kontext_sdnq_encodes_prompt_frees_te_and_places_dit_vae(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    offload_calls = []
    encode_calls = []

    class FakeKontextPipe:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.transformer = _DeviceRecorder()
            self.vae = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
            self.text_encoder_2 = _DeviceRecorder()
            self.tokenizer = object()
            self.tokenizer_2 = object()

        def encode_prompt(self, prompt, prompt_2=None, device=None):
            encode_calls.append((prompt, str(device), list(self.text_encoder_2.moves)))
            return torch.ones(1, 2, 4), torch.full((1, 4), 2.0), torch.zeros(2, 3)

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
    monkeypatch.setattr(
        diffusers.FluxKontextPipeline,
        "from_pretrained",
        staticmethod(lambda repo_id, **kwargs: FakeKontextPipe(repo_id)),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX_KONTEXT_SDNQ_PIPELINE, None)

    pipe_gpu = manager.load_flux_kontext_sdnq(low_vram=False, prompt="Remove text.")
    assert pipe_gpu.text_encoder is None
    assert pipe_gpu.text_encoder_2 is None
    assert pipe_gpu.tokenizer is None
    assert pipe_gpu.tokenizer_2 is None
    assert pipe_gpu.transformer.moves == ["cuda"]
    assert pipe_gpu.vae.moves == ["cuda"]
    assert offload_calls == []
    assert encode_calls == [("Remove text.", "cuda", ["cuda"])]
    embeds, pooled = manager.get_sdnq_prompt_embeds(
        ModelType.FLUX_KONTEXT_SDNQ_PIPELINE
    )
    assert embeds.device.type == "cpu"
    assert pooled.device.type == "cpu"

    # Switching to low_vram=True reloads and uses group offload for TE then DiT
    pipe_low = manager.load_flux_kontext_sdnq(low_vram=True, prompt="Remove text.")
    assert pipe_low is not pipe_gpu
    assert pipe_low.text_encoder is None
    assert pipe_low.text_encoder_2 is None
    assert pipe_low.transformer.moves == []
    assert pipe_low.vae.moves == ["cuda"]
    assert offload_calls == [("group_offload", 2), ("group_offload", 1)]

    manager.unload_flux_kontext_sdnq_models()
    assert not manager.is_loaded(ModelType.FLUX_KONTEXT_SDNQ_PIPELINE)
    assert manager.get_sdnq_prompt_embeds(ModelType.FLUX_KONTEXT_SDNQ_PIPELINE) is None


def test_flux_klein_4b_sdnq_loader_handles_4bit_and_modular_8bit(monkeypatch):
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager
    from utils.exceptions import ModelError

    manager = get_model_manager()
    offload_calls = []
    modular_calls = []
    encode_calls = []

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
            self.scheduler = scheduler
            self.vae = vae
            self.text_encoder = text_encoder
            self.tokenizer = tokenizer
            self.transformer = transformer
            self.is_distilled = is_distilled
            self.repo_id = repo_id

        @classmethod
        def from_pretrained(cls, repo_id, **kwargs):
            return cls(
                scheduler=object(),
                vae=_DeviceRecorder(),
                text_encoder=_DeviceRecorder(),
                tokenizer=object(),
                transformer=_DeviceRecorder(),
                repo_id=repo_id,
                is_distilled=True,
            )

        def encode_prompt(self, prompt, device=None):
            encode_calls.append((prompt, str(device)))
            return torch.ones(1, 3, 4), torch.zeros(3, 4)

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
            if "text_encoder" in names:
                self.text_encoder = _DeviceRecorder()
            if "tokenizer" in names:
                self.tokenizer = object()
            if "scheduler" in names:
                self.scheduler = object()
            if "vae" in names:
                self.vae = _DeviceRecorder()
            if "transformer" in names:
                self.transformer = None if missing_component else _DeviceRecorder()

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", FakeFlux2KleinPipe)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(lambda repo_id, **kwargs: FakeModular(repo_id)),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE, None
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE, None
    )

    pipe4 = manager.load_flux_klein_4b(quant="4bit", low_vram=True)
    assert pipe4.repo_id == "Disty0/FLUX.2-klein-4B-SDNQ-4bit-dynamic"
    assert pipe4.text_encoder is None
    assert pipe4.tokenizer is None
    assert pipe4.transformer.moves == []
    assert pipe4.vae.moves == ["cuda"]
    assert manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert offload_calls == [("group_offload", 1), ("group_offload", 1)]
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
        is not None
    )

    offload_calls.clear()
    pipe8 = manager.load_flux_klein_4b(quant="8bit", low_vram=False)
    assert isinstance(pipe8, FakeFlux2KleinPipe)
    assert pipe8.is_distilled is True
    assert pipe8.text_encoder is None
    assert pipe8.tokenizer is None
    assert pipe8.transformer.moves == ["cuda"]
    assert pipe8.vae.moves == ["cuda"]
    assert offload_calls == []
    assert manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
        is None
    )
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
        is not None
    )
    expected_kwargs = {
        "dtype": manager.dtype,
        "cache_dir": manager._hf_cache_dir(manager.diffusers_cache_dir),
    }
    assert modular_calls == [
        (
            "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256",
            ["text_encoder", "tokenizer"],
            expected_kwargs,
        ),
        (
            "SamuelTallet/FLUX.2-klein-4B-SDNQ-8bit-dynamic-hadamard256",
            ["scheduler", "vae", "transformer"],
            expected_kwargs,
        ),
    ]

    manager.unload_flux_klein_models()
    assert not manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
        is None
    )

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
    te_prompts = []

    init_calls = []

    class FakeFlux3ModularPipe:
        def __init__(
            self,
            blocks=None,
            pretrained_model_name_or_path=None,
            cache_dir=None,
        ):
            self.repo_id = pretrained_model_name_or_path
            self.cache_dir = cache_dir
            self.blocks = blocks
            if blocks is not None and not hasattr(blocks, "sub_blocks"):
                self.is_te = True
                self.text_encoder = _DeviceRecorder()
                self.text_encoder.model = types.SimpleNamespace(visual=object())
            else:
                self.is_te = False
                self.transformer = _DeviceRecorder()
                self.vae = _DeviceRecorder()
            if pretrained_model_name_or_path is not None and blocks is not None:
                init_calls.append(
                    (
                        "te" if self.is_te else "main",
                        pretrained_model_name_or_path,
                        cache_dir,
                    )
                )

        def load_components(self, **kwargs):
            pass

        def __call__(self, prompt=None, output=None):
            assert self.is_te
            assert not hasattr(self.text_encoder.model, "visual")
            te_prompts.append((self.repo_id, prompt, output))
            return torch.ones(1, 4, 8)

    class FakeBlocks:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.sub_blocks = {
                "prompt_upsampler": object(),
                "text_encoder": types.SimpleNamespace(name="text_encoder"),
            }

    def fake_modular_from_pretrained(repo_id, **kwargs):
        loaded_repos.append((repo_id, kwargs.get("cache_dir")))
        source = FakeFlux3ModularPipe()
        source.blocks = FakeBlocks(repo_id)
        return source

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(fake_modular_from_pretrained),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE, None)
    monkeypatch.setitem(manager.models, ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE, None)

    expected_cache_dir = manager._hf_cache_dir(manager.diffusers_cache_dir)
    pipe4 = manager.load_flux3_klein_sdnq(quant="4bit", low_vram=True)
    assert pipe4.repo_id == "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit"
    assert pipe4.cache_dir == expected_cache_dir
    assert "prompt_upsampler" not in pipe4.blocks.sub_blocks
    assert "text_encoder" not in pipe4.blocks.sub_blocks
    assert init_calls == [
        ("te", "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit", expected_cache_dir),
        ("main", "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit", expected_cache_dir),
    ]
    assert pipe4.transformer.moves == []
    assert pipe4.vae.moves == ["cuda"]
    assert manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert offload_calls == [("group_offload", 1), ("group_offload", 1)]
    embeds4 = manager.get_sdnq_prompt_embeds(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert embeds4 is not None and embeds4.device.type == "cpu"

    offload_calls.clear()
    pipe8 = manager.load_flux3_klein_sdnq(quant="8bit", low_vram=False)
    assert pipe8.repo_id == "OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit"
    assert pipe8.transformer.moves == ["cuda"]
    assert pipe8.vae.moves == ["cuda"]
    assert offload_calls == []
    assert manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE)
    assert not manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE) is None
    )
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE)
        is not None
    )
    assert len(te_prompts) == 2
    assert te_prompts[0][2] == "prompt_embeds"

    manager.unload_flux3_klein_models()
    assert not manager.is_loaded(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE)
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX3_KLEIN_SDNQ_8BIT_PIPELINE) is None
    )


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
            self.transformer = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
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

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.bfloat16)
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
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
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


def test_sdnq_loader_on_cpu_skips_gpu_placement_and_still_frees_te(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    offload_calls = []

    class FakeKontextPipe:
        def __init__(self, repo_id):
            self.repo_id = repo_id
            self.transformer = _DeviceRecorder()
            self.vae = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
            self.text_encoder_2 = _DeviceRecorder()
            self.tokenizer = object()
            self.tokenizer_2 = object()

        def encode_prompt(self, prompt, prompt_2=None, device=None):
            return torch.ones(1, 2, 4), torch.ones(1, 4), torch.zeros(2, 3)

    monkeypatch.setattr(manager, "device", torch.device("cpu"))
    monkeypatch.setattr(manager, "dtype", torch.float32)
    monkeypatch.setattr(
        diffusers.FluxKontextPipeline,
        "from_pretrained",
        staticmethod(lambda repo_id, **kwargs: FakeKontextPipe(repo_id)),
    )
    monkeypatch.setattr(
        manager, "_apply_sdnq_options", lambda models, dtype=None, verbose=False: None
    )
    monkeypatch.setattr(
        manager,
        "_group_offload",
        lambda *modules: offload_calls.append(("group_offload", len(modules))),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX_KONTEXT_SDNQ_PIPELINE, None)

    pipe = manager.load_flux_kontext_sdnq(low_vram=True)
    assert pipe.text_encoder is None
    assert pipe.text_encoder_2 is None
    assert pipe.transformer.moves == []
    assert pipe.vae.moves == []
    assert offload_calls == []
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KONTEXT_SDNQ_PIPELINE) is not None
    )
    manager.unload_flux_kontext_sdnq_models()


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
    if method in ("flux_klein_4b", "flux3_klein"):
        assert seen["prompt"] == inpainter.PROMPT


def test_text_only_sdnq_inpainters_reuse_manager_prompt_embeds(monkeypatch):
    from core.ml.model_manager import ModelType

    # Flux.1 Kontext SDNQ uses cached (prompt_embeds, pooled_prompt_embeds) without calling encode_prompt
    kontext = _make("flux_kontext", backend="sdnq", low_vram=False)
    kontext_seen = {}

    def fake_kontext_pipe(**kwargs):
        kontext_seen.update(kwargs)
        return type("Out", (), {"images": [torch.zeros(3, 16, 16)]})()

    kontext.pipeline = fake_kontext_pipe
    monkeypatch.setitem(
        kontext.manager._sdnq_prompt_embeds,
        ModelType.FLUX_KONTEXT_SDNQ_PIPELINE,
        (torch.ones(1, 2, 4), torch.full((1, 4), 3.0)),
    )
    kontext._generate_patch(Image.new("RGB", (16, 16)), 16, 16, seed=1, verbose=False)
    assert torch.equal(kontext_seen["prompt_embeds"], torch.ones(1, 2, 4))
    assert torch.equal(kontext_seen["pooled_prompt_embeds"], torch.full((1, 4), 3.0))

    # Flux.2 Klein 4B SDNQ uses cached prompt_embeds without calling encode_prompt
    klein = _make("flux_klein_4b", backend="sdnq", sdnq_quant="8bit", low_vram=False)
    klein_seen = {}

    def fake_klein_pipe(**kwargs):
        klein_seen.update(kwargs)
        return type("Out", (), {"images": [Image.new("RGB", (16, 16))]})()

    klein.pipeline = fake_klein_pipe
    monkeypatch.setitem(
        klein.manager._sdnq_prompt_embeds,
        ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE,
        torch.full((1, 3, 4), 2.0),
    )
    klein._run_sdnq_inference(Image.new("RGB", (16, 16)), 16, 16, seed=1, verbose=False)
    assert torch.equal(klein_seen["prompt_embeds"], torch.full((1, 3, 4), 2.0))
    assert "pooled_prompt_embeds" not in klein_seen

    # Flux.3 Image Klein SDNQ passes prompt_embeds (not prompt) when cached on manager
    flux3 = _make("flux3_klein", backend="sdnq", sdnq_quant="4bit", low_vram=False)
    flux3_seen = {}

    def fake_flux3_pipe(**kwargs):
        flux3_seen.update(kwargs)
        return [Image.new("RGB", (16, 16))]

    flux3.pipeline = fake_flux3_pipe
    monkeypatch.setitem(
        flux3.manager._sdnq_prompt_embeds,
        ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE,
        torch.full((1, 4, 8), 5.0),
    )
    flux3._run_sdnq_inference(Image.new("RGB", (16, 16)), 16, 16, seed=1, verbose=False)
    assert torch.equal(flux3_seen["prompt_embeds"], torch.full((1, 4, 8), 5.0))
    assert "prompt" not in flux3_seen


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


def test_sdnq_low_vram_defaults_to_false_across_config_ui_and_cli(monkeypatch):
    import argparse

    import main
    from core.config import OutsideTextConfig
    from ui.settings_manager import DEFAULT_SETTINGS
    from ui.ui_models import UIConfigState, UIOutsideTextSettings

    assert OutsideTextConfig().sdnq_low_vram is False
    assert UIOutsideTextSettings().sdnq_low_vram is False
    assert DEFAULT_SETTINGS["outside_text_sdnq_low_vram"] is False
    assert UIConfigState.from_dict({}).outside_text.sdnq_low_vram is False

    captured = {}
    real_parse_args = argparse.ArgumentParser.parse_args

    def capture_parser(self, *args, **kwargs):
        captured["parser"] = self
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture_parser)
    with pytest.raises(SystemExit):
        main.main()
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", real_parse_args)

    parser = captured["parser"]
    assert parser.parse_args(["--input", "page.png"]).osb_sdnq_low_vram is False
    assert (
        parser.parse_args(
            ["--input", "page.png", "--osb-sdnq-low-vram"]
        ).osb_sdnq_low_vram
        is True
    )


class _FakeVae(_DeviceRecorder):
    """Minimal VAE recorder that verifies input dtypes on encode/decode."""

    def __init__(self):
        super().__init__()
        self.encode_dtypes = []
        self.decode_dtypes = []

    def encode(self, x, *args, **kwargs):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from diffusers.models.modeling_outputs import AutoencoderKLOutput

        self.encode_dtypes.append(x.dtype)
        params = torch.zeros(
            x.shape[0],
            4,
            max(1, x.shape[2] // 2),
            max(1, x.shape[3] // 2),
            dtype=x.dtype,
        )
        return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(params))

    def decode(self, z, *args, **kwargs):
        self.decode_dtypes.append(z.dtype)
        return (torch.zeros_like(z),)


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


def test_fp16_flux_kontext_sdnq_uses_fp32_vae_with_fp16_boundary(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    seen_kwargs = {}
    sdnq_calls = []

    class FakeKontextPipe:
        def __init__(self):
            self.transformer = _DeviceRecorder()
            self.vae = _FakeVae()
            self.text_encoder = _DeviceRecorder()
            self.text_encoder_2 = _DeviceRecorder()
            self.tokenizer = object()
            self.tokenizer_2 = object()

        def encode_prompt(self, prompt, prompt_2=None, device=None):
            return (
                torch.ones(1, 2, 4, dtype=torch.float16),
                torch.ones(1, 4, dtype=torch.float16),
                torch.zeros(2, 3),
            )

    def fake_from_pretrained(repo_id, **kwargs):
        seen_kwargs.update(kwargs)
        return FakeKontextPipe()

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(
        diffusers.FluxKontextPipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager,
        "_apply_sdnq_options",
        lambda models, dtype=None, verbose=False: sdnq_calls.append(
            (len(models), dtype)
        ),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX_KONTEXT_SDNQ_PIPELINE, None)

    pipe = manager.load_flux_kontext_sdnq(low_vram=False, prompt="Remove text.")
    assert seen_kwargs["dtype"] == {"vae": torch.float32, "default": torch.float16}

    enc_out = pipe.vae.encode(torch.ones(1, 3, 8, 8, dtype=torch.float16))
    assert pipe.vae.encode_dtypes == [torch.float32]
    assert enc_out.latent_dist.mode().dtype == torch.float16
    assert enc_out.latent_dist.sample().dtype == torch.float16

    dec_out = pipe.vae.decode(torch.ones(1, 16, 4, 4, dtype=torch.float16))
    assert pipe.vae.decode_dtypes == [torch.float32]
    assert dec_out[0].dtype == torch.float32

    manager.unload_flux_kontext_sdnq_models()


def test_fp16_flux_kontext_nunchaku_uses_fp32_vae_with_fp16_boundary(monkeypatch):
    import sys
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    seen_kwargs = {}

    class FakeNunchakuPipe:
        def __init__(self):
            self.vae = _FakeVae()

        def to(self, device):
            return self

    def fake_from_pretrained(repo_id, **kwargs):
        seen_kwargs.update(kwargs)
        return FakeNunchakuPipe()

    fake_nunchaku = types.ModuleType("nunchaku")
    fake_caching = types.ModuleType("nunchaku.caching")
    fake_adapters = types.ModuleType("nunchaku.caching.diffusers_adapters")
    fake_adapters.apply_cache_on_pipe = lambda pipe, residual_diff_threshold=0.0: None
    fake_models = types.ModuleType("nunchaku.models")
    fake_te_mod = types.ModuleType("nunchaku.models.text_encoders")
    fake_t5_mod = types.ModuleType("nunchaku.models.text_encoders.t5_encoder")
    fake_t5_mod.NunchakuT5EncoderModel = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: object()
    )
    fake_tr_mod = types.ModuleType("nunchaku.models.transformers")
    fake_tr_flux = types.ModuleType("nunchaku.models.transformers.transformer_flux")
    fake_tr_flux.NunchakuFluxTransformer2dModel = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: object()
    )
    fake_utils = types.ModuleType("nunchaku.utils")
    fake_utils.get_precision = lambda: "int4"

    for name, mod in {
        "nunchaku": fake_nunchaku,
        "nunchaku.caching": fake_caching,
        "nunchaku.caching.diffusers_adapters": fake_adapters,
        "nunchaku.models": fake_models,
        "nunchaku.models.text_encoders": fake_te_mod,
        "nunchaku.models.text_encoders.t5_encoder": fake_t5_mod,
        "nunchaku.models.transformers": fake_tr_mod,
        "nunchaku.models.transformers.transformer_flux": fake_tr_flux,
        "nunchaku.utils": fake_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(manager, "_ensure_hf_file", lambda *a, **k: a[2])
    monkeypatch.setattr(
        diffusers.FluxKontextPipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX_PIPELINE, None)
    monkeypatch.setitem(manager.models, ModelType.FLUX_TRANSFORMER, None)
    monkeypatch.setitem(manager.models, ModelType.FLUX_TEXT_ENCODER, None)

    _, _, pipe = manager.load_flux_models()
    assert seen_kwargs["dtype"] == {"vae": torch.float32, "default": torch.float16}

    enc_out = pipe.vae.encode(torch.ones(1, 3, 8, 8, dtype=torch.float16))
    assert pipe.vae.encode_dtypes == [torch.float32]
    assert enc_out.latent_dist.mode().dtype == torch.float16
    pipe.vae.decode(torch.ones(1, 16, 4, 4, dtype=torch.float16))
    assert pipe.vae.decode_dtypes == [torch.float32]

    manager.unload_flux_kontext_models()


def test_fp16_flux_klein_uses_fp32_qwen3_te_and_vae_and_casts_cached_embeds(
    monkeypatch,
):
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    from_pretrained_kwargs = []
    modular_calls = []
    sdnq_calls = []

    class FakeFlux2KleinPipe:
        def __init__(
            self,
            scheduler=None,
            vae=None,
            text_encoder=None,
            tokenizer=None,
            transformer=None,
            is_distilled=False,
        ):
            self.scheduler = scheduler
            self.vae = vae
            self.text_encoder = text_encoder
            self.tokenizer = tokenizer
            self.transformer = transformer
            self.is_distilled = is_distilled

        @classmethod
        def from_pretrained(cls, repo_id, **kwargs):
            from_pretrained_kwargs.append((repo_id, kwargs))
            return cls(
                scheduler=object(),
                vae=_FakeVae(),
                text_encoder=_DeviceRecorder(),
                tokenizer=object(),
                transformer=_DeviceRecorder(),
                is_distilled=True,
            )

        def encode_prompt(self, prompt, device=None):
            return torch.ones(1, 3, 4, dtype=torch.float32), torch.zeros(3, 4)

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
            modular_calls.append((list(names), kwargs))
            if "text_encoder" in names:
                self.text_encoder = _DeviceRecorder()
            if "tokenizer" in names:
                self.tokenizer = object()
            if "scheduler" in names:
                self.scheduler = object()
            if "vae" in names:
                self.vae = _FakeVae()
            if "transformer" in names:
                self.transformer = _DeviceRecorder()

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", FakeFlux2KleinPipe)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(lambda repo_id, **kwargs: FakeModular(repo_id)),
    )
    monkeypatch.setattr(
        manager,
        "_apply_sdnq_options",
        lambda models, dtype=None, verbose=False: sdnq_calls.append(
            (len(models), dtype)
        ),
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE, None
    )
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE, None
    )

    # Non-modular 4-bit path
    manager.load_flux_klein_4b(quant="4bit", low_vram=False)
    assert from_pretrained_kwargs[0][1]["dtype"] == {
        "text_encoder": torch.float32,
        "vae": torch.float32,
        "default": torch.float16,
    }
    assert sdnq_calls == [(1, torch.float32), (1, torch.float16)]
    embeds4 = manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert embeds4.dtype == torch.float16

    # Modular 8-bit path
    sdnq_calls.clear()
    manager.load_flux_klein_4b(quant="8bit", low_vram=False)
    assert modular_calls[0][0] == ["text_encoder", "tokenizer"]
    assert modular_calls[0][1]["dtype"] == torch.float32
    assert modular_calls[1][0] == ["scheduler", "vae", "transformer"]
    assert modular_calls[1][1]["dtype"] == {
        "vae": torch.float32,
        "default": torch.float16,
    }
    assert sdnq_calls == [(1, torch.float32), (1, torch.float16)]
    embeds8 = manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_8BIT_PIPELINE)
    assert embeds8.dtype == torch.float16

    manager.unload_flux_klein_models()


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


def test_fp16_flux3_klein_forces_full_pipeline_to_fp32(monkeypatch):
    import types

    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    load_dtypes = []
    sdnq_calls = []

    class FakeFlux3ModularPipe:
        def __init__(
            self,
            blocks=None,
            pretrained_model_name_or_path=None,
            cache_dir=None,
        ):
            self.blocks = blocks
            self.is_te = blocks is not None and not hasattr(blocks, "sub_blocks")
            if self.is_te:
                self.text_encoder = _DeviceRecorder()
                self.text_encoder.model = types.SimpleNamespace(visual=object())
            else:
                self.transformer = _DeviceRecorder()
                self.vae = _FakeVae()

        def load_components(self, **kwargs):
            load_dtypes.append(("te" if self.is_te else "main", kwargs["dtype"]))

        def __call__(self, prompt=None, output=None):
            return torch.ones(1, 4, 8, dtype=torch.float32)

    class FakeBlocks:
        def __init__(self):
            self.sub_blocks = {
                "prompt_upsampler": object(),
                "text_encoder": types.SimpleNamespace(name="text_encoder"),
            }

    def fake_from_pretrained(repo_id, **kwargs):
        source = FakeFlux3ModularPipe()
        source.blocks = FakeBlocks()
        return source

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(
        diffusers.ModularPipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager,
        "_apply_sdnq_options",
        lambda models, dtype=None, verbose=False: sdnq_calls.append(
            (len(models), dtype)
        ),
    )
    monkeypatch.setitem(manager.models, ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE, None)

    manager.load_flux3_klein_sdnq(quant="4bit", low_vram=False)
    assert load_dtypes == [("te", torch.float32), ("main", torch.float32)]
    assert sdnq_calls == [(1, torch.float32), (1, torch.float32)]
    embeds = manager.get_sdnq_prompt_embeds(ModelType.FLUX3_KLEIN_SDNQ_4BIT_PIPELINE)
    assert embeds.dtype == torch.float32

    manager.unload_flux3_klein_models()


def test_fp16_fibo2_uses_fp32_qwen3_te_and_vae_and_casts_prompt_embeds(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    seen_kwargs = {}
    sdnq_calls = []

    class FakeFiboPipe:
        def __init__(self):
            self.transformer = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
            self.vae = _FakeVae()

        def enable_model_cpu_offload(self):
            pass

        def encode_prompt(self, *args, **kwargs):
            return (
                torch.ones(1, 6, 4, 8, dtype=torch.float32),
                torch.ones(1, 4, dtype=torch.bool),
            )

    def fake_from_pretrained(repo_id, **kwargs):
        seen_kwargs.update(kwargs)
        return FakeFiboPipe()

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(
        diffusers.BriaFibo2Pipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager,
        "_apply_sdnq_options",
        lambda models, dtype=None, verbose=False: sdnq_calls.append(
            (len(models), dtype)
        ),
    )
    monkeypatch.setitem(manager.models, ModelType.FIBO2_SDNQ_4BIT_PIPELINE, None)

    pipe = manager.load_fibo2_sdnq(quant="4bit", low_vram=False)
    assert seen_kwargs["dtype"] == {
        "text_encoder": torch.float32,
        "vae": torch.float32,
        "default": torch.float16,
    }
    assert sdnq_calls == [(1, torch.float32), (1, torch.float16)]

    embeds, mask = pipe.encode_prompt("erase text")
    assert embeds.dtype == torch.float16
    assert mask.dtype == torch.bool

    # BriaFibo2Pipeline casts VAE inputs to vae.dtype natively; vae should not be monkeypatched
    assert pipe.vae.encode.__func__ is _FakeVae.encode
    assert pipe.vae.decode.__func__ is _FakeVae.decode

    manager.unload_fibo2_models()


def test_fp16_qwen_image_21_uses_fp32_qwen3_te_and_casts_prompt_embeds(monkeypatch):
    import diffusers

    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    seen_kwargs = {}
    sdnq_calls = []

    class FakeQwenPipe:
        def __init__(self):
            self.transformer = _DeviceRecorder()
            self.text_encoder = _DeviceRecorder()
            self.vae = _FakeVae()

        def enable_model_cpu_offload(self):
            pass

        def encode_prompt(self, *args, **kwargs):
            return (
                torch.ones(1, 4, 8, dtype=torch.float32),
                torch.ones(1, 4, dtype=torch.long),
                torch.zeros(1, 4, dtype=torch.bool),
            )

    def fake_from_pretrained(repo_id, **kwargs):
        seen_kwargs.update(kwargs)
        return FakeQwenPipe()

    monkeypatch.setattr(manager, "device", torch.device("cuda"))
    monkeypatch.setattr(manager, "dtype", torch.float16)
    monkeypatch.setattr(
        diffusers.QwenImage21Pipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        manager,
        "_apply_sdnq_options",
        lambda models, dtype=None, verbose=False: sdnq_calls.append(
            (len(models), dtype)
        ),
    )
    monkeypatch.setitem(
        manager.models, ModelType.QWEN_IMAGE_21_SDNQ_4BIT_PIPELINE, None
    )

    pipe = manager.load_qwen_image_21_sdnq(quant="4bit", low_vram=False)
    assert seen_kwargs["dtype"] == {
        "text_encoder": torch.float32,
        "default": torch.float16,
    }
    assert sdnq_calls == [(1, torch.float32), (1, torch.float16)]

    embeds, mask, img_mask = pipe.encode_prompt("erase text")
    assert embeds.dtype == torch.float16
    assert mask.dtype == torch.long
    assert img_mask.dtype == torch.bool

    manager.unload_qwen_image_21_models()


def test_baberu_ocr_falls_back_to_fp32_on_fp16_cuda(tmp_path, monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    seen_dtypes = []

    # Minimal stub modules that ModelManager.get_baberu_ocr imports from disk
    (tmp_path / "configuration_baberu.py").write_text(
        "class BaberuOCRConfig:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path):\n"
        "        return cls()\n",
        encoding="utf-8",
    )
    (tmp_path / "modeling_baberu.py").write_text(
        "class AutoConfig:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *a, **k):\n"
        "        return None\n"
        "SEEN = []\n"
        "class BaberuOCRModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, config=None, dtype=None):\n"
        "        SEEN.append(dtype)\n"
        "        return cls()\n"
        "    def to(self, device=None, dtype=None):\n"
        "        return self\n"
        "    def eval(self):\n"
        "        return self\n",
        encoding="utf-8",
    )
    (tmp_path / "tokenization_baberu.py").write_text(
        "class BaberuTokenizer:\n"
        "    vocab_size = 2\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path):\n"
        "        return cls()\n"
        "    def decode(self, ids, skip_special_tokens=False):\n"
        "        return 'a'\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(manager, "load_baberu_ocr", lambda verbose=False: tmp_path)
    monkeypatch.setattr(manager, "device", torch.device("cuda"))

    import sys

    for mgr_dtype, expected in [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ]:
        monkeypatch.setattr(manager, "dtype", mgr_dtype)
        monkeypatch.setitem(manager.models, ModelType.BABERU_OCR, None)
        manager.get_baberu_ocr()
        seen_dtypes.append(sys.modules["modeling_baberu"].SEEN[-1])
        manager.unload_model(ModelType.BABERU_OCR, force_gc=False)

    assert seen_dtypes == [torch.float32, torch.bfloat16]


def test_unload_all_clears_cached_prompt_embeds_and_state(monkeypatch):
    from core.ml.model_manager import ModelType, get_model_manager

    manager = get_model_manager()
    monkeypatch.setattr(manager, "shutdown_sdcpp_servers", lambda verbose=False: None)
    monkeypatch.setitem(
        manager.models, ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE, object()
    )
    monkeypatch.setitem(
        manager._sdnq_load_state,
        ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE,
        (False, "erase"),
    )
    monkeypatch.setitem(
        manager._sdnq_prompt_embeds,
        ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE,
        torch.ones(1, 2, 4),
    )
    monkeypatch.setattr(manager, "_text_sam_parked", True)

    manager.unload_all()

    assert not manager.is_loaded(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
    assert manager._sdnq_load_state == {}
    assert manager._sdnq_prompt_embeds == {}
    assert (
        manager.get_sdnq_prompt_embeds(ModelType.FLUX_KLEIN_4B_SDNQ_4BIT_PIPELINE)
        is None
    )
    assert manager._text_sam_parked is False
