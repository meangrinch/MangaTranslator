import re

import gradio as gr
import pytest
import torch

from ui import callbacks, layout


def _unpacked_count(fn, *args) -> int:
    """Number of values `fn` unpacks from its positional args, read from the error."""
    with pytest.raises(ValueError, match="expected") as excinfo:
        fn(*args)
    return int(re.search(r"expected (\d+)", str(excinfo.value)).group(1))


def test_positional_ui_wiring_matches_the_callbacks(tmp_path):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    events = {}
    for dep in app.fns.values():
        fn = getattr(dep.fn, "func", dep.fn)
        events.setdefault(getattr(fn, "__name__", ""), dep)

    settings_count = _unpacked_count(callbacks._build_ui_state_from_args, (), False)
    assert len(events["handle_translate_click"].inputs) == 1 + settings_count
    assert len(events["handle_batch_click"].inputs) == 2 + settings_count
    assert len(events["handle_save_config_click"].inputs) == _unpacked_count(
        callbacks.handle_save_config_click
    )
    assert len(events["handle_reset_defaults_click"].outputs) == len(
        callbacks.handle_reset_defaults_click(tmp_path)
    )


def test_reset_defaults_sends_choices_with_every_choice_radio_value(tmp_path):
    """Gradio validates a Radio against the session's last-sent choices, so a reset
    that sends a value without choices fails on the next event that reads it."""
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    reset = next(
        dep
        for dep in app.fns.values()
        if getattr(getattr(dep.fn, "func", dep.fn), "__name__", "")
        == "handle_reset_defaults_click"
    )
    updates = callbacks.handle_reset_defaults_click(tmp_path)

    model_dependent_radios = {
        "reasoning_effort_dropdown",
        "effort_dropdown",
        "verbosity_dropdown",
        "image_detail_dropdown",
        "media_resolution_bubbles_dropdown",
        "media_resolution_context_dropdown",
    }
    checked = set()
    for component, update in zip(reset.outputs, updates, strict=True):
        if component.elem_id not in model_dependent_radios:
            continue
        checked.add(component.elem_id)
        if update.get("value") is None:
            continue
        assert "choices" in update, component.elem_id
        choice_values = [c[1] if isinstance(c, tuple) else c for c in update["choices"]]
        assert update["value"] in choice_values, component.elem_id
    assert checked == model_dependent_radios


def test_reset_defaults_keeps_valid_choices_for_all_inpainting_radios(tmp_path):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    reset = next(
        dep
        for dep in app.fns.values()
        if getattr(getattr(dep.fn, "func", dep.fn), "__name__", "")
        == "handle_reset_defaults_click"
    )
    updates = callbacks.handle_reset_defaults_click(tmp_path)

    inpainting_radio_labels = {
        "Backend",
        "SDNQ Quant",
        "Diffusion Model Quant",
        "Text Encoder Model Quant",
    }
    checked = set()
    for component, update in zip(reset.outputs, updates, strict=True):
        if not isinstance(component, gr.Radio):
            continue
        if component.label not in inpainting_radio_labels:
            continue
        checked.add(component.label)
        assert isinstance(update, dict) and "choices" in update, component.label
        choice_values = [c[1] if isinstance(c, tuple) else c for c in update["choices"]]
        assert update["value"] in choice_values, component.label
    assert checked == inpainting_radio_labels


INPAINTING_METHODS = (
    "flux_klein_9b",
    "flux_klein_4b",
    "flux_kontext",
    "flux3_klein",
    "fibo2_edit_turbo",
    "qwen_image_2_1_turbo",
    "lama_manga",
    "opencv",
    "none",
)


@pytest.mark.parametrize("method", INPAINTING_METHODS)
def test_inpainting_method_change_keeps_radio_values_in_their_choices(tmp_path, method):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )

    # Start from settings another method left behind
    updates = handler(
        method, "nunchaku", "8bit", "INT8-ConvRot", "Q4_K_XL", 4, False, True
    )

    backend, _, sdnq_quant, _, diffusion, text_encoder, steps, *_ = updates
    for radio in (backend, sdnq_quant, diffusion, text_encoder):
        assert radio["value"] in [value for _, value in radio["choices"]]
    assert sdnq_quant["visible"] is (
        method
        in ("flux_klein_4b", "flux3_klein", "fibo2_edit_turbo", "qwen_image_2_1_turbo")
    )
    assert steps["value"] <= steps["maximum"]
    has_backend = method not in ("lama_manga", "opencv", "none")
    assert backend["visible"] is has_backend
    assert steps["visible"] is has_backend
    assert steps["interactive"] is (has_backend and method != "qwen_image_2_1_turbo")


@pytest.mark.parametrize("method", INPAINTING_METHODS)
@pytest.mark.parametrize("group_regions", [True, False])
def test_luminance_correction_is_offered_for_every_model(
    tmp_path, method, group_regions
):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )

    luminance = handler(method, "sdcpp", "4bit", "", "", 4, group_regions, True)[7]

    uses_model = method not in ("opencv", "none")
    assert luminance["visible"] is uses_model
    assert luminance["interactive"] is (uses_model and not group_regions)


@pytest.mark.parametrize("method", INPAINTING_METHODS)
@pytest.mark.parametrize("text_segmentation", [True, False])
@pytest.mark.parametrize("saved_choice", [True, False])
def test_preserve_art_is_offered_for_every_model_but_lama(
    tmp_path, monkeypatch, method, text_segmentation, saved_choice
):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )

    monkeypatch.setattr(
        layout.settings_manager,
        "get_saved_settings",
        lambda: {"outside_text_flux_preserve_art": saved_choice},
    )

    preserve = handler(method, "sdcpp", "4bit", "", "", 4, False, text_segmentation)[10]
    toggled = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_preserve_art_interactivity"
    )(text_segmentation, method)

    uses_model = method not in ("opencv", "none")
    offered = uses_model and method != "lama_manga" and text_segmentation
    assert preserve["visible"] is uses_model
    assert preserve["interactive"] is offered
    assert toggled["interactive"] is offered
    # Restored from saved config when enabled; while disabled, shows whether the
    # art is kept anyway (LaMa erases only the letters the segmentation finds)
    lama_keeps_art = method == "lama_manga" and text_segmentation
    expected = (offered and saved_choice) or lama_keeps_art
    assert preserve["value"] is expected
    assert toggled["value"] is expected


def test_a_forced_backend_does_not_replace_the_saved_choice(tmp_path):
    """Fibo forces sd.cpp's INT8-ConvRot and non-Kontext forces nunchaku -> sdnq;
    the user's saved backend and quant choices must survive switching methods."""
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    dep = next(
        dep
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_inpainting_controls"
    )
    assert not any(isinstance(block, gr.State) for block in dep.outputs)

    fibo = dep.fn(
        "fibo2_edit_turbo", "nunchaku", "8bit", "Q6_K", "Q6_K_XL", 4, False, True
    )
    assert fibo[0]["value"] == "sdnq"
    assert fibo[2]["visible"] is True
    assert fibo[2]["value"] == "8bit"
    assert fibo[4]["value"] == "INT8-ConvRot"

    kontext = dep.fn(
        "flux_kontext", "nunchaku", "8bit", "Q6_K", "Q6_K_XL", 4, False, True
    )
    assert kontext[0]["value"] == "nunchaku"
    assert kontext[2]["visible"] is False
    assert kontext[4]["value"] == "Q6_K"


def test_backend_change_toggles_sdnq_quant_visibility(tmp_path):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_flux_backend_controls"
    )

    for method in (
        "flux_klein_4b",
        "flux3_klein",
        "fibo2_edit_turbo",
        "qwen_image_2_1_turbo",
    ):
        sdnq = handler("sdnq", method, "8bit", "Q4_K_XL")
        assert sdnq[3]["visible"] is True
        assert sdnq[3]["value"] == "8bit"

        sdcpp = handler("sdcpp", method, "8bit", "Q4_K_XL")
        assert sdcpp[3]["visible"] is False

    for single_quant_method in ("flux_klein_9b", "flux_kontext"):
        single = handler("sdnq", single_quant_method, "8bit", "Q4_K_XL")
        assert single[3]["visible"] is False


def test_backend_and_quant_radios_store_only_user_choices(tmp_path):
    """Gradio fires .change for programmatic updates too, which would store forced values."""
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    radio_ids = {
        block_id
        for block_id, block in app.blocks.items()
        if getattr(block, "label", None)
        in (
            "Backend",
            "SDNQ Quant",
            "Diffusion Model Quant",
            "Text Encoder Model Quant",
        )
    }
    assert len(radio_ids) == 4

    events = [
        event
        for dep in app.fns.values()
        for block_id, event in dep.targets
        if block_id in radio_ids
    ]
    assert events
    assert set(events) == {"input"}


@pytest.mark.parametrize("text_free_only", [False, True])
@pytest.mark.parametrize("text_segmentation", [True, False])
@pytest.mark.parametrize("saved_choice", [True, False])
def test_missed_text_recovery_needs_text_segmentation_and_not_caption_boxes_only(
    tmp_path, monkeypatch, text_free_only, text_segmentation, saved_choice
):
    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    handler = next(
        dep.fn
        for dep in app.fns.values()
        if getattr(dep.fn, "__name__", "") == "_update_recovery_interactivity"
    )

    monkeypatch.setattr(
        layout.settings_manager,
        "get_saved_settings",
        lambda: {"outside_text_osb_recover_missed_text": saved_choice},
    )

    update = handler(text_free_only, text_segmentation)
    offered = text_segmentation and not text_free_only
    assert update["interactive"] is offered
    # Forced off while disabled, restored from saved config when enabled
    assert update["value"] is (offered and saved_choice)


def test_saved_yolo_seg_model_migrates_to_rfdetr(tmp_path, monkeypatch):
    import json

    from ui import settings_manager

    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"seg_model": "yolo"}), encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    loaded = settings_manager.get_saved_settings()
    assert loaded["seg_model"] == "rfdetr"
    assert loaded["confidence"] == 0.45
    assert loaded["panel_confidence"] == 0.45
    assert loaded["outside_text_osb_confidence"] == 0.45


def test_auto_font_size_scale_slider_follows_auto_font_size_toggle_and_reset(
    tmp_path, monkeypatch
):
    import json

    from ui import settings_manager

    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"auto_font_size": False}), encoding="utf-8")
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    checkbox = next(
        block
        for block in app.blocks.values()
        if isinstance(block, gr.Checkbox) and block.label == "Auto Font Size"
    )
    slider = next(
        block
        for block in app.blocks.values()
        if isinstance(block, gr.Slider) and block.label == "Auto Font Size Scale"
    )

    assert slider.minimum == 1.0
    assert slider.maximum == 1.5
    assert slider.step == 0.05
    assert slider.value == 1.0
    assert slider.visible is False

    toggle_dep = next(
        dep
        for dep in app.fns.values()
        if dep.inputs == [checkbox] and dep.outputs == [slider]
    )
    assert toggle_dep.fn(True)["visible"] is True
    assert toggle_dep.fn(False)["visible"] is False

    reset_dep = next(
        dep
        for dep in app.fns.values()
        if getattr(getattr(dep.fn, "func", dep.fn), "__name__", "")
        == "handle_reset_defaults_click"
    )
    updates = callbacks.handle_reset_defaults_click(tmp_path)
    slider_reset = next(
        update
        for component, update in zip(reset_dep.outputs, updates, strict=True)
        if component is slider
    )
    assert slider_reset["value"] == 1.0
    assert slider_reset["visible"] is True


def _ancestor_labels(block):
    labels = []
    parent = getattr(block, "parent", None)
    while parent is not None:
        label = getattr(parent, "label", None)
        if label is not None:
            labels.append(label)
        parent = getattr(parent, "parent", None)
    return labels


def test_reading_direction_lives_on_translator_and_batch_tabs_not_config(
    tmp_path, monkeypatch
):
    import json

    from ui import settings_manager

    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps({"reading_direction": "ltr", "batch_reading_direction": "rtl"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )

    assert not any(
        getattr(block, "elem_id", None) == "config_reading_direction"
        for block in app.blocks.values()
    )

    translator_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "translator_reading_direction"
    )
    batch_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "batch_reading_direction"
    )

    assert isinstance(translator_rd, gr.Radio)
    assert isinstance(batch_rd, gr.Radio)
    assert translator_rd.label == "Reading Direction"
    assert batch_rd.label == "Reading Direction"
    assert [c[1] if isinstance(c, tuple) else c for c in translator_rd.choices] == [
        "rtl",
        "ltr",
    ]
    assert [c[1] if isinstance(c, tuple) else c for c in batch_rd.choices] == [
        "rtl",
        "ltr",
    ]
    assert translator_rd.value == "ltr"
    assert batch_rd.value == "rtl"
    assert "Translator" in _ancestor_labels(translator_rd)
    assert "Translation Settings" in _ancestor_labels(translator_rd)
    assert "Batch" in _ancestor_labels(batch_rd)
    assert "Translation Settings" in _ancestor_labels(batch_rd)

    reset_dep = next(
        dep
        for dep in app.fns.values()
        if getattr(getattr(dep.fn, "func", dep.fn), "__name__", "")
        == "handle_reset_defaults_click"
    )
    updates = callbacks.handle_reset_defaults_click(tmp_path)
    reset_map = dict(zip(reset_dep.outputs, updates, strict=True))
    assert reset_map[translator_rd] == "rtl"
    assert reset_map[batch_rd] == "rtl"


def test_reading_direction_wired_independently_for_translate_batch_and_save(
    tmp_path, monkeypatch
):
    from ui import settings_manager
    from ui.ui_models import map_ui_to_backend_config

    config_file = tmp_path / "config.json"
    monkeypatch.setattr(settings_manager, "CONFIG_FILE", config_file)

    app = layout.create_layout(
        models_dir=tmp_path, fonts_base_dir=tmp_path, target_device=torch.device("cpu")
    )
    events = {}
    for dep in app.fns.values():
        fn = getattr(dep.fn, "func", dep.fn)
        events.setdefault(getattr(fn, "__name__", ""), dep)

    translator_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "translator_reading_direction"
    )
    batch_rd = next(
        block
        for block in app.blocks.values()
        if getattr(block, "elem_id", None) == "batch_reading_direction"
    )

    def _component_values(components, overrides):
        return tuple(
            overrides[c] if c in overrides else getattr(c, "value", None)
            for c in components
        )

    shared_components = events["handle_translate_click"].inputs[1:]
    overrides = {translator_rd: "ltr", batch_rd: "rtl"}
    shared_args = _component_values(shared_components, overrides)

    single_state = callbacks._build_ui_state_from_args(shared_args, is_batch=False)
    batch_state = callbacks._build_ui_state_from_args(shared_args, is_batch=True)
    assert (
        map_ui_to_backend_config(
            single_state, tmp_path, None, is_batch=False
        ).translation.reading_direction
        == "ltr"
    )
    assert (
        map_ui_to_backend_config(
            batch_state, tmp_path, None, is_batch=True
        ).translation.reading_direction
        == "rtl"
    )

    flipped_overrides = {translator_rd: "rtl", batch_rd: "ltr"}
    flipped_args = _component_values(shared_components, flipped_overrides)
    single_flipped = callbacks._build_ui_state_from_args(flipped_args, is_batch=False)
    batch_flipped = callbacks._build_ui_state_from_args(flipped_args, is_batch=True)
    assert (
        map_ui_to_backend_config(
            single_flipped, tmp_path, None, is_batch=False
        ).translation.reading_direction
        == "rtl"
    )
    assert (
        map_ui_to_backend_config(
            batch_flipped, tmp_path, None, is_batch=True
        ).translation.reading_direction
        == "ltr"
    )

    save_components = events["handle_save_config_click"].inputs
    save_args = _component_values(save_components, flipped_overrides)
    callbacks.handle_save_config_click(*save_args)
    saved = settings_manager.get_saved_settings()
    assert saved["reading_direction"] == "rtl"
    assert saved["batch_reading_direction"] == "ltr"
