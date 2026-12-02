from pathlib import Path

import pytest

from core.ml.model_manager import get_model_manager
from core.ml.sdcpp_server import SDCppServerManager
from utils.model_metadata import FLUX_SDCPP_INT8_CONVROT, FLUX_SDCPP_QUANT_FILES


@pytest.fixture
def downloads(monkeypatch):
    """Resolve sd.cpp assets without downloading; returns the (repo, filename, target) calls."""
    manager = get_model_manager()
    calls = []

    def fake_ensure_hf_file(repo_id, filename, target, token=None, verbose=False):
        calls.append((repo_id, filename, Path(target)))
        return Path(target)

    monkeypatch.setattr(manager, "_ensure_hf_file", fake_ensure_hf_file)
    monkeypatch.setattr(
        manager.sdcpp_server_manager,
        "ensure_server_executable",
        lambda verbose=False: Path("sd-server.exe"),
    )
    return manager, calls


def _server_flags(assets):
    args = assets["server_args"]
    return dict(zip(args[::2], (assets[key] for key in args[1::2]), strict=True))


def test_fibo_gguf_text_encoder_brings_its_vision_projector(downloads):
    manager, calls = downloads

    assets = manager.ensure_flux_sdcpp_assets(
        "fibo2_edit_turbo", text_encoder_quant="Q4_K_XL"
    )

    flags = _server_flags(assets)
    assert flags["--llm"].suffix == ".gguf"
    assert "--llm_vision" in flags
    assert flags["--llm_vision"].parent == manager._flux_sdcpp_base_dir()
    assert any(target == flags["--llm_vision"] for _, _, target in calls)


def test_int8_text_encoder_needs_no_vision_projector(downloads):
    manager, calls = downloads

    assets = manager.ensure_flux_sdcpp_assets(
        "qwen_image_2_1_turbo",
        diffusion_quant=FLUX_SDCPP_INT8_CONVROT,
        text_encoder_quant=FLUX_SDCPP_INT8_CONVROT,
    )

    assert "--llm_vision" not in assets["server_args"]
    spec = FLUX_SDCPP_QUANT_FILES["qwen_image_2_1_turbo"]
    repos_by_target = {target: repo for repo, _, target in calls}
    for asset_key in ("diffusion_model", "llm"):
        expected_repo = spec[asset_key]["quant_repos"][FLUX_SDCPP_INT8_CONVROT]
        assert expected_repo != spec[asset_key]["repo_id"]
        assert repos_by_target[assets[asset_key]] == expected_repo
    # Nested repo paths land flat in the sd.cpp model folder
    assert "/" in spec["diffusion_model"]["filenames"][FLUX_SDCPP_INT8_CONVROT]
    assert assets["diffusion_model"].parent == manager._flux_sdcpp_base_dir()


def test_step_skip_runs_sdcpp_step_cache_with_quarter_warmup(tmp_path):
    args, mode, warmup, steps = SDCppServerManager(tmp_path)._cache_args("step-skip", 8)

    assert "--cache-mode" in args
    assert any("warmup=2" in arg for arg in args)
    assert (mode, warmup, steps) == ("step-skip", 2, 8)


def _install_current_build(tmp_path, monkeypatch) -> SDCppServerManager:
    sdcpp_dir = tmp_path / "sdcpp"
    server_manager = SDCppServerManager(sdcpp_dir / SDCppServerManager.RELEASE_TAG)
    monkeypatch.setattr(
        server_manager, "_select_archive_name", lambda: "sd-master-new-bin-win.zip"
    )
    build_dir = server_manager.install_dir / "sd-master-new-bin-win"
    build_dir.mkdir(parents=True)
    (build_dir / "sd-server.exe").write_bytes(b"")
    (build_dir / "sd-server").write_bytes(b"")
    return server_manager


def test_outdated_sdcpp_builds_are_removed_once_current_build_is_ready(
    tmp_path, monkeypatch
):
    server_manager = _install_current_build(tmp_path, monkeypatch)
    sdcpp_dir = server_manager.install_dir.parent
    old_build = sdcpp_dir / "master-778-c00a9e9" / "sd-master-c00a9e9-bin-win"
    old_build.mkdir(parents=True)
    (old_build / "sd-server.exe").write_bytes(b"old")
    (sdcpp_dir / "my-custom-build").mkdir()
    (sdcpp_dir / "notes.txt").write_text("keep", encoding="utf-8")

    server_manager.ensure_server_executable()

    assert not (sdcpp_dir / "master-778-c00a9e9").exists()
    assert server_manager.install_dir.exists()
    assert (sdcpp_dir / "my-custom-build").exists()
    assert (sdcpp_dir / "notes.txt").exists()


def test_sdcpp_binary_override_leaves_managed_builds_alone(tmp_path, monkeypatch):
    server_manager = _install_current_build(tmp_path, monkeypatch)
    old_build = server_manager.install_dir.parent / "master-778-c00a9e9"
    old_build.mkdir()
    override = tmp_path / "sd-server.exe"
    override.write_bytes(b"")
    monkeypatch.setenv(SDCppServerManager.SERVER_BINARY_ENV, str(override))

    assert server_manager.ensure_server_executable() == override
    assert old_build.exists()
