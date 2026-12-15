from pathlib import Path

from core.ml.model_manager import ModelType, get_model_manager, migrate_model_dirs

OLD_LAYOUT_FILES = {
    "flux/CACHEDIR.TAG": "inpainting/diffusers/CACHEDIR.TAG",
    "flux/models--Disty0--klein/refs/main": "inpainting/diffusers/models--Disty0--klein/refs/main",
    "flux/sdcpp/flux2-vae.safetensors": "inpainting/sdcpp/flux2-vae.safetensors",
    "flux/sdcpp/kontext/ae.safetensors": "inpainting/sdcpp/kontext/ae.safetensors",
    "lama/lama-manga.safetensors": "inpainting/lama/lama-manga.safetensors",
    "rtdetr/comic-text-and-bubble-detector/model.safetensors": (
        "detection/rtdetr/comic-text-and-bubble-detector/model.safetensors"
    ),
    "sam/CACHEDIR.TAG": "detection/sam/CACHEDIR.TAG",
    "manga-ocr-base/model.safetensors": "ocr/manga-ocr-base/model.safetensors",
    "paddleocr-vl-1.6/config.json": "ocr/paddleocr-vl-1.6/config.json",
    "sdcpp/master-1015-e41fbcf/sd-server.exe": (
        "runtime/sdcpp/master-1015-e41fbcf/sd-server.exe"
    ),
    "upscale/2x-AnimeSharpV4_RCAN.safetensors": "upscale/2x-AnimeSharpV4_RCAN.safetensors",
}


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_old_model_folders_move_into_the_task_layout(tmp_path):
    for old in OLD_LAYOUT_FILES:
        _write(tmp_path / old, old)

    migrate_model_dirs(tmp_path)

    for old, new in OLD_LAYOUT_FILES.items():
        assert (tmp_path / new).read_text(encoding="utf-8") == old
    for old_dir in ("flux", "lama", "rtdetr", "sam", "sdcpp"):
        assert not (tmp_path / old_dir).exists()
    assert not (tmp_path / "manga-ocr-base").exists()


def test_migration_keeps_both_copies_when_the_new_folder_exists(tmp_path):
    _write(tmp_path / "rtdetr" / "old.safetensors")
    _write(tmp_path / "detection" / "rtdetr" / "new.safetensors")

    migrate_model_dirs(tmp_path)

    assert (tmp_path / "rtdetr" / "old.safetensors").exists()
    assert not (tmp_path / "detection" / "rtdetr" / "old.safetensors").exists()


def test_migration_removes_retired_yolo_dirs(tmp_path):
    _write(tmp_path / "yolo" / "yolov8m_seg-speech-bubble.pt")
    _write(tmp_path / "detection" / "yolo" / "animetext_yolov12x.pt")
    _write(tmp_path / "detection" / "yolo" / ".cache" / "huggingface" / "meta")
    _write(
        tmp_path
        / "detection"
        / "rfdetr"
        / "rfdetr-seg-2xlarge-comic-layout.safetensors"
    )

    migrate_model_dirs(tmp_path)

    assert not (tmp_path / "yolo").exists()
    assert not (tmp_path / "detection" / "yolo").exists()
    assert (
        tmp_path
        / "detection"
        / "rfdetr"
        / "rfdetr-seg-2xlarge-comic-layout.safetensors"
    ).exists()


def test_migration_preserves_unknown_files_in_yolo_dir(tmp_path):
    _write(tmp_path / "detection" / "yolo" / "animetext_yolov12x.pt")
    _write(tmp_path / "detection" / "yolo" / "my_custom_weights.pt")

    migrate_model_dirs(tmp_path)

    assert not (tmp_path / "detection" / "yolo" / "animetext_yolov12x.pt").exists()
    assert (tmp_path / "detection" / "yolo" / "my_custom_weights.pt").exists()


def test_migration_is_a_no_op_on_a_fresh_install(tmp_path):
    migrate_model_dirs(tmp_path)
    migrate_model_dirs(tmp_path / "missing")

    assert list(tmp_path.iterdir()) == []


def test_a_custom_models_dir_moves_every_download(tmp_path):
    manager = get_model_manager()
    original = manager.models_dir
    try:
        manager.set_models_dir(tmp_path)

        assert manager.models_dir == tmp_path.resolve()
        for path in manager.model_paths.values():
            assert path.is_relative_to(tmp_path.resolve())
        assert manager.diffusers_cache_dir.is_relative_to(tmp_path.resolve())
        assert manager.sam_cache_dir.is_relative_to(tmp_path.resolve())
        assert manager._flux_sdcpp_base_dir().is_relative_to(tmp_path.resolve())
        assert (
            manager.sdcpp_server_manager.install_dir
            == manager.model_paths[ModelType.SDCPP_SERVER]
        )
    finally:
        manager.set_models_dir(original)


def test_ensure_hf_repo_prunes_existing_ignored_files(tmp_path):
    manager = get_model_manager()
    original = manager.models_dir
    original_use_hf_cache = manager.use_hf_cache
    try:
        manager.set_models_dir(tmp_path)
        manager.use_hf_cache = False
        repo_dir = tmp_path / "detection" / "rtdetr" / "comic-text-and-bubble-detector"
        _write(repo_dir / "model.safetensors", "weights")
        _write(repo_dir / "config.json", "{}")
        _write(repo_dir / "detector.onnx", "onnx")
        _write(repo_dir / "onnx" / "sub" / "model.onnx", "nested-onnx")
        _write(repo_dir / "assets" / "preview.png", "png")
        _write(
            repo_dir
            / ".cache"
            / "huggingface"
            / "download"
            / "model.safetensors.metadata",
            "keep-meta",
        )
        _write(
            repo_dir / ".cache" / "huggingface" / "download" / "detector.onnx.metadata",
            "drop-meta",
        )
        _write(
            repo_dir
            / ".cache"
            / "huggingface"
            / "download"
            / "onnx"
            / "sub"
            / "model.onnx.metadata",
            "drop-nested-meta",
        )

        result = manager._ensure_hf_repo(
            "ogkalu/comic-text-and-bubble-detector",
            repo_dir,
            ignore_patterns=["onnx/*", "*.onnx", "assets/*"],
        )

        assert result == repo_dir
        assert (repo_dir / "model.safetensors").exists()
        assert (repo_dir / "config.json").exists()
        assert (
            repo_dir
            / ".cache"
            / "huggingface"
            / "download"
            / "model.safetensors.metadata"
        ).exists()
        assert not (repo_dir / "detector.onnx").exists()
        assert not (repo_dir / "onnx").exists()
        assert not (repo_dir / "assets").exists()
        assert not (
            repo_dir / ".cache" / "huggingface" / "download" / "detector.onnx.metadata"
        ).exists()
        assert not (repo_dir / ".cache" / "huggingface" / "download" / "onnx").exists()
    finally:
        manager.use_hf_cache = original_use_hf_cache
        manager.set_models_dir(original)


def test_ensure_hf_repo_does_not_prune_outside_models_dir(tmp_path):
    manager = get_model_manager()
    original = manager.models_dir
    original_use_hf_cache = manager.use_hf_cache
    try:
        manager.set_models_dir(tmp_path / "models")
        manager.use_hf_cache = False
        external_repo = tmp_path / "external_repo"
        _write(external_repo / "model.safetensors", "weights")
        _write(external_repo / "detector.onnx", "onnx")

        result = manager._ensure_hf_repo(
            "ogkalu/comic-text-and-bubble-detector",
            external_repo,
            ignore_patterns=["*.onnx"],
        )

        assert result == external_repo
        assert (external_repo / "detector.onnx").exists()
    finally:
        manager.use_hf_cache = original_use_hf_cache
        manager.set_models_dir(original)


def test_load_upscale_propagates_hf_error_instead_of_silent_direct_download(
    tmp_path, monkeypatch
):
    import pytest

    import utils.download as download_mod

    manager = get_model_manager()
    original_dir = manager.models_dir
    download_called = False

    def fake_download(*args, **kwargs):
        nonlocal download_called
        download_called = True

    monkeypatch.setattr(download_mod, "download_file", fake_download)
    monkeypatch.setattr(
        manager,
        "_ensure_hf_file",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hf offline")),
    )
    try:
        manager.set_models_dir(tmp_path)
        manager.models.pop(ModelType.UPSCALE, None)
        manager.models.pop(ModelType.UPSCALE_LITE, None)
        with pytest.raises(RuntimeError, match="hf offline"):
            manager.load_upscale()
        with pytest.raises(RuntimeError, match="hf offline"):
            manager.load_upscale_lite()
        assert not download_called
    finally:
        manager.set_models_dir(original_dir)


def test_ensure_hf_file_check_updates_redownloads_only_when_remote_etag_differs(
    tmp_path, monkeypatch
):
    import hashlib
    from types import SimpleNamespace

    import core.ml.model_manager as mm

    manager = get_model_manager()
    original_dir = manager.models_dir
    original_use_hf_cache = manager.use_hf_cache
    target = (
        tmp_path
        / "detection"
        / "rfdetr"
        / "rfdetr-seg-2xlarge-comic-layout.safetensors"
    )
    meta = (
        target.parent
        / ".cache"
        / "huggingface"
        / "download"
        / "model.safetensors.metadata"
    )
    old_bytes = b"old-v1-weights"
    new_bytes = b"new-v2-weights"
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(old_bytes)
    _write(meta, f"rev1\n{old_sha}\n12345.0\n")

    remote_state = {"etag": old_sha, "fail": False}
    download_calls = []

    def fake_metadata(url, token=None, timeout=5):
        if remote_state["fail"]:
            raise OSError("offline")
        return SimpleNamespace(etag=remote_state["etag"])

    def fake_download(repo_id, filename, local_dir, token=None, force_download=False):
        download_calls.append(force_download)
        out = Path(local_dir) / filename
        out.write_bytes(new_bytes)
        _write(meta, f"rev2\n{new_sha}\n12346.0\n")
        return str(out)

    monkeypatch.setattr(mm, "get_hf_file_metadata", fake_metadata)
    monkeypatch.setattr(mm, "hf_hub_download", fake_download)
    try:
        manager.set_models_dir(tmp_path)
        manager.use_hf_cache = False

        # 1. Matching ETag -> no download
        res = manager._ensure_hf_file(
            "meangrinch/rfdetr-seg-2xlarge-comic-layout",
            "model.safetensors",
            target,
            check_updates=True,
        )
        assert res == target
        assert download_calls == []
        assert target.read_bytes() == old_bytes

        # 2. Offline / network failure -> falls back cleanly to cached file
        remote_state["fail"] = True
        res = manager._ensure_hf_file(
            "meangrinch/rfdetr-seg-2xlarge-comic-layout",
            "model.safetensors",
            target,
            check_updates=True,
        )
        assert res == target
        assert download_calls == []

        # 3. Remote ETag updated -> forces re-download and replaces local weights
        remote_state["fail"] = False
        remote_state["etag"] = new_sha
        res = manager._ensure_hf_file(
            "meangrinch/rfdetr-seg-2xlarge-comic-layout",
            "model.safetensors",
            target,
            check_updates=True,
        )
        assert res == target
        assert download_calls == [True]
        assert target.read_bytes() == new_bytes

        # 4. Stale metadata but local SHA256 already matches -> skips download
        _write(meta, f"rev1\n{old_sha}\n12345.0\n")
        res = manager._ensure_hf_file(
            "meangrinch/rfdetr-seg-2xlarge-comic-layout",
            "model.safetensors",
            target,
            check_updates=True,
        )
        assert res == target
        assert download_calls == [True]
    finally:
        manager.use_hf_cache = original_use_hf_cache
        manager.set_models_dir(original_dir)
