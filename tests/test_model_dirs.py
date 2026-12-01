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


def test_model_paths_follow_the_task_layout():
    manager = get_model_manager()
    root = manager.models_dir
    paths = manager.model_paths

    assert paths[ModelType.RFDETR_COMIC_LAYOUT].parent == root / "detection" / "rfdetr"
    assert (
        paths[ModelType.RTDETR_CONJOINED_BUBBLE].parent == root / "detection" / "rtdetr"
    )
    assert paths[ModelType.MANGA_OCR].parent == root / "ocr"
    assert paths[ModelType.HAYAI_OCR].parent == root / "ocr"
    assert paths[ModelType.BABERU_OCR].parent == root / "ocr"
    assert paths[ModelType.PADDLE_OCR_VL].parent == root / "ocr"
    assert paths[ModelType.LAMA_MANGA].parent == root / "inpainting" / "lama"
    assert paths[ModelType.TEXT_SAM].parent == root / "detection" / "text_sam"
    assert paths[ModelType.FLUX2_SDCPP_VAE].parent == root / "inpainting" / "sdcpp"
    assert paths[ModelType.SDCPP_SERVER].parent == root / "runtime" / "sdcpp"
    assert paths[ModelType.UPSCALE].parent == root / "upscale"
    assert manager.diffusers_cache_dir == root / "inpainting" / "diffusers"
    assert manager.sam_cache_dir == root / "detection" / "sam"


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
