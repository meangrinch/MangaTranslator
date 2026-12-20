import io
import json
import shutil
import tempfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

from core import pipeline
from core.config import MangaTranslatorConfig
from core.image.image_utils import resize_lanczos_antiring
from core.scaling import scale_kernel
from utils import update_checker
from utils.archive import copy_comic_info, safe_extract_zip
from utils.download import download_file
from utils.path_list import (
    read_image_paths_from_txt,
    stage_path_list,
)


def _zip(tmp_path, names):
    archive = tmp_path / "pages.zip"
    with ZipFile(archive, "w") as zf:
        for name in names:
            zf.writestr(name, b"data")
    return archive


def test_safe_extract_zip_extracts_nested_files(tmp_path):
    archive = _zip(tmp_path, ["ch1/001.png", "002.png"])
    dest = tmp_path / "out"
    with ZipFile(archive) as zf:
        safe_extract_zip(zf, dest)
    assert (dest / "ch1" / "001.png").read_bytes() == b"data"
    assert (dest / "002.png").exists()


def test_safe_extract_zip_rejects_path_traversal(tmp_path):
    archive = _zip(tmp_path, ["ok.png", "../evil.png"])
    dest = tmp_path / "out"
    with ZipFile(archive) as zf, pytest.raises(ValueError, match="unsafe path"):
        safe_extract_zip(zf, dest)
    assert not (tmp_path / "evil.png").exists()
    assert not (dest / "ok.png").exists()


def test_copy_comic_info_sets_target_language(tmp_path):
    src = tmp_path / "in"
    (src / "ch2").mkdir(parents=True)
    (src / "ComicInfo.xml").write_text(
        "<ComicInfo><Series>S</Series><LanguageISO>ja</LanguageISO></ComicInfo>",
        encoding="utf-8",
    )
    (src / "ch2" / "comicinfo.xml").write_text(
        "<ComicInfo><Series>S2</Series></ComicInfo>", encoding="utf-8"
    )
    out = tmp_path / "out"

    copy_comic_info(src, out, "chinese (simplified)", preserve_structure=True)

    root = ET.parse(out / "ComicInfo.xml").getroot()
    assert root.findtext("Series") == "S"
    assert root.findtext("LanguageISO") == "zh-Hans"
    assert (
        ET.parse(out / "ch2" / "comicinfo.xml").getroot().findtext("LanguageISO")
        == "zh-Hans"
    )


def test_copy_comic_info_drops_unknown_language_and_skips_subdirs(tmp_path):
    src = tmp_path / "in"
    (src / "ch2").mkdir(parents=True)
    xml = "<ComicInfo><LanguageISO>ja</LanguageISO></ComicInfo>"
    (src / "ComicInfo.xml").write_text(xml, encoding="utf-8")
    (src / "ch2" / "ComicInfo.xml").write_text(xml, encoding="utf-8")
    out = tmp_path / "out"

    copy_comic_info(src, out, "Klingon", preserve_structure=False)

    assert ET.parse(out / "ComicInfo.xml").getroot().find("LanguageISO") is None
    assert not (out / "ch2").exists()


def test_check_for_update_handles_bad_or_missing_tags(monkeypatch):
    monkeypatch.setattr(update_checker, "get_latest_release_tag", lambda *a: None)
    assert update_checker.check_for_update("1.0.0") == (False, None)

    monkeypatch.setattr(
        update_checker, "get_latest_release_tag", lambda *a: "not-a-version"
    )
    assert update_checker.check_for_update("1.0.0") == (False, None)

    monkeypatch.setattr(update_checker, "get_latest_release_tag", lambda *a: "v1.0.0")
    assert update_checker.check_for_update("1.0.0") == (False, "v1.0.0")

    monkeypatch.setattr(update_checker, "get_latest_release_tag", lambda *a: "1.10.0")
    assert update_checker.check_for_update("v1.9.0") == (True, "1.10.0")

    monkeypatch.setattr(update_checker, "get_latest_release_tag", lambda *a: "v2.0.0")
    assert update_checker.check_for_update("1.0.0") == (True, "v2.0.0")


def test_last_seen_version_round_trip_preserves_other_keys(tmp_path):
    config = tmp_path / "config.json"
    assert update_checker.get_last_seen_version(config) is None

    config.write_text('{"theme": "dark"}', encoding="utf-8")
    update_checker.set_last_seen_version(" 1.2.3 ", config)
    assert update_checker.get_last_seen_version(config) == "1.2.3"
    assert '"theme": "dark"' in config.read_text(encoding="utf-8")


def test_update_checker_does_not_wipe_unreadable_config(tmp_path):
    config = tmp_path / "config.json"
    corrupt = '{"google_api_key": "secret", bad json'
    config.write_text(corrupt, encoding="utf-8")

    update_checker.set_last_seen_version("1.2.3", config)
    assert config.read_text(encoding="utf-8") == corrupt

    assert (
        update_checker.check_and_display_changelog("1.2.3", config_file=config) is False
    )
    assert config.read_text(encoding="utf-8") == corrupt


def test_read_image_paths_from_txt_keeps_existing_images(tmp_path):
    pages = tmp_path / "pages"
    pages.mkdir()
    page = pages / "001.png"
    page.write_bytes(b"")
    note = pages / "notes.md"
    note.write_bytes(b"")

    path_list = tmp_path / "failed_paths.txt"
    path_list.write_text(
        f'# comment\n\n"{page}"\n{note}\n{pages / "missing.png"}\n{page}\n',
        encoding="utf-8",
    )
    assert read_image_paths_from_txt(path_list) == [page.resolve()]


def test_failed_images_retry_back_into_original_run(monkeypatch, tmp_path):
    # Default glossaries go under ./output/.glossary, so keep them inside tmp_path
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "extracted"
    for rel in ("ch1/001.png", "ch2/001.png", "ch2/002.png"):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "white").save(source / rel)

    failing = {"ch1/001.png", "ch2/001.png"}
    written = []
    glossaries = []

    def fake_translate_and_render(image_path, config, output_path, **_):
        glossaries.append(Path(config.translation.terminology_memory_path).resolve())
        if f"{Path(image_path).parent.name}/{Path(image_path).name}" in failing:
            raise RuntimeError("boom")
        written.append(Path(output_path).resolve().relative_to(run).as_posix())

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(device=torch.device("cpu"))
    config.translation = replace(config.translation, terminology_memory=True)
    run = (tmp_path / "run").resolve()

    results = pipeline.batch_translate_images(
        source, config, run, preserve_structure=True, glossary_name="series"
    )
    glossary = Path(results["glossary_path"]).resolve()
    # A ZIP run's extraction folder is deleted once the batch returns.
    shutil.rmtree(source)

    def retry(path_list):
        staged = Path(tempfile.mkdtemp(dir=tmp_path))
        source_path_map, run_dir, glossary_path, previous_context_texts_by_path = (
            stage_path_list(path_list, staged)
        )
        assert run_dir == run
        assert Path(glossary_path) == glossary
        written.clear()
        return pipeline.batch_translate_images(
            staged,
            config,
            run_dir,
            preserve_structure=True,
            source_path_map=source_path_map,
            glossary_path=glossary_path,
            previous_context_texts_by_path=previous_context_texts_by_path,
        )

    failing = {"ch2/001.png"}
    results = retry(results["failed_paths_file"])
    assert written == ["ch1/001_translated.png"]
    assert not (run / "failed" / "ch1").exists()
    assert read_image_paths_from_txt(results["failed_paths_file"]) == [
        run / "failed" / "ch2" / "001.png"
    ]

    failing = set()
    results = retry(results["failed_paths_file"])
    assert written == ["ch2/001_translated.png"]
    assert "failed_paths_file" not in results
    assert not (run / "failed").exists()
    assert not (run / "failed_paths.txt").exists()
    assert set(glossaries) == {glossary}


@pytest.mark.parametrize("parallel_requests", [1, 2])
def test_page_with_empty_bubble_fails_and_still_feeds_later_context(
    monkeypatch, tmp_path, parallel_requests
):
    source = tmp_path / "pages"
    source.mkdir()
    for name in ("001.png", "002.png", "003.png"):
        Image.new("RGB", (8, 8), "white").save(source / name)

    previous_by_page = {}

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        provider = kwargs.get("previous_context_texts_provider")
        name = Path(image_path).stem
        previous_by_page[name] = (
            provider() if provider else kwargs.get("previous_context_texts")
        )
        kwargs["ocr_texts_out"].append(f"text-{name}")
        if name == "002":
            kwargs["empty_bubbles_out"].append((0, 0, 4, 4))

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        parallel_requests=parallel_requests,
        retry_failed_once=False,
    )
    config.translation = replace(
        config.translation, terminology_memory=False, previous_context_text_count=2
    )

    results = pipeline.batch_translate_images(source, config, tmp_path / "run")
    assert results["success_count"] == 2
    assert list(results["errors"]) == ["002.png"]
    assert read_image_paths_from_txt(results["failed_paths_file"]) == [
        (tmp_path / "run" / "failed" / "002.png").resolve()
    ]
    assert previous_by_page["003"] == [["text-001"], ["text-002"]]


@pytest.mark.parametrize("parallel_requests", [1, 2])
def test_in_run_retry_preserves_context_in_order_and_chains_recoveries(
    monkeypatch, tmp_path, parallel_requests
):
    source = tmp_path / "pages"
    source.mkdir()
    for name in ("001.png", "002.png", "003.png", "004.png", "005.png"):
        Image.new("RGB", (8, 8), "white").save(source / name)

    attempts: dict[str, int] = {}
    retry_order: list[str] = []
    retry_seen: dict[str, tuple[list[list[str]], int]] = {}
    lock = threading.Lock()

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        name = Path(image_path).stem
        provider = kwargs.get("previous_context_texts_provider")
        prev_texts = (
            provider() if provider else (kwargs.get("previous_context_texts") or [])
        )
        prev_images = kwargs.get("previous_context_images") or []
        with lock:
            attempts[name] = attempts.get(name, 0) + 1
            attempt = attempts[name]
        if name in {"003", "004"} and attempt == 1:
            raise RuntimeError("transient")
        if attempt == 2:
            retry_order.append(name)
            retry_seen[name] = (prev_texts, len(prev_images))
        kwargs["ocr_texts_out"].append(f"t-{name}")

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        parallel_requests=parallel_requests,
        retry_failed_once=True,
    )
    config.translation = replace(
        config.translation,
        terminology_memory=False,
        send_full_page_context=True,
        previous_context_text_count=2,
        previous_context_image_count=1,
        resize_method="none",
    )

    results = pipeline.batch_translate_images(source, config, tmp_path / "run")
    assert results["success_count"] == 5
    assert results["retry_success_count"] == 2
    assert retry_order == ["003", "004"]
    assert retry_seen["003"] == ([["t-001"], ["t-002"]], 1)
    assert retry_seen["004"] == ([["t-002"], ["t-003"]], 1)


def test_in_run_retry_respects_zero_context_counts(monkeypatch, tmp_path):
    source = tmp_path / "pages"
    source.mkdir()
    for name in ("001.png", "002.png"):
        Image.new("RGB", (8, 8), "white").save(source / name)

    attempts: dict[str, int] = {}
    retry_seen: dict[str, tuple[list[list[str]], list]] = {}

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        name = Path(image_path).stem
        provider = kwargs.get("previous_context_texts_provider")
        prev_texts = (
            provider() if provider else (kwargs.get("previous_context_texts") or [])
        )
        prev_images = kwargs.get("previous_context_images") or []
        attempts[name] = attempts.get(name, 0) + 1
        if name == "002" and attempts[name] == 1:
            raise RuntimeError("transient")
        if attempts[name] == 2:
            retry_seen[name] = (prev_texts, prev_images)
        kwargs["ocr_texts_out"].append(f"t-{name}")

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        parallel_requests=1,
        retry_failed_once=True,
    )
    config.translation = replace(
        config.translation,
        terminology_memory=False,
        send_full_page_context=True,
        previous_context_text_count=0,
        previous_context_image_count=0,
        resize_method="none",
    )

    results = pipeline.batch_translate_images(source, config, tmp_path / "run")
    assert results["success_count"] == 2
    assert retry_seen["002"] == ([], [])


def test_failed_paths_inline_context_round_trip_and_isolation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "extracted"
    rels = ("ch1/001.png", "ch1/002.png", "ch1/003.png", "ch2/001.png", "ch2/002.png")
    for rel in rels:
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "white").save(source / rel)

    failing = {"ch1/002.png", "ch2/002.png"}
    seen: dict[str, tuple[list[list[str]], list]] = {}

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        rel = f"{Path(image_path).parent.name}/{Path(image_path).name}"
        provider = kwargs.get("previous_context_texts_provider")
        prev_texts = (
            provider() if provider else (kwargs.get("previous_context_texts") or [])
        )
        prev_images = kwargs.get("previous_context_images") or []
        seen[rel] = (prev_texts, prev_images)
        if rel in failing:
            raise RuntimeError("boom")
        kwargs["ocr_texts_out"].append(
            f"t-{Path(image_path).parent.name}-{Path(image_path).stem}"
        )

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        parallel_requests=1,
        retry_failed_once=False,
    )
    config.translation = replace(
        config.translation,
        terminology_memory=True,
        send_full_page_context=True,
        previous_context_text_count=2,
        previous_context_image_count=1,
        resize_method="none",
    )
    run = (tmp_path / "run").resolve()

    results = pipeline.batch_translate_images(
        source, config, run, preserve_structure=True, glossary_name="series"
    )
    failed_file = Path(results["failed_paths_file"])
    lines = failed_file.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# output_dir:")
    assert lines[1].startswith("# glossary:")
    assert lines[-1].startswith("# context: ")
    saved_ctx = json.loads(lines[-1].removeprefix("# context: "))
    assert saved_ctx == {
        "ch1/002.png": [["t-ch1-001"]],
        "ch2/002.png": [["t-ch1-003"], ["t-ch2-001"]],
    }

    shutil.rmtree(source)

    def run_retry(path_list, cfg):
        staged = Path(tempfile.mkdtemp(dir=tmp_path))
        source_path_map, run_dir, glossary_path, previous_context_texts_by_path = (
            stage_path_list(path_list, staged)
        )
        seen.clear()
        return pipeline.batch_translate_images(
            staged,
            cfg,
            run_dir,
            preserve_structure=True,
            source_path_map=source_path_map,
            glossary_path=glossary_path,
            previous_context_texts_by_path=previous_context_texts_by_path,
        )

    # Run 2: ch1/002 recovers, ch2/002 fails again and must keep its full 2-page context
    failing = {"ch2/002.png"}
    results = run_retry(failed_file, config)
    assert seen["ch1/002.png"] == ([["t-ch1-001"]], [])
    assert seen["ch2/002.png"] == ([["t-ch1-003"], ["t-ch2-001"]], [])

    failed_file = Path(results["failed_paths_file"])
    lines = failed_file.read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("# context: ")
    saved_ctx = json.loads(lines[-1].removeprefix("# context: "))
    assert saved_ctx == {"ch2/002.png": [["t-ch1-003"], ["t-ch2-001"]]}

    # Run 3: trim to newest 1 page when previous_context_text_count=1
    failing = set()
    config_one = replace(
        config, translation=replace(config.translation, previous_context_text_count=1)
    )
    results = run_retry(failed_file, config_one)
    assert seen["ch2/002.png"] == ([["t-ch2-001"]], [])
    assert "failed_paths_file" not in results
    assert not (run / "failed").exists()
    assert not (run / "failed_paths.txt").exists()


def test_failed_paths_malformed_context_header_and_zero_count(monkeypatch, tmp_path):
    run = (tmp_path / "run").resolve()
    failed_dir = run / "failed" / "ch1"
    failed_dir.mkdir(parents=True)
    img1 = failed_dir / "001.png"
    img2 = failed_dir / "002.png"
    Image.new("RGB", (8, 8), "white").save(img1)
    Image.new("RGB", (8, 8), "white").save(img2)

    path_list = run / "failed_paths.txt"
    path_list.write_text(
        f"# output_dir: {run}\n{img1}\n{img2}\n# context: {{not valid json\n",
        encoding="utf-8",
    )

    staged = tmp_path / "staged"
    source_path_map, run_dir, glossary_path, previous_context_texts_by_path = (
        stage_path_list(path_list, staged)
    )
    assert run_dir == run
    assert glossary_path is None
    assert previous_context_texts_by_path is not None
    assert all(v == [] for v in previous_context_texts_by_path.values())

    seen: dict[str, tuple[list[list[str]], list]] = {}

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        rel = f"{Path(image_path).parent.name}/{Path(image_path).name}"
        provider = kwargs.get("previous_context_texts_provider")
        prev_texts = (
            provider() if provider else (kwargs.get("previous_context_texts") or [])
        )
        seen[rel] = (prev_texts, kwargs.get("previous_context_images") or [])
        kwargs["ocr_texts_out"].append(f"t-{rel}")

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(device=torch.device("cpu"), retry_failed_once=False)
    config.translation = replace(
        config.translation,
        terminology_memory=False,
        send_full_page_context=True,
        previous_context_text_count=0,
        previous_context_image_count=1,
        resize_method="none",
    )

    results = pipeline.batch_translate_images(
        staged,
        config,
        run_dir,
        preserve_structure=True,
        source_path_map=source_path_map,
        previous_context_texts_by_path=previous_context_texts_by_path,
    )
    assert results["success_count"] == 2
    assert seen["ch1/001.png"] == ([], [])
    assert seen["ch1/002.png"] == ([], [])


def test_batch_initial_and_tail_context_bridges_consecutive_batches(
    monkeypatch, tmp_path
):
    b1_dir = tmp_path / "b1"
    b2_dir = tmp_path / "b2"
    b3_dir = tmp_path / "b3"
    b1_dir.mkdir()
    b2_dir.mkdir()
    b3_dir.mkdir()
    for name in ("001.png", "002.png", "003.png"):
        Image.new("RGB", (8, 8), "white").save(b1_dir / name)
    for name in ("001.png", "002.png"):
        Image.new("RGB", (8, 8), "white").save(b2_dir / name)
    Image.new("RGB", (8, 8), "white").save(b3_dir / "001.png")

    seen: list[tuple[str, str, int, list[list[str]], int]] = []
    b2_attempts: dict[str, int] = {}

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        batch = Path(image_path).parent.name
        name = Path(image_path).stem
        provider = kwargs.get("previous_context_texts_provider")
        prev_texts = (
            provider() if provider else (kwargs.get("previous_context_texts") or [])
        )
        prev_images = kwargs.get("previous_context_images") or []
        attempt = 1
        if batch == "b2":
            b2_attempts[name] = b2_attempts.get(name, 0) + 1
            attempt = b2_attempts[name]
        seen.append((batch, name, attempt, prev_texts, len(prev_images)))
        if batch == "b2" and name == "001" and attempt == 1:
            raise RuntimeError("transient")
        if batch == "b3":
            raise RuntimeError("permanent")
        kwargs["ocr_texts_out"].append(f"t-{batch}-{name}")

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    base_config = MangaTranslatorConfig(
        device=torch.device("cpu"),
        parallel_requests=1,
        retry_failed_once=False,
    )
    base_config.translation = replace(
        base_config.translation,
        terminology_memory=False,
        send_full_page_context=True,
        previous_context_text_count=2,
        previous_context_image_count=1,
        resize_method="none",
    )

    results1 = pipeline.batch_translate_images(
        b1_dir, base_config, tmp_path / "out1", collect_tail_context=True
    )
    assert results1["tail_context_texts"] == [["t-b1-002"], ["t-b1-003"]]
    assert len(results1["tail_context_images"]) == 1

    b2_config = replace(base_config, retry_failed_once=True)
    seen.clear()
    results2 = pipeline.batch_translate_images(
        b2_dir,
        b2_config,
        tmp_path / "out2",
        initial_previous_context_texts=results1["tail_context_texts"],
        initial_previous_context_images=results1["tail_context_images"],
        collect_tail_context=True,
    )
    assert results2["success_count"] == 2
    assert seen == [
        ("b2", "001", 1, [["t-b1-002"], ["t-b1-003"]], 1),
        ("b2", "002", 1, [["t-b1-003"]], 1),
        ("b2", "001", 2, [["t-b1-002"], ["t-b1-003"]], 1),
    ]
    assert results2["tail_context_texts"] == [["t-b2-001"], ["t-b2-002"]]
    assert len(results2["tail_context_images"]) == 1

    # Permanent failure on all pages: failed_paths.txt preserves initial context,
    # and tail context is cleared so nothing bridges across the failed batch.
    seen.clear()
    results3 = pipeline.batch_translate_images(
        b3_dir,
        base_config,
        tmp_path / "out3",
        initial_previous_context_texts=results1["tail_context_texts"],
        initial_previous_context_images=results1["tail_context_images"],
        collect_tail_context=True,
    )
    failed_file = Path(results3["failed_paths_file"])
    last_line = failed_file.read_text(encoding="utf-8").splitlines()[-1]
    assert last_line.startswith("# context: ")
    assert json.loads(last_line.removeprefix("# context: ")) == {
        "001.png": [["t-b1-002"], ["t-b1-003"]]
    }
    assert results3["tail_context_texts"] == []
    assert results3["tail_context_images"] == []


def _stage_uploads(tmp_path, rel_paths):
    from ui.logic import _copy_images_with_source_map

    sources = []
    for rel in rel_paths:
        page = tmp_path / "uploads" / rel
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_bytes(rel.encode())
        sources.append(page)
    staged = tmp_path / "staged"
    staged.mkdir()
    source_path_map = {}
    _copy_images_with_source_map(sources, staged, source_path_map)
    return sources, source_path_map


@pytest.mark.parametrize(
    "rel_paths",
    [
        ["ch1/001.png", "ch2/001.png"],
        ["a/001.png", "b/001_2.png", "c/001.png"],
    ],
)
def test_uploaded_images_with_the_same_name_are_all_kept(tmp_path, rel_paths):
    sources, source_path_map = _stage_uploads(tmp_path, rel_paths)

    assert sorted(source_path_map.values()) == sorted(str(p) for p in sources)
    for dest, src in source_path_map.items():
        assert Path(dest).read_bytes() == Path(src).read_bytes()


def test_renamed_duplicate_uploads_keep_upload_order(tmp_path):
    rel_paths = ["ch1/001.png", "ch1/002.png", "ch2/001.png", "ch2/002.png"]
    sources, source_path_map = _stage_uploads(tmp_path, rel_paths)

    staged_in_batch_order = sorted(
        source_path_map,
        key=lambda p: pipeline.natural_path_sort_key(Path(Path(p).name)),
    )
    assert [source_path_map[p] for p in staged_in_batch_order] == [
        str(p) for p in sources
    ]


def test_single_worker_batch_runs_pages_in_order_on_the_main_thread(
    monkeypatch, tmp_path
):
    source = tmp_path / "pages"
    source.mkdir()
    for name in ("001.png", "002.png", "003.png"):
        Image.new("RGB", (8, 8), "white").save(source / name)

    calls = []

    def fake_translate_and_render(image_path, config, output_path, **kwargs):
        calls.append((Path(image_path).stem, threading.current_thread()))

    monkeypatch.setattr(pipeline, "translate_and_render", fake_translate_and_render)
    config = MangaTranslatorConfig(device=torch.device("cpu"), parallel_requests=1)
    config.translation = replace(config.translation, terminology_memory=False)

    pipeline.batch_translate_images(source, config, tmp_path / "run")

    assert [name for name, _ in calls] == ["001", "002", "003"]
    # Running pages on the main thread lets Ctrl+C stop the batch right away
    assert all(thread is threading.main_thread() for _, thread in calls)


@pytest.mark.parametrize(
    ("kernel", "scale", "expected"),
    [
        ((3, 3), 1.0, (3, 3)),
        ((3, 5), 2.0, (7, 11)),
        ((31, 31), 4.0, (63, 63)),
        ((3, 3), 0.1, (1, 1)),
    ],
)
def test_scale_kernel_stays_odd_and_bounded(kernel, scale, expected):
    assert scale_kernel(kernel, scale) == expected


@pytest.mark.parametrize("size", [(24, 24), (20, 11), (3, 5)])
def test_resize_lanczos_antiring_keeps_hard_edges_within_source_range(size):
    src = np.full((8, 8), 64, dtype=np.uint8)
    src[:, 4:] = 192
    image = Image.fromarray(src).convert("RGB")

    result = np.asarray(resize_lanczos_antiring(image, size))

    assert result.shape == (size[1], size[0], 3)
    assert result.min() == 64
    assert result.max() == 192


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, fail_after_first_read: bool = False):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}
        self.fail_after_first_read = fail_after_first_read
        self.reads = 0

    def read(self, size=-1):
        self.reads += 1
        if self.fail_after_first_read and self.reads > 1:
            raise KeyboardInterrupt
        return super().read(3)


def test_interrupted_download_leaves_no_file_behind(monkeypatch, tmp_path):
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req: FakeResponse(b"abcdef", fail_after_first_read=True),
    )
    target = tmp_path / "model.bin"
    with pytest.raises(KeyboardInterrupt):
        download_file(target, "https://example.invalid/model.bin")
    assert not target.exists()
    assert not (tmp_path / "model.bin.part").exists()

    # The next run downloads again instead of trusting a half-written file
    monkeypatch.setattr(urllib.request, "urlopen", lambda req: FakeResponse(b"abcdef"))
    download_file(target, "https://example.invalid/model.bin")
    assert target.read_bytes() == b"abcdef"


def test_resolve_batch_output_dir_uses_archive_name_and_avoids_collisions(tmp_path):
    from utils.archive import resolve_batch_output_dir, sanitize_output_dirname

    assert sanitize_output_dirname("My Manga [Vol. 01]") == "My Manga [Vol. 01]"
    assert sanitize_output_dirname("ch01: part 1?") == "ch01_ part 1"
    assert sanitize_output_dirname(".glossary") == "glossary"
    assert sanitize_output_dirname("...") == ""
    assert sanitize_output_dirname("CON") == "CON_"

    first = resolve_batch_output_dir(
        tmp_path, "Chapter 01", timestamp="20261212_000001"
    )
    assert first == tmp_path / "Chapter 01"
    first.mkdir()

    second = resolve_batch_output_dir(
        tmp_path, "Chapter 01", timestamp="20261212_000002"
    )
    assert second == tmp_path / "Chapter 01_2"
    second.mkdir()

    third = resolve_batch_output_dir(
        tmp_path, "Chapter 01", timestamp="20261212_000003"
    )
    assert third == tmp_path / "Chapter 01_3"

    fallback = resolve_batch_output_dir(tmp_path, None, timestamp="20261212_000004")
    assert fallback == tmp_path / "20261212_000004"

    empty_name = resolve_batch_output_dir(tmp_path, "...", timestamp="20261212_000005")
    assert empty_name == tmp_path / "20261212_000005"


def test_process_batch_logic_auto_names_output_for_archives_only(tmp_path, monkeypatch):
    from ui import logic

    archive = tmp_path / "Vol 01 - Ch 02.cbz"
    img_bytes = io.BytesIO()
    Image.new("RGB", (8, 8)).save(img_bytes, format="PNG")
    with ZipFile(archive, "w") as zf:
        zf.writestr("001.png", img_bytes.getvalue())

    loose_img = tmp_path / "page1.png"
    loose_img.write_bytes(img_bytes.getvalue())

    captured_dirs: list[Path] = []

    def fake_batch_translate(input_dir, config, output_dir=None, **_):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        captured_dirs.append(out)
        return {"success_count": 1, "error_count": 0, "errors": {}}

    monkeypatch.setattr(logic, "validate_core_inputs", lambda **_: tmp_path)
    monkeypatch.setattr(logic, "batch_translate_images", fake_batch_translate)

    out_base = tmp_path / "output"
    config = MangaTranslatorConfig(device=torch.device("cpu"))

    res1 = logic.process_batch_logic(
        str(archive), config, "Font", tmp_path, tmp_path, output_base_dir=out_base
    )
    assert res1["output_path"] == out_base / "Vol 01 - Ch 02"

    # Second run of the same archive gets a collision suffix
    res2 = logic.process_batch_logic(
        str(archive), config, "Font", tmp_path, tmp_path, output_base_dir=out_base
    )
    assert res2["output_path"] == out_base / "Vol 01 - Ch 02_2"

    # Loose image lists still use timestamp directories
    res3 = logic.process_batch_logic(
        [str(loose_img)], config, "Font", tmp_path, tmp_path, output_base_dir=out_base
    )
    assert res3["output_path"].parent == out_base
    assert res3["output_path"].name != "page1"
    assert len(res3["output_path"].name) == 15  # YYYYMMDD_HHMMSS
    assert captured_dirs == [
        res1["output_path"],
        res2["output_path"],
        res3["output_path"],
    ]


def test_cli_batch_archive_auto_names_output_dir(monkeypatch, tmp_path):
    import sys

    import main as cli_main
    from utils import logging as log_mod

    archive = tmp_path / "Series Ch05.cbz"
    img_bytes = io.BytesIO()
    Image.new("RGB", (8, 8)).save(img_bytes, format="PNG")
    with ZipFile(archive, "w") as zf:
        zf.writestr("001.png", img_bytes.getvalue())

    captured: list[Path | None] = []

    def fake_batch(input_path, config, output_dir=None, **_):
        captured.append(output_dir)
        return {"success_count": 1, "error_count": 0, "errors": {}}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "batch_translate_images", fake_batch)
    monkeypatch.setattr(log_mod, "log_message", lambda *_, **__: None)
    monkeypatch.setattr(log_mod, "init_file_logging", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--batch", "--input", str(archive), "--test-mode"],
    )

    cli_main.main()
    assert captured == [Path("output") / "Series Ch05"]
