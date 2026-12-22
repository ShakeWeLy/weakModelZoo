"""Unit tests for tools/dataset_scene_split/scene_audit_split.py."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.dataset_scene_split.scene_audit_split import main as cli_main  # noqa: E402


def _make_scene_image(path: Path, pattern: str, jitter: float = 0.0, seed: int = 0) -> None:
    """Create distinct synthetic 96x64 scenes so visual descriptors separate them cleanly."""
    rng = np.random.default_rng(seed)
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    if pattern == "sunset":
        arr[..., 0] = 220 - 1.5 * yy
        arr[..., 1] = 130 - 0.8 * yy
        arr[..., 2] = 70 + 0.6 * xx
        arr[40:, :] *= 0.25
    elif pattern == "court":
        arr[..., 0] = 35
        arr[..., 1] = 165
        arr[..., 2] = 155
        arr[12:24, :] = [190, 60, 80]
        arr[30:54, 24:72] = [210, 80, 110]
    elif pattern == "forest":
        arr[..., 0] = 50 + 35 * np.sin(xx * 0.45) * np.cos(yy * 0.45)
        arr[..., 1] = 120 + 50 * np.cos(xx * 0.35 + yy * 0.25)
        arr[..., 2] = 45 + 25 * np.sin(yy * 0.5)
    elif pattern == "night":
        arr[..., 0] = 25 + 15 * (yy / h)
        arr[..., 1] = 30 + 20 * (yy / h)
        arr[..., 2] = 55 + 35 * (1.0 - yy / h)
        arr[46:50, 10:86] = [235, 210, 120]
    else:
        raise ValueError(pattern)

    if jitter > 0:
        arr = arr + rng.normal(0.0, jitter, size=arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=95)


def _write_yolo_label(path: Path, box_px: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    norm = box_px / 640.0
    path.write_text(f"0 0.500000 0.500000 {norm:.6f} {norm:.6f}\n", encoding="utf-8")


def _build_synthetic_leaked_dataset(base: Path) -> None:
    """Build 4 visual scenes intentionally leaked across train/val/test."""
    # Each scene has frames in train, val, and test (same background, tiny noise)
    plan = [
        ("sunset", "train", "s0_tr_1", 10.0),
        ("sunset", "train", "s0_tr_2", 12.0),
        ("sunset", "val", "s0_va_1", 11.0),
        ("sunset", "test", "s0_te_1", 10.5),
        ("court", "train", "s1_tr_1", 20.0),
        ("court", "train", "s1_tr_2", 22.0),
        ("court", "val", "s1_va_1", 18.0),
        ("court", "test", "s1_te_1", 19.0),
        ("forest", "train", "s2_tr_1", 14.0),
        ("forest", "test", "s2_te_1", 13.0),
        ("night", "train", "s3_tr_1", 28.0),
        ("night", "val", "s3_va_1", 26.0),
    ]
    for i, (pattern, sp, stem, box_px) in enumerate(plan):
        _make_scene_image(base / "images" / sp / f"{stem}.jpg", pattern, jitter=1.5, seed=i)
        _write_yolo_label(base / "labels" / sp / f"{stem}.txt", box_px)
    (base / "data.yaml").write_text("nc: 1\nnames: ['drone']\n", encoding="utf-8")


def test_group_and_split_prevents_scene_leakage_and_respects_manual_merge(tmp_path: Path) -> None:
    src = tmp_path / "Det_Fly"
    review = tmp_path / "Det_Fly_SceneReview"
    dest = tmp_path / "Det_Fly_SceneSplit"
    _build_synthetic_leaked_dataset(src)

    # Stage 1: group
    rc = cli_main(["group", "--data-dir", str(src), "--out-dir", str(review), "--link-mode", "copy", "--workers", "2"])
    assert rc == 0
    assert (review / "leakage_audit.md").is_file()
    assert (review / "montages" / "_overview_all_scenes.jpg").is_file()

    audit = json.loads((review / "leakage_audit.json").read_text(encoding="utf-8"))
    assert audit["total_images"] == 12
    assert audit["num_clusters"] == 4
    # Every val/test image shared a scene cluster with train in the original leaked split
    assert audit["cross_split_leakage"]["val_cluster_leak_rate"] == 1.0
    assert audit["cross_split_leakage"]["test_cluster_leak_rate"] == 1.0

    # Simulate human review: merge cluster 3 into cluster 2 (leaving 3 scene folders)
    cluster_dirs = sorted(d for d in (review / "clusters").iterdir() if d.is_dir())
    assert len(cluster_dirs) == 4
    for f in cluster_dirs[3].iterdir():
        shutil.move(str(f), str(cluster_dirs[2] / f.name))
    cluster_dirs[3].rmdir()

    # Stage 2: split
    rc = cli_main(["split", "--review-dir", str(review), "--dest-dir", str(dest), "--link-mode", "copy", "--seed", "42"])
    assert rc == 0
    assert (dest / "data.yaml").is_file()
    rep = json.loads((dest / "split_report.json").read_text(encoding="utf-8"))
    assert rep["total_scenes"] == 3
    assert rep["total_assigned_images"] == 12

    # Check zero scene overlap and all images + labels materialized
    s_tr = set(rep["splits"]["train"]["scenes"])
    s_va = set(rep["splits"]["val"]["scenes"])
    s_te = set(rep["splits"]["test"]["scenes"])
    assert s_tr and s_va and s_te
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
    for sp in ("train", "val", "test"):
        imgs = list((dest / "images" / sp).glob("*.jpg"))
        lbls = list((dest / "labels" / sp).glob("*.txt"))
        assert len(imgs) == rep["splits"][sp]["images"]
        assert len(lbls) == len(imgs)


def test_split_rejects_duplicate_image_across_folders(tmp_path: Path) -> None:
    src = tmp_path / "Det_Fly"
    review = tmp_path / "Det_Fly_SceneReview"
    dest = tmp_path / "Det_Fly_SceneSplit"
    _build_synthetic_leaked_dataset(src)

    assert cli_main(["group", "--data-dir", str(src), "--out-dir", str(review), "--link-mode", "copy", "--workers", "2"]) == 0
    cluster_dirs = sorted(d for d in (review / "clusters").iterdir() if d.is_dir())
    first_img = next(cluster_dirs[0].glob("*.jpg"))
    # Simulate accidental copy instead of move
    shutil.copy2(first_img, cluster_dirs[1] / first_img.name)

    with pytest.raises(ValueError, match="同时出现在两个场景文件夹中"):
        cli_main(["split", "--review-dir", str(review), "--dest-dir", str(dest), "--link-mode", "copy"])


def test_assign_groups_enforces_multi_scene_eval_constraints() -> None:
    from tools.dataset_scene_split.scene_audit_split import _assign_groups

    groups = [
        {"scene": f"scene_{i:03d}", "total": tot, "tiny_lt16": tiny, "num_boxes": tot}
        for i, (tot, tiny) in enumerate(
            [
                (1701, 734),
                (1586, 1055),
                (1182, 719),
                (1126, 315),
                (1020, 674),
                (887, 357),
                (806, 437),
                (599, 370),
                (380, 1),
                (379, 83),
                (335, 158),
            ]
        )
    ]
    assign = _assign_groups(groups, ratios=(0.70, 0.15, 0.15), seed=42, min_scenes=(5, 2, 3))
    counts = [sum(1 for sp in assign.values() if sp == k) for k in range(3)]
    assert counts[0] >= 5 and counts[1] >= 2 and counts[2] >= 3

    # Verify must_split_pairs separates (4, 10) and (0, 1)
    assign_pairs = _assign_groups(
        groups,
        ratios=(0.70, 0.15, 0.15),
        seed=42,
        min_scenes=(5, 2, 3),
        must_split_pairs=[(4, 10), (0, 1)],
    )
    assert assign_pairs["scene_004"] != assign_pairs["scene_010"]
    assert assign_pairs["scene_000"] != assign_pairs["scene_001"]


def test_explicit_assignment_and_validation_errors(tmp_path: Path) -> None:
    src = tmp_path / "Det_Fly"
    review = tmp_path / "Det_Fly_SceneReview"
    dest = tmp_path / "Det_Fly_SceneSplit"
    _build_synthetic_leaked_dataset(src)

    assert cli_main(["group", "--data-dir", str(src), "--out-dir", str(review), "--link-mode", "copy", "--workers", "2"]) == 0
    cluster_dirs = sorted(d.name for d in (review / "clusters").iterdir() if d.is_dir())
    assert len(cluster_dirs) == 4

    spec = f"train={cluster_dirs[0]},{cluster_dirs[1]};val={cluster_dirs[2]};test={cluster_dirs[3]}"
    assert (
        cli_main(
            [
                "split",
                "--review-dir",
                str(review),
                "--dest-dir",
                str(dest),
                "--link-mode",
                "copy",
                "--explicit-assignment",
                spec,
            ]
        )
        == 0
    )
    rep = json.loads((dest / "split_report.json").read_text(encoding="utf-8"))
    assert rep["assignment_mode"] == "explicit"
    assert rep["splits"]["train"]["scenes"] == [cluster_dirs[0], cluster_dirs[1]]
    assert rep["splits"]["val"]["scenes"] == [cluster_dirs[2]]
    assert rep["splits"]["test"]["scenes"] == [cluster_dirs[3]]

    # Missing scene must raise ValueError cleanly
    bad_spec = f"train={cluster_dirs[0]};val={cluster_dirs[2]};test={cluster_dirs[3]}"
    with pytest.raises(ValueError, match="漏掉了"):
        cli_main(
            [
                "split",
                "--review-dir",
                str(review),
                "--dest-dir",
                str(dest),
                "--link-mode",
                "copy",
                "--overwrite",
                "--explicit-assignment",
                bad_spec,
            ]
        )


