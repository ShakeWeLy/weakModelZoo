#!/usr/bin/env python3
"""Visual scene clustering, cross-split leakage audit, and scene-grouped splitting.

Two-stage workflow so humans can review/merge scene folders before splitting:

Stage 1 (``group``):
    Scan a YOLO-format dataset (``images/{train,val,test}`` & ``labels/{train,val,test}``),
    cluster visually similar scenes (connected-component grouping on downsampled spatial RGB
    appearance + spatial gradient structure), measure cross-split background leakage, and write
    pure image folders under ``<out-dir>/clusters/scene_XXX_nYYYY/`` plus visual contact sheets
    under ``<out-dir>/montages/`` and ``leakage_audit.{md,json}``.

Stage 2 (``split``):
    After the user reviews/merges/renames/moves folders in ``<review-dir>/clusters/``,
    read the final scene folders and assign each scene folder atomically to ``train``, ``val``,
    or ``test`` (zero scene overlap across splits), balancing image counts and object scales.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS_ORDER = ("train", "val", "test")


@dataclass
class ImageRecord:
    """Metadata and visual statistics for one dataset image."""

    idx: int
    orig_split: str
    img_path: Path
    lbl_path: Path | None
    orig_name: str
    review_name: str
    num_boxes: int
    tiny_lt16: int
    small_16_32: int
    other_ge32: int


class UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _discover_images(data_dir: Path, img_size: int) -> list[ImageRecord]:
    """Discover images and matching YOLO labels across train/val/test."""
    raw_items: list[tuple[str, Path, Path | None]] = []
    for split in SPLITS_ORDER:
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS:
                lbl = lbl_dir / f"{p.stem}.txt"
                raw_items.append((split, p.resolve(), lbl.resolve() if lbl.is_file() else None))

    if not raw_items:
        raise FileNotFoundError(
            f"未在 {data_dir}/images/{{train,val,test}} 下找到任何支持的图片 ({sorted(IMAGE_EXTS)})"
        )

    name_counts = Counter(p.name for _, p, _ in raw_items)
    records: list[ImageRecord] = []
    for idx, (split, img_p, lbl_p) in enumerate(raw_items):
        review_name = img_p.name if name_counts[img_p.name] == 1 else f"{split}__{img_p.name}"
        num_boxes = tiny = small = other = 0
        if lbl_p is not None and lbl_p.is_file():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                w = float(parts[3]) * img_size
                h = float(parts[4]) * img_size
                side = max(w, h)
                num_boxes += 1
                if side < 16.0:
                    tiny += 1
                elif side < 32.0:
                    small += 1
                else:
                    other += 1
        records.append(
            ImageRecord(
                idx=idx,
                orig_split=split,
                img_path=img_p,
                lbl_path=lbl_p,
                orig_name=img_p.name,
                review_name=review_name,
                num_boxes=num_boxes,
                tiny_lt16=tiny,
                small_16_32=small,
                other_ge32=other,
            )
        )
    return records


def _extract_single_feature(path: Path, grid_w: int, grid_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Load downsampled spatial RGB and spatial gradient magnitude descriptors."""
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (grid_w * 4, grid_h * 4))
        rgb_im = im.convert("RGB").resize((grid_w, grid_h), Image.BILINEAR)
        arr = np.asarray(rgb_im, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = (gx + gy).reshape(-1)
    return arr.reshape(-1), grad


def _extract_features(
    records: list[ImageRecord], grid_w: int, grid_h: int, workers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw + L2-normalized RGB and gradient feature matrices in parallel."""
    paths = [r.img_path for r in records]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        feats = list(ex.map(lambda p: _extract_single_feature(p, grid_w, grid_h), paths))
    rgbs = np.stack([f[0] for f in feats], axis=0).astype(np.float32, copy=False)
    grads = np.stack([f[1] for f in feats], axis=0).astype(np.float32, copy=False)
    rgb_n = rgbs / np.maximum(np.linalg.norm(rgbs, axis=1, keepdims=True), 1e-8)
    grad_n = grads / np.maximum(np.linalg.norm(grads, axis=1, keepdims=True), 1e-8)
    return rgbs, grads, rgb_n, grad_n


def _cluster_scenes(
    rgbs: np.ndarray,
    rgb_n: np.ndarray,
    grad_n: np.ndarray,
    cos_th: float,
    grad_th: float,
    l1_th: float,
    block_size: int = 512,
) -> tuple[list[list[int]], dict[int, float], dict[int, float]]:
    """Cluster visually matching scenes via chunked similarity & union-find.

    Returns:
        clusters: List of index lists sorted descending by cluster size.
        nn_cos_any: Best other-image RGB cosine similarity per index (if needed).
        nn_l1_any: Reserved summary hook (empty unless computed).
    """
    n = rgbs.shape[0]
    uf = UnionFind(n)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        c_rgb = rgb_n[start:end] @ rgb_n[start:].T
        c_grad = grad_n[start:end] @ grad_n[start:].T
        mask = (c_rgb >= cos_th) & (c_grad >= grad_th)
        local_r, rel_c = np.where(mask)
        global_r = start + local_r
        global_c = start + rel_c
        upper = global_c > global_r
        if not np.any(upper):
            continue
        gr = global_r[upper]
        gc = global_c[upper]
        diffs = np.mean(np.abs(rgbs[gr] - rgbs[gc]), axis=1)
        ok = diffs <= l1_th
        for r_idx, c_idx in zip(gr[ok].tolist(), gc[ok].tolist()):
            uf.union(r_idx, c_idx)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    clusters = sorted(groups.values(), key=lambda c: (-len(c), c[0]))
    return clusters, {}, {}


def _compute_nn_to_train(
    records: list[ImageRecord],
    rgbs: np.ndarray,
    rgb_n: np.ndarray,
    block_size: int = 512,
) -> dict[str, dict[str, Any]]:
    """Compute exact nearest-neighbor visual similarity from val/test images to train."""
    train_idx = [r.idx for r in records if r.orig_split == "train"]
    if not train_idx:
        return {}
    tr_rgb = rgbs[train_idx]
    tr_n = rgb_n[train_idx]
    stats: dict[str, dict[str, Any]] = {}
    for split in ("val", "test"):
        eval_idx = [r.idx for r in records if r.orig_split == split]
        if not eval_idx:
            continue
        max_cos = np.empty(len(eval_idx), dtype=np.float32)
        min_l1 = np.empty(len(eval_idx), dtype=np.float32)
        for s in range(0, len(eval_idx), block_size):
            e = min(s + block_size, len(eval_idx))
            batch_idx = eval_idx[s:e]
            sim = rgb_n[batch_idx] @ tr_n.T
            best_j = np.argmax(sim, axis=1)
            max_cos[s:e] = sim[np.arange(e - s), best_j]
            min_l1[s:e] = np.mean(np.abs(rgbs[batch_idx] - tr_rgb[best_j]), axis=1)
        n_eval = len(eval_idx)
        stats[split] = {
            "count": n_eval,
            "nn_cos_ge_099_and_l1_le_006": int(np.sum((max_cos >= 0.99) & (min_l1 <= 0.06))),
            "nn_cos_ge_0985_and_l1_le_008": int(np.sum((max_cos >= 0.985) & (min_l1 <= 0.08))),
            "nn_cos_ge_098_and_l1_le_010": int(np.sum((max_cos >= 0.98) & (min_l1 <= 0.10))),
            "median_max_cos": round(float(np.median(max_cos)), 5),
            "median_min_l1": round(float(np.median(min_l1)), 5),
        }
    return stats


def _materialize_file(src: Path, dst: Path, link_mode: str) -> None:
    """Create symlink, hardlink, or file copy cleanly."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "symlink":
        os.symlink(src, dst)
    elif link_mode == "hardlink":
        os.link(src, dst)
    elif link_mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"不支持的 link_mode: {link_mode}")


def _render_cluster_montage(
    scene_name: str,
    member_records: list[ImageRecord],
    out_path: Path,
    max_samples: int = 12,
    thumb_w: int = 240,
    thumb_h: int = 135,
) -> None:
    """Save a contact-sheet preview image for one scene cluster."""
    cols = min(4, max(1, len(member_records)))
    sample_count = min(max_samples, len(member_records))
    if sample_count == len(member_records):
        chosen = member_records
    else:
        indices = np.linspace(0, len(member_records) - 1, sample_count, dtype=int).tolist()
        chosen = [member_records[i] for i in indices]

    rows = math.ceil(len(chosen) / cols)
    header_h = 34
    canvas = Image.new("RGB", (cols * thumb_w, header_h + rows * thumb_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    sc = Counter(r.orig_split for r in member_records)
    tiny = sum(r.tiny_lt16 for r in member_records)
    header = (
        f"{scene_name} | total={len(member_records)} | "
        f"train={sc['train']} val={sc['val']} test={sc['test']} | <16px={tiny}"
    )
    draw.text((10, 10), header, fill=(245, 225, 140))

    for i, rec in enumerate(chosen):
        r = i // cols
        c = i % cols
        x0, y0 = c * thumb_w, header_h + r * thumb_h
        with Image.open(rec.img_path) as im:
            if im.format == "JPEG":
                im.draft("RGB", (thumb_w, thumb_h))
            thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.BILINEAR)
        canvas.paste(thumb, (x0, y0))
        draw.rectangle((x0 + 2, y0 + 2, x0 + 138, y0 + 18), fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 4), f"{rec.orig_split}:{rec.orig_name}", fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=85)


def _render_overview_pages(
    cluster_entries: list[tuple[str, list[ImageRecord]]],
    montages_dir: Path,
    per_page: int = 24,
    thumb_w: int = 160,
    thumb_h: int = 90,
) -> list[Path]:
    """Render compact paginated overview strips (up to 4 frames per cluster)."""
    if not cluster_entries:
        return []
    saved: list[Path] = []
    label_w = 210
    n_pages = math.ceil(len(cluster_entries) / per_page)
    for page_idx in range(n_pages):
        chunk = cluster_entries[page_idx * per_page : (page_idx + 1) * per_page]
        canvas = Image.new("RGB", (label_w + 4 * thumb_w, len(chunk) * thumb_h), (22, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for row_i, (scene_name, recs) in enumerate(chunk):
            y0 = row_i * thumb_h
            sc = Counter(r.orig_split for r in recs)
            draw.text((8, y0 + 14), scene_name, fill=(255, 220, 120))
            draw.text((8, y0 + 34), f"n={len(recs)} (<16px={sum(r.tiny_lt16 for r in recs)})", fill=(220, 220, 220))
            draw.text((8, y0 + 54), f"tr:{sc['train']} va:{sc['val']} te:{sc['test']}", fill=(160, 210, 255))
            idxs = sorted({0, len(recs) // 3, (2 * len(recs)) // 3, len(recs) - 1})
            if len(recs) >= 4:
                idxs = np.linspace(0, len(recs) - 1, 4, dtype=int).tolist()
            for col_i, idx in enumerate(idxs[:4]):
                with Image.open(recs[idx].img_path) as im:
                    if im.format == "JPEG":
                        im.draft("RGB", (thumb_w, thumb_h))
                    thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.BILINEAR)
                canvas.paste(thumb, (label_w + col_i * thumb_w, y0))
        out_name = "_overview_all_scenes.jpg" if n_pages == 1 else f"_overview_p{page_idx + 1:02d}.jpg"
        out_p = montages_dir / out_name
        canvas.save(out_p, quality=85)
        saved.append(out_p)
    return saved


def _find_merge_candidates(
    cluster_entries: list[tuple[str, list[ImageRecord]]],
    rgb_n: np.ndarray,
    top_k: int = 40,
    min_centroid_cos: float = 0.96,
) -> list[dict[str, Any]]:
    """Suggest pairs of clusters whose visual centroids are close (helpful for manual merge review)."""
    if len(cluster_entries) < 2:
        return []
    centroids = []
    for _, recs in cluster_entries:
        vec = np.mean(rgb_n[[r.idx for r in recs]], axis=0)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
        centroids.append(vec)
    mat = np.stack(centroids, axis=0)
    sim = mat @ mat.T
    pairs: list[dict[str, Any]] = []
    m = len(cluster_entries)
    for i in range(m):
        for j in range(i + 1, m):
            s = float(sim[i, j])
            if s >= min_centroid_cos:
                pairs.append(
                    {
                        "scene_a": cluster_entries[i][0],
                        "n_a": len(cluster_entries[i][1]),
                        "scene_b": cluster_entries[j][0],
                        "n_b": len(cluster_entries[j][1]),
                        "centroid_cos": round(s, 5),
                    }
                )
    pairs.sort(key=lambda d: (-d["centroid_cos"], -(d["n_a"] + d["n_b"])))
    return pairs[:top_k]


def cmd_group(args: argparse.Namespace) -> Path:
    """Execute Stage 1: leakage audit + visual scene folder grouping."""
    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir == data_dir:
        raise ValueError("--out-dir 不能与 --data-dir 相同")

    clusters_dir = out_dir / "clusters"
    montages_dir = out_dir / "montages"
    if out_dir.exists() and not args.overwrite:
        if clusters_dir.exists() and any(clusters_dir.iterdir()):
            raise FileExistsError(f"输出目录已存在非空 clusters: {clusters_dir}（如需重跑请加 --overwrite）")
    if clusters_dir.exists():
        shutil.rmtree(clusters_dir)
    if montages_dir.exists():
        shutil.rmtree(montages_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters_dir.mkdir(parents=True, exist_ok=True)
    montages_dir.mkdir(parents=True, exist_ok=True)

    records = _discover_images(data_dir, img_size=args.img_size)
    print(f"[1/5] 已加载 {len(records)} 张图像 metadata ({Counter(r.orig_split for r in records)})", flush=True)

    rgbs, _, rgb_n, grad_n = _extract_features(records, args.grid_w, args.grid_h, args.workers)
    print(f"[2/5] 已提取视觉背景特征 ({args.grid_w}x{args.grid_h} RGB + 空间梯度)", flush=True)

    clusters_idx, _, _ = _cluster_scenes(
        rgbs=rgbs,
        rgb_n=rgb_n,
        grad_n=grad_n,
        cos_th=args.cos_th,
        grad_th=args.grad_th,
        l1_th=args.l1_th,
    )
    print(
        f"[3/5] 聚类完成: 共 {len(clusters_idx)} 个场景簇 "
        f"(cos>={args.cos_th}, grad>={args.grad_th}, l1<={args.l1_th})",
        flush=True,
    )

    cluster_entries: list[tuple[str, list[ImageRecord]]] = []
    manifest_items: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for cid, member_indices in enumerate(clusters_idx):
        recs = [records[i] for i in member_indices]
        scene_name = f"scene_{cid:03d}_n{len(recs):04d}"
        cluster_entries.append((scene_name, recs))
        scene_dir = clusters_dir / scene_name
        scene_dir.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            _materialize_file(rec.img_path, scene_dir / rec.review_name, args.link_mode)
            manifest_items[rec.review_name] = {
                "orig_split": rec.orig_split,
                "orig_name": rec.orig_name,
                "img_path": str(rec.img_path),
                "lbl_path": str(rec.lbl_path) if rec.lbl_path is not None else None,
                "num_boxes": rec.num_boxes,
                "tiny_lt16": rec.tiny_lt16,
                "small_16_32": rec.small_16_32,
                "other_ge32": rec.other_ge32,
                "initial_scene": scene_name,
            }

        sc = Counter(r.orig_split for r in recs)
        summary_rows.append(
            {
                "scene": scene_name,
                "total": len(recs),
                "orig_train": sc["train"],
                "orig_val": sc["val"],
                "orig_test": sc["test"],
                "tiny_lt16": sum(r.tiny_lt16 for r in recs),
                "small_16_32": sum(r.small_16_32 for r in recs),
                "other_ge32": sum(r.other_ge32 for r in recs),
                "has_train_and_val": int(sc["train"] > 0 and sc["val"] > 0),
                "has_train_and_test": int(sc["train"] > 0 and sc["test"] > 0),
                "has_all_three": int(sc["train"] > 0 and sc["val"] > 0 and sc["test"] > 0),
            }
        )

    print("[4/5] 正在生成审核拼图 (montages/) 与泄漏审计报告...", flush=True)
    for scene_name, recs in cluster_entries[: args.max_montage_clusters]:
        _render_cluster_montage(
            scene_name=scene_name,
            member_records=recs,
            out_path=montages_dir / f"{scene_name}.jpg",
            max_samples=args.samples_per_montage,
        )
    overview_pages = _render_overview_pages(cluster_entries, montages_dir)

    nn_stats = _compute_nn_to_train(records, rgbs, rgb_n)
    merge_hints = _find_merge_candidates(cluster_entries, rgb_n)

    orig_counts = Counter(r.orig_split for r in records)
    val_leaked = sum(r["orig_val"] for r in summary_rows if r["orig_train"] > 0)
    test_leaked = sum(r["orig_test"] for r in summary_rows if r["orig_train"] > 0)
    clusters_with_tr_va = sum(r["has_train_and_val"] for r in summary_rows)
    clusters_with_tr_te = sum(r["has_train_and_test"] for r in summary_rows)
    clusters_with_all3 = sum(r["has_all_three"] for r in summary_rows)

    audit_data = {
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "total_images": len(records),
        "orig_split_counts": dict(orig_counts),
        "clustering_params": {
            "cos_th": args.cos_th,
            "grad_th": args.grad_th,
            "l1_th": args.l1_th,
            "grid_w": args.grid_w,
            "grid_h": args.grid_h,
        },
        "num_clusters": len(summary_rows),
        "num_singletons": sum(1 for r in summary_rows if r["total"] == 1),
        "cross_split_leakage": {
            "clusters_sharing_train_and_val": clusters_with_tr_va,
            "clusters_sharing_train_and_test": clusters_with_tr_te,
            "clusters_sharing_all_three": clusters_with_all3,
            "val_images_in_train_clusters": val_leaked,
            "val_cluster_leak_rate": round(val_leaked / max(1, orig_counts["val"]), 4),
            "test_images_in_train_clusters": test_leaked,
            "test_cluster_leak_rate": round(test_leaked / max(1, orig_counts["test"]), 4),
        },
        "nearest_neighbor_to_train": nn_stats,
        "merge_candidates_hint": merge_hints,
        "overview_pages": [str(p) for p in overview_pages],
    }

    with (out_dir / "cluster_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    src_yaml = data_dir / "data.yaml"
    manifest = {
        "data_dir": str(data_dir),
        "data_yaml_text": src_yaml.read_text(encoding="utf-8") if src_yaml.is_file() else None,
        "img_size": args.img_size,
        "items": manifest_items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "leakage_audit.json").write_text(json.dumps(audit_data, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# 数据集同场景跨集泄漏审计与场景聚类报告",
        "",
        f"- 原数据集目录：`{data_dir}`（共 `{len(records)}` 张：`train={orig_counts['train']}`, `val={orig_counts['val']}`, `test={orig_counts['test']}`）",
        f"- 聚类参数：`cos_th={args.cos_th}`, `grad_th={args.grad_th}`, `l1_th={args.l1_th}`（网格 `{args.grid_w}x{args.grid_h}`）",
        f"- 聚出场景文件夹数：**{len(summary_rows)}** 个（单图孤立簇 `{audit_data['num_singletons']}` 个），已输出到：`{clusters_dir}`",
        "",
        "## 一、原划分跨集泄漏定量诊断",
        "",
        f"- 同时包含 `train` 与 `val` 的场景簇：**{clusters_with_tr_va} / {len(summary_rows)}**",
        f"- 同时包含 `train` 与 `test` 的场景簇：**{clusters_with_tr_te} / {len(summary_rows)}**（三集全跨：`{clusters_with_all3}` 个）",
        f"- 原 `val` 落在 `train` 同场景簇的比例：**{val_leaked} / {orig_counts['val']} ({audit_data['cross_split_leakage']['val_cluster_leak_rate'] * 100:.1f}%)**",
        f"- 原 `test` 落在 `train` 同场景簇的比例：**{test_leaked} / {orig_counts['test']} ({audit_data['cross_split_leakage']['test_cluster_leak_rate'] * 100:.1f}%)**",
    ]
    if nn_stats:
        md_lines.extend(["", "| Split | 样本数 | 与 `train` 最近邻极近 (`cos>=0.99 & l1<=0.06`) | 较近 (`cos>=0.985 & l1<=0.08`) | 最近邻中位 `cos` / `L1` |", "|---|---:|---:|---:|---|"])
        for sp, st in nn_stats.items():
            cnt = max(1, st["count"])
            n99 = st["nn_cos_ge_099_and_l1_le_006"]
            n985 = st["nn_cos_ge_0985_and_l1_le_008"]
            md_lines.append(
                f"| `{sp}` | {st['count']} | {n99} ({n99 / cnt * 100:.1f}%) | {n985} ({n985 / cnt * 100:.1f}%) | "
                f"{st['median_max_cos']} / {st['median_min_l1']} |"
            )

    md_lines.extend([
        "",
        "## 二、场景簇明细（按帧数降序前 30 个）",
        "",
        "| 场景文件夹 | 总数 | 原 train | 原 val | 原 test | `<16px` | `16~32px` | `>=32px` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary_rows[:30]:
        md_lines.append(
            f"| `{r['scene']}` | {r['total']} | {r['orig_train']} | {r['orig_val']} | {r['orig_test']} | "
            f"{r['tiny_lt16']} | {r['small_16_32']} | {r['other_ge32']} |"
        )

    if merge_hints:
        md_lines.extend([
            "",
            "## 三、疑似同一场景不同视角/微移（建议人工复核是否合并文件夹）",
            "",
            "| 场景 A | 帧数 | 场景 B | 帧数 | 质心余弦相似度 |",
            "|---|---:|---|---:|---:|",
        ])
        for h in merge_hints:
            md_lines.append(
                f"| `{h['scene_a']}` | {h['n_a']} | `{h['scene_b']}` | {h['n_b']} | {h['centroid_cos']:.5f} |"
            )

    md_lines.extend([
        "",
        "## 四、人工审核说明（确认后执行第二阶段 `split`）",
        "",
        f"1. 查看总览拼图：`{montages_dir}`（尤其是 `_overview_*.jpg` 与高相似候选对）。",
        f"2. 在 `{clusters_dir}` 中可以直接调整场景文件夹：",
        "   - **合并同场景**：直接把 `scene_B/*` 移进 `scene_A/`（注意是**移动**不是复制，空文件夹可删可留）；",
        "   - **拆分误并场景**：在 `clusters/` 下新建任意名称子文件夹，把误并的图片移动过去；",
        "   - 保持每张图片文件名不变，脚本会通过 `manifest.json` 自动回溯原图和标签。",
        "3. 审核完成后，运行 `split` 子命令正式按场景簇隔离切分 `train/val/test`。",
    ])
    (out_dir / "leakage_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[5/5] 审核包已就绪: {out_dir}", flush=True)
    return out_dir


def _parse_must_split_pairs(spec: str, scene_to_idx: dict[str, int]) -> list[tuple[int, int]]:
    """Parse ``a:b,c:d`` scene mutual-exclusion constraints into index pairs."""
    pairs: list[tuple[int, int]] = []
    if not spec.strip():
        return pairs
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"--must-split-pairs 项需为 sceneA:sceneB 格式，收到: {token!r}")
        a, b = (x.strip() for x in token.split(":", 1))
        if a not in scene_to_idx or b not in scene_to_idx:
            raise KeyError(f"--must-split-pairs 中的场景不存在于 clusters/: {token!r}")
        if a == b:
            raise ValueError(f"--must-split-pairs 不能指定同一个场景: {token!r}")
        pairs.append((scene_to_idx[a], scene_to_idx[b]))
    return pairs


def _parse_explicit_assignment(spec: str, valid_scenes: set[str]) -> dict[str, int]:
    """Parse JSON path or ``train=a,b;val=c;test=d`` explicit scene assignment."""
    p = Path(spec).expanduser()
    if p.is_file():
        raw_map = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            raise ValueError(f"--explicit-assignment JSON 必须为 dict，收到: {type(raw_map).__name__}")
    else:
        raw_map = {}
        for part in spec.split(";"):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"--explicit-assignment 段落缺少 '=': {part!r}")
            sp_name, items_str = part.split("=", 1)
            raw_map[sp_name.strip()] = [x.strip() for x in items_str.split(",") if x.strip()]

    assignment: dict[str, int] = {}
    for sp_idx, sp_name in enumerate(SPLITS_ORDER):
        scene_list = raw_map.get(sp_name)
        if not scene_list:
            raise ValueError(f"--explicit-assignment 缺少或为空 split: {sp_name!r}")
        for sc in scene_list:
            if sc not in valid_scenes:
                raise KeyError(f"--explicit-assignment 指定了不存在或为空的场景文件夹: {sc!r}")
            if sc in assignment:
                raise ValueError(f"--explicit-assignment 将场景 {sc!r} 重复分配到了多个 split")
            assignment[sc] = sp_idx

    unknown_keys = set(raw_map.keys()) - set(SPLITS_ORDER)
    if unknown_keys:
        raise ValueError(f"--explicit-assignment 包含未知 split 键: {sorted(unknown_keys)}")

    missing = valid_scenes - set(assignment.keys())
    if missing:
        raise ValueError(f"--explicit-assignment 漏掉了 {len(missing)} 个场景文件夹: {sorted(missing)}")
    return assignment


def _assign_groups(
    groups: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    seed: int,
    restarts: int = 400,
    min_scenes: tuple[int, int, int] = (1, 1, 1),
    must_split_pairs: list[tuple[int, int]] = (),
) -> dict[str, int]:
    """Assign atomic scene folders to train/val/test (0/1/2) balancing count & scale ratios."""
    import itertools

    n_groups = len(groups)
    if sum(min_scenes) > n_groups:
        raise ValueError(
            f"总场景文件夹数 ({n_groups}) 小于最小约束之和 {min_scenes}={sum(min_scenes)}"
        )
    if n_groups < 3:
        raise ValueError(f"至少需要 3 个非空场景文件夹才能切分 train/val/test，当前只有 {n_groups} 个")

    total_imgs = sum(g["total"] for g in groups)
    total_tiny = sum(g["tiny_lt16"] for g in groups)
    target_imgs = [total_imgs * r for r in ratios]
    target_tiny = [total_tiny * r for r in ratios]
    tiny_rate_global = total_tiny / max(1, sum(g["num_boxes"] for g in groups))

    def score(assign: list[int] | tuple[int, ...]) -> float:
        s_imgs = [0, 0, 0]
        s_tiny = [0, 0, 0]
        s_boxes = [0, 0, 0]
        s_cnt = [0, 0, 0]
        for gi, sp in enumerate(assign):
            g = groups[gi]
            s_imgs[sp] += g["total"]
            s_tiny[sp] += g["tiny_lt16"]
            s_boxes[sp] += g["num_boxes"]
            s_cnt[sp] += 1
        deficit_cnt = sum(max(0, min_scenes[k] - s_cnt[k]) for k in range(3))
        if deficit_cnt > 0:
            return 1e8 * deficit_cnt
        pair_conflicts = sum(1 for a, b in must_split_pairs if assign[a] == assign[b])
        if pair_conflicts > 0:
            return 1e7 * pair_conflicts
        err_img = sum(((s_imgs[k] - target_imgs[k]) / max(1.0, target_imgs[k])) ** 2 for k in range(3))
        err_tiny = sum(((s_tiny[k] - target_tiny[k]) / max(1.0, target_tiny[k])) ** 2 for k in range(3))
        err_rate = sum((((s_tiny[k] / max(1, s_boxes[k])) - tiny_rate_global) ** 2) for k in range(3))
        return err_img * 3.0 + err_tiny * 1.5 + err_rate * 2.5

    # Exact global optimization when number of atomic scenes is small (<= 11 -> <= 177,147 states)
    if n_groups <= 11:
        best_assign_t: tuple[int, ...] | None = None
        best_cost = float("inf")
        for cand in itertools.product((0, 1, 2), repeat=n_groups):
            c = score(cand)
            if c < best_cost:
                best_cost = c
                best_assign_t = cand
        assert best_assign_t is not None and best_cost < 1e7
        return {groups[i]["scene"]: best_assign_t[i] for i in range(n_groups)}

    rng = random.Random(seed)
    best_assign: list[int] | None = None
    best_cost = float("inf")

    for trial in range(restarts):
        order = sorted(range(n_groups), key=lambda i: (-groups[i]["total"], rng.random()))
        assign = [-1] * n_groups
        cur_imgs = [0, 0, 0]
        cur_cnt = [0, 0, 0]
        for k_rank, gi in enumerate(order):
            need_sp = [k for k in range(3) if cur_cnt[k] < min_scenes[k]]
            if need_sp and (n_groups - k_rank) <= sum(min_scenes[k] - cur_cnt[k] for k in need_sp):
                sp = rng.choice(need_sp)
            elif k_rank < sum(min_scenes):
                sp = rng.choice(need_sp) if need_sp else max(
                    range(3),
                    key=lambda k: ((target_imgs[k] - cur_imgs[k]) / max(1.0, target_imgs[k])) + rng.uniform(-0.08, 0.08),
                )
            else:
                deficits = [
                    ((target_imgs[k] - cur_imgs[k]) / max(1.0, target_imgs[k])) + rng.uniform(-0.08, 0.08)
                    for k in range(3)
                ]
                sp = max(range(3), key=lambda k: deficits[k])
            assign[gi] = sp
            cur_imgs[sp] += groups[gi]["total"]
            cur_cnt[sp] += 1

        # Quick greedy 1-move local polish
        cur_cost = score(assign)
        for _ in range(n_groups * 2):
            improved = False
            for gi in range(n_groups):
                orig_sp = assign[gi]
                for cand_sp in range(3):
                    if cand_sp == orig_sp:
                        continue
                    assign[gi] = cand_sp
                    c = score(assign)
                    if c + 1e-12 < cur_cost:
                        cur_cost = c
                        orig_sp = cand_sp
                        improved = True
                    else:
                        assign[gi] = orig_sp
            if not improved:
                break

        if cur_cost < best_cost:
            best_cost = cur_cost
            best_assign = list(assign)

    assert best_assign is not None and best_cost < 1e7
    return {groups[i]["scene"]: best_assign[i] for i in range(n_groups)}


def cmd_split(args: argparse.Namespace) -> Path:
    """Execute Stage 2: turn reviewed scene folders into train/val/test YOLO dataset."""
    review_dir = args.review_dir.expanduser().resolve()
    dest_dir = args.dest_dir.expanduser().resolve()
    clusters_dir = review_dir / "clusters"
    manifest_path = review_dir / "manifest.json"
    if not clusters_dir.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"未在 {review_dir} 找到 clusters/ 与 manifest.json，请先执行 group 阶段")

    ratios_raw = [float(x.strip()) for x in args.ratios.split(",")]
    if len(ratios_raw) != 3 or any(r <= 0 for r in ratios_raw):
        raise ValueError(f"--ratios 必须为三个正数（train,val,test），收到: {args.ratios}")
    r_sum = sum(ratios_raw)
    ratios = (ratios_raw[0] / r_sum, ratios_raw[1] / r_sum, ratios_raw[2] / r_sum)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: dict[str, dict[str, Any]] = manifest["items"]

    seen_names: dict[str, str] = {}
    groups: list[dict[str, Any]] = []
    for scene_dir in sorted(d for d in clusters_dir.iterdir() if d.is_dir() and not d.name.startswith(".")):
        members: list[dict[str, Any]] = []
        for p in sorted(scene_dir.iterdir()):
            if not (p.is_file() or p.is_symlink()) or p.name.startswith(".") or p.suffix.lower() not in IMAGE_EXTS:
                continue
            if p.name in seen_names:
                raise ValueError(
                    f"图片 {p.name} 同时出现在两个场景文件夹中 ({seen_names[p.name]} 与 {scene_dir.name})，"
                    "请确保是移动而非复制后再执行 split"
                )
            if p.name not in items:
                raise KeyError(f"图片 {scene_dir.name}/{p.name} 不在 manifest.json 中，请勿修改文件名称")
            seen_names[p.name] = scene_dir.name
            members.append({"review_name": p.name, **items[p.name]})

        if not members:
            continue
        groups.append(
            {
                "scene": scene_dir.name,
                "total": len(members),
                "num_boxes": sum(m["num_boxes"] for m in members),
                "tiny_lt16": sum(m["tiny_lt16"] for m in members),
                "small_16_32": sum(m["small_16_32"] for m in members),
                "other_ge32": sum(m["other_ge32"] for m in members),
                "members": members,
            }
        )

    if dest_dir.exists() and not args.overwrite:
        if (dest_dir / "images").exists() and any((dest_dir / "images").iterdir()):
            raise FileExistsError(f"目标数据集已存在: {dest_dir}（如需重建请加 --overwrite）")
    for sub in ("images", "labels"):
        if (dest_dir / sub).exists():
            shutil.rmtree(dest_dir / sub)
    for split in SPLITS_ORDER:
        (dest_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    scene_names = {g["scene"] for g in groups}
    scene_to_idx = {g["scene"]: i for i, g in enumerate(groups)}
    must_split_pairs = _parse_must_split_pairs(getattr(args, "must_split_pairs", "") or "", scene_to_idx)

    explicit_spec = (getattr(args, "explicit_assignment", "") or "").strip()
    if explicit_spec:
        assignment_mode = "explicit"
        assignment = _parse_explicit_assignment(explicit_spec, scene_names)
        min_scenes = tuple(sum(1 for sp in assignment.values() if sp == k) for k in range(3))
    else:
        assignment_mode = "auto"
        if args.min_scenes:
            ms_raw = [int(x.strip()) for x in args.min_scenes.split(",")]
            if len(ms_raw) != 3 or any(x < 1 for x in ms_raw):
                raise ValueError(f"--min-scenes 必须为三个正整数（train,val,test），收到: {args.min_scenes}")
            min_scenes = (ms_raw[0], ms_raw[1], ms_raw[2])
        elif len(groups) >= 8:
            min_scenes = (max(3, len(groups) // 2), 2, 3)
        else:
            min_scenes = (1, 1, 1)

        assignment = _assign_groups(
            groups,
            ratios=ratios,
            seed=args.seed,
            min_scenes=min_scenes,
            must_split_pairs=must_split_pairs,
        )
    split_stats = {
        sp: {"images": 0, "scenes": [], "boxes": 0, "tiny_lt16": 0, "small_16_32": 0, "other_ge32": 0}
        for sp in SPLITS_ORDER
    }

    for g in groups:
        sp = SPLITS_ORDER[assignment[g["scene"]]]
        split_stats[sp]["scenes"].append(g["scene"])
        for m in g["members"]:
            src_img = Path(m["img_path"])
            out_img_name = m["review_name"]
            out_stem = Path(out_img_name).stem
            _materialize_file(src_img, dest_dir / "images" / sp / out_img_name, args.link_mode)
            if m["lbl_path"] is not None:
                _materialize_file(Path(m["lbl_path"]), dest_dir / "labels" / sp / f"{out_stem}.txt", args.link_mode)
            split_stats[sp]["images"] += 1
            split_stats[sp]["boxes"] += m["num_boxes"]
            split_stats[sp]["tiny_lt16"] += m["tiny_lt16"]
            split_stats[sp]["small_16_32"] += m["small_16_32"]
            split_stats[sp]["other_ge32"] += m["other_ge32"]

    yaml_text = manifest.get("data_yaml_text") or "nc: 1\nnames: ['drone']\n"
    (dest_dir / "data.yaml").write_text(yaml_text.rstrip() + "\n", encoding="utf-8")

    # Sanity check zero scene overlap
    assert not (set(split_stats["train"]["scenes"]) & set(split_stats["val"]["scenes"]))
    assert not (set(split_stats["train"]["scenes"]) & set(split_stats["test"]["scenes"]))
    assert not (set(split_stats["val"]["scenes"]) & set(split_stats["test"]["scenes"]))

    report = {
        "review_dir": str(review_dir),
        "dest_dir": str(dest_dir),
        "assignment_mode": assignment_mode,
        "must_split_pairs": getattr(args, "must_split_pairs", "") or "",
        "ratios_requested": list(ratios_raw),
        "seed": args.seed,
        "total_assigned_images": sum(s["images"] for s in split_stats.values()),
        "total_scenes": len(groups),
        "splits": split_stats,
    }
    (dest_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    tot_imgs = max(1, report["total_assigned_images"])
    md_lines = [
        "# 无泄漏场景隔离数据集划分报告",
        "",
        f"- 审核来源：`{review_dir}`",
        f"- 输出数据集：`{dest_dir}`（`{report['total_assigned_images']}` 张图，共 `{len(groups)}` 个独立场景文件夹，跨集零场景重叠）",
        "",
        "| Split | 场景簇数 | 图片数 (占比) | 目标框数 | `<16px` 占比 | `16~32px` | `>=32px` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in SPLITS_ORDER:
        st = split_stats[sp]
        b = max(1, st["boxes"])
        md_lines.append(
            f"| `{sp}` | {len(st['scenes'])} | {st['images']} ({st['images'] / tot_imgs * 100:.1f}%) | "
            f"{st['boxes']} | {st['tiny_lt16']} ({st['tiny_lt16'] / b * 100:.1f}%) | {st['small_16_32']} | {st['other_ge32']} |"
        )
    md_lines.extend(["", "## 各 Split 包含场景清单", ""])
    for sp in SPLITS_ORDER:
        md_lines.append(f"- **`{sp}`** ({len(split_stats[sp]['scenes'])}): {', '.join(split_stats[sp]['scenes'])}")
    (dest_dir / "split_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[split] 已生成无泄漏数据集: {dest_dir} (共 {report['total_assigned_images']} 张 / {len(groups)} 个场景)")
    return dest_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_grp = sub.add_parser("group", help="阶段 1: 审计泄漏并按场景聚合为多个子文件夹供人工审核（不切分数据集）")
    p_grp.add_argument("--data-dir", type=Path, required=True, help="原始 YOLO 数据集根目录（含 images/{train,val,test}）")
    p_grp.add_argument("--out-dir", type=Path, required=True, help="审核包输出目录（生成 clusters/ 与 montages/）")
    p_grp.add_argument("--cos-th", type=float, default=0.985, help="RGB 空间余弦阈值（越高越保守防误并，默认 0.985）")
    p_grp.add_argument("--grad-th", type=float, default=0.85, help="空间梯度余弦阈值（防纯天空雪崩，默认 0.85）")
    p_grp.add_argument("--l1-th", type=float, default=0.08, help="像素平均 L1 上限阈值（默认 0.08）")
    p_grp.add_argument("--grid-w", type=int, default=24, help="背景描述符网格宽")
    p_grp.add_argument("--grid-h", type=int, default=14, help="背景描述符网格高")
    p_grp.add_argument("--img-size", type=int, default=640, help="用于统计 <16px / <32px 的参考缩放尺度")
    p_grp.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    p_grp.add_argument("--workers", type=int, default=16)
    p_grp.add_argument("--max-montage-clusters", type=int, default=100)
    p_grp.add_argument("--samples-per-montage", type=int, default=12)
    p_grp.add_argument("--overwrite", action="store_true")

    p_spl = sub.add_parser("split", help="阶段 2: 读取人工审核后的 clusters/ 文件夹，按场景簇无重叠切分 train/val/test")
    p_spl.add_argument("--review-dir", type=Path, required=True, help="阶段 1 生成并经人工审核的目录")
    p_spl.add_argument("--dest-dir", type=Path, required=True, help="输出的干净 YOLO 数据集目录")
    p_spl.add_argument("--ratios", default="0.70,0.15,0.15", help="train,val,test 目标比例（默认 0.70,0.15,0.15）")
    p_spl.add_argument(
        "--min-scenes",
        default="",
        help="train,val,test 每个集合至少包含的场景数（默认场景数>=8时自动设为 N//2,2,3，避免出现单场景 test）",
    )
    p_spl.add_argument(
        "--must-split-pairs",
        default="",
        help="互斥场景对（不能分到同一 split），如 scene_004_n0806:scene_010_n0335,scene_000_n1586:scene_001_n1286",
    )
    p_spl.add_argument(
        "--explicit-assignment",
        default="",
        help="显式指定划分（JSON 文件路径或 'train=a,b;val=c;test=d'）",
    )
    p_spl.add_argument("--seed", type=int, default=42)
    p_spl.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    p_spl.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "group":
        cmd_group(args)
    elif args.command == "split":
        cmd_split(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
