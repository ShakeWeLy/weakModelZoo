#!/usr/bin/env bash
# 打包 run_ie_iep_full.sh (I+E & I+E+PDC 全量 100ep) 实验结果。
#
# 特性：
#   1. 自动收集 runs/ 与 exports/ 下 I+E、I+E+PDC 两个模型组（可选 INCLUDE_OPTIONAL=1 纳入 I+D / B / E），
#      以及 runs/ie_iep_summary_*.{md,csv} 与 runs/ie_iep_full_*.log；
#   2. 默认跳过 *_fast_* 旧目录（避免重复打包已回传的 I+E seed42_fast）；如需包含可设 INCLUDE_FAST=1；
#   3. 生成可独立双击解压的普通 .zip 包（绝不使用 .z01 分卷），单包严格 <= MAX_MB（默认 950 MB）；
#   4. 包内保留 runs/... 与 exports/... 相对路径，解压到 project2_2612/ 即可自动归位；
#   5. 自动跳过 latest.log 等软链接避免重复，末尾输出清单文件 manifest.txt。
#
# 用法（仓库根目录）：
#   # 默认打包 I+E & I+E+PDC 全量结果（每包 <= 950 MB）
#   bash experiments/detection/project2_2612/pack_ie_iep_results.sh
#
#   # 可选开关：
#   OUT_DIR=~/ie_iep_zips MAX_MB=900 bash experiments/detection/project2_2612/pack_ie_iep_results.sh
#   INCLUDE_CHECKPOINTS=0 bash experiments/detection/project2_2612/pack_ie_iep_results.sh
#   INCLUDE_FAST=1 bash experiments/detection/project2_2612/pack_ie_iep_results.sh
#   INCLUDE_OPTIONAL=1 bash experiments/detection/project2_2612/pack_ie_iep_results.sh   # 一并打包 I+D / B / E

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="$ROOT/experiments/detection/project2_2612"
OUT_DIR="${OUT_DIR:-$PROJ/pack_ie_iep_$(date '+%Y%m%d_%H%M%S')}"
MAX_MB="${MAX_MB:-950}"
INCLUDE_CHECKPOINTS="${INCLUDE_CHECKPOINTS:-1}"
INCLUDE_FAST="${INCLUDE_FAST:-0}"
INCLUDE_OPTIONAL="${INCLUDE_OPTIONAL:-0}"
ONLY_LATEST="${ONLY_LATEST:-0}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [[ -x "$HOME/envs/train_/bin/python" ]]; then
    PYTHON_BIN="$HOME/envs/train_/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

mkdir -p "$OUT_DIR"

"$PYTHON_BIN" - "$PROJ" "$OUT_DIR" "$MAX_MB" "$INCLUDE_CHECKPOINTS" "$INCLUDE_FAST" "$INCLUDE_OPTIONAL" "$ONLY_LATEST" << 'PYEOF'
import os
import sys
import zipfile
from pathlib import Path

proj = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
max_bytes = int(float(sys.argv[3]) * 1_000_000)
include_ckpt = sys.argv[4] == "1"
include_fast = sys.argv[5] == "1"
include_optional = sys.argv[6] == "1"
only_latest = sys.argv[7] == "1"

if max_bytes <= 10_000_000:
    raise SystemExit(f"MAX_MB 太小: {sys.argv[3]}")

CORE_GROUPS = [
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_set_hbs",
]
OPTIONAL_GROUPS = [
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs",
]
GROUPS = CORE_GROUPS + (OPTIONAL_GROUPS if include_optional else [])

LIMIT_SAFE = max(1, max_bytes - 4 * 1024 * 1024)


def iter_files(target: Path):
    if target.is_symlink():
        return
    if target.is_file():
        yield target
        return
    if not target.is_dir():
        return
    for root, dirs, files in os.walk(target):
        dirs.sort()
        for fn in sorted(files):
            if fn == ".DS_Store" or fn.endswith(".pyc"):
                continue
            p = Path(root) / fn
            if p.is_symlink():
                continue
            if not include_ckpt and p.suffix == ".pth":
                continue
            yield p


def collect_items() -> list[tuple[str, list[Path]]]:
    items: list[tuple[str, list[Path]]] = []

    meta_files: list[Path] = []
    runs_root = proj / "runs"
    for pat in ("ie_iep_summary_*.md", "ie_iep_summary_*.csv", "ie_iep_full_*.log"):
        for p in sorted(runs_root.glob(pat)):
            if p.is_file():
                meta_files.append(p.resolve())
    seen = set()
    uniq_meta = []
    for p in meta_files:
        if p not in seen:
            seen.add(p)
            uniq_meta.append(p)
    if uniq_meta:
        items.append(("summary_and_logs", uniq_meta))

    skipped_fast = []
    for grp in GROUPS:
        for sub in ("runs", "exports"):
            gdir = proj / sub / grp
            if not gdir.is_dir():
                continue
            run_dirs = sorted(
                [d for d in gdir.iterdir() if d.is_dir() and not d.is_symlink()],
                key=lambda d: d.stat().st_mtime,
            )
            kept_runs = []
            for d in run_dirs:
                if not include_fast and "_fast_" in d.name:
                    skipped_fast.append(f"{sub}/{grp}/{d.name}")
                    continue
                kept_runs.append(d)
            if only_latest and kept_runs:
                kept_runs = [kept_runs[-1]]

            top_files = [
                p for p in sorted(gdir.iterdir())
                if p.is_file() and not p.is_symlink() and p.name != ".DS_Store"
            ]
            for d in kept_runs:
                d_files = list(iter_files(d))
                if d_files:
                    items.append((f"{sub}/{grp}/{d.name}", d_files))
            if top_files:
                items.append((f"{sub}/{grp}/logs", top_files))

    if skipped_fast:
        print(f"默认跳过旧 fast 目录 {len(skipped_fast)} 个（如需包含请设 INCLUDE_FAST=1）：")
        for s in skipped_fast:
            print(f"  - {s}")
    return items


def fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.2f} MB"


items = collect_items()
if not items:
    print(f"[WARN] 在 {proj}/runs 与 exports 中未找到任何 I+E / I+E+PDC 全量结果目录。")
    sys.exit(1)

all_count = sum(len(flist) for _, flist in items)
print(
    f"扫描完成: 共 {len(items)} 组 / {all_count} 个文件 | "
    f"单包上限 {fmt_mb(max_bytes)} | INCLUDE_CHECKPOINTS={int(include_ckpt)} | "
    f"INCLUDE_FAST={int(include_fast)} | INCLUDE_OPTIONAL={int(include_optional)}"
)

part_idx = 1
zf = None
cur_zip_path: Path | None = None
cur_labels: list[str] = []
cur_count = 0
cur_raw = 0
created: list[tuple[Path, int, int, list[str]]] = []


def open_next_zip():
    global part_idx, zf, cur_zip_path, cur_labels, cur_count, cur_raw
    cur_zip_path = out_dir / f"ie_iep_results_part{part_idx:02d}.zip"
    zf = zipfile.ZipFile(cur_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True)
    cur_labels = []
    cur_count = 0
    cur_raw = 0
    part_idx += 1


def close_cur_zip():
    global zf, cur_zip_path
    if zf is not None and cur_zip_path is not None:
        zf.close()
        actual = cur_zip_path.stat().st_size
        uniq_lbls = list(dict.fromkeys(cur_labels))
        created.append((cur_zip_path, actual, cur_count, uniq_lbls))
        status = "OK" if actual <= max_bytes else "EXCEEDED"
        print(f"  [{status}] {cur_zip_path.name}: {fmt_mb(actual)} ({cur_count} files) <- {', '.join(uniq_lbls)}")
        zf = None
        cur_zip_path = None


for lbl, flist in items:
    grp_raw = sum(p.stat().st_size for p in flist)
    if zf is None:
        open_next_zip()
    if cur_count > 0 and grp_raw <= LIMIT_SAFE:
        cur_disk = zf.fp.tell() if zf.fp is not None else cur_raw
        if cur_disk + grp_raw > LIMIT_SAFE:
            close_cur_zip()
            open_next_zip()

    for fp in flist:
        fsize = fp.stat().st_size
        if fsize > max_bytes:
            raise SystemExit(f"[ERROR] 单个文件超过 {fmt_mb(max_bytes)} 上限，无法拆分为单包: {fp} ({fmt_mb(fsize)})")
        cur_disk = zf.fp.tell() if zf.fp is not None else cur_raw
        if cur_count > 0 and cur_disk + fsize > LIMIT_SAFE:
            close_cur_zip()
            open_next_zip()
        arcname = fp.relative_to(proj).as_posix()
        zf.write(fp, arcname=arcname)
        cur_labels.append(lbl)
        cur_count += 1
        cur_raw += fsize

close_cur_zip()

manifest_lines = [
    f"Output directory    : {out_dir}",
    f"Max per archive     : {fmt_mb(max_bytes)}",
    f"INCLUDE_CHECKPOINTS : {int(include_ckpt)}",
    f"INCLUDE_FAST        : {int(include_fast)}",
    f"INCLUDE_OPTIONAL    : {int(include_optional)}",
    f"Total archives      : {len(created)}",
    "",
]
total_bytes = 0
any_over = False
for zp, sz, cnt, lbls in created:
    total_bytes += sz
    if sz > max_bytes:
        any_over = True
    manifest_lines.append(f"{zp.name} | {fmt_mb(sz)} | {cnt} files | {', '.join(lbls)}")
manifest_lines.append("")
manifest_lines.append(f"Total compressed : {fmt_mb(total_bytes)}")
manifest_p = out_dir / "manifest.txt"
manifest_p.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

print("------------------------------------------------------------")
print(f"打包完成！共 {len(created)} 个独立 .zip 包，总计 {fmt_mb(total_bytes)}")
print(f"输出目录: {out_dir}")
print(f"清单文件: {manifest_p}")
if any_over:
    print("[ERROR] 有压缩包超过设定上限，请调小 MAX_MB 重跑！")
    sys.exit(2)
PYEOF