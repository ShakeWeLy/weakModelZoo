#!/usr/bin/env bash
# 打包昨晚 A~I (B~I: pdc / lcm / pdc_lcm / set_hbs / boxdw / boxdw_ca / boxdw_sk / boxdw_rep) 实验结果。
#
# 特性：
#   1. 自动收集 runs/ 与 exports/ 下 B~I 共 8 组的全部目录，以及 pdc_lcm_summary_*.{md,csv} 与 pdc_lcm_*.log；
#   2. 生成多个“可独立双击解压”的普通 .zip 包（绝不使用难以解压的 .z01 分卷）；
#   3. 严格限制每个 .zip 大小 <= MAX_MB（默认 950 MB = 950,000,000 B，低于 10^9 B 与 2^30 B 双重 1GB 上限）；
#   4. 包内保留 runs/... 与 exports/... 相对路径，解压到 project2_2612/ 即可自动归位；
#   5. 末尾打印每个压缩包的文件数、实际大小与包含的模型清单。
#
# 用法（仓库根目录）：
#   # 默认只打包最新的 pdc_lcm_ablation 结果（每包 <= 950 MB，输出到 pack_out/）
#   bash experiments/detection/project2_2612/pack_pdc_lcm_results.sh
#
#   # 自定义输出目录或单包上限（单位 MB，十进制 1e6 B）
#   OUT_DIR=~/pdc_lcm_zips MAX_MB=900 bash experiments/detection/project2_2612/pack_pdc_lcm_results.sh
#
#   # 可选：同时打包某一天之前已跑完的其它模型，或仅打包指定前缀（默认 B~I 8 组）
#   INCLUDE_CHECKPOINTS=0 bash experiments/detection/project2_2612/pack_pdc_lcm_results.sh   # 排除 *.pth 进一步瘦身

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PROJ="$ROOT/experiments/detection/project2_2612"
OUT_DIR="${OUT_DIR:-$PROJ/pack_pdc_lcm_$(date '+%Y%m%d_%H%M%S')}"
MAX_MB="${MAX_MB:-950}"
INCLUDE_CHECKPOINTS="${INCLUDE_CHECKPOINTS:-1}"
ONLY_LATEST="${ONLY_LATEST:-0}" # 设 1 则每个模型组只打包最新一个 run 目录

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

"$PYTHON_BIN" - "$PROJ" "$OUT_DIR" "$MAX_MB" "$INCLUDE_CHECKPOINTS" "$ONLY_LATEST" << 'PYEOF'
import os
import sys
import zipfile
from pathlib import Path

proj = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
max_bytes = int(float(sys.argv[3]) * 1_000_000)
include_ckpt = sys.argv[4] == "1"
only_latest = sys.argv[5] == "1"

if max_bytes <= 10_000_000:
    raise SystemExit(f"MAX_MB 太小: {sys.argv[3]}")

GROUPS = [
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_lcm",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_ca",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_sk",
    "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep",
]

# Safety reserve for zip central directory metadata
LIMIT_SAFE = max(1, max_bytes - 4 * 1024 * 1024)


def iter_files(target: Path):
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
            if not include_ckpt and p.suffix == ".pth":
                continue
            yield p


def collect_items() -> list[tuple[str, list[Path]]]:
    """Return ordered list of (logical_label, [file_paths]) keeping runs+exports nicely grouped."""
    items: list[tuple[str, list[Path]]] = []

    # 1) Top-level ablation logs & summary tables
    meta_files: list[Path] = []
    runs_root = proj / "runs"
    for pat in ("pdc_lcm_summary_*.md", "pdc_lcm_summary_*.csv", "pdc_lcm_*.log"):
        for p in sorted(runs_root.glob(pat)):
            if p.is_file() or p.is_symlink():
                if p.is_file():
                    meta_files.append(p.resolve())
    # De-duplicate resolved symlinks (keep real timestamped logs)
    seen = set()
    uniq_meta = []
    for p in meta_files:
        if p not in seen:
            seen.add(p)
            uniq_meta.append(p)
    if uniq_meta:
        items.append(("summary_and_logs", uniq_meta))

    # 2) Each B~I model group (runs/ then exports/)
    for grp in GROUPS:
        for sub in ("runs", "exports"):
            gdir = proj / sub / grp
            if not gdir.is_dir():
                continue
            if only_latest:
                run_dirs = sorted(
                    [d for d in gdir.iterdir() if d.is_dir()],
                    key=lambda d: d.stat().st_mtime,
                )
                files: list[Path] = []
                if run_dirs:
                    files.extend(iter_files(run_dirs[-1]))
                for p in sorted(gdir.iterdir()):
                    if p.is_file() and not p.is_symlink() and p.name != ".DS_Store":
                        files.append(p)
            else:
                files = list(iter_files(gdir))
            if files:
                items.append((f"{sub}/{grp}", files))
    return items


def fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.2f} MB"


items = collect_items()
if not items:
    print(f"[WARN] 在 {proj}/runs 与 exports 中未找到任何 B~I 结果目录。")
    sys.exit(1)

# Flatten into logical chunks; if a single logical group exceeds LIMIT_SAFE raw bytes,
# split that group at file granularity so EVERY zip stays strictly <= max_bytes.
all_files: list[tuple[str, Path]] = []
for lbl, flist in items:
    for fp in flist:
        all_files.append((lbl, fp))

print(f"扫描完成: 共 {len(items)} 组 / {len(all_files)} 个文件 | 单包上限 {fmt_mb(max_bytes)} | INCLUDE_CHECKPOINTS={int(include_ckpt)}")

part_idx = 1
zf = None
cur_zip_path: Path | None = None
cur_labels: list[str] = []
cur_count = 0
cur_raw = 0
created: list[tuple[Path, int, int, list[str]]] = []


def open_next_zip():
    global part_idx, zf, cur_zip_path, cur_labels, cur_count, cur_raw
    cur_zip_path = out_dir / f"pdc_lcm_results_part{part_idx:02d}.zip"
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
        created.append((cur_zip_path, actual, cur_count, list(dict.fromkeys(cur_labels))))
        status = "OK" if actual <= max_bytes else "EXCEEDED"
        print(f"  [{status}] {cur_zip_path.name}: {fmt_mb(actual)} ({cur_count} files) <- {', '.join(dict.fromkeys(cur_labels))}")
        zf = None
        cur_zip_path = None


# Prefer keeping each logical group intact inside one zip when it fits.
for lbl, flist in items:
    grp_raw = sum(p.stat().st_size for p in flist)
    if zf is None:
        open_next_zip()
    # If whole group fits in a fresh zip (but not in current zip), rotate cleanly first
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
        # Worst-case guard: rotate before adding if compressed stream + raw file could exceed LIMIT_SAFE
        if cur_count > 0 and cur_disk + fsize > LIMIT_SAFE:
            close_cur_zip()
            open_next_zip()
        arcname = fp.relative_to(proj).as_posix()
        zf.write(fp, arcname=arcname)
        cur_labels.append(lbl)
        cur_count += 1
        cur_raw += fsize

close_cur_zip()

# Write manifest summary inside out_dir
manifest_lines = [
    f"Output directory : {out_dir}",
    f"Max per archive  : {fmt_mb(max_bytes)}",
    f"Total archives   : {len(created)}",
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
