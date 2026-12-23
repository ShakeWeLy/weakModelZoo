# 训练与补跑实验 TODO 清单（含可直接执行脚本）

> 建立日期：2026-12-22  
> 更新日期：2026-12-23（**通宵 P0 首轮 `9/9` 已完成并回填至 `AELI-YOLO` 终稿 `v6`！**）  
> 配套文档：[todo.md](./todo.md)  
> **一键通宵入口**：[`run_p0_tonight.sh`](../run_p0_tonight.sh)（已完成：Stage 1 `yolo11s_true / yolo11n_true / yolov10n_true / yolo11n_cls0025` + Stage 2 `seed=43` 五组配对复现；后续可选：`RUN_KD_SEED44=1 RUN_KD_ABLATION=1` 或 `RUN_EXTRA_SOTA=1`）。

---

## 一、先给结论：哪些需要重训，哪些不需要？

经实测核对仓库源码参数量（`nc=1`）：

| 模型 | 仓库当前参数量 | 官方标准参数量 | 是否需要重训 | 原因 |
|---|---:|---:|---|---|
| **`P2-Lite5` 及其全部 `CtxCA / W128 / P-L / P-C / P-U / P-N`** | `0.523M~3.354M` | — | **不需要** | 均设 `stage5_c3k=False` 且移除 `n5`，未实例化 `C3K(e=1.0)` |
| **`YOLO11_official` (`YOLO11s`)** | **`11.715M`** *(偏大 +2.3M)* | **`~9.41M`** | **需要补跑真官方版** | `yolo11_common.py:247` 将 `C3K` 的扩张系数错写成 `e=1.0`（官方为 `0.5`），且 `VARIANTS['s']` 沿用 YOLOv8 `(0.33, 0.50)` |
| **`YOLO11n_official` (`yolo11n_seed42.toml`)** | **`3.161M`** *(偏大 +0.58M)* | **`~2.58M`** | **需要用真官方版跑** | 同上 `C3K(e=1.0)` 笔误；**切勿直接用未修复的 `yolo11n_seed42.toml` 充当官方 `YOLO11n`** |
| **`YOLOv8n / YOLOv8s / YOLOv5s`** | `2.991M / 11.055M / 7.022M` | `~3.0M / ~11.1M / ~7.0M` | **直接新跑（参数已对齐）** | 仓库已有对应 `.toml` 与 `run_baselines.sh`，可直接复用 |
| **`W128-P-N (FT)`** | `0.523M` | — | **已完成（无需重训）** | 导出包已同步回 `exports/`，已回填表 11 与图 7（`TRT FP16: 0.4669 ms / 2142.0 FPS / 94.57%`） |

> **关键防坑**：不要覆盖旧的 `runs/YOLO11_official/` 目录；新建独立目录（例如 `baselines/ultralytics_official/`）保存真官方 `YOLO11s/11n`，以便留存全部历史实验可追溯性。

---

## 二、P0：补跑真官方 `YOLO11s / YOLO11n` 与横向 SOTA 基准（对应 `todo.md` 第 1、5 条）

### 2.1 方案 A（推荐）：直接用官方 `ultralytics` 训练真官方 `YOLO11s (~9.4M)` / `YOLO11n (~2.6M)` / `YOLOv10n·s`

> **优势**：零手写复刻误差，审稿人绝对认可；同时验证参数量确为 `~9.4M / ~2.6M`。  
> **注意**：`ultralytics` 默认**不按 `nc/80` 缩放 `cls` 权重**，若做“外部轻量模型 + 本文同款损失”强对照，应传 `cls=0.025`（而非 `2.0`）。

将下面脚本保存为服务器 `run_true_official_baselines.sh`（或直接在仓库根目录复制执行）：

```bash
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(pwd)"
PYTHON_BIN="${PYTHON_BIN:-$HOME/envs/train_/bin/python}"
DATA_YAML="${DATA_YAML:-$ROOT/data/Det_Fly/data.yaml}"   # 请确认 Det_Fly 存在标准 YOLO data.yaml
OUT_DIR="${OUT_DIR:-$ROOT/experiments/detection/project2_2612/baselines/ultralytics_official}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-640}"
SEED="${SEED:-42}"
mkdir -p "$OUT_DIR/logs"

# 如无 data.yaml，可取消注释自动生成（核对 train/val/test 路径）：
# cat > "$ROOT/data/Det_Fly/data.yaml" << EOF
# path: $ROOT/data/Det_Fly
# train: images/train
# val: images/val
# test: images/test
# nc: 1
# names: ['drone']
# EOF

"$PYTHON_BIN" - "$DATA_YAML" "$OUT_DIR" "$EPOCHS" "$BATCH" "$IMGSZ" "$SEED" << 'PYEOF'
import json, sys
from pathlib import Path
from ultralytics import YOLO

data_yaml, out_dir, epochs, batch, imgsz, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])

# 先打印参数量自检：确保 yolo11s ~9.4M、yolo11n ~2.6M
specs = [
    ("yolo11s_true_scratch", "yolo11s.yaml", {"cls": 0.5}),
    ("yolo11n_true_scratch", "yolo11n.yaml", {"cls": 0.5}),
    ("yolov10n_true_scratch", "yolov10n.yaml", {"cls": 0.5}),
    ("yolov10s_true_scratch", "yolov10s.yaml", {"cls": 0.5}),
    # 强对照：仅换默认 cls=0.025（等价自研代码 cls=2.0*1/80），检验纯结构净增益
    # 注：若要在 ultralytics 中同步加 NWD，需自定义 trainer 继承 v8DetectionLoss
    ("yolo11n_cls0025", "yolo11n.yaml", {"cls": 0.025}),
]

summary = []
for name, yaml_spec, extra in specs:
    m = YOLO(yaml_spec)
    n_params = sum(p.numel() for p in m.model.parameters())
    print(f"=== [{name}] spec={yaml_spec} params={n_params:,} ({n_params/1e6:.3f}M) ===", flush=True)
    m.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=0,
        workers=8,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        mosaic=1.0,
        close_mosaic=10,
        fliplr=0.5,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        amp=False,          # 与本文 FP32 训练口径严格一致
        project=str(out_dir),
        name=name,
        exist_ok=True,
        **extra,
    )
    best_pt = out_dir / name / "weights" / "best.pt"
    bm = YOLO(str(best_pt))
    metrics = bm.val(data=data_yaml, split="test", imgsz=imgsz, conf=0.001, iou=0.6, max_det=300, device=0)
    # 导出 ONNX + TRT FP16（同 640x640, B=1）
    bm.export(format="engine", imgsz=imgsz, half=True, device=0, simplify=True, opset=17)
    row = {
        "name": name, "spec": yaml_spec, "params_m": round(n_params / 1e6, 3),
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "best_pt": str(best_pt),
    }
    summary.append(row)
    print("DONE:", row, flush=True)

(out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
PYEOF
```

后台运行命令：
```bash
nohup bash run_true_official_baselines.sh > experiments/detection/project2_2612/baselines/ultralytics_official/logs/latest.log 2>&1 &
```

### 2.2 复用仓库已有 `run_baselines.sh`（跑 `YOLOv8n / YOLOv8s / YOLOv5s / Faster R-CNN / SSD / RT-DETR-L`）

> **注意**：因为 `yolo11n_seed42` 在本仓库里是 `3.161M` 膨胀版，建议在 `YOLO_MODELS` 中**剔除** `yolo11n_seed42`，改由上面的 2.1 节真官方 `YOLO11n (~2.58M)` 覆盖！

```bash
# 1. 同框架已对齐的 YOLOv8n / YOLOv8s / YOLOv5s (100ep) + torchvision 基线 + RT-DETR-L (50ep)
YOLO_MODELS="yolov8n_seed42 yolov8s_seed42 yolov5s_seed42" \
RUN_YOLO=1 RUN_TV=1 RUN_RTDETR=1 \
EPOCHS_EXT=50 RTDETR_INIT_MODE=scratch \
nohup bash experiments/detection/project2_2612/run_baselines.sh > /dev/null 2>&1 &

# 可选：补 RT-DETR-R18（需先确认 run_external_baselines.py 已接入对应 spec 或直接走 ultralytics）
```

### 2.3 小目标专用已发表检测器（P1）
- [ ] **`YOLOv8n-P2` / `YOLOv5-P2`**：最直接的“小目标 P2 强基线”，证明本文收益不只来自加 `P2` 头（可用 `ultralytics` 自带 `yolov8n-p2.yaml` / `yolo11n-p2.yaml` 同脚本训练）；
- [ ] **`TPH-YOLOv5`** 或 **`Drone-YOLO`**：开源代码同 `Det_Fly` 划分、同 `640×640` 重训；
- [ ] **强对照 `YOLOv8n / YOLO11n + CIoU+NWD + cls=0.025`**：消除“只是改了损失函数”的审稿质疑；
- [ ] **核查 `Det_Fly` 原论文基准 [4]**（`Zheng et al., IEEE RA-L 2021`）：记录原文献指标并注明口径差异（是否同划分/同分辨率）。

### 2.4 如果你更希望在仓库内修 `C3K(e=0.5)` 重训 `YOLO11s/11n`
- [ ] 在 `src/models/detection/YOLO/yolo11_common.py:247` 将 `C3K` 改为支持显式参数 `c3k_e=0.5`（默认保持旧行为或新配置显式传 `c3k_e=0.5` 以防破坏旧权重加载），并核对 `YOLO11s` 的 `depth=0.50` / `n5 c3k=True` 与 `ultralytics` 参数量逐层吻合（`~9.41M` / `~2.58M`）；
- [ ] 再新建 `yolo11s_true_seed42.toml`、`yolo11n_true_seed42.toml` 跑 `train.py`（**不要改写覆盖旧 `runs/YOLO11_official`**）。

---

## 三、P0：补齐第二阶段多种子复现与真正的蒸馏组件消融（对应 `todo.md` 第 3 条）

> **目的**：消除“单种子噪声”与“把修 Bug 当创新点”两大硬伤；跑完后用实测 `mean±std` 决定蒸馏保留为核心贡献还是降级为可选精修。

```bash
PROJ="experiments/detection/project2_2612"
PY="${PYTHON_BIN:-$HOME/envs/train_/bin/python}"
ORT_PY="${ORT_PYTHON:-$HOME/envs/ort_verify/bin/python}"
DATA="data/Det_Fly"

BASE="$PROJ/runs/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128/2026-12-18_001_YOLO11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42_V1"
TEACHER="$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45/2026-12-21_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_compact_p45_seed42_V1"
ULTRA_INIT="$PROJ/prunes/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny/2026-12-21_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_ultra_tiny_seed42_V1"

# 1) 补齐 W128-P-U 与 W128-P-N 的多种子 (seed=43, 44)：FT vs KD-v2 对照
for S in 43 44; do
  # P-U 纯微调
  "$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --no-kd --epochs 50 --lr 0.002 --seed "$S" --tag "pu_ft_s${S}" --data-dir "$DATA"
  # P-U 三合一掩膜蒸馏 (KD-v2)
  "$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.5 --cls-gain 0.25 --epochs 50 --lr 0.002 --seed "$S" --tag "pu_kd_s${S}" --data-dir "$DATA"
  # P-N 纯微调
  "$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset nano_p45 --no-kd --epochs 50 --lr 0.002 --seed "$S" --tag "pn_ft_s${S}" --data-dir "$DATA"
  # P-N 三合一掩膜蒸馏 (KD-v2)
  "$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset nano_p45 --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.5 --cls-gain 0.25 --epochs 50 --lr 0.002 --seed "$S" --tag "pn_kd_s${S}" --data-dir "$DATA"
done

# 2) 补齐 W128-P-C 教师母体本身多种子 (seed=43, 44)，避免核心旗舰仅单种子
for S in 43 44; do
  "$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset compact_p45 --no-kd --epochs 50 --lr 0.002 --seed "$S" --tag "pc_ft_s${S}" --data-dir "$DATA"
done

# 3) 真正的蒸馏组件消融（在 W128-P-U, seed=42 上替换旧 KD-v1 vs KD-v2）
"$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.0 --cls-gain 0.0  --epochs 50 --lr 0.002 --seed 42 --tag "ab_feat_only" --data-dir "$DATA"
"$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --feat-mode cwd --feat-gain 0.0  --dfl-gain 0.5 --cls-gain 0.0  --epochs 50 --lr 0.002 --seed 42 --tag "ab_dfl_only"  --data-dir "$DATA"
"$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --feat-mode cwd --feat-gain 0.0  --dfl-gain 0.0 --cls-gain 0.25 --epochs 50 --lr 0.002 --seed 42 --tag "ab_cls_only"  --data-dir "$DATA"
# 无掩膜全图 CWD 对照（fg=1.0, bg=1.0）
"$PY" "$PROJ/distill.py" --teacher-run "$TEACHER" --student-base-run "$BASE" --preset ultra_tiny --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.0 --cls-gain 0.0 --fg-mask-weight 1.0 --bg-mask-weight 1.0 --epochs 50 --lr 0.002 --seed 42 --tag "ab_cwd_nomask" --data-dir "$DATA"

# 4) (可选) 未剪枝强教师 (3.345M W128) 对照，检验教师容量瓶颈
"$PY" "$PROJ/distill.py" --teacher-run "$BASE" --student-base-run "$BASE" --preset nano_p45 --feat-mode cwd --feat-gain 0.25 --dfl-gain 0.5 --cls-gain 0.25 --epochs 50 --lr 0.002 --seed 42 --tag "pn_kd_bigT" --data-dir "$DATA"
```

- [ ] 核对：运行前请确认 `--student-base-run` 传 `BASE` 做现场剪枝与原 `ULTRA_INIT` 的起点是否严格一致（若需与原 `12-21/12-22` 实验逐比特对齐起点，可改为先查 `distill_report.json` 中 `student_init.pth` 或使用 `--student-run "$ULTRA_INIT"` 配合相应起点）；
- [ ] 根据 3 种子结果决策：`KD` 稳定赢 → 删除 `KD-v1/Buggy` 改写为组件消融贡献；`KD` 落在误差棒内 → 降级为可选边界精修。

---

## 四、零训练成本补齐任务（本地已完成，对应 `todo.md` 第 5、7、8 条）

### 4.1 补跑 `W128-P-N (FT)` 的 `ONNX / TensorRT FP16` 导出对齐（已完成）
- [x] 已从微信目录同步至主仓库 `exports/` 并刷新 `part2_step1_summary.{csv,md}`，已写入表 11 与图 7（`0.4669 ms / 2142.0 FPS / 4.12 MB / 94.57% / 59.95%`）。
```bash
# 留档备查（已完成，无需重复跑）
PROJ="experiments/detection/project2_2612"
PY="${PYTHON_BIN:-$HOME/envs/train_/bin/python}"
ORT_PY="${ORT_PYTHON:-$HOME/envs/ort_verify/bin/python}"
PN_FT="$PROJ/distills/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_ft/2026-12-21_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_ft_seed42_V1"

"$PY" "$PROJ/export.py" "$PN_FT" --checkpoint best --engines fp16,fp32 --ort-python "$ORT_PY"
"$PY" "$PROJ/analyze_export.py" "$PN_FT" --checkpoint best --split test --data-dir data/Det_Fly --ort-python "$ORT_PY"
```

### 4.2 统一全篇 `PyTorch FP32` 测速口径（已完成）
- [x] 已删除表 7 未融合 `Eager` 列，正文与表 4/7/11 统一注明 `Conv+BN` 融合纯前向（不含 NMS）；
- [ ] *(可选补充)* 另测一次 `preprocess + inference + NMS` 端到端耗时作为脚注。

### 4.3 补画“定性检测放大图 + `P2` 特征热力图”（已完成）
- [x] 已生成 `docs/figures/fig8_qualitative_and_heatmaps.{png,pdf}`（6 张困难场景，`88×88 px` `Zoom-in` + 统一 `[0,1]` 概率热力图）并插入论文 `2.8` 节 / `图 8`。

### 4.4 直接回填的已知漏填数据（已完成）
- [x] 表 10 第 1 行 `P-U · 纯微调` 第 50 周期检测损失已回填：**`0.7333 / 0.0224 / 0.8710`**。

---

## 五、待定项（暂不排训练，见 `todo.md` 第 4、9 条）
- [ ] **边缘板卡实测（`todo.md` 第 9 条方案 A/B）**：若能借到 `Jetson Orin Nano / NX`（或补充 `CPU ONNXRuntime`），统一测 `0.523M / 0.777M / 真 YOLO11n / 真 YOLO11s` 的延迟、FPS、功耗与显存；否则改论文标题为“轻量化 / 高实时部署”。
- [ ] **多数据集**：按当前决定暂不新增第二数据集，也不在论文中提及帧泄露与 `Det_Fly_SceneSplit`。
