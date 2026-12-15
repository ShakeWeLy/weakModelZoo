# project2_2612：YOLO11 检测实验

本实验复用仓库 YOLO 检测数据、criterion、验证器、EMA、checkpoint 与记录流程。YOLO11 使用 C3k2 backbone/neck、SPPF、C2PSA 和兼容 YOLOv8 的 Task-Aligned DFL 检测头。

分类损失会按 `nc / 80` 缩放：配置中的 `loss.cls = 0.5` 是基础增益，单类数据集实际使用 `0.00625`。这与 YOLOv5 的类别数缩放约定一致，避免单类任务的分类梯度过大导致分类分支塌缩。

YOLO11 训练与验证固定使用 FP32：全局配置和各模型配置均设为 `train.amp = false`，因此 `autocast` 与 `GradScaler` 关闭。

为对齐 Ultralytics 官方稳定训练策略，全局配置默认开启梯度裁剪（`train.grad_clip_norm = 10.0`）以及最后 10 个 epoch 关闭 Mosaic（`dataset.close_mosaic = 10`，当总训练轮数大于该值时生效，最后 N 轮改用完整原图 letterbox + `fliplr` 微调；设为 `0` 可关闭）。

训练期验证默认采用稀疏+末尾密集策略（`train.val_interval = 5`、`train.val_last_epochs = 10`）：每个 epoch 均正常计算并记录训练 loss，每 5 个 epoch 与最后 10 个 epoch 才执行全量 `val` 评估、记录验证指标并刷新 `best.pth`（最后一轮必验证；需要每轮验证时可设 `--set train.val_interval=1`）。

## 目录

```text
project2_2612/
├── README.md
├── docs/
│   ├── fast模式实验报告.md
│   └── 轻量化与小目标消融实验报告.md
├── train.py
├── eval.py                      # 独立评估脚本（训练后默认自动调用）
├── analyze_features.py          # 通用特征工具驱动的 YOLO11 特征分析
├── analyze_cost.py              # 模块参数量、FLOPs 估算和三轮延迟（含 RepConv 部署融合）
├── analyze_heads.py             # 检测头（P3/P4/P5）贡献归因与目标尺度召回分析
├── run_analysis.sh              # 一键串行运行特征分析、复杂度分析与检测头归因分析（支持开关）
├── run_yolo11.sh                # YOLO11s 队列脚本
├── run_yolo11_p3_p2.sh          # P3-only / P3+P4 + P2->P3 SPD-Conv 消融队列
├── run_yolo11_p3_p2_v2.sh       # P3+P2 + PConv / RepConv / Lite-Stage5 消融队列
├── configs/
│   ├── global.toml
│   └── models/                  # yolo11s / official / p3_p2 / lite5 / pconv / repconv 等配置
└── trainer/                 # 沿用 project2_2611 的通用检测训练流程
```

## 结果保存约定

本项目及后续新实验统一使用 `<project>/runs/<model_name>/<run_name>/`，即 `runs` 在前、模型名在后。YOLO11 run 保存为 `runs/YOLO11/<run>/`；训练、分析脚本均使用这一目录结构。

默认数据为仓库根目录下的 `data/Det_Fly`，要求包含 YOLO 格式 `data.yaml`、`images/{train,val}` 与 `labels/{train,val}`。

## 用法

在仓库根目录运行：

```bash
python experiments/detection/project2_2612/train.py -m yolo11s --quick
python experiments/detection/project2_2612/train.py -m yolo11s --fast              # 快速初筛：每轮随机抽样 20% train batch + 全量 val
python experiments/detection/project2_2612/train.py -m yolo11s --fast --train-fraction 0.1 --epochs 150
python experiments/detection/project2_2612/train.py -m yolo11s --epochs 100        # 全量正式训练
```

普通 YOLO11s 三 seed 训练（seed 42/43/44，每组 100 epochs、关闭早停，数据默认复用 `data/Det_Fly`）：

```bash
bash experiments/detection/project2_2612/run_yolo11.sh
bash experiments/detection/project2_2612/run_yolo11.sh --fast
```

脚本按 seed 顺序串行训练，默认在训练完成后自动评估 `test.splits`（`val` 与 `test`）、特征冗余（`analysis.auto_features = true`）、模块耗时与复杂度（`analysis.auto_cost = true`）以及检测头归因（`analysis.auto_heads = true`），并将指标写入 `<run>/predictions/`、`<run>/feature_analysis/`、`<run>/module_cost/`、`<run>/head_analysis/` 与 `summary.json`。可用 `--no-test`、`--no-features`、`--no-cost`、`--no-heads` 或 `--no-analyze`（以及 `--set analysis.auto_features=false` 等）按需关闭。也可单独重跑评估或一键重跑全部分析：

```bash
python experiments/detection/project2_2612/eval.py \
  experiments/detection/project2_2612/runs/YOLO11/<run-name> --split test
bash experiments/detection/project2_2612/run_analysis.sh \
  experiments/detection/project2_2612/runs/YOLO11/<run-name>
```

也可传入参数覆盖轮数，例如 `bash experiments/detection/project2_2612/run_yolo11.sh --epochs 50`。

可用 `--set dataset.data_dir=/path/to/data` 覆盖数据目录，或用 `--set model.params.variant=n` 切换规模（n/s/m/l/x）。`--quick` 使用 CPU、1 epoch 和每 epoch 两个 batch，适合检查数据与训练链路；`--fast` 保留全量 `val`（1,500 张）与 GPU 训练，每轮从全量洗牌训练集随机抽取 20% batch（可通过 `--train-fraction` 或 `--limit-batches` 调整，如 `0.1` 或 `44`；warmup 步数会按全量 batch 数保底以防止前期震荡崩坏，同时保持 `ema_tau=2000` 避免中后期 EMA 过早饱和冻结），且默认生成带 `_fast` 标记的 run 目录避免与全量基线混淆。

## 特征冗余分析

训练完成后，默认对 best checkpoint 在 `val` 与 `test` 上按固定随机种子（`analysis.seed = 42`）采样采集 backbone/neck 的 P3、P4、P5 特征（`test` 预测框可视化同样按 `test.vis_seed = 42` 固定随机抽样，避免连续相似帧扎堆）：

```bash
python experiments/detection/project2_2612/analyze_features.py \
  experiments/detection/project2_2612/runs/YOLO11/<run-name> \
  --checkpoint best --split test --max-images 64 --seed 42
```

默认在训练后通过 `analysis.auto_features = true` 自动执行，也可用 `--no-features` / `--no-analyze` 关闭，或通过 `--analyze` 强制开启：

```bash
python experiments/detection/project2_2612/train.py -m yolo11s --no-features
```

分析脚本复用 `src.analysis` 的 hook、通道统计、Pearson/Cosine 相似度、linear CKA 和空间响应指标；数据集和模型由 project2_2612 负责加载。结果默认写入 `<run>/feature_analysis/<split>_<checkpoint>/`，包含 `summary.json`、逐通道/逐图片空间统计 CSV、每层相似度矩阵（`.npy`），以及前 8 张图片各层的 RMS 能量热图（叠加 GT 框）。可用 `--visualize-images` 调整热图图片数、`--output-dir` 指定输出位置，`--pool-size` 控制相关性分析的特征图池化尺寸和内存占用。

## 模块级耗时与复杂度

对 Backbone、Neck、Detect Head 和 Backbone 各 stage 单独报告参数量、FLOPs 估算及三次独立计时结果：

```bash
python experiments/detection/project2_2612/analyze_cost.py \
  experiments/detection/project2_2612/runs/YOLO11/<run-name> \
  --checkpoint best --runs 3 --warmup 3 --iterations 10
```

结果写入 `<run>/module_cost/<checkpoint>_img<size>_b<batch>/`，包含 `module_cost.csv` 和 `summary.json`。当前模型代码的首个下采样模块名为 `backbone.stem`，报告中列为 `Backbone/stage1 (stem)`，并继续列出实际的 stage2–stage5。顶层模块参数/FLOPs已包含其子模块，stage 明细用于拆解，不能与顶层行重复求和。参数量精确；FLOPs 是 Profiler 对可识别算子的估算；每个组件默认预热后独立计时三轮。

## 检测头来源归因与实验报告

对已训练权重统计各尺度目标（`tiny <16px` / `small <32px` / `medium` / `large`）来自哪个检测头（`P3 / P4 / P5`），并进行单头/去头推理消融：

```bash
python experiments/detection/project2_2612/analyze_heads.py \
  experiments/detection/project2_2612/runs/YOLO11_official/<run-name> --split test
```

完整阶段实验记录见：[fast模式实验报告.md](docs/fast模式实验报告.md)、[轻量化与小目标消融实验报告.md](docs/轻量化与小目标消融实验报告.md)。
