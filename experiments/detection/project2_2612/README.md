# project2_2612：YOLO11 检测实验

本实验复用仓库 YOLO 检测数据、criterion、验证器、EMA、checkpoint 与记录流程。YOLO11 使用 C3k2 backbone/neck、SPPF、C2PSA 和兼容 YOLOv8 的 Task-Aligned DFL 检测头。

## 目录

```text
project2_2612/
├── README.md
├── train.py
├── analyze_features.py          # 通用特征工具驱动的 YOLO11 特征分析
├── configs/
│   ├── global.toml
│   └── models/yolo11s.toml
└── trainer/                 # 沿用 project2_2611 的通用检测训练流程
```

训练器从当前实验目录读取配置，结果保存在 `runs/YOLO11/<run>/`。默认数据为仓库根目录下的 `data/Det_Fly`，要求包含 YOLO 格式 `data.yaml`、`images/{train,val}` 与 `labels/{train,val}`。

## 用法

在仓库根目录运行：

```bash
python experiments/detection/project2_2612/train.py -m yolo11s --quick
python experiments/detection/project2_2612/train.py -m yolo11s --epochs 300
```

普通 YOLO11s 三 seed 训练（seed 42/43/44，每组 50 epochs，数据默认复用 `data/Det_Fly`）：

```bash
bash experiments/detection/project2_2612/run_yolo11.sh
```

脚本按 seed 顺序串行训练，也支持传入训练参数，例如 `bash experiments/detection/project2_2612/run_yolo11.sh --epochs 30`。

可用 `--set dataset.data_dir=/path/to/data` 覆盖数据目录，或用 `--set model.params.variant=n` 切换规模（n/s/m/l/x）。`--quick` 使用 CPU、1 epoch 和每 epoch 两个 batch，适合检查数据与训练链路。

## 特征冗余分析

训练完成后，可以对 run 的 best checkpoint 在验证集上采集 backbone/neck 的 P3、P4、P5 特征：

```bash
python experiments/detection/project2_2612/analyze_features.py \
  experiments/detection/project2_2612/YOLO11/runs/<run-name> \
  --checkpoint best --split val --max-images 64
```

也可以训练结束后自动分析 best checkpoint：

```bash
python experiments/detection/project2_2612/train.py -m yolo11s --analyze
```

分析脚本复用 `src.analysis` 的 hook、通道统计、Pearson/Cosine 相似度和 linear CKA；数据集和模型由 project2_2612 负责加载。结果默认写入 `<run>/feature_analysis/<split>_<checkpoint>/`，包含 `summary.json`、逐通道统计 CSV 和每层相似度矩阵（`.npy`）。可用 `--output-dir` 指定其他位置，`--pool-size` 控制特征图池化尺寸和内存占用。
