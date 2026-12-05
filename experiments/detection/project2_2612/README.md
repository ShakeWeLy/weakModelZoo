# project2_2612：YOLO11 检测实验

本实验复用仓库 YOLO 检测数据、criterion、验证器、EMA、checkpoint 与记录流程。YOLO11 使用 C3k2 backbone/neck、SPPF、C2PSA 和兼容 YOLOv8 的 Task-Aligned DFL 检测头。

## 目录

```text
project2_2612/
├── README.md
├── train.py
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

可用 `--set dataset.data_dir=/path/to/data` 覆盖数据目录，或用 `--set model.params.variant=n` 切换规模（n/s/m/l/x）。`--quick` 使用 CPU、1 epoch 和每 epoch 两个 batch，适合检查数据与训练链路。
