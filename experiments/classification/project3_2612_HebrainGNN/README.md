# project3_2612_HebrainGNN：分类实验脚手架（HebrainGNN）

面向 **HebrainGNN**（Heterogeneous Graph-Based Multimodal Brain Network Learning）的分类实验目录。  
结构对齐 `experiments/classification/project2_2611_DSTFP`，采用相同的 **命名 / 结果路径** 约定。

源码：`src/models/graph/HebrainGNN/`（原名 HGMBN，已重命名）。

---

## 目录结构

```text
project3_2612_HebrainGNN/
├── README.md
├── train.py                       训练入口（Stage1 对比 + Stage2 监督）
├── analyze.py                     评估入口
├── notes/
│   └── TODO.md
├── configs/
│   ├── global.toml
│   └── models/
│       └── hebraingnn.toml
├── trainer/
│   ├── config.py                  配置合并；model_output_dir = runs/<display_name>/
│   ├── recorder.py                run 目录、summary.json、_V 递增
│   ├── models.py                  模型注册表 → src.models.graph.HebrainGNN
│   ├── data.py                    synthetic 脑网络 DataLoader
│   ├── trainer.py                 TwoStageTrainer
│   ├── optim.py / metrics.py
│   └── __init__.py
└── runs/
    └── HebrainGNN/
        └── <seq>_HebrainGNN_V<n>/
```

---

## 命名与结果路径

| 项 | 约定 |
| --- | --- |
| run `name` | `001_HebrainGNN_V1`（序号 + 标签 + 版本） |
| 日期 | 写在 `description` 开头：`2026-12-01 \| ...` |
| 结果路径 | `runs/<display_name>/<name>/` |

复跑同配置时自动 `_V2`、`_V3`…

---

## 配置合并顺序

`global.toml` → `models/<model>.toml` → `global.[quick]` → `model.[quick]`（仅 `--quick`）→ `--epochs` / `--set`

---

## 用法

在仓库根目录执行：

```bash
# 快速冒烟（synthetic 数据，Stage1+Stage2 各 1 epoch）
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py -m hebraingnn --quick

# Stage2 冻结编码器
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py -m hebraingnn --quick \
  --set train.freeze_encoders=true

# 只初始化 run 目录
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py -m hebraingnn --init-only

# 评估
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/analyze.py \
  -m hebraingnn -n 001_HebrainGNN_V1
```

---

## 公式 ↔ 代码

| 公式 | 代码 |
| --- | --- |
| (1) HBN | `src/models/graph/HebrainGNN/HBN.py` |
| (2) UCN | `src/models/graph/HebrainGNN/UCN.py` |
| (6)(7) 对比预训练 | `src/loss/self_supervised/InfoNCE.py` → `MIContrastiveLoss` |
| (8)(9)(10) 读出+分类 | `src/models/graph/HebrainGNN/model.py` → `HebrainGNN` |
