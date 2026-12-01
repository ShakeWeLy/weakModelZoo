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
| (11) EMS / Fig.5 | `src/models/graph/HebrainGNN/ems.py` + `visualize_fig5.py` |

---

## Fig.5（EMS）

\[
EMS_r=\frac1T\sum_{t=1}^T\frac1N\sum_{i=1}^N z_i^r
\]

- `z_i^r`：节点 \(i\) 在边类型 \(r\) 下 head 输出的通道均值绝对值  
- 左列异构 `hebraingnn`，右列同构 `hebraingnn_homo`（边类型共享 head）  
- 红=Inter，蓝=Intra；阴影为受试者间 std  
- 训练时 `train.track_ems=true` 会写入 `ems_history.json`

```bash
# 一键冒烟出图
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig5.py --quick

# 或指定已有 run
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig5.py \
  --hetero-run fig5_hetero_quick_V1 --homo-run fig5_homo_quick_V1
```

---

## Fig.6 / Table2（预训练消融）

| Setting | 含义 | 配置 |
| --- | --- | --- |
| HebrainGNN | 预训练 + 微调 | `-m hebraingnn --set train.mode=full` |
| HebrainGNN-Scratch | 不预训练 | `-m hebraingnn_scratch` |
| HebrainGNN-SSL | 预训练 + 逻辑回归探针 | `-m hebraingnn_ssl` |

Fig.6：横轴 `train_ratio` 0.5–0.9，左 F1 / 右 AUC；红=full，蓝=scratch；阴影为差距并标注相对提升率。

```bash
# Fig.6 + Table2 冒烟
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig6.py --quick

# 只画 Fig.6
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig6.py --quick --skip-table2
```
