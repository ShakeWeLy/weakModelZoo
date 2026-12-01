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
│       ├── hebraingnn.toml          # full：预训练+微调
│       ├── hebraingnn_scratch.toml  # scratch：不预训练
│       ├── hebraingnn_ssl.toml      # ssl：预训练+逻辑回归
│       └── hebraingnn_homo.toml     # 同构对照（Fig.5）
├── visualize_fig5.py / visualize_fig6.py
├── trainer/
│   ├── config.py                  配置合并；model_output_dir = runs/<display_name>/
│   ├── recorder.py                run 目录、summary.json、_V 递增
│   ├── models.py                  模型注册表 → src.models.graph.HebrainGNN
│   ├── data.py                    batch 格式 / synthetic DataLoader
│   ├── trainer.py                 TwoStageTrainer（full/scratch/ssl）
│   ├── optim.py / metrics.py
│   └── __init__.py
└── runs/
    └── <display_name>/
        └── <seq>_<tag>_V<n>/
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

## 数据格式

每个受试者一张异构脑网络；DataLoader 输出的 **batch** 是 `dict`（不用 `torch_geometric`）。默认 `N=90`（脑区数）、`C0=in_channels`（节点特征维）。

### Batch 字段

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `X` | `[B, N, C0]` | 节点特征矩阵；单图为 \(X\in\mathbb{R}^{N\times C_0}\)，第 \(i\) 行是脑区 \(i\) 的功能连接特征（fMRI） |
| `adj_list` | 长度 2，各 `[B, N, N]` | 见下表 |
| `edge_weight_list` | 长度 2，各 `[B, N, N]` | 与 `adj_list` 对齐的 DTI 边权 |
| `mask_left` | `[N]` bool | 左半球节点掩码 |
| `mask_right` | `[N]` bool | 右半球节点掩码 |
| `y` | `[B]` long | 图级分类标签 |

`adj_list` / `edge_weight_list` 顺序固定：

| 下标 | 符号 | 边含义 |
| --- | --- | --- |
| `[0]` | `A_intra` / `E_intra` | 半球内：L–L、R–R（同一边类型） |
| `[1]` | `A_inter` / `E_inter` | 半球间：L–R 与 R–L **合在一张**邻接里 |

> `adj_list` **不是** L–R–L 两跳图，也不是拆好的 `A_LR`/`A_RL`；那是 UCN 内部从 `A_inter` 推出来的。

### HBN / UCN 各自用什么

```text
batch
 ├─ X, adj_list=[A_intra, A_inter], edge_weight_list=[E_intra, E_inter]
 │     └─► HBN（公式1）→ 节点表征 Z
 │
 └─ 仅 A_inter + mask_left/right
       ├─ 拆出 A_LR、A_RL
       ├─ 两跳：A_L^Φ = A_LR @ A_RL（L–R–L）
       │         A_R^Φ = A_RL @ A_LR（R–L–R）
       ├─ 二值化 / 去自环 / 加自环 / 对称归一化
       └─► UCN（公式2）：以 Z 为特征，在 [A_L^Φ, A_R^Φ] 上 SGC
```

- **HBN**：看两种原始边（半球内 + 半球间）+ 边权。  
- **UCN**：不直接吃 L–R；吃由 L–R/R–L 乘出的同侧两跳邻接；节点特征是 HBN 的 `Z`，不是原始 `X`。

### 模型调用

```python
logits = model(
    batch["X"],                 # [B, N, C0]
    batch["adj_list"],          # [A_intra, A_inter]
    batch["edge_weight_list"],  # [E_intra, E_inter]
    batch["mask_left"],         # [N]
    batch["mask_right"],        # [N]
)
# logits: [B, num_classes]
```

### Dataset 单样本（collate 前）

每个受试者：

| 字段 | 形状 |
| --- | --- |
| `X` | `[N, C0]`，第 \(i\) 行 = 脑区 \(i\) 的功能连接特征 |
| `A_intra`, `A_inter`, `E_intra`, `E_inter` | 各 `[N, N]` |
| `y` | 标量 |

`mask_left` / `mask_right` 由 Dataset 共享，在 `collate_brain_graphs` 时挂到 batch。

### 接入真实 DTI/fMRI 时

每个受试者对齐上述字段即可：

1. `X \in \mathbb{R}^{N \times C_0}` ← 各脑区 fMRI 功能连接特征（行 = 脑区）  
2. DTI 结构边拆成 intra / inter 的 `A` 与 `E`  
3. 长度 `N` 的左右半球掩码  
4. 受试者级标签 `y`  

当前可用：

- `dataset_name=synthetic`：按该形状随机造数（冒烟）
- `dataset_name=andi41`：读 project_3 / ADNI 的 `andi41_dfsc_train.npz`
  - `X` ← 各段 FC 平均后的行向量（`C0=N=116`）
  - `A/E_*` ← SC 按 AAL 左右半球拆成 intra / inter
  - Vermis 并入左半球掩码，避免中线边被丢弃

---

## 用法

在仓库根目录执行：

```bash
# 快速冒烟（synthetic 数据，Stage1+Stage2 各 1 epoch）
# Windows base：/f/Pydata/anacondai/python.exe experiments/.../train.py ...
conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py -m hebraingnn --quick

# andi41 真实数据短跑（不要加 --quick，以免把 N 改成 40）
/f/Pydata/anacondai/python.exe experiments/classification/project3_2612_HebrainGNN/train.py -m hebraingnn \
  -n andi41_smoke_V1 --epochs 2 \
  --set dataset.dataset_name=andi41 \
  --set dataset.data_dir=F:/MRI/project_3/connectome \
  --set dataset.batch_size=4 \
  --set train.stage1_epochs=2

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
