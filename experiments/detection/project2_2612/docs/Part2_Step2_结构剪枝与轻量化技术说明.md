# Part II Step 2：Detect/cv2 算力减负与分层保护式结构剪枝技术说明

> 本文档说明 Part II Step 2 为 `YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca`（及 `cv3w128`）模型体系设计与实现的**轻量化 + 结构化剪枝套件**，涵盖设计动机、核心代码机制、分层耦合规则、产出目录约定与首轮实测结果。

---

## 一、 设计动机：从 `module_cost` 与 `fn_analysis` 定量瓶颈出发

基于 Part I 完成的 `ctx_ca`（3.331M 参数，18.469G FLOPs）逐层复杂度审计，模型的**参数分布**与**算力分布**高度分离：

1. **参数集中在深层低分辨率端（占全网 82.0%）**：
   - `Backbone/stage5`：`1,447,296`（**43.5%**）
   - `Backbone/stage4`：`755,712`（**22.7%**）
   - `Neck/c3k2_p4`：`~526K`（**15.8%**）
2. **算力集中在高分辨率 `160×160` P2 回归支路**：
   - `Detect/cv2` 仅占 `78,144` 参数（2.3%），却在 `160×160` 特征图上连续跑两层标准 3×3 卷积，消耗 **`3.985G FLOPs`**（占全网 **21.6%**）。
3. **浅层特征是 `<16px` 极小目标生命线（必须零损伤保护）**：
   - `Backbone/stem`、`Backbone/stage2`、`Neck/reduce3`、`Neck/c3k2_p2` 与 `Detect/cv3`（含 `MSContextDW + CoordAtt`）合计参数极小，但一旦被剪掉就会直接破坏 `160×160` 极小目标边缘响应与分类校准精度。

因此 Step 2 拆成两条正交路线并支持组合：
- **路线 A（结构化头设计 / 重训消融）**：`Detect/cv2` 的 `box_mode` 算力减负；
- **路线 B（训练后物理剪枝 + 微调恢复）**：分层保护式结构化通道剪枝 + 一阶泰勒（`Taylor1`）重要度校准。

---

## 二、 路线 A：`Detect/cv2` 高分辨率框分支算力减负（`box_mode`）

在 [yolov8.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/yolov8.py) 与 [yolo11.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/yolo11.py) 中为 `Detect` 与 `YOLO11` 新增 `box_mode` 参数（默认 `"std"` 保持完全向后兼容），由 `_build_cv2_branch` 统一构建：

| `box_mode` | `cv2` 结构 | 全网参数 (M) | 全网 FLOPs (G) | `cv2` FLOPs (G) | 相对 `std` 的 `cv2` 算力降幅 |
|---|---|---:|---:|---:|---:|
| `"std"`（默认） | `Conv3x3(64→64) → Conv3x3(64→64) → Conv1x1(64)` | 3.331 | 18.469 | 3.985 | 基线 |
| `"half"` | `Conv3x3(64→32) → Conv3x3(32→32) → Conv1x1(32)` | 3.282 | 16.004 | 1.520 | **-61.9%** |
| `"dw"` | `[DWConv3x3 + PW1x1](64→64) ×2 → Conv1x1(64)` | 3.266 | 15.172 | 0.688 | **-82.7%** |
| `"dw_half"` | `[DWConv3x3 + PW1x1](64→32) ×2 → Conv1x1(32)` | 3.259 | 14.790 | 0.306 | **-92.3%** |

配套同步改动：
- [analyze_cost.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/analyze_cost.py)：`_detect_branch_specs` 动态识别 `Detect/cv2` 分支内的 `Conv3x3` 与 `DW+PW` 子模块并分别统计 FLOPs。
- 新增 6 份配置（均设置 `runs_dir = "prunes"`）：`yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_{boxhalf,boxdw,boxdwhalf}{,_seed42}.toml`。

---

## 三、 路线 B：分层保护式真实物理结构剪枝（`prune_yolo11.py`）

核心实现在 [prune_yolo11.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/prune_yolo11.py)。区别于仅将权重置零的“伪稀疏（零掩膜）”，本模块**直接原地裁剪并重建缩小后的 `Conv2d` / `BatchNorm2d` 实体张量与层间依赖耦合通道**，真实减少参数量、计算量、ONNX 节点权重尺寸与 TensorRT 显存/时延。

### 1. 通道重要性校准准则（支持 3 种）
- **`taylor1`（默认推荐）**：通过 `compute_taylor1_scores` 在真实训练集抽取若干 batch，使用模型原有的完整检测损失（含 `cls=2.0` + `CIoU` + `NWD(w=0.5, C=12)` + `DFL`）做反向传播，按 $|w \cdot \nabla w|$ 累计通道一阶泰勒敏感度；若同一输出通道后接 `BatchNorm2d`，会联合累加 `Conv2d.weight` 与对应 `BN.weight`/`BN.bias` 的一阶贡献。
- **`bn_gamma`**：以对应 `BatchNorm2d.weight` 的 $|\gamma|$ 排序。
- **`l1`**：以对应 `Conv2d` 输出卷积核的 $L_1$ 范数排序。

所有保留通道数默认通过 `_round_keep(..., round_to=8, min_ch=16)` 向 8 对齐（兼顾 GPU TensorCore 对齐与小模块下界保护）。

### 2. 分层耦合裁剪图（保证前向形状严格闭合）

剪枝顺序按计算图上下游耦合关系依次收缩并重排保留索引：

1. **`Backbone/stage3.1`（可选，默认 `0%` 或轻剪）**
   - `stage3.1` 内部 `C3k2` 隐藏通道 `c` 与 Bottleneck `cv1/cv2`；
   - 若启用 `stage3_prune > 0`，其输出 `ch3` 耦合裁剪 `stage4.0` 输入与 `neck.c3k2_p3.cv1` 拼接切片的对应区段；默认纯 `P2` 模式下可同步耦合收窄 `neck.c3k2_p3 → neck.reduce3.in`。
2. **`Backbone/stage4.1`（重点裁剪对象）**
   - 同步缩小 `stage4.1` (`C3k2`) 内部通道、Bottleneck 隐藏通道及输出通道 `ch4`；
   - 耦合裁剪下游 `stage5.0` 输入与 `neck.c3k2_p4.cv1` 中来自 P4 的拼接区段。
3. **`Backbone/stage5`（最深层主裁剪区：`stage5.0 → stage5.1 → stage5.2 → stage5.3 → neck.reduce5`）**
   - 严格对齐 `c5` 为 **8 的倍数**（保障 `C2PSA` 内 `c1 = c5 // 2` 为 4 的倍数，满足 `heads=2` 整除要求）；
   - **`C3k2`（`_prune_c3k2`）**：同时兼容标准 `Bottleneck` 与 `C3K`（含内嵌子 Bottleneck 与 `cv1/cv2/cv3` 三分支拼接）；联合主分支 `cv1` 后半与子块输出得分，统一选出共同保留的 split `c` 索引，避免残差/拼接维度错位；
   - **`SPPF`（`stage5.2`）**：压缩 `sppf.cv1` 通道 $c'$ 后，按 `[c', 2c', 3c', 4c']` 同步映射 4 路池化拼接输入给 `sppf.cv2`；
   - **`C2PSA` + `Attention`（`_prune_c2psa`）**：先对 `x1` 分半按 `heads=2` **分头对称 Top-K**（确保两个注意力头各均匀保有 `new_c1 // 2` 通道），再按 `heads` 重排切片 `qkv` 权重 `[q_ch, k_ch, v_ch]`、`pe`（`DWConv` 分组数等于 `v_ch`）、`proj`、`ffn` 及 `cv2`，保持注意力和位置编码分组卷积严格合法。
4. **`Neck/reduce5 → c3k2_p4 → reduce4 → c3k2_p3`（只剪高层融合路径，不动 P2）**
   - 保留 `c3k2_p3.cv1` 中来自 `p2_to_p3`（若有）与 `reduce3` 的拼接偏移完整对齐；
   - `head_mode` 为 `p2` / `p23` / `p3` 时支持收缩 `c3k2_p4` 与 `reduce4` 输出。
5. **`Detect/cv2`（`160×160` 框分支通道减半）**
   - 当 `cv2[i]` 为标准 `Conv3x3`（非 `TaskInteractBlock` / `DW`）时，同步剪小 `branch[0]`、`branch[1]` 中间通道及 `branch[2]`（`Conv1x1` 回归投影层）的输入通道（默认 `64 → 32`）；
   - **完全保护区（剪枝率恒为 0）**：`backbone.stem`、`backbone.stage2`、`neck.reduce3`（输出）、`neck.c3k2_p2`、`detect.cv3`（分类上下文与坐标注意力支路）。

### 3. 四档预置策略与真实结构压缩率（基于 `ctx_ca` Teacher, `640×640`）

| 预设 (`--preset`) | `stage5` | `stage4/c3k2_p4` | `stage3/p3` | `detect.cv2` | 总参数 (M) | FLOPs (G) | `p2` / `cv3` 参数 |
|---|---:|---:|---:|---:|---:|---:|---|
| Teacher (`ctx_ca`) | - | - | - | - | 3.331M | 18.469G | 33,152 / 13,265 |
| `box_half` | 0% | 0% | 0% | 50% | 3.282M (-1.5%) | 16.004G (-13.3%) | **33,152 / 13,265 (0 损伤)** |
| `lite_p45` | 50% | 50% | 0% | 50% | **1.394M (-58.2%)** | 12.579G (-31.9%) | **33,152 / 13,265 (0 损伤)** |
| `compact_p45` | 62.5% | 50% | 25% | 50% | **1.083M (-67.5%)** | 10.930G (-40.8%) | **33,152 / 13,265 (0 损伤)** |
| `ultra_tiny` | 75% | 62.5% | 37.5% | 50% | **0.763M (-77.1%)** | 9.806G (-46.9%) | **33,152 / 13,265 (0 损伤)** |

---

## 四、 `prune_spec` 可持久化重建与训练/导出生态闭环

为了保证剪枝后的非常规通道拓扑在后续所有脚本中零配置兼容，剪枝流程接入了全链路重建机制：

1. **拓扑快照 `prune_spec`**：`prune_yolo11_model` 返回紧凑 JSON 字典 `{"policy": ..., "groups": ...}`，写入目标 run 的 `config.yaml["model"]["prune_spec"]`。
2. **`build_model(cfg, nc)` 自动重塑**（[models.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/trainer/models.py)）：先构建基础 `YOLO11`，若存在 `model.prune_spec` 则自动调用 `apply_prune_spec` 重塑模块形状后再返回，因此 `eval.py`、`analyze_cost.py`、`analyze_heads.py`、`analyze_fn.py` 与 `export.py`（ONNX / TensorRT）**一行不用改即可直接加载剪枝模型**。
3. **`Trainer` 权重衔接**（[trainer.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/trainer/trainer.py)）：支持 `train.init_checkpoint`（在构建 `ModelEMA` 之前加载 `pruned_init.pth`），确保微调阶段 `EMA` 与优化器从真实剪枝权重平滑起步。
4. **独立目录与按模型日志规范**：
   - 剪枝与 `box_mode` 结果统一写入独立的 `experiments/detection/project2_2612/prunes/<Model>/<Run>/`（不污染 `runs/`），与 `exports/` 一致；[export.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/export.py) 的 `resolve_export_dir` 同时支持从 `runs/` 和 `prunes/` 镜像映射到 `exports/`；
   - [prune.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/prune.py) 会在对应 `<Run>/` 内生成 `prune.log` 与 `prune_report.json`；
   - [run_part2_step2_prune.sh](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/run_part2_step2_prune.sh) 将每个模型的完整终端输出直接写进对应 `prunes/<Model>/latest.log`（及 `run_<时间戳>.log`），并生成跨实验汇总表 `prunes/part2_step2_summary.{csv,md}`。

---

## 五、 首轮 `--fast`（20% 数据）实测结果小结

在 Det_Fly `test`（1,501 张图）上的首轮快速筛选已验证两条核心结论（详见 [part2_step2_summary.md](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/prunes/part2_step2_summary.md)）：

- **路线 A（从头训 `--fast` 100ep）**：`boxdw`（3.266M / 15.17G）取得 `mAP@0.5 = 88.22%`、`<16px = 83.47%`，全面优于强行减半通道的 `boxhalf`（87.05%）与 `boxdwhalf`（87.30%），且略胜同规模 `ctx_ca_fast`（88.08% / 83.39%）。
- **路线 B（`Taylor1` 剪枝 + 仅 `30ep --fast` 微调 ≈ 6 个全量 epoch）**：
  - `lite_p45`（**1.394M, -58.2%**）：`mAP@0.5 = 92.92%`、`mAP@50:95 = 57.35%`、`<16px = 88.47%`、`FN = 147`；
  - `compact_p45`（**1.083M, -67.5%**）：`mAP@0.5 = 92.72%`、`mAP@50:95 = 57.30%`、**`<16px = 90.93%`、`FN = 117`**（反超全量 Teacher 的 `88.56% / FN=145`）；
  - `ultra_tiny`（**0.763M, -77.1%**）：`mAP@0.5 = 92.89%`、`mAP@50:95 = 57.16%`、`<16px = 88.81%`、`FN = 142`。

当前主要未收敛项仅在于 **高 IoU 框回归（`mAP@50:95` 相比 Teacher 60.00% 低 ~2.7%p）**，后续路径清晰：
1. 完成 `lite_p45 / compact_p45 / ultra_tiny` 的 **50ep 全量微调 + TensorRT FP16 导出压测**；
2. 对极限压缩模型（如 `compact_p45` / `ultra_tiny`）在 **Step 3** 接入“前景掩膜 P2 特征对齐 + DFL/Cls Logits 蒸馏”，针对性补齐高 IoU 精确定位。

---

## 六、 涉及代码与测试清单

| 文件 | 作用 |
|---|---|
| [prune_yolo11.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/prune_yolo11.py) | `Taylor1`/`bn_gamma`/`l1` 通道评分、耦合依赖物理剪枝、`C3k2/C3K/SPPF/C2PSA/cv2` 重建与 `apply_prune_spec` |
| [yolov8.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/yolov8.py) / [yolo11.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/src/models/detection/YOLO/yolo11.py) | 新增 `box_mode`（`std/half/dw/dw_half`）轻量化盒分支 |
| [prune.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/prune.py) | 校准 → 剪枝 → 零样本评测 → 微调 → 全套 `eval`/`analyze_*` CLI 入口（产出写入 `prunes/`） |
| [models.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/trainer/models.py) / [trainer.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/trainer/trainer.py) | `prune_spec` 自动拓扑重建与 `train.init_checkpoint` 微调初始化 |
| [run_part2_step2_prune.sh](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/run_part2_step2_prune.sh) | 服务器一键队列脚本（按模型目录存日志 + 可选自动 TRT FP16 导出 + 汇总表生成） |
| [test_part2_step2_prune.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/tests/test_part2_step2_prune.py) | 17 项 Step 2 单元测试与端到端剪枝微调测试（与 Step 1 共 24 项全部通过） |
