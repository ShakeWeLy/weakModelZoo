# 面向弱小无人机检测与边缘部署的轻量化 P2-Lite5 网络及剪枝蒸馏方法

[作者1^1]，[作者2^1*]，[作者3^1]

（[1. 单位/学院名称，省 市 邮编]）

**摘要：【目的】** 针对复杂航拍背景下弱小无人机目标像素占比极低（`Det_Fly` 测试集 78.6% 目标等效边长不足 16 px）、现有多尺度检测模型存在高层检测头冗余及分类置信度偏低的问题，提出一种面向单类弱小目标检测与高实时部署的轻量化网络 `P2-Lite5`，并构建分层保护式物理通道剪枝与前景光晕掩膜知识蒸馏协同压缩框架。**【方法】** 首先基于 `YOLO11s` 开展检测头归因与参数分布审计，移除贡献为零的高步长 `P4/P5` 检测支路及自底向上 `PAN` 路径，将骨干 `Stage5` 通道缩减为原来的 50%（`Lite5`）并把检测输出前移至高分辨率 `P2` 特征层（`160×160`，`stride=4`）；在分类头（`cv3`）中并行设计两条互补分支——面向高稳定多尺度上下文建模的 `ctx_ca`（`MSContextDW+CoordAtt`）与面向规整低碎片部署的宽通道分支 `cv3w128`（`cls_min_ch=128`）。其次，针对深层参数集中（`81.9%`）而定位分支算力占比高（`21.6%`）的失配特征，提出分层保护式一阶泰勒（`Taylor1`）物理通道剪枝策略：对浅层边缘与分类支路（`Stem`、`Stage2`、`reduce3`、`c3k2_p2`、`Detect.cv3`）实施零剪枝保护，对其余层执行带耦合依赖同步与 `8` 通道对齐的实体张量裁剪，并序列化保存 `prune_spec` 拓扑。最后，设计基于 `3×3` 最大池化前景光晕掩膜的 `P2` 知识蒸馏损失（`DetectionDistillLoss`），将空间归一化权重置于通道 `softmax` 之外以规避负蒸馏，融合置信度加权 `DFL` 边界分布蒸馏与前景/难负背景双域分类蒸馏，联合恢复超微学生模型表征。**【结果】** 在 `Det_Fly` 标准测试集（`1 501` 幅 4K 等比缩放图像）上：1）Part I 全量三种子试验中，`ctx_ca`（`3.331M`、`18.47G FLOPs`）取得 `93.93±0.05%` 的 `mAP@0.5` 与 `88.81±0.31%` 的 `<16 px` 召回率，较官方 `YOLO11s` 基线（`11.715M`、`22.94G FLOPs`、`mAP@0.5=87.43%`、`mAP@0.5:0.95=54.27%`）参数量降低 `71.6%`、`mAP@0.5` 提升 `6.50` 个百分点；`cv3w128`（`3.345M`）在 `ONNX` 图上仅含 `366` 个节点（较 `ctx_ca` 少 `38` 个），并在后续深层剪枝与 `TensorRT FP16` 导出中反超 `ctx_ca`。2）物理剪枝微调阶段，`cv3w128_compact_p45`（`1.097M`、`11.73G`）取得全项目最高的 `mAP@0.5=94.92%`（`TRT FP16`），作为同源冻结教师；`cv3w128_ultra_tiny`（`0.777M`、`10.60G`）经修复后的 `V2` 蒸馏后，`TRT FP16` 下达到 `mAP@0.5=94.78%`、`mAP@0.5:0.95=60.87%`、`<16 px` 召回率 `91.69%` 及 `2 065.5 frame/s`（`0.4841 ms`）；极限剪枝的 `nano_p45_kd`（`0.523M`、`8.82G`）参数量较官方基线缩减 `95.5%`，`TRT FP16` 引擎仅 `3.97 MB`、`2 148.0 frame/s`（`0.4656 ms`），仍保持 `mAP@0.5=94.34%` 与 `mAP@0.5:0.95=60.39%`。3）全链路 `TRT FP16` 相对 `PyTorch FP32` 的 `mAP@0.5` 漂移均收敛在 `-0.17~+0.03` 个百分点以内，输出余弦相似度不低于 `0.99999997`。**【结论】** 围绕单类弱小目标开展高分辨率检测头前移、分类头算子规整化、受保护实体通道剪枝与空间掩膜蒸馏，可在参数缩减 `93.4%~95.5%` 的前提下全面超越未压缩官方基线，为远距反无人机监测与嵌入式实时部署提供了兼顾精度与吞吐的帕累托可行方案。

**关键词：** 弱小无人机检测；YOLO11s；P2-Lite5；分层物理通道剪枝；前景光晕掩膜蒸馏；TensorRT 部署

**中图分类号：** TP391.41　　**文献标志码：** A　　**文章编号：** [投稿后填写]

---

# Lightweight P2-Lite5 Network with Protected Physical Channel Pruning and Masked Distillation for Tiny UAV Detection and Edge Deployment

[AUTHOR First1^1], [AUTHOR Second2^1*], [AUTHOR Third3^1]

([1. Institution / Department Name, City PostalCode, China])

**Abstract: 【Objective】** Detecting tiny unmanned aerial vehicles (UAVs) under complex aerial backgrounds remains challenging because targets occupy only a handful of pixels (78.6% of ground-truth boxes in the `Det_Fly` test set have equivalent side length $\sqrt{wh}<16$ px), while conventional multi-scale detectors suffer from redundant high-stride detection heads and insufficient classification confidence. This study proposes a lightweight single-scale detector, `P2-Lite5`, coupled with layer-wise protected physical channel pruning and spatial-halo masked knowledge distillation for real-time tiny UAV detection. **【Method】** First, head-attribution and per-module cost audits are conducted on `YOLO11s`. The zero-contribution `P4/P5` detection heads and bottom-up PAN path are removed, backbone `Stage5` width is halved (`Lite5`), and detection is moved to the high-resolution `P2` layer (`160×160`, `stride=4`). Two complementary classification heads (`cv3`) are designed: `ctx_ca` (`MSContextDW+CoordAtt`) for multi-scale local-plus-directional context stability, and `cv3w128` (`cls_min_ch=128`) for regular, low-fragmentation deployment. Second, addressing the mismatch between deep-layer parameter concentration (`81.9%`) and box-branch compute cost (`21.6%`), a first-order Taylor (`Taylor1`) physical channel pruning pipeline is implemented. Shallow edge and classification layers (`Stem`, `Stage2`, `reduce3`, `c3k2_p2`, and `Detect.cv3`) receive zero-pruning protection, whereas remaining stages undergo coupled tensor-dimension slicing aligned to multiples of 8 with serializable `prune_spec` reconstruction. Third, a foreground spatial-halo masked `P2` knowledge distillation loss (`DetectionDistillLoss`) applies normalized `3×3` max-pooled halo weights strictly outside channel `softmax` to avoid negative distillation, combined with confidence-weighted `DFL` boundary KL loss and foreground/hard-negative dual-domain classification distillation. **【Result】** On the standard `Det_Fly` test split (`1 501` images letterboxed from `3 840×2 160` to `640×640`): (1) In Part I full-data three-seed experiments, `ctx_ca` (`3.331M`, `18.47G FLOPs`) achieves `93.93±0.05%` `mAP@0.5` and `88.81±0.31%` `<16 px` recall, reducing parameters by `71.6%` and raising `mAP@0.5` by `6.50` percentage points over `YOLO11_official` (`11.715M`, `22.94G`, `mAP@0.5=87.43%`, `mAP@0.5:0.95=54.27%`). Meanwhile, `cv3w128` (`3.345M`) compiles to `366` ONNX nodes (`38` fewer than `ctx_ca`) and surpasses `ctx_ca` after deep pruning and TensorRT export. (2) After physical pruning and 50-epoch fine-tuning, `cv3w128_compact_p45` (`1.097M`, `11.73G`) reaches the highest `mAP@0.5` (`94.92%` under `TRT FP16`) and serves as the homologous frozen teacher. Distilled with the fixed `V2` objective, `ultra_tiny_kd_V2` (`0.777M`, `10.60G`) achieves `mAP@0.5=94.78%`, `mAP@0.5:0.95=60.87%`, `<16 px` recall `91.69%`, and `2 065.5 frame/s` (`0.4841 ms`) on an RTX 4090 (`TRT FP16`). The ultra-compact `nano_p45_kd` (`0.523M`, `8.82G`) slashes parameters by `95.5%` relative to `YOLO11_official` with a `3.97 MB` TRT engine and `2 148.0 frame/s` (`0.4656 ms`), while still retaining `mAP@0.5=94.34%` and `mAP@0.5:0.95=60.39%`. (3) Across all exported models, `TRT FP16` drift versus `PyTorch FP32` remains within `-0.17` to `+0.03` percentage points in `mAP@0.5`, with minimum output cosine similarity `≥0.99999997`. **【Conclusion】** Combining single-scale `P2` reconstruction, operator-regular classification head widening, protected physical channel pruning, and softmax-external halo distillation compresses parameters by `93.4%–95.5%` while surpassing the uncompressed official baseline in both accuracy and throughput, offering a strong Pareto-optimal design for real-time tiny UAV detection.

**Key words:** tiny UAV detection; YOLO11s; P2-Lite5; layer-wise physical channel pruning; foreground halo masked distillation; TensorRT deployment

---

> **收稿日期：** [2026-XX-XX]　　**修回日期：** [2026-XX-XX]  
> **作者简介：** [作者1（19XX—），男/女，硕士/博士研究生，研究方向为计算机视觉与轻量化目标检测，E-mail: xxx@xxx.edu.cn]；*通信作者：[导师姓名（19XX—），教授/研究员，博士生导师，研究方向为……，E-mail: xxx@xxx.edu.cn]。  
> **基金项目：** [项目来源与编号]

---

低空经济与民用多旋翼无人机（UAV）的快速普及对低空空域安全监测提出了更高要求。在远距离光电警戒、机场净空防护与关键设施反制场景中，无人机在 4K 航拍或广域监控画面内往往仅呈十余像素甚至数像素的弱点状轮廓，同时伴随云层亮边、树林冠层、塔吊支架及夜间灯点等强杂波干扰，使得弱小目标检测面临极低信噪比、微弱特征逐层衰减以及端侧算力受限等多重挑战。近年来，以 `YOLO` 系列为代表的单阶段无锚框（Anchor-free）检测器凭借端到端高效推理成为实时检测主流 [1-3]。为应对多尺度通用检测场景，这类模型通常默认保留 `P3`（`stride=8`）、`P4`（`stride=16`）、`P5`（`stride=32`）三尺度检测头并在深层堆叠大容量语义通道与自注意力模块，但在单类别、极小目标主导的无人机检测任务中，这一通用先验带来了三个显著的结构性矛盾：

1. **高层检测头零贡献与主干参数失配。** 对 `YOLO11s` 官方对齐基线（`11.715M` 参数）在 `Det_Fly` 测试集 [4] 上的逐头贡献审计表明，全部 `1 219` 个真正例与 `56` 个误检均来自 `P3`（`80×80`）头，而 `P4` 与 `P5` 的检出数均为 `0`；与此同时，模型近八成参数集中在低分辨率的深层 `Stage4/5` 与高层融合颈，造成严重的参数冗余与小目标语义稀释。
2. **极小目标置信度压制与分类梯度失衡。** 通用检测器在单类任务（`nc=1`）下沿用 `COCO`（`nc=80`）缩放的分类损失增益，且极小目标在稀疏高分辨率网格上仅匹配极少正样本锚点，导致漏检案例中大量目标已经具备准确边界框却因置信度低于判决阈值而被截断（`cls_low`）。此外，传统 `IoU`/`CIoU` 度量对几像素的中心偏移高度敏感，加剧了正样本分配噪声 [5]。
3. **轻量化算子设计与端侧引擎执行效率冲突。** 尽管多分支局部上下文或行列坐标注意力（`CoordAtt`）[6] 能够提升 `PyTorch` 阶段的精度稳定性，但在极低通道剪枝与 `TensorRT FP16` 部署下，细碎的池化、拼接与切片算子会增加图节点数量并降低 `TensorCore` 利用率；若进一步采用缺乏拓扑保护的均匀通道裁剪或未校准的前景蒸馏，则极易损伤 `<16 px` 弱边缘表征甚至触发负蒸馏。

围绕上述问题，本文在统一实验代码库与严格对齐的 `TensorRT 10.7` 部署基准下，提出了一套面向弱小无人机检测的“结构重构—分类头协同—物理通道剪枝—前景掩膜蒸馏”闭环方法。本文主要贡献如下：

1. 提出单尺度高分辨率轻量化架构 **`P2-Lite5`**：裁撤零贡献 `P4/P5` 头与自底向上 `PAN` 路径，将 `Stage5` 通道减半并取消深层 `C3k` 堆叠，直接基于 `stride=4` 的 `P2`（`160×160`）输出检测结果；同时在分类头中并行设计高稳定上下文注意力分支 **`ctx_ca`**（`MSContextDW+CoordAtt`）与面向剪枝部署的高规整宽通道分支 **`cv3w128`**，揭示二者在未剪枝与深度剪枝阶段的适用边界与“母体反转”规律。
2. 提出**分层保护式 `Taylor1` 物理通道剪枝框架**：针对深层参数冗余与 `Detect.cv2` 算力热点失配，实施“浅层与分类支路零剪枝、深层与回归支路分层重剪”策略，给出 `C3k2`、`SPPF`、`C2PSA`（含分头 `Q/K`、`V`、`cv_residual` 与 `FFN`）及 `Detect.cv2` 的耦合实体张量裁剪与 `prune_spec` 可序列化拓扑重建方案，将模型真实压缩至 `0.523M~1.097M`。
3. 设计**前景光晕掩膜 `P2` 知识蒸馏损失（`DetectionDistillLoss`）**：利用 `3×3` 最大池化构造目标邻域光晕掩膜，定位并修复了空间权重置入通道 `softmax` 内部导致的 `V1` 负蒸馏缺陷，在 `V2` 中将归一化权重严格移至 `softmax` 之外，并融合置信度加权 `DFL` 边界分布 KL 散度与前景/难负背景双域分类蒸馏，在同源师生架构上实现零投影损对齐与定位精度的持续提升。
4. 建立覆盖 `PyTorch FP32/FP16` 与 `ONNX/TensorRT FP32/FP16` 的端到端数值与速度对齐评估体系，验证 `ultra_tiny_kd_V2`（`0.777M`）与 `nano_p45_kd`（`0.523M`）在显著超越官方 `YOLO11s` 基线精度与 `<16 px` 召回率的同时，分别实现 `2 065.5` 与 `2 148.0 frame/s` 的单图推理吞吐。

---

## 1　检测与压缩方法

本文方法由 3 个递进环节组成：首先在架构层构建面向弱小目标的单尺度高分辨率网络 `P2-Lite5` 并改进其分类头（`1.1` 节）；其次利用分层保护式物理通道剪枝对深层冗余特征与高分辨率定位卷积实施实体张量压缩（`1.2` 节）；最后采用前景光晕掩膜 `P2` 知识蒸馏对超微剪枝学生进行精度恢复与亚像素边界增强（`1.3` 节）。

### 1.1　改进的轻量化小目标检测网络 P2-Lite5

#### 1.1.1　骨干 Stage5 轻量化与单 P2 检测颈重构

如图 1 所示，官方 `YOLO11s`（`variant='s'`，`gw=0.50`，`gd=0.33`，`c2psa_n=1`，`dw_cls=True`，`reg_max=16`）通过 5 个下采样阶段提取多尺度特征并经双向 `PANet` 送入 `P3/P4/P5` 三个检测头。然而，在远距弱小无人机检测任务中，连续 5 次下采样（`stride=32`）会使 `<16 px` 目标在 `P5`（`20×20`）上坍缩为不足半个特征像素，导致高步长检测头缺乏有效空间响应；同时，`Stage5` 在 `512` 通道下堆叠 `C3k2(c3k=True)`、`SPPF` 与 `C2PSA`，独占了全网过半参数（`6.043M` / `11.715M`，占比 `51.6%`）。

![改进的 P2-Lite5 单尺度弱小无人机检测网络整体架构](./figures/fig1_overall_architecture.png)

**图 1　改进的 `P2-Lite5` 单尺度弱小无人机检测网络整体架构与通道演进路线**  
**Fig. 1　Overall architecture of the improved `P2-Lite5` single-scale tiny UAV detector and physical channel progression**

针对上述结构冗余，本文对网络实施 3 项重构以得到 `P2-Lite5`：

1. **骨干深层轻量化（`Lite5`）**：保持 `Stem`（`32×320×320`）、`Stage2`（`64×160×160`）、`Stage3`（`128×80×80`）与 `Stage4`（`256×40×40`）完整不变；将 `Stage5` 输出通道缩放系数设为 `stage5_scale=0.5`（通道由 `512` 压至 `256`，经 `make_divisible(..., 8)` 对齐），并关闭深层高开销 `C3k` 分支（`stage5_c3k=False`，回退为轻量 `Bottleneck` 构成 `C3k2`），保留 `SPPF(k=5)` 与 `C2PSA(n=1, heads=2)` 以维持低成本全局场景语义提取。该改动将 `Stage5` 参数量由 `6.043M` 锐减至 `1.447M`（`-76.0%`），计算量由 `4.947G` 降至 `1.216G`。
2. **裁撤冗余 `PAN` 路径并构建单向 `Top-Down FPN` 至 `P2`**：移除自底向上 `down2/down3/down4` 及对应 `c3k2_n4/n5` 节点，仅保留 `reduce5 (1×1) → Up×2 → Cat(P4) → c3k2_p4 → reduce4 (1×1) → Up×2 → Cat(P3) → c3k2_p3 → reduce3 (1×1, 64 ch) → Up×2 → Cat(P2) → c3k2_p2` 自顶向下语义融合链，输出高分辨率特征图 $\mathbf{F}_{P2}\in\mathbb{R}^{B\times 64\times 160\times 160}$（`stride=4`）。
3. **检测头前移至单尺度 `P2`**：移除 `P3/P4/P5` 三个检测分支，仅在 `P2` 挂载无锚框解耦 `Detect` 头，形成 `160×160 = 25 600` 个密集预测锚点，使 `10 px` 左右的目标在特征图上仍能覆盖 `2~3` 个网格单元。

表 1 对比了 `YOLO11_official` 与 `P2-Lite5`（以 `ctx_ca` 和 `cv3w128` 两种分类头配置为例）的逐模块参数量与计算量分布。可见，重构后的 `P2-Lite5` 呈现出显著的**“参数—算力分布倒挂”**现象：深层 `Stage5`、`Stage4` 与 `c3k2_p4` 合计占据全网 **`81.9%`** 参数量（以 `ctx_ca` 计：`2.729M / 3.331M`），而浅层高分辨率定位分支 `Detect.cv2` 仅占 **`2.3%`** 参数量（`78 144`），却因运行在 `160×160` 全分辨率上而消耗全网 **`21.6%`** 计算量（`3.985G / 18.469G`）。这一量化审计直接奠定了 `1.2` 节分层保护式剪枝的策略依据。

**表 1　`YOLO11_official` 与 `P2-Lite5` 关键模块参数量与计算量审计（`640×640, B=1`）**  
**Table 1　Per-module parameter and FLOPs audit of `YOLO11_official` and `P2-Lite5` (`640×640, B=1`)**

| 模块名称 | 输出分辨率 / 步长 | `YOLO11_official` 参数 / FLOPs | `P2-Lite5 (ctx_ca)` 参数 / FLOPs | `P2-Lite5 (cv3w128)` 参数 / FLOPs | 剪枝保护策略 |
|---|---|---:|---:|---:|---|
| `backbone.stem` | `320×320 / 2` | 928 / 0.177G | 928 / 0.177G | 928 / 0.177G | 零剪保护（`0%`） |
| `backbone.stage2` | `160×160 / 4` | 47 616 / 2.413G | 47 616 / 2.413G | 47 616 / 2.413G | 零剪保护（`0%`） |
| `backbone.stage3` | `80×80 / 8` | 189 440 / 2.412G | 189 440 / 2.412G | 189 440 / 2.412G | 轻度剪枝 |
| `backbone.stage4` | `40×40 / 16` | 755 712 / 2.412G | 755 712 (22.7%) / 2.412G | 755 712 / 2.412G | 重点剪枝 |
| `backbone.stage5` | `20×20 / 32` | 6 042 880 / 4.947G | 1 447 296 (43.5%) / 1.216G | 1 447 296 / 1.216G | 重点剪枝 |
| `neck.c3k2_p4` | `40×40 / 16` | 525 824 / 1.678G | 525 824 (15.8%) / 1.678G | 525 824 / 1.678G | 重点剪枝 |
| `neck.c3k2_p3` | `80×80 / 8` | 131 840 / 1.678G | 131 840 / 1.678G | 131 840 / 1.678G | 轻度剪枝 |
| `neck.c3k2_p2` | `160×160 / 4` | — | 33 152 (1.0%) / 1.678G | 33 152 / 1.678G | 零剪保护（`0%`） |
| `detect.cv2` | `160×160 / 4` | 639 936 / 2.340G *(三头)* | 78 144 (2.3%) / **3.985G (21.6%)** | 78 144 / **3.985G (20.7%)** | 算力减负剪枝 |
| `detect.cv3` | `160×160 / 4` | 179 843 / 0.690G *(三头)* | 13 265 (0.4%) / 0.556G | 27 329 / 1.353G | 零剪保护（`0%`） |
| **全网合计** | — | **11 715 059 / 22.941G** | **3 330 625 / 18.469G** | **3 344 689 / 19.266G** | — |

注：表中括号内百分比以 `P2-Lite5 (ctx_ca)` 全网为分母；`neck.reduce5/4/3` 等轻量 `1×1` 卷积计入全网合计，未单列行；`YOLO11_official` 的 `detect.cv2/cv3` 为 `P3/P4/P5` 三头之和。

#### 1.1.2　分类头（cv3）结构改进：ctx_ca 与 cv3w128

前期试验表明，纯 `P2-Lite5` 虽已显著提升小目标召回，但在 `64` 通道标准深度可分离分类头（`DWConv3×3+PWConv1×1`）下感受野局限于紧邻局部窗口，难以区分远方无人机点状特征与云边/建筑角点等长程纹理杂波。为此，本文在 `Detect.cv3` 分支中设计了两条面向不同部署侧重的改进方案（图 2），二者均在后续剪枝中保持 `0%` 零剪保护，以确保极弱目标判别灵敏度。

![分类头改进分支 cv3w128 与 ctx_ca 及可剪枝定位分支 cv2 结构](./figures/fig2_improved_modules.png)

**图 2　分类头改进结构 `cv3w128` 与 `ctx_ca`（`MSContextDW+CoordAtt`）及定位分支 `cv2` 对比**  
**Fig. 2　Comparison of improved classification heads (`cv3w128` vs. `ctx_ca`) and the pruned box branch (`cv2`)**

1. **多尺度上下文与坐标注意力分支 `ctx_ca`（`64 ch`，面向高精度稳定性）**：在 `cv3` 首组 `DW3×3+PW1×1` 后，将第二个 `DW3×3` 替换为并行多尺度深度上下文模块 **`MSContextDW`**（图 2(b) 左下），融合紧致局部核心（`DW 3×3`）、外围环状感受野（空洞率 `d=2` 的 `DW 3×3`）及水平/垂直各向异性条带上下文（`DW 1×5` 与 `DW 5×1` 均值），并通过可学习逐通道门控 $\boldsymbol{\alpha}_{\mathrm{ctx}}\in\mathbb{R}^{1\times C\times 1\times 1}$（初值 `0.10`）实施残差注入：
   $$\mathbf{Y}_{\mathrm{ms}} = \mathrm{DW}_{3\times 3}(\mathbf{X}) + \boldsymbol{\alpha}_{\mathrm{ctx}} \odot \left[\mathrm{DW}_{3\times 3}^{d=2}(\mathbf{X}) + \frac{1}{2}\left(\mathrm{DW}_{1\times 5}(\mathbf{X}) + \mathrm{DW}_{5\times 1}(\mathbf{X})\right)\right] \tag{1}$$
   经逐点 `PW 1×1` 混洗后，接入缩减比 `r=8`（瓶颈通道 `mip=8`）的坐标注意力模块 **`CoordAtt`**（图 2(b) 右下）。其沿高度与宽度方向分别执行一维全局平均池化 $\mathbf{x}_h = \mathrm{AvgPool}_{(H,1)}(\mathbf{Z})$、$\mathbf{x}_w = \mathrm{AvgPool}_{(1,W)}(\mathbf{Z})$，拼接后经共享 `1×1` 卷积、`BN` 与 `Hardswish` 编码并切分恢复为方向注意力图 $\mathbf{a}_h,\mathbf{a}_w\in(0,1)$（两路卷积偏置初始化为 `+0.85` 以保证训练初期近恒等通行），最后通过有界残差缩放门控输出：
   $$\mathbf{Y}_{\mathrm{ca}} = \mathbf{Z} \odot \left(0.25 + 1.5\cdot \mathbf{a}_h \odot \mathbf{a}_w\right) \tag{2}$$
   下界 `0.25` 可防止弱小目标在训练早期被注意力权值彻底抑制，上界 `1.75` 则为目标相对背景提供足够的对比度放大空间。整个 `ctx_ca` 分类头仅含 `13 265` 参数、`0.556G FLOPs`，但包含行列池化、拼接、切分等细粒度算子（全网编译为 `404` 个 `ONNX` 节点）。

2. **规整宽通道无注意力分支 `cv3w128`（`cls_min_ch=128`，面向深度剪枝与高吞吐部署）**：与堆叠空间/方向注意力算子不同，`cv3w128`（图 2(a)）保持纯净的 `DWConv3×3+PWConv1×1` 串行拓扑，仅通过 `cls_min_ch=128` 将两级分类隐层由 `64` 通道加宽至 `128` 通道（`27 329` 参数、`1.353G FLOPs`）。该设计带来两点关键工程优势：其一，完全规避了 `H/W Pooling`、`Split`、`Concat` 等跨维度访存碎片，全网 `ONNX` 计算图缩减至 `366` 个规整节点（较 `ctx_ca` 少 `38` 个），更契合 `TensorRT TensorCore` 算子融合；其二，加宽的 `128` 通道分类表征在骨干 `Stage3~5` 经历 `50%~87.5%` 高比例剪枝时能够充当特征缓冲带，有效吸收深层语义压缩带来的扰动（将在 `2.5` 节试验中证实）。

### 1.2　分层保护式物理通道剪枝

与仅在权重矩阵中置零的非结构化稀疏（难以在通用 GPU 推理引擎上兑现加速）或软门控衰减不同，本文在 `src/models/detection/YOLO/prune_yolo11.py` 中实现了**真正缩减 `nn.Conv2d` 与 `nn.BatchNorm2d` 实体张量维度及 `groups` 属性的分层保护式物理通道剪枝（Structured Physical Channel Pruning）**，如图 3(a) 所示。剪枝后模型直接生成更小尺寸的权重文件与计算图，无需自定义稀疏算子即可在 `PyTorch`、`ONNXRuntime` 与 `TensorRT` 上取得真实的显存、体积与延迟收益。

![分层保护式物理通道剪枝与前景光晕掩膜 P2 知识蒸馏框架](./figures/fig3_pruning_and_distill.png)

**图 3　分层保护式 `Taylor1` 物理通道剪枝通道分布及耦合同步规则（a）与前景光晕掩膜 `P2` 知识蒸馏框架（b）**  
**Fig. 3　Physical channel counts and coupled trimming rules of layer-wise protected `Taylor1` pruning (a), and spatial-halo masked `P2` knowledge distillation pipeline (b)**

#### 1.2.1　一阶泰勒重要性评估与 8 通道对齐

在已收敛母体模型上，使用 `16` 个真实训练批次（前向传播与反向传播均采用与训练一致的 `CIoU+NWD` 与 `cls=2.0` 检测损失）累计各卷积输出通道的一阶泰勒重要性得分（`Taylor1`），衡量移除第 $c$ 个通道引起损失变化的一阶近似幅值：
$$S_c = \sum_{b=1}^{B_{\mathrm{calib}}} \left| \sum_{i,j,k} w_{c,i,j,k}\cdot \frac{\partial \mathcal{L}_{\mathrm{det}}^{(b)}}{\partial w_{c,i,j,k}} \right| \tag{3}$$
其中 $B_{\mathrm{calib}}=16$。若层内通道裁剪比例为 $r\in[0, 0.95)$，则目标保留通道数按硬件 `TensorCore` 友好的 `8` 通道倍数向上对齐：
$$C_{\mathrm{keep}} = \min\!\left(C_{\mathrm{orig}},\, \max\!\left(C_{\min},\, 8\left\lceil\frac{\max(C_{\min},\, \mathrm{round}(C_{\mathrm{orig}}(1-r)))}{8}\right\rceil\right)\right) \tag{4}$$
其中常规层 $C_{\min}=16$（`SPPF` 内部 `c_` 允许 $C_{\min}/2=8$），从而确保剪枝后模型在 `FP16` 核函数上仍维持内存对齐效率。

#### 1.2.2　保护边界与耦合依赖同步机制

为防止盲目均匀裁剪造成浅层极小目标边缘信息丢失或张量拼接错位，本文设计了严格的保护边界与 4 类模块级耦合实体裁剪规则：

- **零剪枝保护域（`0%`）**：`backbone.stem`、`backbone.stage2`（`160×160` 原始高分辨率边缘来源）、`neck.reduce3`（输出固定 `64 ch`）、`neck.c3k2_p2` 与 `detect.cv3`（完整保留 `ctx_ca` 或 `cv3w128` 分类头）。
- **`C3k2` 与跨层跳跃连接耦合**：对 `stage3/4/5` 与 `c3k2_p4/p3` 输出通道按 `Top-K` 索引裁剪时，同步重排下游下采样卷积输入与 `Neck` `Concat` 分支索引（如 `c3k2_p4.cv1` 同步切片 `[up(x5), p4]`），并对 `C3k2` 内部隐藏通道 `c` 与各 `Bottleneck` 中间通道 `m_mid` 按拼接布局 `(2+n)·c` 实施等索引物理切片。
- **`SPPF` 四路串行池化耦合**：裁剪 `sppf.cv1` 输出至 $c'_{\mathrm{new}}$ 后，将 4 路拼接索引扩展为 $\{k\cdot c'_{\mathrm{orig}} + \mathcal{I}_{\mathrm{keep}}\}_{k=0}^{3}$ 同步裁剪 `sppf.cv2` 输入通道至 $4 c'_{\mathrm{new}}$。
- **`C2PSA` 多头注意力与残差深度卷积耦合**：为维持 `heads=2` 分头整除与注意力缩放一致，内部通道 `c5_inner` 强制对齐为 `8` 的倍数（$c_1 = c_{5,\mathrm{inner}}/2$）。前一半分支 `x1` 及 `attn.qkv` 中的 `Q`、`K` 通道均**按头对称执行 `Top-K` 选取**；`V` 分支与逐通道深度残差卷积 `attn.cv_residual`（`groups=c1`、`1×1`）严格绑定 `keep_x1`，同步原地重构 `in_channels`、`out_channels` 与 `groups`，并动态更新 `attn.dim_head = new_c1` 与 `attn.scale = new_c1^{-0.5}`；此外，`psa.ffn[0]` 的 `2×` 扩展隐藏层按独立 `Taylor1` 得分裁剪并同步至 `psa.ffn[1]` 输入。
- **`Detect.cv2` 高分辨率定位分支裁剪**：针对占全网 `21.6%` 算力的两层 `160×160` `3×3` 卷积（`branch[0]` 与 `branch[1]`），依次按 `cv2_prune` 裁剪其中间通道 `m0`、`m1`，并同步缩减末层 `1×1` 投影卷积 `branch[2]`（`Conv2d(m1 → 64)`）输入维度。

#### 1.2.3　`prune_spec` 可序列化持久化与预设档位

每次物理裁剪完成时，模块将各层精确裁剪后的整数维度字典 `prune_spec` 写入运行配置与检查点元数据。在后续验证（`eval.py`）、分析（`analyze_*.py`）、导出（`export.py`）、微调与蒸馏中，`build_model(cfg, nc)` 只需调用 `apply_prune_spec()` 即可精确重建剪枝后实体网络拓扑并无缝加载权重，彻底消除硬编码结构配置带来的工程隐患。本文预设的剪枝档位与 `cv3w128` 系各层物理通道见表 2，算法流程见算法 1。

**表 2　分层保护式物理通道剪枝预设及实体通道映射（`cv3w128` 系）**  
**Table 2　Preset ratios and exact physical channel dimensions after structured pruning (`cv3w128` lineage)**

| 预设档位 | `s5 / s4 / s3 / cv2` 剪枝率 | `Stage3` | `Stage4` | `Stage5` (`c5_in/ffn`) | `c3k2_p4` | `c3k2_p3` | `cv2 (m0/m1)` | `s2 / p2 / cv3` | 剪后 Params / FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base（未剪） | `0 / 0 / 0 / 0%` | 128 | 256 | 256 | 256 | 128 | 64 | `64 / 64 / 128` | `3.345M / 19.27G` |
| `lite_p45` *(仅 `ctx_ca`)* | `50 / 50 / 0 / 50%` | 128 | 128 | 128 | 128 | 128 | 32 | `64 / 64 / 64` | `1.394M / 12.58G` |
| `compact_p45` | `62.5 / 50 / 25 / 50%` | 96 | 128 | 96 | 128 | 96 | 32 | `64 / 64 / 128` | `1.097M / 11.73G` |
| `ultra_tiny` | `75 / 62.5 / 37.5 / 50%` | 80 | 96 | 64 | 96 | 80 | 32 | `64 / 64 / 128` | `0.777M / 10.60G` |
| `nano_p45` | `87.5 / 75 / 50 / 75%` | 64 | 64 | `32 (32/32)` | 64 | 64 | `16 (16/16)` | `64 / 64 / 128` | `0.523M / 8.82G` |

注：`box_half` 档位（`0/0/0/50%`）仅用于单分支算力定位对照；`lite_p45` 在 `ctx_ca` 母体上测试，其余三档均完整执行双母体或主干系对照。

```text
算法 1：分层保护式 Taylor1 物理通道剪枝（prune_yolo11_model）
输入：已收敛母体模型 M，校准数据 loader，剪枝档位 (r_s5, r_s4, r_s3, r_cv2)，校准批次数 B_calib=16
输出：物理缩容模型 M' 及可序列化拓扑描述 prune_spec
1. 将 M 置为 train 模式，用 B_calib 个真实批次反向累加每层输出通道得分 S_c = Σ |w_c · ∂L_det/∂w_c|
2. 跳过保护域：{stem, stage2, neck.reduce3, neck.c3k2_p2, detect.cv3}
3. 按 top-down 耦合顺序依次执行实体张量切片（均对齐至 8 的倍数）：
   a) 裁剪 stage3.1 -> 同步 stage4.0.in 与 c3k2_p3.cv1[p3 段]
   b) 裁剪 stage4.1 -> 同步 stage5.0.in 与 c3k2_p4.cv1[p4 段]
   c) 裁剪 stage5.{0,1} -> SPPF(cv1 索引扩 4× 同步至 cv2.in) -> C2PSA(分头对称裁 x1/Q/K，绑定 V 与 cv_residual(g=c1)，更新 dim_head/scale，独立裁 FFN 2×)
   d) 裁剪 neck.{reduce5, c3k2_p4, reduce4, c3k2_p3} 并同步拼接与下游 reduce3.in
   e) 裁剪 detect.cv2[0].{0,1} 中间通道 m0, m1，并同步切片 branch[2].in
4. 记录所有层实体通道至 prune_spec["groups"]，返回 (M', prune_spec) 供零样本评估、50 ep 微调与 TRT 导出
```

### 1.3　前景光晕掩膜 P2 知识蒸馏

当剪枝推进至 `ultra_tiny`（`0.777M`）与极限压缩的 `nano_p45`（`0.523M`，`Stage5` 仅剩 `32` 通道、`Detect.cv2` 仅剩 `16` 通道）时，被大幅削弱的定位分支与深层语义易引起亚像素边界偏移与背景误检抬升。为此，本文在 `src/models/detection/YOLO/distill.py` 中设计了面向极小目标的三合一前景光晕掩膜蒸馏损失 `DetectionDistillLoss`（图 3(b)），并选用剪枝微调后精度最高且拓扑完全同源的 `cv3w128_compact_p45`（`1.097M`，冻结参数并置于 `eval()` 模式）作为教师模型。由于师生双方受保护的 `P2`（`64×160×160`）与 `cv3`（`128 ch`）维度严格一致，特征蒸馏无需额外 `1×1` 通道投影即可实现**零损同构对齐**。

#### 1.3.1　空间光晕掩膜构造与 `softmax` 外加权 CWD 特征蒸馏

在 `160×160` 的 `P2` 特征图上，极小无人机目标所占前景像素不足整幅图像面积的 `1%`；若直接对全图施加无差别特征模仿，超过 `99%` 的背景像素梯度将彻底淹没微弱目标特征。为此，本文首先基于真值框构建锚点级前景掩膜 $\mathbf{M}_{\mathrm{fg}}\in\{0,1\}^{B\times HW}$（框边界外扩 `0.5·stride`，并对未落入任何锚点的极端子步长目标引入最近锚点兜底），再通过 `3×3` 最大池化生成覆盖目标边缘上下文的光晕掩膜：
$$\mathbf{H} = \mathrm{MaxPool}_{3\times 3}(\mathbf{M}_{\mathrm{fg}}), \qquad W_{b,i} = w_{\mathrm{bg}} + (w_{\mathrm{fg}} - w_{\mathrm{bg}}) H_{b,i} \tag{5}$$
其中 $w_{\mathrm{fg}}=4.0$、$w_{\mathrm{bg}}=0.5$。进一步对每幅图像执行空间均值归一化并截断上界以稳定极小目标梯度尺度：
$$\tilde{W}_{b,i} = \min\!\left(8.0,\; \frac{W_{b,i}}{\max\!\left(10^{-6},\, \frac{1}{HW}\sum_{j=1}^{HW} W_{b,j}\right)}\right) \tag{6}$$

在逐通道知识蒸馏（Channel-wise Knowledge Distillation, CWD）[7] 中，一个极易忽略却影响深远的实现细节是**空间掩膜相对 `softmax` 的施用位置**。早期初版实现（记为 `V1`）将权重乘入 `softmax` 内部的特征输入（`softmax(W·F/T)`），直接扭曲了通道内空间概率分布的尖锐度，同时缺乏均幅归一化导致 `kd_feat` 暴涨至 `1.33~1.37` 并压垮检测主损失，引发严重负蒸馏（见 `2.6` 节）。在修正版 `V2` 中，本文将 $\tilde{W}_{b,i}$ **严格移至 `softmax` 与 `log_softmax` 之外**，仅作为空间 KL 散度的逐像素加权系数：
$$p^{(T)}_{b,c,i} = \frac{\exp(F^{(T)}_{b,c,i}/T_f)}{\sum_j \exp(F^{(T)}_{b,c,j}/T_f)}, \qquad \mathcal{L}_{\mathrm{feat}} = \frac{T_f^2}{B\cdot C}\sum_{b=1}^{B}\sum_{c=1}^{C}\sum_{i=1}^{HW} \tilde{W}_{b,i}\, p^{(T)}_{b,c,i}\left(\log\max(p^{(T)}_{b,c,i}, 10^{-8}) - \log p^{(S)}_{b,c,i}\right) \tag{7}$$
其中温度系数 $T_f=2.0$，权重 $\lambda_{\mathrm{feat}}=0.25$。若师生通道数不同（通用兼容分支），则先经可训练 `1×1` 线性卷积将学生特征对齐至教师通道；本文同源师生均满足 $C_S=C_T=64$，直接跳过投影层。

#### 1.3.2　置信度加权 DFL 边界分布蒸馏与双域分类蒸馏

1. **置信度加权 `DFL` 边界分布蒸馏（$\mathcal{L}_{\mathrm{dfl}}$）**：在前景掩膜 $\mathbf{M}_{\mathrm{fg}}$ 命中的 $N_{\mathrm{fg}}$ 个正样本锚点上，提取师生 4 条边（左/上/右/下）的 `reg_max=16` 离散分布 logits $\mathbf{z}^{(S)},\mathbf{z}^{(T)}\in\mathbb{R}^{N_{\mathrm{fg}}\times 4\times 16}$，引入教师最高分类置信度 $p_{\mathrm{conf},a}^{(T)}$ 构造加权因子 $w_a = 1 + 2 p_{\mathrm{conf},a}^{(T)}$，使模型重点学习高确定性教师框的亚像素边界概率形状：
   $$\mathcal{L}_{\mathrm{dfl}} = T_d^2 \cdot \frac{\sum_{a\in\mathbf{M}_{\mathrm{fg}}} w_a \sum_{e=1}^{4} \mathrm{KL}\!\left(\mathrm{softmax}(\mathbf{z}^{(T)}_{a,e}/T_d)\,\|\,\mathrm{softmax}(\mathbf{z}^{(S)}_{a,e}/T_d)\right)}{4\cdot \max\!\left(10^{-6},\, \sum_{a\in\mathbf{M}_{\mathrm{fg}}} w_a\right)} \tag{8}$$
   其中 $T_d=2.0$、$\lambda_{\mathrm{dfl}}=0.50$。
2. **前景 + 难负背景双域分类蒸馏（$\mathcal{L}_{\mathrm{cls}}$）**：在全部 `25 600` 个 `P2` 锚点上同时约束弱目标响应抬升与复杂背景假阳性抑制。将非前景锚点按师生最大概率 $\max(p^{(S)}_a, p^{(T)}_a) \ge 0.05$ 划分为难负背景（权重 $2.0$）与易负背景（权重 $0.05$），前景锚点权重设为 $4.0$，采用温度平滑的二元交叉熵：
   $$\mathcal{L}_{\mathrm{cls}} = T_c^2 \cdot \frac{\sum_{a} \omega_a \cdot \mathrm{BCEWithLogits}\!\left(s^{(S)}_a / T_c,\; \sigma(s^{(T)}_a / T_c)\right)}{\max\!\left(1.0,\, \sum_{a} \omega_a\right)} \tag{9}$$
   其中 $T_c=2.0$、$\lambda_{\mathrm{cls}}=0.25$。

蒸馏阶段总训练目标函数为：
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{det}} + 0.25\,\mathcal{L}_{\mathrm{feat}} + 0.50\,\mathcal{L}_{\mathrm{dfl}} + 0.25\,\mathcal{L}_{\mathrm{cls}} \tag{10}$$
其中 $\mathcal{L}_{\mathrm{det}}$ 为与主干训练完全一致的检测损失（详见 `2.2` 节）。

---

## 2　试验结果与分析

### 2.1　数据集与预处理

试验采用公开弱小无人机航拍检测数据集 `Det_Fly` [4]，单类别标注（`nc=1`，类别名 `drone`），涵盖晴空、云层、日落山谷、密林冠层、城市建筑及傍晚/夜间灯点等多种复杂背景。遵循标准划分：`train` 集 `7 000` 张、`val` 集 `1 500` 张、`test` 集 `1 501` 张。图像原始分辨率为 4K（`3 840×2 160`，宽高比 `16∶9`），预处理阶段采用等比例灰边填充（`Letterbox`）缩放至 `640×640`（有效图像区域为 `640×360`，上下填充灰边）。在 `640×360` 实际有效像素坐标系下统计测试集全部 `1 501` 个真值框的尺度分布：
- 按等效边长 $\sqrt{wh}$ 口径：`<16 px` 极小目标高达 **`1 180` 个（`78.6%`）**，`<32 px` 小目标达 **`1 428` 个（`95.1%`）**，中位数仅 **`10.13 px`**；
- 按最大边长 $\max(w, h)$ 口径：`<16 px` 目标为 **`855` 个（`57.0%`）**，`<32 px` 目标达 **`1 338` 个（`89.1%`）**，中位数为 **`14.50 px`**。

上述统计证实，`Det_Fly` 属于典型的极小目标主导场景，这也是高步长特征层（`P4/P5`）难以产生有效检测响应的物理根源。

### 2.2　试验环境、训练参数与损失配置

全部训练、评估与端到端导出对齐基准均在配备单张 **`NVIDIA GeForce RTX 4090`** GPU 的 Linux 服务器上执行。训练阶段采用 `PyTorch` `FP32`（`amp=False`）以杜绝极小目标梯度下溢；部署导出阶段采用 `ONNX opset=17` 与 **`TensorRT 10.7.0.post1`** 构建 `FP32/FP16` 引擎。

**优化与增强配置：** 采用 `SGD` 优化器（动量 `0.937`、权重衰减 `0.0005`），批量大小 `batch_size=16`，线性学习率退火（`lr_final_factor=0.01`），指数滑动平均 `EMA`（衰减 `0.9999`，`tau=2 000`），水平翻转概率 `0.5`，`Mosaic=1.0` 并在最后 `10` 个 epoch 关闭（`close_mosaic=10`），不启用 `HSV` 扰动与运动模糊（消融原因见 `2.4` 节）。探索筛选阶段采用 `--fast` 模式（随机抽取 `20%` 训练集、保留 `100%` 验证与测试集）；Part I 正式对比采用 `100%` 全量训练集、`100 epochs`、初始学习率 `0.01`、`warmup=3.0 ep`；Part II 剪枝微调与知识蒸馏均采用 `100%` 全量训练集、`50 epochs`、初始学习率 `0.002`、`warmup=1.0 ep`。

**损失函数配置（`CIoU+NWD` 混合度量与单类分类增益校准）：** 鉴于极小无人机框对像素偏移高度敏感以及单类任务下分类梯度偏弱的问题，基准检测损失 $\mathcal{L}_{\mathrm{det}}$ 除沿用标准 `DFL`（权重 `1.5`，`reg_max=16`）与 `box=7.5` 外，引入以下两项训练配置（作为实验超参设置，消融依据见 `2.4` 节表 5 与图 4）：
1. **`CIoU+NWD` 混合边界度量**：引入归一化高斯 Wasserstein 距离（Normalized Wasserstein Distance, NWD）[5] 衡量两个边界框对应的二维高斯分布相似性：$\mathrm{NWD}(\mathcal{N}_p,\mathcal{N}_g)=\exp(-\sqrt{W_2^2(\mathcal{N}_p,\mathcal{N}_g)}/C)$，设定常数 $C=12.0$、混合权重 $w_{\mathrm{nwd}}=0.5$。该混合度量 $m = (1-w_{\mathrm{nwd}})\cdot\mathrm{CIoU} + w_{\mathrm{nwd}}\cdot\mathrm{NWD}$ 同时对称作用于任务对齐正样本分配器 `TAL`（`tal_topk=10`、`α=0.5`、`β=6.0`，且对小于步长的真值框在候选筛选时按 `stride` 下界展开）以及边界框回归损失 `loss_box = 1 - m`，有效缓解亚像素偏差导致 `IoU` 骤降为 `0` 的问题。
2. **单类分类增益校准**：代码库中 `YOLOv8/YOLO11` 分类损失遵循 `g_eff = cls × (nc / 80)` 缩放规则。在 `nc=1` 单类任务下，若沿用默认 `cls=0.5`，实际有效分类系数仅 $g_{\mathrm{eff}}=0.00625$。依据 `--fast` 敏感度扫描结果，正式试验将分类权重设为 `cls=2.0`（对应 $g_{\mathrm{eff}}=0.025$），仍采用标准 `BCE` 分类损失（因 `VFL` 在本任务严重诱发假阳性爆炸而被弃用）。

### 2.3　评价指标与漏检归因口径

精度与尺度指标在全量 `test` 集（`1 501` 幅图）上按 `conf_thres=0.001`、`iou_thres=0.6`、`max_det=300` 评测：`Precision (P)`、`Recall (R)`、`mAP@0.5`、`mAP@0.5:0.95` 以及 `<16 px` 极小目标召回率（按 `conf=0.25, IoU=0.5` 匹配，同时报告 `TP/FP/FN`）。效率与部署指标在 `640×640, batch=1` 下测得：参数量（`Params`）、浮点运算量（`FLOPs`）、`ONNX/TRT` 引擎文件体积（`MB`）、端到端单图延迟（`pipe_ms`）与吞吐量（$\mathrm{FPS}=1000/\mathrm{pipe\_ms}$），以及 `TRT FP16` 相对 `PyTorch FP32` 的精度漂移 `ΔmAP@0.5`、16 张实测样本输出向量最小余弦相似度 `min_cos_sim` 与平均匹配框 `mean_IoU`。

为精准定位漏检根因，建立互斥五类漏检归因工具 `fn_analysis`（固定工作点 `conf=0.25, IoU=0.5`）：`cls_low`（低置信候选存在且 `IoU≥0.5`，即框准但分数不足）、`no_response`（全局候选最大 `IoU<0.1`，完全失检）、`weak_both`（`0.1≤IoU<0.5` 且低置信）、`box_offset`（高置信但 `0.1≤IoU<0.5`，定位偏移）及 `nms_conflict`（原始高置信命中但被 `NMS` 或一对一匹配抑制）。

### 2.4　基线检测头归因与 Part I 模型消融试验

#### 2.4.1　官方基线检测头贡献归因

如表 3 所示，在全量训练的 `YOLO11_official`（`seed=42`）上开展逐检测头预测归因，全部 `1 219` 个真正例（`TP`）与 `56` 个误检（`FP`）**100% 源自 `P3`（`80×80`）头**，`P4` 与 `P5` 的 `TP` 与 `FP` 均严格为 `0`。这一实测证据直接证伪了通用三尺度头在本任务上的必要性，为 `P2-Lite5` 单头重构提供了定量支撑。

**表 3　`YOLO11_official`（`seed=42`）在 `Det_Fly` 测试集上的逐检测头贡献归因**  
**Table 3　Per-head detection attribution of `YOLO11_official` (`seed=42`) on the `Det_Fly` test set**

| 检测尺度 | 特征图分辨率 | 步长 | 锚点数 | 命中 `TP`（占比） | 误检 `FP`（占比） | 有效贡献判定 |
|---|---|---:|---:|---:|---:|---|
| `P3` | `80×80` | 8 | 6 400 | **1 219 (100.0%)** | **56 (100.0%)** | 唯一有效头 |
| `P4` | `40×40` | 16 | 1 600 | 0 (0.0%) | 0 (0.0%) | 完全冗余 |
| `P5` | `20×20` | 32 | 400 | 0 (0.0%) | 0 (0.0%) | 完全冗余 |

#### 2.4.2　架构演进与算子替换筛选（`--fast`）

表 4 汇总了在 `20%` 训练集（`seed 42~44`）下的架构快速筛选结果。首先将早期未对齐版 `YOLO11`（`C2PSA n=2`，`13.408M`）对齐官方定义（`n=1` + `dw_cls`），参数降至 `11.715M` 且 `test mAP@0.5` 由 `71.53%` 大幅升至 `78.64%`。此后，在 `P3` 头基础上尝试 `P2→P3` `SPD-Conv` 融合、裁减 `P4/P5` 头以及将 `Neck` 替换为 `PConv` 或 `RepConv` 时，尽管延迟与参数下降明显，`<16 px` 召回率均被锁定在 **`67.9%~68.8%`** 平台期，表明 `stride=8` 的几何分辨率才是极小目标的硬瓶颈。唯有如 `p2_lite5` 将检测头直接前移至 `P2`（`160×160`）并实施 `Lite5` 通道减半，才以仅 **`3.327M`** 参数打破瓶颈：`<16 px` 召回率跃升 `+4.21` 个百分点至 **`72.54%`**，`mAP@0.5:0.95` 跃升 `+4.44` 个百分点至 **`51.46%`**。

**表 4　架构重构与算子替换快速筛选试验（`--fast`，`20%` 训练集，三种子均值）**  
**Table 4　Architecture reconstruction and operator screening under `--fast` (`20%` training set, 3-seed mean)**

| 阶段模型 | 关键结构改动 | Params / FLOPs | RTX 4090 (ms) | `val` m50 / 50-95 (%) | `test` m50 / 50-95 (%) | `<16 px` 召回率 (%) |
|---|---|---:|---:|---:|---:|---:|
| `YOLO11` *(对齐前)* | `C2PSA n=2`，标准 `cv3` | `13.408M / 28.47G` | `9.75±0.05` | `71.31 / 38.83` | `71.53±1.52 / 39.46±0.58` | — |
| `YOLO11_official` | `C2PSA n=1` + `dw_cls` | `11.715M / 22.94G` | `9.64±0.10` | `78.98 / 46.95` | `78.64±0.66 / 47.02±0.79` | `68.33±0.52` |
| `p34_p2` | 裁 `P5` 头，`P2→P3` 融合 | `9.017M / 22.65G` | `8.33±0.07` | `78.74 / 46.32` | `79.09±0.90 / 47.08±0.59` | `68.81` *(s42)* |
| `p3_p2` | 仅留 `P3` + `P2→P3 SPD` | `8.166M / 19.84G` | `6.88±0.05` | `79.59 / 47.63` | `79.49±0.13 / 47.22±0.45` | `67.94±0.62` |
| `p3_p2_lite5` | + `Lite-Stage5 (0.5, c3k=F)` | `3.505M / 16.05G` | `6.19±0.01` | `80.03 / 47.30` | `79.33±0.41 / 47.48±0.30` | `68.22±0.69` |
| `p3_p2_pconv` | `Neck` 换 `FasterNet PConv` | `5.843M / 14.91G` | `7.29±0.06` | `77.95 / 45.36` | `77.35±0.81 / 45.60±0.20` | — |
| `p3_p2_repconv` | `Neck` 换重参数化 `RepConv` | `6.606M / 16.53G` | **`5.89±0.06`** | `78.23 / 45.79` | `78.07±0.30 / 46.39±0.27` | — |
| **`p2_lite5`** *(s42)* | **单 `P2 (160×160)` + `Lite5`** | **`3.327M` / `18.39G`** | `6.59` | **`81.32 / 51.13`** | **`81.17 / 51.46`** | **`72.54`** |

#### 2.4.3　损失配置消融与 `cls_gain` 超参敏感度

表 5 与图 4 展示了在 `p2_lite5`（`--fast, seed=42`）上的增强策略、损失项及 `cls_gain` 5 点敏感度扫描结果。

**表 5　增强策略、损失项消融与 `cls_gain` 敏感度分析（`p2_lite5`, `--fast, seed=42`）**  
**Table 5　Augmentation, loss ablation, and `cls_gain` sensitivity analysis (`p2_lite5`, `--fast, seed=42`)**

| 实验组 | 相对基线改动 | `val` m50 / 50-95 (%) | `test` m50 / 50-95 (%) | `P@0.25` (%) | `<16 px` (%) | `TP / FP / FN` | `cls_low / box_offset` |
|---|---|---:|---:|---:|---:|---:|---:|
| `p2_lite5` *(基线)* | `cls=0.5`, BCE, CIoU, Mosaic=1.0 | `81.32 / 51.13` | `81.17 / 51.46` | `92.50` | `72.54` | `1134 / 92 / —` | — |
| `m0` / `m50` | Mosaic `1.0 → 0.0 / 0.5` | `78.02 / 79.02` | `78.79 / 78.59` | `88.82 / 91.42` | `67.20 / 70.17` | `1072/135` · `1108/104` | `284/5` · `251/9` |
| `nwd` (`cls=0.5`) | 仅加 `NWD (w=0.5, C=12.0)` | `84.38 / 52.74` | `84.36 / 52.21` | `93.22` | `76.95` | `1196 / 87 / 305` | `198 / 13` |
| `clsgain` | 仅调 `cls=2.0 (BCE)` | `87.43 / 55.25` | `86.53 / 54.66` | `94.90` | `79.83` | `1247 / 67 / 254` | `150 / 10` |
| `clsplus / nwd_vfl / allin` | 改用 `VFL` 变体 | `76.77~80.73` | `78.36~80.79` | `43.5~48.6` | `79.8~83.6` | `FP=1 367~1 619` | 误检崩溃弃用 |
| `nwd + cls=1.0` | `cls_gain=1.0` | `85.26 / 53.30` | `84.96 / 53.06` | `93.01` | `78.22` | `1211 / 91 / 290` | `186 / 10` |
| **`clsgain_nwd` (`cls=2.0`)** | **`cls=2.0 + NWD`** *(甜点)* | `89.24 / 55.98` | `88.35 / 55.72` | **`94.73`** | `82.54` | `1277 /` **`71`** `/ 224` | `137 /` **`9`** |
| `nwd + cls=3.0` | `cls_gain=3.0` | `90.12 / 56.27` | `89.05 / 55.24` | `94.14` | `84.32` | `1302 / 81 / 199` | `114 / 12` |
| `nwd + cls=4.0` | `cls_gain=4.0` | **`91.24 / 57.15`** | **`90.41 / 56.09`** | `93.20` | **`86.53`** | `1329 / 97 / 172` | `83 / 18` |
| `cv3w128` *(无损失改进)* | 仅 `cls_min_ch=128` | `81.47 / 51.45` | `82.75 / 52.32` | `93.92` | `73.56` | `1159 / 75 / 342` | `232 / 3` |
| `clsgain_nwd_cv3w128` | + `cls_min_ch=128` *(fast 未收敛)* | `88.27 / 54.19` | `87.67 / 54.31` | `93.01` | `82.80` | `1278 / 96 / 223` | `127 / 18` |

![cls_gain 超参敏感度与误检定位权衡曲线](./figures/fig4_cls_sensitivity_curve.png)

**图 4　基于 `p2_lite5+NWD` 的 `cls_gain` 五档敏感度与误检/定位偏移权衡曲线（`--fast, seed=42`）**  
**Fig. 4　Five-point sensitivity curve of `cls_gain` and FP / `box_offset` trade-off (`p2_lite5+NWD`, `--fast, seed=42`)**

由表 5 与图 4 可知：1）关闭或减半 `Mosaic` 明显削弱小目标尺度多样性，`test mAP@0.5` 下跌 `2.38~2.58` 个百分点；2）三组 `VFL` 变体因过度压低易负背景权重引发误检暴增（`FP` 高达 `1 367~1 619`）；3）在 `cls_gain` 五档扫描中，`1.0→2.0` 出现最大单步跃迁（`mAP@0.5` 提升 `+3.39` 个百分点），且 **`cls=2.0` 同时取得最低误检数（`71`）、最高 `P@0.25`（`94.73%`）与最少框偏移漏检（`9`）**；继续增至 `3.0/4.0` 虽在 `20%` 快训上进一步拉高召回，但 `FP` 反弹至 `81→97`、`box_offset` 翻倍至 `18`（分类梯度开始挤占定位回归）。受算力预算约束，`cls=2.0` 甜点值在 `20%` 快训上确定后直接固定用于全部全量试验，未在全量集上重扫全部 5 档（详见 `2.8` 节局限讨论）。

#### 2.4.4　分类头增强、注意力与 `box_mode` 快速筛选（`--fast`）

在 `clsgain_nwd` 上系统对比多种局部增强、任务交互、空间注意力及定位分支替换算子（表 6）。结果显示：1）`HSV+MotionBlur` 直接涂抹 `<16 px` 弱边缘，导致 `mAP@0.5` 下滑 `-2.87` 个百分点；2）早期未分离梯度的框→分类交互（`ti`）、前置局部对比度增强（`lce`）以及常规无方向性空间注意力（`SAM`/`SimAM`）均无法优于基线；3）唯有 **`MSContextDW + CoordAtt`（`ctx_ca`）** 将局部多尺度各向异性感受野与行列全局上下文结合，在 `--fast` 即拿到最高 `<16 px` 召回（`83.39%`）与最少漏检（`214`）。此外，`Detect/cv2` 算子替换试验（路线 A）表明，将 `cv2` 替换为深度可分离 `[DW3×3+PW1×1]×2`（`boxdw`，`cv2` 算力直减 `82.7%`）在从头冷启时即优于同规模 `ctx_ca`，而通道直接减半（`boxhalf`/`boxdwhalf`）则更适合先收敛后剪枝微调。

**表 6　分类头结构、注意力及 `Detect.cv2` 轻量化快速筛选（`--fast, seed=42`）**  
**Table 6　Fast ablation of classification-head modules, attention mechanisms, and `Detect.cv2` replacements (`--fast, seed=42`)**

| 变体（基于 `clsgain_nwd`） | 核心设计 | Params / FLOPs | `val` m50 / 50-95 (%) | `test` m50 / 50-95 (%) | `P@0.25` (%) | `<16 px` (%) | `TP / FP / FN` |
|---|---|---:|---:|---:|---:|---:|---:|
| `clsgain_nwd` *(基线)* | `DW3×3 + PW1×1` | `3.327M / 18.39G` | `89.24 / 55.98` | `88.35 / 55.72` | `94.73` | `82.54` | `1277 / 71 / 224` |
| `aug` | `HSV + MotionBlur` | `3.327M / 18.39G` | `85.15 / 51.35` | `85.48 / 51.51` | `91.78` | `79.41` | `1239 / 111 / 262` |
| `lce / ti / lce_ti / pro` | V1 前置 `LCE` / 未 detach `TI` | `3.337~3.348M` | `85.59~88.14` | `85.11~87.12` | `91.7~95.8` | `80.5~81.1` | `1250~1261 / 55~114` |
| `lce_v2 / ti_v2` | 后置对比 / 分离梯度交互 | `3.328~3.332M` | `87.75~88.19` | `87.46~87.92` | `91.4~93.7` | `82.0~82.1` | `1268~1270 / 86~119` |
| `sam / sg / sg_ctx` | 空间门控 / `SAM` 空间注意力 | `3.327~3.334M` | `87.25~88.22` | `86.70~87.46` | `91.6~93.8` | `80.9~82.5` | `1248~1277 / 82~117` |
| `ctx` | 仅 `MSContextDW` | `3.329M / 18.46G` | `88.24 / 54.90` | **`88.52`** `/ 54.86` | `93.17` | `82.54` | `1283 / 94 / 218` |
| `ca` | 仅 `CoordAtt` | `3.329M / 18.40G` | `88.50 / 54.90` | `88.41 / 54.70` | **`96.07`** | `82.03` | `1271 /` **`52`** `/ 230` |
| `ctx_simam` | `MSContextDW + SimAM` | `3.329M / 18.47G` | `88.18 / 54.80` | `87.30 / 54.75` | `94.39` | `81.10` | `1261 / 75 / 240` |
| **`ctx_ca`** | **`MSContextDW + CoordAtt`** | `3.331M / 18.47G` | `88.83 / 54.80` | `88.08 / 54.04` | `95.26` | **`83.39`** | **`1287 / 64 / 214`** |
| `ctx_ca + boxdw` | `cv2` 换 `[DW3+PW1]×2` | `3.266M / 15.17G` | — | `88.22 / —` | — | **`83.47`** | — |
| `ctx_ca + boxhalf` / `dwhalf` | `cv2` 通道减半冷启 | `3.282M / 3.259M` | — | `87.05 / 87.30` | — | — | — |

#### 2.4.5　Part I 全量训练集（100%）三种子对比

表 7 与图 5 呈现了 Part I 核心模型在 `100%` 训练集、`100 epochs` 下的最终对比结果（核心对照均报告 `seed 42~44` 均值 ± 标准差）。

**表 7　Part I 核心模型在 `Det_Fly` 全量训练（`100 epochs`）下的测试集最终对比**  
**Table 7　Full-data (`100%` train, `100 epochs`) test comparison of Part I models on `Det_Fly`**

| 模型组 | Seed | Params / FLOPs | Eager (ms) | `val` m50 / 50-95 (%) | `test` m50 (%) | `test` m50-95 (%) | `test` `P / R` (%) | `<16 px` (%) | `TP / FP / FN` (`cls_low / no`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOLO11_official` | 42 | `11.715M / 22.94G` | `9.84` | `88.08 / 54.71` | `87.43` | `54.27` | `92.69 / 82.74` | `77.29` | `1219 / 56 / 282` (`138 / 72`) |
| `p2_lite5` | 42~44 | `3.327M / 18.39G` | `6.56±0.07` | `90.38±0.41 / 59.41±0.80` | `89.99±0.75` | `59.19±0.43` | `95.50±0.56 / 84.23±0.52` | `79.18±0.66` | `1232.3 / 27.7 / —` *(s42: 260, `167/66`)* |
| `clsgain_nwd` | 42~44 | `3.327M / 18.39G` | `6.64±0.01` | `93.59±0.10 / 59.84±0.43` | `92.93±0.36` | `59.78±0.42` | `96.26±0.51 / 88.47±0.41` | `87.29±0.69` | `1341.3 / 47.0 / 159.7` (`93.0 / 36.0`) |
| `clsgain_nwd_ctx` | 42 | `3.329M / 18.46G` | `6.98` | `93.55 / 59.52` | `93.10` | `59.53` | `97.01 / 88.67` | `87.29` | `1342 / 42 / 159` (`84 / 38`) |
| **`ctx_ca` (3-seed)** | 42~44 | **`3.331M / 18.47G`** | `7.29±0.10` | `93.71±0.32 / 59.40±0.34` | **`93.93±0.05`** | `59.78±0.25` | **`96.99±0.68 / 90.01±0.35`** | **`88.81±0.31`** | **`1360.3 / 37.3 / 140.7`** (`86.3 / 27.3`) |
| `cv3w128` (s42) | 42 | `3.345M / 19.27G` | `6.73` | **`94.20`** `/ 59.82` | **`94.20`** | `59.80` | `96.30 / 90.07` | `88.31` | `1353 / 41 / 148` (`94 / 22`) |
| **`cv3w128` (3-seed)** | 42~44 | `3.345M / 19.27G` | **`6.70±0.04`** | `93.71±0.64 / 59.76±0.29` | `93.72±0.49` | **`59.80±0.12`** | `96.22±0.24 / 89.90±0.25` | `88.70±0.54` | `1358.0 / 43.0 / 143.0` (`84.3 / 27.7`) |
| `cv3w128_ctx_ca` | 42 | `3.354M / 19.42G` | `7.28` | `93.99 / 58.63` | `93.35` | `58.69` | `97.11 / 89.41` | **`89.92`** | **`1371`** `/ 54 /` **`130`** (`72 / 22`) |

![Part I 全量训练演进与测试集漏检归因拆解](./figures/fig3_ablation_evolution.png)

**图 5　Part I 全量训练集演进（a）与测试集五类漏检归因拆解（b）**  
**Fig. 5　Full-data performance evolution (a) and five-category FN cause breakdown (b) in Part I**

全量结果表明：
1. **阶梯式显著增益**：相对于 `YOLO11_official`，`p2_lite5` 以 `28.4%` 参数将 `mAP@0.5` 拉升 `+2.56` 个百分点、`mAP@0.5:0.95` 拉升 `+4.92` 个百分点且 `FP` 腰斩（`56→27.7`）；随后 `cls=2.0+NWD` 针对 `p2_lite5 (s42)` 占比 `64.2%` 的 `cls_low` 痛点（`167/260`）精准发力，将 `cls_low` 压至 `93.0`，带动 `<16 px` 召回暴涨 `+8.11` 个百分点至 `87.29%`；最终 **`ctx_ca`** 将 `mAP@0.5` 推至 **`93.93±0.05%`**（方差仅 `cv3w128` 的十分之一）、漏检减半（`282→140.7`）。
2. **`--fast` 筛选局限的实证教训**：大容量宽头 `cv3w128` 在 `20%` 快训中看似落后于 `clsgain_nwd`（`87.67%` vs `88.35%`，`FP=96`），但在 `100%` 全量充分收敛后彻底反转，`seed=42` 取得 Part I 最高单次 `mAP@0.5=94.20%` 且 `FP` 回落至 `41`，三种子 `Eager` 耗时比 `ctx_ca` 快 `0.59 ms`。这表明对于加宽分类头等高容量结构改进，必须经过全量训练复核。
3. **容量过饱和现象**：将 `128ch` 与 `ctx_ca` 直接叠加（`cv3w128_ctx_ca`）虽将 `<16 px` 召回与漏检下限推至全场极值（`89.92%`、`FN=130`），但过大的头容量诱发 `FP` 由 `31` 反弹至 `54`、定位 `mAP@0.5:0.95` 降至 `58.69%`，验证 `cv3w128` 与 `64ch ctx_ca` 分别对应两条最优帕累托支路。

### 2.5　分层保护式物理通道剪枝试验

以 Part I 两大母体 `ctx_ca`（`3.331M`）与 `cv3w128`（`3.345M`）为起点，按 `1.2` 节策略执行 `Taylor1` 物理通道剪枝及 `50 epochs` 全量联合微调（`seed=42`），结果见表 8，各层裁剪前后实体参数与 FLOPs 明细见表 9。

**表 8　双母体分层保护式 `Taylor1` 物理剪枝零样本与微调对照（`100%` 全量，`50 epochs, seed=42`）**  
**Table 8　Zero-shot vs. 50-epoch fine-tuned performance of dual-backbone physical channel pruning (`seed=42`)**

| 母体 | 剪枝预设 | 剪后 Params / FLOPs (相对母体) | 零样本 `test` m50 / 50-95 (%) | 微调 `val` m50 / 50-95 (%) | 微调 `test` m50 / 50-95 (%) | `<16 px` (%) | `TP / FP / FN` (`cls/no/box`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ctx_ca` | `lite_p45` | `1.394M (-58.2%) / 12.58G` | `63.92 / 28.25` | `93.73 / 59.56` | `94.08 / 59.18` | **`92.63`** | **`1403`** `/ 84 /` **`98`** (`50/18/12`) |
| `ctx_ca` | `compact_p45` | `1.083M (-67.5%) / 10.93G` | `64.79 / 28.51` | `94.09 / 59.88` | `93.68 / 59.46` | `90.59` | `1378 / 71 / 123` (`68/21/10`) |
| `ctx_ca` | `ultra_tiny` | `0.763M (-77.1%) / 9.81G` | `64.40 / 28.42` | `93.78 / 59.56` | `94.52 / 59.34` | `91.95` | `1396 / 70 / 105` (`56/18/9`) |
| **`cv3w128`** | **`compact_p45`** | `1.097M (-67.2%) / 11.73G` | `40.44 / 16.87` | `94.10 / 60.24` | **`94.92 / 60.68`** | `91.36` | `1391 /` **`60`** `/ 110` (`63/21/6`) |
| **`cv3w128`** | **`ultra_tiny`** | `0.777M (-76.8%) / 10.60G` | `40.00 / 16.52` | **`94.72 / 60.72`** | `94.73 / 60.58` | `91.27` | `1393 / 69 / 108` (`58/20/11`) |
| `cv3w128` | `nano_p45` *(FT)* | `0.523M (-84.4%) / 8.82G` | — | `94.58 / 60.03` | `94.62 / 59.95` | `91.19` | `1388 / 64 / 113` (`58/20/12`) |

**表 9　`cv3w128` 系关键模块实体物理裁剪前后参数量与计算量变化（来自 `prune_report.json`）**  
**Table 9　Exact per-module parameter and FLOPs reduction before and after physical pruning (`cv3w128` lineage)**

| 模块 | Base (`3.345M`) 参数 / FLOPs | `compact_p45` (`1.097M`) | `ultra_tiny` (`0.777M`) | `nano_p45` (`0.523M`) | 保护状态 |
|---|---:|---:|---:|---:|---|
| `backbone.stage2` | `47 616 / 2.413G` | `47 616 / 2.413G` | `47 616 / 2.413G` | `47 616 / 2.413G` | 零剪 |
| `backbone.stage3` | `189 440 / 2.412G` | `142 144 / 1.809G` | `123 104 / 1.567G` | `107 136 / 1.363G` | 轻剪 |
| `backbone.stage4` | `755 712 / 2.412G` | `353 536 / 1.127G` | `265 280 / 0.846G` | `189 312 / 0.603G` | 重剪 |
| `backbone.stage5` | `1 447 296 / 1.216G` | `232 464 / 0.208G` | `109 920 / 0.103G` | `32 432 / 0.033G` | 重剪（`-97.8%` 参数） |
| `neck.c3k2_p4` | `525 824 / 1.678G` | `131 840 / 0.419G` | `74 304 / 0.236G` | `33 152 / 0.105G` | 重剪 |
| `neck.c3k2_p3` | `131 840 / 1.678G` | `71 232 / 0.904G` | `49 120 / 0.623G` | `31 104 / 0.393G` | 轻剪 |
| `neck.c3k2_p2` | `33 152 / 1.678G` | `33 152 / 1.678G` | `33 152 / 1.678G` | `33 152 / 1.678G` | 零剪 |
| `detect.cv2` | `78 144 / 3.985G` | `29 888 / 1.520G` | `29 888 / 1.520G` | `12 672 / 0.642G` | 减负（`-83.9%` FLOPs） |
| `detect.cv3` | `27 329 / 1.353G` | `27 329 / 1.353G` | `27 329 / 1.353G` | `27 329 / 1.353G` | 零剪 |
| **全网保持率** | `100% / 100%` | **`32.81% / 60.87%`** | **`23.23% / 55.03%`** | **`15.65% / 45.81%`** | — |

本组试验揭示了两个重要规律：
1. **剪枝母体反转规律（零样本精度不可预测微调上限）**：刚剪枝完未经微调时，`ctx_ca` 系仍保留 `63.9%~64.8%` 的 `mAP@0.5`，远高于 `cv3w128` 系的 `40.0%~40.4%`；然而经过 `50 ep` 联合微调后，局面发生彻底反转——`cv3w128` 凭借宽 `128 ch` 分类头缓冲容量与无敏感方向注意力的规整结构全面反超同档 `ctx_ca` 剪枝版，`mAP@0.5:0.95` 净高 **`+1.22~+1.24`** 个百分点（`60.68%` vs `59.46%`、`60.58%` vs `59.34%`），且 `FP` 始终更少（`60~69` vs `70~84`）。由此选定 `cv3w128_compact_p45`（`1.097M`，`mAP@0.5=94.92%`）担任蒸馏教师。
2. **为什么剪枝后反而全面超越未剪枝母体？** 对比 `val` 与 `test` 指标可见并非针对测试集的偶然波动（`compact_p45` 的 `val mAP@0.5:0.95=60.24%`、`ultra_tiny` 的 `val=60.72%`，均同步高于未剪枝母体 `59.82%`）。其深层机理在于 `Det_Fly` 为单类、95.1% 小目标任务，过宽的深层 `Stage4/5`（原本为 COCO 80 类大目标服务）容易对背景纹理产生过平滑与冗余记忆；保留无损前端 `Stage2+P2+cv3` 的同时裁除 `62.5%~87.5%` 深层通道并重新联合微调，实质上起到了**面向特定域的结构正则化与降噪**作用，使 `cls_low` 漏检进一步由 `94` 降至 `58~63`。但同时需指出，相较未剪枝母体 `FP=41`，剪枝后 `FP` 上升至 `60~69`，体现出单头小模型在召回大幅抬升时的精度—误检权衡。

### 2.6　前景光晕掩膜 P2 知识蒸馏试验

以 `cv3w128_compact_p45`（`1.097M`）为冻结教师，对 `ultra_tiny`（`0.777M`）与 `nano_p45`（`0.523M`）开展 `50 epochs` 纯微调（`FT`）、缺陷版蒸馏（`V1`：掩膜置入 `softmax` 内）与修复版蒸馏（`V2`：掩膜移至 `softmax` 外）的严格对照，结果见表 10 与图 6。

**表 10　`ultra_tiny` 与 `nano_p45` 上纯微调、`KD V1` 与 `KD V2` 蒸馏对照（`100%` 全量，`50 ep, seed=42`）**  
**Table 10　Comparison of pure fine-tuning, buggy `KD V1`, and fixed `KD V2` on `ultra_tiny` and `nano_p45` (`seed=42`)**

| 学生模型与方案 | E050 `box / cls / dfl` | E050 `kd_feat / kd_dfl / kd_cls` | `val` m50 / 50-95 (%) | `test` m50 / 50-95 (%) | `<16 px` (%) | `TP / FP / FN` (`cls / no / wk / box / nms`) |
|---|---|---|---:|---:|---:|---|
| `ultra_tiny` *(纯 FT)* | — | 无蒸馏 | **`94.72 / 60.72`** | `94.73 / 60.58` | `91.27` | `1393 / 69 / 108` (`58 / 20 / 15 / 11 / 4`) |
| `ultra_tiny_kd` **`V1`** *(旧)* | `0.7688 / 0.0228 / 0.8829` | `1.3280 / 0.0226 / 0.0820` | `93.49 / 59.63` | `94.59 / 60.53` | `91.19` | `1389 /` **`63`** `/ 112` (`61 / 21 / 20 / 8 / 2`) |
| **`ultra_tiny_kd` `V2`** *(修复)* | **`0.7238 / 0.0217 / 0.8696`** | **`0.0164 / 0.0134 / 0.0207`** | `94.70 / 60.41` | **`94.79 / 60.78`** | **`91.69`** | **`1396`** `/ 74 /` **`105`** (`55 / 20 / 17 /` **`7`** `/ 6`) |
| `nano_p45_ft` *(纯 FT)* | `0.7632 / 0.0229 / 0.8827` | 无蒸馏 | **`94.58`** `/ 60.03` | **`94.62`** `/ 59.95` | **`91.19`** | `1388 /` **`64`** `/ 113` (`58 / 20 / 22 / 12 / 1`) |
| `nano_p45_kd` **`12-21` `V1`** *(旧)* | `0.8128 / 0.0243 / 0.8963` | `1.3747 / 0.1095 / 0.0820` | `93.59 / 58.28` | `93.81 / 58.78` | `90.85` | `1384 / 67 / 117` (`55 / 24 / 22 / 12 / 4`) |
| **`nano_p45_kd` `12-22` `V2`** *(修复)* | **`0.7546 / 0.0226 / 0.8786`** | **`0.0202 / 0.0380 / 0.0208`** | `94.48 /` **`60.13`** | `94.35 /` **`60.31`** | `91.10` | **`1389`** `/ 68 /` **`112`** (`56 /` **`18`** `/ 23 /` **`9`** `/ 6`) |

注：`ultra_tiny_kd V1` 的 `FP=63` 与导出对齐报告 `part2_step1_summary.md`（`torch_fp32` 口径）严格一致。

![蒸馏收敛对照与梯度量级诊断曲线](./figures/fig6_distill_convergence.png)

**图 6　纯微调、`KD V1` 与 `KD V2` 在验证集上的 `mAP@0.5:0.95` 收敛曲线（a）与 `kd_feat` 损失量级诊断（b）**  
**Fig. 6　Validation `mAP@0.5:0.95` convergence (a) and `kd_feat` gradient-scale diagnosis (b) comparing pure FT, `KD V1`, and fixed `KD V2`**

实验数据清晰印证了 `1.3.1` 节的理论分析：
1. **量级诊断与主损失逆转**：`V1` 因掩膜侵入 `softmax` 内部且缺乏均幅归一化，`E050 kd_feat` 停留在 `1.328~1.375`（甚至高于主任务 `box` 损失），导致两组学生精度全面低于纯微调（`nano_p45_kd V1` 的 `mAP@0.5:0.95` 暴跌至 `58.78%`）；修复为 `V2` 后，三项蒸馏损失同步回落至 **`0.013~0.038`** 的健康正则区间，使两组学生在 `E050` 的原生 `box/cls/dfl` 损失均压低至纯微调以下（图 6(b)）。
2. **定位偏移改善最为一致**：受益于置信度加权 `DFL` 分布蒸馏，`ultra_tiny_kd_V2` 将 `box_offset` 漏检由 `11→7`、`test mAP@0.5:0.95` 由 `60.58%` 升至 **`60.78%`**（`TRT FP16` 达 `60.87%`）、`<16 px` 召回升至 **`91.69%`**；仅 `0.523M` 的 `nano_p45_kd V2` 也将 `box_offset` 由 `12→9`、`no_response` 由 `20→18`、`mAP@0.5:0.95` 由 `59.95%` 提升至 **`60.31%`**（`+0.36` 个百分点），精确率由 `96.42%` 升至 `96.96%`。
3. **极限容量边界与统计审慎性**：在 `nano_p45` 上，`V2` 蒸馏的 `mAP@0.5`（`94.35%`）略低于纯微调（`94.62%`），主要源于 `nms_conflict` 由 `1` 增至 `6`；同时，考虑到 Part II 各组均为单随机种子（`seed=42`），参照 Part I 三种子标准差（`0.05%~0.49%`），`V2` 相对纯微调 `+0.20~+0.36` 个百分点的 `mAP@0.5:0.95` 提升属于方向一致的正向趋势，后续仍需补齐多种子以确立严格的统计显著性。

### 2.7　ONNX/TensorRT FP16 部署对齐与帕累托前沿分析

为揭示真实 GPU 推理瓶颈，将全部代表模型统一导出为 `ONNX (opset=17)` 并编译构建 `TensorRT 10.7.0.post1` 引擎（`640×640, batch=1`），在 `1 501` 幅测试集图像上完成 `torch_fp32`、`torch_fp16`、`trt_fp32` 与 `trt_fp16` 四种后端的全量精度与速度对齐，汇总见表 11 与图 7。

**表 11　全项目代表模型 `ONNX / TensorRT FP16` 端到端部署对齐总表（RTX 4090，`640×640, B=1`）**  
**Table 11　End-to-end `ONNX / TensorRT FP16` deployment parity and throughput across all representative models (RTX 4090)**

| 模型（均 `s42`） | `ONNX` 节点数 | Params (M) | `ONNX / TRT` (MB) | `torch_fp32` (ms) | `trt_fp16` `pipe` (FPS) | 加速比 | `mAP@0.5` (`Δm50`) | `mAP@50:95` | `<16 px` | `min_cos_sim / mean_IoU` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `YOLO11_official` | `484` | `11.715` | `46.97 / 26.56` | `8.2259` | `0.6809 ms` (`1 468.7`) | `12.08×` | `87.34%` (`-0.09p`) | `54.18%` | `77.20%` | `0.999999991 / 0.9975` |
| `ctx_ca` *(Part I)* | `404` | `3.331` | `13.59 / 9.73` | `6.2611` | `0.6032 ms` (`1 657.8`) | `10.38×` | `93.73%` (`-0.17p`) | `59.98%` | `88.64%` | `0.999999991 / 0.9981` |
| `cv3w128` *(Part I)* | `366` | `3.345` | `13.64 / 9.68` | `5.7715` | `0.5416 ms` (`1 846.5`) | `10.66×` | `94.16%` (`-0.04p`) | `59.75%` | `88.31%` | `0.999999984 / 0.9977` |
| `ctx_ca_lite_p45` | `404` | `1.394` | `5.85 / 5.87` | `6.3072` | `0.5745 ms` (`1 740.6`) | `10.98×` | `94.08%` (`-0.00p`) | `59.20%` | **`92.63%`** | `0.999999981 / 0.9980` |
| `ctx_ca_compact_p45` | `404` | `1.083` | `4.61 / 5.19` | `6.2693` | `0.5651 ms` (`1 769.7`) | `11.09×` | `93.70%` (`+0.03p`) | `59.41%` | `90.59%` | `0.999999989 / 0.9982` |
| `ctx_ca_ultra_tiny` | `404` | `0.763` | `3.33 / 4.36` | `6.2559` | `0.5720 ms` (`1 748.3`) | `10.94×` | `94.52%` (`-0.00p`) | `59.36%` | `91.95%` | `0.999999979 / 0.9978` |
| `cv3w128_compact_p45` *(T)* | `366` | `1.097` | `4.66 / 5.16` | `5.7180` | `0.5005 ms` (`1 998.2`) | `11.43×` | **`94.92%`** (`+0.00p`) | `60.78%` | `91.27%` | `0.999999972 / 0.9934` |
| `cv3w128_ultra_tiny` *(FT)* | `366` | `0.777` | `3.38 / 4.25` | `5.7038` | `0.5001 ms` (`1 999.6`) | `11.41×` | `94.76%` (`+0.02p`) | `60.61%` | `91.27%` | `0.999999974 / 0.9980` |
| `ultra_tiny_kd_V1` *(旧)* | `366` | `0.777` | `3.38 / 4.74` | `5.6222` | `0.4922 ms` (`2 031.6`) | `11.42×` | `94.59%` (`-0.00p`) | `60.47%` | `91.19%` | `0.999999972 / 0.9971` |
| **`ultra_tiny_kd_V2`** | `366` | **`0.777`** | **`3.38 / 4.36`** | `5.5735` | **`0.4841 ms` (`2 065.5`)** | `11.51×` | **`94.78%`** (`-0.01p`) | **`60.87%`** | **`91.69%`** | `0.999999978 / 0.9981` |
| `nano_p45_kd` (`12-21 V1`) | `366` | `0.523` | `2.37 / 3.96` | `5.6015` | `0.4710 ms` (`2 122.9`) | `11.89×` | `93.81%` (`-0.01p`) | `58.82%` | `90.85%` | `0.999999991 / 0.9919` |
| **`nano_p45_kd` (`12-22 V2`)** | `366` | **`0.523`** | **`2.37 / 3.97`** | `5.6313` | **`0.4656 ms` (`2 148.0`)** | **`12.10×`** | **`94.34%`** (`-0.01p`) | **`60.39%`** | `91.10%` | `0.999999990 / 0.9960` |

![压缩率与精度演进及 TRT FP16 帕累托前沿曲线](./figures/fig5_pareto_compression_trt.png)

**图 7　模型压缩率—`mAP@0.5` 演化曲线（a）与 `TensorRT FP16` 吞吐量—`mAP@0.5:0.95` 帕累托前沿（b）**  
**Fig. 7　Compression ratio vs. `mAP@0.5` (a) and `TensorRT FP16` throughput vs. `mAP@0.5:0.95` Pareto frontier (b)**

部署对齐揭示了 3 项关键工程事实：
1. **消除 `PyTorch Eager` 调度墙**：在 `Eager` 模式下，`Python` 解释器与 `CUDA kernel` 启动开销占去 `~5.6~6.3 ms`，导致 `3.34M` 与 `0.52M` 模型耗时几乎拉不开差距（`5.77 ms` vs `5.63 ms`）；经 `TensorRT` 图融合编译后，计算图瓶颈彻底释放——`ctx_ca` 系因 `CoordAtt` 带来 `404` 节点碎片，延迟停留在 `0.565~0.603 ms`，而无注意力碎片（`366` 节点）的 `cv3w128` 系在 `ultra_tiny_kd_V2` 与 `nano_p45_kd` 上分别加速至 **`0.4841 ms`（`2 065.5 frame/s`）** 与 **`0.4656 ms`（`2 148.0 frame/s`）**，较 `YOLO11_official`（`0.6809 ms`）分别提速 `40.7%` 与 `46.2%`，引擎体积缩减至 `1/6.1~1/6.7`。
2. **`torch_fp16` 退化与 `trt_fp16` 近零损失**：原生 `PyTorch` 显式半精度（`torch_fp16`）下各模型不仅反而更慢（如 `cv3w128`: `5.77→6.93 ms`），还出现 `-0.28~-0.49` 个百分点的 `mAP@0.5` 漂移与约 `-0.9` 个百分点的 `mAP@0.5:0.95` 下降；而 `TensorRT FP16` 借助内部混合精度累加与融合核，将全部 12 组模型的 `ΔmAP@0.5` 严格收敛在 **`-0.17~+0.03`** 个百分点内，16 张实测样本输出余弦相似度不低于 **`0.999999972`**，平均匹配框 `IoU` 达 **`0.9919~0.9982`**。
3. **三档部署选型建议**：图 7(b) 清晰勾勒出由 `cv3w128` 系主导的三点帕累托前沿——服务器端追求最高 `mAP@0.5` 可选 **`cv3w128_compact_p45`**（`1.097M, 94.92%`）；兼顾综合定位精度、`<16 px` 召回与吞吐首选 **`ultra_tiny_kd_V2`**（`0.777M, 60.87%, 2 065.5 frame/s`）；带宽与算力极致受限机载端首选 **`nano_p45_kd`**（`0.523M, 2.37 MB ONNX, 2 148.0 frame/s`）。

### 2.8　机理剖析与研究局限性

1. **`ctx_alpha` 正值门控收敛验证**：在 `ctx_ca` 的全部三个随机种子全量训练中，可学习门控 `detect.cv3.0.1.0.ctx_alpha` 的通道均值均由初值 `0.10` 稳定收敛至正向区间（`seed42/43/44` 分别为 **`0.1783` / `0.1856` / `0.1462`**），说明网络主动保留并放大了外围空洞与行列条带上下文分支的增益贡献，未退化为恒等映射。
2. **序列难度分布与单帧信噪比极限**：逐序列审计 `Det_Fly` 测试集（`seq_01`: `470` 个 GT；`seq_02`: `1 031` 个 GT）可见显著的难度偏斜：`YOLO11_official` 的漏检为 `seq_01: 51 (10.9%)`、`seq_02: 231 (22.4%)`；经本文 `P2-Lite5 + 损失校准 + 剪枝蒸馏` 后，`ultra_tiny_kd_V2` 将其分别压降至 **`17 (3.6%)`** 与 **`88 (8.5%)`**，`nano_p45_kd V2` 达 **`15 (3.2%)`** 与 **`97 (9.4%)`**。剩余难例高度集中于 `seq_02` 中的极弱低信噪比、远景强纹理遮挡帧（约 `18~20` 例 `no_response` 目标的分类峰值中位数接近 `0`），提示单纯依靠单帧空间检测已逼近信息论上限，后续需引入时序多帧运动关联突破。
3. **研究局限性声明**：其一，本文全部实验均遵循 `Det_Fly` 官方标准按帧随机划分，该划分能够公平检验模型与基准方法的同分布性能对比，但因同源视频相邻帧背景相似，本文结果**仅代表同分布基准下的检测与压缩效能**；在全新未知场景（如未见过的强灯路口或复杂山地背景）下的跨场景域外泛化边界仍有待未来在按场景严格隔离的独立基准上重新验证。其二，受计算预算限制，`cls=2.0` 超参甜点由 `20%` 快训扫描确定，且 Part II 剪枝与蒸馏试验目前仅完成单随机种子（`seed=42`）验证，对于 `0.2~0.4` 个百分点级别的微小差异（如 `KD V2` 相对纯微调），需在未来补充多种子统计检验。其三，当前部署实测基于桌面级 `RTX 4090` 与 `FP16` 精度，尚未完成嵌入式端（如 `Jetson Orin Nano/NX`）功耗、端到端前后处理延迟以及 `INT8` 混合精度量化（如保留 `P2` 分类投影与 `Sigmoid` 为 `FP16`）验证。

---

## 3　结论

围绕复杂航拍场景下弱小无人机检测精度低、模型参数冗余及部署效率受限等问题，本文完成了从网络重构、分类头设计、分层物理剪枝到前景光晕掩膜蒸馏与 `TensorRT FP16` 对齐部署的全链路研究，主要结论如下：

1. **单尺度高分辨率架构 `P2-Lite5` 契合弱小目标物理尺度先验。** 审计证实官方 `YOLO11s` 在 `Det_Fly` 测试集上 `100%` 检出与误检均来自 `P3` 层（`P4/P5` 零贡献）。通过裁撤冗余高层头与 `PAN` 回传路径、减半 `Stage5` 通道并将输出前移至 `P2`（`160×160`），配合 `CIoU+NWD` 与 `cls=2.0` 损失配置及分类头改进，Part I 中 `ctx_ca`（`3.331M`）达到 `93.93±0.05% mAP@0.5`、`88.81±0.31%` `<16 px` 召回率，参数较官方基线降低 `71.6%`；规整宽头 `cv3w128`（`3.345M`）仅含 `366` 个 `ONNX` 节点，为深度剪枝与高实时部署奠定了更优基础。
2. **分层保护式 `Taylor1` 物理通道剪枝有效破解“参数—算力倒挂”并揭示母体反转现象。** 在严格保护 `Stem/Stage2/reduce3/c3k2_p2/cv3` 的前提下对深层与 `Detect.cv2` 执行真实张量维度裁剪并序列化 `prune_spec` 后，未微调时看似落后的 `cv3w128`（零样本 `40.0%~40.4%`）经 `50 ep` 微调反超 `ctx_ca`（`mAP@0.5:0.95` 高 `+1.22~+1.24` 个百分点）。在单类极小目标域内，适度深层裁剪起到结构正则化作用，使 `cv3w128_compact_p45`（`1.097M`）在 `TRT FP16` 下达到全场最高 `mAP@0.5=94.92%`。
3. **修复 `softmax` 外空间光晕掩膜蒸馏有效恢复超微学生边界定位精度并实现高速无损部署。** 将空间归一化权重严格移出 `softmax` 之外使 `kd_feat` 由 `1.33~1.37` 回落至 `0.016~0.020`，彻底逆转 `V1` 负蒸馏。`ultra_tiny_kd_V2`（`0.777M`、`10.60G`、`TRT 4.36 MB`）达到 **`mAP@0.5=94.78%`、`mAP@0.5:0.95=60.87%`、`<16 px` 召回 `91.69%`、`2 065.5 frame/s`**；`nano_p45_kd`（`0.523M`、`8.82G`、`TRT 3.97 MB`）以官方基线 **`4.5%`** 的参数量仍保持 **`mAP@0.5=94.34%`、`mAP@0.5:0.95=60.39%`、`2 148.0 frame/s`**，全链路 `TRT FP16` 精度漂移均不超过 `0.17` 个百分点。

后续工作将重点推进：1）针对 `ultra_tiny_kd_V2` 与 `nano_p45_kd` 开展 `INT8 PTQ/QAT` 混合精度量化与 `Jetson` 机载端功耗及全流水线延迟实测；2）补齐 Part II 多种子重复试验并构建跨场景严格隔离的泛化评估基准；3）融合轻量化时序多帧特征关联机制以突破 `seq_02` 单帧弱点目标极限。

---

## 参考文献

> *注：以下文献按 `GB/T 7714` 中文期刊格式著录，投稿前请逐条核对最新出版卷、期与页码信息。*

[1] JOCHER G, QIU J. Ultralytics YOLO11[CP/OL]. (2024-09-30)[2026-12-22]. https://github.com/ultralytics/ultralytics.  
[2] JOCHER G, CHAURASIA A, QIU J. Ultralytics YOLOv8[CP/OL]. (2023-01-10)[2026-12-22]. https://github.com/ultralytics/ultralytics.  
[3] LI X, WANG W, WU L, et al. Generalized focal loss: learning qualified and distributed bounding boxes for dense object detection[C]//Advances in Neural Information Processing Systems (NeurIPS). Red Hook: Curran Associates Inc., 2020, 33: 21002-21012.  
[4] ZHENG Y, CHEN Z, LV D, et al. Air-to-air visual detection of micro-UAVs: an experimental evaluation of deep learning[J]. IEEE Robotics and Automation Letters, 2021, 6(2): 1020-1027.  
[5] WANG J, XU C, YANG W, et al. A normalized Gaussian Wasserstein distance for tiny object detection[EB/OL]. (2021-10-26)[2026-12-22]. https://arxiv.org/abs/2110.13389.  
[6] HOU Q, ZHOU D, FENG J. Coordinate attention for efficient mobile network design[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Piscataway: IEEE, 2021: 13713-13722.  
[7] SHU C, LIU Y, GAO J, et al. Channel-wise knowledge distillation for dense prediction[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). Piscataway: IEEE, 2021: 5311-5320.  
[8] FENG C, ZHONG Y, GAO Y, et al. TOOD: task-aligned one-stage object detection[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). Piscataway: IEEE, 2021: 3510-3519.  
[9] MOLCHANOV P, MALLYA A, TYREE S, et al. Importance estimation for neural network pruning[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Piscataway: IEEE, 2019: 11264-11272.  
[10] ZHENG Z, WANG P, LIU W, et al. Distance-IoU loss: faster and better learning for bounding box regression[C]//Proceedings of the AAAI Conference on Artificial Intelligence. Palo Alto: AAAI Press, 2020, 34(7): 12993-13000.  
[11] CHEN J, KAO S, HE H, et al. Run, don't walk: chasing higher FLOPS for faster neural networks[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Piscataway: IEEE, 2023: 12021-12031.  
[12] DING X, ZHANG X, MA N, et al. RepVGG: making VGG-style ConvNets great again[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Piscataway: IEEE, 2021: 13733-13742.  
[13] YANG L, ZHANG R Y, LI L, et al. SimAM: a simple, parameter-free attention module for convolutional neural networks[C]//International Conference on Machine Learning (ICML). Brookline: PMLR, 2021, 139: 11863-11874.  
[14] LIN T Y, DOLLÁR P, GIRSHICK R, et al. Feature pyramid networks for object detection[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Piscataway: IEEE, 2017: 2117-2125.  
[15] NVIDIA Corporation. TensorRT developer guide (version 10.7)[EB/OL]. [2026-12-22]. https://docs.nvidia.com/deeplearning/tensorrt/.

---

## 附录 A　核心代码与复现入口

| 模块 | 仓库相对路径 |
|---|---|
| `P2-Lite5` 骨干与颈部 | `src/models/detection/YOLO/yolo11.py` |
| `C3k2`、`SPPF`、`C2PSA` (`cv_residual`) | `src/models/detection/YOLO/yolo11_common.py` |
| `Detect`、`MSContextDW`、`CoordAtt`、`cv3w128` | `src/models/detection/YOLO/yolov8.py` |
| `TAL`、`CIoU+NWD` 与 `cls` 损失实现 | `src/models/detection/YOLO/tal.py`, `src/models/detection/YOLO/yolov8_loss.py` |
| 分层保护式 `Taylor1` 物理通道剪枝 | `src/models/detection/YOLO/prune_yolo11.py` |
| 前景光晕掩膜 `P2` 知识蒸馏 (`DetectionDistillLoss`) | `src/models/detection/YOLO/distill.py` |
| 导出与 `ONNX / TensorRT FP16` 对齐管线 | `experiments/detection/project2_2612/export.py`, `analyze_export.py` |
| 漏检五类归因与逐头归因统计 | `experiments/detection/project2_2612/analyze_fn.py`, `analyze_heads.py` |
| `TRT FP16` 导出汇总总表 | `experiments/detection/project2_2612/exports/part2_step1_summary.md` |
