# 面向弱小无人机检测的高分辨率 P2 重构、分层物理剪枝与前景掩膜蒸馏：从 11.7M 到 0.5M 的 TensorRT 部署

**From High-Resolution P2 Reconstruction to Sub-Million-Parameter Deployment: Layer-Protected Pruning and Masked Distillation for Tiny UAV Detection**

> 作者：〔姓名〕¹　〔姓名〕¹　　单位：¹〔学校 / 研究所，城市，邮编〕　　通讯作者：〔邮箱〕
> 代码与实验记录：<https://github.com/ShakeWeLy/weakModelZoo>（分支 `yolo11`，目录 `experiments/detection/project2_2612`）
> 版本：终稿 v3（2026-12-22）。数据均来自 `Det_Fly` 标准划分上的全量实测；Part I 主对比为三随机种子，Part II 为单种子（seed 42），见 §7。

---

## 摘要

低空远距离视觉预警中的无人机目标尺度极小、信噪比低。对公开数据集 `Det_Fly` 测试集（1,501 帧）的统计表明，在 $640\times640$ 输入下，等效边长 $\sqrt{wh}<16$ px 的目标占 78.6%（1,180/1,501），$<32$ px 的占 95.1%。官方 YOLO11s 采用 `P3/P4/P5` 三个检测头，对此类数据存在结构性错配。本文先做定量诊断，得到三点发现：（1）三头 YOLO11s 的全部 1,219 个真阳性与 56 个误检均来自 `P3`，`P4/P5` 贡献为零；（2）将检测头前移到单一 `P2`（$160\times160$，stride 4）后，定位偏移类漏检由 33 降至 5，但 64.2% 的漏检（167/260）转为单类分类响应不足（`cls_low`）；（3）3.33M 的 P2 网络仍有 82.0% 的参数位于低分辨率深层（`Stage4/5`、`c3k2_p4`），而 21.6% 的计算量集中在 $160\times160$ 的框回归支路 `Detect/cv2`。

据此，本文提出“高分辨率重构 → 分层物理剪枝 → 前景掩膜蒸馏”的协同方案。（i）构建 `P2-Lite5` 单头网络，使用 CIoU+NWD 混合的标签分配与回归损失，并把单类分类增益从有效值 0.00625 校准到 0.025，比较两种分类头：`MSContextDW+CoordAtt`（`ctx_ca`）与宽通道 `cv3w128`；（ii）提出基于一阶泰勒重要性的分层保护式物理通道剪枝，重剪 `Stage4/5`、`c3k2_p4` 与 `Detect/cv2`，对 `Stem/Stage2/c3k2_p2/Detect.cv3` 零剪枝，剪枝拓扑序列化为 `prune_spec` 以支持训练与 ONNX/TensorRT 导出；（iii）设计把空间权重置于 `softmax` 之外的 P2 通道蒸馏（CWD），并联合置信度加权 DFL 分布蒸馏与前景/难负背景双域分类蒸馏。

在 `Det_Fly` 全量测试集与 RTX 4090、TensorRT 10.7 FP16（batch=1）下，对比官方 YOLO11s（11.715M，`mAP@0.5=87.34%`，`mAP@50:95=54.18%`，`<16px` 召回 77.20%，1,468.7 FPS）：`ctx_ca` 三种子 `mAP@0.5` 为 $93.93\pm0.05\%$；`cv3w128_compact_p45`（1.097M）`mAP@0.5=94.92%`；`ultra_tiny_kd_V2`（0.777M，引擎 4.36 MB）达到 `mAP@0.5=94.78%`、`mAP@50:95=60.87%`、`<16px` 召回 91.69%、2,065.5 FPS；`nano_p45_kd`（0.523M，引擎 3.97 MB）达到 `mAP@0.5=94.34%`、`mAP@50:95=60.39%`、2,148.0 FPS。上述压缩模型参数分别减少 93.4% 与 95.5%，同时 `mAP@0.5` 高出基线 7.44 与 7.00 个百分点。需要说明的是，`Det_Fly` 的标准划分按帧随机切分，同一视频的相邻帧会同时出现在训练、验证和测试集中，因此本文的绝对指标代表同分布条件下的性能，不应直接外推到未见场景（§7）。

**关键词**：无人机检测；极小目标；YOLO11；P2 检测头；归一化 Wasserstein 距离；结构化剪枝；知识蒸馏；TensorRT

## Abstract

Drones observed at long range are tiny, low-contrast targets. On the `Det_Fly` test set (1,501 frames), 78.6% of targets have an equivalent side $\sqrt{wh}<16$ px at $640\times640$ input and 95.1% are below 32 px, which mismatches the three-head design of the official YOLO11s. A quantitative diagnosis shows that (1) all 1,219 true positives and 56 false positives of the three-head YOLO11s come from the `P3` head, with zero contribution from `P4/P5`; (2) moving to a single `P2` head (stride 4) reduces localization-offset misses from 33 to 5, yet 64.2% of the remaining misses (167/260) are low-confidence classification failures; and (3) in the resulting 3.33M-parameter network 82.0% of the parameters sit in low-resolution deep layers while 21.6% of the FLOPs are spent in the 160×160 box branch.

We therefore propose a three-stage pipeline: a `P2-Lite5` single-head detector trained with a CIoU+NWD hybrid and a recalibrated single-class classification gain; a layer-protected, Taylor-importance channel pruning method that physically removes deep `Stage4/5`, `c3k2_p4` and `Detect/cv2` channels while leaving the shallow `Stem/Stage2/P2/cls` path untouched, with the pruned topology serialized as a `prune_spec` for training and ONNX/TensorRT export; and a masked P2 distillation objective whose spatial weight is applied outside the channel softmax, combined with confidence-weighted DFL distillation and foreground/hard-background classification distillation. On `Det_Fly` with TensorRT 10.7 FP16 on an RTX 4090, the 0.777M `ultra_tiny_kd_V2` reaches 94.78% mAP@0.5, 60.87% mAP@50:95 and 91.69% recall on `<16px` targets at 2,065.5 FPS, and the 0.523M `nano_p45_kd` reaches 94.34% mAP@0.5 and 60.39% mAP@50:95 at 2,148.0 FPS, against 87.34% / 54.18% / 1,468.7 FPS for the 11.715M baseline. Because the standard `Det_Fly` split is a frame-level random split, absolute numbers are in-distribution and should not be read as cross-scene generalization.

**Keywords**: UAV detection; tiny object detection; YOLO11; P2 detection head; normalized Wasserstein distance; structured pruning; knowledge distillation; TensorRT

---

## 1　引言

低空无人机在空域监管、城市安防和设施巡检中被广泛使用，对其进行远距离视觉预警要求检测器同时满足高召回、低误检和边缘端的实时推理。远距离无人机在图像中往往只占几个到十几个像素，信噪比低，并经常落在云层、山脊和建筑背景上。通用检测器（如 YOLO 系列[1]）为覆盖多种尺度设置了 `P3/P4/P5` 三个检测头，网络的参数与算力也随之向中大目标倾斜，这与以微小目标为主的单类任务并不匹配。

以 `Det_Fly`[11] 测试集为例，$\sqrt{wh}<16$ px 的目标占 78.6%，$<32$ px 的占 95.1%。本文发现，直接沿用三头结构至少带来三类问题：

1. **高步长检测头完全冗余**。`P4/P5` 在测试集上没有产生任何有效检出，却占据了网络的大部分参数；而 `P3`（stride 8）的栅格分辨率限制了 $<16$ px 目标的召回上限。
2. **瓶颈从定位转向分类**。检测头前移到 `P2` 后，定位偏移不再是主要漏检来源，单类任务下分类分支的有效梯度过小成为主因。
3. **参数与算力错配，Eager 延迟会掩盖部署瓶颈**。深层低分辨率分支占去绝大部分参数，而计算量集中在高分辨率框回归支路；此外在 PyTorch Eager 下表现稳定的注意力小算子，在 TensorRT 静态图中会增加调度节点。

针对上述问题，本文建立“诊断 → 重构 → 剪枝 → 蒸馏 → 部署对齐”的完整流程，贡献如下：

1. 给出面向极小目标的**检测头尺度归因**与**漏检五分法**两种诊断工具，据此确定 `P2` 单头与分类分支两个改造方向，避免盲目堆叠模块。
2. 提出 `P2-Lite5` 单头网络，使用 CIoU+NWD 混合的标签分配与回归损失，校准单类分类增益；比较 `ctx_ca` 与 `cv3w128` 两种分类头，前者在三种子下方差最低，后者算子图更规整、TensorRT 延迟更低。
3. 提出**分层保护式物理通道剪枝**：基于一阶泰勒重要性，对 `C3k2/C3K/SPPF/C2PSA/Detect.cv2` 的耦合通道做实体裁剪，并对浅层 $<16$ px 支路零剪枝，剪枝结果可序列化重建与导出。
4. 设计**空间权重位于 `softmax` 之外**的前景光晕掩膜 P2 通道蒸馏，联合置信度加权 DFL 蒸馏与双域分类蒸馏，并分析掩膜误置于 `softmax` 内部导致的负蒸馏现象。
5. 在同一硬件与同一导出流程下给出 11.7M 到 0.52M 的 PyTorch / ONNX / TensorRT FP16 对照，包括数值一致性与延迟，并如实报告评测划分与单种子带来的局限。

---

## 2　相关工作

**弱小目标与无人机检测。** 航拍与反无人机检测通常在 `P3/P4/P5` 之外追加 `P2` 形成四头结构，或使用 SPD-Conv[14] 等无步长下采样保留细节；TinyPerson[13] 等工作则从尺度匹配角度处理极小目标。四头结构会使高分辨率特征的计算量膨胀，而本文的归因表明，当目标几乎全部小于 32 px 时，保留轻量高层语义并只输出单一 `P2` 头即可取得显著收益。FPN[12] 的自顶向下融合是本文颈部的基础。

**标签分配与损失。** IoU 类度量对几个像素的框极为敏感，NWD[2] 将框建模为二维高斯并用 Wasserstein 距离度量，对无重叠的小框仍有平滑梯度。TOOD[3] 的任务对齐分配、GFL[4] 的 DFL 分布回归、CIoU[5] 和 VarifocalNet[6] 的 IoU 感知分类损失构成了 YOLO11 的基本损失骨架。本文实验表明，在单类、$25{,}600$ 个密集栅格、正样本极稀疏的设定下，VFL 会带来大量背景误检（§6.2）。

**结构化剪枝与知识蒸馏。** 非结构化稀疏难以转化为推理加速，而对通道依赖图的实体裁剪能直接减小显存与核耗时，常用的重要性准则包括 BN 缩放因子[15]与一阶泰勒估计[9]。YOLO 系列中 `Split/Concat`、`C3k2`、`C2PSA` 等块带来复杂的通道耦合，需要显式维护依赖。蒸馏方面，Hinton 等[10]提出软标签蒸馏，CWD[8]对每个通道内的空间分布做 KL 对齐。对极小目标而言超过 99% 的面积是背景，若把空间权重放入 `softmax` 内部，会扭曲通道内的概率分布并淹没弱前景，这是本文设计的出发点。

---

## 3　数据集与问题诊断

### 3.1　数据集与尺度统计

`Det_Fly`[11] 为单类（`drone`）无人机检测集，本文使用的划分为 `train=7,000`、`val=1,500`、`test=1,501`，原图为 $2000\times1125$，训练输入统一 letterbox 为 $640\times640$。以 $640$ 输入下的等效边长 $\sqrt{wh}$ 统计测试集 1,501 个目标：$<16$ px 为 1,180 个（78.6%），$<32$ px 为 1,428 个（95.1%），$\sqrt{wh}$ 中位数约 10.1 px。（若改用 $\max(w,h)$ 作为尺度，$<16$ px 为 855 个，本文统一使用等效边长。）

### 3.2　预测头尺度归因

在 `YOLO11_official`（seed 42）上统计各检测头对测试集检出的贡献（`conf=0.25`，NMS IoU 0.6，匹配 IoU 0.5）：

**表 1　官方三头 YOLO11s 的检测头归因**

| 检测头 | 栅格 | Stride | 预测框数 | TP（占比） | FP（占比） | `<16px` 召回贡献 |
|---|---|---:|---:|---:|---:|---:|
| `P3` | $80\times80$ | 8 | 6,400 | **1,219（100%）** | **56（100%）** | 77.29% |
| `P4` | $40\times40$ | 16 | 1,600 | 0 | 0 | 0 |
| `P5` | $20\times20$ | 32 | 400 | 0 | 0 | 0 |

`P4/P5` 对本任务没有贡献。进一步的消融显示，仅保留 `P3` 并注入 `P2→P3` 下采样特征，仍无法突破 8 倍栅格的限制（20% 快速训练下 $<16$ px 召回停留在 67.9%–68.8%），必须直接在 `P2`（stride 4）上输出。

### 3.3　漏检五分法

将漏检划分为五个互不相交的类别：`cls_low`（匹配 IoU $\ge0.5$ 但得分 $<0.25$）、`box_offset`（得分 $\ge0.25$ 但 $0.1\le$ IoU $<0.5$）、`weak_both`（得分 $<0.25$ 且 $0.1\le$ IoU $<0.5$）、`no_response`（邻域内无 IoU $\ge0.1$ 的响应）、`nms_conflict`（原始响应达标但在 NMS 或匹配阶段丢失）。在纯 `P2-Lite5`（seed 42，260 个漏检）上，`box_offset` 由三头基线的 33 降到 5（$-84.8\%$），而 `cls_low` 为 167（64.2%），说明定位已基本到位，缺口在分类响应。

### 3.4　参数与算力审计

对 `ctx_ca`（3.331M，18.469 GFLOPs）做逐模块复杂度剖析：

**表 2　`ctx_ca` 的参数与算力分布**

| 模块 | 参数量 | 占比 | 说明 |
|---|---:|---:|---|
| `Backbone/stage5` | 1,447,296 | 43.5% | 低分辨率深层 |
| `Backbone/stage4` | 755,712 | 22.7% | 低分辨率深层 |
| `Neck/c3k2_p4` | $\approx$526K | 15.8% | 低分辨率深层 |
| `Detect/cv2` | 78,144 | 2.3% | 但 FLOPs 为 3.985G，占全网 21.6% |
| `Neck/c3k2_p2` | 33,152 | 1.0% | $<16$ px 关键支路 |
| `Detect/cv3` | 13,265 | 0.4% | $<16$ px 关键支路 |

`Stage4/5` 与 `c3k2_p4` 合计占参数的 82.0%，而浅层 `P2` 支路参数极少却决定 $<16$ px 目标的上限，因此剪枝应当重剪深层、保护浅层。此外导出对齐发现，`ctx_ca` 的 `CoordAtt` 使 ONNX 图含 404 个节点，而不含注意力的 `cv3w128` 只有 366 个。

---

## 4　方法

### 4.1　P2-Lite5 单头网络

![图 1　P2-Lite5 总体结构](./figures/fig1_overall_architecture.png)

**图 1　总体结构。** 骨干保持 `Stage1–4` 通道（`P2=64`、`P3=128`、`P4=256`）不变，对 `Stage5` 取宽度系数 0.5（$c_5=256$）并将内部 `C3k2` 设为标准瓶颈，后接 `SPPF(256,256,k=5)` 与 `C2PSA(256,n=1)`；颈部经 `P5→P4→P3` 自顶向下聚合后，用 `reduce3`（$1\times1$）与 2 倍上采样融合骨干 `P2`，由 `c3k2_p2` 输出至单尺度解耦检测头（stride 4，25,600 个锚点）。去除自底向上的 PAN 分支与 `P3/P4/P5` 检测头后，参数由 11.715M 降到 3.327M（$-71.6\%$）。

### 4.2　CIoU+NWD 混合度量与单类分类增益校准

将预测框 $B_p=(c_{x1},c_{y1},w_1,h_1)$ 与真值框 $B_g=(c_{x2},c_{y2},w_2,h_2)$（像素坐标）视为二维高斯，二阶 Wasserstein 距离与归一化相似度为

$$
W_2^2(B_p,B_g)=(c_{x1}-c_{x2})^2+(c_{y1}-c_{y2})^2+\frac{(w_1-w_2)^2+(h_1-h_2)^2}{4},\qquad
\mathrm{NWD}(B_p,B_g;C)=\exp\!\Big(-\frac{\sqrt{W_2^2+\epsilon}}{C}\Big).
$$

取 $C=12.0$、混合权重 $w_{\rm nwd}=0.5$，同时用于任务对齐分配（TAL）与框损失：

$$
s_{\rm TAL}=0.5\,\mathrm{IoU}+0.5\,\mathrm{NWD},\qquad
\mathcal{L}_{\rm box}=\frac{\sum_{i\in\Omega_{\rm fg}}t_i\,[\,1-(0.5\,\mathrm{CIoU}_i+0.5\,\mathrm{NWD}_i)\,]}{\sum_j t_j}.
$$

Ultralytics 风格的分类有效增益为 $g_{\rm cls}^{\rm eff}=g_{\rm cls}\cdot n_c/80$，在单类（$n_c=1$）下默认 $g_{\rm cls}=0.5$ 只剩 0.00625，分类梯度被严重压低。本文通过五点敏感度曲线（§6.2）将其校准为 $g_{\rm cls}=2.0$（有效值 0.025）。

### 4.3　两种分类头：`ctx_ca` 与 `cv3w128`

![图 2　改进模块结构](./figures/fig2_improved_modules.png)

**图 2　分类头改进模块。**

- **`ctx_ca`（`MSContextDW+CoordAtt`）**：在深度可分离分类支路中加入标准 $3\times3$、膨胀率 2 的环绕卷积以及 $1\times5$、$5\times1$ 条带卷积，三条支路经可学习的通道残差门控融合（$\alpha$ 初值 0.1）；随后接入缩减率 $r=8$ 的坐标注意力[7]，$Y(X)=X\odot(0.25+1.5\,(a_h\otimes a_w))$，仅增加约 3.3K 参数。
- **`cv3w128`**：保持规整的深度可分离卷积，仅把分类支路最小通道 `cls_min_ch` 由 64 放宽到 128（$+17.4$K 参数），不引入注意力小算子，为后续剪枝与 TensorRT 融合留出通道余量。

### 4.4　分层保护式物理通道剪枝

**算法 1　分层保护式 Taylor 剪枝**

```text
输入：已训练模型 M，预设 (r5, r4, r3, rcv2)，校准批数 K，对齐粒度 g=8，下限 cmin=16
1  在训练集抽取 K 个批次，用完整检测损失(cls=2.0 + CIoU + NWD + DFL)反传，
   对每个卷积输出通道 k 累积一阶重要性 I_k = Σ |w_k · ∂L/∂w_k|（并计入其后 BN）
2  对每个耦合组（C3k2 / C3K / SPPF / C2PSA 的 qkv 与 pe / Detect.cv2）按组内 I 排序，
   保留数 = round_to_g( (1-r) · 通道数 )，且不低于 cmin
3  对 Stage5 -> Stage4 -> Neck.c3k2_p4 -> reduce4/c3k2_p3 -> (r3>0 时) Stage3 -> Detect.cv2
   依次执行实体张量裁剪，同步重排 Split/Concat 索引与 C2PSA 的分头 qkv 切片
4  保护区 {Stem, Stage2, reduce3, c3k2_p2, Detect.cv3}：剪枝率恒为 0
5  把各组保留通道数序列化为 prune_spec，写入 config.yaml
输出：物理变窄的模型 M'、prune_spec；以 M' 为初始化做 50 epoch 微调
```

与仅将权重置零的伪稀疏不同，上述操作直接改变张量形状，`prune_spec` 保证后续训练、评估以及 ONNX/TensorRT 导出自动重建同一结构。`C2PSA` 的多头自注意力（2 头）按头对称选通，并同步调整与 `v` 通道绑定的位置编码分组卷积。设置五档预设：

**表 3　剪枝预设**

| 预设 | Stage5 | Stage4（含 `c3k2_p4`） | Stage3 | `Detect/cv2` | 剪后参数量 |
|---|---:|---:|---:|---:|---|
| `box_half` | 0 | 0 | 0 | 50% | —（仅减计算量） |
| `lite_p45` | 50% | 50% | 0 | 50% | 1.394M（`ctx_ca` 母体） |
| `compact_p45` | 62.5% | 50% | 25% | 50% | 1.097M（`cv3w128`）/ 1.083M（`ctx_ca`） |
| `ultra_tiny` | 75% | 62.5% | 37.5% | 50% | 0.777M（`cv3w128`）/ 0.763M（`ctx_ca`） |
| `nano_p45` | 87.5%（$\to$32ch） | 75%（$\to$64ch） | 50% | 75%（$\to$16ch） | 0.523M（`cv3w128`） |

各档位中 `Stem`、`Stage2`、`reduce3`、`c3k2_p2` 与 `Detect.cv3` 的剪枝率恒为 0。

### 4.5　前景光晕掩膜 P2 知识蒸馏

以同源模型 `cv3w128_compact_p45`（1.097M）为教师，学生为 `ultra_tiny`（0.777M）与 `nano_p45`（0.523M），总损失为

$$
\mathcal{L}=\mathcal{L}_{\rm det}+\lambda_{\rm feat}\mathcal{L}_{\rm feat}^{\rm CWD}+\lambda_{\rm dfl}\mathcal{L}_{\rm dfl}+\lambda_{\rm cls}\mathcal{L}_{\rm cls},\qquad
(\lambda_{\rm feat},\lambda_{\rm dfl},\lambda_{\rm cls})=(0.25,\,0.5,\,0.25),\ T=2.
$$

**(1) softmax 之外的空间掩膜 CWD。** 由真值框得到前景锚点掩膜（极小目标取最近锚点兜底），在 `P2` 网格上做 $3\times3$ 最大池化膨胀得到光晕区 $H\in\{0,1\}^{B\times1\times H\times W}$，构造按均值归一化并截断的空间权重

$$
W_{\rm raw}=w_{\rm bg}+(w_{\rm fg}-w_{\rm bg})\odot H,\qquad
\tilde W=\min\!\Big(\frac{W_{\rm raw}}{\mathrm{mean}_{h,w}(W_{\rm raw})},\,8\Big),\quad (w_{\rm fg},w_{\rm bg})=(4.0,\,0.5).
$$

教师在通道 $c$ 内的空间分布保持不受加权扭曲，仅在 KL 求和时施加空间权重：

$$
p^{(T)}_c(i)=\mathrm{softmax}_i\!\Big(\frac{F^{(T)}_c}{T}\Big),\qquad
\mathcal{L}_{\rm feat}^{\rm CWD}=\frac{T^2}{C}\sum_{c=1}^{C}\sum_{i\in\Omega_{HW}}\tilde W(i)\,p^{(T)}_c(i)\log\frac{p^{(T)}_c(i)}{p^{(S)}_c(i)}.
$$

**(2) 置信度加权 DFL 蒸馏。** 在前景锚点上对齐四边边界分布（形状 $B\times N_{\rm fg}\times4\times16$），按教师峰值概率加权 $w=1+2p^{(T)}_{\rm conf}$。

**(3) 前景与难负背景双域分类蒸馏。** 前景锚点权重 4.0；背景上 $\max(p^{(S)},p^{(T)})\ge0.05$ 的难负样本权重 2.0，其余背景权重 0.05。

---

## 5　实验设置

- **数据与输入**：`Det_Fly` 标准划分（7,000/1,500/1,501），输入 $640\times640$。
- **Part I（从头训练）**：100 epoch，SGD（lr 0.01，动量 0.937，权重衰减 $5\times10^{-4}$），batch 16，FP32，线性学习率衰减，最后 10 epoch 关闭 Mosaic；主对比组使用 seed 42/43/44。`--fast` 快速筛选使用每轮随机 20% 训练批次并评估全部验证/测试集。
- **Part II（剪枝与蒸馏）**：以 Part I 模型为母体，Taylor 校准 16 个批次（batch 8），100% 训练集微调 50 epoch（lr 0.002），蒸馏与纯微调使用相同的剪枝初始化权重，仅 seed 42。
- **指标**：`mAP@0.5`、`mAP@50:95`、`conf=0.25` 下的 P/R 与 TP/FP/FN，$<16$ px 召回；评估使用 `conf=0.001`、NMS IoU 0.6。
- **部署环境**：NVIDIA GeForce RTX 4090，TensorRT 10.7.0.post1，ONNX opset 17，$640\times640$、batch 1。延迟 `pipe_ms` 为端到端流水线平均耗时，同时导出 ONNX Runtime（CPU）与 PyTorch FP16 做数值对照；真实图像一致性使用 16 张测试图的输出逐行比对。

---

## 6　结果与分析

### 6.1　Part I：全量训练对比

**表 4　Part I 全量训练结果（`test` 集，百分数）**

| 模型 | Seed | Params / FLOPs | `val` m50 / m50:95 | `test` m50 | `test` m50:95 | `test` P / R | `<16px` 召回 | TP / FP / FN |
|---|---|---|---|---:|---:|---|---:|---|
| `YOLO11_official`（基线） | 42 | 11.715M / 22.94G | 88.08 / 54.71 | 87.43 | 54.27 | 92.69 / 82.74 | 77.29 | 1219 / 56 / 282 |
| `p2_lite5` | 42–44 | 3.327M / 18.39G | 90.38±0.41 / 59.41±0.80 | 89.99±0.75 | 59.19±0.43 | 95.50±0.56 / 84.23±0.52 | 79.18±0.66 | 1232.3 / 27.7 / — |
| `clsgain_nwd` | 42–44 | 3.327M / 18.39G | 93.59±0.10 / 59.84±0.43 | 92.93±0.36 | 59.78±0.42 | 96.26±0.51 / 88.47±0.41 | 87.29±0.69 | 1341.3 / 47.0 / 159.7 |
| `ctx_ca` | 42–44 | 3.331M / 18.47G | 93.71±0.32 / 59.40±0.34 | **93.93±0.05** | 59.78±0.25 | 96.99±0.68 / 90.01±0.35 | 88.81±0.31 | 1360.3 / 37.3 / 140.7 |
| `cv3w128` | 42–44 | 3.345M / 19.27G | 93.71±0.64 / 59.76±0.29 | 93.72±0.49 | 59.80±0.12 | 96.22±0.24 / 89.90±0.25 | 88.70±0.54 | 1358.0 / 43.0 / 143.0 |
| `cv3w128`（seed 42） | 42 | 3.345M / 19.27G | 94.20 / 59.82 | 94.20 | 59.80 | 96.30 / 90.07 | 88.31 | 1353 / 41 / 148 |
| `cv3w128_ctx_ca`（叠加对照） | 42 | 3.354M / 19.42G | 93.99 / 58.63 | 93.35 | 58.69 | 97.11 / 89.41 | 89.92 | 1371 / 54 / 130 |

注：基线仅有 seed 42 一次全量结果；其余多种子行为均值±标准差。

![图 3　全量训练演进与漏检归因](./figures/fig3_ablation_evolution.png)

**图 3　全量训练演进与漏检归因拆解。**

从表 4 可得：`P2-Lite5` 在减少 71.6% 参数的同时把 `test mAP@0.5` 从 87.43% 提高到 89.99%；加入 NWD 与 $g_{\rm cls}=2.0$ 后再提高约 2.9 个百分点，`<16px` 召回由 79.18% 升至 87.29%；`ctx_ca` 的三种子标准差仅 0.05 个百分点，FP 最低（37.3）。`ctx_ca` 与 `cv3w128` 的 `mAP@0.5` 均值之差（93.93 vs 93.72）小于 `cv3w128` 自身的标准差（0.49），二者在精度上应视为相当；两者的差别主要在稳定性（`ctx_ca` 更稳）与部署（`cv3w128` 算子图更规整）。把 `cv3w128` 与 `ctx_ca` 叠加没有带来增益，FP 由 41 增至 54，表现为过容量。

### 6.2　Part I 消融（`--fast`，20% 训练批次）

**检测头与算子替换。** 官方三头基线 `78.64%`（3 种子均值），去掉 `P5` 保留 `P3/P4` 为 `79.09%`，仅留 `P3` 并注入 `P2→P3` 特征为 `79.49%`，`Lite-Stage5` 为 `79.33%`，`PConv` 为 `77.35%`（Eager 延迟反而增至 7.29 ms），`RepConv` 为 `78.07%`；这些变体的 $<16$ px 召回均停留在 67.9%–68.8%。直接把检测头前移到 `P2` 后（seed 42）`mAP@0.5` 升至 81.17%，$<16$ px 召回为 72.54%。

**损失、VFL、Mosaic 与 $g_{\rm cls}$ 敏感度（seed 42）。**

**表 5　损失与分类增益消融（`test` 集）**

| 配置 | `test` m50 / m50:95 | `P@0.25` | `<16px` 召回 | TP / FP / FN | `cls_low` / `box_offset` | 结论 |
|---|---:|---:|---:|---|---|---|
| `p2_lite5`（`cls=0.5`） | 81.17 / 51.46 | 92.21% | 72.54% | 1134 / 92 / — | — | 基准 |
| 降低 Mosaic（`m0` / `m50`） | 78.79 / 78.59 | — | — | — | — | Mosaic 不可削弱 |
| VFL 系列（`clsplus`、`nwd_vfl`、`allin`） | 78.36–80.79 | 43.5–48.6% | 79.8–83.6% | FP = 1,367–1,619 | — | 单类 P2 稀疏栅格上误检崩溃 |
| + NWD，`cls=0.5` | 84.36 / 52.21 | 93.22% | 76.95% | 1196 / 87 / 305 | 198 / 13 | `cls` 过弱 |
| + NWD，`cls=1.0` | 84.96 / 53.06 | 93.01% | 78.22% | 1211 / 91 / 290 | 186 / 10 | |
| **+ NWD，`cls=2.0`** | **88.35 / 55.72** | **94.73%** | 82.54% | 1277 / **71** / 224 | — / **9** | 取值点 |
| + NWD，`cls=3.0` | 89.05 / 55.24 | 94.14% | 84.32% | 1302 / 81 / 199 | 114 / 12 | 召回继续升，FP 回升 |
| + NWD，`cls=4.0` | **90.41 / 56.09** | 93.20% | **86.53%** | 1329 / 97 / 172 | 83 / 18 | FP 与框偏移明显上升 |

![图 4　cls_gain 敏感度曲线](./figures/fig4_cls_sensitivity_curve.png)

**图 4　$g_{\rm cls}$ 敏感度与精度–定位权衡。**

需要说明的是，在 20% 快速训练下 `mAP@0.5` 与召回随 $g_{\rm cls}$ 增大而单调上升，$g_{\rm cls}=2.0$ 并不是 `mAP@0.5` 最高的点，而是 FP 最少（71）、`P@0.25` 最高（94.73%）、`box_offset` 最少（9）的折中点；继续增大会以更多误检与框偏移换取召回。本文所有全量实验沿用 $g_{\rm cls}=2.0$，没有在全量训练下重新扫描该超参数。VFL 的失败则与稀疏正样本下的软标签校准有关，不能推广到多类或密集目标场景。

**分类头与注意力变体（`--fast`）。** 输入端加入运动模糊使 `mAP@0.5` 下降 2.87 个百分点；前置局部对比度增强（LCE）或未做 `.detach()` 的框→分类交互会破坏定位回归；空间注意力 SAM 与无参的 SimAM 未带来增益；`MSContextDW+CoordAtt` 取得最高 $<16$ px 召回（83.39%）与最少 FN（214）。另一方面，`cv3w128` 在 `--fast` 下仅为 87.67%，在全量训练下却达到 94.20%（seed 42），说明容量更大的设计不宜仅凭快速训练结果取舍。

### 6.3　Part II（一）：分层物理剪枝

**表 6　双母体剪枝与 50 epoch 微调（`test` 集，百分数）**

| 母体 | 预设 | 剪后 Params / FLOPs | 零样本 m50 / m50:95 | 微调后 `val` m50 / m50:95 | 微调后 `test` m50 / m50:95 | `<16px` | TP / FP / FN |
|---|---|---|---|---|---|---:|---|
| `ctx_ca` | `lite_p45` | 1.394M ($-58.2\%$) / 12.58G ($-31.9\%$) | 63.92 / 28.25 | 93.73 / 59.56 | 94.08 / 59.18 | **92.63** | **1403** / 84 / **98** |
| `ctx_ca` | `compact_p45` | 1.083M ($-67.5\%$) / 10.93G ($-40.8\%$) | 64.79 / 28.51 | 94.09 / 59.88 | 93.68 / 59.46 | 90.59 | 1378 / 71 / 123 |
| `ctx_ca` | `ultra_tiny` | 0.763M ($-77.1\%$) / 9.81G ($-46.9\%$) | 64.40 / 28.42 | 93.78 / 59.56 | 94.52 / 59.34 | 91.95 | 1396 / 70 / 105 |
| `cv3w128` | `compact_p45` | 1.097M ($-67.2\%$) / 11.73G ($-39.1\%$) | 40.44 / 16.87 | 94.10 / 60.24 | **94.92 / 60.68** | 91.36 | 1391 / **60** / 110 |
| `cv3w128` | `ultra_tiny` | 0.777M ($-76.8\%$) / 10.60G ($-45.0\%$) | 40.00 / 16.52 | **94.72 / 60.72** | 94.73 / 60.58 | 91.27 | 1393 / 69 / 108 |

观察如下。

1. **母体顺序在微调后发生反转。** 零样本阶段 `cv3w128` 剪后下降更多（约 40% 对 64%），但经 50 epoch 微调后，同档 `cv3w128` 的 `test mAP@50:95` 比 `ctx_ca` 高 1.22（`compact_p45`，60.68 vs 59.46）与 1.24（`ultra_tiny`，60.58 vs 59.34）个百分点，FP 也更少。一种可能的解释是浅层保护加上 128 通道分类头在深层被大幅裁剪时提供了更多余量，但本文未做针对性的因果消融。
2. **剪枝后的模型不低于未剪枝母体。** 剪去 Stage5 的 62.5%–75% 与 Stage4 的 50%–62.5% 并微调后，`cv3w128_compact_p45` 的 `val` 与 `test` `mAP@50:95` 分别为 60.24% 与 60.68%，高于母体的 59.82% 与 59.80%。我们倾向于认为这与 `Det_Fly` 单类、小目标占绝对多数、深层通道冗余有关，剪枝起到了结构正则化作用；但需要注意两点：其一，剪枝后的微调相当于对母体额外训练了 50 个 epoch，这一因素没有被单独控制；其二，`Det_Fly` 的标准划分存在同场景跨集泄漏（§7），“容量越小越好”在跨场景条件下不一定成立。

### 6.4　Part II（二）：掩膜知识蒸馏

**表 7　纯微调（FT）与蒸馏（KD）对照（`test` 集，百分数；E050 为第 50 epoch 训练损失）**

| 模型与模式 | Params / FLOPs | E050 `box/cls/dfl` | E050 `kd_feat/dfl/cls` | `val` m50 / m50:95 | `test` m50 / m50:95 | `<16px` | TP / FP / FN（`cls/no/weak/box/nms`） |
|---|---|---|---|---|---|---:|---|
| `ultra_tiny` FT | 0.777M / 10.60G | — | — | 94.72 / 60.72 | 94.73 / 60.58 | 91.27 | 1393 / 69 / 108（58/20/15/11/4） |
| `ultra_tiny_kd` V1（掩膜在 softmax 内） | 0.777M / 10.60G | 0.7688/0.0228/0.8829 | 1.3280/0.0226/0.0820 | 93.49 / 59.63 | 94.59 / 60.53 | 91.19 | 1389 / 64 / 112（61/21/20/8/2） |
| **`ultra_tiny_kd` V2（掩膜在 softmax 外）** | 0.777M / 10.60G | **0.7238/0.0217/0.8696** | 0.0164/0.0134/0.0207 | 94.70 / 60.41 | **94.79 / 60.78** | **91.69** | 1396 / 74 / **105**（55/20/17/**7**/6） |
| `nano_p45` FT | 0.523M / 8.82G | 0.7632/0.0229/0.8827 | — | 94.58 / 60.03 | **94.62** / 59.95 | 91.19 | 1388 / 64 / 113（58/20/22/12/1） |
| `nano_p45_kd` V1 | 0.523M / 8.82G | 0.8128/0.0243/0.8963 | 1.3747/0.1095/0.0820 | 93.59 / 58.28 | 93.81 / 58.78 | 90.85 | 1384 / 67 / 117（55/24/22/12/4） |
| **`nano_p45_kd` V2** | 0.523M / 8.82G | **0.7546/0.0226/0.8786** | 0.0202/0.0380/0.0208 | 94.48 / **60.13** | 94.35 / **60.31** | 91.10 | **1389** / 68 / **112**（56/**18**/23/**9**/6） |

![图 6　蒸馏收敛与梯度量级诊断](./figures/fig6_distill_convergence.png)

**图 6　蒸馏收敛对照与各项损失量级。**

**(1) 掩膜位置决定蒸馏成败。** V1 把空间权重乘入 `softmax` 之前且缺乏均值归一化，特征蒸馏项 `kd_feat` 高达 1.33–1.37，压过检测主损失，`nano_p45_kd` 因此降到 58.78%，低于纯微调（59.95%）。把空间权重移到 `softmax` 之外并平衡各项增益后，`kd_feat` 回到 0.016–0.020，学生自身的 `box/cls/dfl` 损失低于纯微调（`nano_p45`：0.7546/0.0226/0.8786 vs 0.7632/0.0229/0.8827）。

**(2) 收益的幅度与性质。** V2 相对纯微调的提升主要体现在严格 IoU 指标与定位：`ultra_tiny` 的 `box_offset` 由 11 降到 7，`<16px` 召回由 91.27% 升至 91.69%，`mAP@50:95` 由 60.58% 升至 60.78%（+0.20）；`nano_p45` 的 `box_offset` 由 12 降到 9，`mAP@50:95` 由 59.95% 升至 60.31%（+0.36）。同时也有代价：`nano_p45_kd` 的 `mAP@0.5`（94.35%）略低于 FT（94.62%），`nms_conflict` 由 1 增到 6；`ultra_tiny_kd_V2` 的 FP 由 69 增到 74。**这些差异（0.2–0.4 个百分点）与 Part I 三种子的标准差（0.1–0.5）同量级，而 Part II 仅有单种子，因此 V2 相对 FT 的优势只能视为一致的趋势，不构成统计显著的结论**；相对确定的结论是 V1→V2 的修复消除了负蒸馏（`nano_p45`：+1.53 个百分点 `mAP@50:95`，同一单种子下该差异明显大于上述波动量级）。

### 6.5　TensorRT FP16 部署对齐与帕累托前沿

![图 5　压缩率—精度—TensorRT 吞吐帕累托曲线](./figures/fig5_pareto_compression_trt.png)

**图 5　(a) 压缩率与 `mAP@0.5`；(b) TensorRT FP16 吞吐与 `mAP@50:95` 的帕累托前沿（气泡大小为引擎体积）。**

**表 8　部署对齐结果（RTX 4090，$640\times640$，batch 1，`test` 集）**

| 模型 | Params | ONNX 节点 | TRT FP16 体积 | Torch FP32 (ms) | TRT FP16 `pipe` (FPS) | 加速比 | `mAP@0.5`（$\Delta$m50） | `mAP@50:95` | `<16px` | `min_cos_sim` |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| `YOLO11_official` | 11.715M | 484 | 26.56 MB | 8.2259 | 0.6809 ms (1468.7) | 12.08× | 87.34%（$-0.09$） | 54.18% | 77.20% | 0.999999991 |
| `ctx_ca` | 3.331M | 404 | 9.73 MB | 6.2611 | 0.6032 ms (1657.8) | 10.38× | 93.73%（$-0.17$） | 59.98% | 88.64% | 0.999999991 |
| `cv3w128` | 3.345M | 366 | 9.68 MB | 5.7715 | 0.5416 ms (1846.5) | 10.66× | 94.16%（$-0.04$） | 59.75% | 88.31% | 0.999999984 |
| `ctx_ca_ultra_tiny` | 0.763M | 404 | 4.36 MB | 6.2559 | 0.5720 ms (1748.3) | 10.94× | 94.52%（$-0.00$） | 59.36% | 91.95% | 0.999999979 |
| `cv3w128_compact_p45` | 1.097M | 366 | 5.16 MB | 5.7180 | 0.5005 ms (1998.2) | 11.43× | **94.92%**（$+0.00$） | 60.78% | 91.27% | 0.999999972 |
| `cv3w128_ultra_tiny` | 0.777M | 366 | 4.25 MB | 5.7038 | 0.5001 ms (1999.6) | 11.41× | 94.76%（$+0.02$） | 60.61% | 91.27% | 0.999999974 |
| **`ultra_tiny_kd_V2`** | 0.777M | 366 | 4.36 MB | 5.5735 | **0.4841 ms (2065.5)** | 11.51× | 94.78%（$-0.01$） | **60.87%** | **91.69%** | 0.999999978 |
| **`nano_p45_kd`** | **0.523M** | 366 | **3.97 MB** | 5.6313 | **0.4656 ms (2148.0)** | **12.10×** | 94.34%（$-0.01$） | 60.39% | 91.10% | 0.999999990 |

TensorRT FP16 与 PyTorch FP32 的输出余弦相似度均不低于 0.99999997，匹配框平均 IoU 为 0.993–0.998，`mAP@0.5` 转换漂移在 $-0.17$ 至 $+0.03$ 个百分点之间（剪枝与蒸馏主力模型 $|\Delta|\le0.02$），而 PyTorch 原生 FP16 的漂移为 $-0.23$ 至 $-0.49$ 个百分点且 Eager 下反而更慢（例如 `cv3w128`：5.77 ms 增至 6.93 ms）。与官方基线相比，`ultra_tiny_kd_V2` / `nano_p45_kd` 的参数分别减少 93.4% / 95.5%，引擎体积缩小 6.1× / 6.7×，吞吐提高 40.6% / 46.2%，`mAP@0.5` 高出 7.44 / 7.00 个百分点，`mAP@50:95` 高出 6.69 / 6.21 个百分点，$<16$ px 召回高出 14.49 / 13.90 个百分点。

Eager 延迟几乎不随剪枝下降（`cv3w128` 5.77 ms 到 `nano_p45_kd` 5.63 ms），被 Python 与 CUDA 的算子下发开销掩盖；只有进入 TensorRT 后才体现为 0.6809 → 0.5416 → 0.5005 → 0.4841 → 0.4656 ms 的逐级下降。ONNX 节点数（`ctx_ca` 404 对 `cv3w128` 366）与 TensorRT 延迟（0.6032 对 0.5416 ms）一致地说明坐标注意力的小算子带来了额外调度开销；但同时应注意这里的差距也混有通道宽度与融合方式的因素。

### 6.6　机理观察

1. **上下文门控的分化。** 对 `ctx_ca` 三个种子的权重检查显示，门控向量 `ctx_alpha` 均值稳定为正（0.1783 / 0.1856 / 0.1462），$53$–$62/64$ 个通道的增益为正，说明模型保留了多尺度上下文支路而非退化为单尺度卷积。
2. **剩余漏检的性质。** 在最好的蒸馏模型（`ultra_tiny_kd_V2`，FN=105）中仍有 20 个 `no_response` 与 55 个 `cls_low` 目标，集中在复杂背景序列 `seq_02`，这些目标在单帧图像上与背景几乎不可分，指向时序信息而非更大的单帧模型。

---

## 7　讨论与局限

1. **评测划分带来的同分布偏差。** `Det_Fly` 标准划分按帧随机切分，视频中相邻帧常同时落入训练、验证和测试集。我们对原图的人工检查（例如 `0100031.jpg` 与 `0100032.jpg` 背景几乎相同、仅无人机与行人位置略有移动）证实了这一点。因此本文报告的绝对指标是“同一批场景、不同帧”的同分布性能，所有模型（包括基线）都受益于这种重复背景；本文的相对比较（同一划分下各结构之间）仍然可比，但“超小模型不低于大模型”这一现象有可能部分源于背景重复，我们没有据此声称模型在未见场景上的泛化能力。基于场景聚类的无泄漏划分与相关压力测试已在内部实验记录中单独开展，未纳入本文。
2. **统计强度。** Part I 主对比使用三种子，Part II 的剪枝与蒸馏仅用 seed 42，且官方基线只有单次全量结果；0.2–0.4 个百分点量级的差异（KD 与 FT、`ctx_ca` 与 `cv3w128`）应视为趋势。补充多种子实验是后续的首要工作。
3. **超参数与母体因素的耦合。** $g_{\rm cls}=2.0$ 来自 20% 快速训练的敏感度曲线，没有在全量训练下重扫；剪枝后微调带来的额外 50 epoch 训练、母体（`ctx_ca` 与 `cv3w128`）的差异均未被单独控制。
4. **蒸馏配置。** 教师为同源的 `compact_p45`，增益系数 $(0.25,0.5,0.25)$ 与温度 $T=2$ 未做系统搜索；也未与从头训练的同结构学生做严格对比。
5. **部署范围。** 全部延迟在单张 RTX 4090 上测得；INT8 量化与嵌入式平台（如 Jetson）实测尚未完成，量化时应保持 `P2` 检测头末层与 `Sigmoid/Softmax` 的高精度以免截断 $<16$ px 的弱响应。

---

## 8　结论

针对低空远距离弱小无人机检测，本文通过检测头归因、漏检五分法与参数—算力审计，发现官方三头 YOLO11s 的 `P4/P5` 对本任务无贡献、单头 `P2` 之后的主要缺口在分类响应，且参数集中于低分辨率深层、算力集中于高分辨率框分支。基于这些观察，提出 `P2-Lite5` 单头网络与 CIoU+NWD、单类分类增益校准，给出 `ctx_ca` 与 `cv3w128` 两类分类头；提出保护浅层 $<16$ px 支路、重剪深层与 `Detect/cv2` 的泰勒物理剪枝；并设计空间权重位于 `softmax` 之外的掩膜 P2 蒸馏。在 `Det_Fly` 标准划分上，0.777M 与 0.523M 的模型在 TensorRT FP16 下分别达到 `mAP@0.5` 94.78% / 94.34%、`mAP@50:95` 60.87% / 60.39% 与 2,065.5 / 2,148.0 FPS，相对 11.715M 基线参数减少 93.4% / 95.5%。局限在于评测划分的同场景重复与 Part II 的单种子设置，后续将进行无泄漏跨场景验证、多种子统计、INT8 量化以及引入时序信息以处理单帧不可分的目标。

---

## 致谢与数据/代码可用性

实验数据集为公开的 `Det_Fly`[11]。全部训练、剪枝、蒸馏、导出与分析脚本及各次运行的日志、汇总表见 <https://github.com/ShakeWeLy/weakModelZoo>（分支 `yolo11`，`experiments/detection/project2_2612`）。

## 参考文献

[1] G. Jocher and J. Qiu. Ultralytics YOLO11. Software, 2024. https://github.com/ultralytics/ultralytics
[2] J. Wang, C. Xu, W. Yang, and L. Yu. A Normalized Gaussian Wasserstein Distance for Tiny Object Detection. arXiv:2110.13389, 2021.
[3] C. Feng, Y. Zhong, Y. Gao, M. R. Scott, and W. Huang. TOOD: Task-aligned One-stage Object Detection. In *ICCV*, 2021.
[4] X. Li, W. Wang, L. Wu, S. Chen, X. Hu, J. Li, J. Tang, and J. Yang. Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection. In *NeurIPS*, 2020.
[5] Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, and D. Ren. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. In *AAAI*, 2020.
[6] H. Zhang, Y. Wang, F. Dayoub, and N. Sünderhauf. VarifocalNet: An IoU-aware Dense Object Detector. In *CVPR*, 2021.
[7] Q. Hou, D. Zhou, and J. Feng. Coordinate Attention for Efficient Mobile Network Design. In *CVPR*, 2021.
[8] C. Shu, Y. Liu, J. Gao, Z. Yan, and C. Shen. Channel-wise Knowledge Distillation for Dense Prediction. In *ICCV*, 2021.
[9] P. Molchanov, A. Mallya, S. Tyree, I. Frosio, and J. Kautz. Importance Estimation for Neural Network Pruning. In *CVPR*, 2019.
[10] G. Hinton, O. Vinyals, and J. Dean. Distilling the Knowledge in a Neural Network. arXiv:1503.02531, 2015.
[11] Y. Zheng, Z. Chen, D. Lv, Z. Li, Z. Lan, and S. Zhao. Air-to-Air Visual Detection of Micro-UAVs: An Experimental Evaluation of Deep Learning. *IEEE Robotics and Automation Letters*, 6(2), 2021.
[12] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie. Feature Pyramid Networks for Object Detection. In *CVPR*, 2017.
[13] X. Yu, Y. Gong, N. Jiang, Q. Ye, and Z. Han. Scale Match for Tiny Person Detection. In *WACV*, 2020.
[14] R. Sunkara and T. Luo. No More Strided Convolutions or Pooling: A New CNN Building Block for Low-Resolution Images and Small Objects. In *ECML PKDD*, 2022.
[15] Z. Liu, J. Li, Z. Shen, G. Huang, S. Yan, and C. Zhang. Learning Efficient Convolutional Networks through Network Slimming. In *ICCV*, 2017.

> 参考文献的作者、卷期与页码请在投稿前按目标期刊模板逐条核对。

## 附录 A　关键超参数与复现入口

| 项 | 取值 |
|---|---|
| 输入 / batch / 优化器 | $640\times640$ / 16 / SGD（动量 0.937，wd $5\times10^{-4}$），线性衰减至 $0.01\times$ |
| Part I 训练 | 100 epoch，lr 0.01，warmup 3，EMA（decay 0.9999，tau 2000），梯度裁剪 10，最后 10 epoch 关闭 Mosaic |
| 损失 | $7.5\cdot(\mathrm{CIoU}+\mathrm{NWD})$ + $2.0\cdot$BCE + $1.5\cdot$DFL；NWD $w=0.5,C=12$；TAL top-k 10，$\alpha=0.5,\beta=6$ |
| 剪枝 | Taylor1，校准 16 批 × 8，round_to 8，min_ch 16，微调 50 epoch，lr 0.002 |
| 蒸馏 | $(\lambda_{\rm feat},\lambda_{\rm dfl},\lambda_{\rm cls})=(0.25,0.5,0.25)$，$T=2$，$w_{\rm fg}/w_{\rm bg}=4.0/0.5$，前景/难负背景分类权重 4.0/2.0，阈值 0.05 |
| 导出 | ONNX opset 17，TensorRT 10.7.0.post1 FP16，RTX 4090 |

复现入口脚本（均位于 `experiments/detection/project2_2612/`）：`train.py`（Part I）、`prune.py` 与 `run_part2_step2_prune.sh`（剪枝）、`distill.py` 与 `run_part2_step3_distill.sh`（蒸馏）、`export.py`、`analyze_export.py` 与 `run_part2_step1_export.sh`（导出与部署对齐）。
