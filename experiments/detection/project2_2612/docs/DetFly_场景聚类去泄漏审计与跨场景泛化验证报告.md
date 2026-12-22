# Det_Fly 场景聚类去泄漏审计与跨场景泛化压力测试报告

> 日期：2026-12-22  
> 分支：`origin/yolo11`（工具链基线至 `61968d4` / `1402afc`）  
> 归档定位：**内部实验记录与泛化边界审计报告（不纳入主论文正文）**。原 `Det_Fly` 标准随机划分结果继续作为主论文与 Part I/II 公开基准对标口径；本报告专门用于解答“原数据集同视频泄漏有多严重、去掉泄漏后模型容量拐点与 P2/KD 真实泛化力如何”的工程验证问题。

---

## 一、实验动机与审计发现：为什么怀疑“高分里混有场景泄漏”？

在 Part II 将模型一路压缩至 `0.777M`（`ultra_tiny_kd_V2`, `test mAP@0.5=94.78%`）与 `0.523M`（`nano_p45_kd`, `test mAP@0.5=94.34%`）并持续反超 `3.345M` 基座后，对 [Det_Fly](file:///Users/imac/weakPython/weakModelZoo/data/Det_Fly) 任务特征与帧命名结构的复查暴露出两大事实：

1. **任务极端集中且单类低复杂度**：`nc = 1`（`drone`），以本地 `test`（1,501 张、1,501 框，`640×640` 口径）统计，`<16px` 占 **49.6%（744 个）**、`<32px` 占 **83.5%（1,253 个）**、中位数仅 **`16.0px`**、最大仅 `87.7px`。
2. **按帧随机划分导致 100% 同场景跨集泄漏**：
   * 抽查相邻编号可见：`0100031.jpg` 与 `0100032.jpg` 为几乎静止的同一块操场背景、`0200064.jpg` 与 `0200065.jpg` 为同一片黄昏山体街景，`val` 随机抽样中的 `0100377` / `0207118` 与 `test` 中的 `0100378` / `0207117` 亦仅差 1 帧。
   * 因此极有必要构建一份**完全禁止同一机位/场景跨 `train / val / test` 出现**的严格无泄漏数据集，做一次真泛化压力测试。

---

## 二、视觉场景聚类与人工合并：全集 10,001 张图实质仅 ~11 个物理场景

我们在完全独立于 YOLO11 代码的 `tools/` 目录下构建了场景聚类与两阶段切分工具（[scene_audit_split.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/tools/dataset_scene_split/scene_audit_split.py)、[run_det_fly_scene_review.sh](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/tools/dataset_scene_split/run_det_fly_scene_review.sh)、[run_det_fly_scene_split.sh](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/tools/dataset_scene_split/run_det_fly_scene_split.sh)，单元测试 [test_scene_audit_split.py](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/tests/tools/test_scene_audit_split.py) `4/4 passed`）。

### 1. Stage 1 全集聚类审计实测（`cos>=0.985, grad>=0.85, l1<=0.08`）
在服务器上对全部 **`10,001` 张图**（原 `train=7,000 / val=1,500 / test=1,501`）聚出 **27 个初始场景簇**（参见总览拼图 [_overview_p01.jpg](file:///Users/imac/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_j41zoyv99lhl22_771c/msg/file/2026-12/montages/_overview_p01.jpg) 与 [_overview_p02.jpg](file:///Users/imac/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_j41zoyv99lhl22_771c/msg/file/2026-12/montages/_overview_p02.jpg)）：
* **原划分泄漏率统计**：
  * 原 `val` 的 **`1,500 / 1,500`（100.0%）** 全部落在与原 `train` 相同的场景簇内；
  * 原 `test` 的 **`1,500 / 1,501`（99.93%）** 直接落在与原 `train` 相同的场景簇内；唯一落单的 `scene_026_n0001`（`test0101971.jpg`）经看图证实也是 `scene_009`（`train` 有 264 张）的同一校园机位偏移帧——即 **旧划分 `val` 与 `test` 几乎 100% 与 `train` 同机位同源**。

### 2. 人工复核合并：27 簇 → 11 个互不重样的物理大场景

逐一检查 `montages/` 中所有分簇图后，将同一机位不同仰角/焦段的分裂小簇合并，最终收敛为 **11 个独立物理场景**（合计 `10,001` 张）：

| 最终场景簇 | 合并前包含的子簇 | 合并后张数 | 场景内容描述 |
|---|---|---:|---|
| `scene_001_n1286` | `001` + `015` + `012` | 1,701 | 西侧山坡 + 山脚白楼（不同仰拍视角） |
| `scene_000_n1586` | `000`（独立） | 1,586 | 弯曲树路 + 大黑山坡 + 远景城区 |
| `scene_002_n1177` | `002` + `019` + `024` + `025` | 1,182 | 黄昏橙灰色云层纯天空 |
| `scene_005_n0792` | `005` + `011` | 1,126 | 红跑道蓝绿篮球场（低空近景 + 高空全景） |
| `scene_003_n0922` | `003` + `016` + `017` + `018` + `021..023` | 1,020 | 日落红日余晖连绵黑山谷地 |
| `scene_006_n0692` | `006` + `014` | 887 | 俯视绿色树林冠层（含标志性斜向林间路径） |
| `scene_004_n0806` | `004`（独立） | 806 | 傍晚城市马路 + 塔吊与山体剪影（含夜灯） |
| `scene_009_n0378` | `009` + `013` + `026` | 599 | 校园楼群方阵 + 圆锥山 + 公路 |
| `scene_007_n0380` | `007`（独立） | 380 | 俯拍低矮聚落建筑群 |
| `scene_008_n0378` | `008` + `020` | 379 | 干净蓝白渐变晴空 |
| `scene_010_n0335` | `010`（独立） | 335 | 深夜强灯光车流十字路口 |

---

## 三、Stage 2 无泄漏基准构造：域与难度均衡的 `6 / 2 / 3` 切分（`Det_Fly_SceneSplit`）

由于 11 个场景之间的识别难度差异极大（在旧集分析中，`scene_008` 晴空漏检率为 `0.0%`，而 `scene_010` 深夜强灯路口哪怕有泄漏时原版 YOLO11s 漏检率也高达 `55.8%`），纯按数量自动搜出的划分会犯“单场景 `test`”或“把全库仅有的两个夜灯城市域 `004` 与 `010` 全塞进 `test` 导致训练集零夜灯”的偏科问题。

为此我们在 `scene_audit_split.py` 中加入 `--explicit-assignment` 与 `--must-split-pairs` 约束，最终落盘 **跨集零场景重叠、域与难度均衡的 `6 / 2 / 3` 数据集**（`data/Det_Fly_SceneSplit`）：

| Split | 场景簇数量 | 包含场景 | 图片数（占比） | 目标数（`<16px` 占比） | 场景域覆盖 |
|---|---:|---|---:|---:|---|
| **`train`** | 6 | `001`, `004`, `002`, `003`, `005`, `006` | **6,722 (67.2%)** | 6,721 (**48.1%**) | 暗山 + **傍晚夜灯** + 云天 + 日落 + 操场 + 密林 |
| **`val`** | 2 | `000`, `007` | **1,966 (19.7%)** | 1,966 (**53.7%**) | 弯路暗山难样本 + 俯拍聚落建筑 |
| **`test`** | 3 | `010`, `009`, `008` | **1,313 (13.1%)** | 1,313 (**46.5%**) | **深夜强灯路口** + 复杂校园山体 + 渐变晴空 |

---

## 四、无泄漏跨场景 `--fast` 压力测试结果与诊断

通过独立队列脚本 [run_scene_split_benchmark.sh](file:///Users/imac/.gemini/antigravity/worktrees/weakModelZoo/weakModelZoo-fork-20261214-1441-e34a28de/experiments/detection/project2_2612/run_scene_split_benchmark.sh) 在 `Det_Fly_SceneSplit` 上**从零链路重新训练、Taylor1 剪枝与知识蒸馏**（基座 `100ep × 20% batch`，剪枝与蒸馏 `30ep × 20% batch`；结果完全隔离保存在 [scene_split](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/scene_split)），严禁复用旧泄漏数据集权重。

### 1. 七模型全梯队无泄漏实测汇总

*(注：`ultra_tiny_kd` 本地同步时刚完成 `val` 评估、`test` 评估与 `val` 检测头归因，未包含 `test` 侧 `head_analysis` 与 `fn_analysis`，其余 6 组产物完整。)*

| 模型 / 阶段 | Params(M) | FLOPs(G) | `val mAP@0.5` | `val mAP50-95` | `val <16px` | `test mAP@0.5` | `test mAP50-95` | `test P / R` | `test <16px` | `test TP / FN` (`cls_low / no_resp / weak / box`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `YOLO11_official` (`100ep fast`) | 11.715 | 22.94 | 36.20% | 18.39% | 34.94% | 54.20% | 25.52% | 76.51% / 51.10% | 35.94% | 646 / 667 (`267 / 239 / 131 / 28`) |
| `cv3w128` (`100ep fast`) | 3.345 | 19.27 | 55.41% | 28.48% | 49.70% | 59.97% | 26.74% | 81.56% / 55.90% | 45.54% | 735 / 578 (`262 / 235 / 52 / 18`) |
| `compact_p45` (`30ep fast`) | 1.097 | 11.73 | 59.38% | 30.08% | 55.20% | 60.79% | 27.16% | 87.68% / 56.89% | 49.60% | 788 / 525 (`191 / 243 / 55 / 30`) |
| `ultra_tiny` (`30ep fast`) | 0.777 | 10.60 | **61.25%** | **31.42%** | 57.58% | 61.59% | 28.72% | 80.25% / 57.88% | 49.41% | 772 / 541 (`236 / 218 / 51 / 28`) |
| `nano_p45_ft` (`30ep fast`) | 0.523 | 8.82 | 60.23% | 30.23% | **58.04%** | 59.28% | 27.41% | 76.26% / 57.50% | 45.54% | 739 / 574 (`248 / 233 / 59 / 26`) |
| `nano_p45_kd` (`30ep fast`) | 0.523 | 8.82 | 57.10% | 28.98% | 53.94% | **62.36%** | 28.41% | **88.57%** / 57.27% | **50.50%** | **798 / 515** (`208 / 237 / 41 / 21`) |
| `ultra_tiny_kd` (`30ep fast`) | 0.777 | 10.60 | 57.12% | 28.96% | 53.54% | 61.84% | **28.92%** | 86.81% / **58.64%** | *(未同步)* | *(未同步)* |

### 2. 核心发现与根因诊断

1. **去掉 100% 场景泄漏后，Part I + Part II 核心设计的相对优势不仅没有消失，反而明显放大**：
   * 在包含难样本弯路暗山（`scene_000`）的陌生 `val` 集上，原版 `YOLO11_official`（`11.715M`）跌至 **`36.20% mAP@0.5 / 18.39% mAP@50:95`**，而 `cv3w128` 达 `55.41%`（`+19.21%p`），`ultra_tiny` 更跃升至 **`61.25%`（较原版 `+25.05%p`）**，`<16px` 召回从 `34.94%` 提至 `57.58%`。
   * 在 `test` 上，原版为 `54.20%`（`<16px=35.94%`），`ultra_tiny / ultra_tiny_kd / nano_p45_kd` 稳定在 **`61.59% ~ 62.36%`**，`<16px` 最高 **`50.50%`**。证明 **`P2 + clsgain + NWD` 与削减深层语义冗余并不是靠背背景生效**，在完全陌生的机位下依然具有显著更高的特征保真与正则优势。
2. **终于在无泄漏集上观测到 `0.523M` 极限剪枝的容量下限，以及 KD 的救场效果**：
   * 纯微调组下，`nano_p45_ft`（`0.523M`）在陌生 `test` 出现明显退化（`mAP@0.5` 由 `ultra_tiny` 的 `61.59%` 跌至 `59.28%`，Precision 跌至 `76.26%`，`<16px` 由 `49.41%` 跌回 `45.54%`）。
   * 启用修复版三维蒸馏后，`nano_p45_kd` 把 `test mAP@0.5` 拉回 **`62.36%`**（`+3.08%p`），Precision 从 `76.26%` 飙升至 **`88.57%`**、`<16px` 回到 **`50.50%`**、FN 从 `574` 降至 `515`；而 `ultra_tiny_kd` 取得了全组最高 `test mAP@50:95`（`28.92%`）和最高 `Recall`（`58.64%`）。
   * *(受限于 `--fast` 20% 采样与仅 30ep，`compact_p45` Teacher 在 `val` 上本身仅收敛至 `59.38%`，致使两组 KD 在 `val` 上略低于纯微调 `3~4%p`。)*
3. **逐图漏检剖析（以 `nano_p45_kd` 为例，参见 [fn_summary.json](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/scene_split/distills/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd/2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd_seed42_fast_V1/fn_analysis/test_best/fn_summary.json) 与 [fn_cause_chart.png](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/scene_split/distills/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd/2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd_seed42_fast_V1/fn_analysis/test_best/fn_cause_chart.png)）**：
   * **`seq_01`（567 个目标，主要为晴空与校园仰拍）**：仅漏 **`9` 个（漏检率 1.59%）**，其中 `no_response / weak_both / box_offset` 全为 `0`；
   * **`seq_02`（746 个目标，集中对应 `scene_010` 深夜强灯与 `scene_009` 暗山）**：漏了 **`506` 个（漏检率 67.83%，占总漏检 98.3%）**（同组 `YOLO11_official` 在 `seq_02` 上高达 `631 / 746 = 84.6%`）；
   * **两大精确瓶颈**：
     1. **`no_response = 237`（46.0%，226 个 `<16px`）**：几乎全发生在 `scene_010` 深夜亮灯楼宇立面、斑马线与强光路灯前（[fn_gallery_no_response.png](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/scene_split/distills/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd/2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd_seed42_fast_V1/fn_analysis/test_best/fn_gallery_no_response.png)），`14~28px` 暗色目标融入陌生夜景立面背景；
     2. **`cls_low = 208`（40.4%，204 个 `<16px`）**：多发生在 `scene_009` 雾霾灰绿山脊前的 `6×3px ~ 8×2px` 微粒目标（[fn_gallery_cls_low.png](file:///Users/imac/weakPython/weakModelZoo/experiments/detection/project2_2612/scene_split/distills/YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd/2026-12-22_001_YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_prune_nano_p45_kd_seed42_fast_V1/fn_analysis/test_best/fn_gallery_cls_low.png)），**P2 已准确回归出边框（`IoU >= 0.5`），但 139 个（66.8%）置信度停在 `< 0.05`**，反映出仅靠 6 个训练场景且关闭 HSV 色度/亮度增强（`hsv_* = 0.0`）时，分类头面对陌生山坡色温产生明显域偏移。

---

## 五、工程定位与归档结论（不编入论文）

1. **项目结果结论不变**：主线仍采用原 `Det_Fly` 官方常规划分（与文献同跑道公平对比），验证了 `YOLO11_official -> cv3w128 -> compact_p45 -> ultra_tiny_kd_V2 / nano_p45_kd` 全链路压缩与 TRT 部署成效。
2. **本验证提供的边界认知**：
   * 在**固定园区/定点摄像头闭集监控场景**（背景机位重复度高）下，极限压缩模型（`0.523M~0.777M`）能凭借 P2 高分辨率与结构正则化以极低算力取得高召回高精确率；
   * 若未来要将该模型部署至**完全未知的户外夜间巡检/移动视角开放环境**，仅靠 `Det_Fly` 训练集中的 `6` 个场景远远不够，后续工程落地优先措施依次为：**① 跑全量 `FAST=0` 收敛基线；② 开启 `hsv_h/s/v` + `motion_blur` 域泛化增强并复测 `ctx_ca` 背景抑制；③ 采用目标 Copy-Paste 跨背景合成或引入 `DUT Anti-UAV` 等外部多场景数据集补充负背景与夜间光照多样性**。
