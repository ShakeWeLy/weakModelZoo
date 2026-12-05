# `src.analysis`

跨项目复用的轻量分析原语。它不负责创建模型、读取数据集、决定分析哪些层或生成项目专属报告；这些部分留在 `experiments/<task>/<project>/`，以避免一个分析器承担所有职责。

## 收集中间特征

```python
from src.analysis import ActivationCollector

layers = {
    "backbone.stage3": None,  # 模块直接返回 Tensor
    "backbone": 0,             # 模块返回 tuple/list 时选第 0 项
    "detect": lambda out: out["feats"][0],  # 自定义选择逻辑
}

model.eval()
with ActivationCollector(model, layers) as capture:
    model(images)

p3 = capture.outputs["backbone.stage3"][0]  # 默认已 detach 并移到 CPU
```

`layers` 的 key 必须匹配 `model.named_modules()`。每次模块调用都会追加一个输出；按 batch 分析时可消费结果后调用 `capture.clear()`，避免持续占用内存。上下文退出时会移除 forward hooks。

## 计算通道与层级指标

```python
from src.analysis import (
    channel_similarity,
    channel_statistics,
    linear_cka,
    pooled_features,
    spatial_statistics,
)

stats = channel_statistics(p3)                         # mean/std/RMS/active_fraction
corr = channel_similarity(p3, method="pearson")        # [C, C]
cosine = channel_similarity(p3, method="cosine")
cka = linear_cka(pooled_features(p3), pooled_features(p4))
spatial = spatial_statistics(p3)  # 熵、覆盖率、Top 区域能量占比、响应中心、RMS 热图
```

模块级成本可直接对任意 `nn.Module` 调用：

```python
from src.analysis import count_parameters, measure_module_cost

params = count_parameters(model.backbone)
cost = measure_module_cost(model.backbone, (images,), runs=3, warmup=3, iterations=10)
```

参数量是精确统计；FLOPs 由 PyTorch Profiler 按支持的算子估算；延迟按独立预热/计时轮次报告均值和标准差。模块输入由调用方提供，因此同一函数可以分析 Backbone、Neck、Head 或任意子模块。

特征张量约定为 `[N, C, ...]`。通道相似度把 batch 和空间位置视作观测；`max_observations` 默认限制为 100,000 并确定性抽样。CKA 接收 `[samples, features]`，两层输入必须对应相同样本和顺序；`pooled_features` 对每个样本做全局空间平均。

`spatial_statistics` 专用于 `[N, C, H, W]` 特征图，以通道 RMS 构造空间能量图。归一化熵越低通常表示响应越集中；coverage 是能量达到单图最大值一半的位置比例；top-fraction energy 是能量最高的 10% 空间位置占总能量的比例。阈值可通过函数参数调整。

## 项目侧仍需实现

- 依项目选择模型模块名和输出 selector。
- 读取验证集、设置预处理，并决定按类别/目标尺寸/ROI 如何分组。
- 消费批次特征、保存项目需要的矩阵/报告或可视化。
- 对高相关通道做消融或裁剪，并用项目指标判断它们是否真的可移除。
