"""Part II Step 1 导出入口：加载 run 的 checkpoint，导出 ONNX 并构建 TensorRT 引擎，附带数值与速度校验。

用法（仓库根目录执行）::

    python experiments/detection/project2_2612/export.py <run_dir> [--checkpoint best]

路径约定：
- 默认输出目录严格镜像 ``runs/``：将 ``run_dir`` 中的 ``runs`` 目录替换为 ``exports``，
  例如 ``experiments/detection/project2_2612/runs/<Model>/<Run>``
  → ``experiments/detection/project2_2612/exports/<Model>/<Run>``。
- 可通过 ``--output-dir`` 显式覆盖。

产物清单（``<export_dir>/``）：
- ``best.onnx``（或 ``<ckpt>.onnx``）：静态形状 ``[1,3,S,S]`` opset 17 ONNX，单输出 ``[1,N,5+nc]``；
- ``best_fp16.engine`` / ``best_fp32.engine``：TensorRT 10.x/8.x 引擎；
- ``ref.npz``：固定种子参考输入与 PyTorch CPU/CUDA 输出；
- ``_ort_check.json``：onnxruntime 数值校验结果；
- ``report.json`` 与 ``README.md``：机器/人类可读导出汇总报告。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parent  # experiments/detection/project2_2612
_ROOT = PROJECT_DIR.parents[2]                 # 仓库根（src.*）
for _p in (str(PROJECT_DIR), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.models.detection.YOLO.yolo11_common import PSABlockLegacy, fuse_repconv  # noqa: E402
from trainer.models import build_model  # noqa: E402
from trainer.recorder import RunRecorder, read_json  # noqa: E402

WARM = 30
EAGER_N = 100
PIPE_N = 200


def resolve_export_dir(run_dir: Path, output_dir: Path | None = None) -> Path:
    """将 ``runs/.../<run>``、``prunes/.../<run>`` 或 ``distills/.../<run>`` 镜像映射为 ``exports/.../<run>``。"""
    if output_dir is not None:
        return output_dir.expanduser().resolve()
    resolved = run_dir.expanduser().resolve()
    parts = list(resolved.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] in ("runs", "prunes", "distills"):
            parts[idx] = "exports"
            return Path(*parts)
    return (PROJECT_DIR / "exports" / resolved.name).resolve()


def _trt_torch_dtype(trt: Any, dtype: Any) -> torch.dtype:
    """TensorRT DataType → torch.dtype。"""
    return {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.bool: torch.bool,
    }[dtype]


# onnxruntime 校验子进程代码：只依赖 numpy + onnxruntime（兼容独立 venv 绕开 numpy 2 ABI 冲突）
_ORT_CHECK = r"""
import json, sys, time
import numpy as np
import onnxruntime as ort

onnx_path, npz_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
warm = int(sys.argv[4]) if len(sys.argv) > 4 else 10
iters = int(sys.argv[5]) if len(sys.argv) > 5 else 30

data = np.load(npz_path)
x, ref = data["input"], data["ref"]
providers = ["CPUExecutionProvider"]
sess = ort.InferenceSession(onnx_path, providers=providers)
inp = sess.get_inputs()[0]
got = sess.run(None, {inp.name: x})[0]

for _ in range(warm):
    sess.run(None, {inp.name: x})
t0 = time.perf_counter()
for _ in range(iters):
    sess.run(None, {inp.name: x})
cpu_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)

diff = np.abs(got - ref)
err = float(diff.max())
peak = float(np.abs(ref).max())
ref_flat = ref.reshape(-1).astype(np.float64)
got_flat = got.reshape(-1).astype(np.float64)
denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(got_flat))
cos_sim = float(np.dot(ref_flat, got_flat) / denom) if denom > 1e-12 else 1.0
res = {
    "status": "ok",
    "ort_version": ort.__version__,
    "providers": sess.get_providers(),
    "input_name": inp.name,
    "output_shape": [int(v) for v in got.shape],
    "max_abs_err": err,
    "max_abs_value": peak,
    "rel": err / max(peak, 1e-12),
    "mean_abs_err": float(diff.mean()),
    "cos_sim": cos_sim,
    "row_close_frac": float(np.isclose(got, ref, rtol=1e-3, atol=1e-3).all(axis=-1).mean()),
    "cpu_latency_ms": cpu_ms,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
"""


class DecodeOnly(nn.Module):
    """仅导出解码后的检测输出 ``output=(B,N,5+nc)``，丢掉内部特征 dict/list。"""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.model(x)
        return out


def _maybe_adapt_legacy_c2psa(model: nn.Module, state_dict: dict[str, Any]) -> bool:
    is_legacy = any(".psa1.attention." in k or ".psa2.attention." in k for k in state_dict)
    if not is_legacy:
        return False
    stage5 = getattr(getattr(model, "backbone", None), "stage5", None)
    c2psa = stage5[3] if stage5 is not None and len(stage5) > 3 else None
    if c2psa is not None and hasattr(c2psa, "psa1") and hasattr(c2psa, "psa2"):
        c1 = c2psa.cv1.block[0].in_channels
        c2psa.psa1 = PSABlockLegacy(c1 // 2)
        c2psa.psa2 = PSABlockLegacy(c1 // 2)
    return True


def load_run(
    run_dir: Path,
    ckpt_kind: str,
    *,
    fuse: bool = True,
) -> tuple[dict[str, Any], nn.Module, dict[str, Any], Path]:
    """按 eval.py 同源链路重建模型并加载 checkpoint 权重（兼容 legacy C2PSA 与 RepConv 融合）。"""
    rec = RunRecorder.open(run_dir.expanduser().resolve())
    cfg = rec.load_config()
    ckpt_path = rec.checkpoints_dir / f"{ckpt_kind}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(cfg, int(ckpt["nc"]))
    _maybe_adapt_legacy_c2psa(model, ckpt["model"])
    model.load_state_dict(ckpt["model"])
    if fuse:
        fuse_repconv(model)
    model.eval()
    return cfg, model, ckpt, ckpt_path


def summarize_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    """解析 ONNX 图元信息与算子频次分布，定位 TRT/INT8 潜在敏感算子。"""
    import onnx

    graph = onnx.load(str(onnx_path))
    op_counts = Counter(node.op_type for node in graph.graph.node)
    conv_groups: Counter[str] = Counter()
    for node in graph.graph.node:
        if node.op_type == "Conv":
            attrs = {a.name: a for a in node.attribute}
            group = int(attrs["group"].i) if "group" in attrs else 1
            dilations = list(attrs["dilations"].ints) if "dilations" in attrs else [1, 1]
            tag = "standard"
            if group > 1 and any(d > 1 for d in dilations):
                tag = "dw_dilated"
            elif group > 1:
                tag = "depthwise_or_group"
            elif any(d > 1 for d in dilations):
                tag = "dilated"
            conv_groups[tag] += 1

    sensitive_ops = {
        op: int(op_counts[op])
        for op in ("Resize", "ReduceMean", "Split", "Transpose", "Sigmoid", "HardSigmoid", "HardSwish", "Softmax", "Pow")
        if op_counts[op] > 0
    }
    return {
        "ir_version": int(graph.ir_version),
        "opset_imports": [int(o.version) for o in graph.opset_import],
        "num_nodes": len(graph.graph.node),
        "num_initializers": len(graph.graph.initializer),
        "op_counts": dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "conv_breakdown": dict(conv_groups),
        "sensitive_ops": sensitive_ops,
    }


def export_onnx(model: nn.Module, x: torch.Tensor, path: Path, opset: int) -> dict[str, Any]:
    """导出静态 ONNX 并执行 ``onnx.checker.check_model`` 校验，返回图元信息。"""
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            str(path),
            input_names=["images"],
            output_names=["output"],
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    model.eval()  # torch.onnx.export 结束后可能留下 training=True 状态，显式恢复 eval
    meta = summarize_onnx_graph(path)
    return {
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 2),
        "opset": opset,
        "checker": "ok",
        **meta,
    }


def verify_ort(
    onnx_path: Path,
    npz_path: Path,
    out_dir: Path,
    ort_python: Path,
    *,
    warm: int = 10,
    iters: int = 30,
) -> dict[str, Any]:
    """在独立 venv 子进程里用 onnxruntime 跑 ONNX，与 PyTorch CPU 参考对比。"""
    if not ort_python.exists():
        return {"status": "skipped", "reason": f"未找到 onnxruntime python: {ort_python}"}
    out_json = out_dir / "_ort_check.json"
    cmd = [
        str(ort_python),
        "-c",
        _ORT_CHECK,
        str(onnx_path),
        str(npz_path),
        str(out_json),
        str(warm),
        str(iters),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": "onnxruntime 校验超时(300s)"}
    if proc.returncode != 0 or not out_json.exists():
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
        return {"status": "error", "reason": " | ".join(tail) or f"rc={proc.returncode}"}
    res = json.loads(out_json.read_text(encoding="utf-8"))
    res["python"] = str(ort_python)
    return res


class TRTRunner:
    """预分配输入输出缓冲区，兼容 TensorRT 10.x ``execute_async_v3`` 零拷贝推理。"""

    def __init__(self, plan: bytes) -> None:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        self.trt = trt
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError("TensorRT 引擎反序列化失败")
        self.ctx = self.engine.create_execution_context()
        self.inputs: list[tuple[str, torch.Tensor]] = []
        self.outputs: list[tuple[str, torch.Tensor]] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            buf = torch.empty(
                shape,
                dtype=_trt_torch_dtype(trt, self.engine.get_tensor_dtype(name)),
                device="cuda",
            )
            self.ctx.set_tensor_address(name, buf.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((name, buf))
            else:
                self.outputs.append((name, buf))

    def set_input(self, x: torch.Tensor) -> None:
        self.inputs[0][1].copy_(x)

    def run(self) -> None:
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)

    def infer_gpu(self, x_gpu: torch.Tensor) -> torch.Tensor:
        """同步将输入拷入引擎缓冲并执行一次推理，返回 float32 GPU 张量副本。"""
        self.inputs[0][1].copy_(x_gpu)
        self.run()
        return self.outputs[0][1].float().clone()

    def outputs_cpu(self) -> torch.Tensor:
        return self.outputs[0][1].float().cpu()


def build_engine(onnx_path: Path, fp16: bool, plan_path: Path, workspace_gb: int = 4) -> bytes:
    """从 ONNX 解析网络并序列化构建 TensorRT FP16/FP32 引擎。"""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败：\n" + "\n".join(errs))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb) << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT 引擎构建返回 None")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_bytes(bytes(plan))
    print(
        f"   构建 {'FP16' if fp16 else 'FP32'} 引擎 {time.time() - t0:.1f}s，"
        f"{plan_path.stat().st_size / 1e6:.2f} MB -> {plan_path.name}",
        flush=True,
    )
    return bytes(plan)


def sync_stats(fn, n: int = EAGER_N) -> dict[str, float]:
    """用 CUDA Event 逐次同步测量 GPU kernel 延迟均值/中位/P95。"""
    ts: list[float] = []
    for _ in range(n):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(float(s.elapsed_time(e)))
    arr = np.asarray(ts, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def pipe_ms(fn, n: int = PIPE_N) -> float:
    """连续流式发射测平均吞吐延迟（ms/frame）。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return float((time.perf_counter() - t0) * 1000.0 / max(n, 1))


def tensor_parity(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
    """对比两个预测张量的最大误差、平均误差、相对误差、余弦相似度及行一致率。"""
    ref_f = ref.float()
    got_f = got.float()
    diff = (ref_f - got_f).abs()
    err = float(diff.max())
    peak = float(ref_f.abs().max())
    r_flat = ref_f.reshape(-1).double()
    g_flat = got_f.reshape(-1).double()
    denom = float(r_flat.norm() * g_flat.norm())
    cos_sim = float(torch.dot(r_flat, g_flat) / denom) if denom > 1e-12 else 1.0
    return {
        "max_abs_err": err,
        "max_abs_value": peak,
        "rel": err / max(peak, 1e-12),
        "mean_abs_err": float(diff.mean()),
        "cos_sim": cos_sim,
        "row_close_frac": float(
            torch.isclose(got_f, ref_f, rtol=1e-2, atol=1e-2).all(dim=-1).float().mean()
        ),
    }


def _default_ort_python() -> Path:
    venv_ort = Path.home() / "envs" / "ort_verify" / "bin" / "python"
    return venv_ort if venv_ort.exists() else Path(sys.executable)


def _write_readme(out_dir: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# 导出产物说明：{Path(report['run_dir']).name}",
        "",
        f"> 生成目录：`{out_dir}`  ",
        f"> 原训练目录：`{report['run_dir']}`",
        "",
        "## 1. 模型元信息",
        f"- 架构：`{report['model_cfg'].get('display_name') or report['model_cfg'].get('arch')}`",
        f"- 权重：`{Path(report['checkpoint']).name}`（epoch {report.get('checkpoint_epoch')}，val mAP@50:95={report.get('best_map50_95')}）",
        f"- 参数量：`{report['params_m']} M` | 输入：`{report['onnx'].get('input_shape')}` | 输出：`{report['onnx'].get('output_shape')}`",
        f"- ONNX：`{Path(report['onnx']['path']).name}`（{report['onnx']['size_mb']} MB，opset={report['onnx']['opset']}，节点={report['onnx']['num_nodes']}）",
        "",
        "## 2. 后端校验与耗时对比",
        "| 后端 | 体积 (MB) | max_abs_err | rel_err | row_close | Eager 中位 (ms) | 流水线 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tc = report.get("torch_cuda") or {}
    if tc:
        lines.append(
            f"| PyTorch CUDA FP32 | — | 0 | 0 | 1.0000 | {tc['eager_sync_ms']:.3f} | {tc['pipe_ms']:.3f} |"
        )
    ort = report.get("ort") or {}
    if ort.get("status") == "ok":
        lines.append(
            f"| ONNXRuntime CPU ({ort.get('ort_version')}) | {report['onnx']['size_mb']} | {ort['max_abs_err']:.3e} | {ort['rel']:.2e} | {ort['row_close_frac']:.4f} | CPU {ort.get('cpu_latency_ms', 0):.2f} | — |"
        )
    trt = report.get("trt") or {}
    for prec in ("fp32", "fp16"):
        if isinstance(trt.get(prec), dict) and "accuracy" in trt[prec]:
            t = trt[prec]
            acc = t["accuracy"]
            lines.append(
                f"| TensorRT {prec.upper()} | {t['size_mb']} | {acc['max_abs_err']:.3e} | {acc['rel']:.2e} | {acc['row_close_frac']:.4f} | {t['eager_sync_ms']:.3f} | {t['pipe_ms']:.3f} |"
            )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 run 的 ONNX 与 TensorRT 引擎（输出到 exports/ 镜像目录）")
    parser.add_argument("run_dir", type=Path, help="run 目录（含 config.yaml 与 checkpoints/）")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"], help="加载哪个 checkpoint")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    parser.add_argument("--engines", default="fp16,fp32", help="要构建的引擎精度，逗号分隔；空串表示不构建")
    parser.add_argument("--skip-engine", action="store_true", help="只导出 ONNX，不构建 TensorRT 引擎")
    parser.add_argument("--reuse-onnx", action="store_true", help="ONNX 已存在时跳过重导出（仍校验 ONNX）")
    parser.add_argument("--reuse-engine", action="store_true", help="引擎文件已存在时直接复用，跳过重复构建")
    parser.add_argument("--seed", type=int, default=42, help="校验输入的随机种子")
    parser.add_argument("--workspace-gb", type=int, default=4, help="TensorRT 构建工作空间 (GB)")
    parser.add_argument("--no-fuse", action="store_true", help="跳过 RepConv 推理分支融合")
    parser.add_argument("--output-dir", type=Path, default=None, help="显式指定输出目录（默认将 runs 替换为 exports）")
    parser.add_argument(
        "--ort-python",
        type=Path,
        default=_default_ort_python(),
        help="带可用 onnxruntime 的 python（默认自动探测 ~/envs/ort_verify/bin/python，否则回退当前 python）",
    )
    return parser.parse_args()


def export_run(args: argparse.Namespace) -> Path:
    t_start = time.time()
    run_dir = args.run_dir.expanduser().resolve()
    out_dir = resolve_export_dir(run_dir, args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"== 加载 {run_dir.name} ({args.checkpoint}) → {out_dir}", flush=True)
    cfg, model, ckpt, ckpt_path = load_run(run_dir, args.checkpoint, fuse=not args.no_fuse)
    nc = int(ckpt["nc"])
    names = list(ckpt["names"])
    img_size = int(ckpt["img_size"])
    summary = read_json(run_dir / "summary.json")
    report: dict[str, Any] = {
        "run_dir": str(run_dir),
        "export_dir": str(out_dir),
        "checkpoint": str(ckpt_path),
        "checkpoint_kind": args.checkpoint,
        "checkpoint_epoch": ckpt.get("epoch"),
        "model_cfg": cfg["model"],
        "nc": nc,
        "names": names,
        "img_size": img_size,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "best_map50_95": summary.get("best_map50_95"),
        "eval_summary": summary.get("eval"),
    }
    print(
        f"   nc={nc} img_size={img_size} params={report['params_m']}M best mAP50-95={report['best_map50_95']}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    x_cpu = torch.rand(1, 3, img_size, img_size)
    model.cpu()
    with torch.no_grad():
        ref_cpu, _ = model(x_cpu)
    out_shape = list(ref_cpu.shape)
    print(f"   PyTorch(CPU) 输出 shape={out_shape}", flush=True)

    onnx_path = out_dir / f"{args.checkpoint}.onnx"
    if args.reuse_onnx and onnx_path.is_file():
        import onnx

        onnx.checker.check_model(onnx.load(str(onnx_path)))
        exported = {
            "path": str(onnx_path),
            "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
            "opset": args.opset,
            "checker": "ok",
            **summarize_onnx_graph(onnx_path),
        }
        print(f"== 复用 ONNX {onnx_path.name} ({exported['size_mb']} MB, nodes={exported['num_nodes']})", flush=True)
    else:
        print(f"== 导出 ONNX opset={args.opset} → {onnx_path}", flush=True)
        exported = export_onnx(DecodeOnly(model), x_cpu, onnx_path, args.opset)
        print(f"   checker OK，{exported['size_mb']} MB，nodes={exported['num_nodes']}，sensitive={exported['sensitive_ops']}", flush=True)
    exported["input_shape"] = [1, 3, img_size, img_size]
    exported["output_shape"] = out_shape
    report["onnx"] = exported

    npz_path = out_dir / "ref.npz"
    np.savez(npz_path, input=x_cpu.numpy(), ref=ref_cpu.numpy())

    print("== onnxruntime 校验", flush=True)
    report["ort"] = verify_ort(onnx_path, npz_path, out_dir, args.ort_python)
    if report["ort"].get("status") == "ok":
        r = report["ort"]
        print(
            f"   ort {r['ort_version']}：max_abs_err={r['max_abs_err']:.3e} "
            f"(rel {r['rel']:.2e}, cos={r['cos_sim']:.7f}, rows≈{r['row_close_frac']:.4f}, "
            f"cpu={r.get('cpu_latency_ms', 0):.2f}ms)",
            flush=True,
        )
    else:
        print(f"   ort 校验 {report['ort'].get('status')}: {report['ort'].get('reason', '')}", flush=True)

    engines = [p.strip() for p in args.engines.split(",") if p.strip()] if not args.skip_engine else []
    if engines:
        print("== TensorRT 引擎构建与基准", flush=True)
        if not torch.cuda.is_available():
            report["trt"] = {"status": "skipped", "reason": "CUDA 不可用"}
        else:
            try:
                import tensorrt as trt
            except ImportError as exc:
                raise RuntimeError(
                    f"请求构建 TensorRT 引擎 {engines}，但当前环境未安装 tensorrt: {exc}"
                ) from exc

            report["trt_version"] = str(getattr(trt, "__version__", "unknown"))
            report["gpu_name"] = str(torch.cuda.get_device_name(0))
            device = torch.device("cuda")
            x_gpu = x_cpu.to(device)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            model.cuda()
            with torch.no_grad():
                ref_gpu, _ = model(x_gpu)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

            for _ in range(WARM):
                with torch.no_grad():
                    model(x_gpu)
            torch.cuda.synchronize()
            torch_eager = sync_stats(lambda: model(x_gpu))
            torch_pipe = pipe_ms(lambda: model(x_gpu))
            report["torch_cuda"] = {
                "eager_sync_ms": torch_eager["median_ms"],
                "eager_mean_ms": torch_eager["mean_ms"],
                "eager_std_ms": torch_eager["std_ms"],
                "eager_p95_ms": torch_eager["p95_ms"],
                "pipe_ms": torch_pipe,
            }
            print(
                f"   PyTorch(CUDA)：eager median={torch_eager['median_ms']:.3f} (p95={torch_eager['p95_ms']:.3f}) | "
                f"流水线={torch_pipe:.3f} ms",
                flush=True,
            )

            report["trt"] = {}
            for prec in engines:
                if prec not in ("fp16", "fp32"):
                    report["trt"][prec] = {"status": "skipped", "reason": f"未知精度 {prec}"}
                    continue
                plan_path = out_dir / f"{args.checkpoint}_{prec}.engine"
                t0 = time.time()
                if args.reuse_engine and plan_path.is_file():
                    plan = plan_path.read_bytes()
                    print(
                        f"   复用已有 {prec} 引擎 {plan_path.name} ({plan_path.stat().st_size / 1e6:.2f} MB)",
                        flush=True,
                    )
                else:
                    plan = build_engine(onnx_path, prec == "fp16", plan_path, workspace_gb=args.workspace_gb)
                runner = TRTRunner(plan)
                runner.set_input(x_gpu)
                runner.run()
                torch.cuda.synchronize()
                acc = tensor_parity(ref_gpu.cpu(), runner.outputs_cpu())
                for _ in range(WARM):
                    runner.run()
                torch.cuda.synchronize()
                trt_eager = sync_stats(runner.run)
                trt_pipe = pipe_ms(runner.run)
                report["trt"][prec] = {
                    "engine": str(plan_path),
                    "size_mb": round(plan_path.stat().st_size / 1e6, 2),
                    "build_seconds": round(time.time() - t0, 1),
                    "accuracy": acc,
                    "eager_sync_ms": trt_eager["median_ms"],
                    "eager_mean_ms": trt_eager["mean_ms"],
                    "eager_std_ms": trt_eager["std_ms"],
                    "eager_p95_ms": trt_eager["p95_ms"],
                    "pipe_ms": trt_pipe,
                    "speedup_vs_torch": round(torch_pipe / max(trt_pipe, 1e-6), 2),
                }
                print(
                    f"   TRT {prec.upper()}：eager={trt_eager['median_ms']:.3f}ms | pipe={trt_pipe:.3f}ms "
                    f"({report['trt'][prec]['speedup_vs_torch']:.2f}x) | max_abs_err={acc['max_abs_err']:.3e} "
                    f"(rel={acc['rel']:.2e}, cos={acc['cos_sim']:.7f})",
                    flush=True,
                )
                del runner
                torch.cuda.empty_cache()
            del model
            torch.cuda.empty_cache()

    report["seconds"] = round(time.time() - t_start, 1)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(out_dir, report)
    print(f"== 完成（{report['seconds']}s），报告：{report_path}", flush=True)
    return report_path


def main() -> int:
    export_run(parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
