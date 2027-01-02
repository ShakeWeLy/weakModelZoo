"""Unit tests for the #4 -> #1 -> #2 experiment queue."""

from __future__ import annotations

import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from baselines.run_yolo11n_p2_nwd import (  # noqa: E402
    bbox_nwd_xyxy,
    fix_single_head_assigner_stride,
    patch_v8_detection_loss_nwd,
    preflight_verify_nwd,
    replace_detect_cv3_with_std_conv,
    restore_model_runtime_attrs,
    share_detect_head_convs,
    slim_detect_cv2_channels,
    strip_model_runtime_attrs,
    write_random_fast_train_list,
)
from src.models.detection.YOLO.box import bbox_nwd  # noqa: E402
from trainer import build_model  # noqa: E402


def test_ultra_tiny_s0_and_scratch_configs() -> None:
    cfg_dir = PROJECT_DIR / "configs" / "models"
    expected = {
        "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0std_seed42.toml": ("std", 841_777),
        "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwres_seed42.toml": ("dw_res", 776_945),
        "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_s0dwlin_seed42.toml": ("dw_lin", 776_945),
        "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42.toml": ("dw", 776_945),
    }
    x = torch.zeros(1, 3, 640, 640)
    for fn, (mode, n_params) in expected.items():
        cfg = tomllib.loads((cfg_dir / fn).read_text(encoding="utf-8"))
        m = build_model(cfg, nc=1).eval()
        assert m.detect.cls_s0_mode == mode
        assert sum(p.numel() for p in m.parameters()) == n_params
        with torch.no_grad():
            out = m(x)
        preds = out[0] if isinstance(out, (tuple, list)) else out
        assert preds.shape == (1, 25600, 6)


def test_yolo11n_p2_cap256_yaml_valid() -> None:
    spec_path = PROJECT_DIR / "baselines" / "specs" / "yolo11n-p2-cap256.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert spec["nc"] == 1
    assert spec["scales"]["n"] == [0.50, 0.25, 256]
    assert len(spec["backbone"]) == 11
    assert len(spec["head"]) == 19
    assert spec["head"][-1][0] == [19, 22, 25, 28]


def test_bbox_nwd_xyxy_exact_parity() -> None:
    b1 = torch.tensor([[10.0, 20.0, 18.0, 28.0], [100.0, 120.0, 105.0, 126.0]])
    b2 = torch.tensor([[12.0, 21.0, 20.0, 29.0], [115.0, 125.0, 121.0, 132.0]])
    got = bbox_nwd_xyxy(b1, b2, constant=12.0)
    ref = bbox_nwd(b1, b2, xywh=False, constant=12.0)
    assert torch.allclose(got, ref, atol=1e-7)


def test_patch_v8_detection_loss_nwd_mock() -> None:
    # Minimal mock mirroring Ultralytics v8DetectionLoss / TaskAlignedAssigner / BboxLoss
    def fake_bbox_iou(b1: torch.Tensor, b2: torch.Tensor, xywh: bool = False, CIoU: bool = True) -> torch.Tensor:
        return torch.full((b1.shape[0], 1), 0.2, device=b1.device, dtype=b1.dtype)

    def fake_make_anchors(feats, stride, grid_cell_offset=0.5):
        ap = torch.zeros((4, 2))
        st = torch.tensor([[4.0], [4.0], [8.0], [8.0]])
        return ap, st

    loss_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou, make_anchors=fake_make_anchors)
    tal_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou)

    class MockAssigner:
        def iou_calculation(self, gt_bboxes: torch.Tensor, pd_bboxes: torch.Tensor) -> torch.Tensor:
            return torch.full((gt_bboxes.shape[0],), 0.1, dtype=gt_bboxes.dtype)

    class MockBboxLoss(nn.Module):
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
            iou = loss_mod.bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            return ((1.0 - iou) * weight).sum() / target_scores_sum, torch.tensor(0.0)

    class MockCrit:
        def __init__(self) -> None:
            self.stride = torch.tensor([4.0, 8.0])
            self.assigner = MockAssigner()
            self.bbox_loss = MockBboxLoss()

        def __call__(self, preds, batch):
            _ap, st = loss_mod.make_anchors(preds, self.stride, 0.5)
            # Pixel boxes: gt & pd offset by 4px on 8x8 box
            gt_px = torch.tensor([[10.0, 10.0, 18.0, 18.0], [20.0, 20.0, 28.0, 28.0]])
            pd_px = torch.tensor([[14.0, 10.0, 22.0, 18.0], [20.0, 20.0, 28.0, 28.0]])
            tal_sim = self.assigner.iou_calculation(gt_px, pd_px)
            # Grid boxes passed to bbox_loss (matching Ultralytics target_bboxes / stride_tensor)
            pred_b = torch.zeros((1, 4, 4), requires_grad=True)
            tgt_b = torch.zeros((1, 4, 4))
            pred_b_data = torch.cat((pd_px, pd_px), dim=0).unsqueeze(0) / st.unsqueeze(0)
            tgt_b_data = torch.cat((gt_px, gt_px), dim=0).unsqueeze(0) / st.unsqueeze(0)
            pred_b = pred_b_data.clone().detach().requires_grad_(True)
            tgt_b = tgt_b_data.clone()
            fg_mask = torch.tensor([[True, True, False, False]])
            scores = torch.ones((1, 4, 1))
            l_box, l_dfl = self.bbox_loss(None, pred_b, _ap, tgt_b, scores, torch.tensor(2.0), fg_mask)
            return l_box, torch.stack([l_box, tal_sim.mean(), l_dfl])

    # Vanilla check
    ref_c = MockCrit()
    _, ref_items = ref_c(None, None)

    # w=0.0 exact match
    c0 = MockCrit()
    patch_v8_detection_loss_nwd(c0, loss_mod=loss_mod, tal_mod=tal_mod, nwd_weight=0.0, nwd_c=12.0)
    _, items0 = c0(None, None)
    assert torch.allclose(ref_items, items0, atol=1e-7)

    # w=0.5 exact blend & active hooks + clean restore
    c5 = MockCrit()
    stats = patch_v8_detection_loss_nwd(c5, loss_mod=loss_mod, tal_mod=tal_mod, nwd_weight=0.5, nwd_c=12.0)
    l5, items5 = c5(None, None)
    assert stats["tal_calls"] == 1
    assert stats["box_calls"] == 1
    # Ensure globals were restored after __call__
    assert loss_mod.bbox_iou is fake_bbox_iou
    assert loss_mod.make_anchors is fake_make_anchors

    expected_nwd = bbox_nwd_xyxy(
        torch.tensor([[14.0, 10.0, 22.0, 18.0], [20.0, 20.0, 28.0, 28.0]]),
        torch.tensor([[10.0, 10.0, 18.0, 18.0], [20.0, 20.0, 28.0, 28.0]]),
        constant=12.0,
    )
    expected_box_loss = (1.0 - (0.5 * 0.2 + 0.5 * expected_nwd)).mean()
    expected_tal_mean = (0.5 * 0.1 + 0.5 * expected_nwd.squeeze(-1)).mean()
    assert torch.allclose(items5[0], expected_box_loss, atol=1e-6)
    assert torch.allclose(items5[1], expected_tal_mean, atol=1e-6)
    l5.backward()


def test_patch_v8_detection_loss_nwd_fallback_without_iou_calc() -> None:
    def fake_bbox_iou(b1: torch.Tensor, b2: torch.Tensor, xywh: bool = False, CIoU: bool = True) -> torch.Tensor:
        return torch.full((b1.shape[0], 1), 0.3, device=b1.device, dtype=b1.dtype)

    def fake_make_anchors(feats, stride, grid_cell_offset=0.5):
        return torch.zeros((1, 2)), torch.tensor([[4.0]])

    loss_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou, make_anchors=fake_make_anchors)
    tal_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou)

    class FallbackAssigner:
        def get_box_metrics(self, gt_px, pd_px):
            return tal_mod.bbox_iou(gt_px, pd_px, xywh=False, CIoU=True)

    class MockBboxLoss(nn.Module):
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
            iou = loss_mod.bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            return (1.0 - iou).mean(), torch.tensor(0.0)

    class MockCrit:
        def __init__(self) -> None:
            self.stride = torch.tensor([4.0])
            self.assigner = FallbackAssigner()
            self.bbox_loss = MockBboxLoss()

        def __call__(self, preds, batch):
            ap, st = loss_mod.make_anchors(preds, self.stride, 0.5)
            gt_px = torch.tensor([[10.0, 10.0, 18.0, 18.0]])
            pd_px = torch.tensor([[10.0, 10.0, 18.0, 18.0]])
            tal_sim = self.assigner.get_box_metrics(gt_px, pd_px)
            lb, _ = self.bbox_loss(None, pd_px.unsqueeze(0) / st.unsqueeze(0), ap, gt_px.unsqueeze(0) / st.unsqueeze(0), torch.ones((1, 1, 1)), torch.tensor(1.0), torch.tensor([[True]]))
            return lb + tal_sim.mean()

    c = MockCrit()
    stats = patch_v8_detection_loss_nwd(c, loss_mod=loss_mod, tal_mod=tal_mod, nwd_weight=0.5, nwd_c=12.0)
    val = c(None, None)
    assert stats["tal_calls"] == 1 and stats["box_calls"] == 1
    assert tal_mod.bbox_iou is fake_bbox_iou
    # Identical boxes => NWD=1.0 => box_sim=0.65 (loss=0.35), tal_sim=0.65 => sum=1.00
    assert torch.allclose(val, torch.tensor(1.0), atol=1e-5)


def test_official_p2_only_yamls_valid() -> None:
    specs_dir = PROJECT_DIR / "baselines" / "specs"
    for fn, exp_s5, exp_l19 in [
        ("yolo11n-p2-only.yaml", 1024, 128),
        ("yolo11n-p2-only-lite5.yaml", 512, 128),
        ("yolo11n-p2-only-lite5-w64.yaml", 512, 256),
    ]:
        spec = yaml.safe_load((specs_dir / fn).read_text(encoding="utf-8"))
        assert spec["nc"] == 1
        assert spec["scales"]["n"] == [0.50, 0.25, 1024]
        assert len(spec["backbone"]) == 11
        assert spec["backbone"][7][3][0] == exp_s5
        assert spec["backbone"][10][3][0] == exp_s5
        assert len(spec["head"]) == 10
        assert spec["head"][8][3][0] == exp_l19
        assert spec["head"][-1][0] == [19]


def test_replace_detect_cv3_with_std_conv() -> None:
    class FakeConv(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, g: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.bn(self.conv(x)))

    class FakeDetect(nn.Module):
        def __init__(self, ch: list[int], nc: int = 1) -> None:
            super().__init__()
            c3 = max(ch[0], min(nc, 100))
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(FakeConv(x, x, 3, g=x), FakeConv(x, c3, 1)),
                    nn.Sequential(FakeConv(c3, c3, 3, g=c3), FakeConv(c3, c3, 1)),
                    nn.Conv2d(c3, nc, 1),
                )
                for x in ch
            )
            with torch.no_grad():
                for head_seq in self.cv3:
                    head_seq[2].bias.fill_(-5.123)

    class FakeModel(nn.Module):
        def __init__(self, ch: list[int]) -> None:
            super().__init__()
            self.model = nn.ModuleList([nn.Identity(), FakeDetect(ch)])

    m = FakeModel([32])
    final_bias_before = m.model[-1].cv3[0][2].bias.clone()
    info = replace_detect_cv3_with_std_conv(m, FakeConv)
    assert info["heads_replaced"] == 1
    assert info["cv3_params_before"] == 2913
    assert info["cv3_params_after"] == 18593
    assert info["delta"] == 15680
    # Final 1x1 logit layer & bias preserved
    assert torch.allclose(m.model[-1].cv3[0][2].bias, final_bias_before)
    # Forward & backward work
    x = torch.randn(2, 32, 16, 16)
    out = m.model[-1].cv3[0](x)
    assert out.shape == (2, 1, 16, 16)
    out.sum().backward()
    assert m.model[-1].cv3[0][0].conv.groups == 1
    assert m.model[-1].cv3[0][1].conv.groups == 1

    # Also verify 2-head P2+P3 [32, 64] (c3=32) for #11 yolo11n_p23_lite5_clsstd
    m2 = FakeModel([32, 64])
    info2 = replace_detect_cv3_with_std_conv(m2, FakeConv)
    assert info2["heads_replaced"] == 2
    assert m2.model[-1].cv3[0](torch.randn(2, 32, 16, 16)).shape == (2, 1, 16, 16)
    assert m2.model[-1].cv3[1](torch.randn(2, 64, 8, 8)).shape == (2, 1, 8, 8)
    assert m2.model[-1].cv3[1][0].conv.in_channels == 64
    assert m2.model[-1].cv3[1][0].conv.out_channels == 32
    assert m2.model[-1].cv3[1][0].conv.groups == 1
    assert m.model[-1].cv3[0][0].bn.eps == pytest.approx(1e-3)
    assert m.model[-1].cv3[0][0].bn.momentum == pytest.approx(0.03)


def test_single_head_stride_guard_and_runtime_attr_strip() -> None:
    import pickle

    # list / tuple / 1D tensor all padded without mutating criterion.stride
    for st_in, exp_out in [([4.0], [4.0, 4.0]), ((4.0,), (4.0, 4.0)), (torch.tensor([4.0]), torch.tensor([4.0, 4.0]))]:
        assigner = types.SimpleNamespace(stride=st_in)
        crit = types.SimpleNamespace(stride=torch.tensor([4.0]), assigner=assigner)
        assert fix_single_head_assigner_stride(crit) is True
        if torch.is_tensor(exp_out):
            assert torch.equal(assigner.stride, exp_out)
        else:
            assert assigner.stride == exp_out
        assert crit.stride.numel() == 1

    # multi-head untouched
    mh_crit = types.SimpleNamespace(assigner=types.SimpleNamespace(stride=[4.0, 8.0, 16.0, 32.0]))
    assert fix_single_head_assigner_stride(mh_crit) is False
    assert mh_crit.assigner.stride == [4.0, 8.0, 16.0, 32.0]

    # unpicklable local closure stripped before pickle & restored afterwards
    mod = nn.Linear(4, 2)
    def _local_closure():
        return 1
    mod.init_criterion = _local_closure
    saved = strip_model_runtime_attrs(mod, ("init_criterion", "criterion"))
    raw = pickle.dumps(mod)
    assert len(raw) > 0
    assert "init_criterion" not in mod.__dict__
    restore_model_runtime_attrs(mod, saved)
    assert mod.init_criterion is _local_closure


def test_write_random_fast_train_list(tmp_path: Path) -> None:
    img_dir = tmp_path / "data" / "images" / "train"
    lbl_dir = tmp_path / "data" / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for i in range(50):
        stem = f"01{i:05d}"
        (img_dir / f"{stem}.jpg").write_bytes(b"")
        (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.05 0.05\n", encoding="utf-8")  # 32px
    for i in range(50):
        stem = f"02{i:05d}"
        (img_dir / f"{stem}.jpg").write_bytes(b"")
        (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.015 0.015\n", encoding="utf-8")  # 9.6px (<16px)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    out1.mkdir(); out2.mkdir()
    p1, s1 = write_random_fast_train_list(tmp_path / "data", out1, fraction=0.2, seed=42, img_size=640)
    p2, s2 = write_random_fast_train_list(tmp_path / "data", out2, fraction=0.2, seed=42, img_size=640)
    lines1 = p1.read_text(encoding="utf-8").splitlines()
    lines2 = p2.read_text(encoding="utf-8").splitlines()
    assert lines1 == lines2  # deterministic
    assert len(lines1) == 20
    assert s1["picked_images"] == 20 and s1["total_images"] == 100
    assert set(s1["prefix_counts"].keys()) == {"01", "02"}  # not a biased prefix slice!
    assert s1["boxes"] == 20
    assert s1["tiny_max_lt16_pct"] == pytest.approx(100.0 * s1["prefix_counts"]["02"] / 20.0, abs=0.02)
    assert s1["txt_path"] == str(p1) and s2["prefix_counts"] == s1["prefix_counts"]


@pytest.mark.parametrize("return_dict", [True, False])
def test_preflight_verify_nwd_dict_and_tensor_items(return_dict: bool) -> None:
    def fake_bbox_iou(b1: torch.Tensor, b2: torch.Tensor, xywh: bool = False, CIoU: bool = True) -> torch.Tensor:
        return torch.full((b1.shape[0], 1), 0.2, device=b1.device, dtype=b1.dtype)

    def fake_make_anchors(feats, stride, grid_cell_offset=0.5):
        return torch.zeros((1, 2)), torch.tensor([[4.0]])

    loss_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou, make_anchors=fake_make_anchors)
    tal_mod = types.SimpleNamespace(bbox_iou=fake_bbox_iou)

    class MockAssigner:
        def __init__(self) -> None:
            self.stride = [4.0]

        def iou_calculation(self, gt_bboxes: torch.Tensor, pd_bboxes: torch.Tensor) -> torch.Tensor:
            return torch.full((gt_bboxes.shape[0],), 0.1, dtype=gt_bboxes.dtype)

    class MockBboxLoss(nn.Module):
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
            iou = loss_mod.bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            return (1.0 - iou).mean(), torch.tensor(0.0)

    class MockCrit:
        def __init__(self, _model) -> None:
            self.stride = torch.tensor([4.0])
            self.assigner = MockAssigner()
            self.bbox_loss = MockBboxLoss()
            self.shape = None
            self.anchor_points = None
            self.stride_tensor = None

        def __call__(self, preds, batch):
            # Mirror Ultralytics v8DetectionLoss: make_anchors is ONLY called when shape changes!
            if self.shape != preds.shape:
                self.anchor_points, self.stride_tensor = loss_mod.make_anchors(preds, self.stride, 0.5)
                self.shape = preds.shape
            ap, st = self.anchor_points, self.stride_tensor
            gt_px = torch.tensor([[10.0, 10.0, 18.0, 18.0]])
            pd_px = torch.tensor([[14.0, 10.0, 22.0, 18.0]])
            _ = self.assigner.iou_calculation(gt_px, pd_px)
            lb, ld = self.bbox_loss(
                None,
                pd_px.unsqueeze(0) / st[0:1].unsqueeze(0),
                ap,
                gt_px.unsqueeze(0) / st[0:1].unsqueeze(0),
                torch.ones((1, 1, 1)),
                torch.tensor(1.0),
                torch.tensor([[True]]),
            )
            total = lb * preds.sum() * 0.0 + lb
            items = {"box_loss": lb.detach(), "cls_loss": torch.tensor(0.5), "dfl_loss": ld.detach()} if return_dict else torch.stack([lb.detach(), torch.tensor(0.5), ld.detach()])
            return total, items

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Conv2d(3, 1, 1)
            self.args = {"box": 7.5}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.p(x)

    m = TinyModel()
    preflight_verify_nwd(m, MockCrit, loss_mod, tal_mod, nwd_weight=0.5, nwd_c=12.0)
    assert isinstance(m.args, dict)


def test_step2_yamls_parse_and_forward_simulation() -> None:
    """Simulate Ultralytics parse_model + _predict_once on all specs (incl. Focus/SPD 3-input Concat)."""
    from src.models.detection.YOLO.common import Conv, SPPF
    from src.models.detection.YOLO.yolo11_common import C2PSA, C3k2, SPDConv
    from src.models.detection.YOLO.yolov8 import make_divisible

    class SimConcat(nn.Module):
        def __init__(self, dimension: int = 1) -> None:
            super().__init__()
            self.d = dimension

        def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(xs, self.d)

    class SimDetect(nn.Module):
        def __init__(self, nc: int, ch: list[int]) -> None:
            super().__init__()
            self.nc = nc
            self.ch = list(ch)
            self.proj = nn.ModuleList([nn.Conv2d(c, nc + 4, 1) for c in ch])

        def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [p(x) for p, x in zip(self.proj, xs)]

    def build_and_run(spec_name: str) -> tuple[list[tuple[int, ...]], list[int]]:
        spec_p = PROJECT_DIR / "baselines" / "specs" / spec_name
        assert spec_p.stem.startswith("yolo11n-"), f"Filename must keep yolo11n- prefix for scale 'n': {spec_name}"
        d = yaml.safe_load(spec_p.read_text(encoding="utf-8"))
        depth, width, max_ch = d["scales"]["n"]
        nc = int(d["nc"])
        ch: list[int] = [3]
        layers = nn.ModuleList()
        save: set[int] = set()

        for i, (f, n, m_name, raw_args) in enumerate(d["backbone"] + d["head"]):
            args = [nc if a == "nc" else (None if a == "None" else a) for a in raw_args]
            n_rep = max(round(n * depth), 1) if n > 1 else n
            if m_name == "Conv":
                c1 = ch[f]
                c2 = make_divisible(min(args[0], max_ch) * width, 8)
                mod: nn.Module = Conv(c1, c2, *args[1:])
            elif m_name == "Focus":
                c1 = ch[f]
                c2 = make_divisible(min(args[0], max_ch) * width, 8)
                k = args[1] if len(args) > 1 else 1
                # Ultralytics Focus(c1, c2, k=3) is operator-identical to SPDConv(c1, c2, k=3)
                mod = SPDConv(c1, c2, k=k)
            elif m_name == "C3k2":
                c1 = ch[f]
                c2 = make_divisible(min(args[0], max_ch) * width, 8)
                c3k = bool(args[1]) if len(args) > 1 else False
                e = float(args[2]) if len(args) > 2 else 0.5
                mod = C3k2(c1, c2, n=n_rep, c3k=c3k, e=e)
            elif m_name == "SPPF":
                c1 = ch[f]
                c2 = make_divisible(min(args[0], max_ch) * width, 8)
                mod = SPPF(c1, c2, args[1])
            elif m_name == "C2PSA":
                c1 = ch[f]
                c2 = make_divisible(min(args[0], max_ch) * width, 8)
                assert c1 == c2
                mod = C2PSA(c1, n=n_rep)
            elif m_name == "nn.Upsample":
                c2 = ch[f]
                mod = nn.Upsample(size=args[0], scale_factor=args[1], mode=args[2])
            elif m_name == "Concat":
                c2 = sum(ch[x] for x in f)
                mod = SimConcat(args[0])
            elif m_name == "Detect":
                in_chs = [ch[x] for x in f]
                c2 = 0
                mod = SimDetect(args[0], in_chs)
            else:
                raise AssertionError(f"Unexpected module {m_name} in {spec_name}")

            mod.i = i  # type: ignore[attr-defined]
            mod.f = f  # type: ignore[attr-defined]
            f_list = [f] if isinstance(f, int) else list(f)
            save.update(x % i for x in f_list if x != -1)
            layers.append(mod)
            if i == 0:
                ch = []
            ch.append(c2)

        x: Any = torch.zeros(1, 3, 640, 640)
        y: list[Any] = []
        with torch.no_grad():
            for mod in layers:
                mf = mod.f  # type: ignore[attr-defined]
                mi = mod.i  # type: ignore[attr-defined]
                if mf != -1:
                    x = y[mf] if isinstance(mf, int) else [x if j == -1 else y[j] for j in mf]
                x = mod(x)
                y.append(x if mi in save else None)
        det_mod = layers[-1]
        assert isinstance(det_mod, SimDetect)
        return [tuple(t.shape) for t in x], det_mod.ch

    # 1) 4-head + Lite5: P2/4 (160), P3/8 (80), P4/16 (40), P5/32 (20) with Detect ch [32, 64, 128, 128]
    shapes_p2_l5, ch_p2_l5 = build_and_run("yolo11n-p2-lite5.yaml")
    assert ch_p2_l5 == [32, 64, 128, 128]
    assert shapes_p2_l5 == [(1, 5, 160, 160), (1, 5, 80, 80), (1, 5, 40, 40), (1, 5, 20, 20)]

    # 2) 2-head P2+P3 + Lite5: P2/4 (160), P3/8 (80) with Detect ch [32, 64]
    shapes_p23_l5, ch_p23_l5 = build_and_run("yolo11n-p23-lite5.yaml")
    assert ch_p23_l5 == [32, 64]
    assert shapes_p23_l5 == [(1, 5, 160, 160), (1, 5, 80, 80)]

    # 3) 3-head P3~P5 + P2->SPD(Focus)->P3: P3/8 (80), P4/16 (40), P5/32 (20) with Detect ch [64, 128, 256]
    shapes_spd, ch_spd = build_and_run("yolo11n-p2spd.yaml")
    assert ch_spd == [64, 128, 256]
    assert shapes_spd == [(1, 5, 80, 80), (1, 5, 40, 40), (1, 5, 20, 20)]

    # 4) 2-head P2+P3 + Lite5 + Neck P2 widened to 64ch (#12): Detect ch [64, 64]
    shapes_p23_w64, ch_p23_w64 = build_and_run("yolo11n-p23-lite5-w64.yaml")
    assert ch_p23_w64 == [64, 64]
    assert shapes_p23_w64 == [(1, 5, 160, 160), (1, 5, 80, 80)]


def test_real_ultralytics_preflight_all_specs() -> None:
    """Run real Ultralytics 8.4.x model build, cls_std replacement, and 2-batch cached NWD preflight."""
    pytest.importorskip("ultralytics")
    from ultralytics import YOLO
    from ultralytics.nn.modules.conv import Conv as ULConv
    from ultralytics.utils.loss import v8DetectionLoss
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal

    for sp in (
        "yolo11n-p2.yaml",
        "yolo11n-p2-only.yaml",
        "yolo11n-p2-only-lite5.yaml",
        "yolo11n-p2-lite5.yaml",
        "yolo11n-p23-lite5.yaml",
        "yolo11n-p23-lite5-w64.yaml",
        "yolo11n-p2spd.yaml",
    ):
        ym = YOLO(str(PROJECT_DIR / "baselines" / "specs" / sp))
        preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.5, nwd_c=12.0)
        replace_detect_cv3_with_std_conv(ym.model, ULConv)
        preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.5, nwd_c=12.0)


def test_share_detect_head_convs_real_ultralytics() -> None:
    """Verify P2/P3 shared-weight Std Detect head (tying, pickle, NWD preflight, and fuse)."""
    pytest.importorskip("ultralytics")
    import copy
    import pickle
    from ultralytics import YOLO
    from ultralytics.nn.modules.conv import Conv as ULConv
    from ultralytics.utils.loss import v8DetectionLoss
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal

    ym = YOLO(str(PROJECT_DIR / "baselines" / "specs" / "yolo11n-p23-lite5.yaml"))
    replace_detect_cv3_with_std_conv(ym.model, ULConv)
    before = sum(p.numel() for p in ym.model.parameters())
    info = share_detect_head_convs(ym.model, ULConv)
    after = sum(p.numel() for p in ym.model.parameters())
    assert info["heads_shared"] == 2
    assert before - after == 101_345
    assert info["model_unique_params_pre_fuse"] == after

    det = ym.model.model[-1]
    assert det.cv2[1][0][1].conv.weight is det.cv2[0][0].conv.weight
    assert det.cv2[1][1].conv.weight is det.cv2[0][1].conv.weight
    assert det.cv2[1][2].weight is det.cv2[0][2].weight
    assert det.cv3[1][0][1].conv.weight is det.cv3[0][0].conv.weight
    assert det.cv3[1][1].conv.weight is det.cv3[0][1].conv.weight
    assert det.cv3[1][2].weight is det.cv3[0][2].weight
    # Independent per-scale BN
    assert det.cv2[1][1].bn is not det.cv2[0][1].bn
    assert det.cv3[1][1].bn is not det.cv3[0][1].bn

    # deepcopy (EMA) & pickle (checkpoint save/load) preserve tying
    m_copy = pickle.loads(pickle.dumps(copy.deepcopy(ym.model)))
    assert m_copy.model[-1].cv2[1][1].conv.weight is m_copy.model[-1].cv2[0][1].conv.weight
    assert m_copy.model[-1].cv3[1][1].conv.weight is m_copy.model[-1].cv3[0][1].conv.weight

    # Full 2-batch cached NWD preflight + backward
    preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.25, nwd_c=12.0)

    # Fuse + eval forward at 640x640
    m_copy.eval().fuse()
    with torch.no_grad():
        out = m_copy(torch.zeros(1, 3, 640, 640))
    assert out[0].shape[0] == 1


def test_slim_detect_cv2_asymhead_real_ultralytics() -> None:
    """Verify #16 Asymmetric Task-Head (cls_std + slim cv2=32ch): params, bias_init, NWD preflight, fuse."""
    pytest.importorskip("ultralytics")
    from ultralytics import YOLO
    from ultralytics.nn.modules.conv import Conv as ULConv
    from ultralytics.utils.loss import v8DetectionLoss
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal

    ym = YOLO(str(PROJECT_DIR / "baselines" / "specs" / "yolo11n-p23-lite5.yaml"))
    replace_detect_cv3_with_std_conv(ym.model, ULConv)
    bias_before = ym.model.model[-1].cv2[0][2].bias.clone()
    before = sum(p.numel() for p in ym.model.parameters())
    info = slim_detect_cv2_channels(ym.model, ULConv, 32)
    after = sum(p.numel() for p in ym.model.parameters())
    assert info["heads_slimmed"] == 2 and info["box_c2"] == 32
    assert before - after > 85_000
    det = ym.model.model[-1]
    assert det.cv2[0][2].in_channels == 32 and det.cv2[0][2].out_channels == 64
    assert torch.allclose(det.cv2[0][2].bias, bias_before)
    preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.25, nwd_c=12.0)
    ym.model.eval().fuse()
    with torch.no_grad():
        out = ym.model(torch.zeros(1, 3, 640, 640))
    assert out[0].shape[0] == 1


@pytest.mark.parametrize(
    "variant,use_gate,use_scale,use_rep,use_sem",
    [
        ("17_base", False, False, False, False),
        ("17a_gate", True, False, False, False),
        ("17b_scale", False, True, False, False),
        ("17c_rep", False, False, True, False),
        ("17d_sem", False, False, False, True),
    ],
)
def test_dual_shared_17_variants_real_ultralytics(
    tmp_path: Path,
    variant: str,
    use_gate: bool,
    use_scale: bool,
    use_rep: bool,
    use_sem: bool,
) -> None:
    """Verify #17/#17a/#17b/#17c/#17d: tying, NWD preflight, best.pt save/reload, fuse, and ONNX export."""
    pytest.importorskip("ultralytics")
    import copy
    from ultralytics import YOLO
    from ultralytics.nn.modules.conv import RepConv as ULRepConv
    from ultralytics.utils.loss import v8DetectionLoss
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal
    from src.models.detection.YOLO.ultralytics_heads import (
        DualSharedDetect,
        SemanticGuidedConcat,
        install_dual_shared_detect,
        install_p2_semantic_gate,
    )

    ym = YOLO(str(PROJECT_DIR / "baselines" / "specs" / "yolo11n-p23-lite5.yaml"))
    if use_sem:
        g_info = install_p2_semantic_gate(ym.model)
        assert isinstance(ym.model.model[18], SemanticGuidedConcat)
        assert g_info["gate_params"] > 0
    d_info = install_dual_shared_detect(
        ym.model,
        c_mid=32,
        use_task_gate=use_gate,
        use_scale=use_scale,
        use_repconv=use_rep,
    )
    det = ym.model.model[-1]
    assert isinstance(det, DualSharedDetect)
    assert d_info["model_unique_params_pre_fuse"] < 870_000

    # Verify cross-scale weight tying & independent per-scale BN
    if use_rep:
        assert isinstance(det.shared_stem[0], ULRepConv)
        assert det.shared_stem[1].conv1.conv.weight is det.shared_stem[0].conv1.conv.weight
        assert det.shared_stem[1].conv2.conv.weight is det.shared_stem[0].conv2.conv.weight
        assert det.shared_stem[1].bn is not det.shared_stem[0].bn
        assert det.cv2[1][0].conv1.conv.weight is det.cv2[0][0].conv1.conv.weight
        assert det.cv3[1][0].conv1.conv.weight is det.cv3[0][0].conv1.conv.weight
    else:
        assert det.shared_stem[1].conv.weight is det.shared_stem[0].conv.weight
        assert det.shared_stem[1].bn is not det.shared_stem[0].bn
        assert det.cv2[1][0].conv.weight is det.cv2[0][0].conv.weight
        assert det.cv3[1][0].conv.weight is det.cv3[0][0].conv.weight
    assert det.cv2[1][1].weight is det.cv2[0][1].weight
    assert det.cv3[1][1].weight is det.cv3[0][1].weight

    # Full 2-batch cached NWD preflight + backward
    preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.25, nwd_c=12.0)

    # Simulate Ultralytics best.pt checkpoint save (.half()) -> YOLO(best.pt) reload -> fuse -> 640x640 forward
    pt_path = tmp_path / f"{variant}_best.pt"
    torch.save({"model": copy.deepcopy(ym.model).eval().half()}, pt_path)
    reloaded = YOLO(str(pt_path))
    m_fused = reloaded.model.float().eval().fuse()
    if use_rep:
        assert hasattr(m_fused.model[-1].shared_stem[0], "conv")
        assert not hasattr(m_fused.model[-1].shared_stem[0], "conv1")
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        out = m_fused(x)
    assert out[0].shape == (1, 5, 32000)

    # Verify ONNX export works cleanly on fused deploy model
    m_fused.model[-1].export = True
    onnx_path = tmp_path / f"{variant}.onnx"
    torch.onnx.export(m_fused, x, str(onnx_path), opset_version=17, input_names=["images"], output_names=["output0"])
    assert onnx_path.is_file() and onnx_path.stat().st_size > 100_000


@pytest.mark.parametrize(
    "spec_name",
    [
        "yolo11n-p23-trunc5.yaml",
        "yolo11n-p23-adown-s596.yaml",
        "yolo11n-p23-scdown-noc2psa.yaml",
    ],
)
def test_18abc_deep_stage_lightweight_specs_real_ultralytics(tmp_path: Path, spec_name: str) -> None:
    """Verify #18a/#18b/#18c with DualSharedDetect+TaskGate: NWD preflight, best.pt reload, fuse, ONNX."""
    pytest.importorskip("ultralytics")
    import copy
    from ultralytics import YOLO
    from ultralytics.utils.loss import v8DetectionLoss
    import ultralytics.utils.loss as ul_loss
    import ultralytics.utils.tal as ul_tal
    from src.models.detection.YOLO.ultralytics_heads import DualSharedDetect, install_dual_shared_detect

    ym = YOLO(str(PROJECT_DIR / "baselines" / "specs" / spec_name))
    info = install_dual_shared_detect(ym.model, c_mid=32, use_task_gate=True)
    assert isinstance(ym.model.model[-1], DualSharedDetect)
    assert info["model_unique_params_pre_fuse"] < 620_000

    preflight_verify_nwd(ym.model, v8DetectionLoss, ul_loss, ul_tal, nwd_weight=0.25, nwd_c=12.0)

    pt_path = tmp_path / f"{spec_name}.pt"
    torch.save({"model": copy.deepcopy(ym.model).eval().half()}, pt_path)
    reloaded = YOLO(str(pt_path))
    m_fused = reloaded.model.float().eval().fuse()
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        out = m_fused(x)
    assert out[0].shape == (1, 5, 32000)

    m_fused.model[-1].export = True
    onnx_path = tmp_path / f"{spec_name}.onnx"
    torch.onnx.export(m_fused, x, str(onnx_path), opset_version=17, input_names=["images"], output_names=["output0"])
    assert onnx_path.is_file() and onnx_path.stat().st_size > 100_000
