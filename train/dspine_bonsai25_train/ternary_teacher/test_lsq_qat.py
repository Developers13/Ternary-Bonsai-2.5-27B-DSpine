"""CPU tests for the LSQ QAT overlay (no red-line edits, no GPU).

Writes ``test_report_lsq_qat.txt`` (repo convention) and asserts the red-line
trainer files are byte-identical to their recorded SHAs.
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lsq_qat as lq  # noqa: E402

TRAINER = HERE.parent / "03_train_dspine.py"
EXPECTED_RED_LINE = {
    "03_train_dspine.py": "8f612b62f9290d6d9bb7f6983687721b249116cf9dbca9711ef88eed8bbb04ab",
    "dspine_3layer_prune/03_train_dspine_3l.py":
        "df4ac7aea7f9b97619a19f17301d6fd4775b9b5892e51d1b9b3850c5175feb32",
}
REPORT = HERE / "test_report_lsq_qat.txt"
RESULTS: list[str] = []


def load_trainer():
    spec = importlib.util.spec_from_file_location("train5l_test", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train5l_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def fresh_trainer():
    tr = load_trainer()
    lq.install(tr, lq.LsqConfig(verbose=False))
    return tr


def build_mlp(tr, hidden=128, inter=192):
    return tr.DraftMLP(hidden, inter)


def test_red_line_shas():
    got = lq.red_line_shas(HERE.parent)
    assert got == EXPECTED_RED_LINE, got
    print("PASS test_red_line_shas")


def test_init_and_quant(tr):
    mlp = build_mlp(tr)
    n, k = mlp.gate_proj.weight.shape
    assert mlp._lsq_rho_gate.shape == (n, k // 64), mlp._lsq_rho_gate.shape
    assert mlp._lsq_rho_gate.requires_grad and mlp._lsq_rho_gate.dtype == torch.float32
    assert int(mlp._lsq_ready.item()) == 0
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    out_off = mlp(x)
    ref_off = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    assert torch.equal(out_off, ref_off), "pre-QAT forward must equal red-line path"
    mlp.qat_active = True
    out_on = mlp(x)
    assert int(mlp._lsq_ready.item()) == 1
    w = mlp.gate_proj.weight
    rho = mlp._lsq_rho_gate
    assert torch.allclose(rho.detach(), lq._init_rho_(w, 64), atol=1e-6)
    wq = lq._fake_q4_lsq(w, rho, 64)
    ref = F.linear(F.silu(F.linear(x, wq)) * F.linear(x, lq._fake_q4_lsq(mlp.up_proj.weight, mlp._lsq_rho_up, 64)),
                   lq._fake_q4_lsq(mlp.down_proj.weight, mlp._lsq_rho_down, 64))
    assert torch.allclose(out_on.float(), ref.float(), atol=2e-2), (out_on - ref).abs().max()
    # deployed scales are binary16 words: dequant is exactly bf16(fp16(a) * code)
    a16 = lq._fp16_round(torch.exp(rho.detach()))
    codes = torch.clamp(torch.round(w.float().view(n, k // 64, 64) / a16.view(n, k // 64, 1)), -8, 7)
    expect = (codes * a16.view(n, k // 64, 1)).view(n, k).to(torch.bfloat16)
    assert torch.equal(wq, expect)
    assert codes.min() >= -8 and codes.max() <= 7
    print("PASS test_init_and_quant")


def test_gradients(tr):
    # one row, one 64-group; codes chosen away from rounding boundaries
    x_codes = torch.linspace(-7.5, 7.5, 64) + 0.13
    alpha = torch.tensor(0.2)
    a16 = lq._fp16_round(alpha)
    w = (x_codes * a16).view(1, 64).requires_grad_(True)
    rho = a16.log().reshape(1, 1).requires_grad_(True)
    c = torch.linspace(-1.0, 1.0, 64).view(1, 64)
    wq = lq._LsqQ4Fn.apply(w, rho, -8.0, 7.0, 64)
    (wq * c).sum().backward()
    assert torch.allclose(w.grad, c), w.grad  # STE
    q = torch.clamp(torch.round(x_codes), -8.0, 7.0)
    mask = (x_codes >= -8.0) & (x_codes <= 7.0)
    expect_rho = float(((c * (q - x_codes * mask)).sum() * a16))
    got = float(rho.grad)
    assert abs(got - expect_rho) <= 1e-4 * max(1.0, abs(expect_rho)), (got, expect_rho)
    mlp = build_mlp(tr)
    mlp.qat_active = True
    x = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    (mlp(x).float() ** 2).mean().backward()
    for name in ("gate", "up", "down"):
        g = getattr(mlp, f"{name}_proj").weight.grad
        r = getattr(mlp, f"_lsq_rho_{name}").grad
        assert g is not None and torch.isfinite(g.float()).all()
        assert r is not None and torch.isfinite(r).all() and r.abs().sum() > 0
    print("PASS test_gradients")


def test_load_state_filter(tr):
    dummy = nn.Module()
    dummy.w = nn.Parameter(torch.zeros(2))
    dummy._lsq_rho_x = nn.Parameter(torch.zeros(3))
    res = tr.DSpineTrainModel.load_state_dict(dummy, {"w": torch.ones(2)}, strict=False)
    assert res.missing_keys == [], res.missing_keys
    assert res.unexpected_keys == [], res.unexpected_keys

    # Multi-layer regression: clean BF16 init vs partial/incomplete LSQ checkpoint
    five = nn.Module()
    five.layers = nn.ModuleList([nn.Module() for _ in range(5)])
    for layer in five.layers:
        layer.mlp = build_mlp(tr)
    full_sd = {k: v.detach().clone() for k, v in five.state_dict().items()}

    # 1) Clean BF16 checkpoint (no _lsq_* keys) loads cleanly with strict=False
    bf16_sd = {k: v for k, v in full_sd.items() if "_lsq_" not in k}
    res_bf16 = tr.DSpineTrainModel.load_state_dict(five, bf16_sd, strict=False)
    assert res_bf16.missing_keys == [] and res_bf16.unexpected_keys == [], res_bf16

    # 2) LSQ checkpoint missing a single rho_down must be rejected
    miss_one = dict(full_sd)
    del miss_one["layers.2.mlp._lsq_rho_down"]
    res_one = tr.DSpineTrainModel.load_state_dict(five, miss_one, strict=False)
    assert res_one.missing_keys == ["layers.2.mlp._lsq_rho_down"], res_one

    # 3) LSQ checkpoint missing an entire layer's LSQ keys must report all 4 missing keys
    miss_layer = {k: v for k, v in full_sd.items() if not k.startswith("layers.4.mlp._lsq_")}
    res_layer = tr.DSpineTrainModel.load_state_dict(five, miss_layer, strict=False)
    assert sorted(res_layer.missing_keys) == [
        "layers.4.mlp._lsq_ready",
        "layers.4.mlp._lsq_rho_down",
        "layers.4.mlp._lsq_rho_gate",
        "layers.4.mlp._lsq_rho_up",
    ], res_layer

    # 4) Stray _lsq_* key in an LSQ checkpoint must surface in unexpected_keys
    stray_sd = dict(full_sd)
    stray_sd["layers.9.mlp._lsq_rho_gate"] = torch.zeros(1)
    res_stray = tr.DSpineTrainModel.load_state_dict(five, stray_sd, strict=False)
    assert res_stray.unexpected_keys == ["layers.9.mlp._lsq_rho_gate"], res_stray
    print("PASS test_load_state_filter")


def test_optimizer_hook(tr):
    mlp = build_mlp(tr)
    trainable = [p for p in mlp.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
    tr.get_cosine_schedule_with_warmup(opt, 1, 10)
    state = tr._LSQ
    assert state["opt"] is not None
    for grp in opt.param_groups:
        assert not any(getattr(p, "_lsq_alpha", False) for p in grp["params"])
    mlp.qat_active = True
    x = torch.randn(1, 3, 128, dtype=torch.bfloat16)
    before = mlp._lsq_rho_gate.detach().clone()
    (mlp(x).float() ** 2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert state["steps"] == 1
    assert mlp._lsq_rho_gate.grad is None
    assert not torch.equal(before, mlp._lsq_rho_gate.detach())
    print("PASS test_optimizer_hook")


def test_bake(tr):
    mlp = build_mlp(tr)
    mlp.qat_active = True
    _ = mlp(torch.randn(1, 2, 128, dtype=torch.bfloat16))
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        src.mkdir()
        sd = {k: v.detach().cpu() for k, v in mlp.state_dict().items()}
        save_file(sd, str(src / "model.safetensors"))
        (src / "config.json").write_text(json.dumps({"architectures": ["DSpineDraftModel"]}))
        stats = lq.bake_lsq_export(src, dst)
        assert stats["weights_baked"] == 3, stats
        assert stats["sidecar_scales"] == 3, stats
        assert stats["ready_layers"] == 1, stats
        out = load_file(str(dst / "model.safetensors"))
        assert not any("_lsq_" in k for k in out)
        side = load_file(str(dst / lq.SIDECAR))
        for key, rho_key in lq._WEIGHT_SUFFIX.items():
            k = next(k for k in out if k.endswith(key))
            rk = k[: -len(key)] + rho_key
            ref = lq._fake_q4_lsq(sd[k], sd[rk], 64)
            assert torch.equal(out[k], ref), k
            name = lq._logical_name(k)
            assert name in side, (name, list(side))
            assert side[name].dtype == torch.float16
            assert torch.equal(side[name].float(), lq._fp16_round(torch.exp(sd[rk].float())))
        assert (dst / "config.json").exists()
    # uninitialised scales must be refused
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        src.mkdir()
        save_file(mlp.state_dict(), str(src / "model.safetensors"))
        (src / "config.json").write_text("{}")
        sd = load_file(str(src / "model.safetensors"))
        sd["_lsq_ready"] = torch.zeros((), dtype=torch.int64)
        save_file(sd, str(src / "model.safetensors"))
        try:
            lq.bake_lsq_export(src, dst)
        except RuntimeError as exc:
            assert "_lsq_ready" in str(exc), exc
        else:
            raise AssertionError("bake accepted an uninitialised checkpoint")
    print("PASS test_bake")


def test_bake_full_model_layout(tr):
    """Regression for the real key layout: layers.N.mlp._lsq_ready / _lsq_rho_*."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        src.mkdir()
        sd = {"selected_prefix_bridge.out.weight": torch.zeros(4, dtype=torch.bfloat16)}
        n, k = 32, 128
        for layer in range(5):
            for proj in ("gate", "up", "down"):
                w = torch.randn(n, k, dtype=torch.bfloat16) * 0.02
                sd[f"layers.{layer}.mlp.{proj}_proj.weight"] = w
                rho = lq._init_rho_(w, 64)
                sd[f"layers.{layer}.mlp._lsq_rho_{proj}"] = rho
            sd[f"layers.{layer}.mlp._lsq_ready"] = torch.ones((), dtype=torch.int64)
        save_file(sd, str(src / "model.safetensors"))
        (src / "config.json").write_text("{}")
        stats = lq.bake_lsq_export(src, dst)
        assert stats["weights_baked"] == 15 and stats["ready_layers"] == 5, stats
        side = load_file(str(dst / lq.SIDECAR))
        assert "dspine/layers/4/mlp/down" in side and len(side) == 15
        def _assert_bake_fails(state_dict, needle: str, cfg_obj: dict | None = None) -> None:
            if cfg_obj is not None:
                (src / "config.json").write_text(json.dumps(cfg_obj))
            save_file(state_dict, str(src / "model.safetensors"))
            try:
                lq.bake_lsq_export(src, dst)
            except RuntimeError as exc:
                assert needle in str(exc), (needle, str(exc))
            else:
                raise AssertionError(f"bake unexpectedly succeeded (expected {needle!r})")

        # one unready layer must refuse the whole bake
        sd["layers.2.mlp._lsq_ready"] = torch.zeros((), dtype=torch.int64)
        _assert_bake_fails(sd, "layers.2.mlp._lsq_ready")

        # Restore layer 2 ready, then delete layer 4's LSQ keys (weights kept):
        # must fail both with {} config and with num_hidden_layers=5 config.
        sd["layers.2.mlp._lsq_ready"] = torch.ones((), dtype=torch.int64)
        no_l4_lsq = {k: v for k, v in sd.items() if not k.startswith("layers.4.mlp._lsq_")}
        for cfg_obj in ({}, {"num_hidden_layers": 5}):
            _assert_bake_fails(no_l4_lsq, "layers.4.mlp._lsq_", cfg_obj)

        # Deleting a single rho_down must fail
        miss_rho = dict(sd)
        del miss_rho["layers.0.mlp._lsq_rho_down"]
        _assert_bake_fails(miss_rho, "layers.0.mlp._lsq_rho_down")

        # Clean BF16 checkpoint (zero LSQ keys) must be refused by bake
        bf16_only = {k: v for k, v in sd.items() if "_lsq_" not in k}
        _assert_bake_fails(bf16_only, "incomplete LSQ checkpoint")

        # Missing layer 4 weights when config expects 5 layers must fail
        no_l4_all = {k: v for k, v in sd.items() if not k.startswith("layers.4.")}
        _assert_bake_fails(no_l4_all, "missing weights", {"num_hidden_layers": 5})

        # Single NaN element in master MLP weight (with all 5 ready & 15 scales valid)
        # must refuse bake and name the offending tensor without writing dst.
        nan_dst = Path(td) / "nan_dst"
        nan_mlp = {k: v.clone() for k, v in sd.items()}
        nan_mlp["layers.0.mlp.up_proj.weight"][0, 0] = float("nan")
        (src / "config.json").write_text(json.dumps({"num_hidden_layers": 5}))
        save_file(nan_mlp, str(src / "model.safetensors"))
        try:
            lq.bake_lsq_export(src, nan_dst)
        except RuntimeError as exc:
            assert "layers.0.mlp.up_proj.weight" in str(exc), exc
            assert not (nan_dst / "model.safetensors").exists()
        else:
            raise AssertionError("bake accepted master weight containing NaN")

        # Inf in non-MLP tensor must also fail bake
        inf_other = {k: v.clone() for k, v in sd.items()}
        inf_other["selected_prefix_bridge.out.weight"][0] = float("inf")
        _assert_bake_fails(inf_other, "selected_prefix_bridge.out.weight", {"num_hidden_layers": 5})
    print("PASS test_bake_full_model_layout")


def test_strip(tr):
    mlp = build_mlp(tr)
    mlp.qat_active = True
    _ = mlp(torch.randn(1, 2, 128, dtype=torch.bfloat16))
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        src.mkdir()
        sd = {k: v.detach().cpu() for k, v in mlp.state_dict().items()}
        save_file(sd, str(src / "model.safetensors"))
        (src / "config.json").write_text("{}")
        lq.strip_lsq_export(src, dst)
        out = load_file(str(dst / "model.safetensors"))
        assert not any("_lsq_" in k for k in out)
        assert torch.equal(out["gate_proj.weight"], sd["gate_proj.weight"])  # master weights untouched
        assert not (dst / lq.SIDECAR).exists()

        # Shared chunked finite check must also reject NaN in strip_lsq_export
        nan_sd = {k: v.clone() for k, v in sd.items()}
        nan_sd["gate_proj.weight"][-1, -1] = float("nan")
        save_file(nan_sd, str(src / "model.safetensors"))
        nan_dst = Path(td) / "nan_strip_dst"
        try:
            lq.strip_lsq_export(src, nan_dst)
        except RuntimeError as exc:
            assert "gate_proj.weight" in str(exc), exc
            assert not (nan_dst / "model.safetensors").exists()
        else:
            raise AssertionError("strip_lsq_export accepted master weight containing NaN")

        # Chunk boundary test for _assert_finite_tensor
        t_chunk = torch.zeros(25, dtype=torch.bfloat16)
        t_chunk[24] = float("inf")
        try:
            lq._assert_finite_tensor("chunk_test", t_chunk, src, chunk_elems=10)
        except RuntimeError as exc:
            assert "chunk_test" in str(exc), exc
        else:
            raise AssertionError("_assert_finite_tensor missed Inf past chunk boundary")
    print("PASS test_strip")


def test_progress_file(tr):
    mlp = build_mlp(tr)
    trainable = [p for p in mlp.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    tr.get_cosine_schedule_with_warmup(opt, 1, 10)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "progress.json"
        os.environ[lq.PROGRESS_ENV] = str(path)
        base_main = tr._LSQ["main_steps"]
        base_alpha = tr._LSQ["steps"]
        try:
            mlp.qat_active = True
            for _ in range(2):
                (mlp(torch.randn(1, 2, 128, dtype=torch.bfloat16)).float() ** 2).mean().backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            data = json.loads(path.read_text())
            assert data["main_steps"] - base_main == 2, data
            assert data["alpha_steps"] - base_alpha == 2, data
            assert isinstance(data.get("vram"), dict) and "peak_alloc_gib" in data["vram"], data
        finally:
            os.environ.pop(lq.PROGRESS_ENV, None)
    print("PASS test_progress_file")


def test_warmup_recompute(tr):
    # 2 epochs of 4,719 rows -> 1,180 steps, 2% warmup -> 23; clamped to 600 -> 12
    for total_str, ratio_str, orig_w, orig_t, exp_w, exp_t in (
        ("600", "0.02", 23, 1180, 12, 600),
        ("600", "", 23, 1180, 12, 600),
        ("3", "0.02", 29, 590, 3, 3),
    ):
        p = nn.Parameter(torch.ones(4))
        opt = torch.optim.SGD([p], lr=1.0)
        os.environ["LSQ_TOTAL_STEPS"] = total_str
        if ratio_str:
            os.environ["LSQ_WARMUP_RATIO"] = ratio_str
        else:
            os.environ.pop("LSQ_WARMUP_RATIO", None)
        try:
            sched = tr.get_cosine_schedule_with_warmup(opt, orig_w, orig_t)
            lrs = []
            for _ in range(exp_t):
                lrs.append(opt.param_groups[0]["lr"])
                opt.step()
                sched.step()
            lrs.append(opt.param_groups[0]["lr"])
            assert abs(lrs[exp_w] - 1.0) < 1e-6, (exp_w, lrs[: exp_w + 2])
            if exp_w > 1:
                assert lrs[exp_w - 1] < 1.0, lrs[: exp_w + 1]
            if exp_w < exp_t:
                assert abs(lrs[exp_t]) < 1e-6, (exp_t, lrs[-3:])
        finally:
            os.environ.pop("LSQ_TOTAL_STEPS", None)
            os.environ.pop("LSQ_WARMUP_RATIO", None)
    print("PASS test_warmup_recompute")


def test_vram_telemetry():
    cpu_stats = lq.collect_vram_stats()
    assert cpu_stats["peak_alloc_gib"] == 0.0 and cpu_stats["peak_reserved_gib"] is None, cpu_stats
    assert "peak_alloc=0.00GiB" in lq.format_vram_stats(cpu_stats)

    gib = 1024**3
    saved = {
        k: getattr(torch.cuda, k, None)
        for k in (
            "is_available",
            "max_memory_allocated",
            "max_memory_reserved",
            "memory_reserved",
            "mem_get_info",
            "get_device_properties",
        )
    }
    try:
        torch.cuda.is_available = lambda: True  # type: ignore[assignment]
        torch.cuda.max_memory_allocated = lambda *a, **k: int(20 * gib)  # type: ignore[assignment]
        torch.cuda.max_memory_reserved = lambda *a, **k: int(24 * gib)  # type: ignore[assignment]
        torch.cuda.memory_reserved = lambda *a, **k: int(22 * gib)  # type: ignore[assignment]
        torch.cuda.mem_get_info = lambda *a, **k: (int(10 * gib), int(32 * gib))  # type: ignore[assignment]
        st = lq.collect_vram_stats()
        assert st["peak_alloc_gib"] == 20.0, st
        assert st["peak_reserved_gib"] == 24.0, st
        assert st["free_gib"] == 10.0, st
        assert st["total_gib"] == 32.0, st
        assert st["headroom_gib"] == 8.0, st
        line = lq.format_vram_stats(st)
        assert "peak_reserved=24.00GiB" in line and "free=10.00GiB" in line and "headroom=8.00GiB" in line, line

        # When mem_get_info() is unavailable, free_gib must remain None (formatted as n/a),
        # never backfilled with PyTorch-only headroom.
        class _Props:
            total_memory = int(32 * gib)

        torch.cuda.mem_get_info = None  # type: ignore[assignment]
        torch.cuda.get_device_properties = lambda *a, **k: _Props()  # type: ignore[assignment]
        st_nofree = lq.collect_vram_stats()
        assert st_nofree["free_gib"] is None, st_nofree
        assert st_nofree["total_gib"] == 32.0, st_nofree
        assert st_nofree["headroom_gib"] == 8.0, st_nofree
        line_nofree = lq.format_vram_stats(st_nofree)
        assert "free=n/a" in line_nofree and "headroom=8.00GiB" in line_nofree, line_nofree
    finally:
        for k, v in saved.items():
            if v is not None:
                setattr(torch.cuda, k, v)
            elif hasattr(torch.cuda, k):
                delattr(torch.cuda, k)
    print("PASS test_vram_telemetry")


def test_entry_cli_extract():
    spec = importlib.util.spec_from_file_location("entry5l_test", HERE / "06_train_dspine_5l_ternary_lsq.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._extract_cli_value(["--epochs", "2", "--warmup-ratio", "0.02"], "--warmup-ratio") == "0.02"
    assert mod._extract_cli_value(["--warmup-ratio=0.03"], "--warmup-ratio") == "0.03"
    assert mod._extract_cli_value(["--epochs", "2"], "--warmup-ratio") is None
    print("PASS test_entry_cli_extract")


TESTS = (
    ("test_red_line_shas", lambda tr: test_red_line_shas()),
    ("test_init_and_quant", test_init_and_quant),
    ("test_gradients", test_gradients),
    ("test_load_state_filter", test_load_state_filter),
    ("test_optimizer_hook", test_optimizer_hook),
    ("test_bake", test_bake),
    ("test_bake_full_model_layout", test_bake_full_model_layout),
    ("test_strip", test_strip),
    ("test_progress_file", test_progress_file),
    ("test_warmup_recompute", test_warmup_recompute),
    ("test_vram_telemetry", lambda tr: test_vram_telemetry()),
    ("test_entry_cli_extract", lambda tr: test_entry_cli_extract()),
)


def main():
    tr = fresh_trainer()
    lines = []
    failed = 0
    for name, fn in TESTS:
        try:
            fn(tr)
            lines.append(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            lines.append(f"FAIL {name}: {exc!r}")
            raise
    lines.append("ALL_LSQ_TESTS_PASSED" if not failed else f"{failed} FAILED")
    lines.append("red_line_sha256: " + json.dumps(lq.red_line_shas(HERE.parent), indent=2))
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()