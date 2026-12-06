#!/usr/bin/env python3
"""MUSA-compatibility acceptance tests (M1-M7) for the ternary Teacher pipeline.

Everything runs on CPU.  Each case runs in its own subprocess so the global
``torch`` patches a simulated MUSA/MUSA-like environment installs cannot leak into
another case.  A report is written to ``test_report_musa_compat.txt``.

    M1  uint8 ``>>`` unsupported -> int32 (and integer-division) fallback, bitwise
        identical to the normal path
    M2  fake ``torch_musa`` without ``torchada`` -> setup_accelerator() == "musa",
        torch.cuda.* bridge works, rng works, torch.empty is NOT wrapped
    M3  ``--adam8bit`` is stripped on MUSA / without bitsandbytes and a native
        torch.optim.AdamW step still runs forward+backward
    M4  SDPA GQA / 4D-bool-mask failures -> _SDPA_HAS_GQA=False and a practical
        matmul-softmax fallback (error < 1e-5, finite gradients)
    M5  ``bash -n`` + test_equivalence.py / verify_real_gguf.py /
        audit_training_integration.py all PASS
    M6  the trainer SHA256 red line
    M7  F.linear row-split shim for the MUSA N=248320 (vocab) GEMM launch failure:
        forward and gradients (input and weight) are identical to the native op,
        non-contiguous inputs, bias, small-N pass-through and idempotent install
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
REPORT = HERE / "test_report_musa_compat.txt"
PY = sys.executable
TRAINER_3L = HERE.parent / "dspine_3layer_prune" / "03_train_dspine_3l.py"
TRAINER_SHA = "df4ac7aea7f9b97619a19f17301d6fd4775b9b5892e51d1b9b3850c5175feb32"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

LINES: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def check(name: str, ok: bool, detail: str = "") -> bool:
    say(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    return bool(ok)


# ---------------------------------------------------------------------------
# M1
# ---------------------------------------------------------------------------
def case_m1() -> int:
    import torch

    import ternary_modeling as tm

    say("[M1] uint8 right-shift failure -> automatic int32/division fallback")
    torch.manual_seed(0)
    n, groups, width = 16, 2, tm.TERNARY_GROUP
    vals = torch.randint(0, 3, (n, groups, width), dtype=torch.int16) - 1
    scales = (torch.rand(n, groups, dtype=torch.float32) + 0.01).to(torch.float16)
    mod = tm.TernaryHadamardLinear.from_trits(
        vals, scales, block_size=128, row_chunk=8, compute_dtype=torch.float32
    )

    tm._UINT8_SHIFT_OK.clear()
    tm._SHIFT_PATH.clear()
    baseline_rows = mod._dequant_rows(0, n, torch.float32).clone()
    baseline_full = tm.unpack_ternary(mod.packed, mod.scales, dtype=torch.float32)
    ok = True
    ok &= check("normal path selects the uint8 fast path", tm._shift_path("cpu") == "uint8")

    orig_rshift = torch.Tensor.__rshift__

    def uint8_breaks(self, other):
        odt = getattr(other, "dtype", None)
        if self.dtype == torch.uint8 or odt == torch.uint8:
            raise RuntimeError('"rshift_cpu" not implemented for \'Byte\'')
        return orig_rshift(self, other)

    try:
        torch.Tensor.__rshift__ = uint8_breaks
        tm._UINT8_SHIFT_OK.clear()
        tm._SHIFT_PATH.clear()
        got_rows = mod._dequant_rows(0, n, torch.float32)
        got_full = tm.unpack_ternary(mod.packed, mod.scales, dtype=torch.float32)
        path = tm._shift_path(mod.packed.device)
        ok &= check("probe detects the Byte rshift failure", not tm._probe_uint8_shift("cpu"))
        ok &= check("fallback path is int32", path == "int32", f"path={path}")
        ok &= check("_dequant_rows int32 result bitwise equal", torch.equal(baseline_rows, got_rows))
        ok &= check("unpack_ternary int32 result bitwise equal", torch.equal(baseline_full, got_full))

        # Even int32 >> broken -> integer-division fallback.
        def int32_also_breaks(self, other):
            odt = getattr(other, "dtype", None)
            if self.dtype in (torch.uint8, torch.int32) or odt in (torch.uint8, torch.int32):
                raise RuntimeError("rshift not implemented on this device")
            return orig_rshift(self, other)

        torch.Tensor.__rshift__ = int32_also_breaks
        tm._UINT8_SHIFT_OK.clear()
        tm._SHIFT_PATH.clear()
        got_rows_div = mod._dequant_rows(0, n, torch.float32)
        got_full_div = tm.unpack_ternary(mod.packed, mod.scales, dtype=torch.float32)
        path_div = tm._shift_path(mod.packed.device)
        ok &= check("fallback path is //+% when no rshift works", path_div == "div", f"path={path_div}")
        ok &= check("division fallback _dequant_rows bitwise equal", torch.equal(baseline_rows, got_rows_div))
        ok &= check("division fallback unpack_ternary bitwise equal", torch.equal(baseline_full, got_full_div))
    finally:
        torch.Tensor.__rshift__ = orig_rshift
        tm._UINT8_SHIFT_OK.clear()
        tm._SHIFT_PATH.clear()
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------
def case_m2() -> int:
    import types

    import torch

    say("[M2] fake torch_musa without torchada -> MUSA shim")
    sys.modules["torchada"] = None  # force ImportError even if installed

    fake = types.ModuleType("torch_musa")
    fake.__version__ = "5.2.0-mock"
    fake.device_type = "cpu"  # maps tensors to CPU so this runs on .102
    fake.is_available = lambda: True
    fake.device_count = lambda: 1
    fake.current_device = lambda: 0
    fake.set_device = lambda *a, **k: None
    fake.get_device_name = lambda i=0: "MTT S4000 48GB (mock)"
    fake.max_memory_allocated = lambda *a, **k: 0
    fake.memory_allocated = lambda *a, **k: 0
    fake.reset_peak_memory_stats = lambda *a, **k: None
    fake.empty_cache = lambda *a, **k: None
    fake.synchronize = lambda *a, **k: None
    fake.manual_seed_all = lambda *a, **k: None
    fake._rng = [torch.tensor([1, 2, 3, 4], dtype=torch.uint8)]
    fake._set_rng_calls = []
    fake.get_rng_state_all = lambda: list(fake._rng)
    fake.set_rng_state_all = lambda states: fake._set_rng_calls.append(list(states))

    class Props:
        total_memory = 48 * 1024**3
        name = "MTT S4000 48GB (mock)"

    fake.get_device_properties = lambda i=0: Props()
    sys.modules["torch_musa"] = fake
    torch.musa = fake

    orig_empty = torch.empty
    orig_zeros = torch.zeros
    import musa_compat as mc

    backend = mc.setup_accelerator(verbose=False)
    ok = True
    ok &= check("setup_accelerator() identifies MUSA", backend == "musa", f"backend={backend}")
    ok &= check("torch.cuda.is_available() is bridge", torch.cuda.is_available() is True)
    ok &= check("device_count bridged", torch.cuda.device_count() == 1)
    ok &= check("get_device_name bridged", torch.cuda.get_device_name(0) == "MTT S4000 48GB (mock)")
    ok &= check("max_memory_allocated bridged", torch.cuda.max_memory_allocated() == 0)
    ok &= check(
        "get_device_properties total_memory bridged",
        torch.cuda.get_device_properties(0).total_memory == 48 * 1024**3,
    )
    rng = torch.cuda.get_rng_state_all()
    ok &= check("get_rng_state_all bridged", isinstance(rng, list) and rng and rng[0].dtype == torch.uint8)
    torch.cuda.set_rng_state_all(rng)
    ok &= check("set_rng_state_all bridged", len(fake._set_rng_calls) == 1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ok &= check("synchronize/empty_cache/reset_peak_memory_stats bridged", True)
    ok &= check("torch.version.cuda gets a MUSA identifier", torch.version.cuda == "musa-5.2.0-mock")
    ok &= check("vram_gib sees the 48 GiB device", mc.vram_gib() == 48, f"vram={mc.vram_gib()}")
    ok &= check("accelerator_summary usable by the shell script", mc.accelerator_summary() == "musa 48")

    # Placement redirection, without wrapping allocation functions.
    tensor = torch.zeros(4).to("cuda:0")
    ok &= check("Tensor.to('cuda:0') lands on the MUSA target", tensor.device.type == "cpu")
    module = torch.nn.Linear(2, 2).cuda()
    ok &= check("Module.cuda() lands on the MUSA target", next(module.parameters()).device.type == "cpu")

    view_holder = types.SimpleNamespace()
    mc.install_trainer_device_view(view_holder)
    bridged = view_holder.torch.arange(4, device="cuda:0")
    ok &= check("trainer torch view coerces factory device=", bridged.device.type == "cpu")
    ok &= check("torch.empty NOT wrapped", torch.empty is orig_empty)
    ok &= check("global torch.zeros NOT wrapped", torch.zeros is orig_zeros)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M3
# ---------------------------------------------------------------------------
def case_m3() -> int:
    import torch

    say("[M3] --adam8bit auto-strip + native torch.optim.AdamW step")
    spec = importlib.util.spec_from_file_location(
        "entry05_m3", HERE / "05_train_dspine_3l_ternary_teacher.py"
    )
    entry = importlib.util.module_from_spec(spec)
    sys.modules["entry05_m3"] = entry
    spec.loader.exec_module(entry)

    rest = ["--epochs", "1", "--adam8bit", "--grad-ckpt"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        stripped = entry.prepare_trainer_argv(rest, "musa")
    text = buf.getvalue()
    ok = True
    ok &= check("--adam8bit removed on MUSA", "--adam8bit" not in stripped, f"argv={stripped}")
    ok &= check("other argv preserved", stripped == ["--epochs", "1", "--grad-ckpt"])
    ok &= check(
        "required warning printed",
        "[WARN] --adam8bit stripped (bitsandbytes unavailable on MUSA/current env; "
        "falling back to native torch.optim.AdamW)" in text,
    )

    ok &= check("bitsandbytes is genuinely absent here", importlib.util.find_spec("bitsandbytes") is None)
    with redirect_stdout(io.StringIO()):
        stripped_cpu = entry.prepare_trainer_argv(rest, "cpu")
    ok &= check("stripped on non-MUSA too when bnb is absent", "--adam8bit" not in stripped_cpu)
    ok &= check("untouched argv list still intact", rest.count("--adam8bit") == 1)

    # One real forward+backward with native AdamW, the branch the trainer will use.
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.randn(3, 8)
    target = torch.randn(3, 4)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()
    grads_before = [p.grad is not None for p in model.parameters()]
    opt.step()
    opt.zero_grad(set_to_none=True)
    ok &= check("native AdamW forward/backward one step", all(grads_before) and torch.isfinite(loss))
    ok &= check("parameters finite after step", all(bool(torch.isfinite(p).all()) for p in model.parameters()))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M4
# ---------------------------------------------------------------------------
def case_m4() -> int:
    import types

    import torch
    import torch.nn.functional as F

    import musa_compat as mc

    say("[M4] SDPA GQA / 4D bool mask degradation")
    torch.manual_seed(7)
    dtype = torch.float32
    q = torch.randn(2, 8, 16, 64, dtype=dtype)
    k = torch.randn(2, 2, 32, 64, dtype=dtype)
    v = torch.randn(2, 2, 32, 64, dtype=dtype)
    mask = torch.ones(2, 1, 16, 32, dtype=torch.bool)
    mask[..., :8] = False
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        fallback = mc.sdpa_matmul(q, k, v, attn_mask=mask, enable_gqa=True)
    err = (ref - fallback).abs().max().item()
    ok = True
    ok &= check("matmul fallback matches native SDPA (fp32)", err < 1e-5, f"max_abs_err={err:.3e}")

    q2 = q.clone().requires_grad_(True)
    out2 = mc.sdpa_matmul(q2, k, v, attn_mask=mask, enable_gqa=True)
    out2.square().mean().backward()
    ok &= check(
        "matmul fallback backward gradients finite",
        q2.grad is not None and bool(torch.isfinite(q2.grad).all()),
    )

    healthy = types.SimpleNamespace(_SDPA_HAS_GQA=True, F=F)
    with redirect_stdout(io.StringIO()):
        info = mc.configure_trainer_sdpa(healthy, device="cpu", dtype=dtype)
    ok &= check("healthy SDPA leaves native F untouched", healthy.F is F and info["gqa"] and info["sdpa"])

    orig = F.scaled_dot_product_attention

    def gqa_only_fails(*args, **kwargs):
        if kwargs.get("enable_gqa"):
            raise RuntimeError("muDNN: enable_gqa not supported")
        return orig(*args, **kwargs)

    F.scaled_dot_product_attention = gqa_only_fails
    try:
        with redirect_stdout(io.StringIO()):
            info = mc.sdpa_probe(device="cpu", dtype=dtype)
        ok &= check("probe reports GQA failure / masked ok", (not info["gqa"]) and info["sdpa"])
        tr = types.SimpleNamespace(_SDPA_HAS_GQA=True, F=F)
        with redirect_stdout(io.StringIO()):
            mc.configure_trainer_sdpa(tr, device="cpu", dtype=dtype)
        ok &= check(
            "trainer._SDPA_HAS_GQA forced False, F left native",
            tr._SDPA_HAS_GQA is False and tr._SDPA_GQA is False and tr.F is F,
        )
    finally:
        F.scaled_dot_product_attention = orig

    def all_fails(*args, **kwargs):
        raise RuntimeError('muDNN: "scaled_dot_product_attention" not implemented for 4D bool mask')

    F.scaled_dot_product_attention = all_fails
    try:
        with redirect_stdout(io.StringIO()):
            info = mc.sdpa_probe(device="cpu", dtype=dtype)
        ok &= check("probe reports GQA and masked SDPA both failing", (not info["gqa"]) and (not info["sdpa"]))
        tr = types.SimpleNamespace(_SDPA_HAS_GQA=True, F=F)
        with redirect_stdout(io.StringIO()):
            mc.configure_trainer_sdpa(tr, device="cpu", dtype=dtype)
        ok &= check(
            "fallback proxy installed and GQA disabled",
            tr._SDPA_HAS_GQA is False and tr.F is not F,
        )
        with torch.no_grad():
            got = tr.F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        err2 = (ref - got).abs().max().item()
        ok &= check("proxy fallback output matches native SDPA", err2 < 1e-5, f"max_abs_err={err2:.3e}")
        q3 = q.clone().requires_grad_(True)
        out3 = tr.F.scaled_dot_product_attention(q3, k, v, attn_mask=mask, enable_gqa=True)
        out3.square().mean().backward()
        ok &= check(
            "proxy fallback backward gradients finite",
            q3.grad is not None and bool(torch.isfinite(q3.grad).all()),
        )
    finally:
        F.scaled_dot_product_attention = orig
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M5
# ---------------------------------------------------------------------------
def case_m5() -> int:
    import subprocess

    say("[M5] bash -n + existing suites (zero regression)")
    ok = True
    script = HERE / "run_3layer_ternary.sh"
    cp = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    ok &= check("bash -n run_3layer_ternary.sh", cp.returncode == 0, cp.stderr.strip())
    text = script.read_text()
    ok &= check("shell detects VRAM through musa_compat", "accelerator_summary" in text)
    ok &= check(
        "shell splits CUDA/MUSA allocator env",
        "PYTORCH_MUSA_ALLOC_CONF" in text and "unset PYTORCH_CUDA_ALLOC_CONF" in text,
    )
    ok &= check("shell omits --adam8bit on MUSA", 'ADAM8BIT_ARG=""' in text)
    ok &= check(
        "shell has <35GiB SAVE_EVERY=0 guard",
        "SAVE_EVERY=0" in text and "AVAIL_GB" in text and "35" in text,
    )

    suites = [
        ("test_equivalence.py", [PY, str(HERE / "test_equivalence.py")], HERE),
        ("verify_real_gguf.py", [PY, str(HERE / "verify_real_gguf.py")], HERE),
        (
            "audit_training_integration.py",
            [PY, str(HERE / "audit_training_integration.py")],
            WORKSPACE,
        ),
    ]
    for name, cmd, cwd in suites:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=3600)
        tail = [ln for ln in (proc.stdout + proc.stderr).splitlines() if ln.strip()][-3:]
        ok &= check(f"{name} exit 0", proc.returncode == 0, " | ".join(tail))
        if proc.returncode != 0:
            say(proc.stdout[-4000:])
            say(proc.stderr[-4000:])
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M6
# ---------------------------------------------------------------------------
def case_m6() -> int:
    say("[M6] red line: trainer SHA256 unchanged")
    ok = True
    digest = hashlib.sha256(TRAINER_3L.read_bytes()).hexdigest()
    ok &= check("03_train_dspine_3l.py exists", TRAINER_3L.exists(), str(TRAINER_3L))
    ok &= check("SHA256 matches the handoff pin", digest == TRAINER_SHA, digest)
    other = HERE.parent / "03_train_dspine.py"
    ok &= check("03_train_dspine.py still present (not rewritten)", other.exists(), f"{other.stat().st_size:,} B")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# M7
# ---------------------------------------------------------------------------
def case_m7() -> int:
    say("[M7] F.linear row-split shim for the MUSA N=248320 GEMM failure")
    import torch
    import torch.nn.functional as F

    import musa_compat as mc

    native = F.linear
    ok = True
    try:
        mc._install_linear_shim()
        ok &= check("install patches torch.nn.functional.linear", F.linear is mc._split_linear)
        ok &= check("original captured", mc._STATE["linear_orig"] is native)
        mc._install_linear_shim()
        ok &= check("second install is a no-op (original not re-captured)", mc._STATE["linear_orig"] is native)
        ok &= check(
            "threshold covers the Bonsai vocab 248320",
            mc._LINEAR_MAX_OUT_FEATURES < 248320 and 131072 <= mc._LINEAR_MAX_OUT_FEATURES,
            f"max_out={mc._LINEAR_MAX_OUT_FEATURES} chunk={mc._LINEAR_CHUNK}",
        )

        torch.manual_seed(0)
        n_out, hidden = 248320, 32
        x_in = torch.randn(2, 1025, hidden, dtype=torch.float32, requires_grad=True)
        x_leaf = x_in[:, 1:, :].detach().requires_grad_(True)
        w = torch.randn(n_out, hidden, dtype=torch.float32, requires_grad=True)
        b = torch.randn(n_out, dtype=torch.float32, requires_grad=True)
        ok &= check("test input is non-contiguous (as in the trainer)", not x_leaf.is_contiguous())

        # forward: input gradient (x_leaf) and weight/bias gradients against the native op
        out = F.linear(x_leaf, w, b)
        ok &= check("split output shape", tuple(out.shape) == (2, 1024, n_out), str(tuple(out.shape)))
        gx, gw, gb = torch.autograd.grad(out.square().mean(), (x_leaf, w, b))
        x_ref = x_leaf.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)
        out_ref = native(x_ref, w_ref, b_ref)
        rgx, rgw, rgb = torch.autograd.grad(out_ref.square().mean(), (x_ref, w_ref, b_ref))
        ok &= check("forward bitwise equal (4 pieces incl. remainder 51632)", torch.equal(out, out_ref))
        # 4 partial GEMMs summed vs one GEMM over N=248320: different summation order,
        # so the input gradient is only equal up to float rounding.
        ok &= check(
            "grad input equal within float rounding",
            torch.allclose(gx, rgx, rtol=1e-5, atol=1e-7),
            f"max|diff|={(gx - rgx).abs().max().item():.3e}",
        )
        ok &= check("grad weight bitwise equal", torch.equal(gw, rgw))
        ok &= check("grad bias bitwise equal", torch.equal(gb, rgb))

        # pass-through below the threshold
        small = torch.randn(64, hidden)
        ok &= check("small N passes through unchanged", torch.equal(F.linear(small, w[:64], b[:64]), native(small, w[:64], b[:64])))
        ok &= check("no-bias path", torch.equal(F.linear(small, w[:64]), native(small, w[:64])))
        ok &= check("1D input", torch.equal(F.linear(small[0], w[:64]), native(small[0], w[:64])))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        ok = False
    finally:
        F.linear = native
        mc._STATE.update(linear_orig=None, linear_shim_installed=False)
    return 0 if ok else 1


def case_m8() -> int:
    say("[M8] real MUSA: draft SDPA shape, chunked flash fwd/bwd + checkpoint")
    import torch

    try:
        import torch_musa  # noqa: F401
        has_musa = bool(torch.musa.is_available())
    except Exception as exc:
        say(f"  torch_musa probe failed: {exc!r}")
        has_musa = False
    if not has_musa:
        say("  SKIP: no real MUSA device (run this case on the S4000 box)")
        return 0

    import musa_compat as mc

    mc.setup_accelerator(verbose=False)
    ok = True
    S, T = 4096, 16

    def make(B):
        torch.manual_seed(7)
        q = torch.randn(B, 32, T, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, 8, S + T, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, 8, S + T, 128, device="musa", dtype=torch.bfloat16, requires_grad=True)
        i = torch.arange(T, device="musa").view(1, 1, T, 1)
        j = torch.arange(S + T, device="musa").view(1, 1, 1, S + T)
        m = (j <= S + i).expand(B, 1, T, S + T).contiguous()
        return q, k, v, m

    q, k, v, m = make(16)
    o1 = mc.sdpa_flash_chunked(q, k, v, attn_mask=m, enable_gqa=True)
    o2 = mc.sdpa_matmul(q, k, v, attn_mask=m, enable_gqa=True)
    dmax = (o1.float() - o2.float()).abs().max().item()
    ok &= check("chunked flash matches matmul (B=16, Lk=4112)", dmax < 5e-2, f"max_abs={dmax:.2e}")
    o1.float().sum().backward()
    ok &= check("chunked flash grads finite (B=16)",
                all(bool(torch.isfinite(t.grad).all()) for t in (q, k, v)))

    q, k, v, m = make(64)
    warm = mc.sdpa_flash_chunked(q[:16], k[:16], v[:16], attn_mask=m[:16], enable_gqa=True)
    warm.float().sum().backward()
    q.grad = k.grad = v.grad = None
    torch.musa.empty_cache()

    from torch.utils.checkpoint import checkpoint

    def fn(a, b, c):
        return mc.sdpa_flash_chunked(a, b, c, attn_mask=m, enable_gqa=True)

    out = checkpoint(fn, q, k, v, use_reentrant=False)
    out.float().sum().backward()
    torch.musa.synchronize()
    ok &= check("checkpoint + chunked flash B=64 grads finite",
                all(bool(torch.isfinite(t.grad).all()) for t in (q, k, v)))
    return 0 if ok else 1


CASES = {
    "M1": case_m1,
    "M2": case_m2,
    "M3": case_m3,
    "M4": case_m4,
    "M5": case_m5,
    "M6": case_m6,
    "M7": case_m7,
    "M8": case_m8,
}


def run_single(cid: str) -> int:
    try:
        return CASES[cid]()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()
    if args.case:
        return run_single(args.case)

    import subprocess

    import torch

    lines: list[str] = []
    header = [
        "MUSA compatibility acceptance report (mock torch_musa on CPU)",
        f"python={sys.version.split()[0]}  torch={torch.__version__}  cuda_available={torch.cuda.is_available()}",
        f"workspace={WORKSPACE}",
        "",
    ]
    for ln in header:
        say(ln)
    results: dict[str, bool] = {}
    for cid in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        proc = subprocess.run(
            [PY, str(Path(__file__).resolve()), "--case", cid],
            cwd=str(WORKSPACE), capture_output=True, text=True, timeout=7200,
        )
        body = (proc.stdout + proc.stderr).rstrip()
        say(f"\n===== {cid} =====")
        for ln in body.splitlines():
            say(ln)
        passed = proc.returncode == 0
        results[cid] = passed
        say(f"----- {cid}: {'PASS' if passed else 'FAIL'} -----")

    all_ok = all(results.values())
    say("\n" + "=" * 70)
    for cid, passed in results.items():
        say(f"{cid}: {'PASS' if passed else 'FAIL'}")
    say("ALL MUSA COMPAT TESTS PASSED" if all_ok else "MUSA COMPAT TESTS FAILED")
    Path(args.report).write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"report written to {args.report}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
