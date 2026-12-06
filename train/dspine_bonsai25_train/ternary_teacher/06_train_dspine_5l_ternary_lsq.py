#!/usr/bin/env python3
"""Run the 5-layer ``03_train_dspine.py`` against the *compressed* ternary Teacher,
with the LSQ learnable-scale QAT overlay from :mod:`lsq_qat` installed.

The red-line trainer file is not edited: it is imported as a module, its
``AutoModelForCausalLM`` is replaced by the ternary-teacher factory, and
:mod:`lsq_qat` patches the loaded module object (per-group scale parameters,
the fake-Q4 quantizer, and the scale optimizer).  ``--qat-mlp`` is forced on
and ``--qat-start-ratio`` defaults to ``LSQ_QAT_START`` (0 = QAT from the first
step) unless passed explicitly.  ``LSQ_TOTAL_STEPS`` is derived from
``--max-opt-steps`` so the weight LR schedule anneals over the capped run.

A ``lsq_args.json`` manifest (argv, LSQ env, red-line SHAs) is written to the
output directory before training starts.

Usage
-----
    python 06_train_dspine_5l_ternary_lsq.py --teacher-dir <packed> \
        --dspine-init <pre-QAT 5L best> --data <jsonl> --out-dir <dir> \
        --max-opt-steps 600 --qat-mlp --qat-start-ratio 0
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import musa_compat as mc  # noqa: E402  (imported before torch on purpose: torchada, if
# installed, needs to see torch being imported through it)
import torch  # noqa: E402
import teacher_factory as tf  # noqa: E402
import lsq_qat as lq  # noqa: E402

TRAINER = HERE.parent / "03_train_dspine.py"
ADAM8BIT_WARNING = (
    "[WARN] --adam8bit stripped (bitsandbytes unavailable on MUSA/current env; "
    "falling back to native torch.optim.AdamW)"
)


def load_trainer(path: Path):
    spec = importlib.util.spec_from_file_location("train5l", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train5l"] = mod
    spec.loader.exec_module(mod)
    return mod


class _TeacherFactoryShim:
    """Stands in for ``transformers.AutoModelForCausalLM`` inside the trainer."""

    device = "cpu"
    module_compute_dtype = torch.float16
    row_chunk: int | None = None
    calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        t0 = time.time()
        model = tf.load_ternary_bonsai_teacher_mmap(
            pretrained_model_name_or_path,
            device=cls.device,
            dtype=torch.bfloat16,
            module_compute_dtype=cls.module_compute_dtype,
            row_chunk=cls.row_chunk,
        )
        cls.calls.append(
            {
                "path": str(pretrained_model_name_or_path),
                "requested": {k: str(v) for k, v in kwargs.items()},
                "seconds": round(time.time() - t0, 2),
                "stats": dict(model._ternary_loader_stats),
            }
        )
        print(f"[entry] Teacher supplied by compressed factory: {cls.calls[-1]['stats']}", flush=True)
        return model


def _cpu_only(value):
    """Map any CUDA target onto CPU, leaving everything else untouched."""
    if isinstance(value, torch.device):
        return torch.device("cpu") if value.type == "cuda" else value
    if isinstance(value, str):
        try:
            d = torch.device(value)
        except (RuntimeError, ValueError):
            return value
        return torch.device("cpu") if d.type == "cuda" else value
    return value


def install_cpu_shims() -> None:
    """Redirect CUDA placement to CPU when CUDA is absent.

    ``torch.device("cuda:0")`` itself is harmless without CUDA — only moving a
    tensor there asserts.  So only ``Tensor.to`` / ``Module.to`` / ``.cuda()`` are
    redirected; ``torch.device`` is left alone (it is used in ``isinstance`` checks
    deep inside torch).
    """
    if torch.cuda.is_available():
        print("[entry] CUDA available: no shim installed", flush=True)
        _TeacherFactoryShim.device = "cuda:0"
        return

    tensor_to = torch.Tensor.to
    module_to = torch.nn.Module.to

    def to(self, *args, **kwargs):
        args = tuple(_cpu_only(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _cpu_only(kwargs["device"])
        return tensor_to(self, *args, **kwargs)

    def module_to_(self, *args, **kwargs):
        args = tuple(_cpu_only(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _cpu_only(kwargs["device"])
        return module_to(self, *args, **kwargs)

    torch.Tensor.to = to  # type: ignore[assignment]
    torch.nn.Module.to = module_to_  # type: ignore[assignment]
    torch.Tensor.cuda = lambda self, *a, **k: self  # type: ignore[assignment]
    torch.nn.Module.cuda = lambda self, *a, **k: self  # type: ignore[assignment]

    # Factory functions receive `device=` as a keyword, so `Tensor.to` never sees it.
    # They are NOT patched globally: safetensors allocates through `torch.empty`, so a
    # global wrapper makes every `get_tensor` copy instead of adopting the mmap
    # (11.6 GiB of anonymous RAM -> OOM).  Instead `install_trainer_device_view`
    # rebinds `torch` inside the trainer module only.

    torch.cuda.get_device_name = lambda *a, **k: "cpu (CUDA unavailable: CPU smoke run)"
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.memory_allocated = lambda *a, **k: 0
    torch.cuda.empty_cache = lambda *a, **k: None
    print("[entry] CUDA unavailable: cuda->cpu placement redirected, memory stats stubbed", flush=True)


class _CpuTorchView:
    """A `torch` stand-in for the trainer module: same objects, CPU device coercion.

    Only factory functions that accept a ``device=`` keyword are wrapped, and only
    inside the trainer's own module namespace.  ``torch.empty`` is deliberately
    absent: safetensors' ``get_tensor`` allocates through it, and intercepting it
    makes every load copy the checkpoint (11.6 GiB anonymous -> OOM) instead of
    adopting the mmap.  Each of the other names was checked individually to leave
    adoption intact (adopted=1251, copied=0, rss=0.43 GiB).
    """

    _COERCE = frozenset({
        "arange", "zeros", "ones", "full", "randn", "rand", "randint", "randperm",
        "tensor", "as_tensor", "empty_like", "zeros_like", "ones_like", "full_like",
        "randn_like", "rand_like", "linspace", "tril", "triu", "eye",
    })

    def __init__(self) -> None:
        self._wrapped: dict[str, object] = {}

    def __getattr__(self, name: str):
        if name not in _CpuTorchView._COERCE:
            return getattr(torch, name)
        cached = self._wrapped.get(name)
        if cached is None:
            target = getattr(torch, name)

            def wrapper(*a, **k):
                if "device" in k:
                    k["device"] = _cpu_only(k["device"])
                return target(*a, **k)

            wrapper.__name__ = name
            self._wrapped[name] = wrapper
            cached = wrapper
        return cached


def install_trainer_device_view(trainer) -> None:
    """Point the imported trainer's ``torch`` at the CPU-coercing view."""
    trainer.torch = _CpuTorchView()


def _bitsandbytes_available() -> bool:
    try:
        importlib.import_module("bitsandbytes")
    except Exception:  # noqa: BLE001
        return False
    return True


def prepare_trainer_argv(rest: list[str], accelerator: str) -> list[str]:
    """Strip ``--adam8bit`` when bitsandbytes cannot work on this backend.

    On MUSA bitsandbytes does not exist at all; on any environment where the
    package is missing the trainer's ``import bitsandbytes as bnb`` would abort
    the run at startup.  Native ``torch.optim.AdamW`` fits the 48 GB S4000
    (Teacher 10.8 GiB + FP32 optimizer state ~= 28.5 GiB total).
    """
    if "--adam8bit" not in rest:
        return list(rest)
    if accelerator != "musa" and _bitsandbytes_available():
        return list(rest)
    kept = [arg for arg in rest if arg != "--adam8bit"]
    if len(kept) != len(rest):
        print(ADAM8BIT_WARNING, flush=True)
    return kept


def _extract_cli_value(argv: list[str], flag: str) -> str | None:
    """Return the value passed for ``--flag val`` or ``--flag=val``, if present."""
    prefix = flag + "="
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(prefix):
            return arg.split("=", 1)[1]
    return None


def configure_accelerator():
    """Set the shim device and return ``"cuda"|"musa"|"cpu"``."""
    backend = mc.setup_accelerator(verbose=True)
    if backend == "cuda":
        _TeacherFactoryShim.device = "cuda:0"
    elif backend == "musa":
        _TeacherFactoryShim.device = mc.target_device()
    else:
        install_cpu_shims()
    return backend


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--dspine-init")
    ap.add_argument("--data")
    ap.add_argument("--out-dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--module-compute-dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--teacher-row-chunk", type=int, default=0, help="Override TernaryHadamardLinear row_chunk (0=auto: 1024 CPU / 8192 GPU)")
    args, rest = ap.parse_known_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    _TeacherFactoryShim.module_compute_dtype = dtype_map[args.module_compute_dtype]
    _TeacherFactoryShim.row_chunk = args.teacher_row_chunk if args.teacher_row_chunk > 0 else None

    backend = configure_accelerator()
    rest = prepare_trainer_argv(rest, backend)

    if args.audit_only:
        model = tf.load_ternary_bonsai_teacher_mmap(
            args.teacher_dir, device=_TeacherFactoryShim.device,
            module_compute_dtype=_TeacherFactoryShim.module_compute_dtype,
            row_chunk=_TeacherFactoryShim.row_chunk,
        )
        audit = tf.audit_teacher_policy(model)
        for k, v in audit.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")
        ok = all(v for k, v in audit.items() if not k.startswith("_"))
        print("ALL POLICY CHECKS PASSED" if ok else "POLICY CHECK FAILED")
        return 0 if ok else 1

    if not (args.dspine_init and args.data and args.out_dir):
        ap.error("--dspine-init, --data and --out-dir are required unless --audit-only")

    if "--qat-mlp" not in rest:
        rest = ["--qat-mlp", *rest]
    if not any(a == "--qat-start-ratio" or a.startswith("--qat-start-ratio=") for a in rest):
        rest = ["--qat-start-ratio", os.environ.get("LSQ_QAT_START", "0"), *rest]
    for env_name, flag in (("LSQ_TOTAL_STEPS", "--max-opt-steps"), ("LSQ_WARMUP_RATIO", "--warmup-ratio")):
        if env_name not in os.environ:
            val = _extract_cli_value(rest, flag)
            if val is not None:
                os.environ[env_name] = val
    os.environ.setdefault("LSQ_PROGRESS_FILE", str(Path(args.out_dir) / "lsq_progress.json"))
    manifest = {
        "entry": Path(__file__).name,
        "argv": sys.argv[1:],
        "env": {k: os.environ.get(k, "") for k in
                ("LSQ_ALPHA_LR", "LSQ_ALPHA_STEPS", "LSQ_QAT_START", "LSQ_TOTAL_STEPS", "LSQ_WARMUP_RATIO")},
        "red_line_sha256": lq.red_line_shas(),
    }
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "lsq_args.json").write_text(json.dumps(manifest, indent=2))
    print(f"[entry] lsq manifest -> {out_path / 'lsq_args.json'}", flush=True)
    if args.smoke and "--max-opt-steps" not in rest:
        rest = ["--max-opt-steps", "2", *rest]

    trainer = load_trainer(TRAINER)
    trainer.AutoModelForCausalLM = _TeacherFactoryShim  # the one override
    lq.install(trainer)  # LSQ learnable-scale QAT overlay (no red-line edits)
    if backend == "cpu":
        install_trainer_device_view(trainer)  # cuda:0 -> cpu for this module only
    elif backend == "musa" and not mc.using_torchada():
        mc.install_trainer_device_view(trainer)  # cuda:0 -> musa:0 (or the shim target)

    # Real forward+backward SDPA self-check on the accelerator: muDNN may reject
    # enable_gqa=True or 4D bool masks even though the CPU probe said yes.
    if backend != "cpu":
        mc.configure_trainer_sdpa(trainer, device=_TeacherFactoryShim.device, verbose=True)
    if backend == "musa":
        mc.install_gdn_chunk32()  # teacher GDN fwd at BT=32 (DSPINE_GDN_CHUNK=64 disables)
        # mp22 flash/math SDPA backward is non-finite for the draft shape at B>=32
        # (flash B=32 fails at launch, B=64 returns NaN grads silently; math bwd
        # NaN at B=64).  Keep every head_dim<=128 SDPA call at flash B<=16.
        import torch.nn.functional as _F
        _orig_sdpa = _F.scaled_dot_product_attention
        if not getattr(_orig_sdpa, "_musa_chunked_flash", False):
            def _sdpa_guard(q, k, v, *a, **kw):
                if q.shape[-1] <= 128:
                    return mc.sdpa_flash_chunked(q, k, v, *a, **kw)
                return _orig_sdpa(q, k, v, *a, **kw)
            _sdpa_guard._musa_chunked_flash = True
            _F.scaled_dot_product_attention = _sdpa_guard
        print("[entry] MUSA SDPA: head_dim<=128 -> flash chunk<=16", flush=True)
        # Warm the autotune cache at the chunk shape: a cold first call can change
        # the saved-tensor set between the checkpoint forward and its recompute
        # (CheckpointError 80 vs 76).
        _dev = torch.device(_TeacherFactoryShim.device)
        _q = torch.randn(16, 32, 16, 128, device=_dev, dtype=torch.bfloat16, requires_grad=True)
        _k = torch.randn(16, 8, 4112, 128, device=_dev, dtype=torch.bfloat16, requires_grad=True)
        _v = torch.randn(16, 8, 4112, 128, device=_dev, dtype=torch.bfloat16, requires_grad=True)
        _m = torch.ones(16, 1, 16, 4112, device=_dev, dtype=torch.bool)
        _o = mc.sdpa_flash_chunked(_q, _k, _v, attn_mask=_m, enable_gqa=True)
        _o.float().sum().backward()
        torch.musa.synchronize()
        del _q, _k, _v, _m, _o
        torch.musa.empty_cache()
        print("[entry] warmed flash chunk B=16 Lk=4112 D128", flush=True)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    sys.argv = [str(TRAINER), "--teacher-dir", args.teacher_dir,
                "--dspine-init", args.dspine_init, "--data", args.data,
                "--out-dir", args.out_dir, *rest]

    print(f"[entry] trainer={TRAINER}", flush=True)
    print(f"[entry] argv={' '.join(sys.argv[1:])}", flush=True)
    print(f"[entry] teacher_module_compute_dtype={args.module_compute_dtype}", flush=True)
    rc = trainer.main()
    vram = lq.collect_vram_stats()
    print(f"[entry] final peak_vram {lq.format_vram_stats(vram)}", flush=True)
    print(f"[entry] trainer returned {rc}", flush=True)
    return 0 if rc in (None, 0) else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
