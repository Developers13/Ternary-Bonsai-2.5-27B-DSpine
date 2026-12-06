#!/usr/bin/env python3
"""Moore Threads MUSA compatibility layer for the compressed ternary Teacher.

Two paths are supported, in this order:

1. **``torchada``** — Moore Threads' official bridge.  If ``torch_musa`` is
   installed and ``torch.musa.is_available()`` is true we try ``import torchada``
   first (at module import, i.e. before/as soon as ``torch`` is being imported).
   If that makes ``torch.cuda.is_available()`` true, the bridge took over and the
   backend is ``"musa"``; every ``torch.cuda.*`` / ``"cuda:0"`` call keeps working
   exactly as written.
2. **plain ``torch_musa``** — some cloud images ship ``torch_musa`` without
   ``torchada``.  Then ``torch.musa`` is usable but ``torch.cuda`` is not, so this
   module installs a *lightweight* shim: the ``torch.cuda`` surface the trainer
   uses is forwarded to ``torch.musa``, ``torch.version.cuda`` gets a readable
   MUSA identifier for ``train_args.json``, and CUDA placement is redirected to
   the MUSA device.  ``torch.empty`` is deliberately **not** wrapped: safetensors'
   ``get_tensor`` allocates through it and intercepting it turns the zero-copy
   mmap Teacher load into an 11.6 GiB anonymous copy.

If neither is available the existing CPU path is untouched and
``setup_accelerator()`` returns ``"cpu"``.

The module also owns the accelerator-side SDPA self-check: some ``torch_musa`` /
muDNN builds do not implement ``enable_gqa=True`` (or 4D bool masks) in
``F.scaled_dot_product_attention``.  :func:`sdpa_probe` actually runs a
forward+backward with the trainer's real shapes and :func:`configure_trainer_sdpa`
turns ``_SDPA_HAS_GQA`` off (and optionally installs a pure-matmul fallback) when
the native op fails.  On healthy CUDA/CPU the probe passes and nothing is
intercepted.
"""

from __future__ import annotations

import importlib
import math
import os
from typing import Any

# ``torchada`` must be imported before (or immediately after) ``torch``.  Import it
# first opportunistically; on a box without it this is a fast ImportError and on a
# CUDA box it simply does nothing.
try:  # pragma: no cover - environment dependent
    import torchada as _torchada_preloaded  # noqa: F401
except Exception:  # noqa: BLE001
    _torchada_preloaded = None

import torch
import torch.nn.functional as F

__all__ = [
    "AcceleratorTorchView",
    "FallbackFunctional",
    "accelerator_summary",
    "backend",
    "configure_trainer_sdpa",
    "install_sdpa_fallback",
    "install_trainer_device_view",
    "is_musa",
    "sdpa_matmul",
    "sdpa_probe",
    "setup_accelerator",
    "target_device",
    "using_torchada",
    "vram_gib",
]

_STATE: dict[str, Any] = {
    "backend": None,
    "target": None,
    "musa": None,
    "torchada": False,
    "shim_installed": False,
    "version_cuda_original": None,
    "linear_orig": None,
    "linear_shim_installed": False,
}

# MTT S4000 (torch_musa 2.11 / musa 5.2): a GEMM whose N (out_features) is the Bonsai
# vocab size 248320 fails at launch with "operation not permitted" / illegal memory
# access, while N <= 200000 runs.  A non-contiguous 3D input additionally takes an
# expand+bmm path that copies the weight once per batch element (7x slower, +2.5 GiB).
_LINEAR_MAX_OUT_FEATURES = 131072
_LINEAR_CHUNK = 65536

# The trainer's Tensor factories that accept ``device=``.  ``empty`` / ``empty_strided``
# are intentionally absent: safetensors allocates the mmap-backed tensors through them.
_COERCE_FACTORIES = frozenset(
    {
        "arange", "zeros", "ones", "full", "randn", "rand", "randint", "randperm",
        "tensor", "as_tensor", "empty_like", "zeros_like", "ones_like", "full_like",
        "randn_like", "rand_like", "linspace", "tril", "triu", "eye",
    }
)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def _call_bool(fn, default: bool = False) -> bool:
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return default


def _musa_is_available(mod) -> bool:
    fn = getattr(mod, "is_available", None)
    return bool(callable(fn) and _call_bool(fn))


def _load_torch_musa():
    """Return the ``torch.musa`` (or ``torch_musa``) module when usable, else None."""
    mod = getattr(torch, "musa", None)
    if mod is not None and _musa_is_available(mod):
        return mod
    try:
        imported = importlib.import_module("torch_musa")
    except Exception:  # noqa: BLE001
        return None
    mod = getattr(torch, "musa", None) or imported
    return mod if _musa_is_available(mod) else None


def _torchada_available() -> bool:
    try:
        importlib.import_module("torchada")
    except Exception:  # noqa: BLE001
        return False
    return bool(torch.cuda.is_available())


def _musa_device_type(musa) -> str:
    """Device type string the fake/real ``torch_musa`` maps tensors onto.

    Real MUSA builds register ``"musa"`` with PyTorch.  The unit-test double maps
    onto CPU tensors (so it can actually run on a GPU-less box) and advertises
    ``device_type = "cpu"``.
    """
    value = getattr(musa, "device_type", None)
    if isinstance(value, str) and value and value != "musa":
        return value
    try:
        torch.device("musa:0")
        return "musa"
    except (RuntimeError, ValueError):
        # Plain CPU-only torch cannot construct a "musa" device; the real MUSA
        # build always can, so this branch is test-double only.
        return "musa"


def _target_device(musa, index: int = 0) -> str:
    if musa is None:
        return "cpu"
    dev_type = _musa_device_type(musa)
    if dev_type == "cpu":
        return "cpu" if int(index) == 0 else f"cpu:{int(index)}"
    return f"{dev_type}:{int(index)}"


def _coerce_device(value, musa=None):
    """Map ``"cuda"`` / ``"cuda:N"`` onto the MUSA target device, leave the rest."""
    musa = musa or _STATE.get("musa")
    if musa is None:
        return value
    if isinstance(value, torch.device):
        if value.type == "cuda":
            return _target_device(musa, value.index or 0)
        return value
    if isinstance(value, str):
        try:
            dev = torch.device(value)
        except (RuntimeError, ValueError):
            return value
        if dev.type == "cuda":
            return _target_device(musa, dev.index or 0)
        return value
    return value


# ---------------------------------------------------------------------------
# The torch.cuda -> torch.musa shim
# ---------------------------------------------------------------------------
def _forward(name: str, default=None):
    """Build a forwarding callable for ``musa.<name>`` with a benign fallback.

    The real implementation is read from the snapshot taken before any
    ``torch.cuda.*`` attribute is replaced: on MUSA images where ``torch.musa``
    aliases ``torch.cuda``, a late ``getattr`` would resolve to our own wrapper
    and recurse forever.
    """
    fns = _STATE.get("musa_fns") or {}
    fn = fns.get(name)
    if fn is None:
        musa = _STATE.get("musa")
        fn = getattr(musa, name, None) if musa is not None else None

    def call(*args, **kwargs):
        args = tuple(_coerce_device(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _coerce_device(kwargs["device"])
        if callable(fn):
            return fn(*args, **kwargs)
        if callable(default):
            return default(*args, **kwargs)
        return default

    return call


def _split_linear(input, weight, bias=None):
    if input.dim() >= 2 and not input.is_contiguous():
        input = input.contiguous()
    n_out = weight.shape[0]
    linear = _STATE["linear_orig"]
    if n_out <= _LINEAR_MAX_OUT_FEATURES:
        return linear(input, weight, bias)
    pieces = []
    for start in range(0, n_out, _LINEAR_CHUNK):
        end = min(n_out, start + _LINEAR_CHUNK)
        pieces.append(linear(input, weight[start:end], None if bias is None else bias[start:end]))
    return torch.cat(pieces, dim=-1)


def _install_linear_shim() -> None:
    if _STATE["linear_shim_installed"]:
        return
    _STATE["linear_orig"] = torch.nn.functional.linear
    torch.nn.functional.linear = _split_linear
    _STATE["linear_shim_installed"] = True
    if os.environ.get("MUSA_COMPAT_VERBOSE"):
        print(
            f"[musa_compat] F.linear shim: out_features > {_LINEAR_MAX_OUT_FEATURES} split into "
            f"{_LINEAR_CHUNK}-row chunks; non-contiguous inputs made contiguous",
            flush=True,
        )


def _install_musa_shim(musa) -> None:
    if _STATE["shim_installed"]:
        return

    # Snapshot the originals *before* overwriting torch.cuda.*: torch.musa may be
    # the same module object as torch.cuda on real MUSA images.
    _STATE["musa_fns"] = {
        name: getattr(musa, name, None)
        for name in (
            "is_available", "device_count", "current_device", "set_device",
            "get_device_name", "get_device_properties", "get_device_capability",
            "is_initialized", "max_memory_allocated", "memory_allocated",
            "reset_peak_memory_stats", "empty_cache", "synchronize",
            "get_rng_state_all", "set_rng_state_all", "manual_seed_all",
        )
    }

    torch.cuda.is_available = _forward("is_available", False)  # type: ignore[assignment]
    torch.cuda.device_count = _forward("device_count", 1)  # type: ignore[assignment]
    torch.cuda.current_device = _forward("current_device", 0)  # type: ignore[assignment]
    torch.cuda.set_device = _forward("set_device", None)  # type: ignore[assignment]
    torch.cuda.get_device_name = _forward("get_device_name", "MUSA device")  # type: ignore[assignment]
    torch.cuda.get_device_properties = _forward("get_device_properties", None)  # type: ignore[assignment]
    torch.cuda.get_device_capability = _forward("get_device_capability", (0, 0))  # type: ignore[assignment]
    torch.cuda.is_initialized = _forward("is_initialized", True)  # type: ignore[assignment]
    torch.cuda.max_memory_allocated = _forward("max_memory_allocated", 0)  # type: ignore[assignment]
    torch.cuda.memory_allocated = _forward("memory_allocated", 0)  # type: ignore[assignment]
    torch.cuda.reset_peak_memory_stats = _forward("reset_peak_memory_stats", None)  # type: ignore[assignment]
    torch.cuda.empty_cache = _forward("empty_cache", None)  # type: ignore[assignment]
    torch.cuda.synchronize = _forward("synchronize", None)  # type: ignore[assignment]
    torch.cuda.get_rng_state_all = _forward(  # type: ignore[assignment]
        "get_rng_state_all", lambda: [torch.get_rng_state()]
    )
    # Guard ``torch.cuda.set_rng_state_all`` against cross-vendor checkpoint resume:
    # e.g. resuming an NVIDIA ByteTensor[16] RNG state onto MUSA (or vice-versa).
    raw_set_rng = _forward("set_rng_state_all", None)

    def _safe_set_rng_state_all(states, *a, **k):
        try:
            return raw_set_rng(states, *a, **k)
        except Exception as exc:  # noqa: BLE001
            print(f"[musa_compat] [WARN] skipped incompatible device RNG state on resume: {exc}", flush=True)
            return None

    torch.cuda.set_rng_state_all = _safe_set_rng_state_all  # type: ignore[assignment]
    torch.cuda.manual_seed_all = _forward("manual_seed_all", lambda *a, **k: None)  # type: ignore[assignment]

    # ``train_args.json`` records ``torch.version.cuda``; make it readable on MUSA.
    version = getattr(musa, "__version__", None) or "unknown"
    _STATE["version_cuda_original"] = torch.version.cuda
    if torch.version.cuda is None:
        torch.version.cuda = f"musa-{version}"

    tensor_to = torch.Tensor.to
    module_to = torch.nn.Module.to

    def tensor_to_(self, *args, **kwargs):
        args = tuple(_coerce_device(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _coerce_device(kwargs["device"])
        return tensor_to(self, *args, **kwargs)

    def module_to_(self, *args, **kwargs):
        args = tuple(_coerce_device(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _coerce_device(kwargs["device"])
        return module_to(self, *args, **kwargs)

    def tensor_cuda_(self, device=None, non_blocking: bool = False, **kwargs):
        target = _target_device(musa, 0) if device is None else _coerce_device(device)
        return tensor_to_(self, target, non_blocking=non_blocking, **kwargs)

    def module_cuda_(self, device=None, **kwargs):
        target = _target_device(musa, 0) if device is None else _coerce_device(device)
        return module_to_(self, target, **kwargs)

    torch.Tensor.to = tensor_to_  # type: ignore[assignment]
    torch.nn.Module.to = module_to_  # type: ignore[assignment]
    torch.Tensor.cuda = tensor_cuda_  # type: ignore[assignment]
    torch.nn.Module.cuda = module_cuda_  # type: ignore[assignment]

    _STATE["shim_installed"] = True


def setup_accelerator(verbose: bool = False) -> str:
    """Detect and prepare the best available backend.

    Returns ``"cuda"``, ``"musa"`` or ``"cpu"``.  Idempotent; the first call fixes
    the backend, later calls return the cached value.
    """
    cached = _STATE["backend"]
    if cached is not None:
        if verbose and cached != "cpu":
            print(_summary_line(), flush=True)
        return cached

    musa = _load_torch_musa()
    if musa is not None:
        _STATE["musa"] = musa
        if _torchada_available():
            _orig_ta_set_rng = torch.cuda.set_rng_state_all

            def _ta_safe_set_rng(states, *a, **k):
                try:
                    return _orig_ta_set_rng(states, *a, **k)
                except Exception as exc:  # noqa: BLE001
                    print(f"[musa_compat] [WARN] skipped incompatible device RNG state on resume: {exc}", flush=True)
                    return None

            torch.cuda.set_rng_state_all = _ta_safe_set_rng  # type: ignore[assignment]
            _STATE.update(backend="musa", target="cuda:0", torchada=True)
        else:
            _install_musa_shim(musa)
            _STATE.update(backend="musa", target=_target_device(musa, 0), torchada=False)
        _install_linear_shim()
        if verbose:
            print(_summary_line(), flush=True)
        return "musa"

    if torch.cuda.is_available():
        _STATE.update(backend="cuda", target="cuda:0", torchada=False)
        if verbose:
            print(_summary_line(), flush=True)
        return "cuda"

    _STATE.update(backend="cpu", target="cpu", torchada=False)
    if verbose:
        print("[musa_compat] no CUDA/MUSA accelerator: keeping CPU fallback", flush=True)
    return "cpu"


def backend() -> str:
    return setup_accelerator(verbose=False)


def is_musa() -> bool:
    return backend() == "musa"


def using_torchada() -> bool:
    return bool(_STATE.get("torchada"))


def target_device() -> str:
    setup_accelerator(verbose=False)
    return str(_STATE.get("target") or "cpu")


def vram_gib(index: int = 0) -> int:
    """Total device memory in GiB (0 when no accelerator is available)."""
    if setup_accelerator(verbose=False) == "cpu":
        return 0
    try:
        props = torch.cuda.get_device_properties(index)
        return int(int(props.total_memory) // (1024**3))
    except Exception:  # noqa: BLE001
        return 0


def accelerator_summary() -> str:
    """One-line ``"<backend> <vram_gib>"`` used by ``run_3layer_ternary.sh``."""
    return f"{backend()} {vram_gib()}"


def _summary_line() -> str:
    b = _STATE.get("backend")
    if b == "musa":
        via = "torchada" if _STATE.get("torchada") else "torch_musa shim"
        return f"[musa_compat] MUSA backend via {via}: {vram_gib()} GiB at {_STATE.get('target')}"
    if b == "cuda":
        return f"[musa_compat] CUDA backend: {vram_gib()} GiB"
    return "[musa_compat] CPU backend"


# ---------------------------------------------------------------------------
# Trainer-only torch view (factory functions with device=)
# ---------------------------------------------------------------------------
class AcceleratorTorchView:
    """A ``torch`` stand-in whose factory functions coerce ``cuda`` -> target device.

    Only the trainer module's ``torch`` namespace is replaced.  ``torch.empty`` is
    never wrapped, so safetensors keeps adopting its mmap.
    """

    def __init__(self, coerce=None) -> None:
        self._coerce = coerce or _coerce_device
        self._wrapped: dict[str, Any] = {}

    def __getattr__(self, name: str):
        if name not in _COERCE_FACTORIES:
            return getattr(torch, name)
        cached = self._wrapped.get(name)
        if cached is None:
            target = getattr(torch, name)

            def wrapper(*a, **k):
                if "device" in k:
                    k["device"] = self._coerce(k["device"])
                return target(*a, **k)

            wrapper.__name__ = name
            self._wrapped[name] = wrapper
            cached = wrapper
        return cached


def install_trainer_device_view(trainer, coerce=None) -> None:
    trainer.torch = AcceleratorTorchView(coerce)


# ---------------------------------------------------------------------------
# SDPA GQA / 4D-mask self-check
# ---------------------------------------------------------------------------
_PROBE_Q_HEADS = 8
_PROBE_KV_HEADS = 2
_PROBE_T = 16
_PROBE_S = 32
_PROBE_D = 64


def _probe_tensors(device, dtype):
    torch.manual_seed(1234)
    q = torch.randn(2, _PROBE_Q_HEADS, _PROBE_T, _PROBE_D, device=device, dtype=dtype)
    k = torch.randn(2, _PROBE_KV_HEADS, _PROBE_S, _PROBE_D, device=device, dtype=dtype)
    v = torch.randn(2, _PROBE_KV_HEADS, _PROBE_S, _PROBE_D, device=device, dtype=dtype)
    mask = torch.ones(2, 1, _PROBE_T, _PROBE_S, device=device, dtype=torch.bool)
    mask[..., : _PROBE_S // 4] = False  # real 4D bool mask, not an all-true no-op
    return q, k, v, mask


def _sdpa_forward_backward(device, dtype, enable_gqa: bool) -> None:
    q, k, v, mask = _probe_tensors(device, dtype)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    leaves = (("q", q), ("k", k), ("v", v))
    kk, vv = k, v
    if not enable_gqa and k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        kk = k.repeat_interleave(rep, dim=1)
        vv = v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask, enable_gqa=enable_gqa)
    out.float().square().mean().backward()
    for name, t in leaves:
        if t.grad is None or not bool(torch.isfinite(t.grad).all()):
            raise RuntimeError(f"SDPA backward produced missing/non-finite grad for {name}")


def sdpa_probe(device=None, dtype=None) -> dict:
    """Run real forward+backward SDPA on ``device`` and report what works.

    Returns ``{"device", "gqa": bool, "sdpa": bool, "errors": {...}}``.  It uses
    the trainer's shape family (GQA 8/2 heads, T=16, S=32, 4D bool mask, backward)
    so a muDNN backend that only lacks ``enable_gqa`` is distinguished from one
    whose masked SDPA itself is broken.
    """
    setup_accelerator(verbose=False)
    if device is None:
        device = _STATE.get("target") or "cpu"
    try:
        dev = torch.device(device)
    except (RuntimeError, ValueError):
        dev = torch.device("cpu")
    if dtype is None:
        dtype = torch.float32 if dev.type == "cpu" else torch.bfloat16

    errors: dict[str, str] = {}
    gqa_ok = masked_ok = False
    try:
        _sdpa_forward_backward(dev, dtype, enable_gqa=True)
        gqa_ok = True
    except Exception as exc:  # noqa: BLE001
        errors["gqa"] = f"{type(exc).__name__}: {exc}"
    try:
        _sdpa_forward_backward(dev, dtype, enable_gqa=False)
        masked_ok = True
    except Exception as exc:  # noqa: BLE001
        errors["sdpa"] = f"{type(exc).__name__}: {exc}"
    return {"device": str(dev), "gqa": gqa_ok, "sdpa": masked_ok, "errors": errors}


_ORIG_SDPA = F.scaled_dot_product_attention


def sdpa_flash_chunked(q, k, v, chunk: int = 16, **kwargs):
    """Flash SDPA in B<=chunk slices.

    mp22 flash backward is broken for the draft attention shape once B>=32
    (B=32 fails at launch, B=64 returns non-finite grads silently) and the
    math backward is non-finite at B=64, so every draft SDPA call is kept at
    B<=16.  ``_ORIG_SDPA`` is captured at import time so this helper still
    works when callers monkeypatch ``F.scaled_dot_product_attention``.
    """
    if q.shape[0] <= chunk:
        return _ORIG_SDPA(q, k, v, **kwargs)
    outs = []
    for s in range(0, q.shape[0], chunk):
        kw = dict(kwargs)
        m = kw.get("attn_mask")
        if m is not None and torch.is_tensor(m) and m.shape[0] == q.shape[0]:
            kw["attn_mask"] = m[s:s + chunk]
        outs.append(_ORIG_SDPA(q[s:s + chunk], k[s:s + chunk], v[s:s + chunk], **kw))
    return torch.cat(outs, 0)


def sdpa_matmul(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale=None,
    enable_gqa: bool = False,
):
    """Pure ``matmul -> mask -> softmax(fp32) -> matmul`` SDPA replacement."""
    if enable_gqa and k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    elif k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    _max_batch = 32
    if q.dim() >= 3 and q.shape[0] > _max_batch:
        _outs = []
        for _i in range(0, q.shape[0], _max_batch):
            _sl = slice(_i, _i + _max_batch)
            _m = attn_mask
            if _m is not None and torch.is_tensor(_m) and _m.ndim >= 1 and _m.shape[0] == q.shape[0]:
                _m = _m[_sl]
            _outs.append(sdpa_matmul(q[_sl], k[_sl], v[_sl], attn_mask=_m, dropout_p=dropout_p,
                                     is_causal=is_causal, scale=scale, enable_gqa=enable_gqa))
        return torch.cat(_outs, 0)
    compute_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)
    scale_f = float(scale) if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale_f

    if attn_mask is not None:
        m = attn_mask
        if m.dtype == torch.bool:
            if m.ndim == 3:
                m = m.unsqueeze(1)
            scores = scores.masked_fill(~m, float("-inf"))
        else:
            scores = scores + m.to(scores.dtype)
    elif is_causal:
        t, s = scores.shape[-2], scores.shape[-1]
        causal = torch.ones(t, s, dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        probs = torch.nan_to_num(probs, nan=0.0)
    if dropout_p and dropout_p > 0.0:
        probs = torch.dropout(probs, dropout_p, train=True)
    return torch.matmul(probs, vf).to(q.dtype)


class FallbackFunctional:
    """``torch.nn.functional`` proxy that replaces SDPA with pure matmul."""

    def __init__(self, force_matmul: bool = False) -> None:
        self._force_matmul = force_matmul

    def __getattr__(self, name: str):
        return getattr(F, name)

    def scaled_dot_product_attention(
        self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kwargs
    ):
        if self._force_matmul:
            return sdpa_matmul(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
        try:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kwargs
            )
        except (RuntimeError, NotImplementedError, TypeError):
            return sdpa_matmul(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )


def install_sdpa_fallback(trainer, force_matmul: bool = True) -> None:
    trainer.F = FallbackFunctional(force_matmul=force_matmul)


def _cuda_gqa_math_only(device, dtype) -> bool:
    """True if mem-efficient SDPA takes repeat-KV + 4D mask but not enable_gqa.

    The default dispatcher then falls back to math, which materializes the whole
    N*H*T*S fp32 score matrix and OOMs 24GB cards at the trainer's real shapes.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v, mask = _probe_tensors(device, dtype)
    rep = q.shape[1] // k.shape[1]
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return False
    except Exception:  # noqa: BLE001
        pass
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            F.scaled_dot_product_attention(
                q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), attn_mask=mask
            )
        return True
    except Exception:  # noqa: BLE001
        return False


def configure_trainer_sdpa(trainer, device=None, dtype=None, verbose: bool = True) -> dict:
    """Probe real SDPA on the accelerator and patch the imported trainer module.

    * ``trainer._SDPA_HAS_GQA`` / ``_SDPA_GQA`` are set to the probed result.
    * If masked non-GQA SDPA also fails, ``trainer.F`` becomes a fallback proxy.
    """
    info = sdpa_probe(device=device, dtype=dtype)
    ok = bool(info["gqa"])
    if ok and _STATE.get("backend") == "cuda" and _cuda_gqa_math_only(
        info["device"], dtype if dtype is not None else torch.bfloat16
    ):
        ok = False
        info["gqa"] = False
        info["errors"]["gqa_memory"] = (
            "mem-efficient rejects enable_gqa+4D mask; math would materialize N*H*T*S fp32"
        )
    setattr(trainer, "_SDPA_HAS_GQA", ok)
    setattr(trainer, "_SDPA_GQA", ok)  # handoff spelling; harmless alias
    info["fallback_installed"] = False
    if not info["sdpa"]:
        install_sdpa_fallback(trainer)
        info["fallback_installed"] = True
    if verbose:
        if info["gqa"]:
            print(f"[musa_compat] SDPA GQA + 4D bool mask ok on {info['device']}", flush=True)
        else:
            print(
                f"[musa_compat] SDPA GQA probe failed on {info['device']} -> "
                f"trainer._SDPA_HAS_GQA=False (repeat_kv branch)",
                flush=True,
            )
            for key, err in info["errors"].items():
                print(f"[musa_compat]   {key}: {err}", flush=True)
        if info["fallback_installed"]:
            print("[musa_compat] masked SDPA also failed -> matmul softmax fallback installed", flush=True)
    return info


_GDN_CHUNK_BT = 0


def install_gdn_chunk32(bt: int = None) -> int:
    """Run fla's GDN forward pipeline at a smaller chunk size (MUSA teacher).

    The teacher forward runs under ``torch.no_grad`` and the 5L draft uses SDPA,
    so fla's autograd backward (which assumes chunk 64) is never exercised.
    ``DSPINE_GDN_CHUNK=64`` disables; unset/32 installs BT=32 (2.02x per layer).
    """
    global _GDN_CHUNK_BT
    if _GDN_CHUNK_BT:
        return _GDN_CHUNK_BT
    if bt is None:
        bt = int(os.environ.get("DSPINE_GDN_CHUNK", "32"))
    if bt == 64:
        return 0
    import fla.ops.gated_delta_rule.chunk as fch
    from fla.ops.utils import chunk_local_cumsum, solve_tril
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.common.chunk_o import chunk_fwd_o
    from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd

    def _fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None):
        g = chunk_local_cumsum(g, chunk_size=bt, cu_seqlens=cu_seqlens)
        A = chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, cu_seqlens=cu_seqlens,
                                     chunk_size=bt, output_dtype=torch.float32)
        A = solve_tril(A=A, cu_seqlens=cu_seqlens, output_dtype=k.dtype)
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=g, cu_seqlens=cu_seqlens)
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, initial_state=initial_state,
            output_final_state=output_final_state, cu_seqlens=cu_seqlens, chunk_size=bt)
        o = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=g, scale=scale,
                        cu_seqlens=cu_seqlens, chunk_size=bt)
        return g, o, A, final_state

    fch.chunk_gated_delta_rule_fwd = _fwd
    _GDN_CHUNK_BT = bt
    print(f"[musa_compat] GDN chunk_size -> {bt} (teacher no_grad)", flush=True)
    return bt
