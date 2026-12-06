"""LSQ (learnable-scale) QAT overlay for the DSpine draft MLPs.

The trainer files ``03_train_dspine.py`` and
``dspine_3layer_prune/03_train_dspine_3l.py`` are red lines: they are never
edited.  This module patches the already-imported trainer *module object* at
load time, exactly like ``musa_compat.py`` does for devices/SDPA:

* ``DraftMLP`` gains one fp32 log-scale parameter per (output row, 64-group),
  matching the granularity of the deployed ``q4_g64_fp16`` format.  The scales
  are initialised lazily (``amax/7``) on the first forward after QAT switches
  on, so the unmodified init checkpoint can be loaded first.
* ``DraftMLP.forward`` uses a fake-Q4 quantizer with the LSQ gradient rule
  (STE for weights, ``q - x`` correction for the scale) and the scale rounded
  through binary16, matching the deployed ``*_fp16`` scale words.
* The LSQ parameters are pulled out of the trainer's AdamW right after the
  optimizer is built and driven by their own AdamW with a cosine schedule over
  the QAT phase (``LSQ_ALPHA_LR`` / ``LSQ_ALPHA_STEPS`` env vars).  When
  ``LSQ_TOTAL_STEPS`` is set the weight schedule is clamped to that many steps,
  so the LR actually anneals when the run is capped by ``--max-opt-steps``.
  With ``LSQ_PROGRESS_FILE`` set, every optimizer step writes
  ``{"main_steps": N, "alpha_steps": M}`` so callers can assert the run
  actually reached its target instead of treating ``--max-opt-steps`` as a
  completion guarantee.
* ``DSpineTrainModel.load_state_dict`` ignores the extra ``_lsq_*`` keys so
  the trainer's strict missing/unexpected check still passes.
* Checkpoints keep the scales (``_lsq_rho_*`` / ``_lsq_ready``); use
  ``bake_lsq_export`` before export to fold them into the weights and emit the
  ``lsq_scales.safetensors`` sidecar that ``dspine_lsq_q4mid_override.py``
  stores verbatim as the artifact's per-group scales.  ``strip_lsq_export``
  removes the auxiliary keys without baking (Q8 A/B from master weights).

Algorithm definition (LSQ *variant*, not the paper's exact objective): the
weight gradient is a full straight-through estimator (identical to the
red-line QAT, including outside the clipping range), the scale gradient is the
LSQ ``q - x`` rule inside the quantisation range and ``q`` outside, without
the paper's ``1/sqrt(N*Qp)`` normalisation — the normalisation is folded into
the separate AdamW LR (``LSQ_ALPHA_LR``).  Results therefore measure
"learnable per-group scales on top of the existing STE QAT", not textbook LSQ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import types
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

GROUP = 64
QMIN, QMAX = -8.0, 7.0
MIN_SCALE = 1e-6
RHO_MIN = math.log(MIN_SCALE)
RHO_MAX = math.log(1e2)
PROJS = ("gate", "up", "down")
_WEIGHT_SUFFIX = {f"{p}_proj.weight": f"_lsq_rho_{p}" for p in PROJS}
SIDECAR = "lsq_scales.safetensors"
PROGRESS_ENV = "LSQ_PROGRESS_FILE"
RED_LINE_FILES = (
    "03_train_dspine.py",
    "dspine_3layer_prune/03_train_dspine_3l.py",
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass
class LsqConfig:
    alpha_lr: float = None
    alpha_steps: int = None
    group: int = GROUP
    qmin: float = QMIN
    qmax: float = QMAX
    verbose: bool = True

    def __post_init__(self):
        if self.alpha_lr is None:
            self.alpha_lr = _env_float("LSQ_ALPHA_LR", 5e-3)
        if self.alpha_steps is None:
            self.alpha_steps = _env_int("LSQ_ALPHA_STEPS", 600)
        if self.alpha_steps < 1:
            self.alpha_steps = 1


def _fp16_round(a: torch.Tensor) -> torch.Tensor:
    """Round a positive scale through binary16 exactly as the artifact stores it."""
    return a.half().float()


def _fp16_ste(a: torch.Tensor) -> torch.Tensor:
    """fp16 rounding of the forward scale with a straight-through identity gradient."""
    return a + (_fp16_round(a) - a).detach()


def _init_rho_(weight: torch.Tensor, group: int) -> torch.Tensor:
    """Per-(row, group) log-scale initialised at amax/QMAX, shape [n, k//group]."""
    n, k = weight.shape
    g = weight.detach().float().view(n, k // group, group)
    amax = g.abs().amax(dim=-1)
    return (amax / QMAX).clamp_(min=MIN_SCALE).log()


def _fake_q4_lsq(w: torch.Tensor, rho: torch.Tensor, group: int,
                 qmin: float = QMIN, qmax: float = QMAX) -> torch.Tensor:
    """No-grad reference: fp16(exp(rho)) * clamp(round(w / fp16(exp(rho))))."""
    w32 = w.float()
    n, k = w32.shape
    a = _fp16_round(torch.exp(rho.detach().float())).view(n, k // group, 1)
    q = torch.clamp(torch.round(w32.view(n, k // group, group) / a), qmin, qmax)
    return (q * a).view(n, k).to(w.dtype)


class _LsqQ4Fn(torch.autograd.Function):
    """Fake-Q4 with LSQ gradients (STE for w, q-x correction for log-scale)."""

    @staticmethod
    def forward(ctx, w, rho, qmin, qmax, group):
        w32 = w.float()
        n, k = w32.shape
        a = _fp16_ste(torch.exp(rho.float())).view(n, k // group, 1)
        x = w32.view(n, k // group, group) / a
        q = torch.clamp(torch.round(x), qmin, qmax)
        wq = (q * a).view(n, k).to(w.dtype)
        ctx.save_for_backward(a, x, q)
        ctx.qmin = qmin
        ctx.qmax = qmax
        ctx.w_shape = (n, k)
        return wq

    @staticmethod
    def backward(ctx, grad_out):
        a, x, q = ctx.saved_tensors
        n, k = ctx.w_shape
        g = grad_out.float().reshape(n, -1, q.shape[-1])
        mask = (x >= ctx.qmin) & (x <= ctx.qmax)
        # d(wq)/d(log-scale) = q - x inside the clip range, q outside (clamp derivative 0)
        d_alpha = (g * (q - x * mask)).sum(dim=-1, keepdim=True)
        d_rho = (d_alpha * a).view(n, -1)
        return grad_out, d_rho, None, None, None


def collect_vram_stats() -> dict[str, float | None]:
    """Collect allocated, reserved, and device free/total VRAM in GiB across backends."""
    gib = float(1024**3)
    stats: dict[str, float | None] = {
        "peak_alloc_gib": 0.0,
        "peak_reserved_gib": None,
        "reserved_gib": None,
        "free_gib": None,
        "total_gib": None,
        "headroom_gib": None,
    }
    try:
        if not torch.cuda.is_available():
            return stats
    except Exception:  # noqa: BLE001
        return stats

    def _call_bytes(fn_name: str) -> int | None:
        fn = getattr(torch.cuda, fn_name, None)
        if fn is None:
            return None
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            return None

    alloc = _call_bytes("max_memory_allocated")
    if alloc is not None:
        stats["peak_alloc_gib"] = round(alloc / gib, 3)
    peak_res = _call_bytes("max_memory_reserved")
    if peak_res is not None:
        stats["peak_reserved_gib"] = round(peak_res / gib, 3)
    cur_res = _call_bytes("memory_reserved")
    if cur_res is not None:
        stats["reserved_gib"] = round(cur_res / gib, 3)

    mem_info_fn = getattr(torch.cuda, "mem_get_info", None)
    if mem_info_fn is not None:
        try:
            free_b, total_b = mem_info_fn()
            stats["free_gib"] = round(int(free_b) / gib, 3)
            stats["total_gib"] = round(int(total_b) / gib, 3)
        except Exception:  # noqa: BLE001
            pass

    if stats["total_gib"] is None:
        props_fn = getattr(torch.cuda, "get_device_properties", None)
        if props_fn is not None:
            try:
                props = props_fn(0)
                if props is not None and getattr(props, "total_memory", None) is not None:
                    stats["total_gib"] = round(int(props.total_memory) / gib, 3)
            except Exception:  # noqa: BLE001
                pass

    if stats["total_gib"] is not None and stats["peak_reserved_gib"] is not None:
        # Process-local PyTorch headroom only (excludes CUDA context and other processes);
        # never backfill free_gib when mem_get_info() is unavailable.
        stats["headroom_gib"] = round(stats["total_gib"] - stats["peak_reserved_gib"], 3)
    return stats


def format_vram_stats(stats: dict[str, float | None]) -> str:
    """Format VRAM stats dict into a concise single-line summary."""
    def _fmt(val: float | None) -> str:
        return f"{val:.2f}GiB" if val is not None else "n/a"

    return (
        f"peak_alloc={_fmt(stats.get('peak_alloc_gib'))} "
        f"peak_reserved={_fmt(stats.get('peak_reserved_gib'))} "
        f"free={_fmt(stats.get('free_gib'))} "
        f"total={_fmt(stats.get('total_gib'))} "
        f"headroom={_fmt(stats.get('headroom_gib'))}"
    )


def _write_progress(main_steps: int, alpha_steps: int,
                    vram: dict[str, float | None] | None = None) -> None:
    path = os.environ.get(PROGRESS_ENV, "")
    if not path:
        return
    try:
        payload: dict[str, object] = {"main_steps": main_steps, "alpha_steps": alpha_steps}
        if vram is not None:
            payload["vram"] = vram
        tmp = Path(path + ".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(path)
    except OSError:
        pass


def install(trainer, cfg: LsqConfig | None = None):
    """Patch the trainer module object in place and return the shared state dict."""
    cfg = cfg or LsqConfig()
    if getattr(trainer, "_LSQ", None) is not None:
        return trainer._LSQ

    state = {"cfg": cfg, "steps": 0, "main_steps": 0, "opt": None}
    trainer._LSQ = state

    DraftMLP = trainer.DraftMLP
    orig_init = DraftMLP.__init__
    orig_forward = DraftMLP.forward

    def patched_init(self, hidden_size, intermediate_size):
        orig_init(self, hidden_size, intermediate_size)
        for name in PROJS:
            w = getattr(self, f"{name}_proj").weight
            n, k = w.shape
            if k % cfg.group:
                raise ValueError(f"LSQ needs k % {cfg.group} == 0, got {name}_proj {n}x{k}")
            rho = nn.Parameter(torch.zeros(n, k // cfg.group, dtype=torch.float32))
            rho._lsq_alpha = True
            self.register_parameter(f"_lsq_rho_{name}", rho)
        self.register_buffer("_lsq_ready", torch.zeros((), dtype=torch.int64), persistent=True)

    def patched_forward(self, x):
        if not getattr(self, "qat_active", False):
            return orig_forward(self, x)
        if not bool(self._lsq_ready.item()):
            with torch.no_grad():
                for name in PROJS:
                    getattr(self, f"_lsq_rho_{name}").copy_(
                        _init_rho_(getattr(self, f"{name}_proj").weight, cfg.group)
                    )
                self._lsq_ready.fill_(1)
        wg = _LsqQ4Fn.apply(self.gate_proj.weight, self._lsq_rho_gate, cfg.qmin, cfg.qmax, cfg.group)
        wu = _LsqQ4Fn.apply(self.up_proj.weight, self._lsq_rho_up, cfg.qmin, cfg.qmax, cfg.group)
        wd = _LsqQ4Fn.apply(self.down_proj.weight, self._lsq_rho_down, cfg.qmin, cfg.qmax, cfg.group)
        return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

    DraftMLP.__init__ = patched_init
    DraftMLP.forward = patched_forward

    Model = trainer.DSpineTrainModel
    orig_load = Model.load_state_dict

    def patched_load(self, state_dict, *args, **kwargs):
        res = orig_load(self, state_dict, *args, **kwargs)
        # Only a clean BF16 init checkpoint (zero _lsq_* keys) may omit the lazy
        # LSQ parameters/buffers. Any checkpoint carrying at least one _lsq_* key
        # is treated as an LSQ checkpoint and must supply the complete set.
        if any("_lsq_" in k for k in state_dict):
            return res
        missing = [k for k in res.missing_keys if "_lsq_" not in k]
        unexpected = [k for k in res.unexpected_keys if "_lsq_" not in k]
        return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)

    Model.load_state_dict = patched_load

    orig_sched = trainer.get_cosine_schedule_with_warmup
    total_env = os.environ.get("LSQ_TOTAL_STEPS", "")

    def patched_sched(opt, *args, **kwargs):
        total_val = os.environ.get("LSQ_TOTAL_STEPS", "") or total_env
        warmup_ratio_val = os.environ.get("LSQ_WARMUP_RATIO", "")
        if total_val:
            args = list(args)
            if len(args) >= 2:
                orig_warmup = int(args[0])
                orig_total = int(args[1])
                clamped = min(orig_total, int(total_val))
                args[1] = clamped
                if clamped < orig_total:
                    if warmup_ratio_val:
                        new_warmup = min(clamped, max(5, int(clamped * float(warmup_ratio_val))))
                    elif orig_total > 0 and orig_warmup > 0:
                        new_warmup = min(clamped, max(5, round(orig_warmup * clamped / orig_total)))
                    else:
                        new_warmup = min(clamped, orig_warmup)
                    args[0] = new_warmup
                    if cfg.verbose:
                        print(
                            f"[LSQ] weight schedule clamped to {clamped} steps "
                            f"(warmup {orig_warmup} -> {new_warmup})",
                            flush=True,
                        )
                elif cfg.verbose:
                    print(f"[LSQ] weight schedule clamped to {clamped} steps", flush=True)
        alphas = [p for grp in opt.param_groups for p in grp["params"]
                  if getattr(p, "_lsq_alpha", False)]
        if alphas:
            for grp in opt.param_groups:
                grp["params"] = [p for p in grp["params"] if not getattr(p, "_lsq_alpha", False)]
            lsq_opt = torch.optim.AdamW(alphas, lr=cfg.alpha_lr, weight_decay=0.0,
                                        betas=(0.9, 0.99))
            state["opt"] = lsq_opt
            orig_step = opt.step
            warned = {"nan": False}

            def step(self_opt, closure=None, *a, **k):
                res = orig_step(closure, *a, **k)
                state["main_steps"] += 1
                if any(p.grad is not None for p in alphas):
                    k_i = state["steps"]
                    frac = min(1.0, k_i / max(1, cfg.alpha_steps))
                    lr = cfg.alpha_lr * 0.5 * (1.0 + math.cos(math.pi * frac))
                    for grp in lsq_opt.param_groups:
                        grp["lr"] = lr
                    lsq_opt.step()
                    lsq_opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        for p in alphas:
                            if not torch.isfinite(p).all():
                                if not warned["nan"]:
                                    print("[LSQ] WARNING: non-finite scale, reverting to clamp", flush=True)
                                    warned["nan"] = True
                                p.nan_to_num_(nan=0.0, posinf=RHO_MAX, neginf=RHO_MIN)
                            p.clamp_(RHO_MIN, RHO_MAX)
                    state["steps"] = k_i + 1
                    if cfg.verbose and k_i % 50 == 0:
                        print(f"[LSQ] alpha_step={k_i} lr={lr:.2e}", flush=True)
                vram = collect_vram_stats()
                _write_progress(state["main_steps"], state["steps"], vram)
                total_target = int(total_val) if total_val else 0
                if cfg.verbose and (
                    state["main_steps"] == 1
                    or state["main_steps"] % 10 == 0
                    or (total_target > 0 and state["main_steps"] >= total_target)
                ):
                    print(
                        f"[LSQ] step={state['main_steps']} peak_vram {format_vram_stats(vram)}",
                        flush=True,
                    )
                return res

            opt.step = types.MethodType(step, opt)
            if cfg.verbose:
                print(f"[LSQ] installed: {sum(p.numel() for p in alphas)} scale params, "
                      f"alpha_lr={cfg.alpha_lr:.2e}, alpha_steps={cfg.alpha_steps}", flush=True)
        return orig_sched(opt, *args, **kwargs)

    trainer.get_cosine_schedule_with_warmup = patched_sched
    if cfg.verbose:
        print("[LSQ] DraftMLP/DSpineTrainModel/scheduler patched (red-line files untouched)", flush=True)
    return state


def _logical_name(weight_key: str) -> str:
    """'layers.0.mlp.gate_proj.weight' -> 'dspine/layers/0/mlp/gate' (converter naming)."""
    return "dspine/" + weight_key[: -len("_proj.weight")].replace(".", "/")


def _ready_key_for(weight_key: str) -> str:
    """Sibling ``_lsq_ready`` buffer key for a weight key (full model or bare MLP)."""
    marker = ".mlp."
    idx = weight_key.rfind(marker)
    if idx >= 0:
        return weight_key[: idx + len(marker)] + "_lsq_ready"
    return "_lsq_ready"


def _expected_mlp_weights(sd: dict[str, torch.Tensor], src: Path) -> list[str]:
    """Return all MLP projection weight keys expected by the checkpoint."""
    weight_keys = sorted(k for k in sd if any(k.endswith(s) for s in _WEIGHT_SUFFIX))
    cfg_path = src / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        n_layers = cfg.get("num_hidden_layers")
        if n_layers is not None:
            n_layers = int(n_layers)
            expected = [
                f"layers.{i}.mlp.{p}_proj.weight"
                for i in range(n_layers)
                for p in PROJS
            ]
            missing_w = [k for k in expected if k not in sd]
            if missing_w:
                raise RuntimeError(
                    f"{src}: config.json expects {n_layers} layers ({3 * n_layers} MLP projections), "
                    f"missing weights {missing_w}"
                )
            extra_w = [k for k in weight_keys if k not in set(expected)]
            if extra_w:
                raise RuntimeError(
                    f"{src}: unexpected MLP projection weights for {n_layers}-layer model: {extra_w}"
                )
            return expected
    if not weight_keys:
        raise RuntimeError(f"{src}: no MLP projection weights found in model.safetensors")
    return weight_keys


def _assert_finite_tensor(name: str, tensor: torch.Tensor, src: Path | str,
                          chunk_elems: int = 4_194_304) -> None:
    """Raise RuntimeError naming ``name`` if any floating-point element is NaN or Inf."""
    if not tensor.is_floating_point():
        return
    flat = tensor.detach().reshape(-1)
    for offset in range(0, flat.numel(), chunk_elems):
        if not bool(torch.isfinite(flat[offset : offset + chunk_elems]).all().item()):
            raise RuntimeError(f"{src}: non-finite value(s) detected in tensor {name!r}")


def _check_finite_tensors(tensors: dict[str, torch.Tensor], src: Path | str,
                          *, skip_lsq: bool = True) -> None:
    """Validate all floating-point tensors in ``tensors`` are finite, chunked."""
    for key, value in tensors.items():
        if skip_lsq and "_lsq_" in key:
            continue
        _assert_finite_tensor(key, value, src)


def bake_lsq_export(src_dir, dst_dir, allow_uninit: bool = False) -> dict:
    """Fold learned scales into MLP weights and emit the LSQ scale sidecar.

    Validates every expected MLP projection weight (from ``config.json``
    ``num_hidden_layers`` when present, and all MLP projection weights in
    ``model.safetensors``) for its ``_lsq_rho_*`` scale and sibling
    ``_lsq_ready == 1`` buffer.  Checkpoints saved before QAT keep ready=0
    and are refused: baking those would use ``exp(0) = 1.0`` and round the
    weights to integers.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    sd = load_file(str(src / "model.safetensors"))
    expected_weights = _expected_mlp_weights(sd, src)
    expected_lsq_keys: set[str] = set()
    ready: dict[str, int] = {}
    missing_lsq: set[str] = set()
    unready: set[str] = set()
    weight_to_rho: dict[str, str] = {}
    for w_key in expected_weights:
        suffix = next(s for s in _WEIGHT_SUFFIX if w_key.endswith(s))
        rho_key = w_key[: -len(suffix)] + _WEIGHT_SUFFIX[suffix]
        rk = _ready_key_for(w_key)
        weight_to_rho[w_key] = rho_key
        expected_lsq_keys.add(rho_key)
        expected_lsq_keys.add(rk)
        if rho_key not in sd:
            missing_lsq.add(rho_key)
        if rk not in sd:
            missing_lsq.add(rk)
        elif rk not in ready:
            val = int(sd[rk].item())
            ready[rk] = val
            if val != 1:
                unready.add(rk)

    if missing_lsq:
        raise RuntimeError(
            f"{src}: incomplete LSQ checkpoint; missing {len(missing_lsq)} expected "
            f"LSQ key(s): {sorted(missing_lsq)}"
        )
    stray_lsq = sorted(k for k in sd if "_lsq_" in k and k not in expected_lsq_keys)
    if stray_lsq:
        raise RuntimeError(f"{src}: unexpected LSQ key(s) in checkpoint: {stray_lsq}")
    if unready and not allow_uninit:
        raise RuntimeError(
            f"{src}: LSQ scales are uninitialised for {sorted(unready)} "
            "(checkpoint written before QAT); refusing to bake exp(0)=1.0 scales"
        )
    _check_finite_tensors(sd, src, skip_lsq=True)
    out = {}
    sidecar = {}
    baked = 0
    for key, value in sd.items():
        if "_lsq_" in key:
            continue
        rho_key = weight_to_rho.get(key)
        if rho_key is not None:
            n, k = value.shape
            rho = sd[rho_key]
            if tuple(rho.shape) != (n, k // GROUP):
                raise RuntimeError(f"{key}: scale shape {tuple(rho.shape)} != {(n, k // GROUP)}")
            a16 = _fp16_round(torch.exp(rho.float()))
            if not torch.isfinite(a16).all() or not (a16 > 0).all():
                raise RuntimeError(f"{key}: non-finite or non-positive learned scale")
            value = _fake_q4_lsq(value, rho, GROUP)
            _assert_finite_tensor(key, value, src)
            sidecar[_logical_name(key)] = a16.to(torch.float16)
            baked += 1
        out[key] = value
    if baked != len(expected_weights) or len(sidecar) != len(expected_weights):
        raise RuntimeError(
            f"{src}: baked {baked}/{len(expected_weights)} MLP weights "
            f"(sidecar={len(sidecar)})"
        )
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst / "model.safetensors"))
    shutil.copy2(src / "config.json", dst / "config.json")
    if sidecar:
        save_file(sidecar, str(dst / SIDECAR))
    stats = {
        "weights_baked": baked,
        "tensors_written": len(out),
        "sidecar_scales": len(sidecar),
        "ready_layers": len(ready),
        "dst": str(dst),
    }
    print(f"[LSQ] baked export: {stats}", flush=True)
    return stats


def strip_lsq_export(src_dir, dst_dir) -> dict:
    """Copy the checkpoint without baking: master weights minus all _lsq_* keys."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    sd = load_file(str(src / "model.safetensors"))
    out = {k: v for k, v in sd.items() if "_lsq_" not in k}
    _check_finite_tensors(out, src, skip_lsq=False)
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst / "model.safetensors"))
    shutil.copy2(src / "config.json", dst / "config.json")
    stats = {"tensors_written": len(out), "dst": str(dst)}
    print(f"[LSQ] stripped export: {stats}", flush=True)
    return stats


def red_line_shas(train_dir=None) -> dict:
    root = Path(train_dir) if train_dir else Path(__file__).resolve().parent.parent
    return {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in RED_LINE_FILES
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare an LSQ checkpoint for export")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--allow-uninit", action="store_true",
                    help="bake a checkpoint whose scales were never trained (debug only)")
    ap.add_argument("--strip-only", action="store_true",
                    help="copy master weights and drop _lsq_* keys without baking (Q8 A/B)")
    args = ap.parse_args()
    if args.strip_only:
        stats = strip_lsq_export(args.src, args.dst)
        ok = True
    else:
        stats = bake_lsq_export(args.src, args.dst, allow_uninit=args.allow_uninit)
        ok = bool(stats["weights_baked"])
    print("red_line", red_line_shas())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())