#!/usr/bin/env python3
"""Memory-light ternary Teacher for Ternary-Bonsai-2.5-27B (PTQ1_0).

The GGUF checkpoint stores every projection as rotated ternary weights
``W_rot = vals * scales`` (2-bit trits, one FP16 scale per 128 columns).  The
dense BF16 checkpoint produced by ``02_unpack_bonsai25_gguf.py`` is

    W_unrot[n, :] = (reshape(W_rot[n, :], [-1, B]) @ H_B).flatten() * signs
    W_final       = W_unrot[row_perm, :]          # GDN qkv / z only

Because ``H_B`` is symmetric and orthogonal (``H_B @ H_B.T = I``), the linear
layer output can be computed without ever materialising ``W_unrot``:

    y = ((x * signs) reshaped [-1, B] @ H_B).flatten() @ W_rot.T
      = x_tilde @ W_rot.T

``TernaryHadamardLinear`` therefore keeps only

* ``packed``  uint8 ``[N, K // 4]``   (four 2-bit trits per byte)
* ``scales``  float16 ``[N, K // 128]``

and unpacks one row-chunk of ``W_rot`` to BF16 inside ``forward`` just long
enough to run a cuBLAS GEMM.  ``row_perm`` is applied offline by the packer, so
``forward`` never copies rows.

The single ``[B, B]`` Hadamard matrix and the per-width ``signs`` vectors live in
a process-wide registry keyed by ``(device, dtype, width)``.  Every one of the
~300 ternary modules shares the exact same tensor objects, so the matrices are
never duplicated per module.

``load_ternary_bonsai_teacher`` builds the HF ``Qwen3_5ForCausalLM`` skeleton on
the ``meta`` device, swaps the ternary ``nn.Linear`` modules for
``TernaryHadamardLinear``, materialises the skeleton with ``to_empty`` and then
streams the packed shards tensor-by-tensor.  Host/GPU peak is the final
resident size (~11.8 GiB), never the ~54 GiB BF16 expansion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "TernaryHadamardLinear",
    "build_sylvester_hadamard",
    "register_signs",
    "clear_hadamard_cache",
    "get_hadamard",
    "get_signs",
    "rotate_activations",
    "pack_ternary",
    "unpack_ternary",
    "load_hadamard_meta",
    "load_ternary_bonsai_teacher",
]

TERNARY_GROUP = 128
DEFAULT_BLOCK_SIZE = 1024


# ---------------------------------------------------------------------------
# Shared Hadamard / signs registry
# ---------------------------------------------------------------------------
# The values are deliberately not registered as buffers on each module: a
# ``model.to(...)`` would then create one copy per module.  A global cache per
# (device, dtype, width) guarantees one shared tensor for the whole process.
_HADAMARD_CACHE: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
_SIGNS_CACHE: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
_SIGNS_SOURCE: dict[int, torch.Tensor] = {}
_SHIFTS_CACHE: dict[str, torch.Tensor] = {}
_SHIFTS_I32_CACHE: dict[str, torch.Tensor] = {}
_DIVISORS_CACHE: dict[str, torch.Tensor] = {}
# One-time device capability probes for the 2-bit unpack.  Some torch_musa
# builds do not implement bitwise shift on uint8 ("rshift_cpu" not implemented for
# 'Byte'), so each device is probed once and cached by ``str(torch.device(...))``.
_UINT8_SHIFT_OK: dict[str, bool] = {}
_SHIFT_PATH: dict[str, str] = {}
_PROBE_PACKED = (0x64, 0x64, 0x64, 0x64)  # one byte 0b01100100 -> trits [0, 1, 2, 1]
_PROBE_TRITS = [0, 1, 2, 1]


def _device_key(device: torch.device | str) -> str:
    return str(torch.device(device))


def _shift_probe_inputs(device, dtype):
    packed = torch.tensor(_PROBE_PACKED, dtype=torch.uint8, device=device)
    shifts = torch.tensor([0, 2, 4, 6], dtype=dtype, device=device)
    expected = torch.tensor([_PROBE_TRITS] * packed.numel(), dtype=torch.int64)
    return packed, shifts, expected


def _probe_uint8_shift(device: torch.device | str) -> bool:
    """Return True iff ``(uint8.unsqueeze(-1) >> uint8_shifts) & 3`` works correctly.

    The probe is a four-byte tensor whose four packed trits decode to
    ``[0, 1, 2, 1]``.  Result is cached per device string.
    """
    key = _device_key(device)
    cached = _UINT8_SHIFT_OK.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        packed, shifts, expected = _shift_probe_inputs(device, torch.uint8)
        rows = ((packed.unsqueeze(-1) >> shifts) & 3).to(torch.int64).cpu()
        ok = bool(rows.shape == expected.shape and torch.equal(rows, expected))
    except Exception:  # noqa: BLE001 - any device-side operator failure
        ok = False
    _UINT8_SHIFT_OK[key] = ok
    return ok


def _probe_int32_shift(device: torch.device | str) -> bool:
    try:
        packed, shifts, expected = _shift_probe_inputs(device, torch.int32)
        rows = ((packed.to(torch.int32).unsqueeze(-1) >> shifts) & 3).to(torch.int64).cpu()
        return bool(rows.shape == expected.shape and torch.equal(rows, expected))
    except Exception:  # noqa: BLE001
        return False


def _shift_path(device: torch.device | str) -> str:
    """Return ``"uint8"`` (fast), ``"int32"`` (shift) or ``"div"`` (division)."""
    key = _device_key(device)
    path = _SHIFT_PATH.get(key)
    if path is not None:
        return path
    if _probe_uint8_shift(device):
        path = "uint8"
    elif _probe_int32_shift(device):
        path = "int32"
    else:
        path = "div"
    _SHIFT_PATH[key] = path
    return path


def _get_shifts(device: torch.device | str) -> torch.Tensor:
    key = _device_key(device)
    s = _SHIFTS_CACHE.get(key)
    if s is None:
        s = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=device)
        _SHIFTS_CACHE[key] = s
    return s


def _get_shifts_i32(device: torch.device | str) -> torch.Tensor:
    key = _device_key(device)
    s = _SHIFTS_I32_CACHE.get(key)
    if s is None:
        s = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=device)
        _SHIFTS_I32_CACHE[key] = s
    return s


def _get_divisors(device: torch.device | str) -> torch.Tensor:
    key = _device_key(device)
    d = _DIVISORS_CACHE.get(key)
    if d is None:
        d = torch.tensor([1, 4, 16, 64], dtype=torch.int32, device=device)
        _DIVISORS_CACHE[key] = d
    return d


def _unpack_words(packed: torch.Tensor) -> torch.Tensor:
    """Unpack four 2-bit fields per byte to an int-valued tensor (not yet -1)."""
    path = _shift_path(packed.device)
    if path == "uint8":
        return (packed.unsqueeze(-1) >> _get_shifts(packed.device)) & 3
    packed_i32 = packed.to(torch.int32)
    if path == "int32":
        try:
            return (packed_i32.unsqueeze(-1) >> _get_shifts_i32(packed.device)) & 3
        except Exception:  # noqa: BLE001 - int32 shift unsupported after all
            pass
    return (packed_i32.unsqueeze(-1) // _get_divisors(packed.device)) % 4


def _key(device: torch.device | str, dtype: torch.dtype, width: int) -> tuple[str, torch.dtype, int]:
    return (str(torch.device(device)), dtype, width)


def build_sylvester_hadamard(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the normalized, symmetric Sylvester Hadamard matrix ``H_n``.

    ``H_n`` is built exactly like ``02_unpack_bonsai25_gguf.build_sylvester_hadamard``:
    recursive ``[[H, H], [H, -H]]`` divided by ``sqrt(n)``.  For the block sizes
    used by Bonsai (1024) every entry is ``+/- 1/32`` and is exactly representable
    in BF16.
    """
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    if h.shape[0] != n:
        raise ValueError(f"Hadamard size {n} is not a power of two")
    return (h / math.sqrt(n)).to(dtype=dtype)


def register_signs(width: int, signs: torch.Tensor) -> None:
    """Register the per-input-width sign vector (``{-1, +1}``)."""
    width = int(width)
    src = signs.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if src.numel() != width:
        raise ValueError(f"sign vector for width {width} has {src.numel()} entries")
    _SIGNS_SOURCE[width] = src
    # Invalidate any materialised device/dtype copies for this width.
    for k in [k for k in _SIGNS_CACHE if k[2] == width]:
        del _SIGNS_CACHE[k]


def get_hadamard(block_size: int, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    key = _key(device, dtype, int(block_size))
    h = _HADAMARD_CACHE.get(key)
    if h is None:
        h = build_sylvester_hadamard(int(block_size), device=device, dtype=dtype)
        _HADAMARD_CACHE[key] = h
    return h


def get_signs(width: int, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    width = int(width)
    key = _key(device, dtype, width)
    s = _SIGNS_CACHE.get(key)
    if s is None:
        if width not in _SIGNS_SOURCE:
            raise KeyError(
                f"no sign vector registered for width {width}; load hadamard_meta.safetensors first"
            )
        s = _SIGNS_SOURCE[width].to(device=device, dtype=dtype)
        _SIGNS_CACHE[key] = s
    return s


def clear_hadamard_cache() -> None:
    _HADAMARD_CACHE.clear()
    _SIGNS_CACHE.clear()
    _SIGNS_SOURCE.clear()
    _SHIFTS_CACHE.clear()
    _SHIFTS_I32_CACHE.clear()
    _DIVISORS_CACHE.clear()


# ---------------------------------------------------------------------------
# 2-bit trit packing
# ---------------------------------------------------------------------------
def pack_ternary(vals: torch.Tensor | Any, scales: torch.Tensor | Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``{-1, 0, +1}`` values ``[N, K/128, 128]`` into 2-bit ``uint8``.

    Returns ``(packed [N, K//4] uint8, scales [N, K//128] float16)``.  The
    encoding is exactly the one in the handoff: ``u = vals + 1`` in ``{0,1,2}``,
    four consecutive values per byte in little-endian bit order.
    """
    if not isinstance(vals, torch.Tensor):
        vals = torch.as_tensor(vals)
    if not isinstance(scales, torch.Tensor):
        scales = torch.as_tensor(scales)
    if vals.ndim != 3 or vals.shape[-1] != TERNARY_GROUP:
        raise ValueError(f"vals must be [N, K/128, 128], got {tuple(vals.shape)}")
    n, groups, _ = vals.shape
    u = (vals.to(torch.int16) + 1).to(torch.uint8).reshape(n, groups * TERNARY_GROUP // 4, 4)
    if bool((vals < -1).any()) or bool((vals > 1).any()):
        raise ValueError("vals must be ternary in {-1, 0, +1}")
    packed = u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)
    return packed.contiguous(), scales.to(torch.float16).contiguous()


def unpack_ternary(
    packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Unpack ``[N, K//4]`` uint8 + ``[N, K//128]`` FP16 into dense ``[N, K]``.

    The multiply is done in FP32 and rounded once to ``dtype``, matching the
    first step of ``02_unpack`` (``vals * scales``) as closely as possible.
    """
    n, packed_cols = packed.shape
    k = packed_cols * 4
    if scales.shape != (n, k // TERNARY_GROUP):
        raise ValueError(f"scales shape {tuple(scales.shape)} incompatible with packed {tuple(packed.shape)}")
    trits = (_unpack_words(packed).to(torch.float32) - 1.0).reshape(
        n, k // TERNARY_GROUP, TERNARY_GROUP
    )
    w = trits * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(n, k).to(dtype)


# ---------------------------------------------------------------------------
# The linear module
# ---------------------------------------------------------------------------
class TernaryHadamardLinear(nn.Module):
    """Drop-in replacement for the ternary ``nn.Linear`` projections.

    Parameters
    ----------
    in_features / out_features:
        Same meaning as ``nn.Linear``; ``in_features`` must be a multiple of
        128 and of ``block_size``.
    block_size:
        Hadamard block size ``B`` from ``prism.hadamard.block_size`` (1024).
    row_chunk:
        Rows of ``W_rot`` unpacked per GEMM chunk in ``forward``.  This bounds
        the transient BF16 weight to ``row_chunk * in_features * 2`` bytes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        bias: bool = False,
        row_chunk: int = 8192,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if in_features % TERNARY_GROUP != 0:
            raise ValueError(f"in_features {in_features} must be divisible by {TERNARY_GROUP}")
        if in_features % block_size != 0:
            raise ValueError(f"in_features {in_features} must be divisible by block {block_size}")
        if in_features % 4 != 0:
            raise ValueError(f"in_features {in_features} must be divisible by 4 for 2-bit packing")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.block_size = int(block_size)
        self.row_chunk = int(row_chunk)
        # Transient W_rot / x_tilde dtype.  FP16 is exact for ``trit * fp16_scale``
        # (BF16 would throw away three mantissa bits) and runs on the same tensor
        # cores as BF16.  FP32 inputs force an FP32 path for oracle-style tests.
        self.compute_dtype = compute_dtype
        # 2 bits / weight + one FP16 scale per 128 weights.
        self.register_buffer(
            "packed", torch.empty(self.out_features, self.in_features // 4, dtype=torch.uint8)
        )
        self.register_buffer(
            "scales",
            torch.empty(self.out_features, self.in_features // TERNARY_GROUP, dtype=torch.float16),
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_trits(
        cls,
        vals: torch.Tensor,
        scales: torch.Tensor,
        block_size: int = DEFAULT_BLOCK_SIZE,
        row_perm: torch.Tensor | Any | None = None,
        row_chunk: int = 8192,
        compute_dtype: torch.dtype = torch.float16,
    ) -> "TernaryHadamardLinear":
        """Build a module from ``[N, K/128, 128]`` trits and FP16 scales.

        ``row_perm`` is applied to ``vals``/``scales`` *before* packing, exactly
        as the offline packer does for GDN ``in_proj_qkv`` / ``in_proj_z``.
        """
        if row_perm is not None:
            idx = torch.as_tensor(row_perm, dtype=torch.long)
            vals = vals[idx]
            scales = scales[idx]
        packed, scales16 = pack_ternary(vals, scales)
        out_features, groups, _ = vals.shape
        in_features = groups * TERNARY_GROUP
        mod = cls(
            in_features,
            out_features,
            block_size=block_size,
            bias=False,
            row_chunk=row_chunk,
            compute_dtype=compute_dtype,
        )
        mod.packed.copy_(packed)
        mod.scales.copy_(scales16)
        return mod

    def _dequant_rows(self, start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
        packed = self.packed[start:end]
        scales = self.scales[start:end].to(torch.float32)
        trits = (_unpack_words(packed).to(torch.float32) - 1.0).reshape(
            end - start, self.in_features // TERNARY_GROUP, TERNARY_GROUP
        )
        w = trits * scales.unsqueeze(-1)
        return w.reshape(end - start, self.in_features).to(dtype)

    def dequant_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Materialise the full dense ``W_rot`` (debug / test only)."""
        return unpack_ternary(self.packed, self.scales, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype in (torch.float32, torch.float64):
            work_dtype = torch.float32
        else:
            work_dtype = self.compute_dtype
        x_tilde = rotate_activations(x, self.in_features, self.block_size, compute_dtype=work_dtype)
        chunks = []
        for start in range(0, self.out_features, self.row_chunk):
            end = min(self.out_features, start + self.row_chunk)
            w = self._dequant_rows(start, end, work_dtype)
            chunks.append(F.linear(x_tilde, w))
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        if x.dtype in (torch.bfloat16, torch.float16) and out.dtype != x.dtype:
            out = out.to(x.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"block_size={self.block_size}, row_chunk={self.row_chunk}, bias={self.bias is not None}"
        )


def rotate_activations(
    x: torch.Tensor,
    in_features: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply ``(x * signs) @ H_B`` block-wise to the *activation* tensor."""
    if x.shape[-1] != in_features:
        raise ValueError(f"activation last dim {x.shape[-1]} != in_features {in_features}")
    dtype = compute_dtype if compute_dtype is not None else x.dtype
    leading = x.shape[:-1]
    signs = get_signs(in_features, x.device, dtype)
    hadamard = get_hadamard(block_size, x.device, dtype)
    xf = x.to(dtype).reshape(-1, in_features) * signs
    xf = xf.reshape(-1, in_features // block_size, block_size)
    xf = torch.matmul(xf, hadamard)
    return xf.reshape(*leading, in_features)


# ---------------------------------------------------------------------------
# Packed-directory metadata / loading
# ---------------------------------------------------------------------------
HADAMARD_META_FILE = "hadamard_meta.safetensors"


def load_hadamard_meta(path: str | Path) -> int:
    """Load ``H``/signs from ``hadamard_meta.safetensors`` into the registry.

    Returns the Hadamard block size.  The file is written by
    ``ternary_teacher_pack.py`` and contains ``hadamard`` (FP32 ``[B, B]``),
    ``block_size`` (int64 scalar) and one ``signs_<width>`` tensor per width.
    """
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    block_size = int(tensors["block_size"].item())
    for name, tensor in tensors.items():
        if name.startswith("signs_"):
            register_signs(int(name[len("signs_") :]), tensor)
    return block_size


def _ternary_leaf_name(full_name: str) -> tuple[str, str] | None:
    """Split ``...gate_proj.packed`` into (module path, 'packed'|'scales')."""
    for suffix in (".packed", ".scales"):
        if full_name.endswith(suffix):
            return full_name[: -len(suffix)], suffix[1:]
    return None


def _get_submodule(root: nn.Module, dotted: str) -> nn.Module:
    mod: nn.Module = root
    for part in dotted.split("."):
        mod = getattr(mod, part)
    return mod


def _set_submodule(root: nn.Module, dotted: str, new: nn.Module) -> None:
    parent_path, _, leaf = dotted.rpartition(".")
    parent = _get_submodule(root, parent_path) if parent_path else root
    setattr(parent, leaf, new)


def _read_index(packed_dir: Path) -> dict[str, str]:
    index_path = packed_dir / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            return json.load(f)["weight_map"]
    single = packed_dir / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {name: single.name for name in f.keys()}
    raise FileNotFoundError(f"no model.safetensors[.index.json] in {packed_dir}")


def _materialise_dtypes(model: nn.Module) -> None:
    """Make FP32 the only exception to the BF16 dense policy.

    The packer writes ``A_log``/``dt_bias`` as FP32 and everything else as
    BF16/UINT8/FP16.  The skeleton was built with the default BF16 dtype, so
    only these two per-GDN parameters need re-allocating before loading.
    """
    for name, param in model.named_parameters():
        if name.endswith(".A_log") or name.endswith(".dt_bias"):
            if param.dtype != torch.float32:
                param.data = torch.empty(param.shape, dtype=torch.float32, device=param.device)


def load_ternary_bonsai_teacher(
    packed_dir: str | Path,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    module_compute_dtype: torch.dtype = torch.float16,
) -> nn.Module:
    """Load a ``Qwen3_5ForCausalLM`` whose ternary projections stay 2-bit packed.

    The model skeleton is created on ``meta`` and materialised with
    ``to_empty`` only *after* the ternary modules have been swapped in, so the
    dense BF16 expansion (54 GiB) is never allocated.  Dense tensors and packed
    tensors are streamed one shard / one tensor at a time.
    """
    from safetensors import safe_open
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    packed_dir = Path(packed_dir)
    try:
        device = torch.device(device)
    except RuntimeError:
        if isinstance(device, str) and device.startswith("musa"):
            import torch_musa  # noqa: F401 - registers the "musa" device type
            device = torch.device(device)
        else:
            raise
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    if device.type == "musa":
        musa = getattr(torch, "musa", None)
        if musa is None:
            try:
                import torch_musa as musa  # noqa: F401
            except Exception:  # noqa: BLE001
                musa = None
        if musa is None or not bool(musa.is_available()):
            raise RuntimeError("MUSA device requested but torch.musa.is_available() is False")

    config = Qwen3_5TextConfig.from_pretrained(str(packed_dir))
    block_size = load_hadamard_meta(packed_dir / HADAMARD_META_FILE)

    weight_map = _read_index(packed_dir)
    # Every ternary module contributes a `.packed` and a `.scales` entry.
    ternary_modules: dict[str, str] = {}
    for name in weight_map:
        leaf = _ternary_leaf_name(name)
        if leaf is not None and leaf[1] == "packed":
            ternary_modules[leaf[0]] = name

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(config)
    finally:
        torch.set_default_dtype(previous_dtype)

    for module_path, packed_name in ternary_modules.items():
        old = _get_submodule(model, module_path)
        if not isinstance(old, nn.Linear) or old.bias is not None:
            raise TypeError(f"{module_path} is not a bias-free nn.Linear")
        new = TernaryHadamardLinear(
            old.in_features, old.out_features, block_size=block_size, bias=False,
            compute_dtype=module_compute_dtype,
        )
        _set_submodule(model, module_path, new)

    model.to_empty(device=device)
    _materialise_dtypes(model)

    # ``to_empty`` allocates every non-persistent buffer too, but the rotary
    # inv_freq buffers are not in the checkpoint.  Recompute them with a fresh
    # module; leaving the garbage would silently corrupt every attention layer.
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    # Cast to the model dtype as well: ``from_pretrained(..., torch_dtype=bf16)``
    # on the dense teacher leaves its non-persistent inv_freq buffers in BF16, so
    # matching that exactly is what makes the two teachers numerically identical.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config).to(device=device, dtype=dtype)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    modules = dict(model.named_modules())

    shard_names = sorted(set(weight_map.values()))
    with torch.no_grad():
        for shard_name in shard_names:
            # safetensors' Rust extension only understands CPU/CUDA device strings;
            # "musa:0" is rejected.  Always open on CPU (the mmap), then copy_ to
            # the target device so the same path works for cuda/musa/cpu.
            with safe_open(str(packed_dir / shard_name), framework="pt") as f:
                for name in f.keys():
                    tensor = f.get_tensor(name)
                    leaf = _ternary_leaf_name(name)
                    if leaf is not None:
                        module_path, which = leaf
                        target = getattr(modules[module_path], which)
                        if target.shape != tensor.shape:
                            raise ValueError(
                                f"{name}: stored {tuple(tensor.shape)} != module {tuple(target.shape)}"
                            )
                        target.copy_(tensor)
                        continue
                    if name in params:
                        target = params[name]
                    elif name in buffers:
                        target = buffers[name]
                    else:
                        raise KeyError(f"{name} is present in the shard but not in the model")
                    if target.shape != tensor.shape:
                        raise ValueError(
                            f"{name}: stored {tuple(tensor.shape)} != model {tuple(target.shape)}"
                        )
                    if target.dtype != tensor.dtype:
                        # Re-allocate the exact stored dtype (e.g. FP32 A_log/dt_bias).
                        target.data = torch.empty(
                            target.shape, dtype=tensor.dtype, device=target.device
                        )
                    target.copy_(tensor)
                    del tensor

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
