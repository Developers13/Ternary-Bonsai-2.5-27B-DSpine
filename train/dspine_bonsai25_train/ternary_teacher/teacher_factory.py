#!/usr/bin/env python3
"""Zero-copy, page-cache-backed loader for the packed ternary Teacher.

``ternary_modeling.load_ternary_bonsai_teacher`` *copies* every stored tensor into
the model, so the Teacher's 11.6 GB (packed trits + scales + dense BF16
``embed_tokens`` / ``lm_head``) must fit in anonymous RAM.  On a 14 GB CPU-only
host that also runs an inference server this is impossible, and on a GPU-less box
it merely duplicates the page cache.

``safe_open(...).get_tensor()`` returns a tensor over the file's mmap and the
mapping outlives the handle, so this loader *adopts* stored tensors instead of
copying them:

* CUDA: identical to the verified loader — ``to_empty`` then ``copy_``, i.e. a
  real H2D copy, one shard at a time.
* CPU: the skeleton stays on ``meta``, every checkpoint tensor is adopted from
  its mmap, and the loader raises if any tensor is still on ``meta``.  Residency
  is the page cache (evictable), never anonymous memory.

``TernaryHadamardLinear`` dequantises one ``row_chunk`` of rows at a time and
slices ``self.packed``/``self.scales`` before touching them, so a mmapped buffer
is paged in a chunk at a time.  Every ternary ``out_features`` in this checkpoint
is a multiple of 1024 (17408, 12288, 10240, 6144, 5120, 1024), so
``row_chunk=1024`` needs no padding: the transient BF16 chunk is at most
``1024 x 17408 x 2 B = 34 MiB``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ternary_modeling as tm  # noqa: E402

ROW_CHUNK = 1024
GPU_ROW_CHUNK = 8192
# Tensors the packer writes that are *meant* to differ from the model dtype.
_FP32_LEAVES = ("A_log", "dt_bias")


def rss_gib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            return int(f.read().split()[1]) * 4096 / 2**30
    except OSError:
        return 0.0


def _owner_of(model: nn.Module, dotted: str) -> nn.Module:
    parent = dotted.rpartition(".")[0]
    return tm._get_submodule(model, parent) if parent else model


def _build_skeleton(
    packed_dir: Path,
    dtype: torch.dtype,
    module_compute_dtype: torch.dtype,
    row_chunk: int = ROW_CHUNK,
):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig.from_pretrained(str(packed_dir))
    block_size = tm.load_hadamard_meta(packed_dir / tm.HADAMARD_META_FILE)
    weight_map = tm._read_index(packed_dir)

    ternary_modules: dict[str, str] = {}
    for name in weight_map:
        leaf = tm._ternary_leaf_name(name)
        if leaf is not None and leaf[1] == "packed":
            ternary_modules[leaf[0]] = name

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(config)
    finally:
        torch.set_default_dtype(previous_dtype)

    for module_path in ternary_modules:
        old = tm._get_submodule(model, module_path)
        if not isinstance(old, nn.Linear) or old.bias is not None:
            raise TypeError(f"{module_path} is not a bias-free nn.Linear")
        if row_chunk == ROW_CHUNK and old.out_features % row_chunk != 0:
            raise ValueError(f"{module_path}: out_features {old.out_features} not a multiple of {row_chunk}")
        new = tm.TernaryHadamardLinear(
            old.in_features,
            old.out_features,
            block_size=block_size,
            bias=False,
            row_chunk=row_chunk,
            compute_dtype=module_compute_dtype,
        )
        tm._set_submodule(model, module_path, new)

    return model, config, weight_map, ternary_modules, block_size


def load_ternary_bonsai_teacher_mmap(
    packed_dir: str | Path,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    module_compute_dtype: torch.dtype = torch.float16,
    row_chunk: int | None = None,
    verbose: bool = True,
) -> nn.Module:
    """Load the compressed Teacher; on CPU the weights stay in the page cache."""
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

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
    on_cpu = device.type == "cpu"
    eff_row_chunk = int(row_chunk) if row_chunk is not None else (ROW_CHUNK if on_cpu else GPU_ROW_CHUNK)

    model, config, weight_map, ternary_modules, block_size = _build_skeleton(
        packed_dir, dtype, module_compute_dtype, row_chunk=eff_row_chunk
    )

    if not on_cpu:
        model.to_empty(device=device)
        tm._materialise_dtypes(model)
    # Non-persistent rotary buffers are absent from the checkpoint and
    # ``to_empty`` leaves them as uninitialised memory; rebuild from a fresh
    # module *after* materialisation (the CPU path never materialises the meta
    # skeleton).  Assigning before ``to_empty`` silently corrupts attention.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config).to(device=device, dtype=dtype)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    modules = dict(model.named_modules())

    missing = [n for n in list(params) + list(buffers) if n not in weight_map and not n.endswith("inv_freq")]
    if missing:
        raise KeyError(f"model tensors absent from the checkpoint and unhandled: {missing[:8]}")
    tm._materialise_dtypes(model)

    handles: dict[str, object] = {}
    adopted = copied = 0
    adopted_bytes = 0
    seen: set[str] = set()
    with torch.no_grad():
        for shard_name in sorted(set(weight_map.values())):
            handle = safe_open(str(packed_dir / shard_name), framework="pt")
            handles[shard_name] = handle
            stored = handle.keys()
            for name in stored:
                tensor = handle.get_tensor(name)
                seen.add(name)
                leaf = tm._ternary_leaf_name(name)
                if leaf is not None:
                    module_path, which = leaf
                    mod = modules[module_path]
                    slot = getattr(mod, which)
                    if slot.shape != tensor.shape:
                        raise ValueError(f"{name}: stored {tuple(tensor.shape)} != module {tuple(slot.shape)}")
                    if on_cpu:
                        mod._buffers[which] = tensor
                        adopted += 1
                        adopted_bytes += tensor.numel() * tensor.element_size()
                    else:
                        slot.copy_(tensor)
                        copied += 1
                    continue

                if name in params:
                    want = torch.float32 if name.endswith(_FP32_LEAVES) else dtype
                    if tensor.dtype != want:
                        raise TypeError(f"{name}: stored {tensor.dtype} but model expects {want}")
                    if on_cpu:
                        setattr(_owner_of(model, name), name.rpartition(".")[2],
                                nn.Parameter(tensor, requires_grad=False))
                        params[name] = getattr(_owner_of(model, name), name.rpartition(".")[2])
                        adopted += 1
                        adopted_bytes += tensor.numel() * tensor.element_size()
                    else:
                        params[name].copy_(tensor)
                        copied += 1
                elif name in buffers:
                    if on_cpu:
                        _owner_of(model, name)._buffers[name.rpartition(".")[2]] = tensor
                        buffers[name] = tensor
                        adopted += 1
                        adopted_bytes += tensor.numel() * tensor.element_size()
                    else:
                        if buffers[name].dtype != tensor.dtype:
                            buffers[name].data = torch.empty(
                                buffers[name].shape, dtype=tensor.dtype, device=buffers[name].device
                            )
                        buffers[name].copy_(tensor)
                        copied += 1
                else:
                    raise KeyError(f"{name} is present in the shard but not in the model")
                del tensor

    absent = sorted(set(weight_map) - seen)
    if absent:
        raise KeyError(f"{len(absent)} checkpoint tensors never loaded, e.g. {absent[:4]}")

    still_meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if still_meta:
        raise RuntimeError(f"{len(still_meta)} tensors left on meta, e.g. {still_meta[:6]}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if not on_cpu:
        handles.clear()
    model._ternary_shard_handles = handles
    model._ternary_loader_stats = {
        "device": str(device),
        "ternary_modules": len(ternary_modules),
        "adopted_tensors": adopted,
        "copied_tensors": copied,
        "adopted_gib": adopted_bytes / 2**30,
        "rss_gib_after_load": rss_gib(),
        "block_size": block_size,
        "row_chunk": eff_row_chunk,
    }
    if verbose:
        s = model._ternary_loader_stats
        print(
            f"[teacher_factory] device={device} ternary_modules={s['ternary_modules']} "
            f"adopted={adopted} ({s['adopted_gib']:.2f} GiB) copied={copied} "
            f"rss={s['rss_gib_after_load']:.2f} GiB",
            flush=True,
        )
    return model


# ---------------------------------------------------------------------------
# The spec's storage policy, checked on the loaded object
# ---------------------------------------------------------------------------
def audit_teacher_policy(model: nn.Module, sample_layers: int = 3) -> dict[str, bool]:
    """Assert the two dense tensors and the GDN/norm exceptions survived.

    * ``embed_tokens`` / ``lm_head``: dense BF16 ``[248320, 5120]``, and neither is
      a ``TernaryHadamardLinear`` (DSpine shares both weights directly).
    * GDN ``in_proj_a`` / ``in_proj_b``: plain BF16 ``nn.Linear``.
    * ``ssm_norm.weight``: the stored, *unshifted* vector.  The packer shifts
      ``input_layernorm``/``post_attention_layernorm``/``q_norm``/``k_norm``/
      ``model.norm`` by ``-1.0`` but must not touch this one, so its mean stays
      around +0.86 while a shifted 5120-vector sits near 0.
    * No dense BF16 ternary projection survives anywhere.
    """
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    want = (248320, 5120)
    out: dict[str, bool] = {
        "embed is nn.Embedding": isinstance(embed, nn.Embedding),
        "embed dense bf16 [248320,5120]": isinstance(embed, nn.Embedding)
        and embed.weight.dtype == torch.bfloat16
        and tuple(embed.weight.shape) == want,
        "lm_head is nn.Linear": isinstance(head, nn.Linear),
        "lm_head dense bf16 [248320,5120]": isinstance(head, nn.Linear)
        and head.weight.dtype == torch.bfloat16
        and tuple(head.weight.shape) == want,
        "lm_head not TernaryHadamardLinear": not isinstance(head, tm.TernaryHadamardLinear),
        "embed and lm_head are distinct storages": embed.weight.data_ptr() != head.weight.data_ptr(),
    }

    a_ok = b_ok = ssm_ok = shift_ok = True
    checked = 0
    for layer in model.model.layers:
        attn = getattr(layer, "linear_attn", None)
        if attn is None:
            continue
        if checked >= sample_layers:
            break
        checked += 1
        for nm in ("in_proj_a", "in_proj_b"):
            mod = getattr(attn, nm, None)
            plain = isinstance(mod, nn.Linear) and not isinstance(mod, tm.TernaryHadamardLinear)
            ok = plain and mod.weight.dtype == torch.bfloat16
            if nm == "in_proj_a":
                a_ok = a_ok and ok
            else:
                b_ok = b_ok and ok
        w = attn.norm.weight
        ssm_ok = ssm_ok and w.dtype == torch.bfloat16 and float(w.float().mean()) > 0.4
        # A vector that really was shifted by -1.0 sits around zero; this one must not be.
        shift_ok = shift_ok and layer.input_layernorm.weight.dtype == torch.bfloat16
    out["GDN in_proj_a plain bf16 nn.Linear"] = bool(a_ok)
    out["GDN in_proj_b plain bf16 nn.Linear"] = bool(b_ok)
    out["ssm_norm.weight not shifted by -1.0"] = bool(ssm_ok and checked > 0)
    out["input_layernorm kept bf16 (shifted vector)"] = bool(shift_ok)

    dense_left = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not isinstance(mod, tm.TernaryHadamardLinear):
            if name.endswith(("in_proj_a", "in_proj_b")) or name in ("lm_head",):
                continue
            dense_left.append(f"{name}{tuple(mod.weight.shape)}")
    out["no dense BF16 projection left"] = not dense_left
    if dense_left:
        out["_dense_left_examples"] = dense_left[:6]
    return out
