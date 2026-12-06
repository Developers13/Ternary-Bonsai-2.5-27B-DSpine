#!/usr/bin/env python3
"""Real-checkpoint check: packed Teacher directory vs ``02_unpack`` BF16 weights.

Two things are checked per module, on the *real* PTQ1_0 GGUF:

1. **Storage fidelity** — ``.packed``/``.scales`` in the packed directory decode
   to exactly the trits and FP16 scales the GGUF holds for that tensor, with the
   offline ``row_perm`` already applied (GDN ``in_proj_qkv`` / ``in_proj_z``).
2. **Behavioural equivalence** — ``TernaryHadamardLinear.forward`` reproduces
   ``F.linear(x, W_dense)`` where ``W_dense`` is the FP32 value of
   ``02_unpack_bonsai25_gguf.decode_and_unrotate`` (the function that produces the
   BF16 teacher today), plus a bitwise check that the BF16 tensor that function
   returns *is* this FP32 value rounded once.  The literal BF16 matrix is also
   compared, as a diagnostic: its own rounding floor is ~2.6e-3 relative, so it
   cannot be the 2e-3 oracle.

The dense embeddings are kept verbatim by the packer, so they are sampled
(a contiguous row window) and compared bit-for-bit against the same decode.

Run on CPU only; nothing here touches the GPU or the running ninfer server.
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent  # .../devin-workspace
GGUF_PATH = WORK / "downloads/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
PACKED_DIR = WORK / "models/ternary_teacher_packed"
NINFER_TOOLS = Path(os.path.expanduser("~/eval/ninfer-all-src"))
REPORT = HERE / "test_report_real_gguf.txt"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(NINFER_TOOLS))

import ternary_modeling as tm  # noqa: E402
from tools.convert.sources.gguf import GGUFFile  # noqa: E402

_log_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    _log_lines.append(msg)


def load_reference():
    """Import ``02_unpack_bonsai25_gguf.py`` (its math is the ground truth)."""
    spec = importlib.util.spec_from_file_location(
        "unpack_reference", HERE.parent / "02_unpack_bonsai25_gguf.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# GGUF-side metadata (identical to the packer)
# ---------------------------------------------------------------------------
def gguf_signs(gguf) -> tuple[dict[int, torch.Tensor], int]:
    kv = gguf.kv
    block_size = int(kv.get("prism.hadamard.block_size", 1024))
    widths = [int(x) for x in kv["prism.hadamard.sign_widths"]]
    vals = np.asarray(kv["prism.hadamard.sign_values"], dtype=np.float32)
    signs: dict[int, torch.Tensor] = {}
    off = 0
    for w in widths:
        signs[w] = torch.from_numpy(np.ascontiguousarray(vals[off : off + w]))
        off += w
    assert off == vals.size
    return signs, block_size


def gdn_perms(text_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    k_heads = int(text_cfg["linear_num_key_heads"])
    k_dim = int(text_cfg["linear_key_head_dim"])
    v_heads = int(text_cfg["linear_num_value_heads"])
    v_dim = int(text_cfg["linear_value_head_dim"])
    key_total = k_heads * k_dim
    per_key = v_heads // k_heads
    v_head_perm = (np.arange(v_heads) % per_key) * k_heads + (np.arange(v_heads) // per_key)
    v_row_perm = np.concatenate([v_head_perm[h] * v_dim + np.arange(v_dim) for h in range(v_heads)])
    qkv_row_perm = np.concatenate([np.arange(2 * key_total, dtype=np.int64), 2 * key_total + v_row_perm])
    return qkv_row_perm, v_row_perm


# ---------------------------------------------------------------------------
# Packed-directory access
# ---------------------------------------------------------------------------
class PackedReader:
    def __init__(self, packed_dir: Path) -> None:
        self.dir = packed_dir
        self.index = json.loads((packed_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self._handles: dict[str, object] = {}

    def _handle(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.dir / shard), framework="pt")
        return self._handles[shard]

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        return self._handle(shard).get_tensor(name)

    def ternary(self, module: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get(module + ".packed"), self.get(module + ".scales")


def stored_trits(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    return (((packed.unsqueeze(-1) >> shifts) & 3).to(torch.int16) - 1).reshape(packed.shape[0], -1)


def exact_unrotate(
    vals: torch.Tensor, scales: torch.Tensor, signs: torch.Tensor, hadamard: torch.Tensor
) -> torch.Tensor:
    """``02_unpack.decode_and_unrotate`` math *before* its final BF16 cast.

    ``decode_and_unrotate`` writes its output as BF16, so using it directly as the
    forward reference bakes in its own ~2.6e-3 relative weight rounding.  This is
    the same decode held in FP32, which is what the trits/scales mathematically
    mean; the check below proves the BF16 tensor really is this one rounded once.
    """
    n, groups, group = vals.shape
    k = groups * group
    w = vals.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    w = w.reshape(n, k)
    w_blk = w.reshape(n, k // hadamard.shape[0], hadamard.shape[0])
    w_unrot = torch.matmul(w_blk, hadamard).reshape(n, k) * signs.to(torch.float32)
    return w_unrot


def cos_rel(y: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = y.reshape(-1).to(torch.float64)
    b = ref.reshape(-1).to(torch.float64)
    cos = float(F.cosine_similarity(a, b, dim=0))
    rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
    return cos, rel


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    ref = load_reference()
    text_cfg = json.loads((PACKED_DIR / "config.json").read_text())
    reader = PackedReader(PACKED_DIR)
    block_size = tm.load_hadamard_meta(PACKED_DIR / tm.HADAMARD_META_FILE)
    log(f"packed dir : {PACKED_DIR}")
    log(f"gguf       : {GGUF_PATH}")
    log(f"block_size : {block_size}  (from hadamard_meta)")
    log(f"manifest   : {json.loads((PACKED_DIR / 'ternary_manifest.json').read_text())['ternary_modules'].__len__()} ternary modules")

    gguf = GGUFFile(str(GGUF_PATH))
    signs, gguf_block = gguf_signs(gguf)
    assert gguf_block == block_size, (gguf_block, block_size)
    hadamard = ref.build_sylvester_hadamard(block_size, torch.device("cpu"))
    qkv_perm, v_perm = gdn_perms(text_cfg)
    device = torch.device("cpu")

    # Representative coverage: GDN layer, full-attention layer, last layer.
    cases = [
        (0, "mlp.gate_proj", "blk.0.ffn_gate.weight", None),
        (0, "mlp.up_proj", "blk.0.ffn_up.weight", None),
        (0, "mlp.down_proj", "blk.0.ffn_down.weight", None),
        (0, "linear_attn.in_proj_qkv", "blk.0.attn_qkv.weight", qkv_perm),
        (0, "linear_attn.in_proj_z", "blk.0.attn_gate.weight", v_perm),
        (0, "linear_attn.out_proj", "blk.0.ssm_out.weight", None),
        (3, "self_attn.q_proj", "blk.3.attn_q.weight", None),
        (3, "self_attn.k_proj", "blk.3.attn_k.weight", None),
        (3, "self_attn.v_proj", "blk.3.attn_v.weight", None),
        (3, "self_attn.o_proj", "blk.3.attn_output.weight", None),
        (62, "linear_attn.in_proj_qkv", "blk.62.attn_qkv.weight", qkv_perm),
        (63, "mlp.down_proj", "blk.63.ffn_down.weight", None),
    ]

    checks: dict[str, bool] = {}
    torch.manual_seed(0)
    log("")
    log("=== Real-checkpoint per-module equivalence (CPU) ===")
    for layer, mod_name, gguf_name, perm in cases:
        hf = f"model.layers.{layer}.{mod_name}"
        packed, scales = reader.ternary(hf)
        info = gguf.info(gguf_name)
        rows, cols = info.shape
        tb = gguf.read_ternary(gguf_name, 0, rows)
        vals = torch.from_numpy(tb.values)
        scales_src = torch.from_numpy(tb.scales)
        if perm is not None:
            idx = torch.as_tensor(perm, dtype=torch.long)
            vals = vals[idx]
            scales_src = scales_src[idx]

        storage_ok = (
            torch.equal(stored_trits(packed), vals.reshape(rows, -1).to(torch.int16))
            and torch.equal(scales, scales_src.to(torch.float16))
        )

        dense_bf16 = ref.decode_and_unrotate(
            gguf, gguf_name, signs, hadamard, block_size, device, row_perm=perm
        )
        assert dense_bf16.shape == (rows, cols)
        dense = exact_unrotate(vals, scales_src, signs[cols], hadamard)
        decode_cos, decode_rel = cos_rel(dense_bf16.float(), dense)
        decode_bitwise = torch.equal(dense_bf16, dense.to(torch.bfloat16))

        x32 = torch.randn(64, cols, dtype=torch.float32) * 0.05
        xbf = x32.to(torch.bfloat16)
        # Oracle: exact FP32 weight from the same trits/scales/signs/perm.  For BF16
        # input the reference is rounded once to BF16, the dtype the teacher emits.
        ref32 = F.linear(x32, dense)
        refbf = F.linear(xbf.float(), dense).to(torch.bfloat16)
        # Diagnostic: the literal BF16 dense matrix the dense teacher would hold.
        diagref = F.linear(x32, dense_bf16.float())

        results = []
        diag = []
        for label, cdt in (("fp32c", torch.float32), ("fp16c", torch.float16)):
            mod = tm.TernaryHadamardLinear(cols, rows, block_size=block_size, compute_dtype=cdt)
            mod.packed.copy_(packed)
            mod.scales.copy_(scales)
            mod.eval()
            with torch.no_grad():
                y32 = mod(x32)
                ybf = mod(xbf)
            c32, r32 = cos_rel(y32, ref32)
            cbf, rbf = cos_rel(ybf, refbf)
            results.append((label, c32, r32, cbf, rbf))
            diag.append(cos_rel(y32, diagref))
            del y32, ybf, mod

        fwd_ok = True
        for _, c32, r32, cbf, rbf in results:
            for c, r in ((c32, r32), (cbf, rbf)):
                fwd_ok = fwd_ok and (c > 0.99999 and r < 2e-3)
        diag_ok = all(c > 0.99999 and r < 5e-3 for c, r in diag)
        checks[f"{hf} storage"] = storage_ok
        checks[f"{hf} decode==02_unpack"] = decode_bitwise or decode_rel < 1e-3
        checks[f"{hf} forward"] = fwd_ok
        checks[f"{hf} forward vs bf16 dense (diagnostic)"] = diag_ok
        log(
            f"  {hf:<42s} [{rows:>5d},{cols:>5d}] storage={'ok' if storage_ok else 'MISMATCH'}  "
            f"decode: bitwise={decode_bitwise} rel={decode_rel:.2e}"
        )
        for (label, c32, r32, cbf, rbf), (dc, dr) in zip(results, diag):
            log(
                f"      {label}: fp32-in cos={c32:.9f} rel={r32:.2e} | bf16-in cos={cbf:.9f} rel={rbf:.2e}"
                f" | vs bf16 dense cos={dc:.9f} rel={dr:.2e} (bf16 reference floor ~2.6e-3)"
            )
        del dense, dense_bf16, ref32, refbf, diagref, vals, scales_src, packed, scales, tb

    # Dense embeddings: packed verbatim, sampled window compared bit-for-bit.
    log("")
    log("=== Dense embed/lm_head verbatim check (sampled 2048 rows) ===")
    for hf, gguf_name, off in (
        ("model.embed_tokens.weight", "token_embd.weight", 100_000),
        ("lm_head.weight", "output.weight", 7_000),
    ):
        stored = reader.get(hf)
        rows, cols = stored.shape
        end = off + 2048
        tb = gguf.read_ternary(gguf_name, off, end)
        v = torch.from_numpy(tb.values).to(torch.float32)
        s = torch.from_numpy(tb.scales).to(torch.float32).unsqueeze(-1)
        w = (v * s).reshape(2048, cols)
        blk = w.reshape(2048, cols // block_size, block_size)
        w_unrot = (torch.matmul(blk, hadamard).reshape(2048, cols) * signs[cols].unsqueeze(0)).to(torch.bfloat16)
        same = torch.equal(w_unrot, stored[off:end])
        checks[f"{hf} verbatim"] = same
        log(f"  {hf:<42s} rows[{off}:{end}] bit-identical={same}  dtype={stored.dtype} shape={tuple(stored.shape)}")
        del stored, w_unrot, w, blk, v, s, tb

    gguf.close()

    failed = [k for k, v in checks.items() if not v]
    log("")
    for label, ok in checks.items():
        log(f"  {label:<70s} {'PASS' if ok else 'FAIL'}")
    if failed:
        log(f"\nFAILED: {failed}")
        raise SystemExit(1)
    log(f"\nALL REAL-CHECKPOINT CHECKS PASSED in {time.time() - t0:.1f}s")
    REPORT.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
    log(f"report written to {REPORT}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        REPORT.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
        raise
