#!/usr/bin/env python3
"""Streaming packer: Ternary-Bonsai-2.5-27B PTQ1_0 GGUF -> 2-bit packed Teacher.

Output directory (consumed by ``ternary_modeling.load_ternary_bonsai_teacher``):

    config.json                     standalone Qwen3_5TextConfig
    tokenizer.* / chat_template     copied from --base-config-dir
    hadamard_meta.safetensors       H_B (FP32), block_size, signs_<width> (FP32)
    model-0000N-of-0000M.safetensors
    model.safetensors.index.json

Every ternary projection is stored as two tensors::

    model.layers.L.mlp.gate_proj.packed   uint8  [N, K // 4]
    model.layers.L.mlp.gate_proj.scales   fp16   [N, K // 128]

``row_perm`` for GDN ``in_proj_qkv`` / ``in_proj_z`` is applied here, offline,
so the runtime module does no row copies.  ``embed_tokens.weight`` and
``lm_head.weight`` are kept as dense BF16 exactly as ``02_unpack`` produces
them; every other non-ternary parameter (norms, GDN in_proj_a/b, A_log,
dt_bias, conv1d, ssm norm) is likewise copied verbatim.

Peak host memory stays below ~12 GB: the GGUF is read tensor-by-tensor, only the
current shard is buffered, and no dense 27B expansion is ever built.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

TERNARY_GROUP = 128
HADAMARD_META_FILE = "hadamard_meta.safetensors"
MANIFEST_FILE = "ternary_manifest.json"


# ---------------------------------------------------------------------------
# Exact copies of the 02_unpack math (kept local so this subdir is standalone)
# ---------------------------------------------------------------------------
def build_sylvester_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Return symmetric orthogonal ``H_n`` of shape ``[n, n]`` in float32."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def decode_and_unrotate(
    gguf,
    tensor_name: str,
    signs_by_width: dict[int, torch.Tensor],
    hadamard: torch.Tensor,
    block_size: int,
    device: torch.device,
    row_chunk: int = 2048,
) -> torch.Tensor:
    """Decode PTQ1_0 rows and invert the Hadamard rotation -> BF16 CPU tensor."""
    info = gguf.info(tensor_name)
    rows, cols = info.shape
    if cols % block_size != 0:
        raise ValueError(f"{tensor_name}: cols {cols} not divisible by Hadamard block {block_size}")
    sign_vec = signs_by_width[cols].to(device=device, dtype=torch.float32)

    out_cpu = torch.empty((rows, cols), dtype=torch.bfloat16)
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        tb = gguf.read_ternary(tensor_name, start, end)
        vals = torch.from_numpy(tb.values).to(device=device, dtype=torch.float32)
        scales = torch.from_numpy(tb.scales).to(device=device, dtype=torch.float32).unsqueeze(-1)
        w = (vals * scales).reshape(end - start, cols)
        w_blk = w.reshape(end - start, cols // block_size, block_size)
        w_unrot = torch.matmul(w_blk, hadamard).reshape(end - start, cols) * sign_vec.unsqueeze(0)
        out_cpu[start:end] = w_unrot.to(torch.bfloat16).cpu()
    return out_cpu


def untile_array(arr: np.ndarray, head_dim: int, num_value_heads: int, num_key_heads: int) -> np.ndarray:
    per_key = num_value_heads // num_key_heads
    heads = np.arange(num_value_heads)
    perm = (heads % per_key) * num_key_heads + heads // per_key
    view = arr.reshape(num_value_heads, head_dim, *arr.shape[1:])
    return np.ascontiguousarray(view[perm].reshape(arr.shape))


def make_standalone_text_config(base_cfg: dict) -> dict:
    raw = dict(base_cfg.get("text_config", base_cfg))
    raw["architectures"] = ["Qwen3_5ForCausalLM"]
    raw["model_type"] = "qwen3_5_text"
    raw["dtype"] = "bfloat16"
    raw["torch_dtype"] = "bfloat16"
    raw["tie_word_embeddings"] = False
    return raw


def pack_ternary_rows(vals: np.ndarray, scales: np.ndarray, row_perm: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply row permutation and 2-bit pack a full ``[N, K/128, 128]`` matrix."""
    if row_perm is not None:
        vals = vals[np.asarray(row_perm, dtype=np.int64)]
        scales = scales[np.asarray(row_perm, dtype=np.int64)]
    if vals.ndim != 3 or vals.shape[-1] != TERNARY_GROUP:
        raise ValueError(f"unexpected ternary values shape {vals.shape}")
    n, groups, _ = vals.shape
    vals = np.ascontiguousarray(vals)
    scales = np.ascontiguousarray(scales)
    u = (vals.astype(np.int16) + 1).astype(np.uint8).reshape(n, groups * TERNARY_GROUP // 4, 4)
    packed = u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)
    return torch.from_numpy(np.ascontiguousarray(packed)), torch.from_numpy(scales.astype(np.float16))


# ---------------------------------------------------------------------------
# Shard writer
# ---------------------------------------------------------------------------
class ShardWriter:
    def __init__(self, out_dir: Path, shard_max_gb: float) -> None:
        self.out_dir = out_dir
        self.max_bytes = max(1, int(shard_max_gb * (1024**3)))
        self.tensors: dict[str, torch.Tensor] = {}
        self.bytes = 0
        self.shards: list[tuple[str, list[str]]] = []
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.contiguous()
        self.tensors[name] = tensor
        self.bytes += tensor.numel() * tensor.element_size()
        if self.bytes >= self.max_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.tensors:
            return
        idx = len(self.shards) + 1
        tmp_name = f"shard_tmp_{idx:05d}.safetensors"
        keys = list(self.tensors.keys())
        save_file(self.tensors, str(self.out_dir / tmp_name))
        self.total_bytes += self.bytes
        self.shards.append((tmp_name, keys))
        self.tensors.clear()
        self.bytes = 0
        gc.collect()

    def finalize(self) -> dict[str, str]:
        self.flush()
        total = len(self.shards)
        weight_map: dict[str, str] = {}
        for i, (tmp_name, keys) in enumerate(self.shards, 1):
            final_name = f"model-{i:05d}-of-{total:05d}.safetensors"
            (self.out_dir / tmp_name).rename(self.out_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        index = {"metadata": {"total_size": self.total_bytes}, "weight_map": weight_map}
        with (self.out_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
        return weight_map


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="Path to Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
    ap.add_argument("--base-config-dir", required=True, help="Dir containing Qwen3.8-27B config.json & tokenizer")
    ap.add_argument("--ninfer-tools", required=True, help="Path to ninfer-all repo root (containing tools/)")
    ap.add_argument("--out-dir", required=True, help="Output packed Teacher directory")
    ap.add_argument("--shard-max-gb", type=float, default=4.5)
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device used only to invert the Hadamard for the two dense embeddings",
    )
    ap.add_argument("--row-chunk", type=int, default=2048, help="Rows per dense-embedding decode chunk")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.ninfer_tools).resolve()))
    from tools.convert.sources.gguf import GGUFFile  # noqa: E402

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_config_dir)
    device = torch.device(args.device)

    with (base_dir / "config.json").open("r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    text_cfg = make_standalone_text_config(base_cfg)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(text_cfg, f, indent=2)
    for fname in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    print(f"Opening GGUF {args.gguf} (unrotate device={device})...", flush=True)
    gguf = GGUFFile(args.gguf)
    kv = gguf.kv

    block_size = int(kv.get("prism.hadamard.block_size", 1024))
    sign_widths = [int(x) for x in kv["prism.hadamard.sign_widths"]]
    sign_vals = np.asarray(kv["prism.hadamard.sign_values"], dtype=np.float32)
    signs_by_width: dict[int, torch.Tensor] = {}
    off = 0
    for w in sign_widths:
        signs_by_width[w] = torch.from_numpy(np.ascontiguousarray(sign_vals[off : off + w]))
        off += w
    if off != sign_vals.size:
        raise ValueError(f"sign_values length {sign_vals.size} != sum(sign_widths) {off}")

    hadamard_cpu = build_sylvester_hadamard(block_size, torch.device("cpu"))
    hadamard_dev = hadamard_cpu.to(device)
    meta = {"hadamard": hadamard_cpu, "block_size": torch.tensor(block_size, dtype=torch.int64)}
    for w, s in signs_by_width.items():
        meta[f"signs_{w}"] = s.to(torch.float32)
    save_file(meta, str(out_dir / HADAMARD_META_FILE), metadata={"format": "ternary_hadamard_v1"})

    num_layers = int(text_cfg["num_hidden_layers"])
    full_interval = int(text_cfg.get("full_attention_interval", 4))
    gdn_k_heads = int(text_cfg["linear_num_key_heads"])
    gdn_k_dim = int(text_cfg["linear_key_head_dim"])
    gdn_v_heads = int(text_cfg["linear_num_value_heads"])
    gdn_v_dim = int(text_cfg["linear_value_head_dim"])
    gdn_key_total = gdn_k_heads * gdn_k_dim
    gdn_val_total = gdn_v_heads * gdn_v_dim

    per_key = gdn_v_heads // gdn_k_heads
    v_head_perm = (np.arange(gdn_v_heads) % per_key) * gdn_k_heads + (np.arange(gdn_v_heads) // per_key)
    v_row_perm = np.concatenate([v_head_perm[h] * gdn_v_dim + np.arange(gdn_v_dim) for h in range(gdn_v_heads)])
    qkv_row_perm = np.concatenate(
        [np.arange(2 * gdn_key_total, dtype=np.int64), 2 * gdn_key_total + v_row_perm]
    )

    writer = ShardWriter(out_dir, args.shard_max_gb)
    manifest: dict[str, object] = {
        "block_size": block_size,
        "packed_dtype": "uint8",
        "scale_dtype": "float16",
        "ternary_modules": [],
        "row_perm_applied": [],
    }

    def add_ternary(hf_name: str, gguf_name: str, row_perm: np.ndarray | None = None) -> None:
        info = gguf.info(gguf_name)
        rows, cols = info.shape
        tb = gguf.read_ternary(gguf_name, 0, rows)
        packed, scales = pack_ternary_rows(tb.values, tb.scales, row_perm)
        writer.add(hf_name + ".packed", packed)
        writer.add(hf_name + ".scales", scales)
        manifest["ternary_modules"].append(hf_name)  # type: ignore[union-attr]
        if row_perm is not None:
            manifest["row_perm_applied"].append(hf_name)  # type: ignore[union-attr]

    def norm_tensor(gguf_name: str, zero_center_shift: bool) -> torch.Tensor:
        arr = gguf.read_direct(gguf_name).astype(np.float32)
        if zero_center_shift:
            arr = arr - 1.0
        return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16)

    print("Decoding token_embd.weight & output.weight (dense BF16)...", flush=True)
    writer.add(
        "model.embed_tokens.weight",
        decode_and_unrotate(
            gguf, "token_embd.weight", signs_by_width, hadamard_dev, block_size, device, args.row_chunk
        ),
    )
    writer.add(
        "lm_head.weight",
        decode_and_unrotate(
            gguf, "output.weight", signs_by_width, hadamard_dev, block_size, device, args.row_chunk
        ),
    )
    writer.add("model.norm.weight", norm_tensor("output_norm.weight", True))

    for layer in range(num_layers):
        g = f"blk.{layer}."
        hp = f"model.layers.{layer}."
        writer.add(hp + "input_layernorm.weight", norm_tensor(g + "attn_norm.weight", True))
        writer.add(hp + "post_attention_layernorm.weight", norm_tensor(g + "post_attention_norm.weight", True))
        add_ternary(hp + "mlp.gate_proj", g + "ffn_gate.weight")
        add_ternary(hp + "mlp.up_proj", g + "ffn_up.weight")
        add_ternary(hp + "mlp.down_proj", g + "ffn_down.weight")

        if (layer + 1) % full_interval == 0:
            add_ternary(hp + "self_attn.q_proj", g + "attn_q.weight")
            add_ternary(hp + "self_attn.k_proj", g + "attn_k.weight")
            add_ternary(hp + "self_attn.v_proj", g + "attn_v.weight")
            add_ternary(hp + "self_attn.o_proj", g + "attn_output.weight")
            writer.add(hp + "self_attn.q_norm.weight", norm_tensor(g + "attn_q_norm.weight", True))
            writer.add(hp + "self_attn.k_norm.weight", norm_tensor(g + "attn_k_norm.weight", True))
        else:
            add_ternary(hp + "linear_attn.in_proj_qkv", g + "attn_qkv.weight", row_perm=qkv_row_perm)
            add_ternary(hp + "linear_attn.in_proj_z", g + "attn_gate.weight", row_perm=v_row_perm)
            add_ternary(hp + "linear_attn.out_proj", g + "ssm_out.weight")

            for hf_sub, g_sub in (("in_proj_a.weight", "ssm_alpha.weight"), ("in_proj_b.weight", "ssm_beta.weight")):
                arr = untile_array(gguf.read_direct(g + g_sub), 1, gdn_v_heads, gdn_k_heads)
                writer.add(hp + "linear_attn." + hf_sub, torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16))

            ssm_a = untile_array(gguf.read_direct(g + "ssm_a"), 1, gdn_v_heads, gdn_k_heads).astype(np.float64)
            if not np.all(ssm_a < 0):
                raise ValueError(f"{g}ssm_a must be strictly negative")
            writer.add(hp + "linear_attn.A_log", torch.from_numpy(np.log(-ssm_a).astype(np.float32)))
            dt_bias = untile_array(gguf.read_direct(g + "ssm_dt.bias"), 1, gdn_v_heads, gdn_k_heads).astype(np.float32)
            writer.add(hp + "linear_attn.dt_bias", torch.from_numpy(np.ascontiguousarray(dt_bias)))

            taps = gguf.read_direct(g + "ssm_conv1d.weight")
            ch = np.concatenate(
                [
                    taps[: 2 * gdn_key_total],
                    untile_array(taps[2 * gdn_key_total :], gdn_v_dim, gdn_v_heads, gdn_k_heads),
                ],
                axis=0,
            )
            writer.add(
                hp + "linear_attn.conv1d.weight",
                torch.from_numpy(np.ascontiguousarray(ch[:, None, :])).to(torch.bfloat16),
            )
            writer.add(hp + "linear_attn.norm.weight", norm_tensor(g + "ssm_norm.weight", False))

        if (layer + 1) % 8 == 0 or layer == num_layers - 1:
            print(f"  packed layer {layer + 1}/{num_layers}", flush=True)

    weight_map = writer.finalize()
    gguf.close()

    with (out_dir / MANIFEST_FILE).open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"Done! {len(set(weight_map.values()))} shards, "
        f"{writer.total_bytes / (1024**3):.2f} GiB total, "
        f"{len(manifest['ternary_modules'])} ternary modules -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
