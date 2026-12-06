#!/usr/bin/env python3
"""Unpack Ternary-Bonsai-2.5-27B-PTQ1_0.gguf into BF16 HF Qwen3_5ForCausalLM shards.

Reuses ninfer-all's exact PTQ1_0 decoder (tools/convert/sources/gguf.py) and
applies the inverse normalized Sylvester Walsh-Hadamard transform + explicit
sign vectors + GDN value-head untiling + zero-centered RMSNorm restoration.
Streams tensor-by-tensor to avoid exceeding 90 GB host RAM.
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


def build_sylvester_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Return symmetric orthogonal H_n of shape [n, n] in float32."""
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
    row_perm: np.ndarray | None = None,
) -> torch.Tensor:
    """Decode PTQ1_0/PQ2_0 rows and invert Hadamard rotation -> BF16 CPU tensor."""
    info = gguf.info(tensor_name)
    rows, cols = info.shape
    if cols % block_size != 0:
        raise ValueError(f"{tensor_name}: cols {cols} not divisible by Hadamard block {block_size}")
    sign_vec = signs_by_width[cols].to(device=device, dtype=torch.float32)

    out_cpu = torch.empty((rows, cols), dtype=torch.bfloat16)
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        tb = gguf.read_ternary(tensor_name, start, end)
        # tb.values: int8 [r, cols//128, 128], tb.scales: float16 [r, cols//128]
        vals = torch.from_numpy(tb.values).to(device=device, dtype=torch.float32)
        scales = torch.from_numpy(tb.scales).to(device=device, dtype=torch.float32).unsqueeze(-1)
        w = (vals * scales).reshape(end - start, cols)
        # Inverse normalized Sylvester Hadamard on blocks of `block_size`, then multiply by signs.
        w_blk = w.reshape(end - start, cols // block_size, block_size)
        w_unrot = torch.matmul(w_blk, hadamard).reshape(end - start, cols) * sign_vec.unsqueeze(0)
        out_cpu[start:end] = w_unrot.to(torch.bfloat16).cpu()

    if row_perm is not None:
        out_cpu = out_cpu[torch.from_numpy(row_perm)].contiguous()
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
    ap.add_argument("--base-config-dir", required=True, help="Dir containing Qwen3.8-27B config.json & tokenizer")
    ap.add_argument("--ninfer-tools", required=True, help="Path to ninfer-all repo root (containing tools/)")
    ap.add_argument("--out-dir", required=True, help="Output HF Qwen3_5ForCausalLM BF16 directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shard-max-gb", type=float, default=4.5)
    ap.add_argument("--verify-gpu", action="store_true", help="Run a short generation check after unpacking")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.ninfer_tools).resolve()))
    from tools.convert.sources.gguf import GGUFFile  # noqa: E402

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_config_dir)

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
    ):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    device = torch.device(args.device)
    print(f"Opening GGUF {args.gguf} (unrotate device={device})...")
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

    hadamard = build_sylvester_hadamard(block_size, device)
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
    qkv_row_perm = np.concatenate([
        np.arange(2 * gdn_key_total, dtype=np.int64),
        2 * gdn_key_total + v_row_perm,
    ])

    max_shard_bytes = int(args.shard_max_gb * (1024**3))
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_files: list[tuple[str, list[str]]] = []
    weight_map: dict[str, str] = {}
    total_bytes = 0

    def add_tensor(hf_name: str, tensor: torch.Tensor) -> None:
        nonlocal shard_bytes
        shard_tensors[hf_name] = tensor.contiguous()
        shard_bytes += tensor.numel() * tensor.element_size()
        if shard_bytes >= max_shard_bytes:
            flush_shard()

    def flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, total_bytes
        if not shard_tensors:
            return
        idx = len(shard_files) + 1
        tmp_name = f"shard_tmp_{idx:05d}.safetensors"
        keys = list(shard_tensors.keys())
        save_file(shard_tensors, str(out_dir / tmp_name))
        total_bytes += shard_bytes
        shard_files.append((tmp_name, keys))
        shard_tensors.clear()
        shard_bytes = 0
        gc.collect()

    def norm_tensor(gguf_name: str, zero_center_shift: bool) -> torch.Tensor:
        arr = gguf.read_direct(gguf_name).astype(np.float32)
        if zero_center_shift:
            arr = arr - 1.0
        return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16)

    print("Decoding token_embd.weight & output.weight...")
    add_tensor("model.embed_tokens.weight", decode_and_unrotate(gguf, "token_embd.weight", signs_by_width, hadamard, block_size, device))
    add_tensor("lm_head.weight", decode_and_unrotate(gguf, "output.weight", signs_by_width, hadamard, block_size, device))
    add_tensor("model.norm.weight", norm_tensor("output_norm.weight", True))

    for layer in range(num_layers):
        g = f"blk.{layer}."
        hp = f"model.layers.{layer}."
        add_tensor(hp + "input_layernorm.weight", norm_tensor(g + "attn_norm.weight", True))
        add_tensor(hp + "post_attention_layernorm.weight", norm_tensor(g + "post_attention_norm.weight", True))
        add_tensor(hp + "mlp.gate_proj.weight", decode_and_unrotate(gguf, g + "ffn_gate.weight", signs_by_width, hadamard, block_size, device))
        add_tensor(hp + "mlp.up_proj.weight", decode_and_unrotate(gguf, g + "ffn_up.weight", signs_by_width, hadamard, block_size, device))
        add_tensor(hp + "mlp.down_proj.weight", decode_and_unrotate(gguf, g + "ffn_down.weight", signs_by_width, hadamard, block_size, device))

        if (layer + 1) % full_interval == 0:
            add_tensor(hp + "self_attn.q_proj.weight", decode_and_unrotate(gguf, g + "attn_q.weight", signs_by_width, hadamard, block_size, device))
            add_tensor(hp + "self_attn.k_proj.weight", decode_and_unrotate(gguf, g + "attn_k.weight", signs_by_width, hadamard, block_size, device))
            add_tensor(hp + "self_attn.v_proj.weight", decode_and_unrotate(gguf, g + "attn_v.weight", signs_by_width, hadamard, block_size, device))
            add_tensor(hp + "self_attn.o_proj.weight", decode_and_unrotate(gguf, g + "attn_output.weight", signs_by_width, hadamard, block_size, device))
            add_tensor(hp + "self_attn.q_norm.weight", norm_tensor(g + "attn_q_norm.weight", True))
            add_tensor(hp + "self_attn.k_norm.weight", norm_tensor(g + "attn_k_norm.weight", True))
        else:
            add_tensor(hp + "linear_attn.in_proj_qkv.weight", decode_and_unrotate(gguf, g + "attn_qkv.weight", signs_by_width, hadamard, block_size, device, row_perm=qkv_row_perm))
            add_tensor(hp + "linear_attn.in_proj_z.weight", decode_and_unrotate(gguf, g + "attn_gate.weight", signs_by_width, hadamard, block_size, device, row_perm=v_row_perm))
            add_tensor(hp + "linear_attn.out_proj.weight", decode_and_unrotate(gguf, g + "ssm_out.weight", signs_by_width, hadamard, block_size, device))

            for hf_sub, g_sub in (("in_proj_a.weight", "ssm_alpha.weight"), ("in_proj_b.weight", "ssm_beta.weight")):
                arr = untile_array(gguf.read_direct(g + g_sub), 1, gdn_v_heads, gdn_k_heads)
                t = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16)
                add_tensor(hp + "linear_attn." + hf_sub, t)

            ssm_a = untile_array(gguf.read_direct(g + "ssm_a"), 1, gdn_v_heads, gdn_k_heads).astype(np.float64)
            if not np.all(ssm_a < 0):
                raise ValueError(f"{g}ssm_a must be strictly negative")
            add_tensor(hp + "linear_attn.A_log", torch.from_numpy(np.log(-ssm_a).astype(np.float32)))
            dt_bias = untile_array(gguf.read_direct(g + "ssm_dt.bias"), 1, gdn_v_heads, gdn_k_heads).astype(np.float32)
            add_tensor(hp + "linear_attn.dt_bias", torch.from_numpy(np.ascontiguousarray(dt_bias)))

            taps = gguf.read_direct(g + "ssm_conv1d.weight")
            ch = np.concatenate([taps[: 2 * gdn_key_total], untile_array(taps[2 * gdn_key_total :], gdn_v_dim, gdn_v_heads, gdn_k_heads)], axis=0)
            # HF Qwen3_5GatedDeltaNet.conv1d.weight shape is [channels, 1, kernel_size]
            add_tensor(hp + "linear_attn.conv1d.weight", torch.from_numpy(np.ascontiguousarray(ch[:, None, :])).to(torch.bfloat16))
            add_tensor(hp + "linear_attn.norm.weight", norm_tensor(g + "ssm_norm.weight", False))

        if (layer + 1) % 8 == 0 or layer == num_layers - 1:
            print(f"  unpacked layer {layer + 1}/{num_layers}", flush=True)

    flush_shard()
    gguf.close()

    total_shards = len(shard_files)
    for i, (tmp_name, keys) in enumerate(shard_files, 1):
        final_name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        (out_dir / tmp_name).rename(out_dir / final_name)
        for k in keys:
            weight_map[k] = final_name

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    with (out_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    print(f"Done! Wrote {total_shards} shards ({total_bytes / (1024**3):.2f} GiB) to {out_dir}")

    if args.verify_gpu:
        print("Running GPU sanity generation check...")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(out_dir)
        model = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.bfloat16, device_map="cuda:0")
        model.eval()
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Write a one-line Python function to reverse a string."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        print("Sanity output:\n" + tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))


if __name__ == "__main__":
    main()
