#!/usr/bin/env python3
"""Continue-distill tencent/Qwen3.8-27B-DSpine-b16 on unpacked Bonsai 2.5 27B (BF16).

Matches the exact DFlashDraftModel + selected_prefix_bridge parameter schema and
forward/refinement math required by ninfer-all/tools/convert/dspine.py.
Uses PyTorch native SDPA (no flash-attn compilation on Blackwell sm_120) and
gradient checkpointing so Teacher (~54 GB) + DSpine (~4 GB + optimizer) fit on 84 GB 6000D.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import importlib.metadata
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

_F32_TINY = 1.1754943508222875e-38
_FP16_MIN_SUBNORMAL = 2.0**-24


def _detect_sdpa_gqa() -> bool:
    try:
        q = torch.zeros(1, 4, 1, 8)
        k = torch.zeros(1, 2, 1, 8)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_GQA = _detect_sdpa_gqa()


def _fake_q4_g64(w: torch.Tensor) -> torch.Tensor:
    """STE fake quantization matching NInfer q4_g64_fp16 (group=64, FP16 scale, codes [-8, 7])."""
    with torch.no_grad():
        orig_dtype = w.dtype
        n, k = w.shape
        g = w.float().view(n, k // 64, 64)
        scale = (g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=_FP16_MIN_SUBNORMAL).to(torch.float16).float()
        q = torch.clamp(torch.round(g / scale), -8.0, 7.0)
        w_q = (q * scale).view(n, k).to(orig_dtype)
    return w + (w_q - w).detach()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return (y.float() * self.weight.float()).to(x.dtype)


class DraftMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.qat_active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_active:
            wg = _fake_q4_g64(self.gate_proj.weight)
            wu = _fake_q4_g64(self.up_proj.weight)
            wd = _fake_q4_g64(self.down_proj.weight)
            return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.h = int(cfg["hidden_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.q_proj = nn.Linear(self.h, self.n_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(self.h, self.n_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(self.h, self.n_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.h, bias=False, dtype=torch.bfloat16)
        self.q_norm = Qwen3RMSNorm(self.head_dim, float(cfg.get("rms_norm_eps", 1e-6)))
        self.k_norm = Qwen3RMSNorm(self.head_dim, float(cfg.get("rms_norm_eps", 1e-6)))

    def forward(
        self,
        x_normed: torch.Tensor,  # [N, T, H]
        ctx_kv_in: torch.Tensor,  # [N, W, H] or [B, S, H] mapped per block via attn_mask
        k_ctx: torch.Tensor,      # precomputed [N, n_kv, W, D] or None
        v_ctx: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        N, T, _ = x_normed.shape
        q = self.q_norm(self.q_proj(x_normed).view(N, T, self.n_heads, self.head_dim)).transpose(1, 2)
        kb = self.k_norm(self.k_proj(x_normed).view(N, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        vb = self.v_proj(x_normed).view(N, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, kb = apply_rope(q, kb, cos_q, sin_q)
        k = torch.cat([k_ctx, kb], dim=2)
        v = torch.cat([v_ctx, vb], dim=2)
        rep = self.n_heads // self.n_kv_heads
        if rep > 1 and _SDPA_HAS_GQA:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)
        else:
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o_proj(out.transpose(1, 2).contiguous().view(N, T, self.n_heads * self.head_dim))


class DraftDecoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.self_attn = DraftAttention(cfg)
        self.mlp = DraftMLP(h, int(cfg["intermediate_size"]))
        self.input_layernorm = Qwen3RMSNorm(h, eps)
        self.post_attention_layernorm = Qwen3RMSNorm(h, eps)

    def forward(self, x_normed, residual, k_ctx, v_ctx, cos_q, sin_q, attn_mask):
        attn_out = self.self_attn(x_normed, None, k_ctx, v_ctx, cos_q, sin_q, attn_mask)
        h = residual + attn_out
        return h + self.mlp(self.post_attention_layernorm(h))


class DSpineCodeBridge(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = int(cfg["hidden_size"])
        v = int(cfg["vocab_size"])
        nl = int(cfg["num_hidden_layers"])
        bcfg = cfg["dflash_config"]["selected_prefix_code_bridge"]
        self.h = h
        self.c = int(bcfg["code_size"])
        self.r = int(bcfg["rank"])
        self.nl = nl
        self.eps = float(bcfg["eps"])

        self.prev = nn.Linear(self.c, self.r, bias=False, dtype=torch.bfloat16)
        self.gate = nn.Linear(self.c, self.r, bias=True, dtype=torch.bfloat16)
        self.predecessor_gate = nn.Linear(self.c, self.r, bias=False, dtype=torch.bfloat16)
        # Must remain all zeros for ninfer-all/tools/convert/dspine.py
        self.out = nn.Linear(self.r, self.c, bias=False, dtype=torch.bfloat16)
        self.out.weight.requires_grad_(False)

        self.read_weight = nn.Parameter(torch.zeros((self.c, h), dtype=torch.bfloat16))
        self.early_read_weights = nn.Parameter(torch.zeros((nl - 1, self.c, h), dtype=torch.bfloat16))
        self.feature_write_weights = nn.Parameter(torch.zeros((nl, h, self.r), dtype=torch.bfloat16))
        self.codebook = nn.Parameter(torch.zeros((v, self.c), dtype=torch.bfloat16))
        self.register_buffer("independent_write_version", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("terminal_disabled_version", torch.tensor(1, dtype=torch.int64))

    def layer_read_weight(self, layer: int) -> torch.Tensor:
        return self.read_weight if layer == self.nl - 1 else self.early_read_weights[layer]

    def forward_layer(
        self,
        raw: torch.Tensor,       # [N, T, H] bf16
        block_ids: torch.Tensor, # [N, T] gt tokens (anchor at col 0)
        layer: int,
        next_norm: Qwen3RMSNorm,
        replace_mask: torch.Tensor | None,  # [N] bool
    ):
        N, T, _ = raw.shape
        sqrt_c = math.sqrt(self.c)
        f = raw.float()
        rms = torch.sqrt(torch.clamp(f.pow(2).mean(dim=-1), min=_F32_TINY))
        normalized = (f / (rms.unsqueeze(-1) + self.eps)).to(torch.bfloat16)

        projected = F.linear(normalized, self.layer_read_weight(layer)).float()
        proj_norm = torch.sqrt((projected * projected).sum(dim=-1, keepdim=True))
        pred_codes = (sqrt_c * projected / (proj_norm + self.eps)).to(torch.bfloat16)

        anchor_codes = (sqrt_c * F.embedding(block_ids[:, :1], self.codebook).float()).to(torch.bfloat16)
        codes = torch.cat([anchor_codes, pred_codes[:, 1:, :]], dim=1)

        if replace_mask is not None and replace_mask.any():
            gt_codes = (sqrt_c * F.embedding(block_ids[:, :-1], self.codebook).float()).to(torch.bfloat16)
            predecessor_codes = torch.where(
                replace_mask[:, None, None],
                gt_codes,
                codes[:, :-1, :],
            )
        else:
            predecessor_codes = codes[:, :-1, :]

        q = F.linear(codes[:, 1:, :], self.gate.weight).float()
        s = F.linear(predecessor_codes, self.predecessor_gate.weight).float()
        v = F.linear(predecessor_codes, self.prev.weight).float()
        g = torch.sigmoid(q + s + self.gate.bias.float())
        message = torch.cat([torch.zeros_like(q[:, :1, :]), g * v], dim=1).to(torch.bfloat16)

        delta = F.linear(message, self.feature_write_weights[layer]).float()
        not_anchor = torch.ones((1, T, 1), device=raw.device, dtype=torch.float32)
        not_anchor[:, 0, :] = 0.0
        out = (f + rms.unsqueeze(-1) * delta * not_anchor).to(torch.bfloat16)
        normed = next_norm(out)
        return normed, out, pred_codes[:, 1:, :]

    def refine_last(
        self,
        raw: torch.Tensor,             # [N, T, H] pre-write state at final layer
        gt_predecessors: torch.Tensor, # [N, T-1] gt predecessor token ids
        final_norm: Qwen3RMSNorm,
    ) -> torch.Tensor:
        """Exact sender refinement on positions 1..T-1 using gt predecessor codes."""
        sqrt_c = math.sqrt(self.c)
        f = raw.float()
        rms = torch.sqrt(torch.clamp(f.pow(2).mean(dim=-1), min=_F32_TINY))
        normalized = (f / (rms.unsqueeze(-1) + self.eps)).to(torch.bfloat16)
        projected = F.linear(normalized[:, 1:, :], self.read_weight).float()
        proj_norm = torch.sqrt((projected * projected).sum(dim=-1, keepdim=True))
        receiver_codes = (sqrt_c * projected / (proj_norm + self.eps)).to(torch.bfloat16)
        pred_codes = (sqrt_c * F.embedding(gt_predecessors, self.codebook).float()).to(torch.bfloat16)

        q = F.linear(receiver_codes, self.gate.weight).float()
        s = F.linear(pred_codes, self.predecessor_gate.weight).float()
        v = F.linear(pred_codes, self.prev.weight).float()
        g = torch.sigmoid(q + s + self.gate.bias.float())
        delta = F.linear((g * v).to(torch.bfloat16), self.feature_write_weights[-1]).float()
        out = (f[:, 1:, :] + rms[:, 1:].unsqueeze(-1) * delta).to(torch.bfloat16)
        return final_norm(out)


class DSpineTrainModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        h = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        taps = cfg["dflash_config"]["target_layer_ids"]
        self.fc = nn.Linear(len(taps) * h, h, bias=False, dtype=torch.bfloat16)
        self.hidden_norm = Qwen3RMSNorm(h, eps)
        self.layers = nn.ModuleList([DraftDecoderLayer(cfg) for _ in range(int(cfg["num_hidden_layers"]))])
        self.norm = Qwen3RMSNorm(h, eps)
        self.selected_prefix_bridge = DSpineCodeBridge(cfg)
        self.register_buffer("draft_block_causal_version", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("last_write_refine_version", torch.tensor(1, dtype=torch.int64))

        d = int(cfg["head_dim"])
        theta = float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10_000_000)))
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope_cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = positions.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)


_THINK_BLOCK_RE = re.compile(r"^\s*<think>\s*\n?(.*?)\n?\s*</think>\s*\n?", re.DOTALL)


def _normalize_messages_for_template(msgs: list) -> list:
    normalized = []
    for m in msgs:
        if not isinstance(m, dict):
            normalized.append(m)
            continue
        nm = dict(m)
        if nm.get("role") == "assistant" and not nm.get("reasoning_content"):
            c = nm.get("content")
            if isinstance(c, str):
                mt = _THINK_BLOCK_RE.match(c)
                if mt:
                    rc = mt.group(1).strip()
                    rest = c[mt.end() :].lstrip("\n")
                    if rc:
                        nm["reasoning_content"] = rc
                    nm["content"] = rest
        tcs = nm.get("tool_calls")
        if isinstance(tcs, list):
            new_tcs = []
            for tc in tcs:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = dict(tc["function"])
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"raw": args}
                        except Exception:
                            fn["arguments"] = {"raw": args}
                    new_tcs.append({**tc, "function": fn})
                else:
                    new_tcs.append(tc)
            nm["tool_calls"] = new_tcs
        normalized.append(nm)
    return normalized


def _infer_enable_thinking(item: dict, norm_msgs: list) -> bool:
    if "thinking" in item and item["thinking"] is not None:
        return bool(item["thinking"])
    return any(
        isinstance(m, dict) and m.get("role") == "assistant" and bool((m.get("reasoning_content") or "").strip())
        for m in norm_msgs
    )


def format_messages(tok, item: dict) -> str:
    msgs = _normalize_messages_for_template(item["messages"])
    tools = item.get("tools")
    parsed_tools = [json.loads(t) if isinstance(t, str) else t for t in tools] if tools else None
    enable_thinking = _infer_enable_thinking(item, msgs)
    try:
        return tok.apply_chat_template(
            msgs,
            tools=parsed_tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
    except Exception:
        parts = []
        for m in msgs:
            content = m.get("content", "") or ""
            tcs = m.get("tool_calls") or []
            if tcs:
                tc_blocks = []
                for tc in tcs:
                    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if isinstance(args, dict):
                        param_str = "".join(
                            f"\n<parameter={k}>\n{json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}\n</parameter>"
                            for k, v in args.items()
                        )
                    else:
                        param_str = f"\n<parameter=raw>\n{args}\n</parameter>"
                    tc_blocks.append(f"<tool_call>\n<function={name}>{param_str}\n</function>\n</tool_call>")
                content = (content + "\n" if content else "") + "\n".join(tc_blocks)
            parts.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>\n")
        return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--dspine-init", required=True)
    ap.add_argument("--data", required=True, help="JSONL file with {messages, ...}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--num-anchors", type=int, default=96)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--align-warmup-ratio", type=float, default=-1.0,
                    help="Alignment loss warmup ratio (<0 inherits --warmup-ratio per SpecForge PR 1038; use 0.0 on warm-start)")
    ap.add_argument("--rep-prob", type=float, default=0.5,
                    help="Initial bridge predecessor replacement probability (use 0.0 when resuming late-stage checkpoints)")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-samples", type=int, default=24)
    ap.add_argument("--asst-anchor-frac", type=float, default=0.85,
                    help="Fraction of anchors per sequence drawn from assistant-turn tokens")
    ap.add_argument("--vocab-chunk-size", type=int, default=24,
                    help="Anchors per full-vocab backward chunk (use 16 for max_seq_len=4096)")
    ap.add_argument("--spec-auf-floor", type=float, default=1.0,
                    help="Spec-AUF post-miss position weight floor in (0, 1]; 1.0 disables decay")
    ap.add_argument("--topk-kl-weight", type=float, default=0.0,
                    help="Forward KL weight on teacher top-K distribution inside vocab chunks")
    ap.add_argument("--topk-kl-k", type=int, default=20,
                    help="Top-K cutoff for masked forward KL (matches top_k=20 sampling)")
    ap.add_argument("--qat-mlp", action="store_true",
                    help="Enable STE q4_g64_fp16 fake quantization on draft MLP projections late in training")
    ap.add_argument("--qat-start-ratio", type=float, default=0.6,
                    help="Training progress ratio [0, 1) at which --qat-mlp activates")
    ap.add_argument("--adam8bit", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--max-opt-steps", type=int, default=0,
                    help="Optional cap on optimizer steps (e.g. 2 for 4K+QAT VRAM smoke test)")
    ap.add_argument("--longest-first", action="store_true",
                    help="Order training sequences longest-first (useful with --max-opt-steps for worst-case VRAM smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    dspine_init = Path(args.dspine_init)
    with (dspine_init / "config.json").open("r", encoding="utf-8") as f:
        dcfg = json.load(f)
    tap_layers = [int(x) for x in dcfg["dflash_config"]["target_layer_ids"]]
    block_size = int(dcfg["block_size"])
    mask_token_id = int(dcfg["dflash_config"]["mask_token_id"])
    head_topk = int(dcfg["dflash_config"]["selected_prefix_last_write_refine"]["head_topk"])
    sliding_window = int(dcfg["sliding_window"])

    print(f"Loading tokenizer & Bonsai 2.5 Teacher from {args.teacher_dir}...")
    tok = AutoTokenizer.from_pretrained(args.teacher_dir)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_dir, torch_dtype=torch.bfloat16, device_map={"": 0})
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    embed_weight = teacher.get_input_embeddings().weight
    lm_head_weight = teacher.get_output_embeddings().weight

    # Hook tapped decoder layer outputs (matching target_layer_ids = [1, 16, 31, 46, 61]).
    tapped: dict[int, torch.Tensor] = {}
    hooks = []
    for lid in tap_layers:
        def _make_hook(idx: int):
            def _hook(_mod, _inp, out):
                tapped[idx] = out[0] if isinstance(out, tuple) else out
            return _hook
        hooks.append(teacher.model.layers[lid].register_forward_hook(_make_hook(lid)))

    print(f"Loading DSpine init weights from {dspine_init}...")
    draft = DSpineTrainModel(dcfg).to(device=device)
    init_sd = load_file(str(dspine_init / "model.safetensors"), device="cpu")
    missing, unexpected = draft.load_state_dict(init_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch! missing={missing}, unexpected={unexpected}")
    draft.selected_prefix_bridge.out.weight.zero_()
    draft.selected_prefix_bridge.out.weight.requires_grad_(False)
    draft.selected_prefix_bridge.codebook.requires_grad_(False)
    draft.train()

    # Pre-tokenize dataset and record valid assistant-turn anchor positions (a where token a+1 is assistant output)
    asst_start_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    im_end_id = im_end_ids[0] if len(im_end_ids) == 1 else None

    def extract_asst_anchors(id_list: list[int], last_turn_only: bool = False) -> torch.Tensor:
        s_len = len(id_list)
        max_a = s_len - block_size
        if max_a < 0 or not asst_start_ids or im_end_id is None:
            return torch.empty(0, dtype=torch.long)
        spans: list[tuple[int, int]] = []
        n_pat = len(asst_start_ids)
        i = 0
        while i <= s_len - n_pat:
            if id_list[i : i + n_pat] == asst_start_ids:
                j = i + n_pat
                start = j
                while j < s_len:
                    if id_list[j] == im_end_id:
                        j += 1
                        break
                    j += 1
                spans.append((start, j))
                i = j
            else:
                i += 1
        if not spans:
            return torch.empty(0, dtype=torch.long)
        if last_turn_only:
            spans = spans[-1:]
        is_asst = [False] * s_len
        for st, ed in spans:
            for pos in range(st, ed):
                is_asst[pos] = True
        valid = [a for a in range(max_a + 1) if is_asst[a + 1]]
        return torch.tensor(valid, dtype=torch.long)

    def _group_key(item: dict, idx: int) -> str:
        for k in ("group_id", "instance_id"):
            if item.get(k):
                return f"{k}:{item[k]}"
        for m in item.get("messages", []):
            if isinstance(m, dict) and m.get("role") == "user" and (m.get("content") or "").strip():
                return "u:" + m["content"].strip().lower()[:180]
        return f"row:{idx}"

    print(f"Tokenizing dataset {args.data}...")
    sequences: list[tuple[torch.Tensor, torch.Tensor]] = []
    group_keys: list[str] = []
    double_think_cnt = 0
    last_only_cnt = 0
    dead_rows = 0
    kind_counts: collections.Counter[str] = collections.Counter()
    data_path = Path(args.data)
    opener = gzip.open if data_path.suffix == ".gz" else open
    with opener(data_path, "rt", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            txt = format_messages(tok, item)
            if "<think>\n\n</think>\n\n<think>" in txt:
                double_think_cnt += 1
            ids = tok(txt, add_special_tokens=False, truncation=True, max_length=args.max_seq_len)["input_ids"]
            kind_counts[str(item.get("kind", "unknown"))] += 1
            if len(ids) >= block_size + 8:
                last_only = bool(item.get("supervise_last_assistant_only", False))
                if not last_only and str(item.get("kind", "")).startswith("pb3_"):
                    last_only = True
                if last_only:
                    last_only_cnt += 1
                asst_anchors = extract_asst_anchors(ids, last_turn_only=last_only)
                if len(asst_anchors) == 0:
                    # No assistant token survives truncation: the row would only train the draft on
                    # prompt / tool-schema text with uniformly sampled anchors.
                    dead_rows += 1
                    continue
                sequences.append((torch.tensor(ids, dtype=torch.long), asst_anchors))
                group_keys.append(_group_key(item, row_idx))
    if not sequences:
        raise ValueError("No sequences long enough in dataset!")
    avg_asst = sum(len(a) for _, a in sequences) / len(sequences)
    print(
        f"Loaded {len(sequences)} sequences (avg len={sum(len(s) for s, _ in sequences)/len(sequences):.1f}, "
        f"avg asst anchors={avg_asst:.1f}, last_turn_only={last_only_cnt}, double_think_anomalies={double_think_cnt}, "
        f"skipped_no_asst_anchor={dead_rows})"
    )

    # Deterministic group-aware held-out validation split (prevents same-instance leakage across train/val)
    rng_split = random.Random(args.seed)
    groups_map: dict[str, list[int]] = {}
    for idx, gk in enumerate(group_keys):
        groups_map.setdefault(gk, []).append(idx)
    unique_groups = list(groups_map.keys())
    rng_split.shuffle(unique_groups)
    n_val_target = min(args.val_samples, max(0, len(sequences) // 10))
    val_indices: list[int] = []
    val_group_set: set[str] = set()
    for gk in unique_groups:
        if len(val_indices) >= n_val_target:
            break
        g_idxs = groups_map[gk]
        if len(val_indices) + len(g_idxs) <= max(n_val_target + 4, int(n_val_target * 1.2)):
            val_indices.extend(g_idxs)
            val_group_set.add(gk)
    val_idx_set = set(val_indices)
    val_sequences = [sequences[i] for i in val_indices]
    train_sequences = [sequences[i] for i in range(len(sequences)) if i not in val_idx_set]
    print(f"Split: train={len(train_sequences)}, val={len(val_sequences)} ({len(val_group_set)} disjoint groups)")

    trainable = [p for p in draft.parameters() if p.requires_grad]
    if args.adam8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    total_micro_steps = len(train_sequences) * args.epochs
    total_opt_steps = max(1, (total_micro_steps + args.grad_accum - 1) // args.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, max(5, int(total_opt_steps * args.warmup_ratio)), total_opt_steps)

    # Decay weights across block positions 1..block_size-1 (gamma=7.0, unnormalized per SpecForge PR #1038
    # so refinement loss keeps unit weight relative to decayed backbone + alignment losses)
    pos_weights = torch.exp(-torch.arange(block_size - 1, device=device, dtype=torch.float32) / 7.0)
    align_warmup_ratio = args.warmup_ratio if args.align_warmup_ratio < 0 else args.align_warmup_ratio

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provenance record next to the checkpoints: args, data hash, data summary, library versions.
    try:
        data_sha = hashlib.sha256()
        with open(data_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                data_sha.update(chunk)
        data_sha_hex: str | None = data_sha.hexdigest()
    except Exception as exc:
        data_sha_hex = None
        print(f"[WARN] could not hash dataset: {exc}", flush=True)
    try:
        dists = sorted(
            (d.metadata["Name"], d.version) for d in importlib.metadata.distributions() if d.metadata["Name"]
        )
    except Exception as exc:
        dists = [(f"<unavailable: {exc}>", "")]
    with (out_dir / "train_args.json").open("w", encoding="utf-8") as f:
        json.dump({
            "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "args": vars(args),
            "data": str(data_path),
            "data_sha256": data_sha_hex,
            "rows_by_kind": dict(sorted(kind_counts.items())),
            "rows_loaded": len(sequences),
            "train_rows": len(train_sequences),
            "val_rows": len(val_sequences),
            "total_opt_steps": total_opt_steps,
            "block_size": block_size,
            "selection_metric": "expected accepted block length vs teacher on assistant anchors (higher is better)",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "transformers": importlib.metadata.version("transformers"),
        }, f, indent=2)
    with (out_dir / "pip_freeze.txt").open("w", encoding="utf-8") as f:
        for name, ver in dists:
            f.write(f"{name}=={ver}\n")
    print(f"Wrote {out_dir / 'train_args.json'} (data_sha256={data_sha_hex})", flush=True)

    @torch.no_grad()
    def evaluate_val() -> dict[str, float]:
        if not val_sequences:
            return {}
        draft.eval()

        def _eval_anchors(ids: torch.Tensor, feat: torch.Tensor, ctx_h: torch.Tensor, anchors: torch.Tensor, t_h: torch.Tensor):
            S = ids.shape[1]
            N = len(anchors)
            gt = ids[0, anchors.unsqueeze(1) + torch.arange(block_size, device=device).unsqueeze(0)]
            inp = torch.full_like(gt, mask_token_id)
            inp[:, 0] = gt[:, 0]
            x_b = F.embedding(inp, embed_weight)
            res = x_b
            x_in = draft.layers[0].input_layernorm(x_b)
            ctx_pos = torch.arange(S, device=device)[None, None, :]
            q_abs = anchors[:, None] + torch.arange(block_size, device=device)[None, :]
            ctx_vis = (ctx_pos <= anchors[:, None, None]) & (ctx_pos > (q_abs.unsqueeze(-1) - sliding_window))
            blk_c = torch.tril(torch.ones((block_size, block_size), device=device, dtype=torch.bool)).unsqueeze(0).expand(N, -1, -1)
            mask = torch.cat([ctx_vis, blk_c], dim=-1).unsqueeze(1)
            cos_c, sin_c = draft.rope_cos_sin(torch.arange(S, device=device).unsqueeze(0), x_in.dtype)
            cos_q, sin_q = draft.rope_cos_sin(q_abs, x_in.dtype)
            for i, layer in enumerate(draft.layers):
                kc = layer.self_attn.k_norm(layer.self_attn.k_proj(ctx_h).view(1, S, layer.self_attn.n_kv_heads, layer.self_attn.head_dim)).transpose(1, 2)
                vc = layer.self_attn.v_proj(ctx_h).view(1, S, layer.self_attn.n_kv_heads, layer.self_attn.head_dim).transpose(1, 2)
                _, kc = apply_rope(kc, kc, cos_c, sin_c)
                out_l = layer(x_in, res, kc.expand(N, -1, -1, -1), vc.expand(N, -1, -1, -1), cos_q, sin_q, mask)
                nn_norm = draft.layers[i + 1].input_layernorm if i < len(draft.layers) - 1 else draft.norm
                x_in, res, _ = draft.selected_prefix_bridge.forward_layer(out_l, gt, i, nn_norm, None)
            logits = F.linear(x_in[:, 1:, :], lm_head_weight).float()
            labels = gt[:, 1:]
            ce_v = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)).item()
            cov_v = (logits.topk(head_topk, dim=-1).indices == labels.unsqueeze(-1)).any(-1).float().mean().item()
            matches = (logits.argmax(dim=-1) == labels)
            acc1_v = matches[:, 0].float().mean().item()
            acc_v = matches.float().mean().item()
            prefix_ok = matches.long().cumprod(dim=-1).sum(dim=-1).float()
            acc_len_v = (1.0 + prefix_ok).mean().item()

            # Teacher-agreement metrics: the verifier at deployment is the teacher, not the sampled
            # token stored in the data. Under lossless sampling the per-position acceptance
            # probability is 1 - TV(draft, teacher), so the expected accepted block length is
            # sum_t prod_{s<=t} (1 - TV_s).
            t_h_blk = t_h[anchors.unsqueeze(1) + torch.arange(block_size - 1, device=device).unsqueeze(0)]
            t_log = F.linear(t_h_blk, lm_head_weight).float()
            agree = (logits.argmax(dim=-1) == t_log.argmax(dim=-1)).float()
            tv = 0.5 * (logits.softmax(dim=-1) - t_log.softmax(dim=-1)).abs().sum(dim=-1)
            exp_len = (1.0 + torch.cumprod((1.0 - tv), dim=-1).sum(dim=-1)).mean().item()
            return ce_v, cov_v, acc1_v, acc_v, acc_len_v, agree[:, 0].mean().item(), agree.mean().item(), tv[:, 0].mean().item(), exp_len

        ces, covs, acc1, acc_all, mean_accept = [], [], [], [], []
        agree1s, agrees, tv1s, exp_lens = [], [], [], []
        asst_ces, asst_acc, asst_accept = [], [], []
        asst_agree1, asst_agree, asst_tv1, asst_exp_len = [], [], [], []
        for ids_1d, asst_1d in val_sequences:
            ids = ids_1d.unsqueeze(0).to(device)
            S = ids.shape[1]
            tapped.clear()
            t_out = teacher.model(input_ids=ids, use_cache=False)
            t_h = t_out.last_hidden_state[0]
            feat = torch.cat([tapped[lid][0] for lid in tap_layers], dim=-1)
            ctx_h = draft.hidden_norm(draft.fc(feat.unsqueeze(0)))

            anchors = torch.arange(16, S - block_size + 1, 16, device=device)[:32]
            if len(anchors) == 0:
                anchors = torch.tensor([0], device=device)
            ce_v, cov_v, acc1_v, acc_v, acc_len_v, ag1, ag, tv1, el = _eval_anchors(ids, feat, ctx_h, anchors, t_h)
            ces.append(ce_v)
            covs.append(cov_v)
            acc1.append(acc1_v)
            acc_all.append(acc_v)
            mean_accept.append(acc_len_v)
            agree1s.append(ag1)
            agrees.append(ag)
            tv1s.append(tv1)
            exp_lens.append(el)

            if len(asst_1d) > 0:
                stride = max(1, len(asst_1d) // 32)
                a_anc = asst_1d[::stride][:32].to(device)
                ace, _, _, aacc, alen, ag1, ag, tv1, el = _eval_anchors(ids, feat, ctx_h, a_anc, t_h)
                asst_ces.append(ace)
                asst_acc.append(aacc)
                asst_accept.append(alen)
                asst_agree1.append(ag1)
                asst_agree.append(ag)
                asst_tv1.append(tv1)
                asst_exp_len.append(el)
        draft.train()
        mean = lambda xs: sum(xs) / len(xs)
        out = {
            "val_ce": mean(ces),
            "val_cov16": mean(covs),
            "val_pos1": mean(acc1),
            "val_acc": mean(acc_all),
            "val_accept": mean(mean_accept),
            "val_agree1": mean(agree1s),
            "val_agree": mean(agrees),
            "val_tv1": mean(tv1s),
            "val_exp_len": mean(exp_lens),
        }
        if asst_ces:
            out["val_asst_ce"] = mean(asst_ces)
            out["val_asst_acc"] = mean(asst_acc)
            out["val_asst_accept"] = mean(asst_accept)
            out["val_asst_agree1"] = mean(asst_agree1)
            out["val_asst_agree"] = mean(asst_agree)
            out["val_asst_tv1"] = mean(asst_tv1)
            out["val_asst_exp_len"] = mean(asst_exp_len)
        return out

    def select_score(vm: dict[str, float]) -> float:
        """Checkpoint-selection score; lower is better.

        Uses the expected accepted block length against the teacher on assistant anchors
        (deployment proxy for lossless sampling). Falls back to val_asst_ce / val_ce when the
        validation set has no assistant anchors.
        """
        if "val_asst_exp_len" in vm:
            return -vm["val_asst_exp_len"]
        return vm.get("val_asst_ce", vm["val_ce"])

    def save_checkpoint(tag: str) -> None:
        ckpt_dir = out_dir / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in draft.state_dict().items()}
        sd["selected_prefix_bridge.out.weight"].zero_()
        sd["draft_block_causal_version"] = torch.tensor(1, dtype=torch.int64)
        sd["last_write_refine_version"] = torch.tensor(1, dtype=torch.int64)
        sd["selected_prefix_bridge.independent_write_version"] = torch.tensor(1, dtype=torch.int64)
        sd["selected_prefix_bridge.terminal_disabled_version"] = torch.tensor(1, dtype=torch.int64)
        save_file(sd, str(ckpt_dir / "model.safetensors"))
        shutil.copy2(dspine_init / "config.json", ckpt_dir / "config.json")
        print(f"Saved checkpoint to {ckpt_dir}", flush=True)

    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    running_micro = 0
    best_val_ce = float("inf")
    best_qat_val_ce = float("inf")
    qat_enabled = False
    t_start = time.time()

    if val_sequences:
        v0 = evaluate_val()
        best_val_ce = select_score(v0)
        print(f"[EVAL step=0] " + " ".join(f"{k}={v:.4f}" for k, v in v0.items()), flush=True)

    for epoch in range(args.epochs):
        order = list(range(len(train_sequences)))
        if args.longest_first:
            order.sort(key=lambda i: len(train_sequences[i][0]), reverse=True)
        else:
            random.shuffle(order)
        for seq_idx in order:
            ids_1d, asst_1d = train_sequences[seq_idx]
            ids = ids_1d.unsqueeze(0).to(device)  # [1, S]
            S = ids.shape[1]
            tapped.clear()
            with torch.no_grad():
                t_out = teacher.model(input_ids=ids, use_cache=False)
                teacher_last_hidden = t_out.last_hidden_state[0]  # [S, H]
                feat_concat = torch.cat([tapped[lid][0] for lid in tap_layers], dim=-1)  # [S, 5H]

            # Sample anchor positions a in [0, S - block_size], biased toward assistant completion spans
            max_a = S - block_size
            num_a = min(args.num_anchors, max_a + 1)
            if args.asst_anchor_frac > 0 and len(asst_1d) > 0:
                asst_dev = asst_1d.to(device)
                n_asst = min(len(asst_dev), max(1, int(round(num_a * args.asst_anchor_frac))))
                asst_pick = asst_dev[torch.randperm(len(asst_dev), device=device)[:n_asst]]
                n_rest = num_a - n_asst
                if n_rest > 0:
                    all_pool = torch.randperm(max_a + 1, device=device)
                    rest_pick = all_pool[~torch.isin(all_pool, asst_pick)][:n_rest]
                    anchors = torch.cat([asst_pick, rest_pick]).sort().values
                else:
                    anchors = asst_pick.sort().values
            else:
                anchors = torch.randperm(max_a + 1, device=device)[:num_a].sort().values  # [N]

            # Build block_ids: [N, T], col 0 = anchor token, cols 1..T-1 = mask_token_id for input, gt_ids for labels/refinement
            offsets = torch.arange(block_size, device=device).unsqueeze(0)  # [1, T]
            gt_block_ids = ids[0, anchors.unsqueeze(1) + offsets]           # [N, T]
            in_block_ids = torch.full_like(gt_block_ids, mask_token_id)
            in_block_ids[:, 0] = gt_block_ids[:, 0]

            # Context projected features for all sequence positions [1, S, H]
            ctx_h = draft.hidden_norm(draft.fc(feat_concat.unsqueeze(0)))  # [1, S, H]
            # Slice per-anchor context window (up to sliding_window before anchor+T; for S<=2048 full S fits easily!)
            # For exactness: anchor a sees context positions [max(0, a - W + 1) .. a] (length <= S)
            x_block = F.embedding(in_block_ids, embed_weight)  # [N, T, H]
            residual = x_block
            x_in = draft.layers[0].input_layernorm(x_block)

            # Precompute attention mask [N, 1, T, S + T]
            # Context positions 0..S-1 are visible to anchor row n if ctx_pos <= anchors[n] and ctx_pos > (anchors[n] + q_off - sliding_window)
            ctx_pos = torch.arange(S, device=device)[None, None, :]                 # [1, 1, S]
            q_abs = anchors[:, None] + torch.arange(block_size, device=device)[None, :]  # [N, T]
            ctx_vis = (ctx_pos <= anchors[:, None, None]) & (ctx_pos > (q_abs.unsqueeze(-1) - sliding_window))
            blk_causal = torch.tril(torch.ones((block_size, block_size), device=device, dtype=torch.bool)).unsqueeze(0).expand(num_a, -1, -1)
            attn_mask = torch.cat([ctx_vis, blk_causal], dim=-1).unsqueeze(1)  # [N, 1, T, S+T]

            cos_ctx, sin_ctx = draft.rope_cos_sin(torch.arange(S, device=device).unsqueeze(0), x_in.dtype)
            cos_q, sin_q = draft.rope_cos_sin(q_abs, x_in.dtype)

            progress = opt_step / total_opt_steps
            rep_prob = args.rep_prob * min(max(((1 / 3) - progress) / ((1 / 3) - (1 / 6)), 0.0), 1.0)
            if args.qat_mlp and not qat_enabled and progress >= args.qat_start_ratio:
                if val_sequences and opt_step > 0:
                    vm_pre = evaluate_val()
                    print(f"[EVAL pre_qat step={opt_step}] " + " ".join(f"{k}={v:.4f}" for k, v in vm_pre.items()), flush=True)
                    score_pre = select_score(vm_pre)
                    if score_pre < best_val_ce:
                        best_val_ce = score_pre
                        save_checkpoint("best")
                save_checkpoint("pre_qat_last")
                for layer in draft.layers:
                    layer.mlp.qat_active = True
                qat_enabled = True
                best_qat_val_ce = float("inf")
                print(
                    f"[QAT] Enabled STE q4_g64_fp16 on draft MLPs at opt_step={opt_step}/{total_opt_steps} "
                    f"(BF16 best/ preserved, QAT saves to best_qat/)",
                    flush=True,
                )

            layer_codes = []
            raw_last = None
            nl = len(draft.layers)
            for i, layer in enumerate(draft.layers):
                k_c = layer.self_attn.k_norm(layer.self_attn.k_proj(ctx_h).view(1, S, layer.self_attn.n_kv_heads, layer.self_attn.head_dim)).transpose(1, 2)
                v_c = layer.self_attn.v_proj(ctx_h).view(1, S, layer.self_attn.n_kv_heads, layer.self_attn.head_dim).transpose(1, 2)
                _, k_c = apply_rope(k_c, k_c, cos_ctx, sin_ctx)
                k_c = k_c.expand(num_a, -1, -1, -1)
                v_c = v_c.expand(num_a, -1, -1, -1)

                if args.grad_ckpt:
                    out = checkpoint(layer, x_in, residual, k_c, v_c, cos_q, sin_q, attn_mask, use_reentrant=False)
                else:
                    out = layer(x_in, residual, k_c, v_c, cos_q, sin_q, attn_mask)

                next_norm = draft.layers[i + 1].input_layernorm if i < nl - 1 else draft.norm
                rep_mask = (torch.rand(num_a, device=device) < rep_prob) if i < 3 and rep_prob > 0 else None
                if i == nl - 1:
                    raw_last = out
                x_in, residual, pred_c = draft.selected_prefix_bridge.forward_layer(
                    out, gt_block_ids, i, next_norm, rep_mask
                )
                layer_codes.append(pred_c)

            # Teacher logits for positions 1..T-1 (corresponding to predicting gt_block_ids[:, 1:])
            # Note: target token at anchor+t is predicted from hidden state at anchor+t-1!
            target_h = teacher_last_hidden[anchors.unsqueeze(1) + torch.arange(block_size - 1, device=device).unsqueeze(0)]  # [N, T-1, H]
            labels = gt_block_ids[:, 1:]  # [N, T-1]

            # 1) Backbone loss on x_in[:, 1:, :] in anchor chunks (saves ~5 GiB peak fp32 vocab memory)
            x_pred = x_in[:, 1:, :]  # [N, T-1, H]
            x_leaf = x_pred.detach().requires_grad_(True)
            seq_scale = num_a / max(1, args.num_anchors)
            loss_scale = seq_scale / args.grad_accum

            chunk_a = max(1, int(args.vocab_chunk_size))
            topk_ids_chunks = []
            t_cand_probs_chunks = []
            l1_mask_chunks = []
            auf_w_chunks = []
            ce_num = 0.0
            backbone_loss_val = 0.0
            use_auf = args.spec_auf_floor < 1.0
            topk_kl_k = max(1, int(args.topk_kl_k))
            pos_w_sum = float(pos_weights.sum().item())

            for c0 in range(0, num_a, chunk_a):
                c1 = min(num_a, c0 + chunk_a)
                c_len = c1 - c0
                lbl_c = labels[c0:c1]
                with torch.no_grad():
                    t_log_c = F.linear(target_h[c0:c1], lm_head_weight).float()  # [C, T-1, V]
                    t_prob_c = t_log_c.softmax(dim=-1)
                d_log_c = F.linear(x_leaf[c0:c1], lm_head_weight).float()
                ce_c = F.cross_entropy(
                    d_log_c.reshape(-1, d_log_c.shape[-1]),
                    lbl_c.reshape(-1),
                    reduction="none",
                ).view_as(lbl_c)
                d_prob_c = d_log_c.softmax(dim=-1)
                l1_c = (d_prob_c - t_prob_c).abs().sum(dim=-1)

                if use_auf:
                    with torch.no_grad():
                        # Spec-AUF "miss" is measured against the teacher argmax, not the sampled
                        # token: at T=1.0 the sampled token often differs from the teacher argmax,
                        # which made the post-miss weight track teacher entropy instead of draft error.
                        match_c = d_log_c.detach().argmax(dim=-1) == t_log_c.argmax(dim=-1)
                        if block_size > 2:
                            prev_ok = torch.cumprod(match_c[:, :-1].to(torch.int64), dim=1).bool()
                            unbroken_c = torch.cat([torch.ones_like(prev_ok[:, :1]), prev_ok], dim=1)
                        else:
                            unbroken_c = torch.ones_like(match_c)
                        auf_c = torch.where(unbroken_c, 1.0, float(args.spec_auf_floor))
                else:
                    auf_c = torch.ones_like(ce_c)
                auf_w_chunks.append(auf_c)

                base_c = 0.1 * ce_c + 0.9 * l1_c
                if args.topk_kl_weight > 0.0:
                    with torch.no_grad():
                        tk_kl_idx = torch.topk(t_prob_c, k=topk_kl_k, dim=-1).indices
                        t_tk = t_prob_c.gather(-1, tk_kl_idx)
                        t_tk = t_tk / t_tk.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    d_log_tk = F.log_softmax(d_log_c.gather(-1, tk_kl_idx), dim=-1)
                    kl_c = (t_tk * (torch.log(t_tk.clamp(min=1e-12)) - d_log_tk)).sum(dim=-1)
                    base_c = base_c + args.topk_kl_weight * kl_c

                # Normalize by effective auf_c weight per chunk so Spec-AUF reweights positions
                # without shrinking backbone gradient magnitude relative to refinement/align losses.
                eff_w_c = pos_weights.unsqueeze(0) * auf_c
                auf_norm_c = eff_w_c.sum().clamp(min=1e-6) / (c_len * pos_w_sum)
                bb_c = (base_c * eff_w_c).sum() / (float(num_a * (block_size - 1)) * auf_norm_c)
                (bb_c * loss_scale).backward()

                with torch.no_grad():
                    backbone_loss_val += float(bb_c.item())
                    ce_num += float((ce_c.detach() * pos_weights.unsqueeze(0)).sum().item())
                    tk_c = torch.topk(d_log_c.detach(), k=head_topk, dim=-1).indices  # [C, T-1, K]
                    topk_ids_chunks.append(tk_c)
                    l1_mask_chunks.append(t_prob_c.gather(-1, tk_c).sum(dim=-1) > 1e-4)
                    t_cand_probs_chunks.append(t_log_c.gather(-1, tk_c).softmax(dim=-1))
                del t_log_c, t_prob_c, d_log_c, ce_c, d_prob_c, l1_c, base_c, bb_c

            backbone_ce_mean = ce_num / max(1e-6, float((num_a * pos_weights.sum()).item()))
            topk_ids = torch.cat(topk_ids_chunks, dim=0)
            l1_mask = torch.cat(l1_mask_chunks, dim=0)
            t_cand_probs = torch.cat(t_cand_probs_chunks, dim=0)
            auf_w = torch.cat(auf_w_chunks, dim=0)

            # 2) Refinement loss over top-k candidates (probability L1 + masked CE, candidate_mass_threshold=1e-4)
            refined = draft.selected_prefix_bridge.refine_last(raw_last, gt_block_ids[:, :-1], draft.norm)  # [N, T-1, H]
            cand_w = F.embedding(topk_ids, lm_head_weight)  # [N, T-1, K, H]
            ref_scores = torch.einsum("nth,ntkh->ntk", refined, cand_w).float()
            covered = topk_ids == labels.unsqueeze(-1)
            cov_mask = covered.any(dim=-1)
            ref_ce = F.cross_entropy(
                ref_scores.reshape(-1, head_topk),
                covered.long().argmax(dim=-1).reshape(-1),
                reduction="none",
            ).view_as(labels)
            w_ce = cov_mask * pos_weights.unsqueeze(0) * auf_w
            ref_ce_mean = (ref_ce * w_ce).sum() / w_ce.sum().clamp(min=1e-6)
            ref_l1 = (ref_scores.softmax(dim=-1) - t_cand_probs).abs().sum(dim=-1)
            w_l1 = l1_mask * pos_weights.unsqueeze(0) * auf_w
            ref_l1_mean = (ref_l1 * w_l1).sum() / w_l1.sum().clamp(min=1e-6)
            refinement_loss = 0.1 * ref_ce_mean + 0.9 * ref_l1_mean

            # 3) Inter-layer cosine alignment loss (averaged over draft layers per SpecForge PR #1038)
            gt_target_codes = F.embedding(labels, draft.selected_prefix_bridge.codebook).float()  # [N, T-1, C]
            align_loss = 0.0
            for lc in layer_codes:
                cos_sim = F.cosine_similarity(lc.float(), gt_target_codes, dim=-1)
                align_loss = align_loss + ((1.0 - cos_sim) * pos_weights.unsqueeze(0)).mean()
            align_loss = align_loss / nl

            align_warmup_steps = int(total_opt_steps * align_warmup_ratio)
            align_scale = min(1.0, (opt_step + 1) / align_warmup_steps) if align_warmup_steps > 0 else 1.0
            aux_loss = (refinement_loss + 0.5 * align_scale * backbone_ce_mean * align_loss) * loss_scale
            torch.autograd.backward([aux_loss, x_pred], [None, x_leaf.grad])

            cov_mean_val = float(cov_mask.float().mean().item())
            running_loss += seq_scale * (backbone_loss_val + float(refinement_loss.item()) + 0.5 * align_scale * backbone_ce_mean * float(align_loss.item()))
            running_micro += 1
            micro_step += 1

            # Free large step activations before optimizer/eval to reduce peak VRAM fragmentation
            tapped.clear()
            del feat_concat, teacher_last_hidden, ctx_h, x_in, x_pred, x_leaf, raw_last
            del refined, cand_w, ref_scores, aux_loss, layer_codes, attn_mask

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 10 == 0 or opt_step == 1 or (args.max_opt_steps > 0 and opt_step >= args.max_opt_steps):
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    avg_l = running_loss / max(1, running_micro)
                    running_loss = 0.0
                    running_micro = 0
                    print(
                        f"epoch={epoch+1}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} ce={backbone_ce_mean:.3f} "
                        f"cov={cov_mean_val:.3f} qat={int(qat_enabled)} peak_vram={mem_gb:.2f}GB "
                        f"elapsed={time.time()-t_start:.1f}s",
                        flush=True,
                    )
                if args.eval_every > 0 and opt_step % args.eval_every == 0 and val_sequences:
                    vm = evaluate_val()
                    print(f"[EVAL step={opt_step} qat={int(qat_enabled)}] " + " ".join(f"{k}={v:.4f}" for k, v in vm.items()), flush=True)
                    score = select_score(vm)
                    if qat_enabled:
                        if score < best_qat_val_ce:
                            best_qat_val_ce = score
                            save_checkpoint("best_qat")
                    else:
                        if score < best_val_ce:
                            best_val_ce = score
                            save_checkpoint("best")
                if args.save_every > 0 and opt_step % args.save_every == 0:
                    save_checkpoint(f"step_{opt_step}")
                if args.max_opt_steps > 0 and opt_step >= args.max_opt_steps:
                    print(f"Reached --max-opt-steps={args.max_opt_steps}, stopping early.", flush=True)
                    break
        if args.max_opt_steps > 0 and opt_step >= args.max_opt_steps:
            break

    if val_sequences:
        vf = evaluate_val()
        print(f"[EVAL final qat={int(qat_enabled)}] " + " ".join(f"{k}={v:.4f}" for k, v in vf.items()), flush=True)
        score_f = select_score(vf)
        if qat_enabled:
            if score_f < best_qat_val_ce:
                save_checkpoint("best_qat")
        else:
            if score_f < best_val_ce:
                save_checkpoint("best")
    for h in hooks:
        h.remove()
    save_checkpoint("final")


if __name__ == "__main__":
    main()
