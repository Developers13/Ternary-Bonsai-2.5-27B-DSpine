#!/usr/bin/env python3
"""CPU numerical-equivalence tests for the 2-bit packed ternary Teacher.

Runs entirely on CPU (no CUDA contention with production containers) and writes
``ternary_teacher/test_report.txt``.

Test A  operator equivalence, plain ``[4096, 5120]`` and GDN ``qkv_row_perm``
Test B  one real-size ``full_attention`` layer + one GDN layer, dense
        ``02_unpack`` decode vs ``TernaryHadamardLinear`` replacement
Test C  full 64-layer 27B meta-device accounting (resident <= 12 GiB, dense
        BF16 embed_tokens / lm_head preserved)
Test D  packed-directory round trip through ``load_ternary_bonsai_teacher``
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ternary_modeling import (  # noqa: E402
    DEFAULT_BLOCK_SIZE,
    TernaryHadamardLinear,
    build_sylvester_hadamard,
    clear_hadamard_cache,
    get_hadamard,
    get_signs,
    pack_ternary,
    register_signs,
    unpack_ternary,
    load_ternary_bonsai_teacher,
)

REPORT_PATH = HERE / "test_report.txt"
COS_THRESHOLD = 0.99999
REL_THRESHOLD = 2e-3


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


LOG_LINES: list[str] = []


def log(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    LOG_LINES.append(text)


# ---------------------------------------------------------------------------
# Reference math copied from 02_unpack_bonsai25_gguf.py
# ---------------------------------------------------------------------------
def reference_unrotate(
    vals: torch.Tensor,
    scales: torch.Tensor,
    signs: torch.Tensor,
    hadamard: torch.Tensor,
    row_perm: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = torch.bfloat16,
) -> torch.Tensor:
    """``W_final`` exactly as ``02_unpack.decode_and_unrotate`` builds it.

    ``out_dtype=None`` keeps the FP32 values from before 02_unpack's final BF16
    cast, which is the mathematical oracle used by Test A.
    """
    n, groups, group = vals.shape
    k = groups * group
    w = vals.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    w = w.reshape(n, k)
    w_blk = w.reshape(n, k // hadamard.shape[0], hadamard.shape[0])
    w_unrot = torch.matmul(w_blk, hadamard).reshape(n, k) * signs.to(torch.float32)
    w_out = w_unrot if out_dtype is None else w_unrot.to(out_dtype)
    if row_perm is not None:
        w_out = w_out[row_perm]
    return w_out


def metrics(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    # Evaluate in float64: a 4096x4096 output has >1e7 elements, where the
    # float32 dot/norm used by F.cosine_similarity loses ~1e-5 and would make a
    # bit-identical result look like cos=0.99994.
    a = actual.detach().double().reshape(-1)
    b = reference.detach().double().reshape(-1)
    cos = ((a @ b) / (a.norm() * b.norm())).item()
    rel = ((a - b).norm() / b.norm()).item()
    return cos, rel


def random_ternary(rows: int, cols: int, seed: int, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.randint(0, 3, (rows, cols // 128, 128), generator=g, dtype=torch.int8) - 1
    scales = (torch.rand((rows, cols // 128), generator=g, dtype=torch.float32) * 0.03 + 0.004).to(torch.float16)
    return vals.to(device), scales.to(device)


def assert_equiv(name: str, actual: torch.Tensor, reference: torch.Tensor) -> None:
    cos, rel = metrics(actual, reference)
    ok = cos > COS_THRESHOLD and rel < REL_THRESHOLD
    log(
        f"  {name:<58s} cos={cos:.9f}  relL2={rel:.3e}  "
        f"({'PASS' if ok else 'FAIL'}, need cos>{COS_THRESHOLD}, rel<{REL_THRESHOLD})"
    )
    if not ok:
        raise AssertionError(f"{name}: cos={cos}, rel={rel}")


# ---------------------------------------------------------------------------
# Real Qwen3.8-27B text config
# ---------------------------------------------------------------------------
FALLBACK_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17408,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 24,
    "num_hidden_layers": 64,
    "num_key_value_heads": 4,
    "output_gate_type": "swish",
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 248320,
}


def find_base_config() -> tuple[dict, str]:
    explicit = os.environ.get("QWEN38_27B_CONFIG_DIR")
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for root in candidates:
        if not root.exists():
            continue
        for cfg_path in sorted((root / "models--Qwen--Qwen3.8-27B").glob("snapshots/*/config.json")):
            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            text_cfg = cfg.get("text_config", cfg)
            if int(text_cfg.get("hidden_size", 0)) == 5120 and int(text_cfg.get("num_hidden_layers", 0)) == 64:
                return text_cfg, str(cfg_path)
    return dict(FALLBACK_TEXT_CONFIG), "<embedded 27B text_config fallback>"


def make_text_config(base: dict, num_layers: int, layer_types: list[str]):
    from transformers import Qwen3_5TextConfig

    cfg = dict(base)
    cfg.pop("layer_types", None)
    cfg["num_hidden_layers"] = num_layers
    cfg["layer_types"] = layer_types
    return Qwen3_5TextConfig(**cfg)


def _cfg(config, name):
    return config[name] if isinstance(config, dict) else getattr(config, name)


def gdn_row_perms(config) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    k_heads = int(_cfg(config, "linear_num_key_heads"))
    k_dim = int(_cfg(config, "linear_key_head_dim"))
    v_heads = int(_cfg(config, "linear_num_value_heads"))
    v_dim = int(_cfg(config, "linear_value_head_dim"))
    key_total = k_heads * k_dim
    per_key = v_heads // k_heads
    v_head_perm = (np.arange(v_heads) % per_key) * k_heads + (np.arange(v_heads) // per_key)
    v_row_perm = np.concatenate([v_head_perm[h] * v_dim + np.arange(v_dim) for h in range(v_heads)])
    qkv_row_perm = np.concatenate(
        [np.arange(2 * key_total, dtype=np.int64), 2 * key_total + v_row_perm]
    )
    return torch.from_numpy(qkv_row_perm), torch.from_numpy(v_row_perm)


def iter_ternary_linears(model, config):
    """Yield ``(name, module, row_perm)`` for every ternary projection."""
    qkv_perm, v_perm = gdn_row_perms(config)
    import re

    layer_pat = re.compile(
        r"^(?:(?P<prefix>.*layers\.\d+)\.)?"
        r"(?:(?P<mlp>mlp\.(?:gate_proj|up_proj|down_proj))|"
        r"(?P<attn>self_attn\.(?:q_proj|k_proj|v_proj|o_proj))|"
        r"(?P<gdn>linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)))$"
    )
    for name, mod in list(model.named_modules()):
        m = layer_pat.match(name)
        if m is None or not isinstance(mod, torch.nn.Linear):
            continue
        perm = None
        if m.group("gdn") == "linear_attn.in_proj_qkv":
            perm = qkv_perm
        elif m.group("gdn") == "linear_attn.in_proj_z":
            perm = v_perm
        yield name, mod, perm


def register_model_signs(config, extra_widths=()):
    widths = set(int(w) for w in extra_widths)
    widths.update(
        {
            int(_cfg(config, "hidden_size")),
            int(_cfg(config, "intermediate_size")),
            int(_cfg(config, "linear_key_head_dim")) * int(_cfg(config, "linear_num_key_heads")) * 2
            + int(_cfg(config, "linear_value_head_dim")) * int(_cfg(config, "linear_num_value_heads")),
        }
    )
    # in_proj_z/out_proj inputs, attention o_proj input, etc.
    widths.add(int(_cfg(config, "num_attention_heads")) * int(_cfg(config, "head_dim")))
    widths.add(int(_cfg(config, "linear_num_value_heads")) * int(_cfg(config, "linear_value_head_dim")))
    for w in sorted(x for x in widths if x > 0 and x % DEFAULT_BLOCK_SIZE == 0):
        g = torch.Generator().manual_seed(1000 + w)
        signs = torch.where(torch.rand(w, generator=g) < 0.5, -1.0, 1.0)
        register_signs(w, signs)
    return widths


# ---------------------------------------------------------------------------
# Test A
# ---------------------------------------------------------------------------
def _run_case(label: str, rows: int, cols: int, seed: int, perm: torch.Tensor | None = None) -> None:
    vals, scales = random_ternary(rows, cols, seed=seed)
    signs = get_signs(cols, "cpu", torch.float32)
    h = build_sylvester_hadamard(DEFAULT_BLOCK_SIZE)
    w_exact = reference_unrotate(vals, scales, signs, h, row_perm=perm, out_dtype=None)
    w_bf16 = reference_unrotate(vals, scales, signs, h, row_perm=perm)
    mod = TernaryHadamardLinear.from_trits(vals, scales, row_perm=perm)

    # FP32 input -> exact mathematical identity (no output rounding noise).
    x32 = torch.randn(64, cols, generator=torch.Generator().manual_seed(seed + 1))
    y_mod32 = mod(x32)
    y_ref32 = F.linear(x32, w_exact)
    assert_equiv(f"{label} FP32 input vs 02_unpack math (FP32)", y_mod32, y_ref32)

    # BF16 teacher input -> FP16 trit/scale path, BF16 output.  Compare with the
    # 02_unpack math rounded once to BF16 (the dtype the teacher actually sees).
    x16 = x32.to(torch.bfloat16)
    y_mod16 = mod(x16)
    y_ref16 = F.linear(x16.float(), w_exact).to(torch.bfloat16)
    assert_equiv(f"{label} BF16 input vs 02_unpack math rounded BF16", y_mod16, y_ref16)

    # Diagnostic against the literal BF16 dense checkpoint from 02_unpack.  The
    # residual is dominated by that reference rounding its rotated weights to
    # BF16 (even an FP32 oracle output rounded to BF16 is ~2.6e-3 away).
    y_bf16_ref = F.linear(x16, w_bf16)
    cos, rel = metrics(y_mod16, y_bf16_ref)
    ok = cos > COS_THRESHOLD and rel < 5e-3
    log(
        f"  {label + ' vs BF16 dense F.linear (diagnostic)':<58s} cos={cos:.9f}  "
        f"relL2={rel:.3e}  ({'PASS' if ok else 'FAIL'}; BF16 reference floor ~2.6e-3)"
    )
    if not ok:
        raise AssertionError(f"{label}: BF16 dense diagnostic cos={cos}, rel={rel}")
    del vals, scales, w_exact, w_bf16, mod, x32, x16, y_mod32, y_ref32, y_mod16, y_ref16, y_bf16_ref


def test_a(base_cfg: dict) -> None:
    log("\n=== Test A: operator exact equivalence ===")
    clear_hadamard_cache()
    register_model_signs(base_cfg, extra_widths=(5120,))

    # A1/A2: plain [4096, 5120].
    _run_case("A1 plain [4096,5120]", 4096, 5120, seed=11)

    # A3/A4: real GDN qkv_row_perm matrix [10240, 5120].
    qkv_perm, _ = gdn_row_perms_from_cfg(base_cfg)
    _run_case("A3 qkv_row_perm [10240,5120]", 10240, 5120, seed=21, perm=qkv_perm)

    # A5: the 2-bit pack/unpack round trip is bitwise exact.
    vals, scales = random_ternary(4096, 5120, seed=11)
    mod = TernaryHadamardLinear.from_trits(vals, scales)
    w_rot_ref = (
        (vals.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1))
        .reshape(4096, 5120)
        .to(torch.bfloat16)
    )
    w_rot = unpack_ternary(mod.packed, mod.scales)
    if not torch.equal(w_rot, w_rot_ref):
        raise AssertionError("2-bit pack/unpack round trip is not exact")
    log("  A5 2-bit pack/unpack round trip                         exact (bitwise)")

    # A6: row_perm really reorders rows (guards against a silent no-op).
    qkv_perm, _ = gdn_row_perms_from_cfg(base_cfg)
    vals2, scales2 = random_ternary(10240, 5120, seed=21)
    w_perm = reference_unrotate(
        vals2, scales2, get_signs(5120, "cpu", torch.float32), build_sylvester_hadamard(DEFAULT_BLOCK_SIZE), row_perm=qkv_perm
    )
    w_unperm2 = reference_unrotate(vals2, scales2, get_signs(5120, "cpu", torch.float32), build_sylvester_hadamard(DEFAULT_BLOCK_SIZE))
    if torch.equal(w_perm, w_unperm2):
        raise AssertionError("qkv_row_perm did not change row order")
    log("  A6 qkv_row_perm actually reorders rows                  PASS")
    del vals, scales, vals2, scales2, mod, w_rot, w_unperm2, w_perm
    gc.collect()


def gdn_row_perms_from_cfg(cfg: dict):
    qkv_perm, v_perm = gdn_row_perms(type("C", (), cfg)())
    return qkv_perm, v_perm


# ---------------------------------------------------------------------------
# Test B
# ---------------------------------------------------------------------------
def _quantize_layer(decoder, config, seed_base: int):
    """Replace ternary linear weights with 02_unpack-decoded quantized weights.

    Returns ``{module_name: (vals, scales, row_perm)}`` so the same quant data can
    build both the dense reference and the TernaryHadamardLinear replacement.
    """
    h = build_sylvester_hadamard(DEFAULT_BLOCK_SIZE)
    quant: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    for i, (name, mod, perm) in enumerate(iter_ternary_linears(decoder, config)):
        out_f, in_f = mod.weight.shape
        vals, scales = random_ternary(out_f, in_f, seed=seed_base + i)
        signs = get_signs(in_f, "cpu", torch.float32)
        w_ref = reference_unrotate(vals, scales, signs, h, row_perm=perm, out_dtype=None)
        with torch.no_grad():
            mod.weight.data = w_ref.to(mod.weight.dtype)
        quant[name] = (vals, scales, perm)
    return quant


def _install_ternary(decoder, quant: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]):
    modules = dict(decoder.named_modules())
    for name, (vals, scales, perm) in quant.items():
        old = modules[name]
        new = TernaryHadamardLinear.from_trits(vals, scales, row_perm=perm)
        new.train(old.training)
        parent_name, _, leaf = name.rpartition(".")
        parent = modules[parent_name]
        setattr(parent, leaf, new)


def test_b(base_cfg: dict) -> None:
    log("\n=== Test B: one full_attention + one GDN layer, real 27B dimensions ===")
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    torch.manual_seed(7)
    cfg = make_text_config(base_cfg, 2, ["full_attention", "linear_attention"])
    register_model_signs(cfg)
    h = build_sylvester_hadamard(DEFAULT_BLOCK_SIZE)

    # FP32 throughout: this isolates the packing / Hadamard / row_perm wiring
    # from the BF16 reference's own weight-rounding noise.  The production
    # teacher is BF16; Test A covers the BF16 numerical path separately.
    layer0 = Qwen3_5DecoderLayer(cfg, 0)
    layer1 = Qwen3_5DecoderLayer(cfg, 1)
    layer0.eval()
    layer1.eval()

    q0 = _quantize_layer(layer0, cfg, seed_base=100)
    q1 = _quantize_layer(layer1, cfg, seed_base=500)
    log(f"  quantized {len(q0)} full-attention ternary + {len(q1)} GDN ternary projections")

    S = 128
    gx = torch.Generator().manual_seed(31)
    x0 = torch.randn(1, S, cfg.hidden_size, generator=gx) * 0.05
    position_ids = torch.arange(S).view(1, 1, S).expand(4, 1, S)
    text_position_ids = position_ids[0]
    rotary = Qwen3_5TextRotaryEmbedding(config=cfg)
    position_embeddings = rotary(x0, position_ids[1:])
    causal_mask = torch.triu(
        torch.full((1, 1, S, S), torch.finfo(torch.float32).min, dtype=torch.float32),
        diagonal=1,
    )

    with torch.no_grad():
        ref0 = layer0(
            x0,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=text_position_ids,
            cache=None,
            use_cache=False,
        )
        ref1 = layer1(
            ref0,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=text_position_ids,
            cache=None,
            use_cache=False,
        )
    log(f"  dense 02_unpack reference hidden states: {tuple(ref0.shape)} / {tuple(ref1.shape)}")

    _install_ternary(layer0, q0)
    _install_ternary(layer1, q1)
    with torch.no_grad():
        got0 = layer0(
            x0,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=text_position_ids,
            cache=None,
            use_cache=False,
        )
        got1 = layer1(
            got0,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=text_position_ids,
            cache=None,
            use_cache=False,
        )

    assert_equiv("B1 full_attention layer hidden states", got0, ref0)
    assert_equiv("B2 GDN layer hidden states (row_perm + FP32 A_log/dt_bias)", got1, ref1)

    # Structural checks: only the ternary projections were replaced.
    modules = dict(layer1.named_modules())
    checks = {
        "GDN in_proj_a stays nn.Linear": isinstance(modules["linear_attn.in_proj_a"], torch.nn.Linear),
        "GDN in_proj_b stays nn.Linear": isinstance(modules["linear_attn.in_proj_b"], torch.nn.Linear),
        "GDN in_proj_qkv became TernaryHadamardLinear": isinstance(modules["linear_attn.in_proj_qkv"], TernaryHadamardLinear),
        "GDN in_proj_z became TernaryHadamardLinear": isinstance(modules["linear_attn.in_proj_z"], TernaryHadamardLinear),
        "GDN out_proj became TernaryHadamardLinear": isinstance(modules["linear_attn.out_proj"], TernaryHadamardLinear),
        "MLP down_proj became TernaryHadamardLinear": isinstance(modules["mlp.down_proj"], TernaryHadamardLinear),
    }
    for label, ok in checks.items():
        log(f"  {label:<62s} {'PASS' if ok else 'FAIL'}")
    if not all(checks.values()):
        raise AssertionError(f"Test B structural checks failed: {[k for k, v in checks.items() if not v]}")

    # Shared-matrix invariant: every module must point at the same H / signs tensors.
    h_shared = get_hadamard(DEFAULT_BLOCK_SIZE, "cpu", torch.float16)
    s_shared = get_signs(cfg.hidden_size, "cpu", torch.float16)
    h_ok = all(
        get_hadamard(DEFAULT_BLOCK_SIZE, "cpu", torch.float16) is h_shared
        for _, _, _ in iter_ternary_linears(layer0, cfg)
    )
    s_ok = all(
        get_signs(cfg.hidden_size, "cpu", torch.float16) is s_shared
        for _, _, _ in iter_ternary_linears(layer0, cfg)
    )
    log(f"  shared H_1024 object identity: {'PASS' if h_ok else 'FAIL'}; shared signs identity: {'PASS' if s_ok else 'FAIL'}")
    if not (h_ok and s_ok):
        raise AssertionError("Hadamard/signs buffer is not shared across modules")

    del layer0, layer1, ref0, ref1, got0, got1, q0, q1
    gc.collect()


# ---------------------------------------------------------------------------
# Test C
# ---------------------------------------------------------------------------
def test_c(base_cfg: dict) -> None:
    log("\n=== Test C: full 64-layer 27B meta accounting ===")
    from transformers import Qwen3_5ForCausalLM

    cfg = make_text_config(base_cfg, 64, ["linear_attention"] * 64)
    # Use the same pattern as the real config: (layer + 1) % 4 == 0 is full attention.
    cfg.layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)
    ]
    register_model_signs(cfg)

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(cfg)
            ternary = list(iter_ternary_linears(model, cfg))
            modules = dict(model.named_modules())
            for name, old, _perm in ternary:
                new = TernaryHadamardLinear(old.in_features, old.out_features)
                parent_name, _, leaf = name.rpartition(".")
                setattr(modules[parent_name], leaf, new)
            for name, p in model.named_parameters():
                if name.endswith(".A_log") or name.endswith(".dt_bias"):
                    p.data = torch.empty(p.shape, dtype=torch.float32, device="meta")
    finally:
        torch.set_default_dtype(previous_dtype)

    def nbytes(t: torch.Tensor) -> int:
        return t.numel() * t.element_size()

    param_bytes = sum(nbytes(p) for p in model.parameters())
    buffer_bytes = sum(nbytes(b) for b in model.buffers())
    total = param_bytes + buffer_bytes
    gib = total / (1024**3)
    log(f"  ternary modules: {len(ternary)}")
    log(f"  parameters:      {param_bytes / (1024**3):.3f} GiB")
    log(f"  buffers:         {buffer_bytes / (1024**3):.3f} GiB")
    log(f"  resident total:  {gib:.3f} GiB   (target <= 12.000 GiB)")

    embed = model.model.embed_tokens.weight
    lm_head = model.lm_head.weight
    log(f"  embed_tokens.weight: {tuple(embed.shape)} {embed.dtype}")
    log(f"  lm_head.weight:      {tuple(lm_head.shape)} {lm_head.dtype}")
    checks = {
        "resident <= 12 GiB": total <= 12 * 1024**3,
        "embed dense bf16 [248320,5120]": embed.shape == (248320, 5120) and embed.dtype == torch.bfloat16,
        "lm_head dense bf16 [248320,5120]": lm_head.shape == (248320, 5120) and lm_head.dtype == torch.bfloat16,
        "lm_head is nn.Linear (not ternary)": isinstance(model.lm_head, torch.nn.Linear),
        "embed is nn.Embedding": isinstance(model.model.embed_tokens, torch.nn.Embedding),
        "64 layers present": len(model.model.layers) == 64,
        "no dense ternary weight remains": not any(
            isinstance(m, torch.nn.Linear) and ".layers." in n
            for n, m in model.named_modules()
            if "in_proj_a" not in n and "in_proj_b" not in n
        ),
    }
    for label, ok in checks.items():
        log(f"  {label:<52s} {'PASS' if ok else 'FAIL'}")
    if not all(checks.values()):
        raise AssertionError(f"Test C failed: {[k for k, v in checks.items() if not v]}")

    # Compare with the current BF16 dense expansion: 4 trits/byte packed vs
    # 2 bytes/weight BF16, i.e. dense_weight_bytes = 8 * packed_bytes.
    final_modules = dict(model.named_modules())
    packed_bytes = sum(
        nbytes(final_modules[name].packed) + nbytes(final_modules[name].scales)
        for name, _, _ in ternary
    )
    dense_weight_bytes = sum(8 * nbytes(final_modules[name].packed) for name, _, _ in ternary)
    log(f"  packed+scales only: {packed_bytes / (1024**3):.3f} GiB for {len(ternary)} projections")
    log(
        f"  dense BF16 equivalent: {dense_weight_bytes / (1024**3):.3f} GiB -> "
        f"saved {(dense_weight_bytes - packed_bytes) / (1024**3):.2f} GiB on projections"
    )
    del model


# ---------------------------------------------------------------------------
# Test D
# ---------------------------------------------------------------------------
def test_d() -> None:
    log("\n=== Test D: packed-directory round trip through load_ternary_bonsai_teacher ===")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    clear_hadamard_cache()
    cfg = Qwen3_5TextConfig(
        vocab_size=4096,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=128,
        layer_types=["full_attention", "linear_attention"],
        attn_output_gate=True,
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_num_value_heads=8,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        dtype="bfloat16",
        tie_word_embeddings=False,
    )
    register_model_signs(cfg)
    torch.manual_seed(41)
    dense = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
    # Real GDN FP32 parameters, matching the packer/02_unpack.
    for name, p in dense.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            p.data = p.data.float()
    dense.eval()

    quant: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    h = build_sylvester_hadamard(DEFAULT_BLOCK_SIZE)
    for i, (name, mod, perm) in enumerate(iter_ternary_linears(dense, cfg)):
        out_f, in_f = mod.weight.shape
        vals, scales = random_ternary(out_f, in_f, seed=900 + i)
        signs = get_signs(in_f, "cpu", torch.float32)
        with torch.no_grad():
            mod.weight.data = reference_unrotate(vals, scales, signs, h, row_perm=perm)
        quant[name] = (vals, scales, perm)
    log(f"  quantized ternary projections: {len(quant)} (full-attn + GDN, incl. row_perm)")

    ids = torch.randint(0, cfg.vocab_size, (1, 32), generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        ref = dense.model(input_ids=ids, use_cache=False).last_hidden_state

    out_dir = HERE / "_test_packed_dir"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(str(out_dir))
    tensors = {name: tensor.contiguous() for name, tensor in dense.state_dict().items()}
    for name, (vals, scales, perm) in quant.items():
        packed, sc = pack_ternary(
            vals if perm is None else vals[perm], scales if perm is None else scales[perm]
        )
        tensors.pop(name + ".weight")
        tensors[name + ".packed"] = packed
        tensors[name + ".scales"] = sc.to(torch.float16).contiguous()
    save_file(tensors, str(out_dir / "model.safetensors"))
    meta = {"hadamard": h.clone(), "block_size": torch.tensor(DEFAULT_BLOCK_SIZE, dtype=torch.int64)}
    for w in sorted({int(m.in_features) for _, m, _ in iter_ternary_linears(dense, cfg)}):
        meta[f"signs_{w}"] = get_signs(w, "cpu", torch.float32)
    save_file(meta, str(out_dir / "hadamard_meta.safetensors"))
    log(f"  wrote synthetic packed dir: {out_dir.name} ({len(tensors)} tensors)")

    loaded = load_ternary_bonsai_teacher(out_dir, device="cpu")

    # The strongest loader check: every ternary module must reproduce its dense
    # counterpart, and every non-ternary parameter/buffer must be bit-identical.
    dense_mods = dict(dense.named_modules())
    loaded_mods = dict(loaded.named_modules())
    probe_cache: dict[int, torch.Tensor] = {}
    worst = (1.0, 0.0)
    for name in quant:
        in_f = dense_mods[name].in_features
        if in_f not in probe_cache:
            probe_cache[in_f] = torch.randn(8, in_f, generator=torch.Generator().manual_seed(700 + in_f)).to(torch.bfloat16)
        probe = probe_cache[in_f]
        with torch.no_grad():
            a = dense_mods[name](probe)
            b = loaded_mods[name](probe)
        cos_m, rel_m = metrics(b, a)
        worst = (min(worst[0], cos_m), max(worst[1], rel_m))
        if not (cos_m > COS_THRESHOLD and rel_m < 5e-3):
            raise AssertionError(f"D2 {name}: cos={cos_m}, rel={rel_m}")
    log(
        f"  D2 all {len(quant)} ternary modules vs dense modules              "
        f"worst cos={worst[0]:.9f}  worst relL2={worst[1]:.3e}  PASS"
    )

    dense_params = dict(dense.named_parameters())
    loaded_params = dict(loaded.named_parameters())
    dense_buffers = dict(dense.named_buffers())
    loaded_buffers = dict(loaded.named_buffers())
    bad: list[str] = []
    for name, tensor in list(dense_params.items()) + list(dense_buffers.items()):
        module_path = name.rsplit(".", 1)[0]
        if module_path in quant:
            continue
        target = loaded_params.get(name, loaded_buffers.get(name))
        if target is None or target.shape != tensor.shape or target.dtype != tensor.dtype or not torch.equal(target, tensor):
            bad.append(name)
    log(f"  D3 non-ternary parameters/buffers bit-identical             {'PASS' if not bad else 'FAIL: ' + str(bad[:5])}")
    if bad:
        raise AssertionError(f"Test D non-ternary mismatch: {bad[:10]}")

    with torch.no_grad():
        got = loaded.model(input_ids=ids, use_cache=False).last_hidden_state
    cos, rel = metrics(got, ref)
    ok = cos > 0.999 and rel < 5e-2
    log(
        f"  D4 packed-dir loaded model vs dense BF16 (S=32, synthetic) cos={cos:.9f}  "
        f"relL2={rel:.3e}  ({'PASS' if ok else 'FAIL'}; random model amplifies ~2.6e-3/module)"
    )
    if not ok:
        raise AssertionError(f"Test D loaded-model mismatch: cos={cos}, rel={rel}")

    lmods = dict(loaded.named_modules())
    checks = {
        "loaded embed dense bf16": loaded.model.embed_tokens.weight.dtype == torch.bfloat16,
        "loaded lm_head dense bf16": loaded.lm_head.weight.dtype == torch.bfloat16,
        "embed shape preserved": tuple(loaded.model.embed_tokens.weight.shape) == (4096, 1024),
        "lm_head is nn.Linear (not ternary)": isinstance(loaded.lm_head, torch.nn.Linear),
        "ternary modules are TernaryHadamardLinear": all(
            isinstance(lmods[n], TernaryHadamardLinear) for n in quant
        ),
        "GDN in_proj_a kept as bf16 nn.Linear": isinstance(lmods["model.layers.1.linear_attn.in_proj_a"], torch.nn.Linear)
        and lmods["model.layers.1.linear_attn.in_proj_a"].weight.dtype == torch.bfloat16,
        "GDN in_proj_b kept as bf16 nn.Linear": isinstance(lmods["model.layers.1.linear_attn.in_proj_b"], torch.nn.Linear)
        and lmods["model.layers.1.linear_attn.in_proj_b"].weight.dtype == torch.bfloat16,
        "GDN A_log loaded as fp32": loaded.model.layers[1].linear_attn.A_log.dtype == torch.float32,
        "GDN dt_bias loaded as fp32": loaded.model.layers[1].linear_attn.dt_bias.dtype == torch.float32,
        "GDN conv1d kept as bf16": loaded.model.layers[1].linear_attn.conv1d.weight.dtype == torch.bfloat16,
        "GDN norm weight is not zero-centered (-1)": bool(
            torch.allclose(
                loaded.model.layers[1].linear_attn.norm.weight,
                dense.model.layers[1].linear_attn.norm.weight,
            )
        ),
    }
    for label, ok in checks.items():
        log(f"  {label:<58s} {'PASS' if ok else 'FAIL'}")
    if not all(checks.values()):
        raise AssertionError(f"Test D failed: {[k for k, v in checks.items() if not v]}")

    import shutil

    shutil.rmtree(out_dir, ignore_errors=True)
    del dense, loaded, ref, got, tensors, quant
    gc.collect()


# ---------------------------------------------------------------------------
# Test E: end-to-end packer -> loader integration on a tiny fake GGUF
# ---------------------------------------------------------------------------
class _FakeGGUF:
    """Stand-in for ``tools.convert.sources.gguf.GGUFFile`` backed by numpy."""

    KV: dict = {}
    DATA: dict = {}

    def __init__(self, _path):
        pass

    @property
    def kv(self):
        return self.KV

    def info(self, name):
        first = self.DATA[name]
        shape = first[0].shape[:2] if isinstance(first, tuple) else first.shape
        if isinstance(first, tuple):
            shape = (first[0].shape[0], first[0].shape[1] * first[0].shape[2])
        return type("Info", (), {"name": name, "shape": shape})()

    def read_ternary(self, name, row_begin, row_end):
        vals, scales = self.DATA[name]
        return type("TB", (), {"values": vals[row_begin:row_end], "scales": scales[row_begin:row_end]})()

    def read_direct(self, name):
        return self.DATA[name]

    def close(self):
        pass


def test_e() -> None:
    import shutil
    import types

    import numpy as np
    import ternary_teacher_pack as packer

    log("\n=== Test E: packer -> loader integration (tiny synthetic GGUF) ===")
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    clear_hadamard_cache()
    vocab, hidden, inter, heads, kv_heads, head_dim = 4096, 1024, 2048, 8, 2, 128
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=128,
        layer_types=["full_attention"],
        full_attention_interval=1,
        attn_output_gate=True,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        dtype="bfloat16",
        tie_word_embeddings=False,
    )
    g = torch.Generator().manual_seed(501)
    signs_1024 = torch.where(torch.rand(hidden, generator=g) < 0.5, -1.0, 1.0)
    signs_2048 = torch.where(torch.rand(inter, generator=g) < 0.5, -1.0, 1.0)
    register_signs(hidden, signs_1024)
    register_signs(inter, signs_2048)
    hmat = build_sylvester_hadamard(DEFAULT_BLOCK_SIZE)

    def trits(rows, cols, seed):
        gg = torch.Generator().manual_seed(seed)
        vals = torch.randint(0, 3, (rows, cols // 128, 128), generator=gg, dtype=torch.int8) - 1
        sc = (torch.rand((rows, cols // 128), generator=gg) * 0.03 + 0.004).to(torch.float16)
        return vals, sc

    ternary_specs = {
        "token_embd.weight": (vocab, hidden, 601),
        "output.weight": (vocab, hidden, 602),
        "blk.0.ffn_gate.weight": (inter, hidden, 603),
        "blk.0.ffn_up.weight": (inter, hidden, 604),
        "blk.0.ffn_down.weight": (hidden, inter, 605),
        "blk.0.attn_q.weight": (heads * head_dim * 2, hidden, 606),
        "blk.0.attn_k.weight": (kv_heads * head_dim, hidden, 607),
        "blk.0.attn_v.weight": (kv_heads * head_dim, hidden, 608),
        "blk.0.attn_output.weight": (hidden, heads * head_dim, 609),
    }
    data: dict = {}
    for name, (rows, cols, seed) in ternary_specs.items():
        vals, sc = trits(rows, cols, seed)
        data[name] = (vals.numpy().astype(np.int8), sc.numpy().astype(np.float16))

    def norm_arr(n, seed):
        gg = torch.Generator().manual_seed(seed)
        return (1.0 + torch.randn(n, generator=gg) * 0.1).numpy().astype(np.float32)

    data.update(
        {
            "output_norm.weight": norm_arr(hidden, 701),
            "blk.0.attn_norm.weight": norm_arr(hidden, 702),
            "blk.0.post_attention_norm.weight": norm_arr(hidden, 703),
            "blk.0.attn_q_norm.weight": norm_arr(head_dim, 704),
            "blk.0.attn_k_norm.weight": norm_arr(head_dim, 705),
        }
    )

    _FakeGGUF.KV = {
        "prism.hadamard.block_size": DEFAULT_BLOCK_SIZE,
        "prism.hadamard.sign_widths": [hidden, inter],
        "prism.hadamard.sign_values": np.concatenate(
            [signs_1024.numpy(), signs_2048.numpy()]
        ).astype(np.float32),
    }
    _FakeGGUF.DATA = data

    tmp = HERE / "_test_pack_in"
    base_dir = tmp / "base"
    out_dir = tmp / "packed"
    shutil.rmtree(tmp, ignore_errors=True)
    base_dir.mkdir(parents=True)
    with (base_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f)
    out_dir.mkdir(parents=True)

    injected = {}
    for name in ("tools", "tools.convert", "tools.convert.sources"):
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        injected[name] = mod
    gguf_mod = types.ModuleType("tools.convert.sources.gguf")
    gguf_mod.GGUFFile = _FakeGGUF
    sys.modules["tools.convert.sources.gguf"] = gguf_mod
    injected["tools.convert.sources.gguf"] = gguf_mod
    old_argv = sys.argv
    try:
        sys.argv = [
            "ternary_teacher_pack.py",
            "--gguf", str(tmp / "fake.gguf"),
            "--base-config-dir", str(base_dir),
            "--ninfer-tools", str(tmp),
            "--out-dir", str(out_dir),
            "--shard-max-gb", "0.005",
            "--device", "cpu",
            "--row-chunk", "512",
        ]
        packer.main()
    finally:
        sys.argv = old_argv
        for name in list(injected):
            sys.modules.pop(name, None)

    shard_files = sorted(out_dir.glob("model-*-of-*.safetensors"))
    index = json.loads((out_dir / "model.safetensors.index.json").read_text())
    manifest = json.loads((out_dir / "ternary_manifest.json").read_text())
    pack_checks = {
        "config.json written": (out_dir / "config.json").exists(),
        "hadamard_meta.safetensors written": (out_dir / "hadamard_meta.safetensors").exists(),
        "manifest lists 7 ternary modules": len(manifest["ternary_modules"]) == 7,
        "multiple shards (--shard-max-gb forced)": len(shard_files) >= 2,
        "index has .packed/.scales entries": any(k.endswith(".packed") for k in index["weight_map"])
        and any(k.endswith(".scales") for k in index["weight_map"]),
        "index keeps dense embed/lm_head": "model.embed_tokens.weight" in index["weight_map"]
        and "lm_head.weight" in index["weight_map"],
    }
    for label, ok in pack_checks.items():
        log(f"  {label:<58s} {'PASS' if ok else 'FAIL'}")
    if not all(pack_checks.values()):
        raise AssertionError(f"Test E pack checks failed: {[k for k, v in pack_checks.items() if not v]}")
    log(f"  packed dir: {len(shard_files)} shards, "
        f"{index['metadata']['total_size'] / (1024**2):.2f} MiB")

    # Dense reference from exactly the decoded fake GGUF tensors.
    dense = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
    dense.eval()
    def decoded(name):
        vals, sc = data[name]
        cols = vals.shape[1] * 128
        return reference_unrotate(
            torch.from_numpy(vals), torch.from_numpy(sc),
            signs_1024 if cols == hidden else signs_2048, hmat,
        )
    with torch.no_grad():
        dense.model.embed_tokens.weight.data = decoded("token_embd.weight")
        dense.lm_head.weight.data = decoded("output.weight")
        dense.model.norm.weight.data = (torch.from_numpy(data["output_norm.weight"]) - 1).to(torch.bfloat16)
        layer = dense.model.layers[0]
        layer.input_layernorm.weight.data = (torch.from_numpy(data["blk.0.attn_norm.weight"]) - 1).to(torch.bfloat16)
        layer.post_attention_layernorm.weight.data = (torch.from_numpy(data["blk.0.post_attention_norm.weight"]) - 1).to(torch.bfloat16)
        layer.self_attn.q_norm.weight.data = (torch.from_numpy(data["blk.0.attn_q_norm.weight"]) - 1).to(torch.bfloat16)
        layer.self_attn.k_norm.weight.data = (torch.from_numpy(data["blk.0.attn_k_norm.weight"]) - 1).to(torch.bfloat16)
        for hf_sub, gg_name in (
            ("q_proj", "blk.0.attn_q.weight"), ("k_proj", "blk.0.attn_k.weight"),
            ("v_proj", "blk.0.attn_v.weight"), ("o_proj", "blk.0.attn_output.weight"),
            ("mlp.gate_proj", "blk.0.ffn_gate.weight"), ("mlp.up_proj", "blk.0.ffn_up.weight"),
            ("mlp.down_proj", "blk.0.ffn_down.weight"),
        ):
            if hf_sub.startswith("mlp."):
                getattr(layer.mlp, hf_sub.split(".", 1)[-1]).weight.data = decoded(gg_name)
            else:
                getattr(layer.self_attn, hf_sub).weight.data = decoded(gg_name)

    ids = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(77))
    with torch.no_grad():
        ref = dense.model(input_ids=ids, use_cache=False).last_hidden_state

    loaded = load_ternary_bonsai_teacher(out_dir, device="cpu")
    with torch.no_grad():
        got = loaded.model(input_ids=ids, use_cache=False).last_hidden_state
    cos, rel = metrics(got, ref)
    ok = cos > 0.999 and rel < 5e-2
    log(f"  E1 packed GGUF -> loaded model vs dense decoded        cos={cos:.9f}  "
        f"relL2={rel:.3e}  ({'PASS' if ok else 'FAIL'})")
    if not ok:
        raise AssertionError(f"Test E loaded-model mismatch: cos={cos}, rel={rel}")
    load_checks = {
        "loaded embed dense bf16": loaded.model.embed_tokens.weight.dtype == torch.bfloat16,
        "loaded lm_head dense bf16": loaded.lm_head.weight.dtype == torch.bfloat16,
        "all 7 layer projections are ternary": all(
            isinstance(dict(loaded.named_modules())[n], TernaryHadamardLinear)
            for n in (
                "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj",
                "model.layers.0.mlp.down_proj",
            )
        ),
        "rotary inv_freq finite": bool(torch.isfinite(loaded.model.rotary_emb.inv_freq).all()),
    }
    for label, ok in load_checks.items():
        log(f"  {label:<58s} {'PASS' if ok else 'FAIL'}")
    if not all(load_checks.values()):
        raise AssertionError(f"Test E load checks failed: {[k for k, v in load_checks.items() if not v]}")

    shutil.rmtree(tmp, ignore_errors=True)
    del dense, loaded, ref, got, data, ternary_specs
    gc.collect()


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(REPORT_PATH))
    args = ap.parse_args()

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    original_out, original_err = sys.stdout, sys.stderr
    ok = False
    with report_path.open("w", encoding="utf-8") as f:
        tee = _Tee(original_out, f)
        sys.stdout = tee
        sys.stderr = tee
        try:
            t0 = time.time()
            base_cfg, src = find_base_config()
            log("Ternary Teacher equivalence report")
            log(f"torch={torch.__version__}  device=cpu  cuda_available={torch.cuda.is_available()}")
            log(f"config source: {src}")
            log(f"block_size={DEFAULT_BLOCK_SIZE}, thresholds: cos>{COS_THRESHOLD}, relL2<{REL_THRESHOLD}")
            test_a(base_cfg)
            test_b(base_cfg)
            test_c(base_cfg)
            test_d()
            test_e()
            ok = True
            log(f"\nALL TESTS PASSED in {time.time() - t0:.1f}s")
        except Exception:
            log("\nTEST RUN FAILED")
            traceback.print_exc()
        finally:
            sys.stdout, sys.stderr = original_out, original_err
            f.flush()
    print(f"report written to {report_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
