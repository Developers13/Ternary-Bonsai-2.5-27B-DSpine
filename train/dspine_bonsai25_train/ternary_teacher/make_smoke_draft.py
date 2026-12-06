#!/usr/bin/env python3
"""Build a small, schema-valid dSpine draft init for a CPU smoke run.

The draft is *not* what this task validates — the Teacher is.  But the draft must
be exactly what ``03_train_dspine_3l.py`` expects (config keys, state-dict names,
shapes), so this script imports that very script as a module and instantiates its
own ``DSpineTrainModel`` on a meta device.  Nothing about the draft's architecture
is re-implemented here, so it cannot silently drift from the trainer.

Only the *size* is reduced (hidden 512, 8 layers, vocab 32768, small bridge), which
is what makes a forward/backward step possible on a 16-core CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def load_trainer_module(path: Path):
    spec = importlib.util.spec_from_file_location("train3l", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trainer", default=str(Path(__file__).resolve().parent.parent / "dspine_3layer_prune" / "03_train_dspine_3l.py"))
    ap.add_argument("--hidden-size", type=int, default=512,
                    help="The trainer embeds Teacher tokens with the Teacher's own weight, "
                         "so a real Teacher needs hidden_size == 5120.")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--intermediate-size", type=int, default=0,
                    help="0 -> 4 * hidden_size; set small to keep a CPU draft cheap")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--mask-token-id", type=int, default=32766)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    h = args.hidden_size
    cfg = {
        "architectures": ["Qwen3DFlashModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": args.intermediate_size or 4 * h,
        "num_hidden_layers": args.layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": h // 8,
        "vocab_size": args.vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000.0},
        "block_size": args.block_size,
        "sliding_window": 134,
        "dflash_config": {
            "target_layer_ids": [1, 16, 31, 46, 61],
            "mask_token_id": args.mask_token_id,
            "selected_prefix_last_write_refine": {"head_topk": 32},
            "selected_prefix_feature_teacher_layers": [2, 3, 4],
            "selected_prefix_code_bridge": {
                "code_size": 64,
                "rank": 16,
                "eps": 1e-5,
            },
        },
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    trainer = load_trainer_module(Path(args.trainer))
    torch.manual_seed(args.seed)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = trainer.DSpineTrainModel(cfg)
    finally:
        torch.set_default_dtype(previous)

    # Materialise the meta skeleton, then fill it: the trainer's forward must see
    # live values, and a checkpoint of `meta` tensors cannot be saved at all.
    model.to_empty(device="cpu")
    sd = {}
    gen = torch.Generator().manual_seed(args.seed)
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"{name} is still meta after to_empty")
        if t.dtype.is_floating_point:
            sd[name] = (torch.randn(t.shape, generator=gen) * 0.02).to(t.dtype)
        else:
            sd[name] = torch.zeros(t.shape, dtype=t.dtype)
    # Drop non-persistent buffers (e.g. rotary ``inv_freq``): the trainer's strict
    # load rejects them as unexpected keys.
    persistent = {n for n, _ in model.named_buffers() if n not in set(model._non_persistent_buffers_set)}
    sd = {k: v for k, v in sd.items() if k not in model._non_persistent_buffers_set and k in set(dict(model.named_parameters())) | persistent}
    for name in ("selected_prefix_bridge.out.weight",):
        if name in sd:
            sd[name] = torch.zeros_like(sd[name])
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    print(f"wrote {out/'config.json'} and {out/'model.safetensors'} ({len(sd)} tensors)")


if __name__ == "__main__":
    main()
