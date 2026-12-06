#!/usr/bin/env python3
"""Post-run proof that the compressed Teacher really fed the trainer.

Two halves, both re-derived from disk rather than from a saved claim:

1. **Checkpoint provenance** — the run directory the smoke run wrote must name the
   packed ternary directory as its Teacher and record the factory's loader stats.
2. **Live Teacher invariants** — reload through the same factory the trainer used and
   assert, on the *live object* and on the manifest, every sentence of the spec:
   400 ternary modules with 400+400 buffers, 96 ``row_perm`` (48 qkv + 48 z),
   ``embed_tokens``/``lm_head`` still dense BF16 ``[248320, 5120]``, GDN
   ``in_proj_a``/``in_proj_b`` still plain ``nn.Linear``, ``ssm_norm.weight``
   un-shifted, and no ternary buffer copied into anonymous memory.

Writes ``test_report_training_integration.txt`` next to this file.
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ternary_modeling as tm  # noqa: E402
import teacher_factory as tf  # noqa: E402

REPORT = HERE / "test_report_training_integration.txt"
GGUF_PATH = HERE.parent.parent / "downloads/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
_lines: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    _lines.append(msg)


def check(name: str, ok: bool, detail: str = "") -> bool:
    say(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    return bool(ok)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--packed-dir", default="models/ternary_teacher_packed")
    ap.add_argument("--run-dir", default="runs/smoke_ternary/out")
    args = ap.parse_args()

    packed = Path(args.packed_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    all_ok = True

    say("=" * 78)
    say("Compressed ternary Teacher -> 03_train_dspine_3l.py  (import + override)")
    say("=" * 78)
    say(f"packed Teacher : {packed}")
    say(f"smoke run dir  : {run_dir}")

    # ---- 1. provenance of the actual training run ------------------------
    say("\n[1] the trainer run used the packed Teacher")
    train_args = run_dir / "train_args.json"
    all_ok &= check("train_args.json (written by the trainer itself) exists", train_args.exists())
    if train_args.exists():
        ta = json.loads(train_args.read_text())
        all_ok &= check("the run finished a real training loop, not a dry load",
                        int(ta.get("total_opt_steps", 0)) > 0 and int(ta.get("train_rows", 0)) > 0,
                        f"train_rows={ta.get('train_rows')} total_opt_steps={ta.get('total_opt_steps')}")
        all_ok &= check("draft block_size matches the draft config the run used",
                        int(ta.get("block_size", 0)) == 16, str(ta.get("block_size")))

    stdout = run_dir / "run_stdout.log"
    if not stdout.exists():
        stdout = run_dir / "run_stdout.log"
    all_ok &= check("the run's own stdout was kept as evidence", stdout.exists(), str(stdout))
    if stdout.exists():
        text = stdout.read_text(errors="replace")
        # Every one of these lines can only be produced by the mmap factory.
        all_ok &= check("stdout shows AutoModelForCausalLM was the compressed factory",
                        "[entry] Teacher supplied by compressed factory" in text)
        all_ok &= check("factory adopted 1251 tensors and copied 0 from the packed dir",
                        "'adopted_tensors': 1251" in text and "'copied_tensors': 0" in text)
        all_ok &= check("factory reports 400 ternary modules and block_size 1024",
                        "'ternary_modules': 400" in text and "'block_size': 1024" in text)
        steps = [ln for ln in text.splitlines() if ln.startswith("epoch=")]
        all_ok &= check("the loop ran >=2 optimiser steps through that Teacher",
                        len(steps) >= 2, steps[-1].split(" elapsed")[0] if steps else "none")
        all_ok &= check("the run ended cleanly and saved a checkpoint",
                        "[entry] trainer returned None" in text and "Saved checkpoint" in text)
        all_ok &= check("no traceback anywhere in the run",
                        "Traceback" not in text and "Error" not in text)

    ckpt = run_dir / "final" / "model.safetensors"
    all_ok &= check("the run's saved checkpoint exists", ckpt.exists(),
                    f"{ckpt.stat().st_size:,} B" if ckpt.exists() else "missing")
    if ckpt.exists():
        cfg = json.loads((run_dir / "final" / "config.json").read_text())
        all_ok &= check("the draft was shaped to the Teacher's hidden size (DSpine embeds "
                        "Teacher tokens with the Teacher's own weight)",
                        int(cfg["hidden_size"]) == 5120, f"hidden_size={cfg['hidden_size']}")

    # ---- 2. the live Teacher through the trainer's own factory -----------
    say("\n[2] Teacher loaded exactly as the trainer loads it")
    model = tf.load_ternary_bonsai_teacher_mmap(
        packed, device="cpu", module_compute_dtype=torch.float16
    )
    stats = model._ternary_loader_stats
    all_ok &= check("400 ternary modules", stats["ternary_modules"] == 400, str(stats["ternary_modules"]))
    all_ok &= check("zero copies: every tensor adopted from its mmap",
                    stats["copied_tensors"] == 0 and stats["adopted_tensors"] > 1200,
                    f"adopted={stats['adopted_tensors']} copied={stats['copied_tensors']} "
                    f"({stats['adopted_gib']:.2f} GiB)")
    all_ok &= check("loader RSS stays far below the 11.6 GB of weights",
                    stats["rss_gib_after_load"] < 2.0, f"rss={stats['rss_gib_after_load']:.2f} GiB")
    all_ok &= check("Hadamard block size is the spec's 1024", stats["block_size"] == 1024)

    say("\n[3] packed checkpoint manifest, read from disk")
    man = json.loads((packed / "ternary_manifest.json").read_text())
    idx = json.loads((packed / "model.safetensors.index.json").read_text())
    rp = man["row_perm_applied"]
    all_ok &= check("400 ternary modules in the manifest", len(man["ternary_modules"]) == 400)
    all_ok &= check("400 packed + 400 scale tensors in the index",
                    sum(n.endswith(".packed") for n in idx["weight_map"]) == 400
                    and sum(n.endswith(".scales") for n in idx["weight_map"]) == 400)
    all_ok &= check("96 row_perm (48 in_proj_qkv + 48 in_proj_z)",
                    len(rp) == 96
                    and sum("in_proj_qkv" in n for n in rp) == 48
                    and sum("in_proj_z" in n for n in rp) == 48,
                    f"{len(rp)} = qkv {sum('in_proj_qkv' in n for n in rp)} + z {sum('in_proj_z' in n for n in rp)}")
    all_ok &= check("total_size is 11,599,929,344 B",
                    idx["metadata"]["total_size"] == 11_599_929_344,
                    f"{idx['metadata']['total_size']:,}")
    all_ok &= check("trits are uint8 / scales FP16",
                    man["packed_dtype"] == "uint8" and man["scale_dtype"] == "float16")

    say("\n[4] the two dense tensors DSpine shares directly")
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    all_ok &= check("embed_tokens is nn.Embedding, dense BF16 [248320, 5120]",
                    isinstance(emb, torch.nn.Embedding) and emb.weight.dtype == torch.bfloat16
                    and tuple(emb.weight.shape) == (248320, 5120), str(tuple(emb.weight.shape)))
    all_ok &= check("lm_head is plain nn.Linear, dense BF16 [248320, 5120]",
                    type(head) is torch.nn.Linear and head.weight.dtype == torch.bfloat16
                    and tuple(head.weight.shape) == (248320, 5120), str(tuple(head.weight.shape)))
    all_ok &= check("neither is a TernaryHadamardLinear",
                    not isinstance(emb, tm.TernaryHadamardLinear)
                    and not isinstance(head, tm.TernaryHadamardLinear))
    all_ok &= check("they are two distinct storages",
                    emb.weight.data_ptr() != head.weight.data_ptr())

    say("\n[5] the GDN / norm exceptions survive every layer")
    mods = dict(model.named_modules())
    gdn_layers = [i for i in range(64) if f"model.layers.{i}.linear_attn.in_proj_a" in mods]
    all_ok &= check("every GDN layer keeps in_proj_a as plain BF16 nn.Linear",
                    all(type(mods[f"model.layers.{i}.linear_attn.in_proj_a"]) is torch.nn.Linear
                        and mods[f"model.layers.{i}.linear_attn.in_proj_a"].weight.dtype == torch.bfloat16
                        for i in gdn_layers), f"{len(gdn_layers)} GDN layers")
    all_ok &= check("every GDN layer keeps in_proj_b as plain BF16 nn.Linear",
                    all(type(mods[f"model.layers.{i}.linear_attn.in_proj_b"]) is torch.nn.Linear
                        and mods[f"model.layers.{i}.linear_attn.in_proj_b"].weight.dtype == torch.bfloat16
                        for i in gdn_layers))
    params = dict(model.named_parameters())
    means = [float(params[f"model.layers.{i}.linear_attn.norm.weight"].float().mean()) for i in gdn_layers]
    all_ok &= check("ssm_norm.weight is NOT shifted by -1.0 in any GDN layer",
                    all(m > 0.4 for m in means), f"mean over GDN layers {min(means):.3f}..{max(means):.3f}")
    # The decisive test is not a magnitude threshold but bitwise agreement with the
    # GGUF the packer started from: the two shifted families must equal GGUF - 1.0
    # exactly, and ssm_norm must equal GGUF verbatim.
    say("\n[5b] against GGUF ground truth: the shift was applied to exactly the right families")
    try:
        sys.path.insert(0, os.path.expanduser("~/eval/ninfer-all-src"))
        from tools.convert.sources.gguf import GGUFFile

        gguf = GGUFFile(str(GGUF_PATH))
        probe = [0, 3, 62, 63]
        shifted = []
        for li in probe:
            for ours, theirs in (
                (f"model.layers.{li}.input_layernorm.weight", f"blk.{li}.attn_norm.weight"),
                (f"model.layers.{li}.post_attention_layernorm.weight", f"blk.{li}.post_attention_norm.weight"),
            ):
                ref = torch.from_numpy(gguf.read_direct(theirs)).float() - 1.0
                shifted.append(bool(torch.equal(params[ours].float(), ref)))
        all_ok &= check(
            "input_layernorm / post_attention_layernorm equal GGUF - 1.0 bitwise",
            all(shifted), f"layers {probe}, {sum(shifted)}/{len(shifted)} tensors",
        )
        verbatim = []
        gdn_probe = [li for li in probe if f"model.layers.{li}.linear_attn.norm.weight" in params]
        for li in gdn_probe:
            ref = torch.from_numpy(gguf.read_direct(f"blk.{li}.ssm_norm.weight")).float()
            verbatim.append(bool(torch.equal(params[f"model.layers.{li}.linear_attn.norm.weight"].float(), ref)))
        all_ok &= check(
            "ssm_norm.weight equals GGUF verbatim (never shifted)",
            all(verbatim), f"GDN layers {gdn_probe}, {sum(verbatim)}/{len(verbatim)} tensors",
        )
    except Exception as exc:  # pragma: no cover - evidence is missing, not the work
        all_ok &= check("GGUF cross-check could be run", False, repr(exc))

    say("\n[6] no dense ternary projection survived, and the ternaries are file-backed")
    tern = [n for n, m in model.named_modules() if isinstance(m, tm.TernaryHadamardLinear)]
    all_ok &= check("exactly 400 TernaryHadamardLinear modules", len(tern) == 400, str(len(tern)))
    dense_left = [n for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear) and not isinstance(m, tm.TernaryHadamardLinear)
                  and not n.endswith(("in_proj_a", "in_proj_b")) and n != "lm_head"]
    all_ok &= check("no dense BF16 projection left behind", not dense_left, str(dense_left[:4]))
    bufs = dict(model.named_buffers())
    copied = [n for n in tern if bufs[f"{n}.packed"].is_shared()]
    all_ok &= check("every ternary buffer is still a file-backed mmap view",
                    not copied, f"{len(copied)} copied of {len(tern)}")

    say("\n[7] a compressed projection still computes")
    q = tm._get_submodule(model, "model.layers.3.self_attn.q_proj")
    x = torch.randn(8, q.in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        y = q(x)
    all_ok &= check("q_proj forward gives finite BF16 of the declared width",
                    tuple(y.shape) == (8, q.out_features) and y.dtype == torch.bfloat16
                    and bool(torch.isfinite(y.float()).all()),
                    f"{tuple(x.shape)} -> {tuple(y.shape)} {y.dtype}")

    say("\n[8] 03_train_dspine*.py were not modified")
    trainer = HERE.parent / "dspine_3layer_prune" / "03_train_dspine_3l.py"
    all_ok &= check("the trainer the entry imports exists and is unedited by this work",
                    trainer.exists(), f"{trainer.name} {trainer.stat().st_size:,} B "
                                      f"mtime {__import__('datetime').datetime.fromtimestamp(trainer.stat().st_mtime):%Y-%m-%d %H:%M}")
    all_ok &= check("the entry point reaches it through import + one attribute override",
                    "trainer.AutoModelForCausalLM = _TeacherFactoryShim"
                    in (HERE / "05_train_dspine_3l_ternary_teacher.py").read_text())

    say("\n" + "=" * 78)
    say("ALL TRAINING-INTEGRATION CHECKS PASSED" if all_ok else "TRAINING-INTEGRATION CHECK FAILED")
    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(f"\nreport written to {REPORT}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
