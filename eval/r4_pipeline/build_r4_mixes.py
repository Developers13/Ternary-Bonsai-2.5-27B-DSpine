#!/usr/bin/env python3
"""Build R4 Arm B (30/25/20/15/10 by effective cap64 anchors) and Arm A (R3 baseline replay) with zero-leakage checks."""
from __future__ import annotations
import os

import argparse
import ast
import collections
import gzip
import hashlib
import json
import pathlib
import random
import re
from typing import Iterable, Sequence

import torch
from transformers import AutoTokenizer

SEED = 20261205
TOK_DIR = os.path.expanduser("~/Documents/devin-workspace/models/ternary_teacher_packed")
R4_TRAINER = pathlib.Path(os.path.expanduser("~/eval/r4_teacher_72dfdda7/03_train_dspine_r4.py"))
EVAL_MANIFEST = pathlib.Path(os.path.expanduser("~/eval/r4_pipeline/eval_frozen/eval_manifest.json"))
R3_MIX = pathlib.Path(os.path.expanduser("~/dspine_r3_stage/data/train_mix_r3.jsonl.gz"))
R4_OLD_DIR = pathlib.Path(os.path.expanduser("~/eval/r4_teacher_72dfdda7"))

BUCKET_WEIGHTS = {
    "code": 0.30,
    "reasoning_math": 0.25,
    "agent": 0.20,
    "general": 0.15,
    "guardrail": 0.10,
}

R3_BUCKET_MAP = {
    "pb3_code": "code",
    "pb_code": "code",
    "code": "code",
    "pb3_ultrainteract": "reasoning_math",
    "pb_ultrainteract": "reasoning_math",
    "pb3_math": "reasoning_math",
    "reason": "reasoning_math",
    "swe_onpolicy": "agent",
    "swe_full_p1_4k": "agent",
    "swe_prefix": "agent",
    "swe_window_4k": "agent",
    "pb3_autoif": "general",
    "pb3_ultrafeedback": "general",
    "pb_ultrafeedback": "general",
    "pb3_ultrachat": "general",
    "pb3_lmsys": "general",
    "list": "general",
    "pb_ultrachat": "guardrail",
    "pb_lmsys": "guardrail",
    "prose": "guardrail",
    "ru": "guardrail",
}


def norm_sig(t: str) -> str:
    return " ".join((t or "").strip().lower().split())[:180]


def first_user_sig(msgs) -> str:
    for m in msgs or []:
        if m.get("role") == "user" and (m.get("content") or "").strip():
            return norm_sig(m["content"])
    return ""


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_r4_helpers(tok):
    header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    close = tok.encode("<|im_end|>", add_special_tokens=False)
    src = R4_TRAINER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body if getattr(n, "name", None) == "main")
    names = {
        "_normalize_messages_for_template",
        "_infer_enable_thinking",
        "format_messages",
        "candidate_starts",
        "extract_asst_anchors",
    }
    nodes = [
        n
        for n in tree.body + main_fn.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {"_THINK_BLOCK_RE", "TARGETS"}
        )
    ]
    env = dict(
        json=json,
        re=re,
        Iterable=Iterable,
        Sequence=Sequence,
        torch=torch,
        asst_start_ids=header,
        im_end_id=close[0],
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<r4>", "exec"), env)
    return env


def score_rows(rows: list[dict], tok, env, banned_sigs: set[str], banned_repos: set[str], banned_iids: set[str]):
    kept = []
    leaks = 0
    zero_anchor = 0
    header_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    n_hdr = len(header_ids)
    for r in rows:
        sig = first_user_sig(r.get("messages"))
        if sig in banned_sigs or r.get("repo") in banned_repos or r.get("instance_id") in banned_iids:
            leaks += 1
            continue
        for m in r.get("messages") or []:
            if m.get("role") != "assistant" and "<|im_start|>assistant" in (m.get("content") or ""):
                raise ValueError(f"Non-assistant role contains assistant header literal in row {r.get('id')}")
        text = env["format_messages"](tok, r)
        full_ids = tok.encode(text, add_special_tokens=False, truncation=False)
        ids = full_ids[:4096]
        if len(ids) < 24:
            zero_anchor += 1
            continue
        last_only = bool(r.get("supervise_last_assistant_only", False))
        if not last_only and str(r.get("kind", "")).startswith("pb3_"):
            last_only = True
        if last_only and len(full_ids) > 4096:
            last_hdr = -1
            for i in range(len(full_ids) - n_hdr + 1):
                if full_ids[i : i + n_hdr] == header_ids:
                    last_hdr = i
            if last_hdr + n_hdr >= 4096:
                raise ValueError(f"last_turn_only final header truncated past 4096 in row {r.get('id')}")
        anchors = env["extract_asst_anchors"](ids, last_turn_only=last_only)
        n_a = len(anchors)
        if n_a == 0:
            zero_anchor += 1
            continue
        rec = dict(r)
        rec["_cap64"] = min(64, n_a)
        rec["_raw_a"] = n_a
        rec["_sig"] = sig
        kept.append(rec)
    return kept, leaks, zero_anchor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r4-answers", default=os.path.expanduser("~/eval/r4_pipeline/r4_onpolicy_answers.jsonl"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/eval/r4_pipeline/mixes"))
    ap.add_argument("--target-cap64-anchors", type=int, default=300000)
    ap.add_argument("--min-anchors-new", type=int, default=32)
    args = ap.parse_args()

    rng = random.Random(SEED)
    ev = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    banned_sigs = set(ev["banned_user_sigs"])
    banned_repos = set(ev["banned_repos"])
    banned_iids = set(ev["banned_instance_ids"])

    tok = AutoTokenizer.from_pretrained(TOK_DIR, trust_remote_code=True)
    tok.truncation_side = "right"
    env = load_r4_helpers(tok)

    # 1. Load R3 mix (serves as Arm A and base replay pool for Arm B)
    r3_rows = [json.loads(l) for l in gzip.open(R3_MIX, "rt", encoding="utf-8") if l.strip()]
    r3_scored, r3_leaks, _ = score_rows(r3_rows, tok, env, banned_sigs, banned_repos, banned_iids)
    assert r3_leaks == 0, f"R3 leak={r3_leaks}"

    pools = collections.defaultdict(list)
    for r in r3_scored:
        k = r.get("kind") or "unknown"
        b = R3_BUCKET_MAP.get(k, "general")
        rec = dict(r)
        rec["domain"] = b
        pools[b].append(rec)

    # 2. Add clean writing/roleplay guardrail answers from r4_teacher_72dfdda7
    for p in (
        R4_OLD_DIR / "opb_formal_answers.jsonl",
        R4_OLD_DIR / "r4_teacher_answers.jsonl",
        R4_OLD_DIR / "r4_writing_extra_answers.jsonl",
    ):
        if p.exists():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            scored, leaks, _ = score_rows(rows, tok, env, banned_sigs, banned_repos, banned_iids)
            print(f"Loaded guardrail {p.name}: kept={len(scored)}, leaks_filtered={leaks}")
            for r in scored:
                r["domain"] = "guardrail"
                pools["guardrail"].append(r)

    # 3. Add newly generated R4 answers (code, math/reasoning, agent)
    ans_path = pathlib.Path(args.r4_answers)
    if ans_path.exists():
        rows = [json.loads(l) for l in ans_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        scored, leaks, z = score_rows(rows, tok, env, banned_sigs, banned_repos, banned_iids)
        print(f"Loaded R4 new answers: kept={len(scored)}, leaks_filtered={leaks}, zero_anchor={z}")
        for r in scored:
            if r["_cap64"] < args.min_anchors_new and r.get("domain") != "agent":
                continue
            dom = r.get("domain", "unknown")
            b = "reasoning_math" if dom in ("math", "reasoning") else dom
            r["domain"] = b
            # Prioritize new R4 rows ahead of old replay inside each bucket
            pools[b].insert(0, r)

    # 4. Sample Arm B by target cap64 anchor budget per bucket
    arm_b = []
    bucket_stats = {}
    seen_sigs_b = set()
    for b, frac in BUCKET_WEIGHTS.items():
        budget = int(round(args.target_cap64_anchors * frac))
        cand = pools[b]
        # Prefer new R4 rows (front of list) + shuffled R3 rows, deduplicated by sig
        new_part = [x for x in cand if str(x.get("kind", "")).startswith("r4_")]
        old_part = [x for x in cand if not str(x.get("kind", "")).startswith("r4_")]
        rng.shuffle(new_part)
        rng.shuffle(old_part)
        ordered = new_part + old_part
        acc_anchors = 0
        picked = []
        for x in ordered:
            if x["_sig"] in seen_sigs_b and b != "agent":
                continue
            seen_sigs_b.add(x["_sig"])
            picked.append(x)
            acc_anchors += x["_cap64"]
            if acc_anchors >= budget:
                break
        bucket_stats[b] = {
            "target_anchors": budget,
            "actual_cap64_anchors": acc_anchors,
            "rows": len(picked),
            "new_r4_rows": sum(1 for x in picked if str(x.get("kind", "")).startswith("r4_")),
        }
        arm_b.extend(picked)

    rng.shuffle(arm_b)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_clean(path: pathlib.Path, rows: list[dict]):
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in rows:
                clean = {k: v for k, v in r.items() if not k.startswith("_")}
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    arm_a_rows = []
    for r in r3_scored:
        rec = dict(r)
        rec["domain"] = R3_BUCKET_MAP.get(rec.get("kind") or "unknown", "general")
        arm_a_rows.append(rec)

    p_a = out_dir / "arm_a_r3_replay.jsonl.gz"
    p_b = out_dir / "arm_b_r4_balanced.jsonl.gz"
    write_clean(p_a, arm_a_rows)
    write_clean(p_b, arm_b)

    tot_b = sum(s["actual_cap64_anchors"] for s in bucket_stats.values())
    for b, s in bucket_stats.items():
        s["share_pct"] = round(s["actual_cap64_anchors"] * 100.0 / max(1, tot_b), 2)

    manifest = {
        "seed": SEED,
        "arm_a_rows": len(arm_a_rows),
        "arm_a_cap64_anchors": sum(r["_cap64"] for r in arm_a_rows),
        "arm_b_rows": len(arm_b),
        "arm_b_cap64_anchors": tot_b,
        "arm_b_buckets": bucket_stats,
        "sha256": {
            "arm_a": sha256_file(p_a),
            "arm_b": sha256_file(p_b),
        },
    }
    (out_dir / "mix_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("MIX MANIFEST:", json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
