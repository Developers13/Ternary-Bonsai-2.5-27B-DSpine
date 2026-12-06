#!/usr/bin/env python3
"""Audit r4_onpolicy_answers.jsonl per domain & thinking mode for truncation / think-only / anchor yield."""
import os
import argparse, ast, collections, json, pathlib, re
from typing import Iterable, Sequence
import torch
from transformers import AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.expanduser("~/eval/r4_pipeline/r4_onpolicy_answers.jsonl"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/Documents/devin-workspace/models/ternary_teacher_packed"), trust_remote_code=True)
    tok.truncation_side = "right"
    header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    close = tok.encode("<|im_end|>", add_special_tokens=False)
    src = pathlib.Path(os.path.expanduser("~/eval/r4_teacher_72dfdda7/03_train_dspine_r4.py")).read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body if getattr(n, "name", None) == "main")
    names = {"_normalize_messages_for_template", "_infer_enable_thinking", "format_messages", "candidate_starts", "extract_asst_anchors"}
    nodes = [n for n in tree.body + main_fn.body if (isinstance(n, ast.FunctionDef) and n.name in names) or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in {"_THINK_BLOCK_RE", "TARGETS"})]
    env = dict(json=json, re=re, Iterable=Iterable, Sequence=Sequence, torch=torch, asst_start_ids=header, im_end_id=close[0])
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<r4>", "exec"), env)

    groups = collections.defaultdict(list)
    for l in pathlib.Path(args.path).read_text(encoding="utf-8").splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        key = f"{r['domain']}|think={r.get('thinking')}"
        asst = r["messages"][-1]
        rc = (asst.get("reasoning_content") or "").strip()
        ct = (asst.get("content") or "").strip()
        tcs = asst.get("tool_calls") or []
        txt = env["format_messages"](tok, r)
        ids = tok.encode(txt, add_special_tokens=False, truncation=True, max_length=4096)
        anc = env["extract_asst_anchors"](ids, last_turn_only=True)
        groups[key].append({
            "id": r["id"],
            "kind": r.get("kind"),
            "fin": r.get("finish_reason"),
            "comp": (r.get("usage") or {}).get("completion_tokens", 0),
            "reason_chars": len(rc),
            "content_chars": len(ct),
            "tc": len(tcs),
            "think_only": bool(rc and not ct and not tcs),
            "unclosed_think": ("<think>" in ct and "</think>" not in ct),
            "seq_len": len(ids),
            "anchors": len(anc),
            "cap64": min(64, len(anc)),
        })

    for k in sorted(groups):
        arr = groups[k]
        fins = collections.Counter(x["fin"] for x in arr)
        think_only = sum(x["think_only"] for x in arr)
        unclosed = sum(x["unclosed_think"] for x in arr)
        len_cut = sum(1 for x in arr if x["fin"] == "length")
        comps = sorted(x["comp"] for x in arr)
        ct_chars = sorted(x["content_chars"] for x in arr)
        cap64_sum = sum(x["cap64"] for x in arr)
        print(f"{k:22s} n={len(arr):3d} fin={dict(fins)} think_only={think_only} unclosed={unclosed} len_cut={len_cut} comp(p50/max)={comps[len(comps)//2]}/{comps[-1]} ct_chars(p10/p50)={ct_chars[len(ct_chars)//10]}/{ct_chars[len(ct_chars)//2]} cap64_sum={cap64_sum}")
        bad = [x for x in arr if x["think_only"] or x["unclosed_think"]]
        if bad:
            print("  SAMPLE_BAD:", bad[:3])

if __name__ == "__main__":
    main()
