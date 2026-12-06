#!/usr/bin/env python3
"""Generate Round 3 T=1.0 on-policy trajectories locally on .102 (long Open-PerfectBlend + SWE tool calls)."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

PB_QUOTAS = [
    ("mlabonne/ultrachat_200k_sft", "pb3_ultrachat", 550),
    ("openbmb/UltraInteract_sft", "pb3_ultrainteract", 400),
    ("theblackcat102/evol-codealpaca-v1", "pb3_code", 400),
    ("HuggingFaceH4/ultrafeedback_binarized", "pb3_ultrafeedback", 250),
    ("Post-training-Data-Flywheel/AutoIF-instruct-61k", "pb3_autoif", 200),
    ("meta-math/MetaMathQA", "pb3_math", 100),
    ("mlabonne/lmsys-arena-human-preference-55k-sharegpt", "pb3_lmsys", 100),
]

BENCH_SNIPPETS = (
    "history of the printing press",
    "thread-safe lru cache with ttl expiry",
    "train leaves city a at 09:00",
    "как работает спекулятивное декодирование",
    "everyday kitchen items",
)


def extract_swap_key() -> str:
    env_key = os.environ.get("BONSAI_API_KEY", "")
    if env_key:
        return env_key
    p = Path(os.path.expanduser("~/eval/swe-traces/run_draft_sweep.sh"))
    if p.is_file():
        m = re.search(r"Bearer\s+([A-Za-z0-9._-]+)", p.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)
    return ""


def load_excluded_sigs(extra_globs: list[str]) -> tuple[set[str], set[str]]:
    """Return (banned_user_prefixes, banned_swe_ids)."""
    banned_sigs: set[str] = set()
    banned_ids: set[str] = set()
    for pat in extra_globs:
        for p_str in glob.glob(pat):
            p = Path(p_str)
            if not p.is_file():
                continue
            items = json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else [
                json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()
            ]
            for obj in items:
                if obj.get("instance_id"):
                    banned_ids.add(str(obj["instance_id"]))
                if obj.get("id"):
                    banned_ids.add(str(obj["id"]))
                for m in obj.get("messages", []):
                    if m.get("role") == "user" and (m.get("content") or "").strip():
                        banned_sigs.add(m["content"].strip().lower()[:180])
                        break
    return banned_sigs, banned_ids


def build_pb_long_tasks(parquet_path: Path, excluded: set[str], seed: int) -> list[dict]:
    table = pq.read_table(parquet_path, columns=["conversations", "source"])
    rows_by_src: dict[str, list[dict]] = collections.defaultdict(list)
    target_sources = {s for s, _, _ in PB_QUOTAS}

    for row in table.to_pylist():
        src = row.get("source")
        if src not in target_sources:
            continue
        convs = row.get("conversations") or []
        msgs: list[dict] = []
        for turn in convs:
            frm = (turn.get("from") or "").lower()
            val = (turn.get("value") or "").strip()
            if not val:
                continue
            if frm == "system":
                msgs.append({"role": "system", "content": val})
            elif frm in ("human", "user"):
                msgs.append({"role": "user", "content": val})
            elif frm in ("gpt", "assistant"):
                msgs.append({"role": "assistant", "content": val})

        # Keep multi-turn or substantive prefixes ending on a user prompt within ~8K chars (~2.2K tokens)
        user_indices = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        if not user_indices:
            continue
        first_user = msgs[user_indices[0]]["content"]
        low = first_user.lower()
        if any(b in low for b in BENCH_SNIPPETS) or low[:180] in excluded:
            continue

        # Pick the latest user turn such that prefix length sits between 900 and 8500 chars when available
        chosen_prefix = None
        for uidx in reversed(user_indices):
            cand = msgs[: uidx + 1]
            tot_chars = sum(len(m["content"]) for m in cand)
            if 900 <= tot_chars <= 8500:
                chosen_prefix = cand
                break
        if chosen_prefix is None:
            # Fallback to turn 0 if substantive (>= 120 chars for math/autoif or >= 200 chars / long original conv)
            orig_chars = sum(len(m["content"]) for m in msgs)
            p0 = msgs[: user_indices[0] + 1]
            min_u = 120 if src in ("meta-math/MetaMathQA", "Post-training-Data-Flywheel/AutoIF-instruct-61k") else 200
            if (orig_chars >= 3500 or len(first_user) >= min_u) and sum(len(m["content"]) for m in p0) <= 8500:
                chosen_prefix = p0
        if not chosen_prefix:
            continue

        rows_by_src[src].append({"messages": chosen_prefix, "sig": low[:180]})

    rng = random.Random(seed)
    seen = set(excluded)
    tasks: list[dict] = []
    for src, kind, quota in PB_QUOTAS:
        cand = rows_by_src[src]
        rng.shuffle(cand)
        picked = 0
        for item in cand:
            if item["sig"] in seen:
                continue
            seen.add(item["sig"])
            if kind in ("pb3_ultrainteract", "pb3_math"):
                thinking = True
            elif kind == "pb3_code":
                thinking = (picked % 2) == 0
            elif kind == "pb3_autoif":
                thinking = (picked % 2) == 0
            else:
                thinking = (picked % 5) < 3
            tasks.append({
                "id": f"{kind}_{picked}",
                "kind": kind,
                "source": src,
                "thinking": thinking,
                "supervise_last_assistant_only": True,
                "messages": item["messages"],
            })
            picked += 1
            if picked >= quota:
                break
        print(f"Pool {kind:18s}: picked {picked}/{quota} from {len(cand)} long candidates")

    rng.shuffle(tasks)
    return tasks


def build_swe_tasks(
    swe_path: Path,
    banned_sigs: set[str],
    banned_ids: set[str],
    max_tasks: int,
    seed: int,
    prefixes_per_row: int = 2,
) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []
    for line in swe_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        rid = str(row.get("id", ""))
        iid = str(row.get("instance_id", ""))
        if rid in banned_ids or (iid and iid in banned_ids):
            continue
        msgs = row.get("messages") or []
        tools = row.get("tools")
        if not msgs or not tools:
            continue
        u0 = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if u0.strip().lower()[:180] in banned_sigs:
            continue

        # Sample up to prefixes_per_row distinct early/mid tool-call prefixes fitting ~11K chars (~3K tokens)
        asst_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("tool_calls")]
        if not asst_idxs:
            continue
        valid_cands = []
        for cidx in asst_idxs[:8]:
            pref = msgs[:cidx]
            if sum(len(json.dumps(m, ensure_ascii=False)) for m in pref) <= 11500:
                valid_cands.append((cidx, pref))
        if not valid_cands:
            pref0 = msgs[:2]
            if sum(len(json.dumps(m, ensure_ascii=False)) for m in pref0) <= 11500:
                valid_cands.append((2, pref0))
        if not valid_cands:
            continue
        rng.shuffle(valid_cands)
        for cand_idx, prefix in valid_cands[: max(1, prefixes_per_row)]:
            tasks.append({
                "id": f"swe_onp_{rid}_{cand_idx}",
                "group_id": iid or rid,
                "kind": "swe_onpolicy",
                "thinking": True,
                "supervise_last_assistant_only": True,
                "tools": tools,
                "messages": prefix,
            })
    rng.shuffle(tasks)
    return tasks[:max_tasks]


def chat_completion(url: str, api_key: str, model: str, task: dict, max_tokens: int, timeout: float) -> dict:
    body: dict = {
        "model": model,
        "messages": task["messages"],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": bool(task["thinking"])},
    }
    if task.get("tools"):
        raw_tools = [json.loads(t) if isinstance(t, str) else t for t in task["tools"]]
        body["tools"] = raw_tools
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pb_long", "swe_onpolicy"], required=True)
    ap.add_argument("--parquet", default=os.path.expanduser("~/eval/open_perfectblend_shard0/data/train-00000-of-00006.parquet"))
    ap.add_argument("--swe-jsonl", default=os.path.expanduser("~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/swe600.jsonl"))
    ap.add_argument("--base-url", default="http://127.0.0.1:9998/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="bonsai-27b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=2000)
    ap.add_argument("--swe-prefixes-per-row", type=int, default=2,
                    help="Max distinct prefix cutpoints sampled per SWE trajectory in swe_onpolicy mode")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench_globs = [
        os.path.expanduser("~/eval/SPEED-Bench/prepared/*.jsonl"),
        os.path.expanduser("~/eval/swe-traces/eval_tool_probes_unseen.json"),
        os.path.expanduser("~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/tool_probes.json"),
    ]
    exclude_globs = list(bench_globs)
    if args.mode == "pb_long":
        exclude_globs.extend([
            os.path.expanduser("~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_train.jsonl"),
            os.path.expanduser("~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_perfectblend.jsonl"),
        ])
    banned_sigs, banned_ids = load_excluded_sigs(exclude_globs)
    print(f"Exclusions loaded: {len(banned_sigs)} prefixes, {len(banned_ids)} ids")

    if args.mode == "pb_long":
        tasks = build_pb_long_tasks(Path(args.parquet), banned_sigs, args.seed)[: args.max_tasks]
    else:
        tasks = build_swe_tasks(
            Path(args.swe_jsonl),
            banned_sigs,
            banned_ids,
            args.max_tasks,
            args.seed,
            prefixes_per_row=args.swe_prefixes_per_row,
        )
    print(f"Prepared {len(tasks)} tasks for mode={args.mode}")
    if args.dry_run:
        for t in tasks[:3]:
            print("  SAMPLE:", t["id"], "turns=", len(t["messages"]), "thinking=", t["thinking"])
        return

    api_key = args.api_key or extract_swap_key()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.open("r", encoding="utf-8"):
            if line.strip():
                done_ids.add(json.loads(line)["id"])
        print(f"Resuming: {len(done_ids)} already written")

    remaining = [t for t in tasks if t["id"] not in done_ids]
    print(f"Remaining to generate: {len(remaining)}")
    t0 = time.time()
    ok = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, task in enumerate(remaining, 1):
            try:
                resp = chat_completion(args.base_url, api_key, args.model, task, args.max_tokens, args.timeout)
                msg = ((resp.get("choices") or [{}])[0].get("message") or {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                tcs = msg.get("tool_calls") or []
                if args.mode == "swe_onpolicy" and not tcs:
                    continue
                asst_msg: dict = {"role": "assistant"}
                if args.mode == "swe_onpolicy":
                    if reasoning:
                        asst_msg["reasoning_content"] = reasoning
                    if content:
                        asst_msg["content"] = content
                    asst_msg["tool_calls"] = tcs
                else:
                    if not (reasoning.strip() or content.strip()):
                        continue
                    if reasoning:
                        asst_msg["reasoning_content"] = reasoning
                    asst_msg["content"] = content

                record = {
                    "id": task["id"],
                    "kind": task["kind"],
                    "thinking": task["thinking"],
                    "supervise_last_assistant_only": bool(task.get("supervise_last_assistant_only", True)),
                    "messages": task["messages"] + [asst_msg],
                }
                if task.get("group_id"):
                    record["group_id"] = task["group_id"]
                if task.get("tools"):
                    record["tools"] = task["tools"]
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
                if idx % 25 == 0 or idx == len(remaining):
                    print(f"[{idx}/{len(remaining)}] ok={ok} elapsed={time.time()-t0:.1f}s", flush=True)
            except Exception as exc:
                print(f"[{idx}/{len(remaining)}] ERROR {task['id']}: {exc}", flush=True)


if __name__ == "__main__":
    main()
