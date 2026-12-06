#!/usr/bin/env python3
"""Evaluate a running NInfer endpoint on frozen R4 Dev / Blind / LongCtx suites.

Reports per-domain acceptance, tokens_per_round, decode_tps, prefill_tps,
and saves per-item raw metrics for paired bootstrap / t-interval comparisons.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import csv
import json
import os
import pathlib
import time
import urllib.request
import re
import uuid


def extract_swap_key() -> str:
    env_key = os.environ.get("BONSAI_API_KEY", "")
    if env_key:
        return env_key
    cfg = pathlib.Path("/etc/llama-swap/config/config.yaml")
    if cfg.is_file():
        m = re.search(r'apiKeys:\s*\n\s*-\s*"([^"]+)"', cfg.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1)
    return ""


def post(url: str, body: dict, key: str, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def agg(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    dr = sum(r["drafted"] for r in ok)
    ac = sum(r["accepted"] for r in ok)
    comp = sum(r["completion_tokens"] for r in ok)

    def mean(k: str):
        vals = [r[k] for r in ok if r.get(k) is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "n": len(ok),
        "errors": len(rows) - len(ok),
        "acceptance": round(ac / dr, 4) if dr else None,
        "tokens_per_round": round(comp / max(comp - ac, 1), 3) if comp > ac else None,
        "decode_tps": round(mean("decode_tps"), 2) if mean("decode_tps") is not None else None,
        "prefill_tps": round(mean("prefill_tps"), 1) if mean("prefill_tps") is not None else None,
        "prompt_tokens_avg": round(mean("prompt_tokens"), 0) if ok else 0,
        "completion_tokens_avg": round(mean("completion_tokens"), 0) if ok else 0,
        "wall_s_avg": round(mean("wall_s"), 2) if ok else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="bonsai-27b")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--suite", required=True, help="Path to frozen dev_eval.jsonl / blind_eval.jsonl / longctx_*.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--agent-max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--domains", nargs="*", default=None, help="Optional subset of domains")
    ap.add_argument("--no-cache-bust", action="store_true")
    ap.add_argument("--nonce-mode", choices=["deterministic", "random", "none"], default="deterministic",
                    help="deterministic uses fixed sha256(nonce_seed:id)[:8] so R3/A/B receive byte-identical prompts")
    ap.add_argument("--nonce-seed", default="20261205")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in pathlib.Path(args.suite).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.domains:
        allow = set(args.domains)
        items = [x for x in items if x["domain"] in allow]

    jsonl_path = out_dir / f"{args.label}.jsonl"
    results = []
    for idx, item in enumerate(items, 1):
        msgs = [dict(m) for m in item["messages"]]
        mode = "none" if args.no_cache_bust else args.nonce_mode
        if mode != "none":
            tag = uuid.uuid4().hex[:8] if mode == "random" else hashlib.sha256(f"{args.nonce_seed}:{item['id']}".encode()).hexdigest()[:8]
            for m in msgs:
                if m.get("role") == "user":
                    m["content"] = f"[{tag}] " + (m.get("content") or "")
                    break
        prompt_sha = hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        dom = item["domain"]
        max_t = args.agent_max_tokens if dom == "agent" else args.max_tokens
        body = {
            "model": args.model,
            "messages": msgs,
            "max_tokens": max_t,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
        }
        if item.get("tools"):
            body["tools"] = item["tools"]
        if "thinking" in item and item["thinking"] is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(item["thinking"])}

        t0 = time.monotonic()
        try:
            key = args.api_key or extract_swap_key()
            d = post(args.base_url.rstrip("/") + "/v1/chat/completions", body, key, args.timeout)
            wall = time.monotonic() - t0
            usage = d.get("usage") or {}
            tim = d.get("timings") or {}
            produced = usage.get("completion_tokens") or 0
            drafted = tim.get("draft_n") or 0
            accepted = tim.get("draft_n_accepted") or 0
            prompt_tokens = usage.get("prompt_tokens") or 0
            pred_ms = tim.get("predicted_ms") or 0.0
            prompt_ms = tim.get("prompt_ms") or 0.0
            rec = {
                "id": item["id"],
                "domain": dom,
                "prompt_sha256": prompt_sha,
                "prompt_family": item.get("prompt_family"),
                "wall_s": round(wall, 2),
                "finish": ((d.get("choices") or [{}])[0]).get("finish_reason"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": produced,
                "prefill_tps": round(prompt_tokens / (prompt_ms / 1000.0), 1) if prompt_ms > 0 else None,
                "decode_tps": round((produced - 1) / (pred_ms / 1000.0), 2) if pred_ms > 0 and produced > 1 else None,
                "drafted": drafted,
                "accepted": accepted,
                "acceptance": round(accepted / drafted, 4) if drafted else None,
                "tokens_per_round": round(produced / (produced - accepted), 3) if produced > accepted else None,
            }
        except Exception as exc:
            rec = {
                "id": item["id"],
                "domain": dom,
                "prompt_sha256": prompt_sha,
                "prompt_family": item.get("prompt_family"),
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                "wall_s": round(time.monotonic() - t0, 2),
            }
        results.append(rec)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if idx % 10 == 0 or idx == len(items):
            print(f"[{idx}/{len(items)}] last={rec.get('domain')} acc={rec.get('acceptance')} tpr={rec.get('tokens_per_round')} tps={rec.get('decode_tps')}", flush=True)

    by = collections.defaultdict(list)
    for r in results:
        by[r["domain"]].append(r)

    csv_path = out_dir / f"{args.label}_summary.csv"
    fields = ["domain", "n", "errors", "acceptance", "tokens_per_round", "decode_tps",
              "prefill_tps", "prompt_tokens_avg", "completion_tokens_avg", "wall_s_avg"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for dom in sorted(by):
            a = agg(by[dom])
            a["domain"] = dom
            w.writerow(a)
    print("SUMMARY", json.dumps({dom: agg(v) for dom, v in sorted(by.items())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
