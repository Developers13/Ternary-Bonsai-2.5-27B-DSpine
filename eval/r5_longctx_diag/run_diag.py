#!/usr/bin/env python3
"""Run controlled length diagnostic (4K/8K/16K/32K/64K/96K) against :5802."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import time
import urllib.request


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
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
        "prompt_tokens_avg": round(mean("prompt_tokens"), 0) if ok else 0,
        "acceptance": round(ac / dr, 4) if dr else None,
        "tokens_per_round": round(comp / max(comp - ac, 1), 3) if comp > ac else None,
        "decode_tps": round(mean("decode_tps"), 2) if mean("decode_tps") is not None else None,
        "prefill_tps": round(mean("prefill_tps"), 1) if mean("prefill_tps") is not None else None,
        "ms_per_round": round(mean("ms_per_round"), 2) if mean("ms_per_round") is not None else None,
        "completion_tokens_avg": round(mean("completion_tokens"), 0) if ok else 0,
        "wall_s_avg": round(mean("wall_s"), 2) if ok else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:5802")
    ap.add_argument("--model", default="bonsai-27b")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--nonce-seed", default="20261206")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    items = [json.loads(l) for l in pathlib.Path(args.suite).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    results = []
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if "error" not in r:
                    done.add(r["id"])
                    results.append(r)

    remaining = [x for x in items if x["id"] not in done]
    print(f"Total={len(items)} done={len(done)} remaining={len(remaining)}", flush=True)

    for idx, item in enumerate(remaining, 1):
        msgs = [dict(m) for m in item["messages"]]
        tag = hashlib.sha256(f"{args.nonce_seed}:{item['id']}".encode()).hexdigest()[:8]
        for m in msgs:
            if m.get("role") == "user":
                m["content"] = f"[{tag}] " + (m.get("content") or "")
                break
        body = {
            "model": args.model,
            "messages": msgs,
            "max_tokens": args.max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
        }
        if item.get("tools"):
            body["tools"] = item["tools"]
        if item.get("thinking") is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(item["thinking"])}

        t0 = time.monotonic()
        try:
            d = post(args.base_url.rstrip("/") + "/v1/chat/completions", body, args.timeout)
            wall = time.monotonic() - t0
            usage = d.get("usage") or {}
            tim = d.get("timings") or {}
            produced = usage.get("completion_tokens") or 0
            drafted = tim.get("draft_n") or 0
            accepted = tim.get("draft_n_accepted") or 0
            prompt_tokens = usage.get("prompt_tokens") or 0
            pred_ms = tim.get("predicted_ms") or 0.0
            prompt_ms = tim.get("prompt_ms") or 0.0
            rounds = max(produced - accepted, 1)
            rec = {
                "id": item["id"],
                "base_id": item["base_id"],
                "domain": item["domain"],
                "bucket": item["bucket"],
                "tail_sha256": item.get("tail_sha256"),
                "wall_s": round(wall, 2),
                "finish": ((d.get("choices") or [{}])[0]).get("finish_reason"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": produced,
                "prefill_tps": round(prompt_tokens / (prompt_ms / 1000.0), 1) if prompt_ms > 0 else None,
                "decode_tps": round((produced - 1) / (pred_ms / 1000.0), 2) if pred_ms > 0 and produced > 1 else None,
                "ms_per_round": round(pred_ms / rounds, 2) if pred_ms > 0 else None,
                "drafted": drafted,
                "accepted": accepted,
                "acceptance": round(accepted / drafted, 4) if drafted else None,
                "tokens_per_round": round(produced / rounds, 3) if produced > accepted else None,
            }
        except Exception as exc:
            rec = {
                "id": item["id"],
                "base_id": item["base_id"],
                "domain": item["domain"],
                "bucket": item["bucket"],
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                "wall_s": round(time.monotonic() - t0, 2),
            }
        results.append(rec)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{idx}/{len(remaining)}] {rec['id']} p_tok={rec.get('prompt_tokens')} "
            f"acc={rec.get('acceptance')} tpr={rec.get('tokens_per_round')} "
            f"tps={rec.get('decode_tps')} ms/rnd={rec.get('ms_per_round')}",
            flush=True,
        )

    by_db = collections.defaultdict(list)
    by_b = collections.defaultdict(list)
    for r in results:
        by_db[(r["domain"], r["bucket"])].append(r)
        by_b[r["bucket"]].append(r)
    print("\n=== BY DOMAIN x BUCKET ===")
    for dom in sorted({r["domain"] for r in results}):
        for b in ["4k", "8k", "16k", "32k", "64k", "96k"]:
            if (dom, b) in by_db:
                print(f"{dom:15s} {b:4s}: {agg(by_db[(dom, b)])}")
    print("\n=== OVERALL BY BUCKET ===")
    for b in ["4k", "8k", "16k", "32k", "64k", "96k"]:
        if b in by_b:
            print(f"ALL             {b:4s}: {agg(by_b[b])}")


if __name__ == "__main__":
    main()
