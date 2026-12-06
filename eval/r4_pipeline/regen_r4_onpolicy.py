#!/usr/bin/env python3
"""Generate R4 on-policy teacher trajectories against Bonsai 2.5 27B (:9998 or any OpenAI endpoint)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
import urllib.request


def extract_swap_key() -> str:
    env_key = os.environ.get("BONSAI_API_KEY", "")
    if env_key:
        return env_key
    for cfg in (
        pathlib.Path("/etc/llama-swap/config/config.yaml"),
        pathlib.Path(os.path.expanduser("~/eval/swe-traces/run_draft_sweep.sh")),
    ):
        if cfg.is_file():
            txt = cfg.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'apiKeys:\s*\n\s*-\s*"([^"]+)"', txt) or re.search(r"Bearer\s+([A-Za-z0-9._-]+)", txt)
            if m:
                return m.group(1)
    return ""


def call_teacher(base_url: str, key: str, model: str, task: dict, max_tokens: int, seed: int, timeout: float, thinking_budget: int = 0) -> dict:
    body: dict = {
        "model": model,
        "messages": task["messages"],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": bool(task.get("thinking", True))},
    }
    if task.get("tools"):
        body["tools"] = task["tools"]
    if thinking_budget > 0 and task.get("thinking", True) and task.get("domain") != "agent":
        body["thinking_budget"] = thinking_budget
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.expanduser("~/eval/r4_pipeline/r4_prompt_pool.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/eval/r4_pipeline/r4_onpolicy_answers.jsonl"))
    ap.add_argument("--base-url", default="http://127.0.0.1:9998")
    ap.add_argument("--model", default="bonsai-27b")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking-max-tokens", type=int, default=3584)
    ap.add_argument("--thinking-budget", type=int, default=1536)
    ap.add_argument("--agent-max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--domain-quotas", nargs="*", default=None, help="e.g. code=550 math=200 reasoning=200 agent=250")
    args = ap.parse_args()

    key = args.api_key or extract_swap_key()
    tasks = [json.loads(l) for l in pathlib.Path(args.pool).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.domains:
        allow = set(args.domains)
        tasks = [t for t in tasks if t["domain"] in allow]
    if args.domain_quotas:
        quotas = {}
        for kv in args.domain_quotas:
            k, v = kv.split("=", 1)
            quotas[k] = int(v)
        # Round-robin across kind inside each domain for balanced coverage
        import collections
        by_dom_kind = collections.defaultdict(lambda: collections.defaultdict(list))
        for t in tasks:
            if t["domain"] in quotas:
                by_dom_kind[t["domain"]][t.get("kind", t["domain"])].append(t)
        selected = []
        for dom, q in quotas.items():
            kd = by_dom_kind[dom]
            keys = sorted(kd.keys())
            taken = 0
            while taken < q:
                progressed = False
                for k in keys:
                    if kd[k]:
                        selected.append(kd[k].pop(0))
                        taken += 1
                        progressed = True
                        if taken >= q:
                            break
                if not progressed:
                    break
        tasks = selected
    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done_ids.add(json.loads(l)["id"])
    remaining = [t for t in tasks if t["id"] not in done_ids]
    print(f"Tasks total={len(tasks)}, already_done={len(done_ids)}, remaining={len(remaining)}", flush=True)

    t0 = time.monotonic()
    ok = 0
    err = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, task in enumerate(remaining, 1):
            is_agent = task["domain"] == "agent"
            max_t = args.agent_max_tokens if is_agent else (args.thinking_max_tokens if task.get("thinking", True) else args.max_tokens)
            seed = 20261205 + idx
            try:
                resp = call_teacher(args.base_url, key, args.model, task, max_t, seed, args.timeout, args.thinking_budget)
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tcs = msg.get("tool_calls") or []
                if is_agent and not tcs:
                    continue
                if not is_agent and not (content.strip() or reasoning.strip()):
                    continue
                asst_msg: dict = {"role": "assistant"}
                if reasoning:
                    asst_msg["reasoning_content"] = reasoning
                if content:
                    asst_msg["content"] = content
                if tcs:
                    asst_msg["tool_calls"] = tcs
                rec = dict(task)
                rec["messages"] = task["messages"] + [asst_msg]
                rec["seed"] = seed
                rec["finish_reason"] = choice.get("finish_reason")
                rec["usage"] = resp.get("usage")
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                os.fsync(fout.fileno())
                ok += 1
                if idx % 20 == 0 or idx == len(remaining):
                    print(f"[{idx}/{len(remaining)}] ok={ok} err={err} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            except Exception as exc:
                err += 1
                print(f"[{idx}/{len(remaining)}] ERROR {task['id']}: {exc}", flush=True)


if __name__ == "__main__":
    main()
