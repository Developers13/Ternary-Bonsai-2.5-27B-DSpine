#!/usr/bin/env python3
"""Draft-token sweep with the *production* sampling parameters.

Prompts are the ACCEPT_PROMPTS from refbench.py (same protocol as the
2026-11-13 MTP vs DFlash2 table) but the request body uses the live production
sampling: temp 1.0 / top_p .95 / top_k 20 / min_p 0.0 / presence 0.
Thinking is OFF for prose/code/ru/list and ON only for the reasoning prompt
(chat_template_kwargs.enable_thinking, server budget 8192).  max_tokens 1024
leaves room for the reasoning trace to be measured.
"""
import argparse, json, os, sys, time, urllib.error, urllib.request, uuid

PROMPTS = [
    ("prose", "Write a detailed, well-structured essay of about 600 words on the history of the printing press "
              "and its effect on European science."),
    ("code", "Write a complete, well-commented Python module implementing a thread-safe LRU cache with TTL expiry, "
             "including unit tests using unittest."),
    ("reason", "A train leaves city A at 09:00 at 80 km/h; another leaves city B, 440 km away, at 10:00 at 100 "
               "km/h towards A. Work out step by step when and where they meet, then verify the answer."),
    ("ru", "Подробно, в 500 слов, объясни, как работает спекулятивное декодирование в больших языковых моделях "
           "и почему оно ускоряет генерацию."),
    ("list", "List 40 distinct everyday kitchen items, one per line, each with a one-sentence description."),
]


def post(url, body, timeout):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def one(url, model, prompt, max_tokens, timeout, thinking):
    body = {
        "model": model,
        # nonce defeats any cross-request prefix reuse, same as refbench
        "messages": [{"role": "user", "content": "[%s] %s" % (uuid.uuid4().hex[:8], prompt)}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    t0 = time.time()
    try:
        d = post(url, body, timeout)
    except Exception as exc:
        return {"error": "%s: %s" % (type(exc).__name__, exc), "wall_s": round(time.time() - t0, 2)}
    wall = time.time() - t0
    choice = (d.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = d.get("usage") or {}
    tim = d.get("timings") or {}
    produced = usage.get("completion_tokens") or 0
    drafted = tim.get("draft_n") or 0
    accepted = tim.get("draft_n_accepted") or 0
    decode_ms = tim.get("predicted_ms") or 0.0
    return {
        "wall_s": round(wall, 2),
        "finish": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": produced,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "content_chars": len(msg.get("content") or ""),
        "prefill_tps": round(usage.get("prompt_tokens", 0) / (tim.get("prompt_ms", 0) / 1000), 1)
                       if tim.get("prompt_ms") else None,
        "decode_tps": round((produced - 1) / (decode_ms / 1000), 2) if decode_ms > 0 and produced > 1 else None,
        "drafted": drafted,
        "accepted": accepted,
        "acceptance": round(accepted / drafted, 4) if drafted else None,
        "tokens_per_round": round(produced / (produced - accepted), 3) if produced > accepted else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "accept.jsonl")
    for name, prompt in PROMPTS:
        thinking = (name == "reason")
        row = one(args.base_url.rstrip("/") + "/v1/chat/completions",
                  args.model, prompt, args.max_tokens, args.timeout, thinking)
        row.update(kind=name, draft=int(args.draft), thinking=thinking)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
