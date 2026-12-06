import os
import json, time, urllib.request, uuid

BASE = "http://127.0.0.1:5802"
PROMPTS = [
    ("prose", "Write a detailed, well-structured essay of about 600 words on the history of the printing press and its effect on European science."),
    ("code", "Write a complete, well-commented Python module implementing a thread-safe LRU cache with TTL expiry, including unit tests using unittest."),
    ("reason", "A train leaves city A at 09:00 at 80 km/h; another leaves city B, 440 km away, at 10:00 at 100 km/h towards A. Work out step by step when and where they meet, then verify the answer."),
    ("ru", "Подробно, в 500 слов, объясни, как работает спекулятивное декодирование в больших языковых моделях и почему оно ускоряет генерацию."),
    ("list", "List 40 distinct everyday kitchen items, one per line, each with a one-sentence description."),
]

def normalize_tools(tools):
    out = []
    for t in tools or []:
        if "type" in t and "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", t.get("parameters", {}))}})
    return out

def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())

def run_set(name, items):
    rows = []
    for it in items:
        d = post(it["body"])
        u = d.get("usage") or {}
        tim = d.get("timings") or {}
        prod = u.get("completion_tokens") or 0
        dr = tim.get("draft_n") or 0
        ac = tim.get("draft_n_accepted") or 0
        pms = tim.get("predicted_ms") or 0.0
        rnd = max(prod - ac, 1)
        rec = {
            "id": it["id"],
            "completion_tokens": prod,
            "drafted": dr,
            "accepted": ac,
            "rounds": rnd,
            "decode_tps": round((prod - 1) / (pms / 1000.0), 2) if pms > 0 and prod > 1 else None,
            "acc": round(ac / dr, 4) if dr else None,
            "tau": round(prod / rnd, 3) if prod > ac else None,
            "ms_per_rnd": round(pms / rnd, 2) if pms > 0 else None,
        }
        rows.append(rec)
        print(f"  {name} {rec['id']:<22} tps={rec['decode_tps']} tau={rec['tau']} acc={rec['acc']} ms/r={rec['ms_per_rnd']}", flush=True)
    # Aggregate both request-mean and micro-weighted
    mean_tps = sum(r["decode_tps"] for r in rows) / len(rows)
    mean_tau = sum(r["tau"] for r in rows) / len(rows)
    mean_acc = sum(r["acc"] for r in rows) / len(rows)
    mean_msr = sum(r["ms_per_rnd"] for r in rows) / len(rows)
    tot_p = sum(r["completion_tokens"] for r in rows)
    tot_a = sum(r["accepted"] for r in rows)
    tot_d = sum(r["drafted"] for r in rows)
    tot_r = sum(r["rounds"] for r in rows)
    print(f"SUMMARY {name}: mean_tps={mean_tps:.2f} mean_tau={mean_tau:.3f} mean_acc={mean_acc:.4f} mean_ms_r={mean_msr:.2f} | micro_tau={tot_p/tot_r:.3f} micro_acc={tot_a/tot_d:.4f}")
    return rows

gen_items = [{
    "id": k,
    "body": {
        "model": "bonsai-27b",
        "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex[:8]}] {p}"}],
        "max_tokens": 1024, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": (k == "reason")},
    }
} for k, p in PROMPTS]

swe_raw = json.load(open(os.path.expanduser("~/eval/swe-traces/eval_tool_probes_unseen.json")))
swe_items = []
for p in swe_raw:
    msgs = [dict(m) for m in p["messages"]]
    for m in msgs:
        if m.get("role") == "user":
            m["content"] = f"[{uuid.uuid4().hex[:8]}] " + (m.get("content") or "")
            break
    swe_items.append({
        "id": p["id"],
        "body": {
            "model": "bonsai-27b", "messages": msgs, "tools": normalize_tools(p.get("tools")),
            "max_tokens": 512, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }
    })

r_gen = run_set("T0_general5", gen_items)
r_swe = run_set("T0_unseen_swe6", swe_items)
json.dump({"general5": r_gen, "unseen_swe6": r_swe}, open(os.path.expanduser("~/eval/5l_lsq_2026-12-04/gdn32_missing_eval/t0_results.json"), "w"), indent=2)
