import os
import hashlib
import json
import random
from pathlib import Path

RES = Path(os.path.expanduser("~/eval/r4_pipeline"))
man = json.load(open(RES / "eval_frozen/eval_manifest.json"))
banned = set(man["banned_question_ids"])

rows = [json.loads(l) for l in open(os.path.expanduser("~/eval/SPEED-Bench/prepared/throughput_100k.jsonl")) if l.strip()]
rows = [r for r in rows if r["question_id"] not in banned]
rows = [r for r in rows if sum(len(m["content"]) for m in r["messages"]) <= 400000]
print(f"pool size after filters: {len(rows)}")

rng = random.Random(20261206)
rng.shuffle(rows)

picked, seen = [], set()
for r in rows:
    sig = hashlib.sha256(json.dumps(r.get("messages"), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if sig in seen:
        continue
    seen.add(sig)
    picked.append(r)
    if len(picked) == 6:
        break
assert len(picked) == 6

out = [{"id": f"throughput_100k_{r['question_id']}", "domain": "throughput_100k",
        "question_id": r["question_id"], "category": r["category"], "messages": r["messages"]}
       for r in picked]
path = RES / "eval_frozen/longctx_dev_100k.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
for r in out:
    chars = sum(len(m["content"]) for m in r["messages"])
    print(f"{r['id']}  cat={r['category']:20s} chars={chars}  est_tokens~{chars//4}")
print("wrote", path)