import hashlib, json, os
from transformers import AutoTokenizer

TOK_PATH = os.path.expanduser("~/Documents/devin-workspace/models/ternary_teacher_packed")
POOL_PATH = os.path.expanduser("~/eval/r5_longctx_diag/candidates_pool.jsonl")
OUT_PATH = os.path.expanduser("~/eval/r5_longctx_diag/controlled_diag_90.jsonl")
BUCKETS = [("4k", 4096), ("8k", 8192), ("16k", 16384), ("32k", 32768), ("64k", 65536), ("96k", 96000)]

# run_diag prepends "[8hex] " (~4-5 tokens) to first user message; subtract 4 during build so server matches target tightly
TAG_RESERVE = 4

CODE_IDS = [
    "3d791f9d4b415763a66bdd121130ff63",
    "43916df96ea75599a09f6f94de06effa",
    "29044a8d5d9851de8f4b067ca33ae65e",
    "c0883a83e1ad5b8eb93fc895f276810d",
    "67434f751ae2504cbd74eb1e1f4d69b0",
]
AGENT_IDS = [
    "pypa_pyproject-metadata_pr183",
    "frictionlessdata_goodtables_pr470",
    "openedx_edx-django-utils_pr397",
    "sissaschool_xmlschema_pr288",
    "geopandas_geopandas_pr2786",
]
LONG_IDS = [
    "66ec17e4821e116aacb1a6a7",
    "66f40e44821e116aacb30b45",
    "66f3c5f2821e116aacb2eccf",
    "66ebcc335a08c7b9b35df8b6",
    "66f3e604821e116aacb2fadf",
]

tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)

def count_rendered(msgs, tools=None, thinking=True):
    m2 = []
    for m in msgs:
        d = dict(m)
        if d.get("tool_calls"):
            tcs = []
            for tc in d["tool_calls"]:
                tc2 = dict(tc)
                fn = dict(tc2.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:
                        pass
                tc2["function"] = fn
                tcs.append(tc2)
            d["tool_calls"] = tcs
        m2.append(d)
    kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
    if tools:
        kw["tools"] = tools
    s = tok.apply_chat_template(m2, **kw)
    return len(tok.encode(s, add_special_tokens=False))

def clean_agent_msgs(raw_msgs):
    out = []
    pending_ids = []
    for m in raw_msgs:
        role = m.get("role")
        d = {"role": role, "content": m.get("content") or ""}
        if role == "assistant":
            if m.get("reasoning_content"):
                d["reasoning_content"] = m["reasoning_content"]
            tcs = m.get("tool_calls") or []
            if tcs:
                d["tool_calls"] = tcs
                pending_ids = [tc.get("id") or f"call_{i}" for i, tc in enumerate(tcs)]
            else:
                pending_ids = []
        elif role == "tool":
            tid = pending_ids.pop(0) if pending_ids else "call_0"
            d["tool_call_id"] = tid
        out.append(d)
    return out

def split_agent_groups(msgs):
    groups = []
    i = 2
    while i < len(msgs):
        assert msgs[i]["role"] == "assistant", f"Unexpected role at {i}: {msgs[i]['role']}"
        j = i + 1
        while j < len(msgs) and msgs[j]["role"] == "tool":
            j += 1
        groups.append(msgs[i:j])
        i = j
    return msgs[:2], groups

def fit_text_suffix_bucket(make_msgs, mid_ids, target_tok, tools=None, thinking=True):
    goal = target_tok - TAG_RESERVE
    base_tok = count_rendered(make_msgs(""), tools=tools, thinking=thinking)
    budget = max(1, min(len(mid_ids), goal - base_tok))
    for _ in range(5):
        mid_str = tok.decode(mid_ids[-budget:], skip_special_tokens=False)
        cur = count_rendered(make_msgs(mid_str), tools=tools, thinking=thinking)
        diff = goal - cur
        if abs(diff) <= 2:
            return make_msgs(mid_str), cur + TAG_RESERVE
        budget = max(1, min(len(mid_ids), budget + diff))
    mid_str = tok.decode(mid_ids[-budget:], skip_special_tokens=False)
    cur = count_rendered(make_msgs(mid_str), tools=tools, thinking=thinking)
    return make_msgs(mid_str), cur + TAG_RESERVE

def fit_agent_bucket(head, groups, tools, target_tok):
    goal = target_tok - TAG_RESERVE
    cur_groups = [groups[-1]]
    idx = len(groups) - 2
    while idx >= 0:
        cand = [m for g in ([groups[idx]] + cur_groups) for m in g]
        n = count_rendered(head + cand, tools=tools, thinking=True)
        if n <= goal:
            cur_groups.insert(0, groups[idx])
            idx -= 1
        else:
            break

    cur_msgs = head + [m for g in cur_groups for m in g]
    cur_tok = count_rendered(cur_msgs, tools=tools, thinking=True)
    rem = goal - cur_tok
    if idx >= 0 and rem > 60:
        g = [dict(m) for m in groups[idx]]
        stubs = [dict(m) for m in g]
        for k in range(1, len(stubs)):
            stubs[k]["content"] = "[...earlier tool output truncated...]"
        stub_msgs = head + stubs + [m for gr in cur_groups for m in gr]
        stub_tok = count_rendered(stub_msgs, tools=tools, thinking=True)
        if stub_tok <= goal:
            tool_indices = [k for k in range(1, len(g))]
            if tool_indices:
                longest_k = max(tool_indices, key=lambda k: len(g[k].get("content") or ""))
                orig_txt = g[longest_k].get("content") or ""
                orig_ids = tok.encode(orig_txt, add_special_tokens=False)
                for k in tool_indices:
                    if k != longest_k:
                        g[k]["content"] = "[...truncated...]"
                budget = max(16, min(len(orig_ids), goal - stub_tok))
                prefix_note = "[...earlier output truncated...]\n"
                for _ in range(5):
                    g[longest_k]["content"] = prefix_note + tok.decode(orig_ids[-budget:], skip_special_tokens=False)
                    n = count_rendered(head + g + [m for gr in cur_groups for m in gr], tools=tools, thinking=True)
                    diff = goal - n
                    if abs(diff) <= 3:
                        cur_msgs = head + g + [m for gr in cur_groups for m in gr]
                        cur_tok = n
                        break
                    budget = max(1, min(len(orig_ids), budget + diff))
                else:
                    g[longest_k]["content"] = prefix_note + tok.decode(orig_ids[-budget:], skip_special_tokens=False)
                    n = count_rendered(head + g + [m for gr in cur_groups for m in gr], tools=tools, thinking=True)
                    if n <= goal + 16:
                        cur_msgs = head + g + [m for gr in cur_groups for m in gr]
                        cur_tok = n
    return cur_msgs, cur_tok + TAG_RESERVE

pool = [json.loads(l) for l in open(POOL_PATH, encoding="utf-8")]
by_key = {(r["domain"], r["src_id"]): r for r in pool}

out_items = []
summary = []

# 1. CODE
for i, cid in enumerate(CODE_IDS, 1):
    r = by_key[("code", cid)]
    txt = r["row"]["messages"][0]["content"]
    fn0 = txt.find("FILE NAME:")
    comp_idx = txt.rfind("COMPLETION FILE NAME:")
    header = txt[:fn0]
    middle = txt[fn0:comp_idx]
    tail = txt[comp_idx:]
    tail_sha = hashlib.sha256(tail.encode("utf-8")).hexdigest()[:16]
    mid_ids = tok.encode(middle, add_special_tokens=False)
    base_id = f"code_{i:02d}"
    toks = {}
    for bname, ttok in BUCKETS:
        msgs, est = fit_text_suffix_bucket(
            lambda m: [{"role": "user", "content": header + m + tail}],
            mid_ids, ttok, thinking=False
        )
        toks[bname] = est
        out_items.append({
            "id": f"{base_id}__{bname}",
            "base_id": base_id,
            "src_id": cid,
            "domain": "code",
            "bucket": bname,
            "target_tokens": ttok,
            "est_prompt_tokens": est,
            "tail_sha256": tail_sha,
            "thinking": False,
            "messages": msgs,
        })
    summary.append((base_id, cid, tail_sha, toks))

# 2. AGENT
for i, aid in enumerate(AGENT_IDS, 1):
    r = by_key[("agent", aid)]
    msgs_clean = clean_agent_msgs(r["messages"][:r["target_idx"]])
    tools = r["tools"]
    head, groups = split_agent_groups(msgs_clean)
    inv_blob = json.dumps({"head": head, "last_group": groups[-1]}, sort_keys=True, ensure_ascii=False)
    tail_sha = hashlib.sha256(inv_blob.encode("utf-8")).hexdigest()[:16]
    base_id = f"agent_{i:02d}"
    toks = {}
    for bname, ttok in BUCKETS:
        msgs, est = fit_agent_bucket(head, groups, tools, ttok)
        assert msgs[:2] == head and msgs[-len(groups[-1]):] == groups[-1], f"Tail mismatch on {base_id} {bname}"
        toks[bname] = est
        out_items.append({
            "id": f"{base_id}__{bname}",
            "base_id": base_id,
            "src_id": aid,
            "domain": "agent",
            "bucket": bname,
            "target_tokens": ttok,
            "est_prompt_tokens": est,
            "tail_sha256": tail_sha,
            "thinking": True,
            "tools": tools,
            "messages": msgs,
        })
    summary.append((base_id, aid, tail_sha, toks))

# 3. LONG REASONING
for i, lid in enumerate(LONG_IDS, 1):
    r = by_key[("long_reasoning", lid)]
    it = r["item"]
    header = "Read the following context carefully and answer the multiple-choice question at the end.\n\nContext:\n"
    tail = (
        f"\n\nQuestion:\n{it['question']}\n\nOptions:\n"
        f"A. {it['choice_A']}\nB. {it['choice_B']}\nC. {it['choice_C']}\nD. {it['choice_D']}\n\n"
        "Think step by step and give the final choice (A, B, C, or D)."
    )
    tail_sha = hashlib.sha256(tail.encode("utf-8")).hexdigest()[:16]
    ctx_ids = tok.encode(it["context"], add_special_tokens=False)
    base_id = f"long_{i:02d}"
    toks = {}
    for bname, ttok in BUCKETS:
        msgs, est = fit_text_suffix_bucket(
            lambda m: [{"role": "user", "content": header + m + tail}],
            ctx_ids, ttok, thinking=True
        )
        toks[bname] = est
        out_items.append({
            "id": f"{base_id}__{bname}",
            "base_id": base_id,
            "src_id": lid,
            "domain": "long_reasoning",
            "lb_domain": f"{r['lb_domain']}/{r['lb_sub_domain']}",
            "bucket": bname,
            "target_tokens": ttok,
            "est_prompt_tokens": est,
            "tail_sha256": tail_sha,
            "thinking": True,
            "messages": msgs,
        })
    summary.append((base_id, lid, tail_sha, toks))

by_id = {x["id"]: x for x in out_items}
ordered = []
bucket_names = [b for b, _ in BUCKETS]
base_ids = [s[0] for s in summary]
for r_idx in range(6):
    for b_idx, bid in enumerate(base_ids):
        bname = bucket_names[(r_idx + b_idx) % 6]
        ordered.append(by_id[f"{bid}__{bname}"])

assert len(ordered) == 90
with open(OUT_PATH, "w", encoding="utf-8") as f:
    for x in ordered:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

for base_id, src_id, tsha, toks in summary:
    print(f"{base_id:8s} tail={tsha} src={src_id[:28]:28s} toks={toks}")
print(f"WROTE {len(ordered)} items to {OUT_PATH}")
