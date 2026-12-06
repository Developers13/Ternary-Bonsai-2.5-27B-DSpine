#!/usr/bin/env python3
"""Source and strictly decontaminate new R4 prompts for Code, Reasoning/Math, and SWE Agent."""
from __future__ import annotations
import os

import collections
import glob
import gzip
import hashlib
import json
import pathlib
import random
import pyarrow.parquet as pq

SEED = 20261205
OUT_DIR = pathlib.Path(os.path.expanduser('~/eval/r4_pipeline'))
EVAL_MANIFEST = OUT_DIR / 'eval_frozen/eval_manifest.json'
OPB_PARQUET = pathlib.Path(os.path.expanduser('~/eval/open_perfectblend_shard0/data/train-00000-of-00006.parquet'))
OCI_PARQUET = OUT_DIR / 'sources_train/opencodeinstruct_0.parquet'
OT3_CODE_PARQUET = OUT_DIR / 'sources_train/openthoughts3_0.parquet'
OT3_EXTRA_PARQUET = OUT_DIR / 'sources_train/openthoughts3_115.parquet'

BENCH_SNIPPETS = (
    'history of the printing press',
    'thread-safe lru cache with ttl expiry',
    'train leaves city a at 09:00',
    'как работает спекулятивное декодирование',
    'everyday kitchen items',
    'full benchmark data should be fetched',
)


def norm_sig(t: str) -> str:
    return ' '.join((t or '').strip().lower().split())[:180]


def first_user_sig(msgs) -> str:
    for m in msgs or []:
        if m.get('role') == 'user' and (m.get('content') or '').strip():
            return norm_sig(m['content'])
    return ''


def normalize_tools(tools):
    out = []
    for t in tools or []:
        if isinstance(t, str):
            t = json.loads(t)
        if 'type' in t and 'function' in t:
            out.append(t)
        else:
            out.append({
                'type': 'function',
                'function': {
                    'name': t['name'],
                    'description': t.get('description', ''),
                    'parameters': t.get('input_schema', t.get('parameters', {})),
                },
            })
    return out


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    rng = random.Random(SEED)
    ev = json.loads(EVAL_MANIFEST.read_text(encoding='utf-8'))
    banned_sigs = set(ev['banned_user_sigs'])
    banned_repos = set(ev['banned_repos'])
    banned_iids = set(ev['banned_instance_ids'])

    # Also skip anything already on-policy generated in R3 so we don't duplicate R3 data
    seen_sigs = set(banned_sigs)
    for p_str in [
        os.path.expanduser('~/dspine_r3_stage/data/train_mix_r3.jsonl.gz'),
        os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/swe600.jsonl'),
        os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_r3_pb.jsonl'),
        os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_r3_swe.jsonl'),
        os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_train.jsonl'),
        os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_perfectblend.jsonl'),
    ]:
        p = pathlib.Path(p_str)
        if not p.exists():
            continue
        opener = gzip.open if p.suffix == '.gz' else open
        with opener(p, 'rt', encoding='utf-8') as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                s = first_user_sig(r.get('messages'))
                if s:
                    seen_sigs.add(s)

    def admit_prompt(text: str) -> str | None:
        low = (text or '').strip().lower()
        if not low or any(b in low for b in BENCH_SNIPPETS):
            return None
        sig = norm_sig(text)
        if not sig or sig in seen_sigs:
            return None
        return sig

    tasks: list[dict] = []
    counts = collections.Counter()

    # 1. OpenCodeInstruct (600 tasks: up to 250 algorithmic + 350 generic, average_test_score >= 0.8)
    oci = pq.read_table(OCI_PARQUET, columns=['id', 'input', 'domain', 'average_test_score']).to_pylist()
    oci_algo, oci_gen = [], []
    for r in oci:
        score = r.get('average_test_score')
        inp = (r.get('input') or '').strip()
        if score is None or float(score) < 0.8 or not (120 <= len(inp) <= 4500):
            continue
        if r.get('domain') == 'algorithmic':
            oci_algo.append(r)
        else:
            oci_gen.append(r)
    rng.shuffle(oci_algo)
    rng.shuffle(oci_gen)
    for sub_name, pool, quota in [('algo', oci_algo, 250), ('generic', oci_gen, 350)]:
        picked = 0
        for r in pool:
            inp = r['input'].strip()
            sig = admit_prompt(inp)
            if not sig:
                continue
            seen_sigs.add(sig)
            thinking = (picked % 2) == 0
            tasks.append({
                'id': f"r4_oci_{sub_name}_{r['id'][:12]}",
                'domain': 'code',
                'kind': 'r4_code_oci',
                'prompt_family': f"oci:{r['id']}",
                'thinking': thinking,
                'supervise_last_assistant_only': True,
                'messages': [{'role': 'user', 'content': inp}],
            })
            picked += 1
            counts['r4_code_oci'] += 1
            if picked >= quota:
                break

    # 2. OpenThoughts3 shard 0 (200 hard code reasoning tasks, thinking=True) + shard 115 (if present)
    ot3_0 = pq.read_table(OT3_CODE_PARQUET, columns=['domain', 'source', 'conversations']).to_pylist()
    rng.shuffle(ot3_0)
    ot3_picked = 0
    for idx, r in enumerate(ot3_0):
        convs = r.get('conversations') or []
        u0 = next((c['value'].strip() for c in convs if (c.get('from') or '').lower() in ('human', 'user') and (c.get('value') or '').strip()), '')
        if not (120 <= len(u0) <= 4500):
            continue
        sig = admit_prompt(u0)
        if not sig:
            continue
        seen_sigs.add(sig)
        dom = 'code' if r.get('domain') == 'code' else 'reasoning'
        kind = 'r4_code_ot3' if dom == 'code' else 'r4_reason_ot3'
        tasks.append({
            'id': f'r4_ot3_0_{idx}',
            'domain': dom,
            'kind': kind,
            'prompt_family': f"ot3:{r.get('source','')}:{idx}",
            'thinking': True,
            'supervise_last_assistant_only': True,
            'messages': [{'role': 'user', 'content': u0}],
        })
        counts[kind] += 1
        ot3_picked += 1
        if ot3_picked >= 200:
            break

    if OT3_EXTRA_PARQUET.exists():
        ot3_ex = pq.read_table(OT3_EXTRA_PARQUET, columns=['domain', 'source', 'conversations']).to_pylist()
        rng.shuffle(ot3_ex)
        ex_picked = 0
        for idx, r in enumerate(ot3_ex):
            convs = r.get('conversations') or []
            u0 = next((c['value'].strip() for c in convs if (c.get('from') or '').lower() in ('human', 'user') and (c.get('value') or '').strip()), '')
            if not (80 <= len(u0) <= 4500):
                continue
            sig = admit_prompt(u0)
            if not sig:
                continue
            seen_sigs.add(sig)
            d_raw = r.get('domain') or 'math'
            dom = 'math' if d_raw == 'math' else ('code' if d_raw == 'code' else 'reasoning')
            kind = f'r4_{dom}_ot3'
            tasks.append({
                'id': f'r4_ot3_115_{idx}',
                'domain': dom,
                'kind': kind,
                'prompt_family': f"ot3_115:{r.get('source','')}:{idx}",
                'thinking': True,
                'supervise_last_assistant_only': True,
                'messages': [{'role': 'user', 'content': u0}],
            })
            counts[kind] += 1
            ex_picked += 1
            if ex_picked >= 250:
                break

    # 3. Open-PerfectBlend shard0: evol-codealpaca (400), orca-math (250), MetaMathQA (150), UltraInteract (200)
    opb_targets = {
        'theblackcat102/evol-codealpaca-v1': ('code', 'r4_code_evol', 400),
        'HuggingFaceH4/orca-math-word-problems-200k': ('math', 'r4_math_orca', 250),
        'meta-math/MetaMathQA': ('math', 'r4_math_metamath', 150),
        'openbmb/UltraInteract_sft': ('reasoning', 'r4_reason_ui', 200),
    }
    opb_buckets = collections.defaultdict(list)
    opb_tbl = pq.read_table(OPB_PARQUET, columns=['conversations', 'source']).to_pylist()
    for row in opb_tbl:
        src = row.get('source')
        if src not in opb_targets:
            continue
        convs = row.get('conversations') or []
        msgs = []
        for turn in convs:
            frm = (turn.get('from') or '').lower()
            val = (turn.get('value') or '').strip()
            if not val:
                continue
            if frm == 'system':
                msgs.append({'role': 'system', 'content': val})
            elif frm in ('human', 'user'):
                msgs.append({'role': 'user', 'content': val})
            elif frm in ('gpt', 'assistant'):
                msgs.append({'role': 'assistant', 'content': val})
        user_idxs = [i for i, m in enumerate(msgs) if m['role'] == 'user']
        if not user_idxs:
            continue
        u0 = msgs[user_idxs[0]]['content']
        # Pick multi-turn prefix [900..8000 chars] when available, else turn-0 if substantive
        pref = None
        for uidx in reversed(user_idxs):
            cand = msgs[: uidx + 1]
            tot = sum(len(m['content']) for m in cand)
            if 900 <= tot <= 8000:
                pref = cand
                break
        if pref is None:
            p0 = msgs[: user_idxs[0] + 1]
            min_len = 80 if 'math' in src.lower() else 160
            if len(u0) >= min_len and sum(len(m['content']) for m in p0) <= 8000:
                pref = p0
        if pref is not None:
            opb_buckets[src].append((u0, pref))

    for src, (dom, kind, quota) in opb_targets.items():
        pool = opb_buckets[src]
        rng.shuffle(pool)
        picked = 0
        for idx, (u0, pref) in enumerate(pool):
            sig = admit_prompt(u0)
            if not sig:
                continue
            seen_sigs.add(sig)
            if dom == 'code':
                thinking = (picked % 2) == 0
            elif dom == 'math':
                thinking = (picked % 5) < 4  # 80% thinking
            else:
                thinking = True
            tasks.append({
                'id': f'{kind}_{picked}',
                'domain': dom,
                'kind': kind,
                'prompt_family': f'{src}:{hashlib.md5(sig.encode()).hexdigest()[:10]}',
                'thinking': thinking,
                'supervise_last_assistant_only': True,
                'messages': pref,
            })
            counts[kind] += 1
            picked += 1
            if picked >= quota:
                break

    # 4. SWE Agent (400 fresh multi-turn prefixes from disjoint repos)
    repo_cands = collections.defaultdict(list)
    seen_iid = set(banned_iids)
    for p in sorted(glob.glob(os.path.expanduser('~/eval/swe-traces/raw*/**/*.parquet'), recursive=True) + glob.glob(os.path.expanduser('~/eval/swe-traces/raw*/*.parquet'))):
        t = pq.read_table(p, columns=['instance_id', 'repo', 'messages', 'tools', 'resolved'])
        for row in t.to_pylist():
            iid = row.get('instance_id')
            repo = row.get('repo') or iid
            if not iid or iid in seen_iid or repo in banned_repos:
                continue
            seen_iid.add(iid)
            msgs = row.get('messages') or []
            tools = normalize_tools(row.get('tools'))
            if not tools or len(msgs) < 4:
                continue
            u0 = next((m.get('content', '') for m in msgs if m.get('role') == 'user'), '')
            sig = admit_prompt(u0)
            if not sig:
                continue
            asst_idxs = [i for i, m in enumerate(msgs) if m.get('role') == 'assistant' and m.get('tool_calls')]
            if not asst_idxs:
                continue
            chosen_pref = None
            for cidx in asst_idxs[:8]:
                pref = msgs[:cidx]
                clean_pref = []
                for m in pref:
                    cm = {'role': m['role'], 'content': m.get('content') or ''}
                    if m.get('tool_calls'):
                        cm['tool_calls'] = m['tool_calls']
                    if m.get('tool_call_id'):
                        cm['tool_call_id'] = m['tool_call_id']
                    if m.get('name'):
                        cm['name'] = m['name']
                    clean_pref.append(cm)
                tot_len = sum(len(json.dumps(x, ensure_ascii=False)) for x in clean_pref)
                if 1500 <= tot_len <= 10500:
                    chosen_pref = clean_pref
                    break
            if chosen_pref is None:
                continue
            repo_cands[repo].append((iid, repo, tools, chosen_pref, sig))

    repos_list = sorted(repo_cands.keys())
    rng.shuffle(repos_list)
    swe_picked = 0
    # Round-robin across repos for max repo diversity
    while swe_picked < 400:
        progressed = False
        for repo in repos_list:
            if not repo_cands[repo]:
                continue
            iid, rname, tools, pref, sig = repo_cands[repo].pop(0)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            tasks.append({
                'id': f'r4_swe_onp_{iid}',
                'domain': 'agent',
                'kind': 'r4_swe_onpolicy',
                'group_id': iid,
                'instance_id': iid,
                'repo': rname,
                'prompt_family': f'repo:{rname}',
                'thinking': True,
                'supervise_last_assistant_only': True,
                'tools': tools,
                'messages': pref,
            })
            counts['r4_swe_onpolicy'] += 1
            swe_picked += 1
            progressed = True
            if swe_picked >= 400:
                break
        if not progressed:
            break

    rng.shuffle(tasks)
    out_path = OUT_DIR / 'r4_prompt_pool.jsonl'
    with out_path.open('w', encoding='utf-8') as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')

    # Verify zero overlap with eval_manifest
    eval_leaks = 0
    for t in tasks:
        if t.get('repo') in banned_repos or t.get('instance_id') in banned_iids:
            eval_leaks += 1
        if first_user_sig(t['messages']) in banned_sigs:
            eval_leaks += 1
    assert eval_leaks == 0, f'Leakage detected: {eval_leaks}'

    manifest = {
        'seed': SEED,
        'total_tasks': len(tasks),
        'by_domain': dict(collections.Counter(t['domain'] for t in tasks)),
        'by_kind': dict(sorted(counts.items())),
        'thinking_counts': dict(collections.Counter(t['thinking'] for t in tasks)),
        'eval_leaks': eval_leaks,
        'sha256': sha256_file(out_path),
    }
    (OUT_DIR / 'r4_prompt_pool_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('R4 PROMPT POOL:', json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
