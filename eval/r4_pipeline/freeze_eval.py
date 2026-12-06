#!/usr/bin/env python3
"""Freeze independent R4 Dev Eval, Blind Eval, and Long-Context Eval suites with zero R3 overlap."""
import os
import collections, glob, gzip, hashlib, json, pathlib, random
import pyarrow.parquet as pq

SEED = 20261205
OUT_DIR = pathlib.Path(os.path.expanduser('~/eval/r4_pipeline/eval_frozen'))
SRC_DIR = pathlib.Path(os.path.expanduser('~/eval/r4_pipeline/sources_eval'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()

def norm_sig(text: str) -> str:
    return ' '.join((text or '').strip().lower().split())[:180]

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

# 1. Collect all existing R3 training & sentinel signatures so eval never overlaps R3 train
r3_train_sigs = set()
for p_str in [
    os.path.expanduser('~/dspine_r3_stage/data/train_mix_r3.jsonl.gz'),
    os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/swe600.jsonl'),
    os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_r3_swe.jsonl'),
    os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_r3_pb.jsonl'),
    os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_train.jsonl'),
    os.path.expanduser('~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/onpolicy_perfectblend.jsonl'),
]:
    p = pathlib.Path(p_str)
    if not p.exists():
        continue
    opener = gzip.open if p.suffix == '.gz' else open
    with opener(p, 'rt', encoding='utf-8') as f:
        for l in f:
            if not l.strip(): continue
            r = json.loads(l)
            s = first_user_sig(r.get('messages'))
            if s:
                r3_train_sigs.add(s)

unseen_sentinel = json.loads(pathlib.Path(os.path.expanduser('~/eval/swe-traces/eval_tool_probes_unseen.json')).read_text())
sentinel_iids = {x.get('instance_id') for x in unseen_sentinel if x.get('instance_id')}
sentinel_sigs = {first_user_sig(x.get('messages')) for x in unseen_sentinel}

ceiling_sigs = set()
with open(os.path.expanduser('~/eval/ceiling/trajectories_20261204.jsonl'), encoding='utf-8') as f:
    for l in f:
        if l.strip():
            r = json.loads(l)
            s = first_user_sig(r.get('messages'))
            if s:
                ceiling_sigs.add(s)

rng = random.Random(SEED)
dev_rows, blind_rows = [], []
banned_qids = set()
banned_sigs = set(sentinel_sigs) | set(ceiling_sigs)
banned_repos = set()
banned_iids = set(sentinel_iids)
banned_conv_ids = set()

# 2. SPEED-Bench qualitative splits
sb_meta_by_qid = {r['question_id']: r for r in pq.read_table(os.path.expanduser('~/eval/SPEED-Bench/qualitative/test-00000-of-00001.parquet')).to_pylist()}
prep_by_qid = {}
with open(os.path.expanduser('~/eval/SPEED-Bench/prepared/qualitative.jsonl'), encoding='utf-8') as f:
    for l in f:
        if l.strip():
            d = json.loads(l)
            prep_by_qid[d['question_id']] = d

for qid, d in prep_by_qid.items():
    s = first_user_sig(d.get('messages'))
    if s:
        banned_sigs.add(s)
    banned_qids.add(qid)

sb_splits = {
    'coding': (35, 35),
    'math': (9, 9),
    'reasoning': (2, 2),
    'writing': (30, 30),
    'roleplay': (5, 5),
}
for cat, (n_dev, n_blind) in sb_splits.items():
    by_grp = collections.defaultdict(list)
    for qid, d in prep_by_qid.items():
        if d.get('category') != cat:
            continue
        sig = first_user_sig(d.get('messages'))
        if not sig or sig in r3_train_sigs:
            continue
        meta = sb_meta_by_qid.get(qid, {})
        grp = f"{meta.get('source','')}|{meta.get('src_id') or qid}"
        by_grp[grp].append((qid, d))
    grp_keys = sorted(by_grp.keys())
    rng.shuffle(grp_keys)
    dp, bp = [], []
    for gk in grp_keys:
        for qid, d in by_grp[gk]:
            rec = {
                'id': f'sb_{cat}_{qid}',
                'domain': 'code' if cat == 'coding' else cat,
                'source': 'SPEED-Bench',
                'question_id': qid,
                'prompt_family': gk,
                'thinking': cat in ('coding', 'math', 'reasoning'),
                'messages': d['messages'],
            }
            if len(dp) < n_dev:
                dp.append(rec)
            elif len(bp) < n_blind:
                bp.append(rec)
        if len(dp) >= n_dev and len(bp) >= n_blind:
            break
    assert len(dp) == n_dev and len(bp) == n_blind, f'{cat}: {len(dp)}/{len(bp)}'
    dev_rows.extend(dp)
    blind_rows.extend(bp)

# 3. Supplement math with MATH-500 (26 dev + 26 blind = 35 total each)
m500 = [json.loads(l) for l in (SRC_DIR / 'math500_test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
for r in m500:
    banned_sigs.add(norm_sig(r['problem']))
m500_clean = [r for r in m500 if norm_sig(r['problem']) not in r3_train_sigs]
rng.shuffle(m500_clean)
for split_target, chunk in [(dev_rows, m500_clean[:26]), (blind_rows, m500_clean[26:52])]:
    for r in chunk:
        split_target.append({
            'id': f"math500_{r['unique_id'].replace('/', '_')}",
            'domain': 'math',
            'source': 'HuggingFaceH4/MATH-500',
            'subject': r.get('subject'),
            'level': r.get('level'),
            'prompt_family': f"math500:{r['unique_id']}",
            'thinking': True,
            'messages': [{'role': 'user', 'content': r['problem']}],
        })

# 4. Supplement reasoning with LiveBench/reasoning (18 dev + 18 blind) + MMLU-Pro (15 dev + 15 blind) = 35 total each
lb = pq.read_table(SRC_DIR / 'livebench_reasoning_test.parquet').to_pylist()
for r in lb:
    if r.get('turns'):
        banned_sigs.add(norm_sig(r['turns'][0]))
lb_clean = [r for r in lb if r.get('turns') and norm_sig(r['turns'][0]) not in r3_train_sigs]
rng.shuffle(lb_clean)
for split_target, chunk in [(dev_rows, lb_clean[:18]), (blind_rows, lb_clean[18:36])]:
    for r in chunk:
        split_target.append({
            'id': f"livebench_reason_{r['question_id']}",
            'domain': 'reasoning',
            'source': 'livebench/reasoning',
            'task': r.get('task'),
            'prompt_family': f"livebench:{r['question_id']}",
            'thinking': True,
            'messages': [{'role': 'user', 'content': r['turns'][0]}],
        })

mp = pq.read_table(SRC_DIR / 'mmlu_pro_test.parquet').to_pylist()
mp_clean = []
letters = 'ABCDEFGHIJ'
for r in mp:
    if r.get('category') in ('math', 'physics', 'computer science', 'engineering', 'philosophy', 'economics'):
        qtxt = r['question'].strip()
        if norm_sig(qtxt) in r3_train_sigs:
            continue
        opts = '\n'.join(f"{letters[i]}. {opt}" for i, opt in enumerate(r['options']))
        prompt = f"{qtxt}\n\nOptions:\n{opts}\n\nReason step by step and conclude with the final answer letter."
        banned_sigs.add(norm_sig(qtxt))
        banned_sigs.add(norm_sig(prompt))
        mp_clean.append((r, prompt))
rng.shuffle(mp_clean)
for split_target, chunk in [(dev_rows, mp_clean[:15]), (blind_rows, mp_clean[15:30])]:
    for r, prompt in chunk:
        split_target.append({
            'id': f"mmlu_pro_{r['question_id']}",
            'domain': 'reasoning',
            'source': 'TIGER-Lab/MMLU-Pro',
            'category': r.get('category'),
            'prompt_family': f"mmlu_pro:{r.get('src','')}:{r['question_id']}",
            'thinking': True,
            'messages': [{'role': 'user', 'content': prompt}],
        })

# 5. Supplement roleplay guardrail using 20 held-out seeds from r4_train_prompt_seeds (10 dev + 10 blind -> 15 each),
#    keeping them strictly excluded from R4 training!
rp_seeds = []
used_in_opb = {json.loads(l)['id'] for l in open(os.path.expanduser('~/eval/r4_teacher_72dfdda7/opb_formal_prompts.jsonl'), encoding='utf-8') if l.strip()}
for l in open(os.path.expanduser('~/eval/r4_teacher_72dfdda7/r4_train_prompt_seeds.jsonl'), encoding='utf-8'):
    if not l.strip(): continue
    r = json.loads(l)
    if r.get('domain') == 'roleplay' and r['id'] not in used_in_opb:
        sig = first_user_sig(r['messages'])
        if sig and sig not in r3_train_sigs and sig not in banned_sigs:
            rp_seeds.append(r)
rng.shuffle(rp_seeds)
assert len(rp_seeds) >= 20, f'Only {len(rp_seeds)} unused roleplay seeds'
for split_target, chunk in [(dev_rows, rp_seeds[:10]), (blind_rows, rp_seeds[10:20])]:
    for r in chunk:
        sig = first_user_sig(r['messages'])
        banned_sigs.add(sig)
        banned_conv_ids.add(r.get('conversation_id', r['id']))
        split_target.append({
            'id': f"r4seed_{r['id']}",
            'domain': 'roleplay',
            'source': 'r4_roleplay_holdout',
            'prompt_family': r.get('prompt_family', r['id']),
            'thinking': False,
            'messages': r['messages'],
        })

# 6. Agent: 40 dev + 40 blind independent SWE repos
repo_pool = collections.defaultdict(list)
seen_iid = set()
for p in sorted(glob.glob(os.path.expanduser('~/eval/swe-traces/raw*/**/*.parquet'), recursive=True) + glob.glob(os.path.expanduser('~/eval/swe-traces/raw*/*.parquet'))):
    t = pq.read_table(p, columns=['instance_id', 'repo', 'messages', 'tools', 'resolved'])
    for row in t.to_pylist():
        iid = row['instance_id']
        if not iid or iid in seen_iid or iid in sentinel_iids:
            continue
        seen_iid.add(iid)
        msgs = row.get('messages') or []
        tools = normalize_tools(row.get('tools'))
        if not tools or len(msgs) < 4:
            continue
        sig = first_user_sig(msgs)
        if not sig or sig in r3_train_sigs or sig in banned_sigs:
            continue
        asst_idxs = [i for i, m in enumerate(msgs) if m.get('role') == 'assistant' and m.get('tool_calls')]
        if not asst_idxs:
            continue
        chosen_pref = None
        for idx in asst_idxs[:6]:
            pref = msgs[:idx]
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
            if 1000 <= sum(len(json.dumps(x, ensure_ascii=False)) for x in clean_pref) <= 9500:
                chosen_pref = clean_pref
                break
        if chosen_pref is None and sum(len(json.dumps(x, ensure_ascii=False)) for x in msgs[:asst_idxs[0]]) <= 9500:
            chosen_pref = [{'role': m['role'], 'content': m.get('content') or ''} for m in msgs[:asst_idxs[0]]]
        if chosen_pref is None:
            continue
        repo = row.get('repo') or iid
        repo_pool[repo].append({
            'id': f'swe_eval_{iid}',
            'domain': 'agent',
            'source': 'swe-traces',
            'instance_id': iid,
            'repo': repo,
            'prompt_family': f'repo:{repo}',
            'resolved': row.get('resolved'),
            'thinking': True,
            'tools': tools,
            'messages': chosen_pref,
            'sig': sig,
        })

for p in unseen_sentinel:
    iid = p.get('instance_id') or ''
    for r in list(repo_pool.keys()):
        if r.replace('/', '_') in iid:
            banned_repos.add(r)

eligible_repos = [r for r in sorted(repo_pool.keys()) if r not in banned_repos]
rng.shuffle(eligible_repos)
assert len(eligible_repos) >= 80, len(eligible_repos)
for split_target, rlist in [(dev_rows, eligible_repos[:40]), (blind_rows, eligible_repos[40:80])]:
    for repo in rlist:
        item = rng.choice(repo_pool[repo])
        sig = item.pop('sig')
        split_target.append(item)
        banned_repos.add(repo)
        banned_iids.add(item['instance_id'])
        banned_sigs.add(sig)

# 7. Long-context Dev & Blind (6 per length each from throughput_{8k,16k,32k})
lctx_dev, lctx_blind = [], []
for split_name in ['throughput_8k', 'throughput_16k', 'throughput_32k']:
    rows_sp = [json.loads(l) for l in open(os.path.expanduser(f'~/eval/SPEED-Bench/prepared/{split_name}.jsonl'), encoding='utf-8') if l.strip()]
    rng.shuffle(rows_sp)
    picked = []
    seen_full = set()
    for r in rows_sp:
        full_sig = hashlib.sha256(json.dumps(r.get('messages'), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if r['question_id'] not in banned_qids and full_sig not in seen_full:
            seen_full.add(full_sig)
            sig = first_user_sig(r.get('messages'))
            picked.append(r)
            banned_qids.add(r['question_id'])
            banned_sigs.add(sig)
            if len(picked) == 12:
                break
    assert len(picked) == 12, split_name
    for r in picked[:6]:
        lctx_dev.append({'id': f"{split_name}_{r['question_id']}", 'domain': split_name, 'question_id': r['question_id'], 'messages': r['messages']})
    for r in picked[6:12]:
        lctx_blind.append({'id': f"{split_name}_{r['question_id']}", 'domain': split_name, 'question_id': r['question_id'], 'messages': r['messages']})

def write_jsonl(path: pathlib.Path, rows: list):
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

p_dev = OUT_DIR / 'dev_eval.jsonl'
p_blind = OUT_DIR / 'blind_eval.jsonl'
p_ldev = OUT_DIR / 'longctx_dev.jsonl'
p_lblind = OUT_DIR / 'longctx_blind.jsonl'
write_jsonl(p_dev, dev_rows)
write_jsonl(p_blind, blind_rows)
write_jsonl(p_ldev, lctx_dev)
write_jsonl(p_lblind, lctx_blind)

manifest = {
    'seed': SEED,
    'dev_counts': dict(collections.Counter(r['domain'] for r in dev_rows)),
    'blind_counts': dict(collections.Counter(r['domain'] for r in blind_rows)),
    'longctx_dev_counts': dict(collections.Counter(r['domain'] for r in lctx_dev)),
    'longctx_blind_counts': dict(collections.Counter(r['domain'] for r in lctx_blind)),
    'sha256': {
        'dev_eval.jsonl': sha256_file(p_dev),
        'blind_eval.jsonl': sha256_file(p_blind),
        'longctx_dev.jsonl': sha256_file(p_ldev),
        'longctx_blind.jsonl': sha256_file(p_lblind),
    },
    'banned_repos': sorted(banned_repos),
    'banned_instance_ids': sorted(banned_iids),
    'banned_question_ids': sorted(banned_qids),
    'banned_conv_ids': sorted(banned_conv_ids),
    'banned_user_sigs': sorted(banned_sigs),
}
(OUT_DIR / 'eval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print('DEV:', manifest['dev_counts'])
print('BLIND:', manifest['blind_counts'])
print('LCTX_DEV:', manifest['longctx_dev_counts'])
print('LCTX_BLIND:', manifest['longctx_blind_counts'])
print('SHA256:', manifest['sha256'])
print('BANNED:', len(banned_repos), 'repos,', len(banned_iids), 'iids,', len(banned_qids), 'qids,', len(banned_sigs), 'sigs')
