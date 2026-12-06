#!/usr/bin/env python3
"""Build Round 3 mixed 4K distillation dataset (train_mix_r3.jsonl.gz) with zero benchmark leakage.

Revision 2026-11-28 (audit fixes, see r3_audit/Round3 training-pipeline review):
  P1  per-kind minimum token thresholds (--min-general-tokens-per-kind) so short-form sources
      (math / autoif / ultrafeedback) are not wiped out by one global threshold.
  P2  --max-per-prompt counts prompts with the r1 variant suffix removed, so repeated hand-written
      prompts no longer slip past the cap as distinct prompts.
  P3  all SWE rows of one instance share one group_id, keeping the train/val split group-aware.
  P4  rows whose supervised tokens all fall outside --max-tokens are dropped.
  P8  SWE windows keep the full first user message and start at the assistant tool-call turn.
  P11 a .manifest.json (args, input/output sha256, per-kind counts, skip counters) is written
      next to the dataset.
"""

from __future__ import annotations
import os

import argparse
import bisect
import collections
import datetime
import glob
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer

BENCH_SNIPPETS = (
    "history of the printing press",
    "thread-safe lru cache with ttl expiry",
    "train leaves city a at 09:00",
    "как работает спекулятивное декодирование",
    "everyday kitchen items",
)

_THINK_BLOCK_RE = re.compile(r"^\s*<think>\s*\n?(.*?)\n?\s*</think>\s*\n?", re.DOTALL)


def _normalize_tools(tools):
    if not tools:
        return None
    return [json.loads(t) if isinstance(t, str) else t for t in tools]


def _normalize_msgs(msgs):
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            out.append(m)
            continue
        nm = dict(m)
        if nm.get("role") == "assistant" and not nm.get("reasoning_content"):
            c = nm.get("content")
            if isinstance(c, str):
                mt = _THINK_BLOCK_RE.match(c)
                if mt:
                    rc = mt.group(1).strip()
                    rest = c[mt.end() :].lstrip("\n")
                    if rc:
                        nm["reasoning_content"] = rc
                    nm["content"] = rest
        if isinstance(nm.get("tool_calls"), list):
            new_tcs = []
            for tc in nm["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = dict(tc["function"])
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"raw": args}
                        except Exception:
                            fn["arguments"] = {"raw": args}
                    new_tcs.append({**tc, "function": fn})
                else:
                    new_tcs.append(tc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def _infer_thinking(row: dict, norm_msgs: list) -> bool:
    if "thinking" in row and row["thinking"] is not None:
        return bool(row["thinking"])
    return any(
        isinstance(m, dict) and m.get("role") == "assistant" and bool((m.get("reasoning_content") or "").strip())
        for m in norm_msgs
    )


def _render_len(tok, msgs, tools, enable_thinking: bool = True) -> tuple[bool, int, bool]:
    norm = _normalize_msgs(msgs)
    txt = tok.apply_chat_template(
        norm,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    ids = tok.encode(txt, add_special_tokens=False)
    has_double_think = "<think>\n\n</think>\n\n<think>" in txt
    return ("<tool_call>" in txt), len(ids), has_double_think


_ASST_HDR = "<|im_start|>assistant\n"
_TO = "<" + "think>"
_TC = "</" + "think>"
_DOUBLE_THINK = _TO + "\n\n" + _TC + "\n\n" + _TO


def _render_stats(tok, msgs, tools, enable_thinking: bool = True):
    """Render with the chat template.

    Returns (n_tok, first_asst_tok, last_asst_tok, has_double_think). first_asst_tok and
    last_asst_tok index the first generated token of the first / last assistant turn (-1 when
    the conversation has no assistant turn). Used to drop rows whose supervised tokens all fall
    outside --max-tokens (they would only train the draft on tool-schema boilerplate).
    """
    norm = _normalize_msgs(msgs)
    txt = tok.apply_chat_template(
        norm,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    starts = [o[0] for o in enc["offset_mapping"]]
    monotone = all(a <= b for a, b in zip(starts, starts[1:]))
    first_asst = last_asst = -1
    pos = 0
    while True:
        p = txt.find(_ASST_HDR, pos)
        if p < 0:
            break
        end = p + len(_ASST_HDR)
        if monotone:
            k = bisect.bisect_left(starts, end)
        else:
            k = len(tok(txt[:end], add_special_tokens=False)["input_ids"])
        if k < len(ids):
            if first_asst < 0:
                first_asst = k
            last_asst = k
        pos = end
    return len(ids), first_asst, last_asst, (_DOUBLE_THINK in txt)


def make_swe_4k_windows(tok, row: dict, rng: random.Random, max_tokens: int, max_windows: int = 3) -> list[dict]:
    """Cut non-overlapping multi-turn windows that keep the full first user message.

    A window starts at the assistant turn whose tool call produced the first tool result of the
    window, so the rendered context is the real user -> assistant(tool_call) -> tool -> assistant
    structure instead of [truncated user] -> tool -> assistant.
    """
    msgs = row["messages"]
    tools = _normalize_tools(row.get("tools"))
    asst_idxs = [i for i in range(4, len(msgs)) if msgs[i].get("role") == "assistant"]
    if not asst_idxs:
        return []
    rng.shuffle(asst_idxs)
    sys_msg = msgs[0]
    first_u = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), -1)
    if first_u < 0:
        return []
    gid = str(row.get("instance_id") or row.get("id") or "")
    base = [sys_msg, msgs[first_u]]
    try:
        _, base_tok, _ = _render_len(tok, base, tools, enable_thinking=True)
    except Exception:
        return []
    if base_tok > max_tokens:
        return []

    windows: list[dict] = []
    covered_ranges: list[tuple[int, int]] = []
    for start_asst in asst_idxs:
        if any(s <= start_asst <= e for s, e in covered_ranges):
            continue
        start_idx = start_asst
        if (
            start_asst >= 2
            and msgs[start_asst - 1].get("role") == "tool"
            and msgs[start_asst - 2].get("role") == "assistant"
        ):
            start_idx = start_asst - 2
        base = [sys_msg, msgs[first_u]]
        chosen = []
        for j in range(start_idx, len(msgs)):
            cand = base + chosen + [msgs[j]]
            try:
                _, n_tok, _ = _render_len(tok, cand, tools, enable_thinking=True)
            except Exception:
                break
            if n_tok <= max_tokens:
                chosen.append(msgs[j])
            else:
                break
        if not any(m.get("role") == "assistant" for m in chosen):
            continue
        end_idx = start_idx + len(chosen) - 1
        if any(not (end_idx < s or start_idx > e) for s, e in covered_ranges):
            continue
        windows.append({
            "id": f"{row['id']}_w{start_idx}",
            "group_id": gid,
            "kind": "swe_window_4k",
            "thinking": True,
            "messages": _normalize_msgs(base + chosen),
            "tools": row.get("tools"),
        })
        covered_ranges.append((start_idx, end_idx))
        if len(windows) >= max_windows:
            break
    return windows


_VARIANT_SUFFIX_RE = re.compile(
    r"\n\((?:Focus on variant|Provide a distinct deep-dive angle) #\d+[^\n]*\)\s*$"
)


def cap_sig(row: dict) -> str:
    """Prompt signature used for --max-per-prompt, with the r1 variant suffix removed.

    00_local_gen_onpolicy.py appends "(Focus on variant #N ...)" to repeated prompts. For short
    prompts that suffix lands inside the first 180 characters, so every repeat looked like a
    distinct prompt and the per-prompt cap never bound on them.
    """
    for m in row.get("messages", []):
        if m.get("role") == "user" and (m.get("content") or "").strip():
            return _VARIANT_SUFFIX_RE.sub("", m["content"]).strip().lower()[:180]
    return ""


def load_banned_probes(paths: list[str]) -> tuple[set[str], set[str]]:
    banned_ids: set[str] = set()
    banned_sigs: set[str] = set()
    for pat in paths:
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
    return banned_ids, banned_sigs


def first_user_sig(row: dict) -> str:
    for m in row.get("messages", []):
        if m.get("role") == "user" and (m.get("content") or "").strip():
            return m["content"].strip().lower()[:180]
    return ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _kind_thresholds(specs: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in specs:
        if "=" not in s:
            raise SystemExit(f"--min-general-tokens-per-kind expects kind=tokens, got {s!r}")
        k, v = s.rsplit("=", 1)
        out[k.strip()] = int(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"))
    ap.add_argument("--onpolicy", nargs="+", required=True, help="General + PB on-policy JSONL files")
    ap.add_argument("--swe-onpolicy", default="", help="Optional Bonsai-generated SWE on-policy JSONL")
    ap.add_argument("--swe", required=True, help="swe600.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--min-general-tokens", type=int, default=450,
                    help="Minimum rendered tokens for general rows (per-kind overrides below)")
    ap.add_argument("--min-general-tokens-per-kind", nargs="*", default=[],
                    help="Per-kind minimum tokens for general rows, e.g. pb3_math=250 (overrides --min-general-tokens)")
    ap.add_argument("--max-per-prompt", type=int, default=3,
                    help="Max on-policy rollouts retained per base prompt (variant suffix stripped before counting)")
    ap.add_argument("--windows-per-swe", type=int, default=2)
    ap.add_argument("--swe-ratio-cap", type=float, default=0.65,
                    help="Max SWE/general ratio (0.65 => ~39% SWE share)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    min_tok_by_kind = _kind_thresholds(args.min_general_tokens_per_kind)

    tok = AutoTokenizer.from_pretrained(args.tok, local_files_only=True)
    rng = random.Random(args.seed)

    banned_ids, banned_sigs = load_banned_probes([
        os.path.expanduser("~/eval/SPEED-Bench/prepared/*.jsonl"),
        os.path.expanduser("~/eval/swe-traces/eval_tool_probes_unseen.json"),
        os.path.expanduser("~/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch/tool_probes.json"),
    ])

    def is_banned(sig: str) -> bool:
        return (not sig) or sig in banned_sigs or any(b in sig for b in BENCH_SNIPPETS)

    def supervised_in_window(last_only: bool, first_a: int, last_a: int) -> bool:
        # A row is useless (and trains only tool-schema text) when none of its supervised tokens
        # survive truncation to --max-tokens in 03_train_dspine.py.
        if last_only:
            return 0 <= last_a < args.max_tokens
        return 0 <= first_a < args.max_tokens

    inputs: dict[str, dict] = {}
    swe_path = Path(args.swe)

    # Every SWE row of one instance must carry one group_id: 03_train_dspine.py splits train/val by
    # group_id, and r1 swe_prefix rows used to be keyed by prompt signature while the r3 on-policy /
    # turn-1 / window rows were keyed by the swe600 row id.
    sig_to_gid: dict[str, str] = {}
    swe_rows_in = 0
    for line in swe_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        swe_rows_in += 1
        sig_to_gid.setdefault(first_user_sig(r), str(r.get("instance_id") or r.get("id") or ""))
    inputs[str(swe_path)] = {"rows": swe_rows_in, "sha256": _sha256(swe_path)}

    def swe_group(r: dict, sig: str) -> str:
        gid = sig_to_gid.get(sig, "")
        if not gid:
            gid = str(r.get("group_id") or r.get("instance_id") or sig)
        return gid

    general_rows: list[dict] = []
    swe_rows: list[dict] = []
    cap_counts: collections.Counter[str] = collections.Counter()
    seen_row_keys: set[tuple[str, str]] = set()
    skipped: collections.Counter[str] = collections.Counter()
    skipped_by_kind: collections.Counter[str] = collections.Counter()
    rows_in: collections.Counter[str] = collections.Counter()
    double_think_seen = 0

    for p_str in args.onpolicy:
        p = Path(p_str)
        if not p.exists():
            print(f"Skipping missing {p}")
            inputs[p_str] = {"missing": True}
            continue
        n_in = 0
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n_in += 1
            kind = str(r.get("kind", ""))
            rows_in[kind] += 1
            sig = first_user_sig(r)
            if is_banned(sig) or is_banned(cap_sig(r)):
                skipped["leak"] += 1
                continue
            norm_msgs = _normalize_msgs(r["messages"])
            last_asst = next((m for m in reversed(norm_msgs) if m.get("role") == "assistant"), {})
            dedup_key = (sig, ((last_asst.get("reasoning_content") or "") + (last_asst.get("content") or ""))[:160])
            if dedup_key in seen_row_keys:
                skipped["dup"] += 1
                continue
            r["messages"] = norm_msgs
            r["thinking"] = _infer_thinking(r, norm_msgs)
            last_only = kind.startswith("pb3_")
            if kind == "swe_prefix":
                last_only = True
            if last_only:
                r["supervise_last_assistant_only"] = True
            tools_n = _normalize_tools(r.get("tools"))
            n_tok, first_a, last_a, has_dt = _render_stats(tok, norm_msgs, tools_n, enable_thinking=r["thinking"])
            if has_dt:
                double_think_seen += 1
            if not supervised_in_window(last_only, first_a, last_a):
                skipped["no_asst_in_window"] += 1
                continue
            if kind == "swe_prefix":
                r["group_id"] = swe_group(r, sig)
                seen_row_keys.add(dedup_key)
                swe_rows.append(r)
                continue
            min_tok = min_tok_by_kind.get(kind, args.min_general_tokens)
            if n_tok < min_tok:
                skipped[f"short_general<{min_tok}"] += 1
                skipped_by_kind[kind] += 1
                continue
            csig = cap_sig(r)
            if cap_counts[csig] >= args.max_per_prompt:
                skipped["max_per_prompt"] += 1
                continue
            cap_counts[csig] += 1
            seen_row_keys.add(dedup_key)
            if not r.get("group_id"):
                r["group_id"] = sig
            general_rows.append(r)
        inputs[p_str] = {"rows": n_in, "sha256": _sha256(p)}

    if args.swe_onpolicy and Path(args.swe_onpolicy).exists():
        p = Path(args.swe_onpolicy)
        n_in = 0
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n_in += 1
            kind = str(r.get("kind", "swe_onpolicy"))
            rows_in[kind] += 1
            sig = first_user_sig(r)
            gid = swe_group(r, sig)
            if is_banned(sig) or str(r.get("instance_id", "")) in banned_ids or gid in banned_ids:
                skipped["leak"] += 1
                continue
            norm_msgs = _normalize_msgs(r["messages"])
            r["messages"] = norm_msgs
            r["thinking"] = _infer_thinking(r, norm_msgs)
            r["supervise_last_assistant_only"] = True
            r["group_id"] = gid
            n_tok, first_a, last_a, has_dt = _render_stats(
                tok, norm_msgs, _normalize_tools(r.get("tools")), enable_thinking=r["thinking"]
            )
            if has_dt:
                double_think_seen += 1
            if not supervised_in_window(True, first_a, last_a):
                skipped["no_asst_in_window"] += 1
                continue
            swe_rows.append(r)
        inputs[str(p)] = {"rows": n_in, "sha256": _sha256(p)}

    rows_in["swe600_source"] = swe_rows_in
    for line in swe_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r.get("id", ""))
        iid = str(r.get("instance_id", ""))
        sig = first_user_sig(r)
        if rid in banned_ids or (iid and iid in banned_ids) or is_banned(sig):
            skipped["leak"] += 1
            continue
        gid = swe_group(r, sig)
        # Turn-1 full prefix (seed with [..first_user] because Qwen3.8 chat_template requires a user turn)
        tools = _normalize_tools(r.get("tools"))
        msgs = r["messages"]
        first_u = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), -1)
        if first_u < 0:
            continue
        prefix1 = list(msgs[: first_u + 1])
        try:
            _, base_tok, _ = _render_len(tok, prefix1, tools, enable_thinking=True)
        except Exception:
            base_tok = args.max_tokens + 1
        if base_tok <= args.max_tokens:
            for m in msgs[first_u + 1 :]:
                cand = prefix1 + [m]
                try:
                    _, n_tok, _ = _render_len(tok, cand, tools, enable_thinking=True)
                except Exception:
                    break
                if n_tok <= args.max_tokens:
                    prefix1.append(m)
                else:
                    break
            if any(m.get("role") == "assistant" for m in prefix1):
                swe_rows.append({
                    "id": f"{rid}_p1",
                    "group_id": gid,
                    "kind": "swe_full_p1_4k",
                    "thinking": True,
                    "messages": _normalize_msgs(prefix1),
                    "tools": r.get("tools"),
                })
        swe_rows.extend(make_swe_4k_windows(tok, r, rng, max_tokens=args.max_tokens, max_windows=args.windows_per_swe))

    # Balance check: keep ~35-40% SWE share, strictly prioritizing on-policy SWE > Turn-1 > windows
    swe_before_cap = collections.Counter(r.get("kind", "unknown") for r in swe_rows)
    max_swe = int(round(args.swe_ratio_cap * max(len(general_rows), 1)))
    if len(swe_rows) > max_swe and max_swe > 0:
        onp_swe = [r for r in swe_rows if r.get("kind") in ("swe_onpolicy", "swe_prefix")]
        p1_swe = [r for r in swe_rows if r.get("kind") == "swe_full_p1_4k"]
        win_swe = [r for r in swe_rows if r.get("kind") == "swe_window_4k"]
        rng.shuffle(onp_swe)
        rng.shuffle(p1_swe)
        rng.shuffle(win_swe)
        swe_rows = (onp_swe + p1_swe + win_swe)[:max_swe]

    out_rows = general_rows + swe_rows
    rng.shuffle(out_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for r in out_rows:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")
    jsonl_path = out_path.with_suffix("") if out_path.suffix == ".gz" else out_path
    if jsonl_path != out_path:
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    kinds = collections.Counter(r.get("kind", "unknown") for r in out_rows)
    swe_tot = sum(v for k, v in kinds.items() if "swe" in k)
    swe_onp_tot = kinds.get("swe_onpolicy", 0) + kinds.get("swe_prefix", 0)
    think_tot = sum(1 for r in out_rows if r.get("thinking"))
    last_only_tot = sum(1 for r in out_rows if r.get("supervise_last_assistant_only"))
    print(f"Written {len(out_rows)} rows to {out_path} (swe={swe_tot}, {swe_tot/len(out_rows)*100:.1f}%, swe_onpolicy={swe_onp_tot})")
    print(f"thinking=True: {think_tot}/{len(out_rows)} ({think_tot/len(out_rows)*100:.1f}%) | supervise_last_only: {last_only_tot} | double_think_anomalies: {double_think_seen}")
    print(f"Skipped {dict(sorted(skipped.items()))} | short general by kind: {dict(sorted(skipped_by_kind.items()))}")
    print("By kind:", dict(sorted(kinds.items())))
    print(f"SWE before cap: {dict(sorted(swe_before_cap.items()))} max_swe={max_swe}")

    general_kinds = sorted(k for k in rows_in if "swe" not in k)
    manifest = {
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "builder": str(Path(__file__).resolve()),
        "builder_sha256": _sha256(Path(__file__)) if Path(__file__).is_file() else None,
        "args": vars(args),
        "min_general_tokens_effective": {
            k: min_tok_by_kind.get(k, args.min_general_tokens) for k in general_kinds
        },
        "inputs": inputs,
        "rows_in_by_kind": dict(sorted(rows_in.items())),
        "swe_rows_before_cap": dict(sorted(swe_before_cap.items())),
        "max_swe": max_swe,
        "skipped": dict(sorted(skipped.items())),
        "skipped_short_general_by_kind": dict(sorted(skipped_by_kind.items())),
        "rows_out": len(out_rows),
        "by_kind": dict(sorted(kinds.items())),
        "swe_share": round(swe_tot / max(1, len(out_rows)), 4),
        "thinking_rows": think_tot,
        "group_count": len({r.get("group_id") for r in out_rows}),
        "double_think_anomalies": double_think_seen,
        "outputs": {str(p): _sha256(p) for p in (out_path, jsonl_path)},
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
