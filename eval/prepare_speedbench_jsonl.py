#!/usr/bin/env python3
"""Materialize prepared SpeedBench JSONL splits (inline non-placeholder rows) for NVIDIA AIPerf."""

from __future__ import annotations
import os

import collections
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

PH = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH"
ROOT = Path(os.path.expanduser("~/eval/SPEED-Bench"))
OUT = ROOT / "prepared"


def export_split(split: str, sample_per_cat: int | None = None, out_name: str | None = None) -> int:
    rows = pq.read_table(ROOT / split / "test-00000-of-00001.parquet").to_pylist()
    inline = [r for r in rows if not any(str(t).startswith(PH) for t in r["turns"])]
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in inline:
        msgs = [{"role": "user", "content": str(t)} for t in r["turns"] if str(t).strip()]
        if not msgs:
            continue
        by_cat[r["category"]].append({
            "question_id": str(r["question_id"]),
            "category": str(r["category"]),
            "messages": msgs,
        })

    selected: list[dict] = []
    rng = random.Random(42)
    for cat in sorted(by_cat):
        items = by_cat[cat]
        if sample_per_cat is not None and len(items) > sample_per_cat:
            rng.shuffle(items)
            items = items[:sample_per_cat]
        selected.extend(items)

    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / (out_name or f"{split}.jsonl")
    with out_file.open("w", encoding="utf-8") as f:
        for obj in selected:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    counts = dict(collections.Counter(x["category"] for x in selected))
    print(f"Wrote {len(selected):4d} rows -> {out_file} | {counts}")
    return len(selected)


def main() -> None:
    export_split("qualitative")
    export_split("qualitative", sample_per_cat=6, out_name="qualitative_s60.jsonl")
    export_split("throughput_8k", sample_per_cat=10, out_name="throughput_8k_s20.jsonl")
    export_split("throughput_32k", sample_per_cat=5, out_name="throughput_32k_s10.jsonl")
    for sp in ("throughput_1k", "throughput_2k", "throughput_8k", "throughput_32k", "throughput_100k"):
        export_split(sp)


if __name__ == "__main__":
    main()
