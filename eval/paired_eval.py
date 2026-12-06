import os
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(os.path.expanduser("~/eval/r4_pipeline/eval_results"))
LABELS = {"r3": "r3_bt64_det_dev_eval.jsonl", "a": "arm_a_s100_det_dev_eval.jsonl", "b": "arm_b_s100_det_dev_eval.jsonl"}
LONG = {"r3": "r3_bt64_det_longctx_dev.jsonl", "a": "arm_a_s100_det_longctx_dev.jsonl", "b": "arm_b_s100_det_longctx_dev.jsonl"}
METRICS = ("tokens_per_round", "decode_tps", "acceptance")
RNG = np.random.default_rng(20261205)


def load(path):
    out = {}
    with open(RES / path) as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def paired(rows_a, rows_b, metric):
    keys = sorted(set(rows_a) & set(rows_b))
    vals = []
    for k in keys:
        va, vb = rows_a[k].get(metric), rows_b[k].get(metric)
        if va is None or vb is None:
            continue
        vals.append(vb - va)
    if not vals:
        return None
    vals = np.array(vals)
    boots = np.array([RNG.choice(vals, len(vals), replace=True).mean() for _ in range(5000)])
    return {
        "n": len(vals),
        "mean": float(vals.mean()),
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
        "lo1": float(np.percentile(boots, 5)),
        "pos": float((vals > 0).mean()),
    }


def report(name, ra, rb):
    print(f"\n### {name}")
    print(f"{'domain':22s} {'metric':16s} {'n':>3s} {'mean':>8s} {'95%CI':>22s} {'P(win)':>7s}")
    rows_csv = []
    domains = defaultdict(list)
    for k, r in ra.items():
        domains[r["domain"]].append(k)
    for dom in sorted(domains):
        da = {k: ra[k] for k in domains[dom]}
        db = {k: rb[k] for k in domains[dom]}
        for m in METRICS:
            s = paired(da, db, m)
            if not s:
                continue
            print(f"{dom:22s} {m:16s} {s['n']:3d} {s['mean']:+8.3f} "
                  f"[{s['lo']:+.3f},{s['hi']:+.3f}] {s['pos']*100:6.1f}%")
            rows_csv.append([dom, m, s["n"], round(s["mean"], 4), round(s["lo"], 4), round(s["hi"], 4), round(s["pos"], 3)])
    return rows_csv


def main():
    dev = {k: load(v) for k, v in LABELS.items()}
    lng = {k: load(v) for k, v in LONG.items()}
    csv_rows = []
    for name, pair in (("B - R3", ("r3", "b")), ("B - A", ("a", "b")), ("A - R3", ("r3", "a"))):
        print(f"\n================ DEV {name} ================")
        csv_rows += [[f"dev {name}"] + r for r in report("dev", dev[pair[0]], dev[pair[1]])]
        print(f"\n================ LONGCTX {name} ================")
        csv_rows += [[f"longctx {name}"] + r for r in report("longctx", lng[pair[0]], lng[pair[1]])]
    with open(RES / "paired_delta.csv", "w") as f:
        f.write("comparison,domain,metric,n,mean,lo95,hi95,p_win\n")
        for row in csv_rows:
            f.write(",".join(str(x) for x in row) + "\n")
    print("\nwrote", RES / "paired_delta.csv")


if __name__ == "__main__":
    main()