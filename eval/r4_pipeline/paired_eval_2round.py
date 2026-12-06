import os
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(os.path.expanduser("~/eval/r4_pipeline/eval_results"))
FILES = {
    ("dev", "r3"): ["r3_bt64_det_dev_eval.jsonl", "r3_bt64_r2_det_dev_eval.jsonl"],
    ("dev", "a"): ["arm_a_s100_det_dev_eval.jsonl", "arm_a_s100_r2_det_dev_eval.jsonl"],
    ("dev", "b"): ["arm_b_s100_det_dev_eval.jsonl", "arm_b_s100_r2_det_dev_eval.jsonl"],
    ("long", "r3"): ["r3_bt64_det_longctx_dev.jsonl", "r3_bt64_r2_det_longctx_dev.jsonl"],
    ("long", "a"): ["arm_a_s100_det_longctx_dev.jsonl", "arm_a_s100_r2_det_longctx_dev.jsonl"],
    ("long", "b"): ["arm_b_s100_det_longctx_dev.jsonl", "arm_b_s100_r2_det_longctx_dev.jsonl"],
}
METRICS = ("tokens_per_round", "decode_tps", "acceptance")
RNG = np.random.default_rng(20261206)


def load_avg(paths, metric_list):
    per_id = defaultdict(dict)
    for path in paths:
        with open(RES / path) as f:
            for line in f:
                r = json.loads(line)
                per_id[r["id"]].setdefault("domain", r["domain"])
                per_id[r["id"]].setdefault("rounds", []).append(r)
    out = {}
    for k, rec in per_id.items():
        avg = {"domain": rec["domain"]}
        for m in metric_list:
            vals = [rr[m] for rr in rec["rounds"] if rr.get(m) is not None]
            if vals:
                avg[m] = float(np.mean(vals))
        avg["n_rounds"] = len(rec["rounds"])
        out[k] = avg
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


def report(tag, ra, rb, csv_rows):
    print(f"\n### {tag}")
    print(f"{'domain':22s} {'metric':16s} {'n':>3s} {'mean':>8s} {'95%CI':>22s} {'P(win)':>7s}")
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
            csv_rows.append([tag, dom, m, s["n"], round(s["mean"], 4),
                             round(s["lo"], 4), round(s["hi"], 4), round(s["pos"], 3)])


def per_id_table(avg, metric, ids):
    print(f"\nper-id {metric} (avg of 2 rounds):")
    print(f"{'id':32s} {'domain':18s} {'r3':>8s} {'a':>8s} {'b':>8s} {'B-R3':>8s} {'B-A':>8s}")
    for k in ids:
        r3 = avg[("long", "r3")].get(k, {}).get(metric)
        a = avg[("long", "a")].get(k, {}).get(metric)
        b = avg[("long", "b")].get(k, {}).get(metric)
        if None in (r3, a, b):
            continue
        dom = avg[("long", "r3")][k]["domain"]
        print(f"{k:32s} {dom:18s} {r3:8.3f} {a:8.3f} {b:8.3f} {b-r3:+8.3f} {b-a:+8.3f}")


def main():
    data = {}
    for (suite, model), paths in FILES.items():
        data[(suite, model)] = load_avg(paths, METRICS)
        nrounds = sorted({v["n_rounds"] for v in data[(suite, model)].values()})
        print(f"[load] {suite}/{model}: {len(data[(suite, model)])} ids, rounds={nrounds}")

    csv_rows = []
    for suite, label in (("dev", "DEV"), ("long", "LONGCTX")):
        for name, pair in (("B - R3", ("r3", "b")), ("B - A", ("a", "b")), ("A - R3", ("r3", "a"))):
            report(f"{label} {name}", data[(suite, pair[0])], data[(suite, pair[1])], csv_rows)

    per_id_table(data, "tokens_per_round", sorted(data[("long", "r3")]))

    with open(RES / "paired_delta_2round.csv", "w") as f:
        f.write("comparison,domain,metric,n,mean,lo95,hi95,p_win\n")
        for row in csv_rows:
            f.write(",".join(str(x) for x in row) + "\n")
    print("\nwrote", RES / "paired_delta_2round.csv")


if __name__ == "__main__":
    main()