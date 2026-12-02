#!/usr/bin/env python3
"""Compile a strategy table: ATE Sim3, coverage, models per sequence and variant.

  dev_table.py <slam_bench_dir> <eval_dir> --seqs advio-03 advio-05 ... [--raw droidslam ...]

Variants: every <eval_dir>/<seq>/<variant>/mono/traj.txt, plus the raw front-ends
<slam_bench>/results/<seq>/<algo>/mono/traj.txt given by --raw. Scores use
slam_bench/tools/evaluate.py (score()). Models: from report.json / stats.json when present.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slam_bench", type=Path)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--raw", nargs="*", default=[])
    ap.add_argument("--min-coverage", type=float, default=0.95)
    a = ap.parse_args()
    sys.path.insert(0, str(a.slam_bench / "tools"))
    from evaluate import score

    rows = {}
    for seq in a.seqs:
        gt = a.slam_bench / "data" / "seq" / seq / "gt.txt"
        cands = {p.parent.parent.name: p for p in sorted((a.eval_dir / seq).glob("*/mono/traj.txt"))}
        for algo in a.raw:
            p = a.slam_bench / "results" / seq / algo / "mono" / "traj.txt"
            if p.exists():
                cands[f"raw_{algo}"] = p
        for var, p in cands.items():
            r = score(gt, p)
            models = None
            d = p.parent
            for f in (d / "report.json", d / "stats.json", d / "export" / "export_report.json"):
                if f.exists():
                    j = json.loads(f.read_text())
                    if "num_models" in j:
                        models = (j["num_models"], (j.get("model_sizes") or [None])[0])
                    break
            rows.setdefault(var, {})[seq] = (r.get("ate_sim3_m"), r.get("coverage"), models, r.get("error"))
    print(f"| variant | " + " | ".join(f"{s} ATE / cov" for s in a.seqs) + " | median ATE | worst | all cov>=%.2f |"
          % a.min_coverage)
    print("|---" * (len(a.seqs) + 4) + "|")
    for var in sorted(rows, key=lambda v: np.median([rows[v][s][0] if s in rows[v] and rows[v][s][0] is not None
                                                     else 1e9 for s in a.seqs])):
        cells, ates, ok = [], [], True
        for s in a.seqs:
            if s not in rows[var] or rows[var][s][0] is None:
                cells.append("-")
                ok = False
                ates.append(np.inf)
                continue
            ate, cov, models, _ = rows[var][s]
            m = f", {models[0]} models" if models and models[0] and models[0] > 1 else ""
            cells.append(f"{ate:.2f} / {cov:.2f}{m}")
            ates.append(ate)
            ok &= cov >= a.min_coverage
        med = np.median(ates)
        print(f"| {var} | " + " | ".join(cells) + f" | {med:.2f} | {max(ates):.2f} | {'yes' if ok else 'no'} |")


if __name__ == "__main__":
    main()
