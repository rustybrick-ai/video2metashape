#!/usr/bin/env python3
"""Re-run only the mapping step on an existing video2metashape output (CPU).

  remap.py <out_dir> <dest_dir> [--mapper incremental|global] [--threads 8]

Reuses <out_dir>/work (features, matches, pairs) and writes the largest model
(binary) to <dest_dir>, plus stats.json. Used to compare incremental vs global
(GLOMAP) SfM on the same matches.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from v2m import sfm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--mapper", choices=["incremental", "global"], default="global")
    ap.add_argument("--features", default="aliked")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    names = [r["file"] for r in csv.DictReader(open(a.out_dir / "frames.csv"))]
    w = a.out_dir / "work"
    feats = w / (sfm.FEATURES[a.features]["extract"]["output"] + ".h5")
    t = time.time()
    rec, n, sizes = sfm.reconstruct(a.out_dir / "images", names, w / "pairs.txt", feats,
                                    w / f"matches-{a.features}-lightglue.h5", a.dest / "sfm",
                                    "RADIAL", a.mapper, a.threads, False)
    st = dict(mapper=a.mapper, time_s=round(time.time() - t, 1), num_models=n, model_sizes=sizes,
              total_images=len(names))
    if rec is not None:
        rec.write(a.dest)
        st.update(registered=rec.num_reg_images(), points3D=rec.num_points3D(),
                  mean_reproj_px=rec.compute_mean_reprojection_error())
    (a.dest / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
