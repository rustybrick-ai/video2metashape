#!/usr/bin/env python3
"""Run the final BA (v2m/finalba.py) on a COLMAP model and write a TUM trajectory.

  run_finalba.py <model_dir> <out_traj.txt> [--frames-csv F --stamps S] [--motion] [--scale-prior] [--track-weight]

Image times: <timestamp_ns>.<ext> names, or frames.csv (file -> video_frame) with a
per-video-frame stamps file (row k = time of frame k), or frames.csv time_s.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2m import finalba  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("traj", type=Path)
    ap.add_argument("--frames-csv", type=Path)
    ap.add_argument("--stamps", type=Path)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--scale-prior", action="store_true")
    ap.add_argument("--track-weight", action="store_true")
    a = ap.parse_args()
    rec = pycolmap.Reconstruction(str(a.model))
    names = sorted(im.name for im in rec.images.values())
    times = {}
    if a.frames_csv:
        st = [float(l.split(",")[0]) for l in open(a.stamps)] if a.stamps else None
        for r in csv.DictReader(open(a.frames_csv)):
            times[r["file"]] = st[int(r["video_frame"])] if st else float(r["time_s"])
    else:
        times = {n: int(Path(n).stem) * 1e-9 for n in names}
    names = sorted(names, key=lambda n: times[n])
    st = finalba.refine(rec, names, times, motion=a.motion, scale_prior=a.scale_prior,
                        track_weight=a.track_weight)
    lines = []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R, t = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
        C = -R.T @ t
        q = Rotation.from_matrix(R.T).as_quat()
        lines.append((times[im.name], f"{times[im.name]:.6f} {C[0]:.6f} {C[1]:.6f} {C[2]:.6f} "
                                      f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"))
    a.traj.parent.mkdir(parents=True, exist_ok=True)
    a.traj.write_text("".join(l + "\n" for _, l in sorted(lines)))
    (a.traj.parent / "finalba_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
