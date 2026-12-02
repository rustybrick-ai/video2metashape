#!/usr/bin/env python3
"""Write the camera centres of a video2metashape output as a TUM trajectory.

  to_tum.py <out_dir> <stamps.csv> <traj.txt> [--model DIR]

Images named <timestamp_ns>.<ext> (export_metashape.py folders) use that time.
<stamps.csv>: one row per video frame "time_s,..." (row k = frame k of the
video, e.g. ADVIO iphone/frames.csv). Without it (use "-") the frame times in
<out_dir>/frames.csv are used. Reads the COLMAP text model in <out_dir>/colmap
(or --model: any COLMAP model dir, text or binary, e.g. another mapper run).
Pose = camera-to-world (centre C = -R^T t, orientation R^T), OpenCV axes.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("stamps")
    ap.add_argument("traj", type=Path)
    ap.add_argument("--model", type=Path)
    a = ap.parse_args()
    rec = pycolmap.Reconstruction(str(a.model or a.out_dir / "colmap"))
    rows, stamps = {}, None
    if (a.out_dir / "frames.csv").exists():
        with open(a.out_dir / "frames.csv") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}
    if a.stamps != "-":
        stamps = [float(l.split(",")[0]) for l in open(a.stamps) if l.strip()]
    lines = []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        if im.name not in rows:  # export_metashape names: <timestamp_ns>.<ext>
            t = int(Path(im.name).stem) * 1e-9
        else:
            r = rows[im.name]
            t = stamps[int(r["video_frame"])] if stamps else float(r["time_s"])
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R, tr = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
        C = -R.T @ tr
        q = Rotation.from_matrix(R.T).as_quat()  # x y z w
        lines.append((t, f"{t:.6f} {C[0]:.6f} {C[1]:.6f} {C[2]:.6f} "
                         f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"))
    lines.sort()
    a.traj.parent.mkdir(parents=True, exist_ok=True)
    a.traj.write_text("".join(l + "\n" for _, l in lines))
    print(f"{len(lines)} poses -> {a.traj}")


if __name__ == "__main__":
    main()
