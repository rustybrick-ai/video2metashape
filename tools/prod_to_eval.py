#!/usr/bin/env python3
"""Product run (DROID front-end) -> TUM trajectory on the ADVIO clock, for scoring.

  prod_to_eval.py <out_dir> <advio frames.csv> <fps> <traj.txt>

Images in <out_dir>/hybrid/refined are named <video time in ns>.jpg (OpenCV
POS_MSEC). Video frame k = round(t * fps); row k of the ADVIO frames.csv is its time.
Also copies qa_report.json next to traj.txt.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

out, stamps_f, fps, traj = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
st = [float(l.split(",")[0]) for l in open(stamps_f) if l.strip()]
rec = pycolmap.Reconstruction(str(out / "hybrid" / "refined"))
lines = []
for im in rec.images.values():
    if not im.has_pose:
        continue
    t = int(Path(im.name).stem) * 1e-9
    k = min(int(round(t * fps)), len(st) - 1)
    T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    R, tr = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
    C = -R.T @ tr
    q = Rotation.from_matrix(R.T).as_quat()
    lines.append((st[k], f"{st[k]:.6f} {C[0]:.6f} {C[1]:.6f} {C[2]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"))
traj.parent.mkdir(parents=True, exist_ok=True)
traj.write_text("".join(l + "\n" for _, l in sorted(lines)))
for f in ("qa_report.json", "report.json"):
    if (out / f).exists():
        shutil.copy(out / f, traj.parent / f)
print(f"{len(lines)} poses -> {traj}")
