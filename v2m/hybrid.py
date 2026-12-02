"""Hybrid back-end: DROID-SLAM poses -> our tie points -> bundle adjustment -> Metashape folder.

  python -m v2m.hybrid <out_dir> [--min-dt 0.4] [--features aliked] [--device auto]

Inputs: <out_dir>/droid/seq (from v2m.droidprep), <out_dir>/droid/run/traj.txt (DROID-SLAM)
and <out_dir>/sfm (our SfM run, used for QA). Steps:
  1. Pick frames from the DROID trajectory (one every --min-dt seconds), with the
     self-calibrated intrinsics.
  2. Extract features and match (hloc + LightGlue, sequential + retrieval pairs),
     then triangulate with the DROID poses fixed.
  3. Bundle adjustment over poses, points and the shared intrinsics, re-triangulate,
     and bundle adjustment again (v2m.tiepoints.refine).
  4. Write the final Metashape folder into <out_dir> (images/, bundle.out with tie
     points, XML, PLY, script, README), plus qa_report.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

log = logging.getLogger("v2m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--min-dt", type=float, default=0.4)
    ap.add_argument("--features", default="aliked")
    ap.add_argument("--max-keypoints", type=int, default=4096)
    ap.add_argument("--seq-k", type=int, default=10)
    ap.add_argument("--retrieval-k", type=int, default=10)
    ap.add_argument("--loop-gap", type=int, default=30)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[v2m %(asctime)s] %(message)s", datefmt="%H:%M:%S")
    from .cli import setup_device
    threads = a.threads or len(os.sched_getaffinity(0))
    dev = setup_device(a.device, threads)
    t0 = time.time()
    from . import export, qa, sfm, tiepoints
    em = export.em

    out = a.out_dir.resolve()
    seq, run = out / "droid" / "seq", out / "droid" / "run"
    stage = out / "hybrid"
    if stage.exists():
        shutil.rmtree(stage / "images", ignore_errors=True)
    stage.mkdir(exist_ok=True)
    ns = SimpleNamespace(every=None, keyframes=False, min_dt=a.min_dt, video=None, video_stamps=None,
                         intrinsics="calib", tol=0.005, max_points=0)
    data, info = em.from_trajectory(seq, run, stage, ns)
    names, poses, K = data["names"], data["poses"], data["K"]
    log.info("hybrid: %d frames from the DROID trajectory (%d poses)", len(names), info["traj_poses_total"])
    work = stage / "work"
    work.mkdir(exist_ok=True)
    tm = {}
    t1 = time.time()
    pairs, feats, matches, st = sfm.extract_and_match(stage / "images", names, work, a.features, a.seq_k,
                                                      a.retrieval_k, a.loop_gap, False, a.max_keypoints)
    tm["hybrid_features_matching_s"] = round(time.time() - t1, 1)
    t1 = time.time()
    ref = tiepoints.reference_model(K, names, poses, work / "reference")
    rec, db = tiepoints.triangulate(stage / "images", names, ref, work, pairs, feats, matches, threads)
    tri = dict(points=rec.num_points3D(), mean_reproj_px=rec.compute_mean_reprojection_error())
    log.info("hybrid: triangulated with DROID poses fixed: %s", tri)
    tm["hybrid_triangulation_s"] = round(time.time() - t1, 1)
    t1 = time.time()
    rec = tiepoints.refine(rec, db, stage / "images", work, threads)
    tm["hybrid_ba_s"] = round(time.time() - t1, 1)
    t1 = time.time()
    (stage / "refined").mkdir(exist_ok=True)
    rec.write_text(str(stage / "refined"))

    # final folder at <out>: images + Metashape files from the refined model
    img_out = out / "images"
    if img_out.exists():
        shutil.rmtree(img_out)
    shutil.copytree(stage / "images", img_out)
    final = export.collect(rec, names)
    times = {n: info["timestamps"][n] for n in names}
    q = qa.report(rec, names, times, out / "sfm", frontend="droid")
    summary = qa.summary_text(q)
    rep = em.write_folder(out, final, title=f"{out.name} (video2metashape: DROID poses + SfM refinement)",
                          summary=summary, notes=qa.NOTES)
    tm["export_qa_s"] = round(time.time() - t1, 1)
    stages = {}
    tf = out / "timings.txt"
    if tf.exists():
        for l in tf.read_text().split("\n"):
            if l.strip():
                k, v = l.split()
                stages[k + "_s"] = float(v)
    sr = out / "sfm" / "report.json"
    if sr.exists():
        stages.update({"sfm_" + k: v for k, v in json.loads(sr.read_text()).get("timing", {}).items()})
    stages.update(tm)
    q["timings_s"] = stages
    (out / "qa_report.json").write_text(json.dumps(q, indent=1))
    report = dict(pipeline="sfm -> droid -> hybrid", device=dev, frames=len(names), triangulation=tri,
                  pairs=st, intrinsics_refined=list(map(float, next(iter(rec.cameras.values())).params)),
                  qa=q, verify_export=rep, time_hybrid_s=round(time.time() - t0, 1))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("\n" + summary)
    print("timings (s):", json.dumps(stages))


if __name__ == "__main__":
    main()
