"""Tie points for poses that come from elsewhere (SLAM, LingBot-Map, ...).

  python -m v2m.tiepoints <export_dir> [--features aliked] [--refine] [--device auto|cuda|cpu]

<export_dir> is a folder written by slam_bench/tools/export_metashape.py
(images/, list.txt, cameras_agisoft.xml, intrinsics.json). Features and matches
come from hloc + LightGlue (sequential + MegaLoc pairs, as in video2metashape).
Points are triangulated with pycolmap.triangulate_points with the poses and the
intrinsics FIXED. The folder is then rewritten with these tracks, so bundle.out
carries tie points. The poses do not change.

--refine (hybrid initialisation): after triangulation, run bundle adjustment
(poses, points and the shared intrinsics), re-triangulate, and run bundle
adjustment again. The refined model goes to <export_dir>/refined/ (COLMAP
text). The export folder itself keeps the input poses.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("v2m")


def load_export(d: Path):
    from .export import em
    K = json.loads((d / "intrinsics.json").read_text())
    names = [l.strip() for l in (d / "list.txt").read_text().splitlines() if l.strip()]
    _, T = em.read_agisoft_xml(d / "cameras_agisoft.xml")
    poses = []
    for n in names:
        Tc = T.get(Path(n).stem)
        if Tc is None:
            poses.append(None)
        else:
            R = Tc[:3, :3].T
            poses.append((R, -R @ Tc[:3, 3]))
    return K, names, poses


def reference_model(K, names, poses, model_dir: Path):
    """COLMAP text model with the given poses, one OPENCV camera, no points."""
    import pycolmap
    from scipy.spatial.transform import Rotation

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text(
        f"1 OPENCV {K['width']} {K['height']} {K['fx']!r} {K['fy']!r} {K['cx']!r} {K['cy']!r} "
        f"{K['k1']!r} {K['k2']!r} {K['p1']!r} {K['p2']!r}\n")
    lines = []
    for i, (n, P) in enumerate(zip(names, poses)):
        if P is None:
            continue
        R, t = P
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        lines += [f"{i + 1} {w!r} {x!r} {y!r} {z!r} {t[0]!r} {t[1]!r} {t[2]!r} 1 {n}", ""]
    (model_dir / "images.txt").write_text("\n".join(lines) + "\n")
    (model_dir / "points3D.txt").write_text("")
    return pycolmap.Reconstruction(str(model_dir))


def triangulate(image_dir: Path, names, rec, work: Path, pairs, feats, matches, threads: int):
    import pycolmap
    from hloc.triangulation import (create_db_from_model, estimation_and_geometric_verification,
                                    import_features, import_matches)

    db = work / "database.db"
    ids = create_db_from_model(rec, db)
    with pycolmap.Database.open(db) as d:
        import_features(ids, d, feats)
        import_matches(ids, d, pairs, matches, None, False)
    # verify matches with their own two-view geometry: the given poses may be inaccurate
    estimation_and_geometric_verification(db, pairs, False)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    out = work / "triangulated"
    out.mkdir(exist_ok=True)
    return pycolmap.triangulate_points(rec, db, image_dir, out, options=opts, refine_intrinsics=False), db


def refine(rec, db: Path, image_dir: Path, work: Path, threads: int):
    """BA (poses + points + shared intrinsics), re-triangulate with the refined poses, BA again."""
    import pycolmap

    def ba(r):
        o = pycolmap.BundleAdjustmentOptions()
        o.refine_focal_length = True
        o.refine_extra_params = True
        o.refine_principal_point = False
        o.print_summary = False
        o.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY  # robust to wrong matches
        o.ceres.loss_function_scale = 1.0
        o.ceres.solver_options.num_threads = threads
        o.ceres.solver_options.max_num_iterations = 200
        pycolmap.bundle_adjustment(r, o)
        return r

    ba(rec)
    log.info("refine: after BA 1: %s", rec.summary().replace("\n", " | "))
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    out = work / "retriangulated"
    out.mkdir(exist_ok=True)
    rec = pycolmap.triangulate_points(rec, db, image_dir, out, options=opts, refine_intrinsics=False)
    ba(rec)
    log.info("refine: after BA 2: %s", rec.summary().replace("\n", " | "))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--features", choices=["aliked", "superpoint", "disk"], default="aliked")
    ap.add_argument("--seq-k", type=int, default=10)
    ap.add_argument("--retrieval-k", type=int, default=10)
    ap.add_argument("--loop-gap", type=int, default=30)
    ap.add_argument("--refine", action="store_true", help="hybrid: BA from the given poses -> refined/")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[v2m %(asctime)s] %(message)s", datefmt="%H:%M:%S")
    from .cli import setup_device
    threads = a.threads or len(os.sched_getaffinity(0))
    dev = setup_device(a.device, threads)
    t0 = time.time()
    from . import export, sfm

    d = a.export_dir.resolve()
    K, names, poses = load_export(d)
    work = d / "work_tiepoints"
    work.mkdir(exist_ok=True)
    pairs, feats, matches, st = sfm.extract_and_match(d / "images", names, work, a.features, a.seq_k,
                                                      a.retrieval_k, a.loop_gap)
    ref = reference_model(K, names, poses, work / "reference")
    rec, db = triangulate(d / "images", names, ref, work, pairs, feats, matches, threads)
    log.info("triangulated (poses fixed): %d points, mean reproj %.3f px", rec.num_points3D(),
             rec.compute_mean_reprojection_error())
    data = export.collect(rec, names)
    old_pc = None
    if (d / "sparse_points.ply").exists():
        old_pc = export.em.read_ply(d / "sparse_points.ply")
        if len(old_pc[0]) == 0:
            old_pc = None
    rep_path = d / "export_report.json"
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    shared = export.em.write_folder(d, data, title=f"{d.name} (poses: {rep.get('source', '?')})",
                                    summary=f"source: {rep.get('source', '?')}\ncameras: {len(names)}; "
                                            f"tie points: {rec.num_points3D()} triangulated by video2metashape "
                                            f"with the poses fixed ({a.features}+LightGlue)",
                                    point_cloud=old_pc)
    rep.update(shared, tiepoints=dict(features=a.features, points=rec.num_points3D(), device=dev,
                                      mean_reproj_px=rec.compute_mean_reprojection_error(), **st,
                                      time_s=round(time.time() - t0, 1)))
    if a.refine:
        r2 = refine(rec, db, d / "images", work, threads)
        (d / "refined").mkdir(exist_ok=True)
        r2.write_text(str(d / "refined"))
        rep["refined"] = dict(points=r2.num_points3D(), registered=r2.num_reg_images(),
                              mean_reproj_px=r2.compute_mean_reprojection_error(),
                              camera=list(map(float, next(iter(r2.cameras.values())).params)))
    rep_path.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("tiepoints", "refined") if k in rep}, indent=1))


if __name__ == "__main__":
    main()
