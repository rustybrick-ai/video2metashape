"""Features, pairs, matching (hloc) and reconstruction (pycolmap)."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import h5py
import numpy as np

log = logging.getLogger("v2m")

FEATURES = {
    # ALIKED (BSD-3) + LightGlue (Apache-2.0): commercially usable weights.
    "aliked": dict(
        extract=dict(output="feats-aliked-n16-rmax1600",
                     model=dict(name="aliked", model_name="aliked-n16", max_num_keypoints=4096,
                                detection_threshold=0.01, nms_radius=2),
                     preprocessing=dict(grayscale=False, resize_max=1600)),
        match="aliked+lightglue"),
    # SuperPoint: Magic Leap weights, NON-COMMERCIAL research license.
    "superpoint": dict(
        extract=dict(output="feats-superpoint-n4096-rmax1600",
                     model=dict(name="superpoint", nms_radius=3, max_keypoints=4096),
                     preprocessing=dict(grayscale=True, resize_max=1600)),
        match="superpoint+lightglue"),
    # DISK (Apache-2.0 code; weights from the DISK authors) + LightGlue.
    "disk": dict(
        extract=dict(output="feats-disk-n4096-rmax1600",
                     model=dict(name="disk", max_keypoints=4096),
                     preprocessing=dict(grayscale=False, resize_max=1600)),
        match="disk+lightglue"),
}


def extract_and_match(image_dir: Path, names: list[str], work: Path, features: str,
                      seq_k: int, retrieval_k: int, loop_gap: int,
                      mask_people: bool = False, max_keypoints: int = 4096) -> tuple[Path, Path, Path, dict]:
    from hloc import extract_features, match_features

    work.mkdir(parents=True, exist_ok=True)
    stats = {}
    # 1. pairs: sequential neighbours + retrieval (loop closure)
    seq = set()
    for i in range(len(names)):
        for j in range(i + 1, min(len(names), i + 1 + seq_k)):
            seq.add((i, j))
    loops = set()
    if retrieval_k > 0 and len(names) > loop_gap + 1:
        gconf = extract_features.confs["megaloc"]
        gpath = extract_features.main(gconf, image_dir, work, image_list=names)
        with h5py.File(gpath, "r") as fd:
            desc = np.stack([fd[n]["global_descriptor"][()] for n in names]).astype(np.float32)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
        sim = desc @ desc.T
        idx = np.arange(len(names))
        sim[np.abs(idx[:, None] - idx[None]) <= loop_gap] = -np.inf  # loops only beyond the gap
        k = min(retrieval_k, len(names) - 1)
        for i in range(len(names)):
            for j in np.argsort(-sim[i])[:k]:
                if np.isfinite(sim[i, j]):
                    loops.add((min(i, j), max(i, j)))
        loops -= seq
    pairs_path = work / "pairs.txt"
    allpairs = sorted(seq | loops)
    pairs_path.write_text("".join(f"{names[i]} {names[j]}\n" for i, j in allpairs))
    stats.update(pairs_sequential=len(seq), pairs_retrieval=len(loops), pairs_total=len(allpairs))
    log.info("pairs: %d sequential (k=%d) + %d retrieval (MegaLoc top-%d) = %d",
             len(seq), seq_k, len(loops), retrieval_k, len(allpairs))

    # 2. local features + LightGlue
    import copy
    fconf = copy.deepcopy(FEATURES[features]["extract"])
    if max_keypoints != 4096:
        key = "max_num_keypoints" if features == "aliked" else "max_keypoints"
        fconf["model"][key] = max_keypoints
        fconf["output"] = fconf["output"].replace("4096", str(max_keypoints)) + f"-k{max_keypoints}"
    mconf = match_features.confs[FEATURES[features]["match"]]
    feat_path = extract_features.main(fconf, image_dir, work, image_list=names)
    tag = features
    if mask_people:
        from .mask import filter_features, person_masks
        person_masks(image_dir, names, work / "masks")
        masked = work / (fconf["output"] + "-nopeople.h5")
        if not masked.exists():
            stats.update(filter_features(feat_path, masked, names, work / "masks"))
        feat_path, tag = masked, features + "-nopeople"
    match_path = work / f"matches-{tag}-lightglue.h5"
    match_features.main(mconf, pairs_path, features=feat_path, matches=match_path)
    with h5py.File(feat_path, "r") as fd:
        nk = [fd[n]["keypoints"].shape[0] for n in names]
    stats["keypoints_mean"] = float(np.mean(nk))
    return pairs_path, feat_path, match_path, stats


def reconstruct(image_dir: Path, names: list[str], pairs: Path, feats: Path, matches: Path,
                sfm_dir: Path, camera_model: str, mapper: str, num_threads: int,
                use_gpu: bool, loop_gap: int = 0, loop_min_inliers: int = 0):
    """Returns (largest reconstruction, number of models, list of model sizes)."""
    import pycolmap
    from hloc.reconstruction import create_empty_db, get_image_ids, import_images
    from hloc.triangulation import (estimation_and_geometric_verification, import_features,
                                    import_matches)

    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    sfm_dir.mkdir(parents=True)
    db = sfm_dir / "database.db"
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO, sfm_dir / "colmap.LOG.")
    create_empty_db(db)
    # one camera shared by all frames; intrinsics refined by BA
    import_images(image_dir, db, pycolmap.CameraMode.SINGLE, names,
                  dict(camera_model=camera_model))
    ids = get_image_ids(db)
    with pycolmap.Database.open(db) as d:
        import_features(ids, d, feats)
        import_matches(ids, d, pairs, matches, None, False)
    estimation_and_geometric_verification(db, pairs, False)
    if loop_min_inliers > 0:
        drop_weak_loops(db, names, loop_gap, loop_min_inliers)

    models = sfm_dir / "models"
    models.mkdir()
    # pycolmap writes model k to models/<k> without creating missing parents: pre-create them
    for k in range(200):
        (models / str(k)).mkdir()
    if mapper == "incremental":
        opts = pycolmap.IncrementalPipelineOptions()
        opts.num_threads = num_threads
        _set_gpu(opts, use_gpu)
        recs = pycolmap.incremental_mapping(db, image_dir, models, options=opts)
    else:
        opts = pycolmap.GlobalPipelineOptions()
        opts.num_threads = num_threads
        _set_gpu(opts, use_gpu)
        recs = pycolmap.global_mapping(db, image_dir, models, options=opts)
    if not recs:
        return None, 0, []
    sizes = sorted((r.num_reg_images() for r in recs.values()), reverse=True)
    best = max(recs, key=lambda k: recs[k].num_reg_images())
    return recs[best], len(recs), sizes


def drop_weak_loops(db: Path, names: list[str], loop_gap: int, min_inliers: int):
    """Stricter loop verification: delete verified two-view geometries between frames
    more than loop_gap apart that have fewer than min_inliers inliers (repetitive
    storefronts give small, wrong inlier sets)."""
    import sqlite3

    con = sqlite3.connect(str(db))
    idx = {n: i for i, n in enumerate(names)}
    id2name = dict(con.execute("SELECT image_id, name FROM images"))
    MAXID = 2147483647
    drop, n_loop = [], 0
    for pid, rows in con.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall():
        b = pid % MAXID
        a = (pid - b) // MAXID
        if abs(idx[id2name[a]] - idx[id2name[b]]) > loop_gap:
            n_loop += 1
            if rows < min_inliers:
                drop.append(pid)
    con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop])
    con.commit()
    con.close()
    log.info("loop verification: dropped %d of %d verified loop pairs with < %d inliers",
             len(drop), n_loop, min_inliers)


def _set_gpu(opts, use_gpu: bool):
    """Enable the CUDA solvers (bundle adjustment / global positioning) where exposed."""
    for path in ("ba_use_gpu", "mapper.global_positioning.use_gpu"):
        *parents, leaf = path.split(".")
        obj = opts
        try:
            for p in parents:
                obj = getattr(obj, p)
            if hasattr(obj, leaf):
                setattr(obj, leaf, use_gpu)
        except AttributeError:
            continue
