"""pycolmap reconstruction -> the shared Metashape exporter.

The writers, the verification and the Metashape script/README live in
v2m/export_metashape.py (also used by the SLAM benchmark); this
module only turns a pycolmap.Reconstruction into its data layout.
"""
from __future__ import annotations


import numpy as np

from . import export_metashape as em  # noqa: E402


def intrinsics(cam) -> dict:
    model = cam.model.name if hasattr(cam.model, "name") else str(cam.model)
    return em.K_from_colmap(model, cam.width, cam.height, cam.params)


def pose(img):
    T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    return np.asarray(T.rotation.matrix(), float), np.asarray(T.translation, float)


def collect(rec, names: list[str]) -> dict:
    """Plain numpy view of the reconstruction, cameras in `names` order."""
    by_name = {im.name: im for im in rec.images.values()}
    cams = {cid: intrinsics(c) for cid, c in rec.cameras.items()}
    if len(cams) != 1:
        raise ValueError("expected a single shared camera")
    K = next(iter(cams.values()))
    idx_of_id = {}
    poses = []
    for i, n in enumerate(names):
        im = by_name.get(n)
        if im is not None and im.has_pose:
            idx_of_id[im.image_id] = i
            poses.append(pose(im))
        else:
            poses.append(None)
    pids = sorted(rec.points3D.keys())
    xyz = np.array([rec.points3D[p].xyz for p in pids], float).reshape(-1, 3)
    rgb = np.array([rec.points3D[p].color for p in pids], np.uint8).reshape(-1, 3)
    tracks = []  # per point: list of (camera index, point2D index, u, v)
    for p in pids:
        tr = []
        for el in rec.points3D[p].track.elements:
            im = rec.images[el.image_id]
            u, v = im.points2D[el.point2D_idx].xy
            tr.append((idx_of_id[el.image_id], int(el.point2D_idx), float(u), float(v)))
        tracks.append(tr)
    return dict(K=K, names=names, poses=poses, xyz=xyz, rgb=rgb, tracks=tracks)
