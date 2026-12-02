"""Independent checks of the exported camera files.

The Bundler file is parsed back from disk (no shared state with the writer),
every 3D point is projected with the Bundler camera model, and the result is
compared with (a) pycolmap's own projection of the same point through the
COLMAP camera, converted to Bundler image coordinates, and (b) the observed
keypoints stored in the Bundler file. The Agisoft XML is checked the same way
using Metashape's frame-camera model.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def read_bundler(out_path: Path, list_path: Path):
    names = [l.split()[0] for l in list_path.read_text().splitlines() if l.strip()]
    tok = [l for l in out_path.read_text().splitlines() if not l.startswith("#")]
    it = iter(" ".join(tok).split())
    nc, npnt = int(next(it)), int(next(it))
    cams = []
    for _ in range(nc):
        f, k1, k2 = (float(next(it)) for _ in range(3))
        R = np.array([float(next(it)) for _ in range(9)]).reshape(3, 3)
        t = np.array([float(next(it)) for _ in range(3)])
        cams.append(None if f == 0 else (f, k1, k2, R, t))
    pts = []
    for _ in range(npnt):
        X = np.array([float(next(it)) for _ in range(3)])
        [next(it) for _ in range(3)]  # colour
        n = int(next(it))
        views = []
        for _ in range(n):
            c, k = int(next(it)), int(next(it))
            views.append((c, k, float(next(it)), float(next(it))))
        pts.append((X, views))
    return names, cams, pts


def bundler_project(cam, X):
    f, k1, k2, R, t = cam
    P = R @ X + t
    p = -P[:2] / P[2]
    r2 = p @ p
    return f * (1 + k1 * r2 + k2 * r2 * r2) * p, P[2]


def check_bundler(out_path: Path, list_path: Path, rec, names_expected: list[str]) -> dict:
    names, cams, pts = read_bundler(out_path, list_path)
    assert names == names_expected, "list.txt order differs from the image list"
    by_name = {im.name: im for im in rec.images.values()}
    cam = next(iter(rec.cameras.values()))
    w2, h2 = cam.width / 2.0, cam.height / 2.0
    d_colmap, d_obs, behind = [], [], 0
    reg_b = sum(c is not None for c in cams)
    for X, views in pts:
        for ci, _, xb, yb in views:
            pb, zb = bundler_project(cams[ci], X)
            behind += zb >= 0  # Bundler: points in front have negative z
            im = by_name[names[ci]]
            T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            uv = np.asarray(cam.img_from_cam(np.asarray(T * X)[None]), float).reshape(-1)[:2]
            pc = np.array([uv[0] - w2, h2 - uv[1]])
            d_colmap.append(np.linalg.norm(pb - pc))
            d_obs.append(np.linalg.norm(pb - np.array([xb, yb])))
    d_colmap, d_obs = np.array(d_colmap), np.array(d_obs)
    return dict(cameras=len(cams), registered=reg_b, points=len(pts), observations=len(d_obs),
                bundler_vs_colmap_projection_px_max=float(d_colmap.max()),
                bundler_vs_colmap_projection_px_mean=float(d_colmap.mean()),
                bundler_reproj_error_px_mean=float(d_obs.mean()),
                points_behind_camera=int(behind))


def check_xml(xml_path: Path, rec, names: list[str]) -> dict:
    root = ET.parse(xml_path).getroot()
    cal = root.find(".//sensor/calibration")
    g = lambda k: float(cal.find(k).text) if cal.find(k) is not None else 0.0
    W, H = int(cal.find("resolution").get("width")), int(cal.find("resolution").get("height"))
    f, cx, cy, k1, k2 = g("f"), g("cx"), g("cy"), g("k1"), g("k2")
    T = {c.get("label"): np.array(c.find("transform").text.split(), float).reshape(4, 4)
         for c in root.iter("camera") if c.find("transform") is not None}
    by_label = {Path(im.name).stem: im for im in rec.images.values()}
    cam = next(iter(rec.cameras.values()))
    d = []
    for label, Tcw in T.items():
        im = by_label[label]
        Rwc, C = Tcw[:3, :3], Tcw[:3, 3]
        Tc = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        for p2 in im.points2D:
            if not p2.has_point3D():
                continue
            X = rec.points3D[p2.point3D_id].xyz
            x, y, z = Rwc.T @ (X - C)
            x, y = x / z, y / z
            r2 = x * x + y * y
            s = 1 + k1 * r2 + k2 * r2 * r2
            u, v = W / 2 + cx + f * x * s, H / 2 + cy + f * y * s
            uv = np.asarray(cam.img_from_cam(np.asarray(Tc * X)[None]), float).reshape(-1)[:2]
            d.append(np.hypot(u - uv[0], v - uv[1]))
    d = np.array(d)
    return dict(cameras_with_pose=len(T), observations=len(d),
                xml_vs_colmap_projection_px_max=float(d.max()) if len(d) else None)
