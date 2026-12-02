#!/usr/bin/env python3
"""Export a trajectory or SfM run as a folder you can import into Agisoft Metashape.

  python3 -m v2m.export_metashape <seq_dir> <run_dir> <out_dir> [--every N | --keyframes | --min-dt S]
                      [--video frames.mov [--video-stamps frames.csv]] [--intrinsics auto|run|calib]

Inputs (run_dir), in this order of preference:
  * run_dir/colmap/{cameras,images,points3D}.txt plus run_dir/images/ (a COLMAP
    model, e.g. video2metashape): cameras, intrinsics and 2D-3D tracks are exported
    exactly. Here seq_dir may be "-".
  * run_dir/traj.txt (TUM, T_world_cam per timestamp, OpenCV optical camera
    frame: x right, y down, z forward), with run_dir/map.ply (optional point
    cloud in the trajectory frame) and run_dir/intrinsics.csv (optional,
    "timestamp_s,fx,fy,cx,cy,width,height" per frame, e.g. LingBot-Map). Without
    the intrinsics file, seq_dir/calib.yaml is used. Images are the frames whose
    timestamps are in traj.txt, taken from seq_dir/rgb0 (else cam0). With
    --video they are decoded from the video instead (row k of --video-stamps,
    default <video dir>/frames.csv, is the time of frame k), upright, at full
    resolution. By default the poses are thinned to one every --min-dt 0.4 s
    (about 2.5 fps). --every N keeps every Nth pose and --keyframes keeps all of them.

Output (out_dir): images/, cameras_agisoft.xml (one shared calibration and a
camera-to-world transform per camera), bundle.out + list.txt (Bundler v0.3, with
zero points for pose-only runs), sparse_points.ply (the tracks, or map.ply
downsampled), intrinsics.json, import_to_metashape.py, README.txt and
export_report.json (verification numbers).

Conventions
  OpenCV / COLMAP camera: X_cam = R X + t, x = X/Z, y = Y/Z, r^2 = x^2 + y^2,
    x' = x (1 + k1 r^2 + k2 r^4) + 2 p1 x y + p2 (r^2 + 2 x^2)
    y' = y (1 + k1 r^2 + k2 r^4) + p1 (r^2 + 2 y^2) + 2 p2 x y
    u = fx x' + cx,  v = fy y' + cy  (pixel-corner origin, centre of the top-left
    pixel at 0.5, as in COLMAP).
  Agisoft frame camera (XML): <transform> = camera-to-world 4x4 with the same
    camera axes, u = w/2 + cx + x'(f + b1) + y' b2, v = h/2 + cy + y' f, and
    tangential terms P1 (r^2 + 2x^2) + 2 P2 x y on x'. So f = fy, b1 = fx - fy,
    cx/cy are offsets from the image centre, P1 = OpenCV p2 and P2 = OpenCV p1.
  Bundler: X_b = R_b X + t_b with the camera looking down -Z, +Y up:
    R_b = D R, t_b = D t, D = diag(1, -1, -1). The image origin is at the centre
    with +y up. The model is f (1 + k1 r^2 + k2 r^4) only, so it is exact only when
    the principal point is at the centre, fx = fy and p1 = p2 = 0 (true for the
    video2metashape SfM camera). Otherwise use the XML, which the report flags.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

D = np.diag([1.0, -1.0, -1.0])
MAX_PLY_POINTS = 1_000_000


# --------------------------------------------------------------------------- math
def quat_to_R(qx, qy, qz, qw):
    q = np.array([qw, qx, qy, qz], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_angle_deg(Ra, Rb):
    # ||Ra - Rb||_F = 2 sqrt(2) sin(angle / 2): accurate for small angles (arccos is not)
    d = np.linalg.norm(Ra - Rb) / (2 * np.sqrt(2))
    return float(np.degrees(2 * np.arcsin(np.clip(d, 0, 1))))


def distort(K, x, y):
    r2 = x * x + y * y
    rad = 1 + K["k1"] * r2 + K["k2"] * r2 * r2
    xd = x * rad + 2 * K["p1"] * x * y + K["p2"] * (r2 + 2 * x * x)
    yd = y * rad + K["p1"] * (r2 + 2 * y * y) + 2 * K["p2"] * x * y
    return xd, yd


def project_opencv(K, R, t, X):
    P = X @ R.T + t
    xd, yd = distort(K, P[:, 0] / P[:, 2], P[:, 1] / P[:, 2])
    return np.stack([K["fx"] * xd + K["cx"], K["fy"] * yd + K["cy"]], 1)


# ------------------------------------------------------------------ data model
def make_K(width, height, fx, fy, cx, cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0, source=""):
    return dict(width=int(width), height=int(height), fx=float(fx), fy=float(fy), cx=float(cx),
                cy=float(cy), k1=float(k1), k2=float(k2), p1=float(p1), p2=float(p2), source=source)


def K_from_colmap(model, w, h, p):
    p = list(map(float, p))
    if model in ("SIMPLE_PINHOLE",):
        return make_K(w, h, p[0], p[0], p[1], p[2], source=model)
    if model == "PINHOLE":
        return make_K(w, h, p[0], p[1], p[2], p[3], source=model)
    if model == "SIMPLE_RADIAL":
        return make_K(w, h, p[0], p[0], p[1], p[2], p[3], source=model)
    if model == "RADIAL":
        return make_K(w, h, p[0], p[0], p[1], p[2], p[3], p[4], source=model)
    if model == "OPENCV":
        return make_K(w, h, *p[:8], source=model)
    raise ValueError(f"COLMAP camera model {model} not supported")


def bundler_exact(K, tol=1e-6):
    return (abs(K["cx"] - K["width"] / 2) < tol and abs(K["cy"] - K["height"] / 2) < tol
            and abs(K["fx"] - K["fy"]) < tol and K["p1"] == 0 and K["p2"] == 0)


# --------------------------------------------------------------------- writers
def write_bundler(data, out_path: Path, list_path: Path):
    """data: K, names, poses [(R, t) | None], xyz (N,3), rgb (N,3), tracks [[(cam, key, u, v)]]."""
    K = data["K"]
    w2, h2 = K["width"] / 2.0, K["height"] / 2.0
    f = 0.5 * (K["fx"] + K["fy"])
    lines = ["# Bundle file v0.3", f"{len(data['names'])} {len(data['xyz'])}"]
    for P in data["poses"]:
        if P is None:  # unregistered camera: all zeros (Bundler convention)
            lines += ["0 0 0"] * 5
            continue
        R, t = P
        Rb, tb = D @ R, D @ t
        lines.append(f"{f:.12g} {K['k1']:.12g} {K['k2']:.12g}")
        lines += [" ".join(f"{x:.15g}" for x in row) for row in Rb]
        lines.append(" ".join(f"{x:.15g}" for x in tb))
    for X, c, tr in zip(data["xyz"], data["rgb"], data["tracks"]):
        lines.append(" ".join(f"{x:.12g}" for x in X))
        lines.append(" ".join(str(int(x)) for x in c))
        lines.append(f"{len(tr)} " + " ".join(f"{ci} {ki} {u - w2:.6f} {h2 - v:.6f}"
                                              for ci, ki, u, v in tr))
    out_path.write_text("\n".join(lines) + "\n")
    list_path.write_text("".join(f"{n}\n" for n in data["names"]))


def write_agisoft_xml(data, path: Path):
    K = data["K"]
    reg = [i for i, P in enumerate(data["poses"]) if P is not None]
    cal = [f'          <resolution width="{K["width"]}" height="{K["height"]}"/>',
           f'          <f>{K["fy"]:.12g}</f>',
           f'          <cx>{K["cx"] - K["width"] / 2.0:.12g}</cx>',
           f'          <cy>{K["cy"] - K["height"] / 2.0:.12g}</cy>']
    if K["fx"] != K["fy"]:
        cal.append(f'          <b1>{K["fx"] - K["fy"]:.12g}</b1>')
    cal += [f'          <k1>{K["k1"]:.12g}</k1>', f'          <k2>{K["k2"]:.12g}</k2>']
    if K["p1"] or K["p2"]:
        cal += [f'          <p1>{K["p2"]:.12g}</p1>', f'          <p2>{K["p1"]:.12g}</p2>']
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<document version="1.5.0">',
           '  <chunk label="Chunk 1" enabled="true">',
           '    <sensors next_id="1">',
           '      <sensor id="0" label="camera" type="frame">',
           f'        <resolution width="{K["width"]}" height="{K["height"]}"/>',
           '        <property name="fixed" value="false"/>',
           '        <calibration type="frame" class="adjusted">', *cal,
           '        </calibration>',
           '      </sensor>',
           '    </sensors>',
           '    <components next_id="1" active_id="0">',
           '      <component id="0" label="Component 1">',
           '        <partition>',
           f'          <camera_ids>{" ".join(map(str, reg))}</camera_ids>',
           '        </partition>',
           '      </component>',
           '    </components>',
           f'    <cameras next_id="{len(data["names"])}" next_group_id="0">']
    for i, (n, P) in enumerate(zip(data["names"], data["poses"])):
        label = Path(n).stem
        if P is None:
            out.append(f'      <camera id="{i}" sensor_id="0" label="{label}"/>')
            continue
        R, t = P
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ t  # camera-to-world
        out.append(f'      <camera id="{i}" sensor_id="0" component_id="0" label="{label}">')
        out.append('        <transform>' + " ".join(f"{x:.15g}" for x in T.ravel()) + '</transform>')
        out.append('      </camera>')
    out += ['    </cameras>', '  </chunk>', '</document>']
    path.write_text("\n".join(out) + "\n")


def write_ply(xyz, rgb, path: Path):
    v = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    if len(xyz):
        v["x"], v["y"], v["z"] = np.asarray(xyz, np.float32).T
        v["red"], v["green"], v["blue"] = np.asarray(rgb, np.uint8).T
    hdr = ("ply\nformat binary_little_endian 1.0\n"
           f"element vertex {len(v)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(v.tobytes())


PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path: Path):
    """Vertices (xyz, rgb) of a PLY point cloud (ascii or binary, vertex element first)."""
    with open(path, "rb") as f:
        fmt, n, props = None, 0, []
        in_vertex = False
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, cnt = line.split()
                in_vertex = name == "vertex"
                if in_vertex:
                    n = int(cnt)
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError("list properties in the vertex element are not supported")
                props.append((parts[2], PLY_TYPES[parts[1]]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            arr = np.loadtxt(f, max_rows=n, ndmin=2)
            cols = {name: arr[:, i] for i, (name, _) in enumerate(props)}
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(name, end + t) for name, t in props])
            arr = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
            cols = {name: arr[name] for name, _ in props}
    xyz = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)
    if all(c in cols for c in ("red", "green", "blue")):
        rgb = np.stack([cols["red"], cols["green"], cols["blue"]], 1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 200, np.uint8)
    return xyz, rgb


def downsample(xyz, rgb, max_points=MAX_PLY_POINTS, seed=0):
    ok = np.all(np.isfinite(xyz), 1)
    xyz, rgb = xyz[ok], rgb[ok]
    if len(xyz) <= max_points:
        return xyz, rgb
    idx = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
    idx.sort()
    return xyz[idx], rgb[idx]


# --------------------------------------------------------------------- readers
def read_agisoft_xml(path: Path):
    root = ET.parse(path).getroot()
    cal = root.find(".//sensor/calibration")
    g = lambda k: float(cal.find(k).text) if cal.find(k) is not None else 0.0
    res = cal.find("resolution")
    calib = dict(width=int(res.get("width")), height=int(res.get("height")), f=g("f"), cx=g("cx"),
                 cy=g("cy"), b1=g("b1"), b2=g("b2"), k1=g("k1"), k2=g("k2"), k3=g("k3"),
                 p1=g("p1"), p2=g("p2"))
    T = {c.get("label"): np.array(c.find("transform").text.split(), float).reshape(4, 4)
         for c in root.iter("camera") if c.find("transform") is not None}
    return calib, T


def project_metashape(c, Tcw_inv, X):
    """Metashape frame-camera model; Tcw_inv = camera-to-world transform from the XML."""
    R, C = Tcw_inv[:3, :3], Tcw_inv[:3, 3]
    P = (X - C) @ R
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    r2 = x * x + y * y
    rad = 1 + c["k1"] * r2 + c["k2"] * r2 ** 2 + c["k3"] * r2 ** 3
    xd = x * rad + c["p1"] * (r2 + 2 * x * x) + 2 * c["p2"] * x * y
    yd = y * rad + c["p2"] * (r2 + 2 * y * y) + 2 * c["p1"] * x * y
    u = c["width"] / 2 + c["cx"] + xd * (c["f"] + c["b1"]) + yd * c["b2"]
    v = c["height"] / 2 + c["cy"] + yd * c["f"]
    return np.stack([u, v], 1)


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
        [next(it) for _ in range(3)]
        n = int(next(it))
        pts.append((X, [(int(next(it)), int(next(it)), float(next(it)), float(next(it)))
                        for _ in range(n)]))
    return names, cams, pts


def project_bundler(cam, X):
    f, k1, k2, R, t = cam
    P = X @ R.T + t
    p = -P[:, :2] / P[:, 2:3]
    r2 = (p * p).sum(1, keepdims=True)
    return f * (1 + k1 * r2 + k2 * r2 * r2) * p, P[:, 2]


# ---------------------------------------------------------------- verification
def verify(out: Path, data) -> dict:
    """Read the written files back and compare them with the source poses / projections."""
    K, names, poses = data["K"], data["names"], data["poses"]
    calib, T = read_agisoft_xml(out / "cameras_agisoft.xml")
    bnames, bcams, bpts = read_bundler(out / "bundle.out", out / "list.txt")
    assert bnames == names, "list.txt order differs"
    rep = dict(cameras=len(names), cameras_with_pose=sum(P is not None for P in poses),
               points=len(data["xyz"]), bundler_exact=bundler_exact(K))
    # poses: centres and orientations from the XML / Bundler vs the source
    dc, da, dcb, dab = [], [], [], []
    for n, P, bc in zip(names, poses, bcams):
        if P is None:
            assert Path(n).stem not in T and bc is None
            continue
        R, t = P
        C = -R.T @ t
        Tx = T[Path(n).stem]
        dc.append(np.linalg.norm(Tx[:3, 3] - C))
        da.append(rot_angle_deg(Tx[:3, :3], R.T))
        _, _, _, Rb, tb = bc
        Rcw = D @ Rb
        dcb.append(np.linalg.norm(-Rcw.T @ (D @ tb) - C))
        dab.append(rot_angle_deg(Rcw, R))
    rep.update(xml_centre_err_max=float(max(dc, default=0)), xml_angle_err_deg_max=float(max(da, default=0)),
               bundler_centre_err_max=float(max(dcb, default=0)),
               bundler_angle_err_deg_max=float(max(dab, default=0)))
    # projections: random points in front of every camera, XML model vs OpenCV model
    rng = np.random.default_rng(0)
    dx, db = [], []
    for n, P, bc in zip(names, poses, bcams):
        if P is None:
            continue
        R, t = P
        uv = np.stack([rng.uniform(0, K["width"], 200), rng.uniform(0, K["height"], 200)], 1)
        xn = np.stack([(uv[:, 0] - K["cx"]) / K["fx"], (uv[:, 1] - K["cy"]) / K["fy"]], 1) * 0.6
        Xc = np.concatenate([xn, np.ones((200, 1))], 1) * rng.uniform(1, 20, (200, 1))
        X = (Xc - t) @ R  # camera -> world
        ref = project_opencv(K, R, t, X)
        dx.append(np.abs(project_metashape(calib, T[Path(n).stem], X) - ref).max())
        pb, _ = project_bundler(bc, X)
        db.append(np.abs(pb - np.stack([ref[:, 0] - K["width"] / 2, K["height"] / 2 - ref[:, 1]], 1)).max())
    rep.update(xml_vs_opencv_projection_px_max=float(max(dx, default=0)),
               bundler_vs_opencv_projection_px_max=float(max(db, default=0)))
    # tracks (SfM runs): Bundler reprojection of its own points vs the source projection
    if bpts:
        Xs = np.array([X for X, views in bpts for _ in views])
        obs = np.array([(ci, xb, yb) for _, views in bpts for ci, _, xb, yb in views])
        ci = obs[:, 0].astype(int)
        dmax, err = 0.0, np.zeros(len(obs))
        for c in np.unique(ci):
            m = ci == c
            pb, _ = project_bundler(bcams[c], Xs[m])
            R, t = poses[c]
            ref = project_opencv(K, R, t, Xs[m])
            refb = np.stack([ref[:, 0] - K["width"] / 2, K["height"] / 2 - ref[:, 1]], 1)
            dmax = max(dmax, float(np.linalg.norm(pb - refb, axis=1).max()))
            err[m] = np.linalg.norm(pb - obs[m, 1:], axis=1)
        rep.update(bundler_tracks_vs_opencv_projection_px_max=dmax,
                   bundler_tracks_reproj_error_px_mean=float(err.mean()), observations=int(len(err)))
    return rep


# ------------------------------------------------------------------ input runs
def read_colmap_text(model_dir: Path):
    cams = {}
    for l in (model_dir / "cameras.txt").read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            p = l.split()
            cams[int(p[0])] = K_from_colmap(p[1], int(p[2]), int(p[3]), p[4:])
    lines = [l for l in (model_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    images = {}
    for a, b in zip(lines[0::2], lines[1::2]):
        p = a.split()
        iid = int(p[0])
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])))
        xy = np.array(b.split(), float).reshape(-1, 3) if b.strip() else np.zeros((0, 3))
        images[iid] = dict(R=quat_to_R(qx, qy, qz, qw), t=t, cam=int(p[8]), name=p[9], xy=xy[:, :2])
    pts = []
    for l in (model_dir / "points3D.txt").read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            p = l.split()
            tr = np.array(p[8:], int).reshape(-1, 2)
            pts.append((np.array(list(map(float, p[1:4]))), np.array(list(map(int, p[4:7]))), tr))
    return cams, images, pts


def from_colmap(model_dir: Path, names: list[str] | None = None):
    cams, images, pts = read_colmap_text(model_dir)
    if len(cams) != 1:
        raise ValueError("expected one shared camera in the COLMAP model")
    K = next(iter(cams.values()))
    by_name = {im["name"]: (iid, im) for iid, im in images.items()}
    names = names or sorted(by_name)
    idx = {by_name[n][0]: i for i, n in enumerate(names) if n in by_name}
    poses = [(by_name[n][1]["R"], by_name[n][1]["t"]) if n in by_name else None for n in names]
    xyz = np.array([p[0] for p in pts]).reshape(-1, 3)
    rgb = np.array([p[1] for p in pts], np.uint8).reshape(-1, 3)
    tracks = [[(idx[iid], int(k), *map(float, images[iid]["xy"][k])) for iid, k in p[2]] for p in pts]
    return dict(K=K, names=names, poses=poses, xyz=xyz, rgb=rgb, tracks=tracks)


def read_tum(path: Path):
    rows = []
    for l in path.read_text().splitlines():
        p = l.split()
        if len(p) >= 8 and not l.startswith("#"):
            rows.append([float(x) for x in p[:8]])
    rows.sort()
    return np.array(rows).reshape(-1, 8)


def read_calib_yaml(seq: Path):
    import yaml
    c = yaml.safe_load(open(seq / "calib.yaml"))["camera"]
    d = list(c.get("distortion") or [0, 0, 0, 0]) + [0, 0, 0, 0]
    if str(c.get("distortion_model", "none")).lower() not in ("radtan", "none"):
        raise ValueError(f"distortion model {c['distortion_model']} not supported")
    return make_K(c["width"], c["height"], c["fx"], c["fy"], c["cx"], c["cy"], *d[:4],
                  source="calib.yaml")


def read_run_intrinsics(path: Path, width: int, height: int, calib):
    """Per-frame pinhole intrinsics (timestamp_s,fx,fy,cx,cy[,width,height]) -> one shared K
    (median), rescaled to the image size, with the distortion of calib.yaml (LingBot-Map
    predicts K for images undistorted with calib.yaml's K, so its K applies to the raw
    images together with calib.yaml's distortion)."""
    rows = []
    for l in path.read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            rows.append([float(x) for x in l.replace(",", " ").split()])
    a = np.array(rows)
    s = 1.0
    if a.shape[1] >= 7:
        s = width / np.median(a[:, 5])
    fx, fy, cx, cy = (np.median(a[:, i]) * s for i in (1, 2, 3, 4))
    spread = {k: float(np.std(a[:, i] * s)) for k, i in (("fx", 1), ("fy", 2), ("cx", 3), ("cy", 4))}
    d = [calib[k] for k in ("k1", "k2", "p1", "p2")] if calib else [0, 0, 0, 0]
    return make_K(width, height, fx, fy, cx, cy, *d, source=f"{path.name} (median of {len(a)} frames)"
                  + (" + calib.yaml distortion" if calib else "")), spread


def select_poses(traj, every=None, keyframes=False, min_dt=0.4):
    if keyframes:
        return np.arange(len(traj))
    if every:
        return np.arange(0, len(traj), every)
    keep, last = [], -1e9
    for i, t in enumerate(traj[:, 0]):
        if t - last >= min_dt - 1e-6:
            keep.append(i)
            last = t
    return np.array(keep)


def seq_images(seq: Path):
    for cam in ("rgb0", "cam0"):
        f = seq / cam / "data.csv"
        if f.exists():
            rows = [l.split(",") for l in f.read_text().splitlines() if l and not l.startswith("#")]
            return cam, np.array([int(r[0]) for r in rows]) * 1e-9, [r[1].strip() for r in rows]
    raise FileNotFoundError(f"no rgb0/ or cam0/ in {seq}")


def images_from_video(video: Path, stamps_csv: Path, times, img_dir: Path, tol: float):
    import cv2
    st = np.array([float(l.split(",")[0]) for l in stamps_csv.read_text().splitlines()
                   if l.strip() and not l.startswith("#")])
    want = {}
    for i, t in enumerate(times):
        k = int(np.argmin(np.abs(st - t)))
        if abs(st[k] - t) <= tol:
            want.setdefault(k, []).append(i)
    names = [None] * len(times)
    cap = cv2.VideoCapture(str(video))  # applies the rotation tag: frames come out upright
    k = -1
    last = max(want) if want else -1
    while k < last:
        ok, img = cap.read()
        if not ok:
            break
        k += 1
        if k in want:
            name = f"{int(round(st[k] * 1e9))}.jpg"
            cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for i in want[k]:
                names[i] = name
    cap.release()
    return names


def from_trajectory(seq: Path, run: Path, out: Path, a) -> tuple[dict, dict]:
    traj = read_tum(run / "traj.txt")
    sel = select_poses(traj, a.every, a.keyframes, a.min_dt)
    traj = traj[sel]
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    info = dict(traj_poses_total=int(len(read_tum(run / "traj.txt"))), poses_selected=int(len(sel)))
    if a.video:
        stamps = Path(a.video_stamps) if a.video_stamps else Path(a.video).with_name("frames.csv")
        names = images_from_video(Path(a.video), stamps, traj[:, 0], img_dir, a.tol)
        info["image_source"] = f"{a.video} (stamps {stamps})"
    else:
        cam, ts, files = seq_images(seq)
        names = []
        for t in traj[:, 0]:
            k = int(np.argmin(np.abs(ts - t)))
            if abs(ts[k] - t) <= a.tol:
                src = seq / cam / "data" / files[k]
                if not (img_dir / files[k]).exists():
                    shutil.copy2(src, img_dir / files[k])
                names.append(files[k])
            else:
                names.append(None)
        info["image_source"] = str(seq / cam)
    ok = [i for i, n in enumerate(names) if n is not None]
    info["poses_without_image"] = len(names) - len(ok)
    traj, names = traj[ok], [names[i] for i in ok]
    # keep unique images (two poses can map to the same frame)
    uniq = {}
    for i, n in enumerate(names):
        uniq.setdefault(n, i)
    order = sorted(uniq.values())
    traj, names = traj[order], [names[i] for i in order]
    from PIL import Image
    with Image.open(img_dir / names[0]) as im:
        W, H = im.size
    calib = read_calib_yaml(seq) if seq != Path("-") and (seq / "calib.yaml").exists() else None
    intr_file = next((run / f for f in ("intrinsics.csv", "intrinsics.txt") if (run / f).exists()), None)
    if a.intrinsics in ("auto", "run") and intr_file is not None:
        K, spread = read_run_intrinsics(intr_file, W, H, calib)
        info["intrinsics_spread_px"] = spread
    elif calib is not None:
        K = calib
        if (K["width"], K["height"]) != (W, H):
            raise ValueError(f"calib.yaml is {K['width']}x{K['height']} but images are {W}x{H}")
    else:
        raise ValueError("no intrinsics: need seq_dir/calib.yaml or run_dir/intrinsics.csv")
    poses = []
    for row in traj:
        Rwc = quat_to_R(*row[4:8])
        R = Rwc.T
        poses.append((R, -R @ row[1:4]))
    xyz, rgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    if (run / "map.ply").exists():
        xyz, rgb = downsample(*read_ply(run / "map.ply"), a.max_points)
        info["map_points_written"] = int(len(xyz))
    info["timestamps"] = {n: float(t) for n, t in zip(names, traj[:, 0])}
    return dict(K=K, names=names, poses=poses, xyz=xyz, rgb=rgb, tracks=[]), info


# --------------------------------------------------------------- folder writer
def write_folder(out: Path, data, title: str, summary: str = "", notes: str = "",
                 point_cloud=None) -> dict:
    """Write everything except images/ (the caller puts the images there).
    point_cloud: optional (xyz, rgb) for sparse_points.ply when it differs from the tracks
    (e.g. a dense SLAM map: such points are NOT written to bundle.out)."""
    out.mkdir(parents=True, exist_ok=True)
    has_tracks = len(data["tracks"]) > 0
    bdata = data if has_tracks else dict(data, xyz=np.zeros((0, 3)), rgb=np.zeros((0, 3), np.uint8),
                                        tracks=[])
    write_bundler(bdata, out / "bundle.out", out / "list.txt")
    write_agisoft_xml(data, out / "cameras_agisoft.xml")
    pc = point_cloud if point_cloud is not None else (data["xyz"], data["rgb"])
    write_ply(pc[0], pc[1], out / "sparse_points.ply")
    K = data["K"]
    fmt = "bundler" if has_tracks else "xml"
    (out / "intrinsics.json").write_text(json.dumps(dict(
        K, camera_format=fmt, metashape_calibration=dict(
            f=K["fy"], cx=K["cx"] - K["width"] / 2, cy=K["cy"] - K["height"] / 2, b1=K["fx"] - K["fy"],
            k1=K["k1"], k2=K["k2"], p1=K["p2"], p2=K["p1"]),
        images=data["names"], registered=[n for n, P in zip(data["names"], data["poses"]) if P is not None]),
        indent=1))
    (out / "import_to_metashape.py").write_text(METASHAPE_SCRIPT)
    rep = verify(out, bdata)
    readme = README.format(title=title, summary=summary or "(see export_report.json)", notes=notes,
                           fmt=fmt, stem=out.name, points="tie points (2D-3D tracks)" if has_tracks
                           else "NO tie points (pose-only run)",
                           bundler_note="" if bundler_exact(K) else BUNDLER_APPROX)
    (out / "README.txt").write_text(readme)
    return rep


BUNDLER_APPROX = """
  NOTE: Bundler has one focal length, no principal point offset and no
  tangential distortion. This camera has fx != fy, an off-centre principal
  point or p1/p2, so the intrinsics in bundle.out are APPROXIMATE (the poses
  and the tie-point observations are exact). import_to_metashape.py sets the
  exact calibration from intrinsics.json right after the import. In the GUI,
  enter it in Tools > Camera Calibration, or import cameras_agisoft.xml after
  bundle.out (the XML is exact).
"""

README = """{title} -- Metashape import folder
====================================================================

{summary}

The cameras were solved by our pipeline. Metashape must take them as ALREADY
ALIGNED: do NOT run Workflow > Align Photos on this chunk. (Metashape's own
alignment fails on this kind of video, and Align Photos would replace the
imported poses.)

CONTENTS
  images/                 frames (full resolution, upright)
  bundle.out + list.txt   cameras + {points}, Bundler v0.3
  cameras_agisoft.xml     cameras + one shared calibration, Agisoft XML (exact, no tie points)
  sparse_points.ply       point cloud in the same frame as the cameras (may be empty)
  intrinsics.json         shared intrinsics (OpenCV convention + Metashape values)
  import_to_metashape.py  Metashape script: new project with photos, cameras, tie points
  export_report.json      export verification (files read back and compared)
{bundler_note}
SCALE AND FRAME: a monocular (video-only) result has ARBITRARY scale, position
and orientation. Clients set them with GCP markers in Metashape (below).
Visual-inertial and RGB-D results are metric, but their frame is still arbitrary.

IMPORT -- SCRIPT (camera format used: {fmt})
  Metashape: Tools > Run Script... > import_to_metashape.py
  This creates {stem}.psx in this folder with one chunk, the photos, the
  imported (aligned) cameras, one shared sensor with our calibration, and the
  tie points. It prints how many cameras are aligned and warns if that is
  not the number exported. NOTE: the script was written against the
  Metashape 2.x Python API but has NOT been run in Metashape by its author.
  If it fails, use the GUI steps below.

IMPORT -- GUI
  1. File > New. Workflow > Add Photos... > all files in images/, sorted by name.
  2. File > Import > Import Cameras... > "Bundler (*.out)" > bundle.out, with
     list.txt as the image list. This brings in the cameras AND our tie points.
     (Alternative without tie points: "Agisoft XML (*.xml)" > cameras_agisoft.xml.)
  3. CHECK: in the Photos/Workspace pane every exported camera has a green
     tick (aligned) right after the import, and Model view shows the cameras
     (and the tie points, for Bundler). Tools > Camera Calibration should show
     ONE camera group. If there are several, merge them, and enter the values
     from intrinsics.json ("metashape_calibration").
  4. Tie points, only if the chunk has none (XML import, or a pose-only run
     exported without tracks): Workflow > Match Photos (leave "Reset current
     alignment" unchecked), then Tools > Tie Points > Triangulate Tie Points.
     These steps keep the camera poses fixed. Never use Align Photos here.
  5. Georeferencing: place GCP markers on the photos (at least 3, preferably
     more, spread out), enter their coordinates and accuracy in the Reference
     pane, and set the coordinate system. Click Update Transform (this moves
     and scales the whole block, so the poses stay consistent). Optionally run
     Tools > Optimize Cameras afterwards, with marker accuracy set tight
     (e.g. 0.005-0.02 m) and tie point accuracy loose, so the GCPs dominate.
  6. Build Depth Maps / Point Cloud / Mesh from these aligned cameras.
{notes}"""

METASHAPE_SCRIPT = r'''# import_to_metashape.py -- run inside Agisoft Metashape (Tools > Run Script...)
# or headless:  metashape.sh -r import_to_metashape.py
#
# Generated by slam_bench/tools/export_metashape.py. Written against the
# Metashape 2.x Python API (with fallbacks for 1.x names). It has NOT been run
# in Metashape by its author; if a call fails, use the GUI steps in README.txt.
#
# The cameras are already solved: they are imported as aligned cameras, with one
# shared sensor carrying our calibration and (Bundler) our tie points. This
# script never runs Align Photos. Scale/frame of monocular results are
# arbitrary: set them with GCP markers (README.txt, step 5).
import json
import os
import sys

import Metashape

CAMERA_FORMAT = None             # None = as in intrinsics.json ("bundler" if we have tie points); "xml" / "bundler"
FIX_CALIBRATION = False          # True: keep our intrinsics fixed in a later Optimize Cameras
TRIANGULATE_IF_NO_TIEPOINTS = True   # no tie points after import: Match Photos + Triangulate Tie Points (poses fixed)
OPEN_IN_GUI = True               # GUI: offer to open the saved project when done


def here():
    for p in (globals().get("__file__"), sys.argv[0] if sys.argv else None):
        if p and os.path.isfile(p) and p.endswith(".py"):
            return os.path.dirname(os.path.abspath(p))
    d = Metashape.app.getExistingDirectory("Select the export folder (with images/ and intrinsics.json)")
    if not d:
        raise SystemExit("no folder selected")
    return d


def make_calib(K):
    m = K["metashape_calibration"]
    c = Metashape.Calibration()
    c.width, c.height = K["width"], K["height"]
    c.f, c.cx, c.cy, c.b1 = m["f"], m["cx"], m["cy"], m["b1"]
    c.k1, c.k2, c.p1, c.p2 = m["k1"], m["k2"], m["p1"], m["p2"]
    return c


def shared_sensor(chunk, K):
    """All cameras on one frame sensor whose (adjusted) calibration is ours."""
    sensor = chunk.sensors[0]
    for cam in chunk.cameras:
        if cam.sensor != sensor:
            cam.sensor = sensor
    extra = [s for s in chunk.sensors if s != sensor]
    if extra:
        chunk.remove(extra)
    sensor.type = Metashape.Sensor.Type.Frame
    sensor.label = "camera"
    calib = make_calib(K)
    sensor.user_calib = calib       # initial / reference calibration
    sensor.calibration = calib      # adjusted calibration = the one the aligned cameras use
    for attr in ("fixed_calibration", "fixed"):   # 2.x / 1.x name
        if hasattr(sensor, attr):
            setattr(sensor, attr, FIX_CALIBRATION)
            break


def import_cameras(chunk, root, fmt):
    if fmt == "xml":
        chunk.importCameras(os.path.join(root, "cameras_agisoft.xml"), format=Metashape.CamerasFormatXML)
        return
    out, lst = os.path.join(root, "bundle.out"), os.path.join(root, "list.txt")
    try:
        chunk.importCameras(out, format=Metashape.CamerasFormatBundler, image_list=lst,
                            load_image_list=True)
    except TypeError:  # older API: cameras are matched in chunk order (= list.txt order)
        chunk.importCameras(out, format=Metashape.CamerasFormatBundler)


def n_tie_points(chunk):
    tp = getattr(chunk, "tie_points", None) or getattr(chunk, "point_cloud", None)  # 2.x / 1.x
    try:
        return len(tp.points) if tp is not None else 0
    except Exception:
        return 0


def main():
    root = here()
    with open(os.path.join(root, "intrinsics.json")) as f:
        K = json.load(f)
    fmt = CAMERA_FORMAT or K.get("camera_format", "xml")
    names = [l.strip() for l in open(os.path.join(root, "list.txt")) if l.strip()]
    expected = len(K.get("registered", names))
    psx = os.path.join(root, os.path.basename(os.path.normpath(root)) + ".psx")
    gui_doc = None
    try:
        gui_doc = Metashape.app.document
    except Exception:
        pass
    # use the GUI document only if it is empty and unsaved; never touch an open project
    doc = gui_doc if (gui_doc is not None and len(gui_doc.chunks) == 0 and not gui_doc.path) \
        else Metashape.Document()
    chunk = doc.addChunk()
    chunk.label = os.path.basename(os.path.normpath(root))
    chunk.addPhotos([os.path.join(root, "images", n) for n in names])
    if len(chunk.cameras) != len(names):
        raise RuntimeError("added %d photos, expected %d" % (len(chunk.cameras), len(names)))
    shared_sensor(chunk, K)
    import_cameras(chunk, root, fmt)
    shared_sensor(chunk, K)   # the import may create per-camera sensors / Bundler-only intrinsics

    aligned = sum(1 for c in chunk.cameras if c.transform is not None)
    print("export_metashape: %d / %d cameras aligned after import (expected %d), format %s"
          % (aligned, len(chunk.cameras), expected, fmt))
    if aligned != expected:
        print("WARNING: aligned cameras (%d) != exported cameras with a pose (%d). Check the "
              "image list / photo order; do NOT fix it with Align Photos." % (aligned, expected))
    ntp = n_tie_points(chunk)
    print("export_metashape: %d tie points after import" % ntp)
    if ntp == 0 and TRIANGULATE_IF_NO_TIEPOINTS:
        # tie points for the FIXED imported poses (no Align Photos)
        chunk.matchPhotos(downscale=1, generic_preselection=True, reference_preselection=False,
                          keypoint_limit=40000, tiepoint_limit=4000, reset_matches=False)
        if hasattr(chunk, "triangulateTiePoints"):   # Metashape 2.x
            chunk.triangulateTiePoints()
        elif hasattr(chunk, "triangulatePoints"):    # 1.x
            chunk.triangulatePoints()
        print("export_metashape: %d tie points after Match Photos + Triangulate" % n_tie_points(chunk))
        aligned2 = sum(1 for c in chunk.cameras if c.transform is not None)
        if aligned2 != aligned:
            print("WARNING: aligned cameras changed from %d to %d" % (aligned, aligned2))
    doc.save(psx)
    print("export_metashape: saved", psx)
    if OPEN_IN_GUI and gui_doc is not None and doc is not gui_doc:
        try:
            if Metashape.app.getBool("Saved %s.\nOpen it now? (unsaved changes in the current "
                                     "project would be lost)" % psx):
                gui_doc.open(psx)
        except Exception:
            pass


main()
'''


# ------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq_dir", type=Path, help='sequence directory ("-" for COLMAP runs)')
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--every", type=int, help="keep every Nth pose of traj.txt")
    g.add_argument("--keyframes", action="store_true", help="keep all poses of traj.txt")
    g.add_argument("--min-dt", type=float, default=0.4, help="keep poses at least this far apart in s (default 0.4)")
    ap.add_argument("--video", help="decode images from this video instead of seq_dir/rgb0")
    ap.add_argument("--video-stamps", help="time of frame k in row k (default <video dir>/frames.csv)")
    ap.add_argument("--intrinsics", choices=["auto", "run", "calib"], default="auto",
                    help="auto: run_dir/intrinsics.csv if present, else calib.yaml")
    ap.add_argument("--tol", type=float, default=0.005, help="timestamp match tolerance, s (default 0.005)")
    ap.add_argument("--max-points", type=int, default=MAX_PLY_POINTS, help="downsample map.ply to this many points")
    ap.add_argument("--tiepoints", action="store_true",
                    help="pose-only runs: triangulate tie points with the poses FIXED (ALIKED + LightGlue + "
                         "pycolmap) in the video2metashape:latest Docker image, so bundle.out carries tracks")
    ap.add_argument("--tiepoints-device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="device for --tiepoints (cuda: docker --gpus all; env V2M_CPUSET pins CPUs)")
    a = ap.parse_args()
    out = a.out_dir
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True)
    colmap = a.run_dir / "colmap"
    if (colmap / "cameras.txt").exists():
        data = from_colmap(colmap)
        (out / "images").mkdir()
        for n in data["names"]:
            shutil.copy2(a.run_dir / "images" / n, out / "images" / n)
        info = dict(source=f"COLMAP model {colmap}")
        pc = None
    else:
        data, info = from_trajectory(a.seq_dir, a.run_dir, out, a)
        info["source"] = f"trajectory {a.run_dir / 'traj.txt'}"
        pc = (data["xyz"], data["rgb"])
        data = dict(data, xyz=np.zeros((0, 3)), rgb=np.zeros((0, 3), np.uint8), tracks=[])
    K = data["K"]
    summary = (f"source: {info['source']}\ncameras: {len(data['names'])} "
               f"({sum(P is not None for P in data['poses'])} with pose)\n"
               f"intrinsics ({K['source']}): fx={K['fx']:.2f} fy={K['fy']:.2f} cx={K['cx']:.2f} "
               f"cy={K['cy']:.2f} k1={K['k1']:.4f} k2={K['k2']:.4f} p1={K['p1']:.5f} p2={K['p2']:.5f}")
    rep = write_folder(out, data, title=a.run_dir.as_posix(), summary=summary, point_cloud=pc)
    info.pop("timestamps", None)
    rep = dict(info, **rep)
    (out / "export_report.json").write_text(json.dumps(rep, indent=1))
    if a.tiepoints and not data["tracks"]:
        run_tiepoints(out, a.tiepoints_device)
        rep = json.loads((out / "export_report.json").read_text())
    print(json.dumps(rep, indent=1))


def run_tiepoints(out: Path, device: str):
    import os
    import subprocess
    cmd = ["docker", "run", "--rm", "--shm-size", "8g", "-u", f"{os.getuid()}:{os.getgid()}",
           "-e", "HOME=/tmp", "-v", f"{out.resolve()}:/x",
           "-v", f"{Path(__file__).resolve().parent}:/opt/v2m/v2m:ro"]  # this checkout's v2m package
    if device != "cpu":
        cmd += ["--gpus", "all"]
    if os.environ.get("V2M_CPUSET"):
        cmd += ["--cpuset-cpus", os.environ["V2M_CPUSET"]]
    cmd += ["--entrypoint", "python3", os.environ.get("V2M_IMAGE", "video2metashape:latest"),
            "-m", "v2m.tiepoints", "/x", "--device", device]
    print("tie points:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
