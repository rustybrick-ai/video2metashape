"""Automatic quality report for a reconstruction, so a bad result does not go unnoticed.

Flags (heuristics, no ground truth needed):
  * registered fraction < 0.95                    -> "incomplete"
  * more than one SfM model                        -> "fragmented" (SfM front-end)
  * speed-profile anomalies: 5 s windows whose median camera speed is < 0.33x or > 3x
    the walk's median speed                        -> "speed anomaly" (a real
    stop or run: check the video at that time)
  * a single step > 6x the median step             -> "suspected jump"
  * the path reversing direction over consecutive steps -> "suspected fold"
  * cross-check between two independent methods (DROID-SLAM vs our SfM): Sim3-align
    the SfM camera centres to the final ones; an RMS difference above 5% of the path
    length means they disagree                     -> "methods disagree"
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

NOTES = """
QUALITY (qa_report.json): read the flags before using the result. "speed
anomaly", "suspected fold" and "suspected jump" give video times. Check those parts of the video and of the
camera path in Metashape. "methods disagree" means DROID-SLAM and our SfM give
different shapes: treat the result with care and use more GCPs.
"""


def centres(rec, names):
    by = {im.name: im for im in rec.images.values()}
    out = {}
    for n in names:
        im = by.get(n)
        if im is not None and im.has_pose:
            T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            R, t = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
            out[n] = -R.T @ t
    return out


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, Dd = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(Dd.T @ S / len(src))
    E = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(sig) @ E) / (S ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def path_flags(t, C):
    flags = []
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    dt = np.maximum(np.diff(t), 1e-3)
    v = d / dt
    med_v, med_d = np.median(v), np.median(d)
    L = float(d.sum())
    for w0 in np.arange(t[0], t[-1] - 2.5, 5.0):
        m = (t[:-1] >= w0) & (t[:-1] < w0 + 5)
        if m.sum() >= 3:
            r = np.median(v[m]) / max(med_v, 1e-12)
            if r < 0.33 or r > 3.0:
                flags.append(dict(flag="speed anomaly (stop, or scale collapse)", t_s=round(float(w0), 1),
                                  speed_ratio=round(float(r), 2)))
    for i in np.where(d > 6 * med_d)[0]:
        flags.append(dict(flag="suspected jump", t_s=round(float(t[i]), 1), step_ratio=round(float(d[i] / med_d), 1)))
    D = np.diff(C, axis=0)
    for i in range(len(D) - 1):
        a, b = D[i], D[i + 1]
        if np.linalg.norm(a) > med_d and np.linalg.norm(b) > med_d and a @ b < -0.5 * np.linalg.norm(a) * np.linalg.norm(b):
            flags.append(dict(flag="suspected fold", t_s=round(float(t[i + 1]), 1)))
    return flags, L


def sfm_times(sfm_dir: Path):
    f = sfm_dir / "frames.csv"
    if not f.exists():
        return {}
    return {r["file"]: float(r["time_s"]) for r in csv.DictReader(open(f))}


def report(rec, names, times, sfm_dir: Path | None = None, frontend="sfm", n_models=1, model_sizes=None) -> dict:
    C = centres(rec, names)
    reg = [n for n in names if n in C]
    t = np.array([times[n] for n in reg])
    o = np.argsort(t)
    t, P = t[o], np.array([C[reg[i]] for i in o])
    q = dict(frontend=frontend, images=len(names), registered=len(reg),
             registered_fraction=round(len(reg) / max(1, len(names)), 3),
             points3D=rec.num_points3D(), mean_reproj_px=round(rec.compute_mean_reprojection_error(), 3),
             models=n_models, model_sizes=model_sizes or [len(reg)], flags=[])
    if q["registered_fraction"] < 0.95:
        q["flags"].append(dict(flag="incomplete", detail=f"{len(reg)}/{len(names)} images registered"))
    if n_models > 1:
        q["flags"].append(dict(flag="fragmented", detail=f"{n_models} models {model_sizes}; largest exported"))
    if len(P) >= 5:
        f, L = path_flags(t, P)
        q["flags"] += f
        q["path_length_units"] = round(L, 3)
    # cross-check with the independent SfM
    if frontend != "sfm" and sfm_dir is not None and (sfm_dir / "colmap" / "images.txt").exists():
        import pycolmap
        srec = pycolmap.Reconstruction(str(sfm_dir / "colmap"))
        st = sfm_times(sfm_dir)
        sC = centres(srec, list(st))
        ts = np.array(sorted(st[n] for n in sC))
        sP = np.array([sC[n] for n in sorted(sC, key=lambda n: st[n])])
        pairs = []
        for i, ti in enumerate(t):
            k = np.searchsorted(ts, ti)
            for kk in (k - 1, k):
                if 0 <= kk < len(ts) and abs(ts[kk] - ti) < 0.05:
                    pairs.append((i, kk))
                    break
        if len(pairs) >= 10:
            A = np.array([sP[k] for _, k in pairs])
            B = np.array([P[i] for i, _ in pairs])
            s, R, tr = umeyama(A, B)
            rms = float(np.sqrt(((s * A @ R.T + tr - B) ** 2).sum(1).mean()))
            rel = rms / max(q.get("path_length_units", 1e-9), 1e-9)
            q["crosscheck_sfm"] = dict(matched=len(pairs), rms_units=round(rms, 4), rms_pct_of_path=round(100 * rel, 2),
                                       sfm_registered=len(sC), sfm_images=len(st))
            if rel > 0.05:
                q["flags"].append(dict(flag="methods disagree",
                                       detail=f"DROID vs SfM camera paths differ by {100 * rel:.1f}% of the path"))
    q["verdict"] = "OK" if not q["flags"] else "CHECK (see flags)"
    return q


def summary_text(q: dict) -> str:
    s = [f"QA verdict           : {q['verdict']}",
         f"front-end            : {q['frontend']}",
         f"registered images    : {q['registered']} / {q['images']} ({100 * q['registered_fraction']:.1f}%)",
         f"models               : {q['models']} (sizes {q['model_sizes']})",
         f"3D points / reproj.  : {q['points3D']} / {q['mean_reproj_px']} px"]
    if "crosscheck_sfm" in q:
        c = q["crosscheck_sfm"]
        s.append(f"cross-check vs SfM   : {c['rms_pct_of_path']}% of path length RMS ({c['matched']} frames)")
    for f in q["flags"][:20]:
        s.append("FLAG: " + ", ".join(f"{k}={v}" for k, v in f.items()))
    if len(q["flags"]) > 20:
        s.append(f"... {len(q['flags']) - 20} more flags in qa_report.json")
    return "\n".join(s)
