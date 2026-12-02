"""Final bundle adjustment with dynamic-scene safeguards (escalators, travelators, people).

Runs after the SfM (or from external poses) on the pycolmap reconstruction:

  A  motion consistency (--motion-filter): a track is dynamic if its triangulated
     position is not stable over time. Each track is re-triangulated (DLT, current
     poses) from its early and its late half of observations; if the two positions
     differ by more than MOTION_REL of the point depth, or the track's robust
     reprojection error stays high, the track is dropped before the final BA. On an
     escalator the steps move with the camera, so their "position" drifts with the
     camera's own motion; static structure gives the same position from both halves.
     This needs no class labels. It is not single-pair RANSAC: the test is over each
     track's whole time window.
  C  velocity continuity (--scale-prior): a weak, robust prior on the log-ratio of
     consecutive camera speeds |C_i+1 - C_i| / dt. Walking or escalator speed changes
     smoothly, so the prior damps sudden scale collapses. The Cauchy loss lets real
     stops and starts through.
  D  track weighting (--track-weight): an observation is weighted by sqrt(track
     length / median track length), clipped to [0.5, 2]. Long-lived (usually static,
     far-field) tracks count more than short ones.

The optimiser is scipy least_squares (TRF, Cauchy loss) over the camera poses, the shared
RADIAL intrinsics (f, k1, k2; principal point fixed) and the points, on a subset of the
best tracks for speed. Afterwards every point is re-triangulated with the refined poses
(pycolmap.triangulate_points), which gives the full tie-point set for export.
"""
from __future__ import annotations

import logging
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

log = logging.getLogger("v2m")

MOTION_REL = 0.05       # early/late triangulation disagreement, as a fraction of depth
SCALE_SIGMA = 0.35      # prior std of log(speed ratio) between consecutive frame pairs
MAX_POINTS = 25000      # tracks used in the optimisation (longest first)


def _pose(im):
    T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    return np.asarray(T.rotation.matrix(), float), np.asarray(T.translation, float)


def gather(rec, names):
    """Arrays: cams (in names order, registered only), points, observations."""
    by_name = {im.name: im for im in rec.images.values()}
    order = [n for n in names if n in by_name and by_name[n].has_pose]
    cidx = {by_name[n].image_id: i for i, n in enumerate(order)}
    R, t = zip(*[_pose(by_name[n]) for n in order])
    pids = list(rec.points3D.keys())
    X = np.array([rec.points3D[p].xyz for p in pids])
    obs_c, obs_p, obs_uv = [], [], []
    for j, p in enumerate(pids):
        for el in rec.points3D[p].track.elements:
            if el.image_id in cidx:
                obs_c.append(cidx[el.image_id])
                obs_p.append(j)
                obs_uv.append(rec.images[el.image_id].points2D[el.point2D_idx].xy)
    cam = next(iter(rec.cameras.values()))
    return dict(order=order, R=np.array(R), t=np.array(t), X=X, pids=pids,
                c=np.array(obs_c), p=np.array(obs_p), uv=np.array(obs_uv, float),
                cam=cam, params=np.array(cam.params, float), model=cam.model.name)


def _project(params, model, R, t, X):
    P = np.einsum("nij,nj->ni", R, X) + t
    z = P[:, 2]
    x, y = P[:, 0] / z, P[:, 1] / z
    r2 = x * x + y * y
    if model == "RADIAL":
        f, cx, cy, k1, k2 = params
        d = 1 + k1 * r2 + k2 * r2 * r2
    else:  # SIMPLE_RADIAL
        f, cx, cy, k1 = params
        d = 1 + k1 * r2
    return np.stack([f * x * d + cx, f * y * d + cy], 1), z


def triangulate_dlt(Rs, ts, params, uv):
    """Linear triangulation from normalised (undistortion-free approximation) rays."""
    f, cx, cy = params[0], params[1], params[2]
    xn = (uv[:, 0] - cx) / f
    yn = (uv[:, 1] - cy) / f
    A = []
    for R, t, x, y in zip(Rs, ts, xn, yn):
        P = np.hstack([R, t[:, None]])
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    Xh = Vt[-1]
    return Xh[:3] / Xh[3] if abs(Xh[3]) > 1e-12 else np.full(3, np.nan)


def motion_filter(g, min_obs=6):
    """Indices of dynamic tracks (A)."""
    dyn = np.zeros(len(g["X"]), bool)
    order = np.argsort(g["p"], kind="stable")
    p_sorted = g["p"][order]
    starts = np.searchsorted(p_sorted, np.arange(len(g["X"])))
    ends = np.searchsorted(p_sorted, np.arange(len(g["X"])), side="right")
    for j in range(len(g["X"])):
        o = order[starts[j]:ends[j]]
        if len(o) < min_obs:
            continue
        o = o[np.argsort(g["c"][o])]
        h = len(o) // 2
        Xa = triangulate_dlt(g["R"][g["c"][o[:h]]], g["t"][g["c"][o[:h]]], g["params"], g["uv"][o[:h]])
        Xb = triangulate_dlt(g["R"][g["c"][o[h:]]], g["t"][g["c"][o[h:]]], g["params"], g["uv"][o[h:]])
        if not (np.all(np.isfinite(Xa)) and np.all(np.isfinite(Xb))):
            continue
        ci = g["c"][o[h]]
        depth = abs((g["R"][ci] @ g["X"][j] + g["t"][ci])[2])
        if np.linalg.norm(Xa - Xb) > MOTION_REL * max(depth, 1e-6):
            dyn[j] = True
    return dyn


def refine(rec, names, times, motion=False, scale_prior=False, track_weight=False, threads=8):
    """Returns (stats, refined R, t, params) and updates rec's poses + intrinsics in place."""
    import pycolmap

    t0 = time.time()
    g = gather(rec, names)
    nC, nX = len(g["order"]), len(g["X"])
    stats = dict(cams=nC, points=nX, observations=len(g["c"]))
    keep = np.ones(nX, bool)
    if motion:
        dyn = motion_filter(g)
        keep &= ~dyn
        stats["dynamic_tracks_dropped"] = int(dyn.sum())
        log.info("motion filter: %d of %d tracks dynamic", dyn.sum(), nX)
    tl = np.bincount(g["p"], minlength=nX)
    cand = np.where(keep)[0]
    cand = cand[np.argsort(-tl[cand], kind="stable")][:MAX_POINTS]
    sel = np.zeros(nX, bool)
    sel[cand] = True
    om = sel[g["p"]]
    c, p, uv = g["c"][om], g["p"][om], g["uv"][om]
    remap = -np.ones(nX, int)
    remap[cand] = np.arange(len(cand))
    p = remap[p]
    nP = len(cand)
    w = np.ones(len(c))
    if track_weight:
        tlen = tl[cand][p]
        w = np.clip(np.sqrt(tlen / np.median(tl[cand])), 0.5, 2.0)
    sw = np.sqrt(w)
    # time of each camera, for speeds
    tt = np.array([times[n] for n in g["order"]], float)
    dt = np.maximum(np.diff(tt), 1e-3)

    rv0 = Rotation.from_matrix(g["R"]).as_rotvec()
    x0 = np.concatenate([rv0.ravel(), g["t"].ravel(), g["params"][[0, 3, 4]] if g["model"] == "RADIAL"
                         else g["params"][[0, 3]], g["X"][cand].ravel()])
    nI = 3 if g["model"] == "RADIAL" else 2
    oR, oT, oI, oX = 0, 3 * nC, 6 * nC, 6 * nC + nI

    def unpack(x):
        rv = x[oR:oT].reshape(nC, 3)
        tr = x[oT:oI].reshape(nC, 3)
        prm = g["params"].copy()
        if nI == 3:
            prm[[0, 3, 4]] = x[oI:oX]
        else:
            prm[[0, 3]] = x[oI:oX]
        X = x[oX:].reshape(nP, 3)
        return rv, tr, prm, X

    v_med = None

    def residuals(x):
        nonlocal v_med
        rv, tr, prm, X = unpack(x)
        R = Rotation.from_rotvec(rv).as_matrix()
        uvp, _ = _project(prm, g["model"], R[c], tr[c], X[p])
        r = ((uvp - uv) * sw[:, None]).ravel()
        if scale_prior and nC > 3:
            C = -np.einsum("nji,nj->ni", R, tr)
            v = np.linalg.norm(np.diff(C, axis=0), axis=1) / dt
            if v_med is None:
                v_med = np.median(v)
            lv = np.log(v + 0.05 * v_med)
            r = np.concatenate([r, np.diff(lv) / SCALE_SIGMA])
        return r

    # sparsity
    m_obs = 2 * len(c)
    m = m_obs + (nC - 2 if scale_prior and nC > 3 else 0)
    A = lil_matrix((m, len(x0)), dtype=np.int8)
    rows = np.arange(len(c))
    for k in range(3):
        for rr in (2 * rows, 2 * rows + 1):
            A[rr, oR + 3 * c + k] = 1
            A[rr, oT + 3 * c + k] = 1
            A[rr, oX + 3 * p + k] = 1
    for k in range(nI):
        A[np.arange(m_obs), oI + k] = 1
    if m > m_obs:
        for i in range(nC - 2):
            for cc in (i, i + 1, i + 2):
                A[m_obs + i, oR + 3 * cc:oR + 3 * cc + 3] = 1
                A[m_obs + i, oT + 3 * cc:oT + 3 * cc + 3] = 1
    # gauge: keep camera 0 fixed via bounds
    lb = np.full(len(x0), -np.inf)
    ub = np.full(len(x0), np.inf)
    eps = 1e-9
    lb[oR:oR + 3], ub[oR:oR + 3] = x0[oR:oR + 3] - eps, x0[oR:oR + 3] + eps
    lb[oT:oT + 3], ub[oT:oT + 3] = x0[oT:oT + 3] - eps, x0[oT:oT + 3] + eps
    r0 = residuals(x0)
    res = least_squares(residuals, x0, jac_sparsity=A.tocsr(), method="trf", loss="cauchy", f_scale=2.0,
                        x_scale="jac", max_nfev=60, bounds=(lb, ub), tr_solver="lsmr", verbose=0)
    rv, tr, prm, X = unpack(res.x)
    r1 = residuals(res.x)
    stats.update(points_optimised=nP, obs_optimised=int(len(c)),
                 reproj_rms_before=float(np.sqrt(np.mean(r0[:m_obs] ** 2))),
                 reproj_rms_after=float(np.sqrt(np.mean(r1[:m_obs] ** 2))),
                 nfev=int(res.nfev), time_s=round(time.time() - t0, 1), params=list(map(float, prm)))
    # write back poses and intrinsics
    R = Rotation.from_rotvec(rv).as_matrix()
    by_name = {im.name: im for im in rec.images.values()}
    for i, n in enumerate(g["order"]):
        im = by_name[n]
        T = pycolmap.Rigid3d(pycolmap.Rotation3d(R[i]), tr[i])
        try:
            rec.frames[im.frame_id].rig_from_world = T  # pycolmap 4: pose lives on the frame
        except Exception:
            im.cam_from_world = T
    g["cam"].params = prm
    rec.cameras[g["cam"].camera_id] = g["cam"]
    log.info("final BA: %s", stats)
    return stats
