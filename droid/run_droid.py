#!/usr/bin/env python3
"""slam_bench entry point for DROID-SLAM (runs inside slambench/droidslam).

usage: run_droid.py <mode> <seq_dir> <out_dir>
  mode: mono | rgbd     (others -> exit 3)

Reads the common sequence layout (see FORMAT.md), undistorts radtan images,
resizes to DROID's demo resolution (area ~= 384x512, dims multiple of 8),
scales the intrinsics accordingly, runs DROID-SLAM headless incl. the final
global BA (droid.terminate) and writes the full per-frame camera-to-world
trajectory as TUM <out_dir>/traj.txt (timestamps in seconds).
"""
import csv
import os
import sys
import time

sys.path.insert(0, "/opt/DROID-SLAM/droid_slam")

import cv2
import numpy as np
import torch
import yaml

SUPPORTED = ("mono", "rgbd")
TARGET_FPS = 30.0
WEIGHTS = "/opt/DROID-SLAM/droid.pth"
EXPORT_MAP = os.environ.get("DROID_MAP", "1") == "1"   # dense map.ply (needs upsampled disparities)


def log(*a):
    print("[run_droid]", *a, flush=True)


def read_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if not r or r[0].strip().startswith("#"):
                continue
            rows.append((int(r[0].strip()), r[1].strip()))
    rows.sort()
    return rows


def env_float(name, default):
    return float(os.environ.get(name, default))


@torch.no_grad()
def export_map(video, path, step=2, filter_thresh=0.02, filter_count=2, max_depth_factor=4.0):
    """Dense point cloud from the final keyframe depths, in the traj.txt world frame.

    Same multi-view consistency filter as DROID's own visualiser
    (droid_backends.depth_filter on the 1/8-res disparities, count >= 2 and
    disp > 0.25 * mean), plus a depth cap of 4x the median keyframe depth, applied to the upsampled full-res disparities
    sampled every `step` pixels, then voxel de-duplicated (voxel = median
    depth / 200). Units: metres in rgbd mode, arbitrary (= traj scale) in mono.
    """
    import droid_backends
    from lietorch import SE3

    t = video.counter.value
    poses = video.poses[:t].contiguous()           # T_cam_world
    disps = video.disps[:t].contiguous()
    K8 = video.intrinsics[0].contiguous()          # 1/8-res intrinsics
    index = torch.arange(t, device=disps.device)
    thresh = filter_thresh * torch.ones_like(disps.mean(dim=[1, 2]))
    counts = droid_backends.depth_filter(poses, disps, K8, index, thresh)
    mask8 = (counts >= filter_count) & (disps > 0.25 * disps.mean())

    # robust scene depth scale; points further than MAX_DEPTH_FACTOR x median depth are dropped
    med = float(torch.median(1.0 / disps[mask8].float())) if mask8.any() else 1.0
    min_disp = 1.0 / (max_depth_factor * med)

    Kf = K8 * 8.0 / step
    Twc = SE3(poses).inv().data.contiguous()
    pts_all, clr_all = [], []
    for a in range(0, t, 64):
        b = min(t, a + 64)
        dup = video.disps_up[a:b, ::step, ::step].contiguous()
        h, w = dup.shape[-2:]
        yy = (torch.arange(h, device=dup.device) * step) // 8
        xx = (torch.arange(w, device=dup.device) * step) // 8
        m = mask8[a:b][:, yy][:, :, xx] & (dup > min_disp)
        pts = droid_backends.iproj(Twc[a:b].contiguous(), dup, Kf)  # [n,h,w,3]
        clr = video.images[a:b, :, ::step, ::step][:, [2, 1, 0]].permute(0, 2, 3, 1)
        pts_all.append(pts[m].float().cpu())
        clr_all.append(clr[m].cpu())
    P = torch.cat(pts_all).numpy()
    C = torch.cat(clr_all).numpy().astype(np.uint8)
    ok = np.isfinite(P).all(1)
    P, C = P[ok], C[ok]
    if len(P):
        vox = max(med / 200.0, 1e-6)
        key = np.floor((P - P.min(0)) / vox).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        P, C = P[keep], C[keep]
    vert = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vert["x"], vert["y"], vert["z"] = P[:, 0], P[:, 1], P[:, 2]
    vert["red"], vert["green"], vert["blue"] = C[:, 0], C[:, 1], C[:, 2]
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(vert.tobytes())
    return int(len(P))


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    mode, seq, out = sys.argv[1:4]
    if mode not in SUPPORTED:
        log(f"unsupported mode '{mode}' (supported: {SUPPORTED})")
        return 3

    calib = yaml.safe_load(open(os.path.join(seq, "calib.yaml")))
    cam = calib["camera"]
    fx, fy, cx, cy = (float(cam[k]) for k in ("fx", "fy", "cx", "cy"))
    w0, h0 = int(cam["width"]), int(cam["height"])
    dist = np.array(cam.get("distortion") or [0, 0, 0, 0], dtype=np.float64)
    dmodel = str(cam.get("distortion_model", "none")).lower()
    if dmodel == "none":
        dist = np.zeros(4)
    elif dmodel != "radtan":
        log(f"unsupported distortion model {dmodel}")
        return 4

    # colour if available (DROID is trained on RGB), else grayscale cam0
    img_dir = "rgb0" if os.path.exists(os.path.join(seq, "rgb0", "data.csv")) else "cam0"
    frames = read_csv(os.path.join(seq, img_dir, "data.csv"))
    ts_all = np.array([t for t, _ in frames], dtype=np.int64)

    # frame-rate: subsample to <= ~30 fps
    dt = np.median(np.diff(ts_all)) * 1e-9 if len(ts_all) > 1 else 1.0 / TARGET_FPS
    rate = 1.0 / dt
    stride = int(os.environ.get("DROID_STRIDE", 0)) or max(1, int(round(rate / TARGET_FPS)))
    frames = frames[::stride]
    log(f"images from {img_dir}: {len(ts_all)} frames, measured {rate:.2f} Hz, stride {stride} "
        f"-> {len(frames)} frames processed")

    # depth association (nearest timestamp within half a frame period)
    depth_files = None
    if mode == "rgbd":
        dcsv = os.path.join(seq, "depth0", "data.csv")
        if not os.path.exists(dcsv):
            log("rgbd mode requested but depth0/ missing")
            return 3
        dscale = float(calib.get("depth", {}).get("scale", 1000.0))
        drows = read_csv(dcsv)
        dts = np.array([t for t, _ in drows], dtype=np.int64)
        tol = int(0.5 * dt * stride * 1e9)
        depth_files = []
        n_ok = 0
        for t, _ in frames:
            i = int(np.searchsorted(dts, t))
            cands = [j for j in (i - 1, i) if 0 <= j < len(dts)]
            j = min(cands, key=lambda j: abs(dts[j] - t))
            if abs(dts[j] - t) <= tol:
                depth_files.append(os.path.join(seq, "depth0", "data", drows[j][1]))
                n_ok += 1
            else:
                depth_files.append(None)
        log(f"depth: {len(drows)} maps, scale {dscale}, associated {n_ok}/{len(frames)} frames (tol {tol/1e6:.1f} ms)")

    # undistortion maps (same K, as in DROID's demo.py) and target size
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w0, h0), cv2.CV_32FC1)
    area = float(os.environ.get("DROID_AREA", 384 * 512))
    h1 = int(h0 * np.sqrt(area / (h0 * w0)))
    w1 = int(w0 * np.sqrt(area / (h0 * w0)))
    hc, wc = h1 - h1 % 8, w1 - w1 % 8
    intr = torch.as_tensor([fx * w1 / w0, fy * h1 / h0, cx * w1 / w0, cy * h1 / h0], dtype=torch.float)
    log(f"input {w0}x{h0} -> resized {w1}x{h1} -> cropped {wc}x{hc}; intrinsics {intr.tolist()}")

    def load_image(path):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            raise RuntimeError(f"cannot read {path}")
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        elif im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
        if im.shape[1] != w0 or im.shape[0] != h0:
            raise RuntimeError(f"{path}: size {im.shape[1]}x{im.shape[0]} != calib {w0}x{h0}")
        im = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
        im = cv2.resize(im, (w1, h1), interpolation=cv2.INTER_AREA)[:hc, :wc]
        return torch.as_tensor(im).permute(2, 0, 1)[None]

    def load_depth(path):
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if d is None:
            raise RuntimeError(f"cannot read {path}")
        d = d.astype(np.float32) / dscale
        d = cv2.remap(d, m1, m2, cv2.INTER_NEAREST)
        d = cv2.resize(d, (w1, h1), interpolation=cv2.INTER_NEAREST)[:hc, :wc]
        d[~np.isfinite(d)] = 0
        return torch.as_tensor(d)

    def stream():
        for i, (t, fn) in enumerate(frames):
            yield i, load_image(os.path.join(seq, img_dir, "data", fn)), intr.clone()

    # DROID arguments (demo.py defaults; one config for every dataset)
    from argparse import Namespace
    buf_max = int(os.environ.get("DROID_BUFFER_MAX", 2048))
    args = Namespace(
        weights=WEIGHTS, buffer=min(len(frames) + 32, buf_max), image_size=[hc, wc],
        disable_vis=True, stereo=False, upsample=EXPORT_MAP, asynchronous=False,
        frontend_device="cuda", backend_device="cuda",
        beta=env_float("DROID_BETA", 0.3),
        filter_thresh=env_float("DROID_FILTER_THRESH", 2.4),
        warmup=int(env_float("DROID_WARMUP", 8)),
        keyframe_thresh=env_float("DROID_KEYFRAME_THRESH", 4.0),
        frontend_thresh=env_float("DROID_FRONTEND_THRESH", 16.0),
        frontend_window=25, frontend_radius=2, frontend_nms=1,
        backend_thresh=env_float("DROID_BACKEND_THRESH", 22.0),
        backend_radius=2, backend_nms=3,
        motion_damping=0.5,
    )
    log("args:", vars(args))

    torch.multiprocessing.set_start_method("spawn")
    from droid import Droid

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    droid = Droid(args)
    for i, image, intrinsics in stream():
        depth = None
        if depth_files is not None and depth_files[i] is not None:
            depth = load_depth(depth_files[i])
        droid.track(i, image, depth=depth, intrinsics=intrinsics)
        if i % 100 == 0:
            log(f"frame {i}/{len(frames)} keyframes {droid.video.counter.value} "
                f"({time.time() - t_start:.1f}s)")
    n_kf = droid.video.counter.value
    log(f"tracking done: {len(frames)} frames, {n_kf} keyframes, {time.time() - t_start:.1f}s; global BA ...")
    traj = droid.terminate(stream())  # [N,7] tx ty tz qx qy qz qw, camera-to-world
    t_total = time.time() - t_start
    log(f"terminate done, total SLAM time {t_total:.1f}s")

    assert traj.shape[0] == len(frames), (traj.shape, len(frames))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "traj.txt"), "w") as f:
        for (t, _), p in zip(frames, traj):
            f.write(f"{t // 1_000_000_000}.{t % 1_000_000_000:09d} " + " ".join(f"{v:.9f}" for v in p) + "\n")

    n_map = None
    if EXPORT_MAP:
        tm = time.time()
        n_map = export_map(droid.video, os.path.join(out, "map.ply"))
        log(f"map.ply: {n_map} points ({time.time() - tm:.1f}s)")

    peak = torch.cuda.max_memory_allocated() / 2**20
    with open(os.path.join(out, "algo_meta.yaml"), "w") as f:
        yaml.safe_dump({
            "image_source": img_dir, "input_size": [w0, h0], "proc_size": [wc, hc],
            "source_rate_hz": float(rate), "stride": stride, "frames_processed": len(frames),
            "keyframes": int(n_kf), "slam_time_s": float(t_total), "map_points": n_map,
            "torch_peak_gpu_mem_mib": float(peak),
        }, f, sort_keys=False)
    log(f"wrote {len(frames)} poses; torch peak GPU memory {peak:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
