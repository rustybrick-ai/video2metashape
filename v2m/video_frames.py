#!/usr/bin/env python3
"""Convert a .mov to .mp4 and extract frames with a target overlap.

Usage:
  video_frames.py input.mov [--out-dir DIR] [--overlap 0.8] [--format jpg]
                  [--max-gap-s 2.0] [--no-mp4] [--reencode]

1. MP4: written next to the input (input.mp4). The streams are copied when
   the codec fits in MP4 (H.264/HEVC + AAC: no quality loss, seconds to run);
   otherwise, or with --reencode, it is re-encoded as H.264 (CRF 18).
2. Frames: a frame is saved whenever its overlap with the LAST SAVED frame
   drops to the target (default 0.80 = 80 %). Overlap is measured from image
   content: ORB features are matched between the two frames, a RANSAC
   homography maps the saved frame into the current one, and overlap = the
   area of the current frame still covered by the saved frame. So slow
   camera motion saves few frames and fast motion saves many, keeping the
   overlap close to the target, which is what photogrammetry/SfM wants.
   - Among the frames just before the threshold is crossed, the sharpest one
     (variance of the Laplacian) is saved, to avoid motion blur.
   - If tracking is lost (too few matches), the frame is saved anyway.
   - --max-gap-s forces a frame at least this often even if the camera is
     still (set 0 to disable).
   - --overlap-mode symmetric (for walking forward through a space): a
     homography of forward motion maps the saved frame onto an area LARGER
     than the current frame, so the one-way overlap stays near 100 % and
     frames are only saved on time-out. Symmetric mode also measures how much
     of the saved frame is still covered by the current one (inverse
     homography) and uses the smaller of the two. Default: oneway (as before).
   - --min-gap-s: never save frames closer than this in time (0 = off).
   - --max-frames: stop after this many frames (e.g. a short self-calibration run).
   Frames come out upright: the phone's rotation tag is applied.
   A frames.csv lists file name, frame index, timestamp and measured overlap.

Requires: ffmpeg/ffprobe on PATH, Python with opencv-python and numpy.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_MATCHES = 25
WORK_WIDTH = 640  # overlap is measured on downscaled frames (speed)


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                          "-show_format", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def to_mp4(src: Path, dst: Path, reencode: bool) -> str:
    info = probe(src)
    codecs = {s["codec_type"]: s["codec_name"] for s in info["streams"]
              if s["codec_type"] in ("video", "audio")}
    copy_ok = codecs.get("video") in ("h264", "hevc") and codecs.get("audio") in (None, "aac", "mp3")
    if copy_ok and not reencode:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v", "-map", "0:a?",
               "-c", "copy", "-movflags", "+faststart"]
        if codecs["video"] == "hevc":
            cmd += ["-tag:v", "hvc1"]  # so QuickTime/iOS play HEVC in MP4
        how = "copied streams (no re-encode)"
    else:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v", "-map", "0:a?",
               "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"]
        how = "re-encoded to H.264"
    subprocess.run(cmd + [str(dst)], check=True)
    return how


def overlap(H: np.ndarray, w: int, h: int) -> float:
    """Fraction of the current frame covered by the saved frame warped by H."""
    # Rasterise the warped outline of the saved frame and count how much of
    # the current frame it covers. (cv2.intersectConvexConvex is unreliable
    # when the polygons share edges, i.e. exactly for near-identical frames.)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not np.all(np.isfinite(warped)) or not cv2.isContourConvex(warped.astype(np.float32)):
        return 0.0  # degenerate homography (folded / behind the camera)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(warped).astype(np.int32), 1)
    return float(mask.mean())


class Matcher:
    def __init__(self):
        self.orb = cv2.ORB_create(2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(self, gray):
        return self.orb.detectAndCompute(gray, None)

    def overlap(self, ref, cur, w, h, symmetric=False):
        (k1, d1), (k2, d2) = ref, cur
        if d1 is None or d2 is None or len(k1) < MIN_MATCHES or len(k2) < MIN_MATCHES:
            return None
        pairs = self.bf.knnMatch(d1, d2, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < MIN_MATCHES:
            return None
        a = np.float32([k1[m.queryIdx].pt for m in good])
        b = np.float32([k2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
        if H is None or inl.sum() < MIN_MATCHES:
            return None
        if symmetric:
            try:
                return min(overlap(H, w, h), overlap(np.linalg.inv(H), w, h))
            except np.linalg.LinAlgError:
                return None
        return overlap(H, w, h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--out-dir", type=Path, help="frames folder (default: <input>_frames/)")
    ap.add_argument("--overlap", type=float, default=0.80, help="target overlap 0-1 (default 0.8)")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg")
    ap.add_argument("--max-gap-s", type=float, default=2.0)
    ap.add_argument("--min-gap-s", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after saving this many frames (0 = all)")
    ap.add_argument("--overlap-mode", choices=["oneway", "symmetric"], default="oneway",
                    help="symmetric: for forward (walk-through) motion, see above")
    ap.add_argument("--no-mp4", action="store_true", help="skip writing the .mp4")
    ap.add_argument("--reencode", action="store_true", help="always re-encode the .mp4")
    args = ap.parse_args()
    src = args.input
    if not src.exists():
        sys.exit(f"not found: {src}")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    if not 0.0 < args.overlap < 1.0:
        sys.exit("--overlap must be between 0 and 1")

    if not args.no_mp4:
        dst = src.with_suffix(".mp4")
        if dst.resolve() == src.resolve():
            sys.exit("input is already .mp4; use --no-mp4")
        print(f"mp4: {dst} ({to_mp4(src, dst, args.reencode)})")

    out = args.out_dir or src.with_name(src.stem + "_frames")
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))  # OpenCV applies the rotation tag: frames come out upright
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    matcher = Matcher()

    saved = []
    ref_feat = None          # features of the last saved frame
    last_saved_t = -1e9
    cands = []               # recent frames still above the overlap target: (sharpness, idx, t, img, feat, ov)
    idx = -1

    def save(img, i, t, ov):
        name = f"frame_{len(saved):05d}.{args.format}"
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if args.format == "jpg" else []
        cv2.imwrite(str(out / name), img, params)
        saved.append((name, i, round(t, 3), "" if ov is None else round(ov, 3)))

    while True:
        if args.max_frames and len(saved) >= args.max_frames:
            break
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or idx / fps
        h0, w0 = img.shape[:2]
        s = WORK_WIDTH / w0
        small = cv2.resize(img, (WORK_WIDTH, int(round(h0 * s)))) if w0 > WORK_WIDTH else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        feat = matcher.features(gray)
        h, w = gray.shape

        if ref_feat is None:  # first frame
            save(img, idx, t, None)
            ref_feat, last_saved_t = feat, t
            continue
        ov = matcher.overlap(ref_feat, feat, w, h, args.overlap_mode == "symmetric")
        timed_out = args.max_gap_s > 0 and t - last_saved_t >= args.max_gap_s
        if args.min_gap_s > 0 and t - last_saved_t < args.min_gap_s and not timed_out:
            continue
        if ov is not None and ov > args.overlap and not timed_out:
            cands.append((sharp, idx, t, img, feat, ov))
            cands = cands[-max(1, int(fps // 3)):]  # look back at most ~1/3 s for a sharper frame
            continue
        # Overlap reached the target (or tracking lost / time-out): save the
        # sharpest of the recent candidates, or this frame if there are none.
        # Only frames already close to the target (within 5 points) qualify,
        # so choosing a sharper one does not push the overlap far above it.
        near = [c for c in cands if c[5] <= args.overlap + 0.05]
        if near and ov is not None and not timed_out:
            best = max(near, key=lambda c: c[0])
            if best[0] > 1.25 * sharp:  # clearly sharper than the threshold frame
                _, bi, bt, bimg, bfeat, bov = best
                save(bimg, bi, bt, bov)
                ref_feat, last_saved_t = bfeat, bt
                cands = []
                # The current frame may already be below target w.r.t. the new reference;
                # it will be evaluated against it on the next frames.
                continue
        save(img, idx, t, ov)
        ref_feat, last_saved_t = feat, t
        cands = []
    cap.release()

    with open(out / "frames.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "video_frame", "time_s", "overlap_with_previous"])
        wr.writerows(saved)
    ovs = [r[3] for r in saved if r[3] != ""]
    print(f"frames: {len(saved)} of {idx + 1} saved to {out}")
    if ovs:
        print(f"overlap with previous saved frame: median {np.median(ovs):.2f}, "
              f"min {min(ovs):.2f}, max {max(ovs):.2f} (target {args.overlap:.2f})")


if __name__ == "__main__":
    main()
