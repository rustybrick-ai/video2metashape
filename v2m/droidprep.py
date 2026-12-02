"""Prepare a DROID-SLAM input sequence from the video, with the SfM's self-calibrated intrinsics.

  python -m v2m.droidprep <video> <out_dir> [--fps 30]

Reads <out_dir>/sfm/report.json (intrinsics estimated by our SfM, so no
calibration file is needed) and writes <out_dir>/droid/seq/ in the slam_bench sequence
layout: rgb0/data/<t_ns>.jpg (upright, full resolution, at most --fps), rgb0/data.csv
and calib.yaml (pinhole + radtan k1, k2 from the SfM camera).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    K = json.loads((a.out_dir / "sfm" / "report.json").read_text())["intrinsics"]
    if "fx" not in K:  # older report format (RADIAL f)
        K.update(fx=K["f"], fy=K["f"], p1=0.0, p2=0.0)
    seq = a.out_dir / "droid" / "seq"
    img = seq / "rgb0" / "data"
    img.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(a.video))  # applies the rotation tag (upright frames, as in the SfM)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, last, k = [], -1e9, -1
    while True:
        ok, im = cap.read()
        if not ok:
            break
        k += 1
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or k / fps
        if t - last < 1.0 / a.fps - 0.25 / fps:
            continue
        last = t
        ns = int(round(t * 1e9))
        if im.shape[1] != K["width"] or im.shape[0] != K["height"]:
            raise SystemExit(f"frame size {im.shape[1]}x{im.shape[0]} != SfM camera {K['width']}x{K['height']}")
        cv2.imwrite(str(img / f"{ns}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(f"{ns},{ns}.jpg")
    cap.release()
    (seq / "rgb0" / "data.csv").write_text("#timestamp [ns],filename\n" + "\n".join(rows) + "\n")
    (seq / "calib.yaml").write_text(
        "camera:\n  model: pinhole\n  width: %d\n  height: %d\n  fx: %r\n  fy: %r\n  cx: %r\n  cy: %r\n"
        "  distortion_model: radtan\n  distortion: [%r, %r, %r, %r]\n  rate_hz: %r\n"
        % (K["width"], K["height"], K["fx"], K["fy"], K["cx"], K["cy"], K["k1"], K["k2"], K["p1"], K["p2"],
           min(a.fps, fps)))
    print(f"droidprep: {len(rows)} frames -> {seq}")


if __name__ == "__main__":
    main()
