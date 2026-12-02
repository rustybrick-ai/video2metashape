#!/bin/bash
# DROID-SLAM with intrinsics from our own SfM (no calib.yaml from the dataset), then the hybrid back-end.
#   tools/selfcal_droid.sh <slam_bench_dir> <seq> <v2m_out_dir> <eval_dir>
set -euo pipefail
SB=$(realpath "$1"); SEQ=$2; V2M=$(realpath "$3"); EV=$(realpath "$4")
HERE=$(realpath "$(dirname "$(realpath "$0")")/..")
until [ -f "$V2M/report.json" ]; do sleep 60; done   # wait for the SfM run
S=$HERE/test_out/seq_selfcal/$SEQ; mkdir -p "$S"
ln -sfn "$SB/data/seq/$SEQ/rgb0" "$S/rgb0"; [ -d "$SB/data/seq/$SEQ/cam0" ] && ln -sfn "$SB/data/seq/$SEQ/cam0" "$S/cam0"
python3 - "$V2M/report.json" "$S/calib.yaml" <<'PY'
import json, sys
K = json.load(open(sys.argv[1]))["intrinsics"]
if "fx" not in K:  # older report format (RADIAL f)
    K.update(fx=K["f"], fy=K["f"], p1=0.0, p2=0.0)
open(sys.argv[2], "w").write(
    "camera:\n  model: pinhole\n  width: %d\n  height: %d\n  fx: %r\n  fy: %r\n  cx: %r\n  cy: %r\n"
    "  distortion_model: radtan\n  distortion: [%r, %r, %r, %r]\n  rate_hz: 30.0\n"
    % (K["width"], K["height"], K["fx"], K["fy"], K["cx"], K["cy"], K["k1"], K["k2"], K["p1"], K["p2"]))
PY
R=$HERE/test_out/frontends/$SEQ/droidslam_selfcal/mono
[ -s "$R/traj.txt" ] || SLAMBENCH_CPUSET=24-31 "$SB/algos/droidslam/run.sh" mono "$S" "$R"
SEQ_DIR=$S RUN_DIR=$R "$HERE/tools/hybrid.sh" "$SB" "$SEQ" droidslam_selfcal "$EV"
mkdir -p "$EV/$SEQ/raw_droidslam_selfcal/mono"; cp "$R/traj.txt" "$EV/$SEQ/raw_droidslam_selfcal/mono/traj.txt"
