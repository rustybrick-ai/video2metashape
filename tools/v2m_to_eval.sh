#!/bin/bash
# v2m output folder -> <eval>/<seq>/<variant>/mono/{traj.txt,report.json}
#   tools/v2m_to_eval.sh <slam_bench> <seq> <v2m_out> <variant> <eval_dir>
set -euo pipefail
SB=$(realpath "$1"); SEQ=$2; O=$(realpath "$3"); VAR=$4; EV=$(realpath "$5"); HERE=$(realpath "$(dirname "$0")")
D=$EV/$SEQ/$VAR/mono; mkdir -p "$D"
docker run --rm --cpuset-cpus 24-31 -u "$(id -u):$(id -g)" -v "$HERE:/t:ro" -v "$O:/o:ro" -v "$D:/d" \
  -v "$SB/data/advio/raw/$SEQ/iphone/frames.csv:/stamps.csv:ro" --entrypoint python3 video2metashape:latest \
  /t/to_tum.py /o /stamps.csv /d/traj.txt
cp "$O/report.json" "$D/report.json"
