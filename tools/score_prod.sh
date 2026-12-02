#!/bin/bash
# score a product run on ADVIO: tools/score_prod.sh <slam_bench> <seq> <out_dir> <variant> <eval_dir>
set -euo pipefail
SB=$(realpath "$1"); SEQ=$2; O=$(realpath "$3"); VAR=$4; EV=$(realpath "$5"); HERE=$(realpath "$(dirname "$0")")
MOV=$SB/data/advio/raw/$SEQ/iphone/frames.mov
FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$MOV" | awk -F/ '{print $1/$2}')
D=$EV/$SEQ/$VAR/mono; mkdir -p "$D"
docker run --rm --cpuset-cpus 24-31 -u "$(id -u):$(id -g)" -v "$HERE:/t:ro" -v "$O:/o:ro" -v "$D:/d" \
  -v "$SB/data/advio/raw/$SEQ/iphone/frames.csv:/stamps.csv:ro" --entrypoint python3 video2metashape:latest \
  /t/prod_to_eval.py /o /stamps.csv "$FPS" /d/traj.txt
"$SB/.venv/bin/python" -I "$HERE/../../slam_bench/tools/evaluate.py" "$EV" --seq-root "$SB/data/seq" --out /tmp/v2m_eval_$$ 2>/dev/null \
  | grep -E "^\| $SEQ \| $VAR " || true
rm -rf /tmp/v2m_eval_$$*
