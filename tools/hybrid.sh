#!/bin/bash
# hybrid back-end for a slam_bench run: pose-only export -> tie points (poses fixed) -> BA refine -> TUM
#   tools/hybrid.sh <slam_bench_dir> <seq> <algo> <eval_dir> [device]
# Writes <eval_dir>/<seq>/hybrid_<algo>/mono/{export/,traj.txt}. Reuses features/matches from
# another hybrid of the same sequence when the image list is identical.
set -euo pipefail
SB=$(realpath "$1"); SEQ=$2; ALGO=$3; EV=$(realpath "$4"); DEV=${5:-cuda}
HERE=$(dirname "$(realpath "$0")")/..
OUT=$EV/$SEQ/hybrid_$ALGO/mono
mkdir -p "$OUT"
if [ ! -f "$OUT/export/list.txt" ]; then
  rm -rf "$OUT/export"
  "$SB/.venv/bin/python" -I "$HERE/v2m/export_metashape.py" "${SEQ_DIR:-$SB/data/seq/$SEQ}" "${RUN_DIR:-$SB/results/$SEQ/$ALGO/mono}" "$OUT/export" ${EXPORT_ARGS:-} > "$OUT/export.log"
fi
if [ ! -d "$OUT/export/work_tiepoints" ]; then
  for other in "$EV/$SEQ"/hybrid_*/mono/export; do
    [ "$other" = "$OUT/export" ] && continue
    if [ -d "$other/work_tiepoints" ] && cmp -s "$other/list.txt" "$OUT/export/list.txt"; then
      mkdir -p "$OUT/export/work_tiepoints"
      cp "$other"/work_tiepoints/*.h5 "$other/work_tiepoints/pairs.txt" "$OUT/export/work_tiepoints/"
      echo "reusing features/matches from $other"; break
    fi
  done
fi
GPU=(); [ "$DEV" != cpu ] && GPU=(--gpus all)
docker run --rm --name "v2m_hyb_${SEQ}_$ALGO" "${GPU[@]}" --shm-size 8g --cpuset-cpus "${V2M_CPUSET:-24-31}" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/v2m:/opt/v2m/v2m:ro" -v "$HERE/tools:/opt/v2m/tools:ro" \
  -v "$OUT/export:/x" --entrypoint python3 video2metashape:latest -m v2m.tiepoints /x --device "$DEV" --refine \
  > "$OUT/hybrid.log" 2>&1
docker run --rm --cpuset-cpus "${V2M_CPUSET:-24-31}" -u "$(id -u):$(id -g)" -v "$HERE/tools:/t:ro" -v "$OUT:/o" \
  --entrypoint python3 video2metashape:latest /t/to_tum.py /o/export - /o/traj.txt --model /o/export/refined
