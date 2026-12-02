#!/bin/bash
# Build video2metashape:latest from this folder. Extra arguments go to docker build.
# V2M_CPUSET pins the build to CPUs (legacy builder only).
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")
docker build -t "${V2M_IMAGE:-video2metashape:latest}" "$HERE" "$@"
