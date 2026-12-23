#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
if [[ $# == 0 ]]; then
  entry=(/src/scripts/internal/check_cpu.py)
elif [[ $# == 2 && $1 == --tp && $2 =~ ^(1|2|4|8)$ ]]; then
  entry=(/src/scripts/internal/check_tp.py "$2")
else
  echo "Usage: $0 [--tp 1|2|4|8]" >&2
  exit 2
fi
check_pinned_image
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,size=512m --memory=2g --memory-swap=2g --cpus=2 \
  --pids-limit=256 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/vllm_ascend:/src/vllm_ascend:ro" -v "$PWD/scripts:/src/scripts:ro" \
  --entrypoint python3 "$image" -B "${entry[@]}"
