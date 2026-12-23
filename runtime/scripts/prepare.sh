#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
offline=false
if [[ $# == 2 && $1 == --offline && -n $2 && $2 != -* ]]; then
  offline=true
  shift
fi
if [[ $# != 1 || -z $1 || ( $1 == -* && $1 != --image-only && $1 != --image-ref ) ]]; then
  echo "Usage: $0 --image-ref | --image-only | [--offline] MODEL_DIR" >&2
  exit 2
fi
if [[ $1 != --image-only && $1 != --image-ref ]]; then
  model=$(realpath -e -- "$1")
fi
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
if [[ $1 == --image-ref ]]; then echo "$image_ref"; exit 0; fi
runtimes=$(docker info --format '{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}')
required=(runc)
if ! "$offline"; then required+=(ascend); fi
for runtime in "${required[@]}"; do
  grep -Fxq "$runtime" <<< "$runtimes" || { echo "Missing Docker runtime: $runtime" >&2; exit 1; }
done
check_pinned_image
echo "Image and upstream revisions OK"
if [[ $1 == --image-only ]]; then exit 0; fi
sums="$PWD/configs/model.sha256"
check_files "Model metadata" "$model" "$sums"
if [[ $profile_name == release ]]; then
  source_args=("$ascend_commit")
  if "$offline"; then source_args+=(--offline); fi
  VLLM_ASCEND_SRC=$(python3 -B scripts/internal/source.py "${source_args[@]}")
  export VLLM_ASCEND_SRC
  echo "Release Python/YAML sources verified (${ascend_commit:0:9})"
fi
python3 scripts/internal/weights.py "$model"
scripts/build.sh
scripts/check_cpu.sh
scripts/serve.sh "$model" --check
if "$offline"; then
  echo "Offline preparation passed. Ascend runtime and devices have NOT been checked."
else
  echo "Preparation passed. Confirm all selected chips are idle before running scripts/serve.sh."
fi
