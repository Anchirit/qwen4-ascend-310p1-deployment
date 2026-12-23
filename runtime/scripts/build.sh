#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/internal/pins.sh
check_files "Overlay sources" . "$PWD/configs/overlay.sha256"
check_files "Kernel sources" . "$PWD/configs/kernels.sha256"
extra=()
if [[ -n ${CANN_OPS_TRANSFORMER:-} ]]; then
  [[ $profile_name == main ]] || { echo "P101 requires QWEN4_IMAGE=main" >&2; exit 2; }
  headers=$(realpath -e -- "$CANN_OPS_TRANSFORMER/gmm/quant_grouped_matmul_dequant/op_kernel")
  test -d "$headers"
  extra=(-v "$headers:/gmm98:ro" -e BUILD_MOE=1)
fi
if [[ $profile_name == release ]]; then
  src=$(realpath -e -- "${VLLM_ASCEND_SRC:-build/vllm-ascend-${ascend_commit:0:9}}/vllm_ascend") ||
    { echo "Set VLLM_ASCEND_SRC to the pinned Ascend source tree. See docs/deployment.md" >&2; exit 1; }
  [[ -s $src/__init__.py ]] || {
    echo "Missing VLLM_ASCEND_SRC/vllm_ascend/__init__.py. Extract the pinned source tree first." >&2
    exit 1
  }
  extra+=(--mount "type=bind,src=$src,dst=/upstream,readonly" -e BUILD_RELEASE=1)
fi
check_pinned_image
mkdir -p build
out=$(mktemp -d "$PWD/build/qwen4.XXXXXXXX")
compile_native() {
  docker run --rm --pull=never --network none --runtime runc --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:rw,exec,size=2g --tmpfs /out:rw,size=64m \
  --cpus=2 --memory=4g --memory-swap=4g -e HOME=/tmp -e OMP_NUM_THREADS=1 \
  -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1 -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 \
  -e VLLM_PACKAGE="$vllm_pkg" -e ASCEND_PACKAGE="$ascend_pkg" -e ASCEND_BUILD="$ascend_build" \
  -e GDN_VENDOR="$vendor" -e BUILD_ARCH="$arch" -e BUILD_IMAGE="$child" \
  -v "$PWD/scripts:/src/scripts:ro" -v "$PWD/csrc/hc:/hc:ro" \
  -v "$PWD/configs:/src/configs:ro" -v "$PWD/patches:/src/patches:ro" \
  -v "$PWD/csrc:/src/csrc:ro" -v "$PWD/vllm_ascend:/src/vllm_ascend:ro" \
  "${extra[@]}" "$@" --entrypoint bash "$image" -ec '
    python3 -B /src/scripts/internal/build.py >&2
    if [[ ${COMPARE_BUILD:-0} != 1 ]]; then tar -C /out -cf - .; fi'
}
compile_native | tar -C "$out" -xf -
# tar may restore the world-writable tmpfs mode. Keep the tree readable by runc.
if [[ $profile_name == release ]]; then chmod 755 "$out"; fi
if [[ $arch == arm64 ]]; then
  echo "ARM64: verifying compiler outputs with a second clean build" >&2
  compile_native -e COMPARE_BUILD=1 -v "$out:/first:ro"
fi
if [[ $profile_name == release ]]; then
  # Validate the extracted host files immediately before switching the release link.
  python3 -B scripts/internal/release.py "$out/ascend"
  verify_release_native "$out"
  if [[ $arch == amd64 ]]; then
    check_files "Extracted release artifacts" "$out" "$template"
  fi
  ln -sfnT "${out##*/}" build/qwen4-release
else
  ln -sfnT "${out##*/}" build/qwen4-current
fi
