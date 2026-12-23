#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} || $1 == -* || ( $# == 2 && $2 != --check ) ]]; then
  echo "Usage: $0 MODEL_DIR [--check]" >&2
  exit 2
fi
tp=${QWEN4_TP-2}
if ! [[ $tp =~ ^[1-9][0-9]*$ ]]; then
  echo "QWEN4_TP must be a positive integer" >&2
  exit 2
fi
# The tuned TP2 kernels require their original cache geometry. An explicit
# scheduling override selects the paged path unless the caller pins a path.
path=${QWEN4_PATH-auto}
custom=false
if [[ -v QWEN4_MAX_MODEL_LEN || -v QWEN4_MAX_NUM_BATCHED_TOKENS ||
      -v QWEN4_MAX_NUM_SEQS || -v QWEN4_NUM_GPU_BLOCKS ]]; then
  custom=true
fi
if [[ $path == auto ]]; then
  if [[ $tp == 2 && $custom == false ]]; then path=tp2; else path=generic; fi
fi
seqs=${QWEN4_MAX_NUM_SEQS-1}
mode=${QWEN4_MODE-graph-mtp}
prefix_arg=--no-enable-prefix-caching
case ${QWEN4_PREFIX_CACHING-0} in
  0) ;;
  1)
    [[ $path == generic && $tp == 1 && ( $mode == eager || $mode == graph ) && ${QWEN4_COMPACT_STATE-0} == 0 ]] ||
      { echo "OPi prefix caching requires generic TP1 eager or decode-only graph without MTP or compact state" >&2; exit 2; }
    prefix_arg=--enable-prefix-caching ;;
  *) echo "QWEN4_PREFIX_CACHING must be 0 or 1" >&2; exit 2 ;;
esac
memory=18
if [[ $path == tp2 && $tp == 2 ]]; then
  [[ $custom == false ]] || { echo "Unset the scheduling overrides or use QWEN4_PATH=generic" >&2; exit 2; }
  [[ $mode == graph-mtp ]] || { echo "Use QWEN4_PATH=generic to change the decode mode" >&2; exit 2; }
  prefill=${QWEN4_PREFILL-p96}
  case "$prefill" in
    p96|p96-base|p101) ;;
    *) echo "TP2 requires QWEN4_PREFILL=p96, p96-base or p101" >&2; exit 2 ;;
  esac
  profile=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2]}'
           --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
           --num-gpu-blocks-override 240 --max-model-len 262145 --max-num-batched-tokens 4096)
elif [[ $path == generic ]]; then
  qsa=${QWEN4_QSA-auto}
  case "$qsa" in
    auto|local) ;;
    *) echo "QWEN4_QSA must be auto or local" >&2; exit 2 ;;
  esac
  prefill=${QWEN4_PREFILL-generic}
  case "$prefill" in
    generic) ;;
    eager) mode=${QWEN4_MODE-eager}
           [[ $mode == eager ]] || { echo "Unset QWEN4_PREFILL before choosing a mode" >&2; exit 2; } ;;
    *) echo "Unset QWEN4_PREFILL for the generic path" >&2; exit 2 ;;
  esac
  memory=${QWEN4_HOST_MEMORY_GIB-18}
  [[ $memory =~ ^[1-9][0-9]*$ ]] || { echo "Invalid QWEN4_HOST_MEMORY_GIB" >&2; exit 2; }
  length=${QWEN4_MAX_MODEL_LEN-9216}
  batch=${QWEN4_MAX_NUM_BATCHED_TOKENS-256}
  # Let vLLM size the cache from available memory for custom workloads.
  blocks=${QWEN4_NUM_GPU_BLOCKS-auto}
  if [[ $custom == false ]]; then blocks=64; fi
  # Positions, scheduler counts and page IDs use signed int32 buffers.
  positive_int32() {
    [[ $1 =~ ^[1-9][0-9]{0,9}$ ]] && (( $1 <= 2147483647 ))
  }
  for value in "$length" "$batch" "$seqs"; do
    positive_int32 "$value" || { echo "Expected a positive decimal token or sequence count" >&2; exit 2; }
  done
  (( batch >= seqs )) || { echo "QWEN4_MAX_NUM_BATCHED_TOKENS must cover QWEN4_MAX_NUM_SEQS" >&2; exit 2; }
  profile=(--max-model-len "$length" --max-num-batched-tokens "$batch")
  if [[ $blocks != auto ]]; then
    positive_int32 "$blocks" || { echo "Expected QWEN4_NUM_GPU_BLOCKS=auto or a positive integer" >&2; exit 2; }
    profile+=(--num-gpu-blocks-override "$blocks")
  fi
  case "$mode" in
    graph-mtp|eager-mtp)
      mtp_tokens=${QWEN4_MTP_TOKENS-1}
      [[ $mtp_tokens =~ ^[123]$ ]] || { echo "QWEN4_MTP_TOKENS must be 1, 2 or 3" >&2; exit 2; }
      [[ $tp == 1 || $mtp_tokens == 1 ]] || { echo "Multiple MTP drafts require TP1" >&2; exit 2; }
      profile+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp_tokens}")
      width=$((mtp_tokens + 1)) ;;
    graph|eager) width=1 ;;
    *) echo "QWEN4_MODE must be graph-mtp, graph, eager-mtp or eager" >&2; exit 2 ;;
  esac
  (( batch >= width && length >= width )) || { echo "Scheduler must fit the verification width" >&2; exit 2; }
  if [[ ${QWEN4_COMPACT_STATE-0} == 1 ]]; then
    [[ ${QWEN4_OPI-0} == 1 && $tp == 1 && $mode == graph-mtp && $width == 2 ]] ||
      { echo "Compact state requires OPi TP1 graph mode with MTP K=1" >&2; exit 2; }
  fi
  if [[ ${QWEN4_NATIVE_DENSE-0} == 1 ]]; then
    [[ $tp == 1 && $mode == graph* && $width -le 2 && $length -le 2048 ]] ||
      { echo "Native dense QSA requires TP1, graph mode, at most one MTP draft and context length <= 2048" >&2; exit 2; }
  fi
  if [[ ${QWEN4_NATIVE_SPARSE-0} == 1 ]]; then
    [[ $tp == 1 && $mode == graph* && $length -gt 2048 ]] ||
      { echo "Native sparse QSA requires TP1, graph mode and context above 2048" >&2; exit 2; }
  fi
  if [[ $mode == graph* ]]; then
    capture_sizes=$width
    if [[ ${QWEN4_MULTI_GRAPH-0} == 1 ]]; then
      IFS=, read -r -a graph_batches <<< "${QWEN4_GRAPH_BATCHES-1,2,4}"
      captures=()
      for requests in "${graph_batches[@]}"; do
        positive_int32 "$requests" && (( requests <= seqs && requests * width <= batch )) ||
          { echo "Invalid QWEN4_GRAPH_BATCHES entry: $requests" >&2; exit 2; }
        captures+=("$((requests * width))")
      done
      capture_sizes=$(IFS=,; echo "${captures[*]}")
    fi
    compile_mode=
    if [[ $prefix_arg == --enable-prefix-caching ]]; then compile_mode='"mode":0,'; fi
    profile+=(--compilation-config "{${compile_mode}\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$capture_sizes]}")
  else
    profile+=(--enforce-eager)
  fi
else
  echo "QWEN4_PATH must be auto, generic or tp2 (only for TP2)" >&2
  exit 2
fi
model=$(realpath -e -- "$1")
cd "$(dirname "$0")/.."
configs="$PWD/configs"
source scripts/internal/pins.sh
if [[ $profile_name == release ]]; then
  [[ $prefill != p101 ]] || { echo "P101 requires QWEN4_IMAGE=main" >&2; exit 2; }
fi
check_files "Overlay sources" . "$configs/overlay.sha256"
check_files "Kernel sources" . "$configs/kernels.sha256"
check_files "Model metadata" "$model" "$configs/model.sha256"
checks=(--size-only --tp "$tp")
if [[ $path == generic ]]; then checks+=(--max-model-len "$length"); fi
python3 scripts/internal/weights.py "$model" "${checks[@]}"
# Generate indices only after validating the degree against the pinned model.
devices=${QWEN4_DEVICES-$(seq -s, 0 "$((tp - 1))")}
if ! [[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | sort -u | wc -l) != "$tp" ]] ||
   [[ $(tr ',' '\n' <<< "$devices" | wc -l) != "$tp" ]]; then
  echo "QWEN4_DEVICES must list exactly $tp distinct device indices" >&2
  exit 2
fi
if [[ $path == generic ]]; then
  echo "Experimental generic TP$tp: $mode, length=$length, batch=$batch, sequences=$seqs, blocks=$blocks. Check host RAM, idle devices and HCCL connectivity." >&2
fi
if [[ $profile_name == release ]]; then
  link=build/qwen4-release
  missing=
  if [[ ! -f $link/ascend/__init__.py || ! -s $link/ascend/__init__.py ]]; then
    missing=$link/ascend/__init__.py
  elif [[ $arch == arm64 && ! -e $link/arm64-artifacts-release.build && ! -L $link/arm64-artifacts-release.build ]]; then
    # Old release builds predate the native ARM64 inventory. Never synthesize
    # a record from unverified output or substitute a different image for it.
    missing=$link/arm64-artifacts-release.build
  fi
  if [[ -n $missing ]]; then
    echo "Missing or invalid $missing." >&2
    if [[ -e $link && ! -L $link ]]; then
      echo "$link is not a managed symlink. Move it aside and run scripts/prepare.sh again." >&2
      exit 1
    fi
    echo "Rebuilding release in a new directory from pinned sources (one attempt, no downloads)." >&2
    scripts/build.sh
  fi
  out=$(realpath -e "$link")
  python3 -B scripts/internal/release.py "$out/ascend"
  if [[ $arch == arm64 ]]; then
    select_built_snapshot "$out/arm64-artifacts-release.build"
  fi
else
  out=$(realpath -e build/qwen4-current)
fi
verify_outputs() {
  if [[ $arch == arm64 ]]; then
    python3 -B scripts/internal/artifacts.py "$out" "$1" "$child" || return 1
    echo "$out/arm64-${1##*/}"
  else
    check_files "Compiled artifacts ($profile_name/$arch)" "$out" "$1" || return 1
    echo "$1"
  fi
}
artifacts=$(verify_outputs "$template")
moe="$configs/moe.sha256"
if [[ $prefill == p101 ]]; then
  moe=$(verify_outputs "$moe") ||
    { echo "P101 requires a build with CANN_OPS_TRANSFORMER. See docs/deployment.md" >&2; exit 1; }
fi
check_pinned_image
mounts=(-v "$artifacts:/qwen4-artifacts.sha256:ro" -v "$moe:/qwen4-moe.sha256:ro"
        -v "$model:/models:ro" -v "$out/hc:/hc:ro"
        -v "$out/model.py:$vllm_pkg/models/qwen4_exp/amd/model.py:ro")
if [[ -n ${QWEN4_PREFILL_KV_PACK:-} ]]; then
  pack_obj=$(realpath -e -- "$QWEN4_PREFILL_KV_PACK")
  test -f "$pack_obj"
  mounts+=(-v "$pack_obj:/qwen4-prefill-pack.o:ro" -e QWEN4_PREFILL_KV_PACK=/qwen4-prefill-pack.o)
fi

if [[ $profile_name == release ]]; then
  mounts+=(--mount "type=bind,src=$out/ascend,dst=$ascend_pkg,readonly")
fi
while read -r rel; do
  test -e "$PWD/$rel"
  mounts+=(-v "$PWD/$rel:$ascend_pkg/${rel#vllm_ascend/}:ro")
done < "$configs/mounts.txt"
# Mount only the GDN files covered by the checksum manifest.
while read -r digest rel; do
  case "$rel" in
    chunk_fwd_o_vllm/*|recurrent_gated_delta_rule_v310/*)
      mounts+=(-v "$out/$rel:$vendor/$rel:ro") ;;
  esac
done < "$template"
entry_sha=()
probe=()
if [[ $profile_name == release ]]; then
  verify_release_native "$out"
  digest=$(sha256sum < "$out/ascend/__init__.py")
  entry_sha=("${digest%% *}")
  probe=(--tmpfs /tmp:rw,size=128m --cpus=2 --memory=2g --memory-swap=2g
         -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1)
fi
runtime=(--rm --runtime=ascend --shm-size=16g)
if [[ ${QWEN4_OPI-0} == 1 ]]; then
  [[ $tp == 1 ]] || { echo "OPi runtime requires TP1" >&2; exit 2; }
  runtime=(-d --restart=no --runtime=runc --shm-size=10g
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
    -v /usr/local/dcmi:/usr/local/dcmi:ro
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro
    -e VLLM_API_KEY
    -e QWEN4_TP1_WY="${QWEN4_TP1_WY:-1}"
    -e QWEN4_TP1_HC="${QWEN4_TP1_HC:-1}" -e P29_BATCH=1
    -e QWEN4_MULTI_GRAPH="${QWEN4_MULTI_GRAPH:-0}"
    -e QWEN4_COMPACT_STATE="${QWEN4_COMPACT_STATE:-0}"
    -e QWEN4_DRAFT_INT8="${QWEN4_DRAFT_INT8:-0}"
    -e QWEN4_DRAFT_INT8_MAX_ROWS="${QWEN4_DRAFT_INT8_MAX_ROWS:-8}"
    -e QWEN4_PAIRED_QSA="${QWEN4_PAIRED_QSA:-0}"
    -e QWEN4_PREFILL_HEAD_GATHER="${QWEN4_PREFILL_HEAD_GATHER:-0}"
    -e QWEN4_QSA_PREFILL_INDEX="${QWEN4_QSA_PREFILL_INDEX:-reference}"
    -e QWEN4_QSA_PHYSICAL_INDEX="${QWEN4_QSA_PHYSICAL_INDEX:-0}"
    -e QWEN4_DECODE_HEAD_GATHER="${QWEN4_DECODE_HEAD_GATHER:-0}"
    -e QWEN4_DENSE_BATCH_CHUNK="${QWEN4_DENSE_BATCH_CHUNK:-1}"
    -e QWEN4_NATIVE_DENSE="${QWEN4_NATIVE_DENSE:-0}"
    -e QWEN4_NATIVE_SPARSE="${QWEN4_NATIVE_SPARSE:-0}"
    -e QWEN4_NATIVE_SPARSE_CHUNK="${QWEN4_NATIVE_SPARSE_CHUNK:-8}"
    -e QWEN4_NATIVE_SPARSE_BATCH_INDEX="${QWEN4_NATIVE_SPARSE_BATCH_INDEX:-0}"
    -e QWEN4_NATIVE_REFERENCE_PREFILL="${QWEN4_NATIVE_REFERENCE_PREFILL:-0}"
    -e QWEN4_NATIVE_BATCHED_PREFILL="${QWEN4_NATIVE_BATCHED_PREFILL:-0}"
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OPENBLAS_NUM_THREADS=1
    -e TASK_QUEUE_ENABLE=1 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000)
fi
params=("${runtime[@]}" --pull=never --cpus=8 --memory="${memory}g" --memory-swap="${memory}g"
        -e ASCEND_VISIBLE_DEVICES="$devices" -e TE_PARALLEL_COMPILER=1 -e MAX_COMPILE_CORE_NUMBER=1
        -e CANN_KNOWLEDGE_BANK_PROCESS_NUM=1 -e OMP_NUM_THREADS=1 -e HOME=/tmp
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
        -e QWEN4_PATH="$path" -e QWEN4_TP="$tp" -e QWEN4_PREFILL="$prefill"
        "${mounts[@]}")
if [[ $path == tp2 ]]; then
  params+=(-e P29_BATCH=1)
else
  params+=(-e QWEN4_QSA="$qsa")
fi
args=(serve /models --port 8000 --tensor-parallel-size "$tp" --dtype float16
      "${profile[@]}"
      --no-async-scheduling --max-num-seqs "$seqs" --gpu-memory-utilization 0.92 --served-model-name qwen4
      --trust-remote-code --quantization ascend --language-model-only "$prefix_arg" --safetensors-load-strategy lazy
      --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}')
if [[ $prefix_arg == --enable-prefix-caching ]]; then
  args+=(--mamba-cache-mode align --enable-prompt-tokens-details)
fi
if [[ ${QWEN4_OPI-0} == 1 ]]; then
  args+=(--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder)
  if [[ ${QWEN4_PROFILE-0} == 1 ]]; then
    mkdir -p "$PWD/profiles"
    params+=(-v "$PWD/profiles:/profiles")
    args+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_with_stack":false}')
  fi
fi
# Check actual Python resolution with all binds in place before allowing the
# Ascend runtime, including when the operator starts without a prior --check.
docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -e HOME=/tmp "${probe[@]}" "${mounts[@]}" \
  -v "$PWD/scripts/internal/layout.py:/layout.py:ro" --entrypoint python3 "$image" \
  -BP /layout.py check "$vllm_pkg" "$ascend_pkg" "$profile_name" "${entry_sha[@]}"
if [[ ${2:-} == --check ]]; then
  docker image inspect "$image" --format '{{.Id}}'
  echo "Local files checked. No devices started."
  exit
fi
name=qwen4-310p
port=127.0.0.1:8000:8000
if [[ ${QWEN4_OPI-0} == 1 ]]; then
  name=${QWEN4_CONTAINER_NAME:-qwen4-310p-b256}
  [[ $name =~ ^qwen4-310p(-[a-z0-9-]+)?$ ]] || { echo "Invalid QWEN4_CONTAINER_NAME" >&2; exit 2; }
  port="${QWEN4_BIND_IP:-127.0.0.1}:${QWEN4_PORT:-8000}:8000"
fi
exec docker run "${params[@]}" --name "$name" -p "$port" \
  --stop-timeout 60 --entrypoint vllm "$image" "${args[@]}" --host 0.0.0.0
