#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
runtime="$root/runtime"
export QWEN4_IMAGE=release QWEN4_OPI=1 QWEN4_TP=1 QWEN4_PATH=generic
export QWEN4_TP1_WY=1 QWEN4_TP1_HC=1 QWEN4_GRAPH_BATCHES=1 QWEN4_MULTI_GRAPH=0
export QWEN4_DRAFT_INT8=1 QWEN4_PAIRED_QSA=1 QWEN4_MTP_TOKENS=1
export QWEN4_PREFILL_HEAD_GATHER=1 QWEN4_DECODE_HEAD_GATHER=0
export QWEN4_QSA_PREFILL_INDEX=tail_mask QWEN4_QSA_PHYSICAL_INDEX=0
export QWEN4_HOST_MEMORY_GIB="${QWEN4_HOST_MEMORY_GIB:-22}"
export QWEN4_PORT="${QWEN4_PORT:-8000}" QWEN4_BIND_IP="${QWEN4_BIND_IP:-127.0.0.1}"

usage() {
    echo "Usage: bash deploy.sh image | prepare MODEL_DIR | check PROFILE MODEL_DIR | start PROFILE MODEL_DIR | status | stop | smoke [BASE_URL]" >&2
    echo "Profiles: a64 a128 b64 b256 b512" >&2
    exit 2
}

profile_root() {
    if [[ $1 == a* ]]; then
        local digest
        digest=$(cat "$root/profiles/a.patch" "$runtime/configs/overlay.sha256" "$runtime/scripts/serve.sh" | sha256sum)
        echo "$root/build/a-${digest:0:16}"
    else
        echo "$runtime"
    fi
}

configure() {
    export QWEN4_CONTAINER_NAME="qwen4-310p-$1"
    export QWEN4_PREFIX_CACHING=0 QWEN4_MODE=graph-mtp QWEN4_COMPACT_STATE=1 QWEN4_NATIVE_SPARSE=1
    export QWEN4_NATIVE_SPARSE_CHUNK=8 QWEN4_NATIVE_SPARSE_BATCH_INDEX=0
    export QWEN4_MAX_NUM_BATCHED_TOKENS=1024 QWEN4_MAX_NUM_SEQS=1 QWEN4_NUM_GPU_BLOCKS=480
    case "$1" in
        a64|b64) QWEN4_MAX_MODEL_LEN=65536 ;;
        a128) QWEN4_MAX_MODEL_LEN=131072 ;;
        b256) QWEN4_MAX_MODEL_LEN=262144 ;;
        b512) QWEN4_MAX_MODEL_LEN=524288 ;;
        *) usage ;;
    esac
    export QWEN4_MAX_MODEL_LEN
    if [[ $1 == b* ]]; then
        export QWEN4_PREFIX_CACHING=1 QWEN4_MODE=graph QWEN4_COMPACT_STATE=0 QWEN4_NATIVE_SPARSE=0
        export QWEN4_MAX_NUM_BATCHED_TOKENS=2304 QWEN4_MAX_NUM_SEQS=2
        if [[ $1 != b512 ]]; then QWEN4_NUM_GPU_BLOCKS=auto; fi
    fi
    export QWEN4_PREFILL_KV_PACK="$runtime/build/qsa_pack_kv.o"
}

prepare() (
    cd "$runtime"
    source scripts/internal/pins.sh
    check_pinned_image
    check_files "Model metadata" "$1" "$PWD/configs/model.sha256"
    python3 scripts/internal/weights.py "$1" --size-only --tp 1 --max-model-len 524288
    local source_args=("$ascend_commit")
    if [[ ${QWEN4_OFFLINE:-0} == 1 ]]; then source_args+=(--offline); fi
    VLLM_ASCEND_SRC=$(python3 -B scripts/internal/source.py "${source_args[@]}")
    export VLLM_ASCEND_SRC
    bash scripts/build.sh
    mkdir -p "$root/build"
    local stage target
    target=$(profile_root a64)
    if [[ ! -d $target ]]; then
        stage=$(mktemp -d "$root/build/a.XXXXXXXX")
        cp -a configs csrc patches scripts vllm_ascend versions.toml "$stage/"
        (cd "$root" && git apply --directory="build/${stage##*/}" "$root/profiles/a.patch")
        ln -s "$runtime/build" "$stage/build"
        mv -T -- "$stage" "$target"
    fi
    docker run --rm --pull=never --network none --runtime runc --cpus=1 --memory=3g \
        --user "$(id -u):$(id -g)" -v "$PWD/csrc/prefill:/src:ro" -v "$PWD/build:/output" \
        --entrypoint bash "$image" -lc '
        set -euo pipefail
        temporary=$(mktemp -d /output/pack.XXXXXXXX)
        trap '\''rm -f -- "$temporary/pack.rel" "$temporary/pack.o"; rmdir -- "$temporary"'\'' EXIT
        toolkit="$ASCEND_HOME_PATH/compiler/tikcpp/tikcfw"
        ccec -xcce -O2 -std=c++17 --cce-aicore-only --cce-aicore-arch=dav-m200 \
            -I"$toolkit" -I"$toolkit/impl" -I"$toolkit/interface" -I"$ASCEND_HOME_PATH/include" \
            --cce-mask-opt -mllvm -cce-aicore-fp-ceiling=2 -mllvm -cce-aicore-record-overflow=false \
            -mllvm -cce-aicore-mask-opt=false -c /src/qsa_pack_kv.cpp -o "$temporary/pack.rel"
        ld.lld -m aicorelinux -Ttext=0 "$temporary/pack.rel" -static -o "$temporary/pack.o"
        mv -f -- "$temporary/pack.o" /output/qsa_pack_kv.o'
    for profile in a64 b256; do
        configure "$profile"
        bash "$(profile_root "$profile")/scripts/serve.sh" "$1" --check
    done
)

case ${1:-} in
    image)
        [[ $# == 1 ]] || usage
        bash "$runtime/scripts/prepare.sh" --image-ref ;;
    prepare)
        [[ $# == 2 ]] || usage
        mkdir -p "$root/build"
        exec 9>"$root/build/deploy.lock"
        flock -n 9 || { echo "Another deployment operation is active." >&2; exit 1; }
        prepare "$(realpath -e -- "$2")" ;;
    check|start)
        [[ $# == 3 ]] || usage
        configure "$2"
        source_dir=$(profile_root "$2")
        if [[ ! -f $QWEN4_PREFILL_KV_PACK || ! -d "$source_dir/build" ]]; then
            echo "Deployment artifacts missing. Run deploy.sh prepare MODEL_DIR." >&2
            exit 1
        fi
        if [[ $1 == check ]]; then
            exec bash "$source_dir/scripts/serve.sh" "$3" --check
        fi
        exec 9>"$root/build/deploy.lock"
        flock -n 9 || { echo "Another deployment operation is active." >&2; exit 1; }
        if [[ $QWEN4_BIND_IP != 127.0.0.1 && -z ${VLLM_API_KEY:-} ]]; then
            echo "Set VLLM_API_KEY before binding beyond the loopback address." >&2
            exit 2
        fi
        if ! npu-smi info | grep -F 'No running processes' >/dev/null; then
            echo "The NPU is busy or its status could not be verified." >&2
            exit 1
        fi
        if [[ $(docker inspect --format '{{.State.Status}}' "$QWEN4_CONTAINER_NAME" 2>/dev/null || true) == exited ]]; then
            docker rm "$QWEN4_CONTAINER_NAME" >/dev/null
        fi
        exec bash "$source_dir/scripts/serve.sh" "$3" ;;
    stop)
        [[ $# == 1 ]] || usage
        mkdir -p "$root/build"
        exec 9>"$root/build/deploy.lock"
        flock -n 9 || { echo "Another deployment operation is active." >&2; exit 1; }
        for profile in a64 a128 b64 b256 b512; do
            name="qwen4-310p-$profile"
            if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
                docker stop -t 60 "$name"
            fi
        done ;;
    status)
        [[ $# == 1 ]] || usage
        docker ps -a --filter 'name=^/qwen4-310p-(a64|a128|b64|b256|b512)$' --format '{{.Names}} {{.Status}} {{.Ports}}' ;;
    smoke)
        [[ $# -le 2 ]] || usage
        exec python3 "$runtime/scripts/smoke.py" "${2:-http://127.0.0.1:$QWEN4_PORT}" ;;
    *) usage ;;
esac
