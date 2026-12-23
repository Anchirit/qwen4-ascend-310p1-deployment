# SPDX-License-Identifier: Apache-2.0
# Sourced from the repository root. Bootstrap without installing TOML on the host.
case "$(uname -s)/$(uname -m)" in
  Linux/x86_64|Linux/amd64) arch=amd64 ;;
  Linux/aarch64|Linux/arm64) arch=arm64 ;;
  *) echo "Expected Linux on x86_64 or aarch64, found $(uname -sm)" >&2; exit 1 ;;
esac
# Keep image inspection and every Docker invocation on the native platform.
export DOCKER_DEFAULT_PLATFORM="linux/$arch"
profile_name=${QWEN4_IMAGE-main}
registry=$(awk -F'"' '/^repository *=/ {print $2}' versions.toml)
case "$profile_name" in
  main) template="$PWD/configs/artifacts.sha256" ;;
  release)
    template="$PWD/configs/artifacts-release.sha256"
    ascend_commit=$(awk -F'"' '/^\[/ { pin = ($0 == "[vllm-ascend]") } pin && /^commit *=/ { print $2 }' versions.toml)
    [[ $ascend_commit =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid vllm-ascend commit in versions.toml" >&2; exit 1; }
    ;;
  *) echo "QWEN4_IMAGE must be main or release" >&2; exit 2 ;;
esac
# The host may lack tomllib. Read only the (index, native child) pairs.
# The container independently parses TOML and verifies the matching Git revision.
pairs=$(awk -F'"' -v profile="$profile_name" -v arch="$arch" '
  /^\[/ { selected = (profile == "main" ? $0 == "[docker]" : $0 == "[[release.snapshots]]"); idx = ""; native = "" }
  selected && /^(index|image_id) *=/ { idx = $2 }
  selected && $1 ~ ("^" arch "(_manifest)? *=") { native = $2 }
  selected && idx && native { print idx, native; selected = 0 }
' versions.toml)
mapfile -t snapshots <<< "$pairs"
[[ -n $registry && ${#snapshots[@]} -gt 0 ]] || { echo "Missing $arch image pins" >&2; exit 1; }
for pair in "${snapshots[@]}"; do
  [[ $pair =~ ^sha256:[0-9a-f]{64}\ sha256:[0-9a-f]{64}$ ]] ||
    { echo "Invalid $arch Docker pins in versions.toml" >&2; exit 1; }
done
read -r index child <<< "${snapshots[0]}"
image_ref="$registry@$child"

# Only a known child may select a snapshot. artifacts.py verifies the full record.
select_built_snapshot() {
  local pair recorded
  [[ -f $1 && ! -L $1 ]] || { echo "Missing $1. Run scripts/build.sh." >&2; return 1; }
  recorded=$(head -c "${#child}" "$1")
  for pair in "${snapshots[@]}"; do
    if [[ ${pair#* } == "$recorded" ]]; then
      snapshots=("$pair")
      child=$recorded
      image_ref="$registry@$child"
      return
    fi
  done
  echo "Unsupported release image in $1. Run scripts/build.sh." >&2
  return 1
}

check_pinned_image() {
  local pair
  for pair in "${snapshots[@]}"; do
    read -r index child <<< "$pair"
    local_image=
    if [[ $child == sha256:f5a9e108731eabf1972c08bb4e07b54ea91707ce7bc905af7629eaccaa21ccc4 ]]; then
      # The mirrored manifest pins this exact config digest. Docker load
      # retains the config ID even when no registry RepoDigest is recorded.
      local_image=sha256:9f9f37faaee04e48c6d0ee315995ca58d97329b7163ad03d94ea825415728fb5
    fi
    for image in "$registry@$child" "$registry@$index" "$local_image" "$child" "$index"; do
      [[ -n $image ]] || continue
      if [[ $(docker image inspect "$image" --format '{{.Os}}/{{.Architecture}}' 2>/dev/null) == "linux/$arch" ]]; then
        break 2
      fi
      image=
    done
  done
  if [[ -z $image ]]; then
    echo "No supported local linux/$arch image. Check Docker access or load $image_ref. A nightly tag may have changed. See docs/deployment.md" >&2
    return 1
  fi
  # Keep the image's PYTHONPATH, matching the CLI. -P excludes the probe's directory.
  local result
  local -a paths
  result=$(docker run --rm --pull=never --runtime runc --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges -e HOME=/tmp -v "$PWD/versions.toml:/versions.toml:ro" \
    -v "$template:/pinned-artifacts.sha256:ro" -v "$PWD/scripts/internal/layout.py:/layout.py:ro" --entrypoint python3 "$image" \
    -BP /layout.py discover "$profile_name" "$arch" "$child") || return 1
  mapfile -t paths <<< "$result"
  if [[ ${#paths[@]} != 4 || ${paths[0]} != /*/vllm || ${paths[1]} != /*/vllm_ascend ||
        ${paths[2]} != /*/csrc/build ||
        ${paths[3]} != "${paths[1]}"/_cann_ops_custom/*/kernel/ascend310p || $result == *:* ]]; then
    echo "Invalid package paths returned by the image probe" >&2
    return 1
  fi
  vllm_pkg=${paths[0]}
  ascend_pkg=${paths[1]}
  ascend_build=${paths[2]}
  vendor=${paths[3]}
}

check_files() {
  local label=$1 root=$2 manifest=$3
  # verify_outputs captures stdout to obtain the selected manifest path.
  (cd "$root" && sha256sum --strict --quiet -c "$manifest") >&2 || {
    echo "$label: checksum failed (${manifest##*/}). Check the files listed above before continuing." >&2
    return 1
  }
}

# Use the original package from a fresh container, before any overlay hides it.
verify_release_native() {
  docker run --rm --pull=never --network none --runtime runc --read-only --cap-drop ALL \
    --security-opt no-new-privileges --mount "type=bind,src=$1/ascend,dst=/staged,readonly" \
    -v "$PWD/scripts/internal/release.py:/verify.py:ro" --entrypoint python3 "$image" \
    -IB /verify.py /staged "$ascend_pkg"
}
