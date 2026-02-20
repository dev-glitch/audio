#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${project_dir}/.." && pwd)"

bin="${project_dir}/target/release/yamnet-rust"
if [[ ! -x "${bin}" ]]; then
  cargo build --manifest-path "${project_dir}/Cargo.toml" --release
fi

default_model="${MODEL:-${repo_root}/yamnet_with_embeddings.onnx}"
default_class_map="${CLASS_MAP:-${repo_root}/yamnet_class_map.csv}"
default_custom_head="${CUSTOM_HEAD:-${project_dir}/models/rescue_combined_head.json}"

has_flag() {
  local wanted="$1"
  shift
  for arg in "$@"; do
    if [[ "${arg}" == "${wanted}" ]]; then
      return 0
    fi
  done
  return 1
}

args=("$@")
cmd=("${bin}")

if ! has_flag --model "${args[@]}"; then
  cmd+=(--model "${default_model}")
fi
if ! has_flag --class-map "${args[@]}"; then
  cmd+=(--class-map "${default_class_map}")
fi
if [[ -f "${default_custom_head}" ]] && ! has_flag --custom-head "${args[@]}"; then
  cmd+=(--custom-head "${default_custom_head}")
fi

exec "${cmd[@]}" "${args[@]}"
