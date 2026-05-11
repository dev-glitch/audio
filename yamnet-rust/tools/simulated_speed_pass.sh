#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${project_dir}/.." && pwd)"

model="${MODEL:-${repo_root}/yamnet_with_embeddings.onnx}"
hop_sec="${HOP_SEC:-0.48}"
seconds="${SPEED_PASS_SECONDS:-20}"
batch_size="${BATCH_SIZE:-1}"
warmup_frames="${WARMUP_FRAMES:-12}"
ort_threads="${ORT_THREADS:-}"
log_dir="${LOG_DIR:-/tmp/yamnet_speed_pass}"
summary_dir="${SUMMARY_DIR:-${log_dir}}"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Runs three synthetic speed_pass cases and writes logs plus summary JSON files.

Environment overrides:
  MODEL=${model}
  HOP_SEC=${hop_sec}
  SPEED_PASS_SECONDS=${seconds}
  BATCH_SIZE=${batch_size}
  WARMUP_FRAMES=${warmup_frames}
  ORT_THREADS=${ORT_THREADS:-}
  LOG_DIR=${log_dir}
  SUMMARY_DIR=${summary_dir}
EOF
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  "")
    ;;
  *)
    echo "unknown argument: $1" >&2
    usage >&2
    exit 2
    ;;
esac

mkdir -p "${log_dir}"
mkdir -p "${summary_dir}"

run_case() {
  local name="$1"
  local fft_delay_ms="$2"
  local inf_delay_ms="$3"
  local log="${log_dir}/${name}.log"
  local summary_json="${summary_dir}/${name}.json"

  echo "[${name}] sim_fft_delay_ms=${fft_delay_ms}, sim_inference_delay_ms=${inf_delay_ms}"
  if [[ -n "${ort_threads}" ]]; then
    cargo run --manifest-path "${project_dir}/Cargo.toml" --release --bin speed_pass -- \
      --model "${model}" \
      --seconds "${seconds}" \
      --hop-sec "${hop_sec}" \
      --batch-size "${batch_size}" \
      --warmup-frames "${warmup_frames}" \
      --ort-threads "${ort_threads}" \
      --simulate-fft-delay-ms "${fft_delay_ms}" \
      --simulate-inference-delay-ms "${inf_delay_ms}" \
      --summary-json "${summary_json}" >"${log}" 2>&1
  else
    cargo run --manifest-path "${project_dir}/Cargo.toml" --release --bin speed_pass -- \
      --model "${model}" \
      --seconds "${seconds}" \
      --hop-sec "${hop_sec}" \
      --batch-size "${batch_size}" \
      --warmup-frames "${warmup_frames}" \
      --simulate-fft-delay-ms "${fft_delay_ms}" \
      --simulate-inference-delay-ms "${inf_delay_ms}" \
      --summary-json "${summary_json}" >"${log}" 2>&1
  fi

  tail -n 8 "${log}"
  echo "log: ${log}"
  echo "summary: ${summary_json}"
  echo
}

run_case baseline 0 0
run_case sim_moderate 1.5 6.0
run_case sim_heavy 3.0 12.0

echo "Done. Logs written to ${log_dir}"
echo "Done. JSON summaries written to ${summary_dir}"
