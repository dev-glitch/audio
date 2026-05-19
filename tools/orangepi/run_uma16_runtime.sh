#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_DIR="${REPO_ROOT}/yamnet-rust"
TUNED_ENV_FILE="${YAMNET_TUNED_ENV_FILE:-${SCRIPT_DIR}/doa_tuned_best.env}"

if [[ -n "${TUNED_ENV_FILE}" && "${TUNED_ENV_FILE}" != "off" && -f "${TUNED_ENV_FILE}" ]]; then
  # Optional board-local tuner output. It intentionally overrides the installed
  # service env so a non-sudo tuning run can persist the selected DoA settings.
  # shellcheck source=/dev/null
  source "${TUNED_ENV_FILE}"
fi

MODEL="${YAMNET_MODEL:-${REPO_ROOT}/yamnet_with_embeddings.onnx}"
CLASS_MAP="${YAMNET_CLASS_MAP:-${REPO_ROOT}/yamnet_class_map.csv}"
CUSTOM_HEAD="${YAMNET_CUSTOM_HEAD:-${RUNTIME_DIR}/models/rescue_combined_head.json}"
INPUT_DEVICE="${YAMNET_INPUT_DEVICE:-uma}"
CHANNEL_MODE="${YAMNET_CHANNEL_MODE:-first}"
INPUT_GAIN="${YAMNET_INPUT_GAIN:-16}"
MIC_PRESET="${YAMNET_MIC_PRESET:-uma16-mirrored}"
SPATIAL_CHANNELS="${YAMNET_SPATIAL_CHANNELS:-16}"
SPATIAL_CHANNEL_MAP="${YAMNET_SPATIAL_CHANNEL_MAP:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_BEAMS="${YAMNET_NUM_BEAMS:-3}"
HOP_SEC="${YAMNET_HOP_SEC:-0.48}"
STARTUP_SILENCE_SEC="${YAMNET_STARTUP_SILENCE_SEC:-0}"
STARTUP_SILENCE_RMS="${YAMNET_STARTUP_SILENCE_RMS:-0.0015}"
MIN_RMS="${YAMNET_MIN_RMS:-0.0001}"
DOA_MIN_RMS="${YAMNET_DOA_MIN_RMS:-0.0002}"
DOA_MIN_CONFIDENCE="${YAMNET_DOA_MIN_CONFIDENCE:-0.00002}"
DOA_SMOOTH_ALPHA="${YAMNET_DOA_SMOOTH_ALPHA:-0.70}"
DOA_HOLD_FRAMES="${YAMNET_DOA_HOLD_FRAMES:-2}"
DOA_SECTOR="${YAMNET_DOA_SECTOR:-full}"
DOA_OUTPUT_FRAME="${YAMNET_DOA_OUTPUT_FRAME:-uma16-board}"
MULTI_SOURCE="${YAMNET_MULTI_SOURCE:-on}"
MAX_SOURCES="${YAMNET_MAX_SOURCES:-3}"
MULTI_SOURCE_LOG_FILE="${YAMNET_MULTI_SOURCE_LOG_FILE:-/tmp/yamnet-orangepi-multi-source.jsonl}"
UMA_CAPTURE_VOLUME="${YAMNET_UMA_CAPTURE_VOLUME:-127}"
LATENCY_LOG_FILE="${YAMNET_LATENCY_LOG_FILE:-}"
RECOGNITION_LOG_FILE="${YAMNET_RECOGNITION_LOG_FILE:-/tmp/yamnet-orangepi-recognition.csv}"
DOA_LOG_FILE="${YAMNET_DOA_LOG_FILE:-/tmp/yamnet-orangepi-doa.csv}"
MAX7219_FRAME_FILE="${YAMNET_MAX7219_FRAME_FILE:-}"
EXTRA_ARGS="${YAMNET_EXTRA_ARGS:-}"
supports_multi_source="off"

if command -v amixer >/dev/null 2>&1; then
  amixer -c UMA16v2 sset 'Mic',0 "${UMA_CAPTURE_VOLUME}" cap >/dev/null 2>&1 || true
fi

if "${RUNTIME_DIR}/target/release/yamnet-rust" --help 2>&1 | grep -q -- '--multi-source'; then
  supports_multi_source="on"
fi

cmd=(
  "${RUNTIME_DIR}/target/release/yamnet-rust"
  --model "${MODEL}"
  --class-map "${CLASS_MAP}"
  --custom-head "${CUSTOM_HEAD}"
  --input-device "${INPUT_DEVICE}"
  --channel-mode "${CHANNEL_MODE}"
  --input-gain "${INPUT_GAIN}"
  --mic-preset "${MIC_PRESET}"
  --spatial-channels "${SPATIAL_CHANNELS}"
  --num-beams "${NUM_BEAMS}"
  --hop-sec "${HOP_SEC}"
  --startup-silence-sec "${STARTUP_SILENCE_SEC}"
  --startup-silence-rms "${STARTUP_SILENCE_RMS}"
  --min-rms "${MIN_RMS}"
  --doa-min-rms "${DOA_MIN_RMS}"
  --doa-min-confidence "${DOA_MIN_CONFIDENCE}"
  --doa-smooth-alpha "${DOA_SMOOTH_ALPHA}"
  --doa-hold-frames "${DOA_HOLD_FRAMES}"
  --doa-sector "${DOA_SECTOR}"
  --doa-output-frame "${DOA_OUTPUT_FRAME}"
)

if [[ "${supports_multi_source}" == "on" ]]; then
  cmd+=(
    --multi-source "${MULTI_SOURCE}"
    --max-sources "${MAX_SOURCES}"
    --multi-source-log-file "${MULTI_SOURCE_LOG_FILE}"
  )
fi

if [[ -n "${SPATIAL_CHANNEL_MAP}" ]]; then
  cmd+=(--spatial-channel-map "${SPATIAL_CHANNEL_MAP}")
fi

if [[ -n "${LATENCY_LOG_FILE}" ]]; then
  cmd+=(--latency-log-file "${LATENCY_LOG_FILE}")
fi

if [[ -n "${RECOGNITION_LOG_FILE}" ]]; then
  cmd+=(--recognition-log-file "${RECOGNITION_LOG_FILE}")
fi

if [[ -n "${DOA_LOG_FILE}" ]]; then
  cmd+=(--doa-log-file "${DOA_LOG_FILE}")
fi

if [[ -n "${MAX7219_FRAME_FILE}" ]]; then
  cmd+=(--max7219-frame-file "${MAX7219_FRAME_FILE}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # Allow board-local overrides without editing the script.
  # shellcheck disable=SC2206
  extra_parts=(${EXTRA_ARGS})
  cmd+=("${extra_parts[@]}")
fi

exec "${cmd[@]}"
