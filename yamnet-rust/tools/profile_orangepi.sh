#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   tools/profile_orangepi.sh profile
#   tools/profile_orangepi.sh perf-stat
#   tools/profile_orangepi.sh perf-record
#
# Env overrides:
#   MODEL=../yamnet_with_embeddings.onnx
#   CLASS_MAP=../yamnet_class_map.csv
#   CUSTOM_HEAD=models/rescue_combined_head.json
#   HOP_SEC=0.48
#   BEAM_BATCH=on|off
#   PIPELINE=on|off
#   PERF_TIMEOUT_MS=10000
#   PERF_RECORD_FREQ=99

MODE="${1:-profile}"
MODEL="${MODEL:-../yamnet_with_embeddings.onnx}"
CLASS_MAP="${CLASS_MAP:-../yamnet_class_map.csv}"
CUSTOM_HEAD="${CUSTOM_HEAD:-models/rescue_combined_head.json}"
HOP_SEC="${HOP_SEC:-0.48}"
BEAM_BATCH="${BEAM_BATCH:-on}"
PIPELINE="${PIPELINE:-off}"
PERF_TIMEOUT_MS="${PERF_TIMEOUT_MS:-10000}"
PERF_RECORD_FREQ="${PERF_RECORD_FREQ:-99}"

BIN="./target/release/yamnet-rust"
if [[ ! -x "$BIN" ]]; then
  cargo build --release
fi

BASE_ARGS=(
  --model "$MODEL"
  --class-map "$CLASS_MAP"
  --custom-head "$CUSTOM_HEAD"
  --hop-sec "$HOP_SEC"
  --beam-batch "$BEAM_BATCH"
  --profile
)

if [[ "$PIPELINE" == "on" ]]; then
  BASE_ARGS+=(--pipeline)
fi

case "$MODE" in
  profile)
    exec "$BIN" "${BASE_ARGS[@]}"
    ;;
  perf-stat)
    exec perf stat -d --timeout "$PERF_TIMEOUT_MS" "$BIN" "${BASE_ARGS[@]}"
    ;;
  perf-record)
    perf record -F "$PERF_RECORD_FREQ" -g --timeout "$PERF_TIMEOUT_MS" "$BIN" "${BASE_ARGS[@]}"
    exec perf report
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    echo "expected one of: profile | perf-stat | perf-record" >&2
    exit 2
    ;;
esac
