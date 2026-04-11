#!/usr/bin/env bash
set -euo pipefail

# Benchmark key runtime modes with comparable settings.
#
# Outputs per-mode logs under $LOG_DIR and prints a compact summary.
#
# Example:
#   cd yamnet-rust
#   tools/benchmark_modes.sh
#
# Env overrides:
#   MODEL_ONNX=../yamnet_with_embeddings.onnx
#   MODEL_RKNN=../yamnet.rknn
#   CLASS_MAP=../yamnet_class_map.csv
#   CUSTOM_HEAD=models/rescue_combined_head.json
#   INPUT_DEVICE=uma
#   MIC_PRESET=uma16
#   SPATIAL_CHANNELS=16
#   NUM_BEAMS=3
#   HOP_SEC=0.48
#   RUN_SEC=30
#   LOG_DIR=/tmp/yamnet_mode_bench
#   PERF_BASELINE_DIR=/tmp/yamnet_mode_bench_baseline/speed_pass
#   RUN_SPEED_PASS=1

MODEL_ONNX="${MODEL_ONNX:-../yamnet_with_embeddings.onnx}"
MODEL_RKNN="${MODEL_RKNN:-../yamnet.rknn}"
CLASS_MAP="${CLASS_MAP:-../yamnet_class_map.csv}"
CUSTOM_HEAD="${CUSTOM_HEAD:-models/rescue_combined_head.json}"
INPUT_DEVICE="${INPUT_DEVICE:-}"
MIC_PRESET="${MIC_PRESET:-auto}"
SPATIAL_CHANNELS="${SPATIAL_CHANNELS:-16}"
NUM_BEAMS="${NUM_BEAMS:-3}"
HOP_SEC="${HOP_SEC:-0.48}"
RUN_SEC="${RUN_SEC:-30}"
LOG_DIR="${LOG_DIR:-/tmp/yamnet_mode_bench}"
RUN_SPEED_PASS="${RUN_SPEED_PASS:-1}"
SPEED_PASS_SECONDS="${SPEED_PASS_SECONDS:-20}"
SPEED_PASS_BATCH_SIZE="${SPEED_PASS_BATCH_SIZE:-1}"
SPEED_PASS_WARMUP_FRAMES="${SPEED_PASS_WARMUP_FRAMES:-12}"
PERF_BASELINE_DIR="${PERF_BASELINE_DIR:-}"
PERF_MAX_REGRESSION_PCT="${PERF_MAX_REGRESSION_PCT:-10.0}"
PERF_MIN_REGRESSION_MS="${PERF_MIN_REGRESSION_MS:-0.25}"
PERF_MAX_DEADLINE_MISS_PCT="${PERF_MAX_DEADLINE_MISS_PCT:-0.0}"

SPEED_PASS_LOG_DIR="${SPEED_PASS_LOG_DIR:-${LOG_DIR}/speed_pass}"
SPEED_PASS_REPORT_JSON="${SPEED_PASS_REPORT_JSON:-${LOG_DIR}/speed_pass_report.json}"
SPEED_PASS_REPORT_TEXT="${SPEED_PASS_REPORT_TEXT:-${LOG_DIR}/speed_pass_report.txt}"

BIN="./target/release/yamnet-rust"
if [[ ! -x "$BIN" ]]; then
  cargo build --release --features rknn
fi

mkdir -p "$LOG_DIR"
mkdir -p "$SPEED_PASS_LOG_DIR"
rm -f "$SPEED_PASS_LOG_DIR"/*.json

base_args=(
  --class-map "$CLASS_MAP"
  --hop-sec "$HOP_SEC"
  --profile
  --latency-report-sec 2
  --latency-report-window 128
)

if [[ -n "$INPUT_DEVICE" ]]; then
  base_args+=(--input-device "$INPUT_DEVICE")
fi

if [[ -f "$CUSTOM_HEAD" ]]; then
  base_args+=(--custom-head "$CUSTOM_HEAD")
fi

run_mode() {
  local name="$1"
  shift
  local log="$LOG_DIR/${name}.log"

  echo "[$name] running ${RUN_SEC}s ..."
  timeout "$RUN_SEC" "$BIN" "${base_args[@]}" "$@" >"$log" 2>&1 || true

  local latency_line runtime_line fft_line
  latency_line="$(grep -E "Latency stats \(n=" "$log" | tail -n 1 || true)"
  runtime_line="$(grep -E "^Runtime stats:" "$log" | tail -n 1 || true)"
  fft_line="$(grep -E "FFT: .*\\| Inference:" "$log" | tail -n 1 || true)"

  echo "  last FFT/Inference line: ${fft_line:-N/A}"
  echo "  last latency summary:    ${latency_line:-N/A}"
  echo "  last runtime summary:    ${runtime_line:-N/A}"
  echo "  log: $log"
  echo
}

run_mode "onnx_baseline_spatial" \
  --backend onnx \
  --model "$MODEL_ONNX" \
  --spatial-channels "$SPATIAL_CHANNELS" \
  --num-beams "$NUM_BEAMS" \
  --mic-preset "$MIC_PRESET" \
  --beam-batch off

run_mode "onnx_batched_spatial" \
  --backend onnx \
  --model "$MODEL_ONNX" \
  --spatial-channels "$SPATIAL_CHANNELS" \
  --num-beams "$NUM_BEAMS" \
  --mic-preset "$MIC_PRESET" \
  --beam-batch on

run_mode "onnx_mono_pipeline" \
  --backend onnx \
  --model "$MODEL_ONNX" \
  --spatial-channels 1 \
  --num-beams 1 \
  --beam-batch off \
  --pipeline

if [[ -f "$MODEL_RKNN" ]]; then
  run_mode "rknn_spatial" \
    --backend rknn \
    --rknn-model "$MODEL_RKNN" \
    --spatial-channels "$SPATIAL_CHANNELS" \
    --num-beams "$NUM_BEAMS" \
    --mic-preset "$MIC_PRESET" \
    --beam-batch off
else
  echo "[rknn_spatial] skipped (model not found at $MODEL_RKNN)"
fi

if [[ "$RUN_SPEED_PASS" != "0" ]]; then
  echo "[speed_pass] running offline summary suite ..."
  LOG_DIR="$SPEED_PASS_LOG_DIR" \
    SUMMARY_DIR="$SPEED_PASS_LOG_DIR" \
    MODEL="$MODEL_ONNX" \
    HOP_SEC="$HOP_SEC" \
    SPEED_PASS_SECONDS="$SPEED_PASS_SECONDS" \
    BATCH_SIZE="$SPEED_PASS_BATCH_SIZE" \
    WARMUP_FRAMES="$SPEED_PASS_WARMUP_FRAMES" \
    tools/simulated_speed_pass.sh

  compare_args=(
    --current-dir "$SPEED_PASS_LOG_DIR"
    --report-json "$SPEED_PASS_REPORT_JSON"
    --report-text "$SPEED_PASS_REPORT_TEXT"
    --max-regression-pct "$PERF_MAX_REGRESSION_PCT"
    --min-regression-ms "$PERF_MIN_REGRESSION_MS"
    --max-deadline-miss-pct "$PERF_MAX_DEADLINE_MISS_PCT"
  )
  if [[ -n "$PERF_BASELINE_DIR" ]]; then
    compare_args+=(--baseline-dir "$PERF_BASELINE_DIR" --fail-on-regression)
  fi
  python3 tools/compare_speed_pass_json.py "${compare_args[@]}"

  echo "  speed_pass summaries: $SPEED_PASS_LOG_DIR"
  echo "  speed_pass report:    $SPEED_PASS_REPORT_JSON"
  echo "  speed_pass report txt: $SPEED_PASS_REPORT_TEXT"
fi

echo "Done. Logs written to: $LOG_DIR"
