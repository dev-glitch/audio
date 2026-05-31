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
#   PERF_BASELINE_PACK=/tmp/yamnet_mode_bench_baseline.tar.gz
#   PERF_BASELINE_PACK_SUBDIR=speed_pass
#   PERF_BASELINE_MODE=auto   # auto|required|off
#   RUN_SPEED_PASS=1
#   RUN_LIVE_MODES=1           # set to 0 for offline speed_pass-only gates
#   RUN_RKNN=0                # set to 1 to include optional RKNN mode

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
RUN_LIVE_MODES="${RUN_LIVE_MODES:-1}"
SPEED_PASS_SECONDS="${SPEED_PASS_SECONDS:-20}"
SPEED_PASS_BATCH_SIZE="${SPEED_PASS_BATCH_SIZE:-1}"
SPEED_PASS_WARMUP_FRAMES="${SPEED_PASS_WARMUP_FRAMES:-12}"
PERF_BASELINE_DIR="${PERF_BASELINE_DIR:-}"
PERF_BASELINE_PACK="${PERF_BASELINE_PACK:-}"
PERF_BASELINE_PACK_SUBDIR="${PERF_BASELINE_PACK_SUBDIR:-}"
PERF_BASELINE_MODE="${PERF_BASELINE_MODE:-auto}"
PERF_MAX_REGRESSION_PCT="${PERF_MAX_REGRESSION_PCT:-10.0}"
PERF_MIN_REGRESSION_MS="${PERF_MIN_REGRESSION_MS:-0.25}"
PERF_MAX_DEADLINE_MISS_PCT="${PERF_MAX_DEADLINE_MISS_PCT:-0.0}"
RUN_RKNN="${RUN_RKNN:-0}"

SPEED_PASS_LOG_DIR="${SPEED_PASS_LOG_DIR:-${LOG_DIR}/speed_pass}"
SPEED_PASS_REPORT_JSON="${SPEED_PASS_REPORT_JSON:-${LOG_DIR}/speed_pass_report.json}"
SPEED_PASS_REPORT_TEXT="${SPEED_PASS_REPORT_TEXT:-${LOG_DIR}/speed_pass_report.txt}"

baseline_unpack_tmp=""
baseline_missing_reason=""

cleanup() {
  if [[ -n "${baseline_unpack_tmp}" && -d "${baseline_unpack_tmp}" ]]; then
    rm -rf "${baseline_unpack_tmp}"
  fi
}
trap cleanup EXIT

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --perf-baseline-mode MODE      Baseline gate mode: auto|required|off
                                 (default: ${PERF_BASELINE_MODE})
  --perf-baseline-dir DIR        Baseline summary directory for speed_pass_compare
                                 (default: ${PERF_BASELINE_DIR:-<unset>})
  --perf-baseline-pack FILE      Optional tar/tar.gz pack containing baseline JSONs
                                 (default: ${PERF_BASELINE_PACK:-<unset>})
  --perf-baseline-pack-subdir P  Optional subdir inside baseline pack
                                 (default: ${PERF_BASELINE_PACK_SUBDIR:-<unset>})
  --include-rknn                 Include optional RKNN live mode
  --speed-pass-only              Run only the offline speed_pass regression gate
  --skip-live-modes              Skip live yamnet-rust mode trials
  --skip-speed-pass              Skip speed_pass summary and regression compare
  -h, --help                     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --perf-baseline-mode)
      PERF_BASELINE_MODE="$2"
      shift 2
      ;;
    --perf-baseline-dir)
      PERF_BASELINE_DIR="$2"
      shift 2
      ;;
    --perf-baseline-pack)
      PERF_BASELINE_PACK="$2"
      shift 2
      ;;
    --perf-baseline-pack-subdir)
      PERF_BASELINE_PACK_SUBDIR="$2"
      shift 2
      ;;
    --include-rknn)
      RUN_RKNN=1
      shift
      ;;
    --speed-pass-only)
      RUN_LIVE_MODES=0
      RUN_SPEED_PASS=1
      shift
      ;;
    --skip-live-modes)
      RUN_LIVE_MODES=0
      shift
      ;;
    --skip-speed-pass)
      RUN_SPEED_PASS=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

has_top_level_json() {
  local dir="$1"
  local first_json
  first_json="$(find "$dir" -maxdepth 1 -type f -name '*.json' -print -quit 2>/dev/null || true)"
  [[ -n "$first_json" ]]
}

resolve_baseline_with_jsons() {
  local candidate="$1"
  if has_top_level_json "$candidate"; then
    baseline_effective_dir="$candidate"
    return 0
  fi
  if [[ -d "$candidate/speed_pass" ]] && has_top_level_json "$candidate/speed_pass"; then
    baseline_effective_dir="$candidate/speed_pass"
    return 0
  fi
  baseline_missing_reason="no baseline JSON files found in ${candidate} (or ${candidate}/speed_pass)"
  return 1
}

resolve_baseline_dir() {
  local requested_dir="${PERF_BASELINE_DIR}"
  local requested_pack="${PERF_BASELINE_PACK}"
  local candidate_dir=""

  if [[ -n "$requested_dir" ]]; then
    if [[ ! -d "$requested_dir" ]]; then
      baseline_missing_reason="baseline directory not found: ${requested_dir}"
      return 1
    fi
    candidate_dir="$requested_dir"
  elif [[ -n "$requested_pack" ]]; then
    if [[ ! -f "$requested_pack" ]]; then
      baseline_missing_reason="baseline pack not found: ${requested_pack}"
      return 1
    fi
    baseline_unpack_tmp="$(mktemp -d "${TMPDIR:-/tmp}/yamnet_speed_pass_baseline.XXXXXX")"
    if ! tar -xf "$requested_pack" -C "$baseline_unpack_tmp"; then
      baseline_missing_reason="failed to extract baseline pack: ${requested_pack}"
      return 1
    fi
    if [[ -n "${PERF_BASELINE_PACK_SUBDIR}" ]]; then
      candidate_dir="${baseline_unpack_tmp}/${PERF_BASELINE_PACK_SUBDIR}"
      if [[ ! -d "$candidate_dir" ]]; then
        baseline_missing_reason="baseline pack subdir not found: ${PERF_BASELINE_PACK_SUBDIR}"
        return 1
      fi
    else
      candidate_dir="${baseline_unpack_tmp}"
    fi
  else
    baseline_missing_reason="no baseline directory or baseline pack provided"
    return 1
  fi

  resolve_baseline_with_jsons "$candidate_dir"
}

baseline_mode="$(echo "${PERF_BASELINE_MODE}" | tr '[:upper:]' '[:lower:]')"
baseline_effective_dir=""
case "$baseline_mode" in
  auto|required|off)
    ;;
  *)
    echo "[speed_pass] invalid PERF_BASELINE_MODE=${PERF_BASELINE_MODE} (expected auto|required|off)" >&2
    exit 2
    ;;
esac

if [[ "$RUN_SPEED_PASS" != "0" ]]; then
  if [[ "$baseline_mode" != "off" ]]; then
    if resolve_baseline_dir; then
      echo "[speed_pass] baseline gate enabled (mode=${baseline_mode}, dir=${baseline_effective_dir})"
    elif [[ "$baseline_mode" == "required" ]]; then
      echo "[speed_pass] baseline required but unavailable: ${baseline_missing_reason}" >&2
      exit 2
    else
      echo "[speed_pass] baseline unavailable, running summary-only compare: ${baseline_missing_reason}"
    fi
  else
    echo "[speed_pass] baseline gate disabled (mode=off)"
  fi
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

if [[ "$RUN_LIVE_MODES" != "0" ]]; then
  BIN="./target/release/yamnet-rust"
  if [[ "$RUN_RKNN" == "1" ]]; then
    cargo build --release --features rknn
  elif [[ ! -x "$BIN" ]]; then
    cargo build --release
  fi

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

  if [[ "$RUN_RKNN" == "1" && -f "$MODEL_RKNN" ]]; then
    run_mode "rknn_spatial" \
      --backend rknn \
      --rknn-model "$MODEL_RKNN" \
      --spatial-channels "$SPATIAL_CHANNELS" \
      --num-beams "$NUM_BEAMS" \
      --mic-preset "$MIC_PRESET" \
      --beam-batch off
  elif [[ "$RUN_RKNN" == "1" ]]; then
    echo "[rknn_spatial] skipped (model not found at $MODEL_RKNN)"
  else
    echo "[rknn_spatial] skipped (disabled; pass --include-rknn or RUN_RKNN=1 to compare RKNN)"
  fi
else
  echo "[live_modes] skipped (RUN_LIVE_MODES=0)"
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
  if [[ -n "${baseline_effective_dir}" ]]; then
    compare_args+=(--baseline-dir "${baseline_effective_dir}" --fail-on-regression)
  fi

  cargo run --bin speed_pass_compare -- "${compare_args[@]}"

  echo "  speed_pass summaries: $SPEED_PASS_LOG_DIR"
  echo "  speed_pass report:    $SPEED_PASS_REPORT_JSON"
  echo "  speed_pass report txt: $SPEED_PASS_REPORT_TEXT"
fi

echo "Done. Logs written to: $LOG_DIR"
