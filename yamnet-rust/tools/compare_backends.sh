#!/usr/bin/env bash
set -euo pipefail

# Compare ONNX vs RKNN stage timings on target hardware.
# Requires binary built with `--features rknn` and `timeout` utility.

MODEL_ONNX="${MODEL_ONNX:-../yamnet_with_embeddings.onnx}"
MODEL_RKNN="${MODEL_RKNN:-../yamnet.rknn}"
CLASS_MAP="${CLASS_MAP:-../yamnet_class_map.csv}"
CUSTOM_HEAD="${CUSTOM_HEAD:-models/rescue_combined_head.json}"
HOP_SEC="${HOP_SEC:-0.48}"
RUN_SEC="${RUN_SEC:-20}"
BEAM_BATCH="${BEAM_BATCH:-off}"
PIPELINE="${PIPELINE:-off}"

PIPELINE_ARG=()
if [[ "$PIPELINE" == "on" ]]; then
  PIPELINE_ARG+=(--pipeline)
fi

BIN="./target/release/yamnet-rust"
if [[ ! -x "$BIN" ]]; then
  cargo build --release --features rknn
fi

LOG_DIR="${LOG_DIR:-/tmp/yamnet_backend_compare}"
mkdir -p "$LOG_DIR"
ONNX_LOG="$LOG_DIR/onnx.log"
RKNN_LOG="$LOG_DIR/rknn.log"

echo "[1/2] running ONNX for ${RUN_SEC}s ..."
timeout "$RUN_SEC" "$BIN" \
  --backend onnx \
  --model "$MODEL_ONNX" \
  --class-map "$CLASS_MAP" \
  --custom-head "$CUSTOM_HEAD" \
  --hop-sec "$HOP_SEC" \
  --beam-batch "$BEAM_BATCH" \
  "${PIPELINE_ARG[@]}" \
  --profile >"$ONNX_LOG" 2>&1 || true

echo "[2/2] running RKNN for ${RUN_SEC}s ..."
timeout "$RUN_SEC" "$BIN" \
  --backend rknn \
  --rknn-model "$MODEL_RKNN" \
  --class-map "$CLASS_MAP" \
  --hop-sec "$HOP_SEC" \
  --beam-batch off \
  --profile >"$RKNN_LOG" 2>&1 || true

echo
echo "ONNX timing samples:"
grep -E "FFT: .*\| Inference:" "$ONNX_LOG" | tail -n 10 || echo "(no timing lines found)"

echo
echo "RKNN timing samples:"
grep -E "FFT: .*\| Inference:" "$RKNN_LOG" | tail -n 10 || echo "(no timing lines found)"

echo
echo "logs:"
echo "  $ONNX_LOG"
echo "  $RKNN_LOG"
