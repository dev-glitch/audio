#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VALIDATION_ROOT="${VALIDATION_ROOT:-/tmp/yamnet_orangepi_offline_validate_$(date +%Y%m%d_%H%M%S)}"
CAPTURES_DIR="${CAPTURES_DIR:-${REPO_ROOT}/artifacts/orangepi_known_angle_roundtrip/20260410_172138/captures}"
SPATIAL_CHANNEL_MAP="${SPATIAL_CHANNEL_MAP:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"

run_replay=1
run_perf=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Runs the non-hardware Orange Pi hardening gate from the repo root:
  - Rust fmt/test/clippy
  - Orange Pi defaults + preflight checks
  - Python/unit tests for host tooling
  - shell syntax checks for Orange Pi scripts
  - optional replay smoke + runtime-log report over committed artifacts
  - optional tiny perf benchmark smoke

Options:
  --validation-root DIR   Output directory for generated reports
                          (default: ${VALIDATION_ROOT})
  --captures DIR          Replay capture directory used for offline scoring
                          (default: ${CAPTURES_DIR})
  --skip-replay           Skip replay scoring and runtime-log report generation
  --include-perf          Run tiny perf smoke commands as part of the gate
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --validation-root)
      VALIDATION_ROOT="$2"
      shift 2
      ;;
    --captures)
      CAPTURES_DIR="$2"
      shift 2
      ;;
    --skip-replay)
      run_replay=0
      shift
      ;;
    --include-perf)
      run_perf=1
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

mkdir -p "${VALIDATION_ROOT}"

cd "${REPO_ROOT}"

echo "[1/8] cargo fmt --check"
cargo fmt --manifest-path yamnet-rust/Cargo.toml --all --check

echo "[2/8] cargo test"
cargo test --manifest-path yamnet-rust/Cargo.toml

echo "[3/8] cargo clippy"
cargo clippy --manifest-path yamnet-rust/Cargo.toml --all-targets --all-features -- -D warnings

echo "[4/8] Orange Pi defaults + preflight"
python3 tools/orangepi/check_orangepi_defaults.py
python3 tools/orangepi/check_orangepi_preflight.py --mode runtime
python3 tools/orangepi/check_orangepi_preflight.py --mode bootstrap

echo "[5/8] Python unit tests"
python3 -m unittest \
  tests.test_orangepi_defaults \
  tests.test_live_recognition_doa_view \
  tests.test_speed_pass_compare \
  tests.test_orangepi_preflight \
  tests.test_runtime_log_report

echo "[6/8] Python syntax checks"
python3 -m py_compile \
  tools/orangepi/check_orangepi_defaults.py \
  tools/orangepi/check_orangepi_preflight.py \
  tools/orangepi/live_recognition_doa_view.py \
  tools/orangepi/runtime_log_utils.py \
  tools/orangepi/summarize_runtime_logs.py \
  tests/test_orangepi_defaults.py \
  tests/test_live_recognition_doa_view.py \
  tests/test_speed_pass_compare.py \
  tests/test_orangepi_preflight.py \
  tests/test_runtime_log_report.py

echo "[7/8] shell syntax checks"
bash -n tools/orangepi/bootstrap_orangepi_headless.sh
bash -n tools/orangepi/deploy_direct_link_bundle.sh
bash -n tools/orangepi/install_runtime_service.sh
bash -n tools/orangepi/live_recognition_doa_view.sh
bash -n tools/orangepi/run_uma16_runtime.sh
bash -n tools/orangepi/validate_orangepi_offline.sh
bash -n tools/orangepi/verify_orangepi_runtime.sh
bash -n tools/orangepi/verify_runtime_bundle_remote.sh
bash -n yamnet-rust/tools/score_capture_dir.sh

if [[ "${run_replay}" -eq 1 ]]; then
  echo "[8/8] replay smoke + runtime log report"
  replay_dir="${VALIDATION_ROOT}/replay_scores"
  bash "${REPO_ROOT}/yamnet-rust/tools/score_capture_dir.sh" \
    --captures "${CAPTURES_DIR}" \
    --out-dir "${replay_dir}" \
    --spatial-channel-map "${SPATIAL_CHANNEL_MAP}"
  python3 "${REPO_ROOT}/tools/orangepi/summarize_runtime_logs.py" \
    --scores-dir "${replay_dir}" \
    --require-multi-source-log \
    --max-observed-sources 1 \
    --max-silence-custom-head-activations 0 \
    --fail-on-thresholds \
    --report-json "${VALIDATION_ROOT}/runtime_log_report.json" \
    --report-text "${VALIDATION_ROOT}/runtime_log_report.txt"
else
  echo "[8/8] replay smoke skipped"
fi

if [[ "${run_perf}" -eq 1 ]]; then
  echo "[perf] tiny benchmark smoke"
  cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin speed_pass -- \
    --model yamnet_with_embeddings.onnx \
    --seconds 0.5 \
    --warmup-frames 1 \
    --summary-json "${VALIDATION_ROOT}/speed_pass_summary.json"
  cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin onnx_inference_bench -- \
    --model yamnet_with_embeddings.onnx \
    --iterations 2 \
    --warmup-iterations 1 \
    --batch-size 3 \
    --summary-json "${VALIDATION_ROOT}/onnx_inference_bench.json"
  cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin spatial_path_bench -- \
    --mode spatial-batch \
    --iterations 2 \
    --warmup 1 \
    --summary-json "${VALIDATION_ROOT}/spatial_path_bench.json"
fi

git diff --check

echo "offline validation artifacts: ${VALIDATION_ROOT}"
