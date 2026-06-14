#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VALIDATION_ROOT="${VALIDATION_ROOT:-/tmp/yamnet_orangepi_offline_validate_$(date +%Y%m%d_%H%M%S)}"
CAPTURES_DIR="${CAPTURES_DIR:-${REPO_ROOT}/artifacts/orangepi_known_angle_roundtrip/20260410_172138/captures}"
CAPTURES_PACK="${CAPTURES_PACK:-}"
CAPTURES_PACK_SUBDIR="${CAPTURES_PACK_SUBDIR:-}"
REPLAY_ARTIFACT_MODE="${REPLAY_ARTIFACT_MODE:-auto}"
SPATIAL_CHANNEL_MAP="${SPATIAL_CHANNEL_MAP:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
MAX_RAW_OUTPUT_LAG_P90_DEG="${MAX_RAW_OUTPUT_LAG_P90_DEG:-45}"
MAX_HOLD_STREAK_P95_FRAMES="${MAX_HOLD_STREAK_P95_FRAMES:-2}"
MAX_SETTLE_P90_FRAMES="${MAX_SETTLE_P90_FRAMES:-}"

run_replay=1
run_perf=0
captures_unpack_tmp=""
replay_missing_reason=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Runs the non-hardware Orange Pi hardening gate from the repo root:
  - Rust fmt/test/clippy
  - Orange Pi defaults + preflight checks
  - Rust integration tests for host tooling
  - Rust CLI/help smoke checks for host tooling
  - shell syntax checks for Orange Pi scripts
  - optional replay smoke + runtime-log report over committed artifacts
  - optional tiny perf benchmark smoke

Options:
  --validation-root DIR   Output directory for generated reports
                          (default: ${VALIDATION_ROOT})
  --captures DIR          Replay capture directory used for offline scoring
                          (default: ${CAPTURES_DIR})
  --captures-pack FILE    Optional tar/tar.gz replay artifact pack
                          containing capture manifests
                          (default: ${CAPTURES_PACK:-<unset>})
  --captures-pack-subdir PATH
                          Optional subdir inside --captures-pack
                          (default: ${CAPTURES_PACK_SUBDIR:-<unset>})
  --replay-mode MODE      Replay artifact mode: auto|required|skip
                          - auto: run replay when artifacts are present, else skip
                          - required: fail if artifacts are missing
                          - skip: always skip replay
                          (default: ${REPLAY_ARTIFACT_MODE})
  --max-raw-output-lag-p90-deg DEG
                          Fail replay validation if runtime-log-report lag p90
                          exceeds this value (default: ${MAX_RAW_OUTPUT_LAG_P90_DEG})
  --max-hold-streak-p95-frames N
                          Fail replay validation if held-streak p95 exceeds
                          this value (default: ${MAX_HOLD_STREAK_P95_FRAMES})
  --max-settle-p90-frames N
                          Optional replay validation gate for turn-settle p90.
                          Unset by default because the committed replay pack is
                          suppression-heavy.
  --skip-replay           Alias for --replay-mode skip
  --include-perf          Run tiny perf smoke commands as part of the gate
  -h, --help              Show this help
EOF
}

cleanup() {
  if [[ -n "${captures_unpack_tmp}" && -d "${captures_unpack_tmp}" ]]; then
    rm -rf "${captures_unpack_tmp}"
  fi
}
trap cleanup EXIT

has_manifest_files() {
  local dir="$1"
  local first_manifest
  first_manifest="$(find "$dir" -type f -name '*_manifest.json' -print -quit 2>/dev/null || true)"
  [[ -n "$first_manifest" ]]
}

resolve_capture_dir() {
  local requested_dir="${CAPTURES_DIR}"
  local requested_pack="${CAPTURES_PACK}"
  local candidate_dir=""

  if [[ -n "$requested_pack" ]]; then
    if [[ ! -f "$requested_pack" ]]; then
      replay_missing_reason="captures pack not found: ${requested_pack}"
      return 1
    fi
    captures_unpack_tmp="$(mktemp -d "${TMPDIR:-/tmp}/yamnet_orangepi_captures.XXXXXX")"
    if ! tar -xf "$requested_pack" -C "$captures_unpack_tmp"; then
      replay_missing_reason="failed to extract captures pack: ${requested_pack}"
      return 1
    fi
    if [[ -n "${CAPTURES_PACK_SUBDIR}" ]]; then
      candidate_dir="${captures_unpack_tmp}/${CAPTURES_PACK_SUBDIR}"
      if [[ ! -d "$candidate_dir" ]]; then
        replay_missing_reason="captures pack subdir not found: ${CAPTURES_PACK_SUBDIR}"
        return 1
      fi
    else
      candidate_dir="${captures_unpack_tmp}"
    fi
  else
    if [[ ! -d "$requested_dir" ]]; then
      replay_missing_reason="captures directory not found: ${requested_dir}"
      return 1
    fi
    candidate_dir="$requested_dir"
  fi

  if ! has_manifest_files "$candidate_dir"; then
    replay_missing_reason="no *_manifest.json files found under: ${candidate_dir}"
    return 1
  fi

  CAPTURES_DIR="$candidate_dir"
  return 0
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
    --captures-pack)
      CAPTURES_PACK="$2"
      shift 2
      ;;
    --captures-pack-subdir)
      CAPTURES_PACK_SUBDIR="$2"
      shift 2
      ;;
    --replay-mode)
      REPLAY_ARTIFACT_MODE="$2"
      shift 2
      ;;
    --max-raw-output-lag-p90-deg)
      MAX_RAW_OUTPUT_LAG_P90_DEG="$2"
      shift 2
      ;;
    --max-hold-streak-p95-frames)
      MAX_HOLD_STREAK_P95_FRAMES="$2"
      shift 2
      ;;
    --max-settle-p90-frames)
      MAX_SETTLE_P90_FRAMES="$2"
      shift 2
      ;;
    --skip-replay)
      REPLAY_ARTIFACT_MODE="skip"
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

replay_mode="$(echo "${REPLAY_ARTIFACT_MODE}" | tr '[:upper:]' '[:lower:]')"
case "$replay_mode" in
  auto|required|skip)
    ;;
  *)
    echo "invalid --replay-mode value: ${REPLAY_ARTIFACT_MODE} (expected auto|required|skip)" >&2
    exit 2
    ;;
esac

if [[ "$replay_mode" == "skip" ]]; then
  run_replay=0
elif resolve_capture_dir; then
  run_replay=1
  echo "[replay] artifacts ready (mode=${replay_mode}, captures=${CAPTURES_DIR})"
elif [[ "$replay_mode" == "required" ]]; then
  echo "[replay] artifacts required but unavailable: ${replay_missing_reason}" >&2
  exit 2
else
  run_replay=0
  echo "[replay] artifacts unavailable, replay step will be skipped: ${replay_missing_reason}"
fi

report_threshold_args=(
  --report-threshold-arg --max-raw-output-lag-p90-deg
  --report-threshold-arg "${MAX_RAW_OUTPUT_LAG_P90_DEG}"
  --report-threshold-arg --max-hold-streak-p95-frames
  --report-threshold-arg "${MAX_HOLD_STREAK_P95_FRAMES}"
)
runtime_gate_args=(
  --max-raw-output-lag-p90-deg "${MAX_RAW_OUTPUT_LAG_P90_DEG}"
  --max-hold-streak-p95-frames "${MAX_HOLD_STREAK_P95_FRAMES}"
)
if [[ -n "${MAX_SETTLE_P90_FRAMES}" ]]; then
  report_threshold_args+=(
    --report-threshold-arg --max-settle-p90-frames
    --report-threshold-arg "${MAX_SETTLE_P90_FRAMES}"
  )
  runtime_gate_args+=(--max-settle-p90-frames "${MAX_SETTLE_P90_FRAMES}")
fi

cd "${REPO_ROOT}"

echo "[1/8] cargo fmt --check"
cargo fmt --manifest-path yamnet-rust/Cargo.toml --all --check

echo "[2/8] cargo test"
cargo test --manifest-path yamnet-rust/Cargo.toml

echo "[3/8] cargo clippy"
cargo clippy --manifest-path yamnet-rust/Cargo.toml --all-targets --all-features -- -D warnings

echo "[4/8] Orange Pi defaults + preflight"
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_defaults_check --
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_preflight -- --mode runtime
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_preflight -- --mode bootstrap

echo "[5/8] Rust host-tooling integration tests"
cargo test --manifest-path yamnet-rust/Cargo.toml --test tooling_ports

echo "[6/8] Rust host-tool CLI smoke"
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_live_view -- --help >/dev/null
cargo run --manifest-path yamnet-rust/Cargo.toml --bin runtime_log_report -- --help >/dev/null
cargo run --manifest-path yamnet-rust/Cargo.toml --bin speed_pass_compare -- --help >/dev/null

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
    --spatial-channel-map "${SPATIAL_CHANNEL_MAP}" \
    --orangepi-defaults \
    "${report_threshold_args[@]}"
  cargo run --manifest-path "${REPO_ROOT}/yamnet-rust/Cargo.toml" --bin runtime_log_report -- \
    --scores-dir "${replay_dir}" \
    --require-multi-source-log \
    --max-observed-sources 1 \
    --max-silence-custom-head-activations 0 \
    "${runtime_gate_args[@]}" \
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
