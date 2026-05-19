#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

mode="all"
angles_csv=""
captures_dir=""
profile="safe"
local_work_root="${LOCAL_WORK_ROOT:-${repo_root}/artifacts/orangepi_known_angle_roundtrip}"
optimizer_out_root="${OPTIMIZER_OUT_ROOT:-${repo_root}/artifacts/orangepi_doa_replay_optimize}"
spatial_channel_map="${SPATIAL_CHANNEL_MAP:-}"
known_angle_override="${KNOWN_ANGLE_OVERRIDE:-}"
forward_args=()

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [--mode capture|optimize|all] [options]

Modes:
  capture   Capture known-angle raw multi-channel manifests only (via existing roundtrip helper)
  optimize  Run offline replay optimizer against an existing captures directory
  all       Capture (unless --captures is provided) then optimize (default)

Options:
  --angles CSV              Required for capture mode (example: 90,180)
  --captures DIR            Existing captures directory; skips capture in --mode all
  --profile NAME            Optimizer profile: safe|wide (default: ${profile})
  --local-work-root DIR     Capture artifact root (default: ${local_work_root})
  --optimizer-out-root DIR  Optimizer output root (default: ${optimizer_out_root})
  --spatial-channel-map CSV Optional replay channel map override
  --known-angle DEG         Optional replay known-angle override for all captures
  --forward-arg TOKEN       Extra passthrough token to run_known_angle_capture_roundtrip.sh (repeat)
  --help                    Show help

Examples:
  bash tools/orangepi/doa_calibration_capture_replay.sh --mode all --angles 90,180
  bash tools/orangepi/doa_calibration_capture_replay.sh --mode optimize --captures artifacts/orangepi_known_angle_roundtrip/20260517_120000/captures
EOF
}

latest_captures_dir() {
  python3 - "$1" <<'PY'
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
if not root.exists():
    raise SystemExit(1)
candidates = []
for child in root.iterdir():
    cap = child / "captures"
    if cap.is_dir():
        candidates.append((cap.stat().st_mtime, cap))
if not candidates:
    raise SystemExit(1)
candidates.sort(key=lambda item: item[0], reverse=True)
print(candidates[0][1])
PY
}

while (($# > 0)); do
  case "$1" in
    --mode)
      mode="$2"
      shift 2
      ;;
    --angles)
      angles_csv="$2"
      shift 2
      ;;
    --captures)
      captures_dir="$2"
      shift 2
      ;;
    --profile)
      profile="$2"
      shift 2
      ;;
    --local-work-root)
      local_work_root="$2"
      shift 2
      ;;
    --optimizer-out-root)
      optimizer_out_root="$2"
      shift 2
      ;;
    --spatial-channel-map)
      spatial_channel_map="$2"
      shift 2
      ;;
    --known-angle)
      known_angle_override="$2"
      shift 2
      ;;
    --forward-arg)
      forward_args+=("$2")
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${mode}" in
  capture|optimize|all) ;;
  *)
    echo "Invalid --mode: ${mode}" >&2
    exit 2
    ;;
esac

if [[ "${mode}" == "capture" || "${mode}" == "all" ]]; then
  if [[ -z "${captures_dir}" ]]; then
    if [[ -z "${angles_csv}" ]]; then
      echo "--angles is required when capture is needed." >&2
      exit 2
    fi
    capture_cmd=(
      bash "${script_dir}/run_known_angle_capture_roundtrip.sh"
      --angles "${angles_csv}"
      --local-work-root "${local_work_root}"
      --skip-local-score
      --skip-local-report
    )
    for token in "${forward_args[@]}"; do
      capture_cmd+=("${token}")
    done
    "${capture_cmd[@]}"
    captures_dir="$(latest_captures_dir "${local_work_root}")"
  fi
fi

if [[ "${mode}" == "optimize" || "${mode}" == "all" ]]; then
  if [[ -z "${captures_dir}" ]]; then
    echo "--captures is required in optimize mode." >&2
    exit 2
  fi
  if [[ ! -d "${captures_dir}" ]]; then
    echo "captures directory not found: ${captures_dir}" >&2
    exit 2
  fi
  optimize_cmd=(
    python3 "${script_dir}/optimize_doa_replay.py"
    --captures "${captures_dir}"
    --repo-root "${repo_root}"
    --out-root "${optimizer_out_root}"
    --profile "${profile}"
  )
  if [[ -n "${spatial_channel_map}" ]]; then
    optimize_cmd+=(--spatial-channel-map "${spatial_channel_map}")
  fi
  if [[ -n "${known_angle_override}" ]]; then
    optimize_cmd+=(--known-angle "${known_angle_override}")
  fi
  "${optimize_cmd[@]}"
fi

echo "captures_dir=${captures_dir}"
