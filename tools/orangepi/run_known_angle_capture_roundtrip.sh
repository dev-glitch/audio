#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

target_host="${TARGET_HOST:-192.168.77.2}"
target_user="${TARGET_USER:-orangepi}"
target_port="${TARGET_PORT:-22}"
ssh_key_path="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
remote_root="${REMOTE_ROOT:-/home/${target_user}/yamnet}"
remote_runtime_dir_override="${REMOTE_RUNTIME_DIR:-}"
remote_runtime_dir=""
remote_work_root="${REMOTE_WORK_ROOT:-/tmp/yamnet_known_angle_roundtrip}"
local_work_root="${LOCAL_WORK_ROOT:-${repo_root}/artifacts/orangepi_known_angle_roundtrip}"
input_device="${YAMNET_INPUT_DEVICE:-uma}"
spatial_channels="${YAMNET_SPATIAL_CHANNELS:-16}"
capture_sec="${CAPTURE_SEC:-12}"
capture_gap_sec="${CAPTURE_GAP_SEC:-2}"
countdown_sec="${COUNTDOWN_SEC:-2}"
angles_csv=""
labels_csv=""
helper_labels_csv=""
helper_rounds="${HELPER_ROUNDS:-16}"
helper_sample_sec="${HELPER_SAMPLE_SEC:-1.2}"
helper_countdown_sec="${HELPER_COUNTDOWN_SEC:-2.0}"
helper_inter_round_sec="${HELPER_INTER_ROUND_SEC:-3.0}"
helper_max_lag="${HELPER_MAX_LAG:-64}"
helper_input_device="${HELPER_INPUT_DEVICE:-${input_device}}"
helper_enabled="on"
pull_enabled="on"
local_score_enabled="on"
local_report_enabled="on"
spatial_channel_map=""
if [[ -n "${NOTES_TEMPLATE:-}" ]]; then
  notes_template="${NOTES_TEMPLATE}"
else
  notes_template='known-angle capture at {angle} deg'
fi
capture_label_prefix="${CAPTURE_LABEL_PREFIX:-angle}"
local_model="${LOCAL_MODEL:-${repo_root}/yamnet_with_embeddings.onnx}"
local_class_map="${LOCAL_CLASS_MAP:-${repo_root}/yamnet_class_map.csv}"
score_extra_args=()
run_id=""
local_work_dir=""
remote_work_dir=""
remote_channel_map_json=""
local_channel_map_json=""
local_captures_dir=""
local_scores_dir=""
local_report_dir=""

usage() {
  cat <<EOF
Usage:
  $(basename "$0") --angles 0,15,30 [options]

This script can run the channel-map preflight on the Orange Pi, drive
helper-guided known-angle capture over SSH, pull artifacts back locally, and
then run local replay scoring plus aggregate diagnostics.

Required:
  --angles CSV              Known angles to capture, in degrees

Optional:
  --labels CSV              Capture labels for the angle list (defaults to auto labels)
  --helper-labels CSV       Physical labels for channel helper rounds (defaults to mic1..micN)
  --skip-channel-helper     Skip the channel-correlation helper preflight
  --spatial-channel-map CSV Explicit spatial channel map override
  --host HOST               Orange Pi host (default: ${target_host})
  --user USER               SSH user (default: ${target_user})
  --port PORT               SSH port (default: ${target_port})
  --key PATH                SSH private key (default: ${ssh_key_path})
  --remote-root PATH        Repo root on the Orange Pi (default: ${remote_root})
  --local-work-root PATH    Local artifact root (default: ${local_work_root})
  --capture-sec SEC         Per-angle helper capture window (default: ${capture_sec})
  --capture-gap-sec SEC     Pause between prompted angles (default: ${capture_gap_sec})
  --countdown-sec SEC       Prompt countdown before each angle (default: ${countdown_sec})
  --helper-rounds N         Channel-helper rounds (default: ${helper_rounds})
  --helper-sample-sec SEC   Channel-helper capture window per round (default: ${helper_sample_sec})
  --helper-countdown-sec S  Channel-helper countdown per round (default: ${helper_countdown_sec})
  --helper-inter-round-sec S Channel-helper pause between rounds (default: ${helper_inter_round_sec})
  --helper-max-lag N        Channel-helper max lag (default: ${helper_max_lag})
  --helper-input-device Q   Channel-helper input device query (default: ${helper_input_device})
  --capture-label-prefix P  Prefix for generated angle labels (default: ${capture_label_prefix})
  --notes-template TEXT     Session note stored in helper artifacts
  --model PATH              Local ONNX model for replay scoring (default: ${local_model})
  --class-map PATH          Local class map CSV for replay scoring (default: ${local_class_map})
  --score-extra-args TOKEN  Extra replay arg token appended during local scoring (repeat once per token)
  --skip-local-score        Skip automatic local replay scoring after pullback
  --skip-local-report       Skip aggregate replay diagnostics after scoring
  --no-pull                 Do not pull remote artifacts back locally
  --help                    Show this message

Environment overrides:
  TARGET_HOST, TARGET_USER, TARGET_PORT, SSH_KEY_PATH
  REMOTE_ROOT, REMOTE_RUNTIME_DIR, REMOTE_WORK_ROOT, LOCAL_WORK_ROOT
  YAMNET_INPUT_DEVICE, YAMNET_SPATIAL_CHANNELS
  CAPTURE_SEC, CAPTURE_GAP_SEC, COUNTDOWN_SEC
  HELPER_ROUNDS, HELPER_SAMPLE_SEC, HELPER_COUNTDOWN_SEC, HELPER_INTER_ROUND_SEC
  HELPER_MAX_LAG, HELPER_INPUT_DEVICE, NOTES_TEMPLATE, CAPTURE_LABEL_PREFIX
  LOCAL_MODEL, LOCAL_CLASS_MAP
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

q() {
  printf '%q' "$1"
}

sanitize_label() {
  local label="$1"
  label="${label//[^[:alnum:]]/_}"
  label="${label##_}"
  label="${label%%_}"
  if [[ -z "${label}" ]]; then
    label="capture"
  fi
  printf '%s' "$label"
}

angle_to_label() {
  local angle="$1"
  local label="${angle//+/p}"
  label="${label//-/m}"
  label="${label//./p}"
  label="${label// /}"
  printf '%s' "${capture_label_prefix}_$(sanitize_label "${label}")"
}

join_by_comma() {
  local IFS=,
  printf '%s' "$*"
}

ssh_base=(ssh -i "${ssh_key_path}" -p "${target_port}" -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "${target_user}@${target_host}")

configure_ssh() {
  ssh_base=(
    ssh
    -i "${ssh_key_path}"
    -p "${target_port}"
    -o ConnectTimeout=10
    -o StrictHostKeyChecking=accept-new
    "${target_user}@${target_host}"
  )
}

build_remote_stdin_cmd() {
  local cmd="bash -s --"
  local arg=""
  local quoted=""
  for arg in "$@"; do
    printf -v quoted '%q' "${arg}"
    cmd+=" ${quoted}"
  done
  printf '%s' "${cmd}"
}

ssh_run() {
  "${ssh_base[@]}" "$@"
}

pull_path() {
  local remote_path="$1"
  local local_path="$2"
  mkdir -p "$(dirname "${local_path}")"
  if command -v rsync >/dev/null 2>&1; then
    rsync -az -e "ssh -i ${ssh_key_path} -p ${target_port} -o StrictHostKeyChecking=accept-new" \
      "${target_user}@${target_host}:${remote_path}" "${local_path}"
  else
    scp -i "${ssh_key_path}" -P "${target_port}" -o StrictHostKeyChecking=accept-new \
      "${target_user}@${target_host}:${remote_path}" "${local_path}"
  fi
}

remote_helper_preflight() {
  local helper_labels_csv="$1"
  local helper_output_json="$2"
  local rounds="$3"
  local sample_sec="$4"
  local countdown_sec="$5"
  local inter_round_sec="$6"
  local max_lag="$7"
  local input_device="$8"

  local remote_cmd=""
  remote_cmd="$(build_remote_stdin_cmd \
    "${remote_runtime_dir}" \
    "${helper_output_json}" \
    "${rounds}" \
    "${helper_labels_csv}" \
    "${sample_sec}" \
    "${countdown_sec}" \
    "${inter_round_sec}" \
    "${max_lag}" \
    "${input_device}")"

  ssh_run "${remote_cmd}" <<'REMOTE'
set -euo pipefail
remote_runtime_dir="$1"
helper_output_json="$2"
rounds="$3"
helper_labels_csv="$4"
sample_sec="$5"
countdown_sec="$6"
inter_round_sec="$7"
max_lag="$8"
input_device="$9"

mkdir -p "$(dirname "${helper_output_json}")"
helper_bin="${remote_runtime_dir}/target/release/channel_corr_helper"
if [[ ! -x "${helper_bin}" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    cd "${remote_runtime_dir}"
    cargo run --release --bin channel_corr_helper -- \
      --input-device "${input_device}" \
      --channels "${rounds}" \
      --rounds "${rounds}" \
      --labels "${helper_labels_csv}" \
      --sample-sec "${sample_sec}" \
      --countdown-sec "${countdown_sec}" \
      --inter-round-sec "${inter_round_sec}" \
      --max-lag "${max_lag}" \
      --enforce-one-to-one \
      --output-file "${helper_output_json}"
    exit 0
  fi
  echo "channel_corr_helper binary not found and cargo is unavailable on the Orange Pi" >&2
  exit 1
fi

cd "${remote_runtime_dir}"
"${helper_bin}" \
  --input-device "${input_device}" \
  --channels "${rounds}" \
  --rounds "${rounds}" \
  --labels "${helper_labels_csv}" \
  --sample-sec "${sample_sec}" \
  --countdown-sec "${countdown_sec}" \
  --inter-round-sec "${inter_round_sec}" \
  --max-lag "${max_lag}" \
  --enforce-one-to-one \
  --output-file "${helper_output_json}"
REMOTE
}

remote_known_angle_capture_session() {
  local remote_capture_dir="$1"
  local remote_output_json="$2"
  local angles_csv="$3"
  local labels_csv="$4"
  local notes="$5"
  local input_device="$6"
  local channels="$7"
  local sample_sec="$8"
  local countdown_sec="$9"
  local inter_round_sec="${10}"
  local capture_name_prefix="${11}"

  local remote_cmd=""
  remote_cmd="$(build_remote_stdin_cmd \
    "${remote_runtime_dir}" \
    "${remote_capture_dir}" \
    "${remote_output_json}" \
    "${angles_csv}" \
    "${labels_csv}" \
    "${notes}" \
    "${input_device}" \
    "${channels}" \
    "${sample_sec}" \
    "${countdown_sec}" \
    "${inter_round_sec}" \
    "${capture_name_prefix}")"

  ssh_run "${remote_cmd}" <<'REMOTE'
set -euo pipefail
remote_runtime_dir="$1"
remote_capture_dir="$2"
remote_output_json="$3"
angles_csv="$4"
labels_csv="$5"
notes="$6"
input_device="$7"
channels="$8"
sample_sec="$9"
countdown_sec="${10}"
inter_round_sec="${11}"
capture_name_prefix="${12}"

mkdir -p "${remote_capture_dir}" "$(dirname "${remote_output_json}")"
helper_bin="${remote_runtime_dir}/target/release/channel_corr_helper"
helper_args=(
  --session-mode known-angle-capture
  --input-device "${input_device}"
  --channels "${channels}"
  --sample-sec "${sample_sec}"
  --countdown-sec "${countdown_sec}"
  --inter-round-sec "${inter_round_sec}"
  --capture-dir "${remote_capture_dir}"
  --capture-name-prefix "${capture_name_prefix}"
  --capture-notes "${notes}"
  --angles-deg "${angles_csv}"
  --output-file "${remote_output_json}"
)
if [[ -n "${labels_csv}" ]]; then
  helper_args+=(--labels "${labels_csv}")
fi

if [[ ! -x "${helper_bin}" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    cd "${remote_runtime_dir}"
    cargo run --release --bin channel_corr_helper -- "${helper_args[@]}"
    exit 0
  fi
  echo "channel_corr_helper binary not found and cargo is unavailable on the Orange Pi" >&2
  exit 1
fi

cd "${remote_runtime_dir}"
"${helper_bin}" "${helper_args[@]}"
REMOTE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      target_host="$2"
      shift 2
      ;;
    --user)
      target_user="$2"
      shift 2
      ;;
    --port)
      target_port="$2"
      shift 2
      ;;
    --key)
      ssh_key_path="$2"
      shift 2
      ;;
    --remote-root)
      remote_root="$2"
      shift 2
      ;;
    --remote-work-root)
      remote_work_root="$2"
      shift 2
      ;;
    --local-work-root)
      local_work_root="$2"
      shift 2
      ;;
    --angles)
      angles_csv="$2"
      shift 2
      ;;
    --labels)
      labels_csv="$2"
      shift 2
      ;;
    --helper-labels)
      helper_labels_csv="$2"
      shift 2
      ;;
    --spatial-channel-map)
      spatial_channel_map="$2"
      shift 2
      ;;
    --helper-rounds)
      helper_rounds="$2"
      shift 2
      ;;
    --helper-sample-sec)
      helper_sample_sec="$2"
      shift 2
      ;;
    --helper-countdown-sec)
      helper_countdown_sec="$2"
      shift 2
      ;;
    --helper-inter-round-sec)
      helper_inter_round_sec="$2"
      shift 2
      ;;
    --helper-max-lag)
      helper_max_lag="$2"
      shift 2
      ;;
    --helper-input-device)
      helper_input_device="$2"
      shift 2
      ;;
    --capture-sec)
      capture_sec="$2"
      shift 2
      ;;
    --capture-gap-sec)
      capture_gap_sec="$2"
      shift 2
      ;;
    --countdown-sec)
      countdown_sec="$2"
      shift 2
      ;;
    --skip-channel-helper)
      helper_enabled="off"
      shift
      ;;
    --no-pull)
      pull_enabled="off"
      shift
      ;;
    --notes-template)
      notes_template="$2"
      shift 2
      ;;
    --capture-label-prefix)
      capture_label_prefix="$2"
      shift 2
      ;;
    --model)
      local_model="$2"
      shift 2
      ;;
    --class-map)
      local_class_map="$2"
      shift 2
      ;;
    --score-extra-args)
      score_extra_args+=("$2")
      shift 2
      ;;
    --skip-local-score)
      local_score_enabled="off"
      shift
      ;;
    --skip-local-report)
      local_report_enabled="off"
      shift
      ;;
    --help|-h)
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

need ssh
need python3
if ! command -v rsync >/dev/null 2>&1 && ! command -v scp >/dev/null 2>&1; then
  echo "missing required command: rsync or scp" >&2
  exit 1
fi

if [[ -z "${angles_csv}" ]]; then
  echo "missing required --angles" >&2
  usage >&2
  exit 2
fi

configure_ssh
if [[ -n "${remote_runtime_dir_override}" ]]; then
  remote_runtime_dir="${remote_runtime_dir_override}"
else
  remote_runtime_dir="${remote_root}/yamnet-rust"
fi
run_id="$(date +%Y%m%d_%H%M%S)"
local_work_dir="${local_work_root}/${run_id}"
remote_work_dir="${remote_work_root}/${run_id}"
remote_channel_map_json="${remote_work_dir}/channel-map/channel_map_latest.json"
local_channel_map_json="${local_work_dir}/channel-map/channel_map_latest.json"
local_captures_dir="${local_work_dir}/captures"
local_scores_dir="${local_work_dir}/scores"
local_report_dir="${local_work_dir}/report"

mkdir -p "${local_work_dir}"

IFS=, read -r -a angles_raw <<< "${angles_csv}"
angles=()
for angle in "${angles_raw[@]}"; do
  angle="$(trim "${angle}")"
  [[ -n "${angle}" ]] && angles+=("${angle}")
done

if [[ "${#angles[@]}" -eq 0 ]]; then
  echo "no angles provided" >&2
  exit 2
fi

if [[ -z "${labels_csv}" ]]; then
  labels=()
  for angle in "${angles[@]}"; do
    labels+=("$(angle_to_label "${angle}")")
  done
else
  IFS=, read -r -a labels_raw <<< "${labels_csv}"
  labels=()
  for label in "${labels_raw[@]}"; do
    label="$(trim "${label}")"
    [[ -n "${label}" ]] && labels+=("${label}")
  done
fi

if [[ "${#labels[@]}" -ne "${#angles[@]}" ]]; then
  echo "labels count (${#labels[@]}) must match angles count (${#angles[@]})" >&2
  exit 2
fi

if [[ -z "${helper_labels_csv}" ]]; then
  helper_labels=()
  for ((i = 1; i <= helper_rounds; i++)); do
    helper_labels+=("mic${i}")
  done
  helper_labels_csv="$(join_by_comma "${helper_labels[@]}")"
fi

IFS=, read -r -a helper_labels_check <<< "${helper_labels_csv}"
helper_labels_count=0
for helper_label in "${helper_labels_check[@]}"; do
  helper_label="$(trim "${helper_label}")"
  [[ -n "${helper_label}" ]] && helper_labels_count=$((helper_labels_count + 1))
done
if [[ "${helper_labels_count}" -ne "${helper_rounds}" ]]; then
  echo "helper labels count (${helper_labels_count}) must match helper rounds (${helper_rounds})" >&2
  exit 2
fi

helper_output_json="${remote_channel_map_json}"
spatial_map_csv="${spatial_channel_map}"
resolved_labels_csv="$(join_by_comma "${labels[@]}")"

echo "Run ID: ${run_id}"
echo "Orange Pi: ${target_user}@${target_host}:${target_port}"
echo "Remote workdir: ${remote_work_dir}"
echo "Local workdir:  ${local_work_dir}"

ssh_run "$(build_remote_stdin_cmd \
  "${remote_work_dir}" \
  "${remote_work_dir}/captures" \
  "${remote_work_dir}/channel-map")" <<'REMOTE'
set -euo pipefail
mkdir -p "$1" "$2" "$3"
REMOTE

if [[ "${helper_enabled}" == "on" && -z "${spatial_map_csv}" ]]; then
  echo
  echo "Channel map preflight: running channel_corr_helper on the Orange Pi"
  remote_helper_preflight \
    "${helper_labels_csv}" \
    "${helper_output_json}" \
    "${helper_rounds}" \
    "${helper_sample_sec}" \
    "${helper_countdown_sec}" \
    "${helper_inter_round_sec}" \
    "${helper_max_lag}" \
    "${helper_input_device}"

  pull_path "${helper_output_json}" "${local_channel_map_json}"
  spatial_map_csv="$(
    python3 - "${local_channel_map_json}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
csv = data.get("spatial_channel_map_csv", "")
if not csv:
    raise SystemExit("channel helper artifact missing spatial_channel_map_csv")
print(csv)
PY
  )"
  echo "Resolved spatial channel map: ${spatial_map_csv}"
elif [[ -z "${spatial_map_csv}" ]]; then
  echo "missing --spatial-channel-map and channel-helper preflight was skipped" >&2
  exit 2
fi

echo
echo "Known-angle captures: starting helper-guided capture session on the Orange Pi"
remote_known_angle_capture_session \
  "${remote_work_dir}/captures" \
  "${remote_work_dir}/known_angle_capture_latest.json" \
  "${angles_csv}" \
  "${resolved_labels_csv}" \
  "${notes_template}" \
  "${input_device}" \
  "${spatial_channels}" \
  "${capture_sec}" \
  "${countdown_sec}" \
  "${capture_gap_sec}" \
  "${capture_label_prefix}"

if [[ "${pull_enabled}" == "on" ]]; then
  echo
  echo "Pulling remote artifacts back to ${local_work_dir}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -az -e "ssh -i ${ssh_key_path} -p ${target_port} -o StrictHostKeyChecking=accept-new" \
      "${target_user}@${target_host}:${remote_work_root}/${run_id}/" \
      "${local_work_dir}/"
  else
    scp -r -i "${ssh_key_path}" -P "${target_port}" -o StrictHostKeyChecking=accept-new \
      "${target_user}@${target_host}:${remote_work_root}/${run_id}" \
      "${local_work_root}/"
  fi
  local_known_angle_json="${local_work_dir}/known_angle_capture_latest.json"
  if [[ -d "${local_captures_dir}" ]]; then
    python3 - "${local_captures_dir}" <<'PY'
import json
import pathlib
import sys

captures_dir = pathlib.Path(sys.argv[1])
for manifest_path in captures_dir.rglob("*_manifest.json"):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mono_name = pathlib.Path(data["mono_path"]).name
    data["mono_path"] = str(manifest_path.parent / mono_name)
    interleaved_path = data.get("interleaved_path")
    if interleaved_path:
        inter_name = pathlib.Path(interleaved_path).name
        data["interleaved_path"] = str(manifest_path.parent / inter_name)
    manifest_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
PY
  fi
  if [[ -f "${local_known_angle_json}" ]]; then
    python3 - "${local_known_angle_json}" "${local_captures_dir}" <<'PY'
import json
import pathlib
import sys

artifact_path = pathlib.Path(sys.argv[1])
local_capture_dir = pathlib.Path(sys.argv[2])
data = json.loads(artifact_path.read_text(encoding="utf-8"))
data["capture_dir"] = str(local_capture_dir)
captures = data.get("captures")
if isinstance(captures, list):
    for item in captures:
        if not isinstance(item, dict):
            continue
        manifest_path = item.get("manifest_path")
        if not manifest_path:
            continue
        manifest_name = pathlib.Path(manifest_path).name
        item["manifest_path"] = str(local_capture_dir / manifest_name)
artifact_path.write_text(
    json.dumps(data, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
  fi
fi

mkdir -p "${local_scores_dir}"
mkdir -p "${local_report_dir}"

if [[ "${pull_enabled}" != "on" ]]; then
  if [[ "${local_score_enabled}" == "on" || "${local_report_enabled}" == "on" ]]; then
    echo
    echo "Skipping local scoring/reporting because --no-pull was set."
  fi
  local_score_enabled="off"
  local_report_enabled="off"
fi

if [[ "${local_score_enabled}" == "on" ]]; then
  echo
  echo "Running local replay scoring"
  score_cmd=(
    bash "${repo_root}/yamnet-rust/tools/score_capture_dir.sh"
    --captures "${local_captures_dir}"
    --out-dir "${local_scores_dir}"
    --model "${local_model}"
    --class-map "${local_class_map}"
    --spatial-channel-map "${spatial_map_csv}"
    --orangepi-defaults
  )
  for extra_arg in "${score_extra_args[@]}"; do
    score_cmd+=(--extra-args "${extra_arg}")
  done
  "${score_cmd[@]}"
fi

if [[ "${local_report_enabled}" == "on" ]]; then
  echo
  echo "Running aggregate replay diagnostics"
  bash "${repo_root}/yamnet-rust/tools/replay_score_report.sh" \
    --scores "${local_scores_dir}" \
    --out-dir "${local_report_dir}"
  cargo run --manifest-path "${repo_root}/yamnet-rust/Cargo.toml" --bin runtime_log_report -- \
    --scores-dir "${local_scores_dir}" \
    --require-multi-source-log \
    --report-json "${local_report_dir}/runtime_log_report.json" \
    --report-text "${local_report_dir}/runtime_log_report.txt"
fi

echo
echo "Local captures: ${local_captures_dir}"
echo "Local scores:   ${local_scores_dir}"
echo "Local report:   ${local_report_dir}"
echo
if [[ "${pull_enabled}" == "on" ]]; then
  echo "Manual local scoring command:"
  echo "  bash yamnet-rust/tools/score_capture_dir.sh --captures ${local_captures_dir} --out-dir ${local_scores_dir} --model ${local_model} --class-map ${local_class_map} --spatial-channel-map ${spatial_map_csv} --orangepi-defaults"
  echo "Manual aggregate diagnostics:"
  echo "  bash yamnet-rust/tools/replay_score_report.sh --scores ${local_scores_dir} --out-dir ${local_report_dir}"
  echo "Manual runtime-log report:"
  echo "  cargo run --manifest-path yamnet-rust/Cargo.toml --bin runtime_log_report -- --scores-dir ${local_scores_dir} --require-multi-source-log --report-json ${local_report_dir}/runtime_log_report.json --report-text ${local_report_dir}/runtime_log_report.txt"
  echo
fi
echo "If you want the final channel map artifact only:"
echo "  ${local_channel_map_json}"
