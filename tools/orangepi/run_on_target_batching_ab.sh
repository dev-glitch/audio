#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

target_host="${TARGET_HOST:-192.168.77.2}"
target_user="${TARGET_USER:-orangepi}"
target_port="${TARGET_PORT:-22}"
ssh_key_path="${SSH_KEY_PATH:-}"
remote_root="${REMOTE_ROOT:-/home/orangepi/yamnet}"
trial_sec="${TRIAL_SEC:-45}"
settle_sec="${SETTLE_SEC:-3}"
beam_scan_step_deg="${BEAM_SCAN_STEP_DEG:-5}"
pipeline_queue_depth="${PIPELINE_QUEUE_DEPTH:-2}"
variants_csv="${VARIANTS:-current_default,batch_off,batch_on,beam_scan_on,candidate_default}"
run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
remote_work_root="${REMOTE_WORK_ROOT:-/tmp/yamnet-on-target-ab}"
local_work_root="${LOCAL_WORK_ROOT:-${repo_root}/artifacts/orangepi_on_target_ab}"
dry_run=0
pull_enabled=1
report_enabled=1

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]

Runs an Orange Pi live-runtime A/B matrix for beam batching and calibrated
DoA default comparisons. The script is host-side: it SSHes to the board, runs the
repo-local tools/orangepi/run_uma16_runtime.sh with per-trial environment
overrides, pulls artifacts back, and writes an operator summary.

No ONNX-vs-RKNN comparison is run by this harness.

Options:
  --host HOST              SSH host (default: ${target_host})
  --user USER              SSH user (default: ${target_user})
  --port PORT              SSH port (default: ${target_port})
  --key PATH               SSH identity file
  --remote-root PATH       Repo path on Orange Pi (default: ${remote_root})
  --trial-sec SECONDS      Per-variant runtime duration (default: ${trial_sec})
  --settle-sec SECONDS     Sleep between variants (default: ${settle_sec})
  --beam-step DEG          Beam-scan step for A/B variants (default: ${beam_scan_step_deg})
  --variants CSV           Variant list (default: ${variants_csv})
  --run-id ID              Artifact run id (default: timestamp)
  --remote-work-root PATH  Remote artifact root (default: ${remote_work_root})
  --local-work-root PATH   Local artifact root (default: ${local_work_root})
  --no-pull                Leave artifacts on the Orange Pi only
  --skip-local-report      Do not run runtime_log_report after pulling artifacts
  --dry-run                Print the matrix and commands without SSH
  -h, --help               Show this help

Built-in variants:
  current_default          No overrides; uses calibrated DoA defaults
  batch_off                Force YAMNET_BEAM_BATCH=off
  batch_on                 Force YAMNET_BEAM_BATCH=on
  beam_scan_on             Force YAMNET_DOA_BEAM_SCAN=on
  candidate_default        Force legacy beam-scan/band-voting comparison plus beam batching on
  pipeline_batch_on        Force beam batching and runtime pipeline on

Environment defaults can also be supplied with the matching uppercase names:
TARGET_HOST, TARGET_USER, TARGET_PORT, SSH_KEY_PATH, REMOTE_ROOT, TRIAL_SEC,
SETTLE_SEC, BEAM_SCAN_STEP_DEG, PIPELINE_QUEUE_DEPTH, VARIANTS, RUN_ID,
REMOTE_WORK_ROOT, LOCAL_WORK_ROOT.
USAGE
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
    --trial-sec)
      trial_sec="$2"
      shift 2
      ;;
    --settle-sec)
      settle_sec="$2"
      shift 2
      ;;
    --beam-step)
      beam_scan_step_deg="$2"
      shift 2
      ;;
    --variants)
      variants_csv="$2"
      shift 2
      ;;
    --run-id)
      run_id="$2"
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
    --no-pull)
      pull_enabled=0
      shift
      ;;
    --skip-local-report)
      report_enabled=0
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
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

remote_work_dir="${remote_work_root%/}/${run_id}"
local_work_dir="${local_work_root%/}/${run_id}"

ssh_args=(-p "${target_port}" -o BatchMode=yes -o StrictHostKeyChecking=accept-new)
if [[ -n "${ssh_key_path}" ]]; then
  ssh_args+=(-i "${ssh_key_path}")
fi
ssh_target="${target_user}@${target_host}"

trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "${value}"
}

split_variants() {
  local raw
  IFS=',' read -r -a raw <<< "${variants_csv}"
  variants=()
  local item
  for item in "${raw[@]}"; do
    item="$(trim "${item}")"
    [[ -n "${item}" ]] && variants+=("${item}")
  done
  if [[ ${#variants[@]} -eq 0 ]]; then
    echo "No variants selected" >&2
    exit 2
  fi
}

variant_env() {
  local variant="$1"
  case "${variant}" in
    current_default)
      ;;
    batch_off)
      printf '%s\n' "YAMNET_BEAM_BATCH=off"
      ;;
    batch_on)
      printf '%s\n' "YAMNET_BEAM_BATCH=on"
      ;;
    beam_scan_on)
      printf '%s\n' "YAMNET_DOA_BEAM_SCAN=on"
      printf '%s\n' "YAMNET_DOA_BEAM_SCAN_STEP_DEG=${beam_scan_step_deg}"
      ;;
    candidate_default)
      printf '%s\n' "YAMNET_BEAM_BATCH=on"
      printf '%s\n' "YAMNET_DOA_ROOM_PROFILE=small"
      printf '%s\n' "YAMNET_DOA_LAG_MODE=gcc-phat"
      printf '%s\n' "YAMNET_DOA_BAND_VOTING=on"
      printf '%s\n' "YAMNET_DOA_BAND_COUNT=3"
      printf '%s\n' "YAMNET_DOA_BEAM_SCAN=on"
      printf '%s\n' "YAMNET_DOA_BEAM_SCAN_STEP_DEG=${beam_scan_step_deg}"
      ;;
    pipeline_batch_on)
      printf '%s\n' "YAMNET_BEAM_BATCH=on"
      printf '%s\n' "YAMNET_PIPELINE=on"
      printf '%s\n' "YAMNET_PIPELINE_QUEUE_DEPTH=${pipeline_queue_depth}"
      ;;
    *)
      echo "Unknown variant '${variant}'" >&2
      exit 2
      ;;
  esac
}

print_matrix() {
  echo "Orange Pi on-target batching/default A/B matrix"
  echo "  target: ${ssh_target}:${target_port}"
  echo "  remote repo: ${remote_root}"
  echo "  remote artifacts: ${remote_work_dir}"
  echo "  local artifacts: ${local_work_dir}"
  echo "  trial seconds: ${trial_sec}"
  echo "  variants:"
  local variant env_line
  local -a envs
  for variant in "${variants[@]}"; do
    echo "    - ${variant}"
    envs=()
    while IFS= read -r env_line; do
      envs+=("${env_line}")
    done < <(variant_env "${variant}")
    if [[ ${#envs[@]} -eq 0 ]]; then
      echo "      env: current launcher/runtime defaults"
    else
      printf '      env: %s\n' "${envs[@]}"
    fi
  done
}

run_remote_variant() {
  local variant="$1"
  local variant_remote_dir="${remote_work_dir}/${variant}"
  local env_line
  local -a envs
  envs=()
  while IFS= read -r env_line; do
    envs+=("${env_line}")
  done < <(variant_env "${variant}")

  echo "Running remote variant: ${variant}"
  ssh "${ssh_args[@]}" "${ssh_target}" \
    "bash -s --" \
    "${remote_root}" \
    "${variant_remote_dir}" \
    "${trial_sec}" \
    "${variant}" \
    "${envs[@]}" <<'REMOTE_SCRIPT'
set -euo pipefail
remote_root="$1"
variant_dir="$2"
trial_sec="$3"
variant="$4"
shift 4
mkdir -p "${variant_dir}"
{
  echo "variant=${variant}"
  echo "trial_sec=${trial_sec}"
  echo "remote_root=${remote_root}"
  echo "started_at=$(date -Is)"
  if [[ $# -gt 0 ]]; then
    printf '%s\n' "$@"
  else
    echo "env_overrides=current launcher/runtime defaults"
  fi
} > "${variant_dir}/manifest.txt"

set +e
timeout "${trial_sec}" env "$@" \
  YAMNET_TUNED_ENV_FILE=off \
  YAMNET_RECOGNITION_LOG_FILE="${variant_dir}/recognition.csv" \
  YAMNET_DOA_LOG_FILE="${variant_dir}/doa.csv" \
  YAMNET_MULTI_SOURCE_LOG_FILE="${variant_dir}/multi_source.jsonl" \
  YAMNET_LATENCY_LOG_FILE="${variant_dir}/latency.jsonl" \
  bash "${remote_root}/tools/orangepi/run_uma16_runtime.sh" \
  > "${variant_dir}/runtime.stdout.log" \
  2> "${variant_dir}/runtime.stderr.log"
rc=$?
set -e
echo "${rc}" > "${variant_dir}/exit_code"
date -Is > "${variant_dir}/finished_at.txt"
exit 0
REMOTE_SCRIPT
}

pull_artifacts() {
  mkdir -p "${local_work_dir}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -az --delete -e "ssh ${ssh_args[*]}" \
      "${ssh_target}:${remote_work_dir}/" \
      "${local_work_dir}/"
  else
    scp "${ssh_args[@]}" -r \
      "${ssh_target}:${remote_work_dir}/." \
      "${local_work_dir}/"
  fi
}

run_local_reports() {
  [[ "${report_enabled}" == "1" ]] || return 0
  [[ -d "${local_work_dir}" ]] || return 0
  local variant variant_dir
  for variant in "${variants[@]}"; do
    variant_dir="${local_work_dir}/${variant}"
    [[ -d "${variant_dir}" ]] || continue
    if [[ -f "${variant_dir}/recognition.csv" || -f "${variant_dir}/doa.csv" || -f "${variant_dir}/multi_source.jsonl" ]]; then
      echo "Summarizing variant: ${variant}"
      cargo run --manifest-path "${repo_root}/yamnet-rust/Cargo.toml" --bin runtime_log_report -- \
        --run-dir "${variant_dir}" \
        --report-json "${variant_dir}/runtime_log_report.json" \
        --report-text "${variant_dir}/runtime_log_report.txt" \
        > "${variant_dir}/runtime_log_report.stdout.log" \
        2> "${variant_dir}/runtime_log_report.stderr.log" || {
          echo "runtime_log_report failed for ${variant}; see ${variant_dir}/runtime_log_report.stderr.log" >&2
        }
    fi
  done
}

write_operator_summary() {
  mkdir -p "${local_work_dir}"
  local summary="${local_work_dir}/operator_summary.md"
  {
    echo "# Orange Pi On-Target Batching/Default A/B"
    echo
    echo "- run_id: ${run_id}"
    echo "- target: ${ssh_target}:${target_port}"
    echo "- remote_repo: ${remote_root}"
    echo "- remote_artifacts: ${remote_work_dir}"
    echo "- local_artifacts: ${local_work_dir}"
    echo "- trial_sec: ${trial_sec}"
    echo "- note: This harness does not run ONNX-vs-RKNN comparison and does not promote defaults."
    echo
    echo "## Variants"
    local variant variant_dir exit_code runtime_line report_line env_line
    local -a envs
    for variant in "${variants[@]}"; do
      variant_dir="${local_work_dir}/${variant}"
      echo
      echo "### ${variant}"
      envs=()
      while IFS= read -r env_line; do
        envs+=("${env_line}")
      done < <(variant_env "${variant}")
      if [[ ${#envs[@]} -eq 0 ]]; then
        echo "- env: current launcher/runtime defaults"
      else
        printf -- "- env: %s\n" "${envs[@]}"
      fi
      if [[ -f "${variant_dir}/exit_code" ]]; then
        exit_code="$(tr -d '\r\n' < "${variant_dir}/exit_code")"
        echo "- exit_code: ${exit_code}"
      else
        echo "- exit_code: unavailable"
      fi
      runtime_line="$(grep -h "Runtime stats" "${variant_dir}/runtime.stdout.log" "${variant_dir}/runtime.stderr.log" 2>/dev/null | tail -n 1 || true)"
      if [[ -n "${runtime_line}" ]]; then
        echo "- runtime_stats: ${runtime_line}"
      fi
      report_line="$(grep -h "speed_pass" "${variant_dir}/runtime_log_report.txt" 2>/dev/null | tail -n 1 || true)"
      if [[ -n "${report_line}" ]]; then
        echo "- report: ${report_line}"
      fi
      echo "- artifacts: ${variant_dir}"
    done
    echo
    echo "## Promotion Rule"
    echo
    echo "Keep current deployment defaults until on-device A/B evidence shows stable p90 timing, no regression in runtime counters, and better fixed-angle DoA quality. Quiet-room false-positive validation is still a separate required pass."
  } > "${summary}"
  echo "Wrote ${summary}"
}

split_variants
print_matrix

if [[ "${dry_run}" == "1" ]]; then
  echo "Dry run only; no SSH commands executed."
  exit 0
fi

ssh "${ssh_args[@]}" "${ssh_target}" "mkdir -p $(printf '%q' "${remote_work_dir}")"

for variant in "${variants[@]}"; do
  run_remote_variant "${variant}"
  if [[ "${settle_sec}" != "0" ]]; then
    sleep "${settle_sec}"
  fi
done

if [[ "${pull_enabled}" == "1" ]]; then
  pull_artifacts
  run_local_reports
  write_operator_summary
else
  echo "Artifact pull disabled. Remote artifacts remain at ${ssh_target}:${remote_work_dir}"
fi
