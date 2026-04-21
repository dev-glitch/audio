#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
SERVICE_NAME="${SERVICE_NAME:-yamnet-orangepi.service}"
REMOTE_ROOT="${REMOTE_ROOT:-}"
SUDO_PASSWORD="${SUDO_PASSWORD:-orangepi}"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Installs the Orange Pi runtime launcher and systemd service over the direct-link SSH path.

Defaults:
  host: ${TARGET_HOST}
  user: ${TARGET_USER}
  service: ${SERVICE_NAME}

Expected login:
  ssh -i ${SSH_KEY_PATH} ${TARGET_USER}@${TARGET_HOST}
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

ssh_base=()

configure_ssh() {
  ssh_base=(
    ssh
    -i "${SSH_KEY_PATH}"
    -p "${TARGET_PORT}"
    -o StrictHostKeyChecking=accept-new
    "${TARGET_USER}@${TARGET_HOST}"
  )
}

remote() {
  "${ssh_base[@]}" "$@"
}

sha256_file() {
  python3 - "$1" <<'PY'
import hashlib
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
hasher = hashlib.sha256()
with path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
        hasher.update(chunk)
print(hasher.hexdigest())
PY
}

remote_sha256() {
  remote "python3 - '$1' <<'PY'
import hashlib
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
hasher = hashlib.sha256()
with path.open(\"rb\") as fh:
    for chunk in iter(lambda: fh.read(1024 * 1024), b\"\"):
        hasher.update(chunk)
print(hasher.hexdigest())
PY"
}

verify_remote_hash() {
  local local_path="$1"
  local remote_path="$2"
  local label="$3"
  local expected actual
  expected="$(sha256_file "${local_path}")"
  actual="$(remote_sha256 "${remote_path}")"
  if [[ "${expected}" != "${actual}" ]]; then
    echo "${label} hash mismatch after transfer: ${remote_path}" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual:   ${actual}" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      TARGET_HOST="$2"
      shift 2
      ;;
    --user)
      TARGET_USER="$2"
      shift 2
      ;;
    --port)
      TARGET_PORT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

need ssh
need tar
need python3

if [[ -z "${REMOTE_ROOT}" ]]; then
  REMOTE_ROOT="/home/${TARGET_USER}/yamnet"
fi

configure_ssh
cargo run --manifest-path "${REPO_ROOT}/yamnet-rust/Cargo.toml" --bin orangepi_preflight -- --mode service-install

for path in \
  "${REPO_ROOT}/tools/orangepi/run_uma16_runtime.sh" \
  "${REPO_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.service" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.env"; do
  [[ -f "${path}" ]] || {
    echo "missing required file: ${path}" >&2
    exit 1
  }
done

stage_dir="$(mktemp -d)"
trap 'rm -rf "${stage_dir}"' EXIT
mkdir -p "${stage_dir}/tools/orangepi"
cp "${REPO_ROOT}/tools/orangepi/run_uma16_runtime.sh" "${stage_dir}/tools/orangepi/run_uma16_runtime.sh"
cp "${REPO_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh" "${stage_dir}/tools/orangepi/verify_runtime_bundle_remote.sh"
cp "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.service" "${stage_dir}/yamnet-orangepi.service"
cp "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.env" "${stage_dir}/yamnet-orangepi.env"

remote "mkdir -p '${REMOTE_ROOT}/.install_stage' '${REMOTE_ROOT}/tools/orangepi'"
tar -C "${stage_dir}" -cf - . | remote "tar -C '${REMOTE_ROOT}/.install_stage' -xf -"

remote "cp '${REMOTE_ROOT}/.install_stage/tools/orangepi/run_uma16_runtime.sh' '${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh'"
remote "cp '${REMOTE_ROOT}/.install_stage/tools/orangepi/verify_runtime_bundle_remote.sh' '${REMOTE_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh'"
remote "cp '${REMOTE_ROOT}/.install_stage/yamnet-orangepi.service' '/tmp/${SERVICE_NAME}'"
remote "cp '${REMOTE_ROOT}/.install_stage/yamnet-orangepi.env' '/tmp/yamnet-orangepi.env'"
remote "chmod +x '${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh' '${REMOTE_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh'"

verify_remote_hash \
  "${REPO_ROOT}/tools/orangepi/run_uma16_runtime.sh" \
  "${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh" \
  "launcher"
verify_remote_hash \
  "${REPO_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh" \
  "${REMOTE_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh" \
  "remote verifier"
verify_remote_hash \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.service" \
  "/tmp/${SERVICE_NAME}" \
  "service unit"
verify_remote_hash \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.env" \
  "/tmp/yamnet-orangepi.env" \
  "env file"

remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemd-analyze verify '/tmp/${SERVICE_NAME}'"
remote "ENV_FILE='/tmp/yamnet-orangepi.env' SERVICE_FILE='/tmp/${SERVICE_NAME}' '${REMOTE_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh'"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' install -m 0644 '/tmp/${SERVICE_NAME}' '/etc/systemd/system/${SERVICE_NAME}'"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' install -m 0644 '/tmp/yamnet-orangepi.env' '/etc/default/yamnet-orangepi'"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl daemon-reload"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl enable ${SERVICE_NAME}"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl restart ${SERVICE_NAME}"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl --no-pager --full status ${SERVICE_NAME} | sed -n '1,40p'"
remote "rm -rf '${REMOTE_ROOT}/.install_stage' '/tmp/${SERVICE_NAME}' '/tmp/yamnet-orangepi.env'"
