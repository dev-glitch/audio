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

scp_base=()
ssh_base=()

configure_ssh() {
  ssh_base=(
    ssh
    -i "${SSH_KEY_PATH}"
    -p "${TARGET_PORT}"
    -o StrictHostKeyChecking=accept-new
    "${TARGET_USER}@${TARGET_HOST}"
  )
  scp_base=(
    scp
    -i "${SSH_KEY_PATH}"
    -P "${TARGET_PORT}"
    -o StrictHostKeyChecking=accept-new
  )
}

remote() {
  "${ssh_base[@]}" "$@"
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
need scp

if [[ -z "${REMOTE_ROOT}" ]]; then
  REMOTE_ROOT="/home/${TARGET_USER}/yamnet"
fi

configure_ssh

for path in \
  "${REPO_ROOT}/tools/orangepi/run_uma16_runtime.sh" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.service" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.env"; do
  [[ -f "${path}" ]] || {
    echo "missing required file: ${path}" >&2
    exit 1
  }
done

remote "mkdir -p ${REMOTE_ROOT}/tools/orangepi"

"${scp_base[@]}" \
  "${REPO_ROOT}/tools/orangepi/run_uma16_runtime.sh" \
  "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh"

"${scp_base[@]}" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.service" \
  "${TARGET_USER}@${TARGET_HOST}:/tmp/${SERVICE_NAME}"

"${scp_base[@]}" \
  "${REPO_ROOT}/tools/orangepi/yamnet-orangepi.env" \
  "${TARGET_USER}@${TARGET_HOST}:/tmp/yamnet-orangepi.env"

remote "chmod +x ${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh"

remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' install -m 0644 /tmp/${SERVICE_NAME} /etc/systemd/system/${SERVICE_NAME}"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' install -m 0644 /tmp/yamnet-orangepi.env /etc/default/yamnet-orangepi"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl daemon-reload"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl enable ${SERVICE_NAME}"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl restart ${SERVICE_NAME}"
remote "printf '%s\n' '${SUDO_PASSWORD}' | sudo -S -p '' systemctl --no-pager --full status ${SERVICE_NAME} | sed -n '1,40p'"
