#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
TARGET_TRIPLE="${TARGET_TRIPLE:-aarch64-unknown-linux-gnu}"
REMOTE_ROOT="${REMOTE_ROOT:-~/yamnet}"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Copies the host-built Orange Pi runtime bundle over the isolated direct Ethernet link.

Expected local artifacts:
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/yamnet-rust
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/speed_pass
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
    -o ConnectTimeout=5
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

main() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  need ssh
  need scp

  configure_ssh

  for path in \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/yamnet-rust" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/speed_pass" \
    "${REPO_ROOT}/yamnet_with_embeddings.onnx" \
    "${REPO_ROOT}/yamnet_class_map.csv" \
    "${REPO_ROOT}/yamnet-rust/models/rescue_combined_head.json"; do
    [[ -f "${path}" ]] || {
      echo "missing required file: ${path}" >&2
      exit 1
    }
  done

  "${ssh_base[@]}" "mkdir -p ${REMOTE_ROOT}/yamnet-rust/target/release ${REMOTE_ROOT}/yamnet-rust/models"

  "${scp_base[@]}" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/yamnet-rust" \
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/yamnet-rust/target/release/yamnet-rust"

  "${scp_base[@]}" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/speed_pass" \
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/yamnet-rust/target/release/speed_pass"

  "${scp_base[@]}" \
    "${REPO_ROOT}/yamnet_with_embeddings.onnx" \
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/yamnet_with_embeddings.onnx"

  "${scp_base[@]}" \
    "${REPO_ROOT}/yamnet_class_map.csv" \
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/yamnet_class_map.csv"

  "${scp_base[@]}" \
    "${REPO_ROOT}/yamnet-rust/models/rescue_combined_head.json" \
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_ROOT}/yamnet-rust/models/rescue_combined_head.json"

  "${ssh_base[@]}" "chmod +x ${REMOTE_ROOT}/yamnet-rust/target/release/yamnet-rust ${REMOTE_ROOT}/yamnet-rust/target/release/speed_pass"
  "${ssh_base[@]}" "cd ${REMOTE_ROOT}/yamnet-rust && ./target/release/yamnet-rust --list-input-devices || true"
}

main "$@"
