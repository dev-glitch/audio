#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
TARGET_TRIPLE="${TARGET_TRIPLE:-aarch64-unknown-linux-gnu}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/${TARGET_USER}/yamnet}"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Copies the host-built Orange Pi runtime bundle over the isolated direct Ethernet link.

Expected local artifacts:
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/yamnet-rust
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/speed_pass
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/orangepi_live_view
  ${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/max7219_boot_blink

If only the MAX7219 service needs updating and the SD-card image/sysroot is not
available, build that binary with:
  ${REPO_ROOT}/tools/orangepi/build_max7219_boot_blink.sh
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
    -o ConnectTimeout=5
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

verify_remote_magic() {
  local remote_path="$1"
  local expected_hex="$2"
  local label="$3"
  local actual
  actual="$(remote "python3 - '${remote_path}' <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
with path.open('rb') as fh:
    print(fh.read(4).hex())
PY")"
  if [[ "${actual}" != "${expected_hex}" ]]; then
    echo "${label} header mismatch after transfer: ${remote_path}" >&2
    echo "  expected: ${expected_hex}" >&2
    echo "  actual:   ${actual}" >&2
    exit 1
  fi
}

main() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  need ssh
  need tar
  need python3

  configure_ssh
  cargo run --manifest-path "${REPO_ROOT}/yamnet-rust/Cargo.toml" --bin orangepi_preflight -- \
    --mode deploy-bundle \
    --target-triple "${TARGET_TRIPLE}"

  local_bin="${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/yamnet-rust"
  local_speed_pass="${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/speed_pass"
  local_live_view="${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/orangepi_live_view"
  local_max7219_boot_blink="${REPO_ROOT}/yamnet-rust/target/${TARGET_TRIPLE}/release/max7219_boot_blink"
  local_model="${REPO_ROOT}/yamnet_with_embeddings.onnx"
  local_class_map="${REPO_ROOT}/yamnet_class_map.csv"
  local_custom_head="${REPO_ROOT}/yamnet-rust/models/rescue_combined_head.json"

  stage_dir="$(mktemp -d)"
  trap 'rm -rf "${stage_dir}"' EXIT
  mkdir -p "${stage_dir}/yamnet-rust/target/release" "${stage_dir}/yamnet-rust/models"
  cp "${local_bin}" "${stage_dir}/yamnet-rust/target/release/yamnet-rust"
  cp "${local_speed_pass}" "${stage_dir}/yamnet-rust/target/release/speed_pass"
  cp "${local_live_view}" "${stage_dir}/yamnet-rust/target/release/orangepi_live_view"
  cp "${local_max7219_boot_blink}" "${stage_dir}/yamnet-rust/target/release/max7219_boot_blink"
  cp "${local_model}" "${stage_dir}/yamnet_with_embeddings.onnx"
  cp "${local_class_map}" "${stage_dir}/yamnet_class_map.csv"
  cp "${local_custom_head}" "${stage_dir}/yamnet-rust/models/rescue_combined_head.json"

  remote "mkdir -p '${REMOTE_ROOT}'"
  tar -C "${stage_dir}" -cf - . | remote "tar -C '${REMOTE_ROOT}' -xf -"

  verify_remote_hash "${local_bin}" "${REMOTE_ROOT}/yamnet-rust/target/release/yamnet-rust" "runtime binary"
  verify_remote_hash "${local_speed_pass}" "${REMOTE_ROOT}/yamnet-rust/target/release/speed_pass" "speed_pass binary"
  verify_remote_hash "${local_live_view}" "${REMOTE_ROOT}/yamnet-rust/target/release/orangepi_live_view" "live-view binary"
  verify_remote_hash "${local_max7219_boot_blink}" "${REMOTE_ROOT}/yamnet-rust/target/release/max7219_boot_blink" "MAX7219 boot blink binary"
  verify_remote_hash "${local_model}" "${REMOTE_ROOT}/yamnet_with_embeddings.onnx" "onnx model"
  verify_remote_hash "${local_class_map}" "${REMOTE_ROOT}/yamnet_class_map.csv" "class map"
  verify_remote_hash "${local_custom_head}" "${REMOTE_ROOT}/yamnet-rust/models/rescue_combined_head.json" "custom head"
  verify_remote_magic "${REMOTE_ROOT}/yamnet-rust/target/release/yamnet-rust" "7f454c46" "runtime binary"
  verify_remote_magic "${REMOTE_ROOT}/yamnet-rust/target/release/speed_pass" "7f454c46" "speed_pass binary"
  verify_remote_magic "${REMOTE_ROOT}/yamnet-rust/target/release/orangepi_live_view" "7f454c46" "live-view binary"
  verify_remote_magic "${REMOTE_ROOT}/yamnet-rust/target/release/max7219_boot_blink" "7f454c46" "MAX7219 boot blink binary"

  remote "chmod +x '${REMOTE_ROOT}/yamnet-rust/target/release/yamnet-rust' '${REMOTE_ROOT}/yamnet-rust/target/release/speed_pass' '${REMOTE_ROOT}/yamnet-rust/target/release/orangepi_live_view' '${REMOTE_ROOT}/yamnet-rust/target/release/max7219_boot_blink'"
  remote "cd '${REMOTE_ROOT}/yamnet-rust' && ./target/release/yamnet-rust --list-input-devices || true"
}

main "$@"
