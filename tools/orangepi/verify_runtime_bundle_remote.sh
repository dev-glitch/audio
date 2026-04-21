#!/usr/bin/env bash
set -euo pipefail

TARGET_USER="${TARGET_USER:-orangepi}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/${TARGET_USER}/yamnet}"
REMOTE_RUNTIME_DIR="${REMOTE_RUNTIME_DIR:-${REMOTE_ROOT}/yamnet-rust}"
SERVICE_NAME="${SERVICE_NAME:-yamnet-orangepi.service}"
ENV_FILE="${ENV_FILE:-/etc/default/yamnet-orangepi}"
SERVICE_FILE="${SERVICE_FILE:-/etc/systemd/system/${SERVICE_NAME}}"

failures=0

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

fail() {
  echo "runtime_bundle_verifier: $1" >&2
  failures=$((failures + 1))
}

check_exists() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    fail "${label} missing: ${path}"
    return 1
  fi
  return 0
}

check_magic() {
  local path="$1"
  local expected_hex="$2"
  local label="$3"
  local actual
  actual="$(python3 - "$path" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
with path.open("rb") as fh:
    data = fh.read(4)
print(data.hex())
PY
)"
  if [[ "$actual" != "$expected_hex" ]]; then
    fail "${label} header mismatch at ${path}: expected ${expected_hex}, got ${actual}"
  fi
}

check_first_line_prefix() {
  local path="$1"
  local prefix="$2"
  local label="$3"
  local line
  line="$(head -n 1 "$path" || true)"
  if [[ "$line" != "$prefix"* ]]; then
    fail "${label} first line mismatch at ${path}: expected prefix ${prefix@Q}, got ${line@Q}"
  fi
}

need python3

launcher="${REMOTE_ROOT}/tools/orangepi/run_uma16_runtime.sh"
verifier="${REMOTE_ROOT}/tools/orangepi/verify_runtime_bundle_remote.sh"
runtime_bin="${REMOTE_RUNTIME_DIR}/target/release/yamnet-rust"
speed_pass_bin="${REMOTE_RUNTIME_DIR}/target/release/speed_pass"
live_view_bin="${REMOTE_RUNTIME_DIR}/target/release/orangepi_live_view"
model="${REMOTE_ROOT}/yamnet_with_embeddings.onnx"
class_map="${REMOTE_ROOT}/yamnet_class_map.csv"
custom_head="${REMOTE_RUNTIME_DIR}/models/rescue_combined_head.json"

check_exists "$launcher" "launcher" && check_first_line_prefix "$launcher" "#!" "launcher"
check_exists "$verifier" "remote verifier" && check_first_line_prefix "$verifier" "#!" "remote verifier"
check_exists "$runtime_bin" "runtime binary" && check_magic "$runtime_bin" "7f454c46" "runtime binary"
check_exists "$speed_pass_bin" "speed_pass binary" && check_magic "$speed_pass_bin" "7f454c46" "speed_pass binary"
if [[ -f "$live_view_bin" ]]; then
  check_magic "$live_view_bin" "7f454c46" "live-view binary"
fi
check_exists "$model" "onnx model"
check_exists "$class_map" "class map" && check_first_line_prefix "$class_map" "index,mid,display_name" "class map"
check_exists "$custom_head" "custom head"
if check_exists "$ENV_FILE" "env file"; then
  grep -q '^YAMNET_INPUT_DEVICE=' "$ENV_FILE" || fail "env file missing YAMNET_INPUT_DEVICE"
fi

if [[ -f "$SERVICE_FILE" ]]; then
  check_first_line_prefix "$SERVICE_FILE" "[Unit]" "service unit"
fi

if [[ "$failures" -ne 0 ]]; then
  exit 1
fi

echo "runtime_bundle_verifier=ok"
