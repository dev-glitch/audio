#!/usr/bin/env bash
set -euo pipefail

TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
REMOTE_ROOT="${REMOTE_ROOT:-}"
REMOTE_RUNTIME_DIR="${REMOTE_RUNTIME_DIR:-}"
EXPECT_UMA_USB_ID="${EXPECT_UMA_USB_ID:-2752:0019}"
EXPECT_UMA_NAME="${EXPECT_UMA_NAME:-miniDSP UMA16v2}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--host HOST] [--user USER] [--port PORT]

Verifies that the Orange Pi is reachable over the isolated direct Ethernet link
and is in a usable state for the UMA-16 runtime path.

Checks performed:
  1. SSH reachability
  2. OS and kernel identity
  3. USB audio kernel config
  4. UMA USB presence
  5. ALSA card enumeration
  6. Runtime bundle presence
  7. Optional input-device listing if the runtime bundle is present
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

if [[ -z "${REMOTE_ROOT}" ]]; then
  REMOTE_ROOT="/home/${TARGET_USER}/yamnet"
fi
if [[ -z "${REMOTE_RUNTIME_DIR}" ]]; then
  REMOTE_RUNTIME_DIR="${REMOTE_ROOT}/yamnet-rust"
fi

configure_ssh

remote '
set -euo pipefail

echo "== Identity =="
echo "host=$(hostname)"
echo "user=$(id -un)"
echo "kernel=$(uname -r)"
findmnt -no SOURCE,FSTYPE,TARGET /
sed -n "1,4p" /etc/os-release
echo

echo "== Network =="
ip -br addr
echo

echo "== Board Image Markers =="
if [[ -f /boot/armbianEnv.txt ]]; then
  echo "armbian_env=present"
else
  echo "armbian_env=absent"
fi
echo

echo "== USB Audio Support =="
config_path="/boot/config-$(uname -r)"
snd_usb_audio_cfg=""
usb_audio_cfg=""
if [[ -f "$config_path" ]]; then
  snd_usb_audio_cfg="$(grep -E "^CONFIG_SND_USB_AUDIO=" "$config_path" || true)"
  usb_audio_cfg="$(grep -E "^CONFIG_USB_AUDIO=" "$config_path" || true)"
  [[ -n "$snd_usb_audio_cfg" ]] && echo "$snd_usb_audio_cfg"
  [[ -n "$usb_audio_cfg" ]] && echo "$usb_audio_cfg"
else
  echo "kernel_config_missing=$config_path"
fi
case "$snd_usb_audio_cfg" in
  CONFIG_SND_USB_AUDIO=y)
    echo "snd_usb_audio=built_in"
    ;;
  CONFIG_SND_USB_AUDIO=m)
    lsmod | grep snd_usb_audio || echo "snd_usb_audio=module_not_loaded"
    ;;
  *)
    lsmod | grep snd_usb_audio || echo "snd_usb_audio=unknown"
    ;;
esac
echo

echo "== USB Devices =="
lsusb
echo

echo "== ALSA =="
cat /proc/asound/cards || true
echo
arecord -l || true
echo

echo "== Runtime Service =="
if [[ -f /etc/systemd/system/yamnet-orangepi.service ]]; then
  echo "yamnet_service_enabled=$(systemctl is-enabled yamnet-orangepi.service 2>/dev/null || true)"
  echo "yamnet_service_active=$(systemctl is-active yamnet-orangepi.service 2>/dev/null || true)"
else
  echo "yamnet_service=absent"
fi
echo

echo "== Runtime Bundle =="
if [[ -x "'"${REMOTE_RUNTIME_DIR}"'/target/release/yamnet-rust" ]]; then
  echo "yamnet_rust=present"
else
  echo "yamnet_rust=missing"
fi
if [[ -x "'"${REMOTE_RUNTIME_DIR}"'/target/release/speed_pass" ]]; then
  echo "speed_pass=present"
else
  echo "speed_pass=missing"
fi
for path in \
  "'"${REMOTE_ROOT}"'/yamnet_with_embeddings.onnx" \
  "'"${REMOTE_ROOT}"'/yamnet_class_map.csv" \
  "'"${REMOTE_RUNTIME_DIR}"'/models/rescue_combined_head.json"; do
  if [[ -f "$path" ]]; then
    echo "asset_present=$path"
  else
    echo "asset_missing=$path"
  fi
done
echo

echo "== Runtime Integrity =="
if [[ -x "'"${REMOTE_ROOT}"'/tools/orangepi/verify_runtime_bundle_remote.sh" ]]; then
  if "'"${REMOTE_ROOT}"'/tools/orangepi/verify_runtime_bundle_remote.sh"; then
    echo "runtime_bundle_verifier=ok"
  else
    echo "runtime_bundle_verifier=failed"
  fi
else
  echo "runtime_bundle_verifier=missing"
fi
echo

if [[ -x "'"${REMOTE_RUNTIME_DIR}"'/target/release/yamnet-rust" ]]; then
  echo "== Input Devices =="
  cd "'"${REMOTE_RUNTIME_DIR}"'"
  ./target/release/yamnet-rust --list-input-devices || true
  echo
fi

if lsusb | grep -q "'"${EXPECT_UMA_USB_ID}"'"; then
  echo "uma_usb_id=present"
else
  echo "uma_usb_id=missing"
fi

if lsusb | grep -q "'"${EXPECT_UMA_NAME}"'"; then
  echo "uma_usb_name=present"
else
  echo "uma_usb_name=missing"
fi
'
