#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_HOST="${TARGET_HOST:-}"
TARGET_PORT="${TARGET_PORT:-22}"
LAN_DEVICE="${LAN_DEVICE:-}"
STATIC_FALLBACK_HOST="${STATIC_FALLBACK_HOST:-192.168.77.2}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
REMOTE_REPO="${REMOTE_REPO:-~/yamnet}"
STARTUP_SILENCE_RMS="${STARTUP_SILENCE_RMS:-0.0015}"
DOA_MIN_CONFIDENCE="${DOA_MIN_CONFIDENCE:-0.00002}"
DOA_SECTOR="${DOA_SECTOR:-full}"
DOA_OUTPUT_FRAME="${DOA_OUTPUT_FRAME:-uma16-board}"
DOA_OFFSET_DEG="${DOA_OFFSET_DEG:--7}"
DOA_ROOM_PROFILE="${DOA_ROOM_PROFILE:-small}"
DOA_LAG_MODE="${DOA_LAG_MODE:-gcc-phat}"
DOA_MIN_VALID_PAIRS="${DOA_MIN_VALID_PAIRS:-1}"
DOA_BAND_VOTING="${DOA_BAND_VOTING:-off}"
DOA_BAND_COUNT="${DOA_BAND_COUNT:-1}"
DOA_BEAM_SCAN="${DOA_BEAM_SCAN:-off}"
DOA_BEAM_SCAN_STEP_DEG="${DOA_BEAM_SCAN_STEP_DEG:-5}"
DOA_INLIER_THRESHOLD_SAMPLES="${DOA_INLIER_THRESHOLD_SAMPLES:-10}"
DOA_JUMP_GUARD_DEG="${DOA_JUMP_GUARD_DEG:-15}"
DOA_JUMP_CONFIRM_FRAMES="${DOA_JUMP_CONFIRM_FRAMES:-12}"
SPATIAL_CHANNEL_MAP="${SPATIAL_CHANNEL_MAP:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
RECOGNITION_LOG_FILE="${RECOGNITION_LOG_FILE:-/tmp/yamnet-orangepi-recognition.csv}"
DOA_LOG_FILE="${DOA_LOG_FILE:-/tmp/yamnet-orangepi-doa.csv}"
LIVE_ARGS_DEFAULT=(
  --model ../yamnet_with_embeddings.onnx
  --class-map ../yamnet_class_map.csv
  --custom-head models/rescue_combined_head.json
  --input-device uma
  --channel-mode first
  --input-gain 16
  --mic-preset uma16
  --spatial-channels 16
  --spatial-channel-map "${SPATIAL_CHANNEL_MAP}"
  --num-beams 3
  --hop-sec 0.48
  --startup-silence-sec 0
  --startup-silence-rms "${STARTUP_SILENCE_RMS}"
  --min-rms 0.0001
  --doa-min-rms 0.0002
  --doa-min-confidence "${DOA_MIN_CONFIDENCE}"
  --doa-smooth-alpha 0.70
  --doa-hold-frames 2
  --doa-sector "${DOA_SECTOR}"
  --doa-output-frame "${DOA_OUTPUT_FRAME}"
  --doa-offset-deg="${DOA_OFFSET_DEG}"
  --doa-room-profile "${DOA_ROOM_PROFILE}"
  --doa-lag-mode "${DOA_LAG_MODE}"
  --doa-min-valid-pairs "${DOA_MIN_VALID_PAIRS}"
  --doa-band-voting "${DOA_BAND_VOTING}"
  --doa-band-count "${DOA_BAND_COUNT}"
  --doa-beam-scan "${DOA_BEAM_SCAN}"
  --doa-beam-scan-step-deg "${DOA_BEAM_SCAN_STEP_DEG}"
  --doa-inlier-threshold-samples "${DOA_INLIER_THRESHOLD_SAMPLES}"
  --doa-jump-guard-deg "${DOA_JUMP_GUARD_DEG}"
  --doa-jump-confirm-frames "${DOA_JUMP_CONFIRM_FRAMES}"
  --recognition-log-file "${RECOGNITION_LOG_FILE}"
  --doa-log-file "${DOA_LOG_FILE}"
)

usage() {
  cat <<EOF
Usage: $(basename "$0") [--host HOST] [--user USER] [--port PORT] [--skip-live]

Bootstraps an Orange Pi 5 Pro over SSH:
  1. creates a dedicated SSH key if needed
  2. installs the key into authorized_keys
  3. installs build dependencies and Rust
  4. rsyncs this repo to the board
  5. builds yamnet-rust on-device
  6. writes a static 192.168.77.2 fallback netplan on the board
  7. validates inspect-model, speed_pass, and input-device listing
  8. optionally starts the live UMA-16 runtime command

If --host is omitted, the script tries:
  - ${STATIC_FALLBACK_HOST}
  - SSH hosts discovered on the detected USB Ethernet /24 subnet
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

detect_lan_device() {
  local device line service
  service=""
  device=""

  while IFS= read -r line; do
    if [[ "$line" == Hardware\ Port:* ]]; then
      service="${line#Hardware Port: }"
    elif [[ "$line" == Device:* ]]; then
      device="${line#Device: }"
      if [[ "$service" == USB\ 10/100/1000\ LAN* ]]; then
        if ifconfig "$device" 2>/dev/null | rg -q 'status: active'; then
          printf '%s\n' "$device"
          return 0
        fi
      fi
    fi
  done < <(networksetup -listallhardwareports)

  while IFS= read -r line; do
    if [[ "$line" == Hardware\ Port:* ]]; then
      service="${line#Hardware Port: }"
    elif [[ "$line" == Device:* ]]; then
      device="${line#Device: }"
      if [[ "$service" == USB\ 10/100/1000\ LAN* ]]; then
        printf '%s\n' "$device"
        return 0
      fi
    fi
  done < <(networksetup -listallhardwareports)

  return 1
}

discover_subnet() {
  local ip
  if [[ -z "$LAN_DEVICE" ]]; then
    LAN_DEVICE="$(detect_lan_device || true)"
  fi
  if [[ -z "$LAN_DEVICE" ]]; then
    return 1
  fi
  ip="$(ipconfig getifaddr "$LAN_DEVICE" 2>/dev/null || true)"
  if [[ -z "$ip" ]]; then
    return 1
  fi
  awk -F. '{print $1 "." $2 "." $3}' <<<"$ip"
}

scan_for_ssh_host() {
  local subnet host
  subnet="$(discover_subnet)" || return 1
  for i in $(seq 2 254); do
    host="${subnet}.${i}"
    if nc -zw1 "$host" "$TARGET_PORT" >/dev/null 2>&1; then
      echo "$host"
      return 0
    fi
  done
  return 1
}

ssh_base=()
rsync_base=()

configure_ssh_arrays() {
  ssh_base=(
    ssh
    -p "$TARGET_PORT"
    -i "$SSH_KEY_PATH"
    -o StrictHostKeyChecking=accept-new
    -o ServerAliveInterval=30
    "${TARGET_USER}@${TARGET_HOST}"
  )
  rsync_base=(
    rsync
    -a
    -e "ssh -p ${TARGET_PORT} -i ${SSH_KEY_PATH} -o StrictHostKeyChecking=accept-new"
    --exclude .git
    --exclude yamnet-rust/target
    "${REPO_ROOT}/"
    "${TARGET_USER}@${TARGET_HOST}:${REMOTE_REPO}/"
  )
}

run_remote() {
  "${ssh_base[@]}" "$@"
}

skip_live=0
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
    --skip-live)
      skip_live=1
      shift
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
need ssh-keygen
need rsync
need nc
need ipconfig
need ifconfig
need networksetup

if [[ ! -f "$SSH_KEY_PATH" ]]; then
  mkdir -p "$(dirname "$SSH_KEY_PATH")"
  ssh-keygen -t ed25519 -f "$SSH_KEY_PATH" -N ""
fi

if [[ -z "$TARGET_HOST" ]]; then
  if nc -zw1 "$STATIC_FALLBACK_HOST" "$TARGET_PORT" >/dev/null 2>&1; then
    TARGET_HOST="$STATIC_FALLBACK_HOST"
  else
    TARGET_HOST="$(scan_for_ssh_host || true)"
  fi
fi

if [[ -z "$TARGET_HOST" ]]; then
  echo "unable to discover Orange Pi host" >&2
  exit 1
fi

configure_ssh_arrays

cargo run --manifest-path "${REPO_ROOT}/yamnet-rust/Cargo.toml" --bin orangepi_preflight -- --mode bootstrap

echo "target: ${TARGET_USER}@${TARGET_HOST}:${TARGET_PORT}"

echo "installing ssh key"
cat "${SSH_KEY_PATH}.pub" | ssh -p "$TARGET_PORT" -o StrictHostKeyChecking=accept-new "${TARGET_USER}@${TARGET_HOST}" \
  'umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; cat >> ~/.ssh/authorized_keys'

echo "installing packages and Rust"
run_remote 'sudo apt-get update && sudo apt-get install -y build-essential pkg-config libasound2-dev git curl rsync && (command -v cargo >/dev/null 2>&1 || curl https://sh.rustup.rs -sSf | sh -s -- -y)'

echo "syncing repo"
"${rsync_base[@]}"

echo "building on device"
run_remote 'source "$HOME/.cargo/env" && cd ~/yamnet/yamnet-rust && cargo build --release'

echo "writing fallback direct-ethernet netplan"
run_remote 'iface="$(ip route show default | awk '"'"'"'"'/default/ {print $5; exit}'"'"'"'"')" && sudo tee /etc/netplan/60-direct-ethernet.yaml >/dev/null <<EOF
network:
  version: 2
  renderer: networkd
  ethernets:
    ${iface}:
      addresses: [192.168.77.2/24]
      optional: true
EOF
sudo systemctl enable systemd-networkd.service systemd-resolved.service >/dev/null 2>&1 || true
sudo netplan apply'

echo "validating runtime"
run_remote 'source "$HOME/.cargo/env" && cd ~/yamnet/yamnet-rust && ./target/release/yamnet-rust --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --inspect-model'
run_remote 'source "$HOME/.cargo/env" && cd ~/yamnet/yamnet-rust && ./target/release/speed_pass --model ../yamnet_with_embeddings.onnx --hop-sec 0.48 --seconds 10 --batch-size 3'
run_remote 'source "$HOME/.cargo/env" && cd ~/yamnet/yamnet-rust && ./target/release/yamnet-rust --list-input-devices'

if [[ "$skip_live" -eq 0 ]]; then
  echo "starting live UMA-16 validation command"
  run_remote "source \"\$HOME/.cargo/env\" && cd ~/yamnet/yamnet-rust && ./target/release/yamnet-rust ${LIVE_ARGS_DEFAULT[*]}"
fi
