#!/usr/bin/env bash
set -euo pipefail

LAN_SERVICE="${LAN_SERVICE:-}"
LAN_DEVICE="${LAN_DEVICE:-}"
STATIC_IP="${STATIC_IP:-192.168.77.1}"
NETMASK="${NETMASK:-255.255.255.0}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--service NAME] [--device enX] [--remove-alias]

Configures an isolated point-to-point Ethernet link for the Orange Pi.

This script:
  1. auto-detects the active USB Ethernet adapter if not specified
  2. adds or removes the ${STATIC_IP}/${NETMASK} address on that adapter
  3. prints the resulting point-to-point settings

This does not enable Internet Sharing, NAT, or IP forwarding.
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

detect_direct_link() {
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
          printf '%s\n%s\n' "$service" "$device"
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
        printf '%s\n%s\n' "$service" "$device"
        return 0
      fi
    fi
  done < <(networksetup -listallhardwareports)

  return 1
}

alias_mode="add"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --service)
      LAN_SERVICE="$2"
      shift 2
      ;;
    --device)
      LAN_DEVICE="$2"
      shift 2
      ;;
    --remove-alias)
      alias_mode="remove"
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

need ifconfig
need networksetup
need sudo

if [[ -z "$LAN_SERVICE" || -z "$LAN_DEVICE" ]]; then
  detected="$(detect_direct_link || true)"
  if [[ -n "$detected" ]]; then
    [[ -z "$LAN_SERVICE" ]] && LAN_SERVICE="$(printf '%s\n' "$detected" | sed -n '1p')"
    [[ -z "$LAN_DEVICE" ]] && LAN_DEVICE="$(printf '%s\n' "$detected" | sed -n '2p')"
  fi
fi

if [[ -z "$LAN_SERVICE" || -z "$LAN_DEVICE" ]]; then
  echo "unable to detect the active USB Ethernet adapter" >&2
  echo "rerun with --service and --device" >&2
  exit 1
fi

echo
echo "selected direct-link service: ${LAN_SERVICE}"
echo "selected direct-link device:  ${LAN_DEVICE}"

if [[ "$alias_mode" == "add" ]]; then
  echo "adding ${STATIC_IP}/${NETMASK} alias to ${LAN_DEVICE}"
  sudo ifconfig "$LAN_DEVICE" alias "$STATIC_IP" netmask "$NETMASK"
else
  echo "removing ${STATIC_IP} alias from ${LAN_DEVICE}"
  sudo ifconfig "$LAN_DEVICE" -alias "$STATIC_IP" || true
fi

echo
echo "current interface state:"
ifconfig "$LAN_DEVICE"

echo
echo "expected peer configuration:"
echo "  Mac:       ${STATIC_IP}/${NETMASK} on ${LAN_DEVICE}"
echo "  Orange Pi: 192.168.77.2/24 on Ethernet"
