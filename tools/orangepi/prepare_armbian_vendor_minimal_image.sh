#!/usr/bin/env bash
set -euo pipefail

IMAGE_URL="${IMAGE_URL:-https://dl.armbian.com/orangepi5pro/Trixie_vendor_minimal}"
WORK_DIR="${WORK_DIR:-/tmp/armbian-opi5pro}"
DOWNLOAD_PATH="${DOWNLOAD_PATH:-${WORK_DIR}/orangepi5pro_armbian_vendor_minimal.img.xz}"
IMAGE_PATH="${IMAGE_PATH:-${WORK_DIR}/orangepi5pro_armbian_vendor_minimal.img}"
BOARD_IP="${BOARD_IP:-192.168.77.2}"
BOARD_MASK="${BOARD_MASK:-255.255.255.0}"
BOARD_GATEWAY="${BOARD_GATEWAY:-192.168.77.1}"
BOARD_DNS="${BOARD_DNS:-9.9.9.9 8.8.4.4}"
BOARD_USER="${BOARD_USER:-orangepi}"
BOARD_PASSWORD="${BOARD_PASSWORD:-orangepi}"
ROOT_PASSWORD="${ROOT_PASSWORD:-orangepi}"
BOARD_REALNAME="${BOARD_REALNAME:-Orange Pi}"
BOARD_LOCALE="${BOARD_LOCALE:-en_US.UTF-8}"
BOARD_TIMEZONE="${BOARD_TIMEZONE:-America/New_York}"
WIFI_ENABLED="${WIFI_ENABLED:-0}"
WIFI_SSID="${WIFI_SSID:-}"
WIFI_KEY="${WIFI_KEY:-}"
WIFI_COUNTRY_CODE="${WIFI_COUNTRY_CODE:-}"
PUBKEY_PATH="${PUBKEY_PATH:-$HOME/.ssh/id_ed25519_orangepi.pub}"

DEBUGFS_BIN=""
ATTACHED_IMAGE_DISK=""
IMAGE_PARTITION=""

usage() {
  cat <<EOF
Usage: $(basename "$0")

Downloads the current Armbian Orange Pi 5 Pro vendor-minimal image, verifies that
USB audio support is present in the bundled kernel, and injects a first-boot
configuration for the isolated direct-Ethernet setup. Set WIFI_ENABLED=1 plus
WIFI_SSID/WIFI_KEY/WIFI_COUNTRY_CODE to prepare first-boot Wi-Fi.

Defaults:
  image url:   ${IMAGE_URL}
  work dir:    ${WORK_DIR}
  image path:  ${IMAGE_PATH}
  board ip:    ${BOARD_IP}
  board user:  ${BOARD_USER}
  pubkey path: ${PUBKEY_PATH}
  wifi:        ${WIFI_ENABLED}

Output:
  ${IMAGE_PATH}

Flash the resulting image from a normal Terminal session, for example:
  diskutil unmountDisk force /dev/diskN
  sudo dd if=${IMAGE_PATH} of=/dev/rdiskN bs=8m conv=sync
  sync
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

cleanup() {
  if [[ -n "${ATTACHED_IMAGE_DISK}" ]]; then
    hdiutil detach "${ATTACHED_IMAGE_DISK}" >/dev/null 2>&1 || true
  fi
}

attach_image() {
  local attach_out
  attach_out="$(hdiutil attach -imagekey diskimage-class=CRawDiskImage -nomount "${IMAGE_PATH}")"
  ATTACHED_IMAGE_DISK="$(printf '%s\n' "${attach_out}" | awk 'NR == 1 { print $1 }')"
  IMAGE_PARTITION="${ATTACHED_IMAGE_DISK}s1"
}

debugfs_exists() {
  local output

  output="$("${DEBUGFS_BIN}" -R "stat $1" "${IMAGE_PARTITION}" 2>&1 || true)"
  grep -q '^Inode:' <<<"${output}"
}

write_first_run_file() {
  local first_run

  first_run="$(mktemp)"
  cat >"${first_run}" <<EOF
PRESET_NET_CHANGE_DEFAULTS="1"
PRESET_NET_ETHERNET_ENABLED="1"
SET_LANG_BASED_ON_LOCATION="n"
PRESET_LOCALE="${BOARD_LOCALE}"
PRESET_TIMEZONE="${BOARD_TIMEZONE}"
PRESET_ROOT_PASSWORD="${ROOT_PASSWORD}"
PRESET_USER_NAME="${BOARD_USER}"
PRESET_USER_PASSWORD="${BOARD_PASSWORD}"
PRESET_DEFAULT_REALNAME="${BOARD_REALNAME}"
PRESET_USER_SHELL="bash"
EOF
  if [[ "${WIFI_ENABLED}" == "1" ]]; then
    cat >>"${first_run}" <<EOF
PRESET_NET_WIFI_ENABLED="1"
PRESET_NET_WIFI_SSID="${WIFI_SSID}"
PRESET_NET_WIFI_KEY="${WIFI_KEY}"
PRESET_NET_WIFI_COUNTRYCODE="${WIFI_COUNTRY_CODE}"
PRESET_CONNECT_WIRELESS="n"
EOF
  else
    cat >>"${first_run}" <<EOF
PRESET_NET_USE_STATIC="1"
PRESET_NET_STATIC_IP="${BOARD_IP}"
PRESET_NET_STATIC_MASK="${BOARD_MASK}"
PRESET_NET_STATIC_GATEWAY="${BOARD_GATEWAY}"
PRESET_NET_STATIC_DNS="${BOARD_DNS}"
EOF
  fi
  printf '%s\n' "${first_run}"
}

find_boot_config_path() {
  "${DEBUGFS_BIN}" -R "ls -p /boot" "${IMAGE_PARTITION}" | awk -F/ '
    $6 ~ /^config-.*vendor.*rk35xx$/ {
      print "/boot/" $6
      exit
    }
  '
}

verify_kernel_usb_audio() {
  local config_contents config_path

  config_path="$(find_boot_config_path)"
  [[ -n "${config_path}" ]] || {
    echo "unable to locate the Armbian kernel config inside ${IMAGE_PATH}" >&2
    exit 1
  }

  config_contents="$("${DEBUGFS_BIN}" -R "cat ${config_path}" "${IMAGE_PARTITION}")"
  grep -q '^CONFIG_SND_USB_AUDIO=y$' <<<"${config_contents}" || {
    echo "the downloaded Armbian image does not enable CONFIG_SND_USB_AUDIO=y" >&2
    exit 1
  }
}

patch_image() {
  local first_run key_file batch force_ssh_unit

  first_run="$(write_first_run_file)"
  key_file="$(mktemp)"
  cp "${PUBKEY_PATH}" "${key_file}"
  batch="$(mktemp)"

  {
    if debugfs_exists /root/.not_logged_in_yet; then
      echo "rm /root/.not_logged_in_yet"
    fi
    if ! debugfs_exists /root/.ssh; then
      echo "mkdir /root/.ssh"
    fi
    if debugfs_exists /root/.ssh/authorized_keys; then
      echo "rm /root/.ssh/authorized_keys"
    fi
    if ! debugfs_exists /etc/skel/.ssh; then
      echo "mkdir /etc/skel/.ssh"
    fi
    if debugfs_exists /etc/skel/.ssh/authorized_keys; then
      echo "rm /etc/skel/.ssh/authorized_keys"
    fi

    echo "write ${first_run} /root/.not_logged_in_yet"
    echo "write ${key_file} /root/.ssh/authorized_keys"
    echo "write ${key_file} /etc/skel/.ssh/authorized_keys"
    echo "sif /root/.ssh mode 040700"
    echo "sif /etc/skel/.ssh mode 040700"
    force_ssh_unit="/etc/systemd/system/orangepi-force-ssh.service"
    if debugfs_exists /etc/systemd/system/ssh.service; then
      echo "rm /etc/systemd/system/ssh.service"
    fi
    if debugfs_exists /etc/systemd/system/ssh.socket; then
      echo "rm /etc/systemd/system/ssh.socket"
    fi
    if ! debugfs_exists /etc/systemd/system; then
      echo "mkdir /etc/systemd/system"
    fi
    cat >"${batch}.ssh" <<'EOF'
[Unit]
Description=Orange Pi forced SSH bootstrap
Wants=network-online.target
After=network-online.target
ConditionPathExists=/usr/sbin/sshd

[Service]
Type=simple
ExecStartPre=/bin/mkdir -p /run/sshd
ExecStartPre=/usr/sbin/sshd -t
ExecStart=/usr/sbin/sshd -D -e
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
    echo "write ${batch}.ssh ${force_ssh_unit}"
    if ! debugfs_exists /etc/systemd/system/multi-user.target.wants; then
      echo "mkdir /etc/systemd/system/multi-user.target.wants"
    fi
    echo "symlink /etc/systemd/system/multi-user.target.wants/$(basename "${force_ssh_unit}") ${force_ssh_unit}"
  } >"${batch}"

  "${DEBUGFS_BIN}" -w -f "${batch}" "${IMAGE_PARTITION}" >/dev/null

  rm -f "${first_run}" "${key_file}" "${batch}" "${batch}.ssh"
}

show_summary() {
  echo "prepared image: ${IMAGE_PATH}"
  if [[ "${WIFI_ENABLED}" == "1" ]]; then
    echo "board target: ${BOARD_USER} via Wi-Fi SSID ${WIFI_SSID}"
  else
    echo "board target: ${BOARD_USER}@${BOARD_IP}"
  fi
  echo "pubkey: ${PUBKEY_PATH}"
  echo
  echo "first-boot settings:"
  "${DEBUGFS_BIN}" -R "cat /root/.not_logged_in_yet" "${IMAGE_PARTITION}"
  echo
  echo "ssh directories:"
  "${DEBUGFS_BIN}" -R "stat /root/.ssh" "${IMAGE_PARTITION}" | sed -n '1,6p'
  "${DEBUGFS_BIN}" -R "stat /etc/skel/.ssh" "${IMAGE_PARTITION}" | sed -n '1,6p'
}

main() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  need brew
  need curl
  need hdiutil
  need shasum
  need xz

  [[ -f "${PUBKEY_PATH}" ]] || {
    echo "missing public key: ${PUBKEY_PATH}" >&2
    exit 1
  }

  if [[ "${WIFI_ENABLED}" == "1" ]]; then
    [[ -n "${WIFI_SSID}" ]] || {
      echo "WIFI_ENABLED=1 requires WIFI_SSID" >&2
      exit 1
    }
    [[ -n "${WIFI_COUNTRY_CODE}" ]] || {
      echo "WIFI_ENABLED=1 requires WIFI_COUNTRY_CODE" >&2
      exit 1
    }
  fi

  DEBUGFS_BIN="$(brew --prefix e2fsprogs)/sbin/debugfs"
  [[ -x "${DEBUGFS_BIN}" ]] || {
    echo "debugfs not found; install e2fsprogs with Homebrew" >&2
    exit 1
  }

  mkdir -p "${WORK_DIR}"

  if [[ ! -f "${DOWNLOAD_PATH}" ]]; then
    echo "downloading ${IMAGE_URL}"
    curl -L -o "${DOWNLOAD_PATH}" "${IMAGE_URL}"
  else
    echo "using existing ${DOWNLOAD_PATH}"
  fi

  echo "verifying xz container"
  xz -t "${DOWNLOAD_PATH}"
  echo "sha256:"
  shasum -a 256 "${DOWNLOAD_PATH}"

  echo "decompressing image to ${IMAGE_PATH}"
  xz -dk -c "${DOWNLOAD_PATH}" > "${IMAGE_PATH}"

  trap cleanup EXIT
  attach_image
  verify_kernel_usb_audio
  patch_image
  show_summary
}

main "$@"
