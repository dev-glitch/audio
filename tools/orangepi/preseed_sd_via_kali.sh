#!/usr/bin/env bash
set -euo pipefail

VM_NAME="${VM_NAME:-kali-linux-2025.2-arm64.iso}"
VM_USER="${VM_USER:-kali}"
VM_PASS="${VM_PASS:-kali}"
TARGET_PI_IP="${TARGET_PI_IP:-192.168.77.2/24}"
USB_PRODUCT_MATCH="${USB_PRODUCT_MATCH:-UDisk}"
USB_SERIAL_MATCH="${USB_SERIAL_MATCH:-2310281741561763693727}"
WIFI_ENABLED="${WIFI_ENABLED:-0}"
WIFI_SSID="${WIFI_SSID:-}"
WIFI_KEY="${WIFI_KEY:-}"
WIFI_COUNTRY_CODE="${WIFI_COUNTRY_CODE:-}"
GUEST_PRESEED_SCRIPT="/tmp/preseed-orangepi-direct-ethernet.sh"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Starts the Kali VirtualBox VM if needed, attaches the inserted microSD reader,
mounts the flashed Orange Pi root filesystem inside the guest, writes a direct-
Ethernet fallback netplan, optionally writes a Wi-Fi netplan, and makes sure
ssh.service is enabled for first boot.

Defaults:
  vm name:      ${VM_NAME}
  vm user/pass: ${VM_USER}/${VM_PASS}
  board IP:     ${TARGET_PI_IP}
  wifi:         ${WIFI_ENABLED}

Expected flow:
  1. Insert the flashed Orange Pi microSD into the USB reader on this Mac.
  2. Run this script from the host.
  3. Remove the card from the reader and boot the Orange Pi headlessly.

If WIFI_ENABLED=1, also set WIFI_SSID, WIFI_KEY, and WIFI_COUNTRY_CODE.
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

vm_state() {
  VBoxManage showvminfo "$VM_NAME" --machinereadable | awk -F= '/^VMState=/{gsub(/"/, "", $2); print $2}'
}

start_vm_if_needed() {
  local state
  state="$(vm_state)"
  if [[ "$state" == "running" ]]; then
    return 0
  fi

  VBoxManage startvm "$VM_NAME" --type headless >/dev/null
  sleep 5
}

guest_run() {
  VBoxManage guestcontrol "$VM_NAME" run \
    --username "$VM_USER" \
    --password "$VM_PASS" \
    --timeout 120000 \
    --exe /bin/bash \
    -- -lc "$1"
}

guest_has_sd_disk() {
  local disk
  disk="$(guest_run "lsblk -pnro NAME,TYPE | awk '\$2 == \"disk\" && \$1 != \"/dev/sda\" {print \$1; exit}'" | tr -d '\r')"
  [[ -n "$disk" ]]
}

find_usb_host_uuid() {
  VBoxManage list usbhost | awk -v product_match="$USB_PRODUCT_MATCH" -v serial_match="$USB_SERIAL_MATCH" '
    /^UUID:/ {
      uuid = $2
      product = ""
      serial = ""
      state = ""
    }
    /^Product:/ {
      sub(/^Product:[[:space:]]*/, "", $0)
      product = $0
    }
    /^SerialNumber:/ {
      sub(/^SerialNumber:[[:space:]]*/, "", $0)
      serial = $0
    }
    /^Current State:/ {
      sub(/^Current State:[[:space:]]*/, "", $0)
      state = $0
    }
    /^$/ {
      if ((serial_match != "" && serial == serial_match) ||
          (product_match != "" && product ~ product_match)) {
        if (state != "Captured") {
          print uuid
          exit
        }
      }
    }
  '
}

attach_reader_if_needed() {
  local usb_uuid

  if guest_has_sd_disk; then
    return 0
  fi

  usb_uuid="$(find_usb_host_uuid)"
  if [[ -z "$usb_uuid" ]]; then
    echo "unable to find the microSD USB reader on the host" >&2
    echo "insert the reader, then rerun $(basename "$0")" >&2
    exit 1
  fi

  VBoxManage controlvm "$VM_NAME" usbattach "$usb_uuid"

  for _ in $(seq 1 20); do
    if guest_has_sd_disk; then
      echo "$usb_uuid"
      return 0
    fi
    sleep 1
  done

  echo "the USB reader attached to the VM, but no extra block device appeared in Kali" >&2
  exit 1
}

copy_guest_script() {
  local guest_tmp_script tmp_script
  tmp_script="$(mktemp)"
  guest_tmp_script="/tmp/$(basename "$tmp_script")"

  cat >"$tmp_script" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

TARGET_PI_IP="$1"
SUDO_PASS="$2"
WIFI_ENABLED="$3"
WIFI_SSID="$4"
WIFI_KEY="$5"
WIFI_COUNTRY_CODE="$6"
MOUNT_ROOT="/mnt/orangepi-root"

sudo_run() {
  printf '%s\n' "$SUDO_PASS" | sudo -S -p '' "$@"
}

cleanup() {
  if mountpoint -q "$MOUNT_ROOT"; then
    sudo_run umount "$MOUNT_ROOT"
  fi
}

trap cleanup EXIT

yaml_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

disk="$(lsblk -pnro NAME,TYPE | awk '$2 == "disk" && $1 != "/dev/sda" {print $1; exit}')"
if [[ -z "$disk" ]]; then
  echo "no removable Orange Pi card found in the guest" >&2
  exit 1
fi

disk_name="$(basename "$disk")"
root_part="$(lsblk -pnro NAME,FSTYPE,TYPE,PKNAME | awk -v disk_name="$disk_name" '$3 == "part" && $4 == disk_name && $2 ~ /^ext[234]$/ {print $1; exit}')"
if [[ -z "$root_part" ]]; then
  echo "unable to locate the Orange Pi root partition on ${disk}" >&2
  exit 1
fi

sudo_run mkdir -p "$MOUNT_ROOT"
sudo_run mount "$root_part" "$MOUNT_ROOT"

iface=""
netplan_file=""
if [[ -d "$MOUNT_ROOT/etc/netplan" ]]; then
  netplan_file="$(find "$MOUNT_ROOT/etc/netplan" -maxdepth 1 -type f \( -name '*.yaml' -o -name '*.yml' \) | head -n 1 || true)"
fi

if [[ -n "$netplan_file" ]]; then
  iface="$(awk '
    /^[[:space:]]*ethernets:[[:space:]]*$/ {in_eth=1; next}
    in_eth && match($0, /^[[:space:]]+([A-Za-z0-9_.:-]+):[[:space:]]*$/, m) {print m[1]; exit}
    in_eth && $0 ~ /^[^[:space:]]/ {in_eth=0}
  ' "$netplan_file")"
fi

if [[ -n "$iface" ]]; then
  cat <<NETPLAN | sudo_run tee "$MOUNT_ROOT/etc/netplan/60-direct-ethernet.yaml" >/dev/null
network:
  version: 2
  renderer: networkd
  ethernets:
    ${iface}:
      dhcp4: true
      addresses:
        - ${TARGET_PI_IP}
      optional: true
NETPLAN
else
  cat <<NETPLAN | sudo_run tee "$MOUNT_ROOT/etc/netplan/60-direct-ethernet.yaml" >/dev/null
network:
  version: 2
  renderer: networkd
  ethernets:
    direct-link:
      match:
        name: "e*"
      dhcp4: true
      addresses:
        - ${TARGET_PI_IP}
      optional: true
NETPLAN
fi

if [[ -e "$MOUNT_ROOT/lib/systemd/system/ssh.service" ]]; then
  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants"
  sudo_run ln -sf /lib/systemd/system/ssh.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/ssh.service"
fi

if [[ "$WIFI_ENABLED" == "1" ]]; then
  wifi_ssid_escaped="$(yaml_escape "$WIFI_SSID")"
  wifi_key_escaped="$(yaml_escape "$WIFI_KEY")"
  wifi_country_escaped="$(yaml_escape "$WIFI_COUNTRY_CODE")"

  cat <<NETPLAN | sudo_run tee "$MOUNT_ROOT/etc/netplan/70-wifi.yaml" >/dev/null
network:
  version: 2
  renderer: networkd
  wifis:
    onboard-wifi:
      match:
        name: "wl*"
      dhcp4: true
      optional: true
      regulatory-domain: "${wifi_country_escaped}"
      access-points:
        "${wifi_ssid_escaped}":
          password: "${wifi_key_escaped}"
NETPLAN
fi

echo "root partition: ${root_part}"
if [[ -n "$iface" ]]; then
  echo "netplan interface: ${iface}"
else
  echo "netplan interface: match name=e*"
fi
echo "written: $MOUNT_ROOT/etc/netplan/60-direct-ethernet.yaml"
sed -n '1,40p' "$MOUNT_ROOT/etc/netplan/60-direct-ethernet.yaml"
if [[ "$WIFI_ENABLED" == "1" ]]; then
  echo "written: $MOUNT_ROOT/etc/netplan/70-wifi.yaml"
  sed -n '1,40p' "$MOUNT_ROOT/etc/netplan/70-wifi.yaml"
fi

sudo_run sync
EOF

  VBoxManage guestcontrol "$VM_NAME" copyto \
    --username "$VM_USER" \
    --password "$VM_PASS" \
    "$tmp_script" \
    "$guest_tmp_script"

  guest_run "cp '$guest_tmp_script' '$GUEST_PRESEED_SCRIPT' && chmod +x '$GUEST_PRESEED_SCRIPT' && rm -f '$guest_tmp_script'"
  rm -f "$tmp_script"
}

run_preseed() {
  local cmd
  printf -v cmd "%q " \
    "$GUEST_PRESEED_SCRIPT" \
    "$TARGET_PI_IP" \
    "$VM_PASS" \
    "$WIFI_ENABLED" \
    "$WIFI_SSID" \
    "$WIFI_KEY" \
    "$WIFI_COUNTRY_CODE"
  guest_run "$cmd"
}

detach_reader() {
  local usb_uuid="$1"
  if [[ -n "$usb_uuid" ]]; then
    VBoxManage controlvm "$VM_NAME" usbdetach "$usb_uuid" >/dev/null 2>&1 || true
  fi
}

main() {
  local attached_usb_uuid=""

  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  need VBoxManage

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

  start_vm_if_needed
  attached_usb_uuid="$(attach_reader_if_needed || true)"
  copy_guest_script
  run_preseed
  detach_reader "$attached_usb_uuid"
}

main "$@"
