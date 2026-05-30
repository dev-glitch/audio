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

install_recovery_logging_files() {
  sudo_run mkdir -p \
    "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants" \
    "$MOUNT_ROOT/etc/systemd/system" \
    "$MOUNT_ROOT/usr/local/sbin" \
    "$MOUNT_ROOT/var/lib/orangepi-recovery"

  cat <<'USBPROBE' | sudo_run tee "$MOUNT_ROOT/usr/local/sbin/usb-ethernet-probe.sh" >/dev/null
#!/bin/sh
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin

logdir=/var/lib/orangepi-recovery
persist_log="$logdir/usb-ethernet-boot.log"
compat_log=/tmp/usb-ethernet-boot.log

mkdir -p "$logdir" 2>/dev/null || true
ln -sf "$persist_log" "$compat_log" 2>/dev/null || true
exec >>"$persist_log" 2>&1

log_section() {
  echo
  echo "== $1 =="
}

log_run() {
  echo "+ $*"
  "$@"
}

echo "=== $(date -Is) stage=usb-ethernet-probe pid=$$ ==="
log_section "system"
log_run uname -a || true
log_run cat /proc/cmdline || true
log_section "boot services"
log_run systemctl --failed --no-pager || true
log_section "usb"
log_run lsusb || true
log_section "links-before-modprobe"
log_run ip -brief link || true
log_run ip -brief addr || true
log_run ip route || true
log_section "kernel-tail"
dmesg 2>/dev/null | tail -n 200 || true

for mod in r8152 ax88179_178a asix cdc_ether lan78xx smsc95xx; do
  echo "modprobe $mod"
  /sbin/modprobe "$mod" 2>/dev/null || /usr/sbin/modprobe "$mod" 2>/dev/null || true
done

log_section "links-after-modprobe"
log_run ip -brief link || true
log_run ip -brief addr || true

for devpath in /sys/class/net/*; do
  [ -e "$devpath" ] || continue
  dev=${devpath##*/}
  case "$dev" in
    lo|br*|docker*|veth*|virbr*|wlan*|wl*) continue ;;
  esac
  driver="unknown"
  carrier="unknown"
  operstate="unknown"
  if [ -e "$devpath/device/driver/module" ]; then
    driver=$(basename "$(readlink -f "$devpath/device/driver/module" 2>/dev/null || true)" 2>/dev/null || true)
  fi
  [ -r "$devpath/carrier" ] && carrier=$(cat "$devpath/carrier" 2>/dev/null || true)
  [ -r "$devpath/operstate" ] && operstate=$(cat "$devpath/operstate" 2>/dev/null || true)
  echo "iface=$dev driver=$driver carrier=$carrier operstate=$operstate"
done

echo "boot probe complete"
USBPROBE
  sudo_run chmod 0755 "$MOUNT_ROOT/usr/local/sbin/usb-ethernet-probe.sh"

  cat <<'USBPROBE_SERVICE' | sudo_run tee "$MOUNT_ROOT/etc/systemd/system/usb-ethernet-probe.service" >/dev/null
[Unit]
Description=Log USB Ethernet boot probe
DefaultDependencies=no
After=systemd-modules-load.service systemd-udev-settle.service local-fs.target
Before=network-pre.target systemd-networkd.service ssh.service
Wants=systemd-modules-load.service systemd-udev-settle.service

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/usb-ethernet-probe.sh
StandardOutput=journal+console
StandardError=journal+console

[Install]
WantedBy=multi-user.target
USBPROBE_SERVICE
  sudo_run ln -sf /etc/systemd/system/usb-ethernet-probe.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/usb-ethernet-probe.service"

  cat <<'RECOVER' | sudo_run tee "$MOUNT_ROOT/usr/local/sbin/direct-link-recover.sh" >/dev/null
#!/bin/sh
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin

logdir=/var/lib/orangepi-recovery
persist_log="$logdir/direct-link-recover.log"
compat_log=/tmp/direct-link-recover.log

mkdir -p "$logdir" 2>/dev/null || true
ln -sf "$persist_log" "$compat_log" 2>/dev/null || true
exec >>"$persist_log" 2>&1

log_section() {
  echo
  echo "== $1 =="
}

log_run() {
  echo "+ $*"
  "$@"
}

describe_iface() {
  dev="$1"
  devpath="/sys/class/net/$dev"
  driver="unknown"
  carrier="unknown"
  operstate="unknown"
  addr="unknown"
  if [ -e "$devpath/device/driver/module" ]; then
    driver=$(basename "$(readlink -f "$devpath/device/driver/module" 2>/dev/null || true)" 2>/dev/null || true)
  fi
  [ -r "$devpath/carrier" ] && carrier=$(cat "$devpath/carrier" 2>/dev/null || true)
  [ -r "$devpath/operstate" ] && operstate=$(cat "$devpath/operstate" 2>/dev/null || true)
  addr=$(ip -brief addr show "$dev" 2>/dev/null || true)
  echo "candidate iface=$dev driver=$driver carrier=$carrier operstate=$operstate addr=${addr:-unknown}"
}

echo "=== $(date -Is) stage=direct-link-recover pid=$$ ==="
log_section "system"
log_run uname -a || true
log_run cat /proc/cmdline || true
log_section "boot services"
log_run systemctl --failed --no-pager || true
log_section "links-before-modprobe"
log_run ip -brief link || true
log_run ip -brief addr || true
log_run ip route || true

for mod in r8152 ax88179_178a asix cdc_ether lan78xx smsc95xx; do
  echo "modprobe $mod"
  /sbin/modprobe "$mod" 2>/dev/null || /usr/sbin/modprobe "$mod" 2>/dev/null || true
done

choose_iface() {
  for devpath in /sys/class/net/*; do
    dev=${devpath##*/}
    case "$dev" in
      lo|br*|docker*|veth*|virbr*|wlan*|wl*) continue ;;
    esac
    [ -e "$devpath" ] || continue
    if [ -e "$devpath/device/driver/module" ]; then
      mod=$(basename "$(readlink -f "$devpath/device/driver/module" 2>/dev/null || true)" 2>/dev/null || true)
      case "$mod" in
        r8152|ax88179_178a|asix|cdc_ether|lan78xx|smsc95xx)
          echo "$dev"
          return 0
          ;;
      esac
    fi
  done
  for devpath in /sys/class/net/*; do
    dev=${devpath##*/}
    case "$dev" in
      lo|br*|docker*|veth*|virbr*|wlan*|wl*) continue ;;
    esac
    [ -e "$devpath" ] || continue
    echo "$dev"
    return 0
  done
  return 1
}

for attempt in $(seq 1 30); do
  ifdev=$(choose_iface || true)
  echo "attempt=$attempt iface=${ifdev:-none}"
  for devpath in /sys/class/net/*; do
    [ -e "$devpath" ] || continue
    dev=${devpath##*/}
    case "$dev" in
      lo|br*|docker*|veth*|virbr*|wlan*|wl*) continue ;;
    esac
    describe_iface "$dev" || true
  done
  if [ -n "${ifdev:-}" ]; then
    ip link set "$ifdev" up 2>/dev/null || true
    if ip -4 addr show dev "$ifdev" 2>/dev/null | grep -q '192\.168\.77\.2/24'; then
      echo "$ifdev already has 192.168.77.2/24"
    else
      ip addr replace 192.168.77.2/24 dev "$ifdev" 2>/dev/null || true
      echo "reasserted $ifdev for 192.168.77.2/24"
    fi
    log_run ip -brief addr show "$ifdev" || true
    log_run ip route || true
    exit 0
  fi
  sleep 2
done

echo "no ethernet interface found"
exit 1
RECOVER
  sudo_run chmod 0755 "$MOUNT_ROOT/usr/local/sbin/direct-link-recover.sh"

  cat <<'RECOVER_SERVICE' | sudo_run tee "$MOUNT_ROOT/etc/systemd/system/direct-link-recover.service" >/dev/null
[Unit]
Description=Force direct-link IP on any Ethernet interface
DefaultDependencies=no
After=local-fs.target systemd-modules-load.service systemd-udev-settle.service usb-ethernet-probe.service
Before=ssh.service
Wants=usb-ethernet-probe.service

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/direct-link-recover.sh
StandardOutput=journal+console
StandardError=journal+console
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
RECOVER_SERVICE
  sudo_run ln -sf /etc/systemd/system/direct-link-recover.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/direct-link-recover.service"

  cat <<'RECOVER_GUARD_SERVICE' | sudo_run tee "$MOUNT_ROOT/etc/systemd/system/direct-link-recover-guard.service" >/dev/null
[Unit]
Description=Re-assert direct-link IP after boot networking settles
After=network-online.target direct-link-recover.service
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/direct-link-recover.sh
StandardOutput=journal+console
StandardError=journal+console
RECOVER_GUARD_SERVICE

  cat <<'RECOVER_GUARD_TIMER' | sudo_run tee "$MOUNT_ROOT/etc/systemd/system/direct-link-recover-guard.timer" >/dev/null
[Unit]
Description=Periodically enforce Orange Pi direct-link IP

[Timer]
OnBootSec=30s
OnUnitActiveSec=45s
AccuracySec=5s
Unit=direct-link-recover-guard.service

[Install]
WantedBy=timers.target
RECOVER_GUARD_TIMER
  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system/timers.target.wants"
  sudo_run ln -sf /etc/systemd/system/direct-link-recover-guard.timer "$MOUNT_ROOT/etc/systemd/system/timers.target.wants/direct-link-recover-guard.timer"

  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system-generators"
  cat <<'RECOVERYGEN' | sudo_run tee "$MOUNT_ROOT/etc/systemd/system-generators/99-orangepi-recovery-generator" >/dev/null
#!/bin/sh
set -eu

logdir=/var/lib/orangepi-recovery
log="$logdir/systemd-generator.log"
mkdir -p "$logdir" 2>/dev/null || true
exec >>"$log" 2>&1

echo "=== $(date -Is) stage=orangepi-recovery-generator pid=$$ args=$* ==="

link_service() {
  outdir="$1"
  service_name="$2"
  target="/etc/systemd/system/${service_name}"
  wants_dir="$outdir/multi-user.target.wants"
  mkdir -p "$wants_dir"
  ln -sf "$target" "$wants_dir/$service_name"
  echo "linked $service_name into $wants_dir"
}

for outdir in "$@"; do
  case "$outdir" in
    "")
      continue
      ;;
  esac
  [ -d "$outdir" ] || continue
  link_service "$outdir" usb-ethernet-probe.service
  link_service "$outdir" direct-link-recover.service
done

echo "generator complete"
RECOVERYGEN
  sudo_run chmod 0755 "$MOUNT_ROOT/etc/systemd/system-generators/99-orangepi-recovery-generator"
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
      dhcp4: false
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
    direct-link-e:
      match:
        name: "e*"
      addresses: [${TARGET_PI_IP}]
      optional: true
    direct-link-eth:
      match:
        name: "eth*"
      addresses: [${TARGET_PI_IP}]
      optional: true
    direct-link-lan:
      match:
        name: "lan[0-9]*"
      addresses: [${TARGET_PI_IP}]
      optional: true
    direct-link-wan:
      match:
        name: "wan[0-9]*"
      addresses: [${TARGET_PI_IP}]
      optional: true
NETPLAN
fi

if [[ -e "$MOUNT_ROOT/lib/systemd/system/ssh.service" ]]; then
  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants"
  sudo_run ln -sf /lib/systemd/system/ssh.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/ssh.service"
fi

if [[ -e "$MOUNT_ROOT/lib/systemd/system/systemd-networkd.service" ]]; then
  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants"
  sudo_run ln -sf /lib/systemd/system/systemd-networkd.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/systemd-networkd.service"
fi

if [[ -e "$MOUNT_ROOT/lib/systemd/system/systemd-resolved.service" ]]; then
  sudo_run mkdir -p "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants"
  sudo_run ln -sf /lib/systemd/system/systemd-resolved.service "$MOUNT_ROOT/etc/systemd/system/multi-user.target.wants/systemd-resolved.service"
fi

install_recovery_logging_files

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
echo "written: $MOUNT_ROOT/usr/local/sbin/usb-ethernet-probe.sh"
sed -n '1,120p' "$MOUNT_ROOT/usr/local/sbin/usb-ethernet-probe.sh"
echo "written: $MOUNT_ROOT/usr/local/sbin/direct-link-recover.sh"
sed -n '1,160p' "$MOUNT_ROOT/usr/local/sbin/direct-link-recover.sh"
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
