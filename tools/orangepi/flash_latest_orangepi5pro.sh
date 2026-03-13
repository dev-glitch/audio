#!/usr/bin/env bash
set -euo pipefail

IMAGE_URL="${IMAGE_URL:-https://os.orangepi.dev/ubuntu/25.02/ubuntu-noble-minimal-opi5pro-arm64-25.02.img.xz}"
IMAGE_NAME="${IMAGE_NAME:-ubuntu-noble-minimal-opi5pro-arm64-25.02.img.xz}"
WORK_DIR="${WORK_DIR:-/tmp/orangepi5pro-flash}"
DEVICE="${DEVICE:-/dev/disk6}"
RAW_DEVICE="${RAW_DEVICE:-${DEVICE/disk/rdisk}}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--device /dev/diskN] [--work-dir DIR] [--download-only]

Downloads the current Orange Pi 5 Pro Ubuntu minimal image, verifies XZ integrity,
decompresses it, and flashes it to the selected removable disk.

Defaults for this Mac:
  device:   ${DEVICE}
  image:    ${IMAGE_URL}
  work dir: ${WORK_DIR}

Run this from a normal macOS Terminal session. Raw-disk writes are blocked from the
Codex execution environment even when escalated.
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

download_only=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      DEVICE="$2"
      RAW_DEVICE="${DEVICE/disk/rdisk}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="$2"
      shift 2
      ;;
    --download-only)
      download_only=1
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

need curl
need xz
need shasum
need diskutil
need sudo
need dd

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

if [[ ! -f "$IMAGE_NAME" ]]; then
  echo "downloading ${IMAGE_URL}"
  curl -L -o "$IMAGE_NAME" "$IMAGE_URL"
else
  echo "using existing ${WORK_DIR}/${IMAGE_NAME}"
fi

echo "verifying xz container"
xz -t "$IMAGE_NAME"

echo "sha256:"
shasum -a 256 "$IMAGE_NAME"

IMG_PATH="${WORK_DIR}/${IMAGE_NAME%.xz}"
if [[ ! -f "$IMG_PATH" ]]; then
  echo "decompressing ${IMAGE_NAME}"
  xz -dk "$IMAGE_NAME"
fi

echo "image ready: ${IMG_PATH}"
ls -lh "$IMG_PATH"

if [[ "$download_only" -eq 1 ]]; then
  exit 0
fi

echo "target device: ${DEVICE}"
diskutil info "$DEVICE"
read -r -p "Type FLASH to overwrite ${DEVICE}: " confirm
if [[ "$confirm" != "FLASH" ]]; then
  echo "aborted"
  exit 1
fi

echo "unmounting ${DEVICE}"
diskutil unmountDisk force "$DEVICE"

echo "flashing ${IMG_PATH} -> ${RAW_DEVICE}"
sudo dd if="$IMG_PATH" of="$RAW_DEVICE" bs=8m conv=sync
sync

echo "re-reading partition table"
diskutil eject "$DEVICE" || true
echo "flash complete"
