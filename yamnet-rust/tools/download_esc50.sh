#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-../data/esc50}"
TMP_ZIP=$(mktemp "${TMPDIR:-/tmp}/esc50_master.XXXXXX")
trap 'rm -f "$TMP_ZIP"' EXIT

mkdir -p "$(dirname "$DEST")"

EXPECTED_SHA256="805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce"

echo "Downloading ESC-50 archive..."
curl -L "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip" -o "$TMP_ZIP"

echo "Verifying checksum..."
ACTUAL_SHA256=$(sha256sum "$TMP_ZIP" | awk '{print $1}')
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
    echo "Error: Checksum mismatch! Expected $EXPECTED_SHA256 but got $ACTUAL_SHA256." >&2
    exit 1
fi

echo "Extracting..."
rm -rf "$DEST"
mkdir -p "$DEST"
unzip -q "$TMP_ZIP" -d "$(dirname "$DEST")"
cp -R "$(dirname "$DEST")/ESC-50-master/." "$DEST"/
rm -rf "$(dirname "$DEST")/ESC-50-master"

echo "ESC-50 ready at: $DEST"
