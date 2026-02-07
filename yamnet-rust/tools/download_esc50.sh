#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-../data/esc50}"
TMP_ZIP="${TMPDIR:-/tmp}/esc50_master.zip"

mkdir -p "$(dirname "$DEST")"

echo "Downloading ESC-50 archive..."
curl -L "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip" -o "$TMP_ZIP"

echo "Extracting..."
rm -rf "$DEST"
mkdir -p "$DEST"
unzip -q "$TMP_ZIP" -d "$(dirname "$DEST")"
cp -R "$(dirname "$DEST")/ESC-50-master/." "$DEST"/
rm -rf "$(dirname "$DEST")/ESC-50-master"

echo "ESC-50 ready at: $DEST"
