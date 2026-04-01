# TI-Nspire Ndless Transfer Workspace

This workspace is for staging Ndless and third-party TI-Nspire payloads before
uploading them with `n-link`.

Current target:

- TI-Nspire CX II on OS `6.2.0.333`
- Ndless `r2021`
- Required files:
  - `ndless_installer_4.5.5-6.2.0.tns`
  - `ndless_resources.tns`

The transfer helper is [`tools/ti_nspire_transfer.py`](../tools/ti_nspire_transfer.py).

## Linux Setup

If you want to run `n-link` on Linux from a release build or an AppImage, the
main extra step is the USB permission rule:

```bash
sudo sh -c 'cat >/etc/udev/rules.d/69-n-link.rules <<EOF
# TI-Nspire
SUBSYSTEM=="usb", ATTR{idVendor}=="0451", ATTR{idProduct}=="e012", ENV{ID_PDA}="1"
# TI-Nspire CX II
SUBSYSTEM=="usb", ATTR{idVendor}=="0451", ATTR{idProduct}=="e022", ENV{ID_PDA}="1"
EOF'
sudo udevadm control --reload-rules
sudo udevadm trigger
```

If you want to build `n-link` from source on Debian/Ubuntu, install the project
prerequisites first:

```bash
sudo apt update
sudo apt install webkit2gtk-4.0 squashfs-tools build-essential curl wget file \
  libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev

# Optional: n-link vendors libusb in its Rust build, so this is not required
# for the bundled CLI, but it can be useful for adjacent USB tooling.
sudo apt install libusb-1.0-0-dev
```

Then install the language toolchains n-link expects:

```bash
# Install Node.js, Yarn Classic, and Rust using your preferred method.
cd /path/to/lights0123/n-link/desktop
yarn
yarn tauri:build
```

## Usage

Dry run only:

```bash
python3 tools/ti_nspire_transfer.py \
  --dry-run \
  --calc-os 6.2.0.333 \
  --source-dir /path/to/programs \
  --nlink /path/to/n-link
```

Real transfer:

```bash
python3 tools/ti_nspire_transfer.py \
  --calc-os 6.2.0.333 \
  --source-dir /path/to/programs \
  --nlink /path/to/n-link
```

The helper stages files under `ti-nspire-transfer/work/`:

- `vendor/ndless/r2021/` caches the Ndless release archive and extracted files.
- `stage/ndless/` holds the two Ndless `.tns` files that will be uploaded.
- `stage/apps/` holds renamed third-party payloads with a `.tns` suffix.
- `manifests/transfer_manifest.json` records the staging and upload plan.

## Physical Checklist

After the files are uploaded, do these steps on the handheld:

1. Confirm the calculator is on the expected OS version in `Home -> Settings -> Status -> About`.
2. Open the `ndless` folder.
3. Launch `ndless_installer_4.5.5-6.2.0.tns`.
4. Press any alphanumeric key and wait for the install/reboot cycle.
5. If it fails or reboots early, try once more.
6. Keep `ndless_resources.tns` in the same folder.
7. Open one renamed `.tns` app from `apps` to confirm the calculator recognizes it.

## PDF Support

PDF viewing on Ndless depends on a file association in `ndless.cfg.tns`.

- The calculator opens renamed PDFs such as `paper.pdf.tns`, not plain `paper.pdf`.
- The current calculator config already maps `ext.pdf` to `nPDF (1)`.
- That means the `nPDF (1).tns` filename matters: if the reader is renamed, the config must be updated to match.
- If PDF files stop opening, verify that `ndless.cfg.tns` still exists in `ndless/` and that the `ext.pdf=` line still points at the installed nPDF binary name.

## Notes

- `n-link` only exposes the command-line workflow on Linux and macOS.
- The helper currently knows the Ndless mapping for OS `4.5.5.79`, `5.2.0.771`,
  `5.3.0.564`, and `6.2.0.333`.
- Generated workspace files are ignored by git.
