# Orange Pi 5 Pro Bring-Up Helpers

These scripts capture the machine-specific defaults discovered on this Mac while preparing the Orange Pi 5 Pro:

- preferred image URL for UMA-16: `https://dl.armbian.com/orangepi5pro/Trixie_vendor_minimal`
- known-bad image for UMA-16: `https://os.orangepi.dev/ubuntu/25.02/ubuntu-noble-minimal-opi5pro-arm64-25.02.img.xz`
- direct-link Ethernet service: `USB 10/100/1000 LAN`
- direct-link Ethernet device: dynamic, most recently `en7`
- desired direct-link fallback IPs:
  - Mac: `192.168.77.1/24`
  - Orange Pi: `192.168.77.2/24`
- stable login:
  - `ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2`
- service logs:
  - `ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 'sudo journalctl -u yamnet-orangepi.service -f'`

Use this file for the stable bring-up/deploy procedure. Use `HANDOFF.md` for the
current board state, active warnings, and field-validation notes.

## Scripts

- `flash_latest_orangepi5pro.sh`
  - downloads and verifies the Orange Pi image
  - flashes a selected `/dev/diskN` from a normal Terminal session
- `prepare_armbian_vendor_minimal_image.sh`
  - downloads the current Armbian Orange Pi 5 Pro vendor-minimal image
  - verifies that the bundled kernel enables `CONFIG_SND_USB_AUDIO=y`
  - injects first-boot networking, the `orangepi` user, and SSH keys offline
- `preseed_sd_via_kali.sh`
  - starts the Kali VirtualBox VM if needed
  - attaches the inserted microSD reader to the VM
  - mounts the Orange Pi root filesystem inside Kali
  - writes `/etc/netplan/60-direct-ethernet.yaml` for DHCP + `192.168.77.2/24`
  - enables `ssh.service` offline so first boot can stay headless
- `setup_mac_direct_eth.sh`
  - auto-detects the active USB Ethernet adapter when possible
  - adds/removes the `192.168.77.1` alias for an isolated direct link
  - does not touch Internet Sharing, NAT, or IP forwarding
- `build_cross_linux_arm64.sh`
  - cross-builds `yamnet-rust` and `speed_pass` for `aarch64-unknown-linux-gnu`
  - reuses the selected board image as the Linux runtime/sysroot reference
  - avoids any package downloads on the Orange Pi itself
- `deploy_direct_link_bundle.sh`
  - stages the host-built binaries and required model assets over tar-over-SSH
  - verifies remote SHA-256 hashes before accepting the copy
  - targets the isolated direct link at `orangepi@192.168.77.2`
- `verify_orangepi_runtime.sh`
  - verifies the board image, USB-audio support, UMA presence, ALSA state, and runtime bundle over SSH
  - now also reports the result of the remote runtime-bundle verifier
- `install_runtime_service.sh`
  - stages the launcher, service, env, and remote verifier over tar-over-SSH
  - verifies staged hashes, runs `systemd-analyze verify`, and installs only after the verifier passes
- `run_uma16_runtime.sh`
  - launches the runtime with the tuned UMA defaults discovered during bring-up
  - enables Orange Pi multi-source mode by default and writes the structured JSONL side log
- `verify_runtime_bundle_remote.sh`
  - board-local integrity check for launcher shebangs, ELF headers, env/service headers, and key runtime assets
  - used both during service install and via `ExecStartPre=` on later restarts
- `check_orangepi_preflight.py`
  - verifies required local files exist for runtime/bootstrap/deploy/install workflows
  - checks launcher/env/live-view/service path alignment before the board is touched
- `run_known_angle_capture_roundtrip.sh`
  - runs `channel_corr_helper` mapping preflight over SSH when a spatial map is not already supplied
  - launches the helper-guided known-angle capture session on the Orange Pi
  - pulls manifests and helper artifacts back to the Mac
  - runs local replay scoring, aggregate diagnostics, and runtime-log summaries by default
- `live_recognition_doa_view.py`
  - merges `/tmp/yamnet-orangepi-recognition.csv`, `/tmp/yamnet-orangepi-doa.csv`, and `/tmp/yamnet-orangepi-multi-source.jsonl` by timestamp
  - prints one live stream with label + primary DoA + retained multi-source arrows/labels + confidence + decision reason
- `live_recognition_doa_view.sh`
  - SSH wrapper that runs `live_recognition_doa_view.py` on the Orange Pi from one local terminal
  - can point at an alternate multi-source JSONL path with `--multi-source-jsonl`
- `runtime_log_utils.py`
  - shared parser/formatting helpers used by the live viewer and the offline runtime-log reporter
- `summarize_runtime_logs.py`
  - summarizes recognition CSV + DoA CSV + multi-source JSONL into JSON/text reports
  - reports source-count distribution, churn, DoA status ratios, and silence-dominant custom-head activations
- `validate_orangepi_offline.sh`
  - runs the non-hardware validation wall from one command
  - executes fmt/test/clippy, defaults/preflight checks, Python tests, shell syntax checks, replay scoring, and runtime-log reporting
- `yamnet-orangepi.service`
  - systemd unit for auto-starting the runtime at boot
  - now runs `verify_runtime_bundle_remote.sh` in `ExecStartPre=`
- `yamnet-orangepi.env`
  - board-tuned service defaults, including the stable SSH login reminder, DoA CSV log path, and multi-source JSONL log path
- `bootstrap_orangepi_headless.sh`
  - installs SSH keys, packages, Rust, and the repo on the board
  - builds the runtime
  - writes the board-side fallback netplan
  - validates the UMA-16 runtime path
- `HANDOFF.md`
  - current board state, image decision, Mac networking constraints, and next-step commands

## Recommended Isolated Direct-Link Sequence

1. `./tools/orangepi/prepare_armbian_vendor_minimal_image.sh`
2. Flash the prepared image to `/dev/diskN` from a normal Terminal session.
3. `./tools/orangepi/setup_mac_direct_eth.sh`
4. Insert the card into the Orange Pi, connect Ethernet, power the board, and wait 1-2 minutes.
5. `IMAGE_PATH=/tmp/armbian-opi5pro/orangepi5pro_armbian_vendor_minimal.img ./tools/orangepi/build_cross_linux_arm64.sh`
6. `python3 tools/orangepi/check_orangepi_preflight.py --mode runtime`
7. `bash tools/orangepi/validate_orangepi_offline.sh --skip-replay`
8. `./tools/orangepi/deploy_direct_link_bundle.sh`
9. `./tools/orangepi/install_runtime_service.sh`
10. `./tools/orangepi/verify_orangepi_runtime.sh`
11. Run the live UMA-16 command over SSH after the board is reachable at `192.168.77.2`.

This workflow keeps the Mac on its normal Wi-Fi path and uses the USB Ethernet adapter only for the local `192.168.77.0/24` link.

## Known-Angle Roundtrip

Once the board is up and the UMA-16 is enumerating, run:

```bash
bash tools/orangepi/run_known_angle_capture_roundtrip.sh --angles 0,15,30,45,60,75,90
```

By default this script:
- reuses the stored Orange Pi SSH login
- runs `channel_corr_helper` in mapping mode first unless `--spatial-channel-map` is already provided
- runs `channel_corr_helper --session-mode known-angle-capture` on the Pi for the requested azimuth list
- pulls the artifacts into `artifacts/orangepi_known_angle_roundtrip/<run_id>/`
- runs `yamnet-rust/tools/score_capture_dir.sh`
- runs `yamnet-rust/tools/replay_score_report.sh`
- runs `tools/orangepi/summarize_runtime_logs.py`

Use `--skip-local-score`, `--skip-local-report`, or `--no-pull` if you only want raw remote captures.

## Pre-Hardware Offline Gate

Before the next board session, run:

```bash
bash tools/orangepi/validate_orangepi_offline.sh
```

This command:
- runs `cargo fmt --check`, `cargo test`, and `cargo clippy --all-targets --all-features -D warnings`
- runs the Orange Pi defaults and preflight checks
- runs the host-side Python/unit-test and shell-syntax surfaces
- replays the committed known-angle captures with the current release binary
- writes a runtime-log report summarizing retained source counts and silence-dominant custom-head activations

For UMA-16 replay scoring, keep the resolved `--spatial-channel-map` from the helper artifact in the loop. The roundtrip script threads it into local scoring automatically after channel-map preflight.

## Single-Terminal Live Speech View

After deployment (so the viewer script exists on the Pi), run:

```bash
bash tools/orangepi/live_recognition_doa_view.sh --speech-only
```

Behavior:
- By default, the viewer starts from the current file tails and only prints fresh merged rows appended after launch.
- To replay existing merged rows first, add `--from-beginning`.
- By default, the viewer shows a direction arrow (`↑ ↗ → ↘ ↓ ↙ ← ↖`) instead of numeric angles.
- Add `--show-deg` to include numeric `angle_deg(final)` and `raw_deg` columns for debugging.
- Add `--deg-360` with `--show-deg` if you prefer `0..360` display for the final angle.
- The merged line now includes `sources`, a compact `arrow + label` list built from the multi-source JSONL log.
- Pass `--multi-source-jsonl /tmp/alt.jsonl` if you want to inspect a different structured log path.
- To see all labels instead of Speech-only, omit `--speech-only`.

## UMA-16 Constraint

The official Orange Pi Ubuntu `25.02` image boots and reaches the direct link, but its `6.13.0` kernel has `CONFIG_SND_USB_AUDIO` disabled. That image will see the UMA-16 on USB but will never register it as an ALSA capture device.

## UMA-16 Bring-Up Notes

- On this Armbian image, the UMA capture mixer starts at `Mic,0 = 0 / -127 dB`, which makes ALSA return all-zero samples until it is raised.
- The tuned runtime path currently uses:
  - `--channel-mode first`
  - `--input-gain 16`
  - `--spatial-channel-map 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15`
  - `--multi-source on`
  - `--max-sources 3`
  - `--startup-silence-sec 0`
  - `--min-rms 0.0001`
  - `--doa-min-rms 0.0002`
  - `--doa-min-confidence 0.00002`
  - `--doa-smooth-alpha 0.92`
  - `--doa-hold-frames 8`
- These base UMA settings are encoded in `run_uma16_runtime.sh` and `yamnet-orangepi.env`; the launcher now also carries the default-on multi-source flags and JSONL path.
- The service now writes recognition diagnostics to `/tmp/yamnet-orangepi-recognition.csv`, DoA diagnostics to `/tmp/yamnet-orangepi-doa.csv`, and retained multi-source candidates to `/tmp/yamnet-orangepi-multi-source.jsonl` on the board.

## Current Constraint

Raw writes to `/dev/rdisk6` are blocked from the Codex execution environment on this Mac even when escalated to `root`, so the flash script must be run from a normal Terminal session.
