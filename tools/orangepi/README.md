# Orange Pi 5 Pro Bring-Up Helpers

These scripts capture the machine-specific defaults discovered on this Mac while preparing the Orange Pi 5 Pro:

- preferred image URL for UMA-16: `https://dl.armbian.com/orangepi5pro/Trixie_vendor_minimal`
- known-bad image for UMA-16: `https://os.orangepi.dev/ubuntu/25.02/ubuntu-noble-minimal-opi5pro-arm64-25.02.img.xz`
- direct-link Ethernet service: `USB 10/100/1000 LAN`
- direct-link Ethernet device: `en5` on this Mac, auto-detected by `setup_mac_direct_eth.sh`
- desired direct-link fallback IPs:
  - Mac: `192.168.77.1/24`
  - Orange Pi: `192.168.77.2/24`
- current board-side wired interface: `uplink0`
- current board-side MAC match: `c0:74:2b:f9:1a:33`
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
  - set `WIFI_ENABLED=1 WIFI_SSID=... WIFI_KEY=... WIFI_COUNTRY_CODE=US` to make first boot join Wi-Fi instead of the static direct-link profile
- `preseed_sd_via_kali.sh`
  - starts the Kali VirtualBox VM if needed
  - attaches the inserted microSD reader to the VM
  - mounts the Orange Pi root filesystem inside Kali
  - writes `/etc/netplan/60-direct-ethernet.yaml` for static `192.168.77.2/24`
  - installs `direct-link-recover-guard.timer` so a boot that lands on a DHCP/random Ethernet IP is reasserted back to `192.168.77.2/24`
  - optionally writes `/etc/netplan/70-wifi.yaml` for onboard Wi-Fi when `WIFI_ENABLED=1`
  - installs a forced SSH bootstrap service offline so first boot can stay headless even if Armbian’s stock SSH activation is flaky
- `show_kali_vm_access.sh`
  - prints the registered Kali VM name/path and a validated `VBoxManage startvm` command without using interactive VM listing
- `setup_mac_direct_eth.sh`
  - auto-detects the active USB Ethernet adapter when possible
  - adds/removes the `192.168.77.1` alias for an isolated direct link
  - does not touch Internet Sharing, NAT, or IP forwarding
- `build_cross_linux_arm64.sh`
  - cross-builds `yamnet-rust`, `speed_pass`, and `orangepi_live_view` for `aarch64-unknown-linux-gnu`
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
  - enables Orange Pi multi-source mode by default when the deployed `yamnet-rust` binary supports those CLI flags
  - automatically skips `--multi-source*` on older deployed ARM binaries so the service still starts
- `verify_runtime_bundle_remote.sh`
  - board-local integrity check for launcher shebangs, ELF headers, env/service headers, and key runtime assets
  - hard-fails on runtime-critical files; checks `orangepi_live_view` only when that diagnostic binary is present
  - used both during service install and via `ExecStartPre=` on later restarts
- `yamnet-rust/src/bin/orangepi_preflight.rs`
  - verifies required local files exist for runtime/bootstrap/deploy/install workflows
  - rejects unknown `--mode` values instead of silently succeeding
  - checks launcher/env/live-view/service path alignment before the board is touched
- `run_known_angle_capture_roundtrip.sh`
  - runs `channel_corr_helper` mapping preflight over SSH when a spatial map is not already supplied
  - launches the helper-guided known-angle capture session on the Orange Pi
  - pulls manifests and helper artifacts back to the Mac
  - runs local replay scoring, aggregate diagnostics, and runtime-log summaries by default
- `yamnet-rust/src/bin/orangepi_live_view.rs`
  - merges `/tmp/yamnet-orangepi-recognition.csv`, `/tmp/yamnet-orangepi-doa.csv`, and `/tmp/yamnet-orangepi-multi-source.jsonl` by timestamp
  - prints one live stream with label + primary DoA + retained multi-source arrows/labels + confidence + decision reason
- `live_recognition_doa_view.sh`
  - SSH wrapper that runs an incremental remote `python3` viewer on the Orange Pi from one local terminal
  - supports `--mode text` and `--mode compass`
  - follows the log files incrementally instead of re-reading full tails every refresh
  - can point at an alternate multi-source JSONL path with `--multi-source-jsonl`
- `yamnet-rust/src/runtime_log_tools.rs`
  - shared parser/formatting helpers used by the live viewer and the offline runtime-log reporter
- `yamnet-rust/src/bin/runtime_log_report.rs`
  - summarizes recognition CSV + DoA CSV + multi-source JSONL into JSON/text reports
  - reports source-count distribution, churn, DoA status ratios, and silence-dominant custom-head activations
- `validate_orangepi_offline.sh`
  - runs the non-hardware validation wall from one command
  - executes fmt/test/clippy, Rust defaults/preflight checks, Rust tooling tests/help smokes, shell syntax checks, replay scoring, and runtime-log reporting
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
6. `cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_preflight -- --mode deploy-bundle`
7. `bash tools/orangepi/validate_orangepi_offline.sh --replay-mode required`
8. `./tools/orangepi/deploy_direct_link_bundle.sh`
9. `./tools/orangepi/install_runtime_service.sh`
10. `./tools/orangepi/verify_orangepi_runtime.sh`
11. `bash tools/orangepi/live_recognition_doa_view.sh --mode text --show-deg`

This workflow keeps the Mac on its normal Wi-Fi path and uses the USB Ethernet adapter only for the local `192.168.77.0/24` link.

## Current Calibrated DoA Promotion

The promoted Orange Pi DoA path is the checked-in default path, not an ignored tuner artifact. The current defaults use non-mirrored `uma16` geometry, identity UMA channel order, `--doa-output-frame uma16-board`, `--doa-offset-deg=-7`, full-frame/all-pair GCC-PHAT TDOA, band voting off, beam scan off, inlier threshold `10`, min valid pairs `1`, jump guard `15`, and jump confirm frames `12`.

Before pushing to the Pi, run the full non-hardware gate:

```bash
bash tools/orangepi/validate_orangepi_offline.sh --replay-mode required
```

The 2026-06-14 calibration run over `artifacts/orangepi_known_angle_roundtrip/20260410_172138/captures` scored:

- average MAE: `2.6832 deg`
- max MAE: `4.6801 deg`
- per-angle MAE: `0=3.5003`, `90=1.7506`, `180=0.8016`, `270=4.6801`

To push the current build to the board over the direct link:

```bash
./tools/orangepi/setup_mac_direct_eth.sh
ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 'hostname; ip -br addr; ip route'
IMAGE_PATH=/tmp/armbian-opi5pro/orangepi5pro_armbian_vendor_minimal.img ./tools/orangepi/build_cross_linux_arm64.sh
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_preflight -- --mode deploy-bundle
./tools/orangepi/deploy_direct_link_bundle.sh
./tools/orangepi/install_runtime_service.sh
./tools/orangepi/verify_orangepi_runtime.sh
bash tools/orangepi/live_recognition_doa_view.sh --mode text --show-deg
```

After deploy, run a fresh fixed-angle capture before changing defaults again:

```bash
bash tools/orangepi/run_known_angle_capture_roundtrip.sh --angles 0,90,180,270
```

## Rescue Wi-Fi Bring-Up

If the Orange Pi Ethernet port is unusable, prepare the image for first-boot Wi-Fi:

```bash
WIFI_ENABLED=1 \
WIFI_SSID=OrangePi-Rescue \
WIFI_KEY=REMOVED \
WIFI_COUNTRY_CODE=US \
./tools/orangepi/prepare_armbian_vendor_minimal_image.sh
```

This makes the board join a hotspot or router with matching credentials on first boot. If the board is already flashed and the Kali VM can see the inserted card, apply the same credentials in place:

```bash
WIFI_ENABLED=1 \
WIFI_SSID=OrangePi-Rescue \
WIFI_KEY=REMOVED \
WIFI_COUNTRY_CODE=US \
./tools/orangepi/preseed_sd_via_kali.sh
```

## USB Ethernet Recovery

The SD card also now preloads common USB Ethernet drivers at boot and logs the result:

- `r8152`
- `ax88179_178a`
- `asix`
- `cdc_ether`
- `lan78xx`
- `smsc95xx`

The currently working board image pins the wired NIC by MAC and names it `uplink0` on boot, so the direct-link survives reboot without depending on the kernel's interface name. The live board config is `/etc/netplan/30-ethernets-static.yaml` with MAC `c0:74:2b:f9:1a:33`, `uplink0`, and `192.168.77.2/24`.

The earlier broad-interface recovery path still exists for field rescue: the direct-link netplan assigns `192.168.77.2/24` to common wired interface names (`e*`, `eth*`, `lan[0-9]*`, and `wan[0-9]*`), and `direct-link-recover.service` can still reassert `192.168.77.2/24` onto a supported USB NIC driver or the first non-loopback wired interface it sees if netplan misses the adapter name on boot. It writes a persistent transcript to `/var/lib/orangepi-recovery/direct-link-recover.log` and keeps `/tmp/direct-link-recover.log` as a compatibility symlink.

Newly preseeded cards also install `direct-link-recover-guard.timer`, which reruns the same recovery script after boot networking settles and every 45 seconds. The script checks for `192.168.77.2/24` first and does not flush an already-correct interface, so it can repair random/DHCP IP boots without a future agent first discovering the temporary address.

The probe service writes a persistent boot transcript to `/var/lib/orangepi-recovery/usb-ethernet-boot.log` with `uname -a`, `/proc/cmdline`, `systemctl --failed`, `lsusb`, `ip link`, `ip addr`, `ip route`, and matching `dmesg` lines. `/tmp/usb-ethernet-boot.log` remains available as a compatibility symlink.

Use this when you have only the Mac and the Pi and do not want to depend on a Wi-Fi router or hotspot.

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
- runs `yamnet-rust/tools/score_capture_dir.sh --orangepi-defaults`
- runs `yamnet-rust/tools/replay_score_report.sh`
- runs `cargo run --manifest-path yamnet-rust/Cargo.toml --bin runtime_log_report -- ...`

Use `--skip-local-score`, `--skip-local-report`, or `--no-pull` if you only want raw remote captures.

## Pre-Hardware Offline Gate

Before the next board session, run:

```bash
bash tools/orangepi/validate_orangepi_offline.sh
```

This command:
- runs `cargo fmt --check`, `cargo test`, and `cargo clippy --all-targets --all-features -D warnings`
- runs the Orange Pi defaults and preflight checks
- runs the host-side Rust tooling tests/help checks and shell-syntax surfaces
- replays the committed known-angle captures with the current release binary
- writes a runtime-log report summarizing retained source counts, silence-dominant custom-head activations, and the new DoA stickiness metrics
- now fails the replay/report phase if `raw_output_lag_p90_deg` exceeds `45` or `held_streak_p95_frames` exceeds `2` on the committed replay pack
- latest successful baseline artifact: `/tmp/yamnet_orangepi_offline_validate_20260422_164518`

Useful overrides:

```bash
bash tools/orangepi/validate_orangepi_offline.sh \
  --max-raw-output-lag-p90-deg 30 \
  --max-hold-streak-p95-frames 1 \
  --max-settle-p90-frames 2
```

For noninteractive replay-artifact runs:

```bash
bash tools/orangepi/validate_orangepi_offline.sh \
  --replay-mode required \
  --captures-pack /path/to/orangepi-captures.tar.gz
```

Use `--replay-mode auto` for local runs where missing replay artifacts should skip replay explicitly, and `--replay-mode skip` when you only want the fast/unit wall.

For UMA-16 replay scoring, keep the resolved `--spatial-channel-map` from the helper artifact in the loop. The roundtrip script threads it into local scoring automatically after channel-map preflight.

## Single-Terminal Live Views

Text view:

```bash
bash tools/orangepi/live_recognition_doa_view.sh --mode text --show-deg
```

Compass dashboard:

```bash
bash tools/orangepi/live_recognition_doa_view.sh --mode compass
```

Behavior:
- By default, the viewer starts from the current file tails and only shows fresh merged rows appended after launch.
- The wrapper now runs one remote `python3` session and follows the recognition / DoA / multi-source logs incrementally, so refreshes are faster and stall less than the old whole-file polling path.
- If the board is not emitting multi-source JSON at all, the viewer now emits the newest merged recognition/DoA frame immediately instead of waiting one extra frame.
- `--mode text` prints `src1` / `src2` / `src3` source slots explicitly instead of one compact `sources` blob.
- `--mode compass` redraws a three-card terminal dashboard for the current frame.
- To replay existing merged rows first, add `--from-beginning`.
- To keep the old Speech-only focus, add `--speech-only`.
- By default, the viewer shows a direction arrow (`↑ ↗ → ↘ ↓ ↙ ← ↖`) instead of numeric angles.
- Add `--show-deg` to include numeric `angle_deg(final)` and `raw_deg` columns for debugging.
- Add `--deg-360` with `--show-deg` if you prefer `0..360` display for the final angle.
- The viewer renders up to three source slots/cards from the multi-source JSONL log when that log is available.
- If the deployed ARM binary is older and does not support `--multi-source`, the launcher skips those flags automatically and the viewer falls back to recognition-top-label slots plus the primary DoA only.
- Pass `--multi-source-jsonl /tmp/alt.jsonl` if you want to inspect a different structured log path.

## UMA-16 Constraint

The official Orange Pi Ubuntu `25.02` image boots and reaches the direct link, but its `6.13.0` kernel has `CONFIG_SND_USB_AUDIO` disabled. That image will see the UMA-16 on USB but will never register it as an ALSA capture device.

## UMA-16 Bring-Up Notes

- On this Armbian image, the UMA capture mixer starts at `Mic,0 = 0 / -127 dB`, which makes ALSA return all-zero samples until it is raised.
- The tuned runtime path currently uses:
  - `--channel-mode first`
  - `--input-gain 16`
  - `--mic-preset uma16`
  - `--spatial-channel-map 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15`
  - `--multi-source on`
  - `--max-sources 3`
  - `--hop-sec 0.48`
  - `--startup-silence-sec 0`
  - `--min-rms 0.0001`
  - `--doa-min-rms 0.0002`
  - `--doa-min-confidence 0.00002`
  - `--doa-min-valid-pairs 1`
  - `--doa-offset-deg=-7`
  - `--doa-smooth-alpha 0.70`
  - `--doa-hold-frames 2`
- These base UMA settings are encoded in `run_uma16_runtime.sh` and `yamnet-orangepi.env`; the launcher probes `yamnet-rust --help` before passing optional newer flags, including multi-source, pipeline, ONNX thread, beam-batch, DoA band-voting, beam-scan, inlier-threshold, offset, and jump-guard controls.
- DoA defaults are calibrated against `artifacts/orangepi_known_angle_roundtrip/20260410_172138/captures`: `YAMNET_DOA_ROOM_PROFILE=small`, `YAMNET_DOA_LAG_MODE=gcc-phat`, `YAMNET_DOA_BAND_VOTING=off`, `YAMNET_DOA_BAND_COUNT=1`, `YAMNET_DOA_BEAM_SCAN=off`, `YAMNET_DOA_INLIER_THRESHOLD_SAMPLES=10`, `YAMNET_DOA_JUMP_GUARD_DEG=15`, and `YAMNET_DOA_JUMP_CONFIRM_FRAMES=12`.
- Use `tools/orangepi/run_on_target_batching_ab.sh --dry-run` from the Mac to preview the default-vs-batch/beam-scan-on matrix; once SSH is available, run the same harness to collect `artifacts/orangepi_on_target_ab/<run_id>/operator_summary.md` without editing service defaults or running RKNN comparison.
- One-shot opt-out examples for diagnostics:
  - `YAMNET_DOA_BEAM_SCAN=on tools/orangepi/run_uma16_runtime.sh`
  - `YAMNET_DOA_ROOM_PROFILE=default tools/orangepi/run_uma16_runtime.sh`
  - `YAMNET_DOA_BAND_VOTING=on YAMNET_DOA_BAND_COUNT=3 tools/orangepi/run_uma16_runtime.sh`
- The 2026-04-23 connected board was rebuilt from this worktree and accepts `--multi-source`; `/tmp/yamnet-orangepi-multi-source.jsonl` is present on that deployed service.
- Recognition diagnostics still write to `/tmp/yamnet-orangepi-recognition.csv` and DoA diagnostics to `/tmp/yamnet-orangepi-doa.csv` on the board.

## Current Constraint

Raw writes to `/dev/rdisk6` are blocked from the Codex execution environment on this Mac even when escalated to `root`, so the flash script must be run from a normal Terminal session.
