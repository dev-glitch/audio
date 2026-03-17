# Next Agent: Orange Pi 5 Pro

Read this first if you touch the Orange Pi / UMA-16 path.

## Current State

- Board: Orange Pi 5 Pro
- OS on board: Armbian vendor minimal, not Orange Pi Ubuntu
- Access: isolated direct Ethernet only
  - Mac: `192.168.77.1`
  - board: `192.168.77.2`
- SSH:
  - `ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2`
- Runtime service:
  - `yamnet-orangepi.service`
  - enabled and running on the board
- Mic array:
  - miniDSP UMA-16 v2
  - ALSA card name: `UMA16v2`

## What Was Done

- Replaced the official Orange Pi Ubuntu image with Armbian vendor minimal because the Orange Pi image had USB audio disabled and could not expose the UMA as an ALSA capture device.
- Brought the board up fully headless over a direct Ethernet cable without using macOS Internet Sharing, NAT, `pf`, or IP forwarding.
- Hardened SSH to key-only access.
- Deployed the runtime bundle and installed a `systemd` service for automatic startup.
- Fixed the UMA capture path by forcing the board mixer up on service start:
  - `amixer -c UMA16v2 sset 'Mic',0 127 cap`
- Tuned the board runtime defaults so DoA prints more consistently:
  - `--input-device uma`
  - `--channel-mode first`
  - `--input-gain 16`
  - `--mic-preset uma16-mirrored`
  - `--startup-silence-sec 0`
  - `--min-rms 0.0001`
  - `--doa-min-rms 0.0002`
  - `--doa-min-confidence 0.0003`
  - `--doa-smooth-alpha 0.92`
  - `--doa-hold-frames 8`

## Critical Findings

- Do not use the official Orange Pi Ubuntu `25.02` image for UMA work. It boots, but its kernel does not support USB audio correctly for this task.
- Do not use macOS Internet Sharing. It interferes with the Mac networking setup the user needs.
- The physical board silkscreen matches `uma16-mirrored`, not `uma16`.
- The board is running and usable now, but DoA narrowing is still limited because the true USB/ALSA channel order has not been mapped yet.

## Most Important Remaining Task

Derive `--spatial-channel-map` for the actual UMA channel order.

The runtime currently assumes the first 16 captured ALSA channels already match the `uma16-mirrored` geometry order. That is probably wrong. Until this map is known, DoA can be directionally noisy or broad even when the service is otherwise healthy.

Target output:

```text
--spatial-channel-map c1,c2,c3,...,c16
```

Semantics:

- slot `0` is the captured channel index that corresponds to `MIC1`
- slot `1` is the captured channel index that corresponds to `MIC2`
- ...
- slot `15` is the captured channel index that corresponds to `MIC16`

## Physical Mic Layout

Confirmed from the user-provided board photo on 2026-03-17.

With the USB connector at the bottom, the board silkscreen is:

```text
top
MIC8   MIC7   MIC10  MIC9
MIC6   MIC5   MIC12  MIC11
MIC4   MIC3   MIC14  MIC13
MIC2   MIC1   MIC16  MIC15
bottom (USB side)
```

This is why the runtime was switched to `uma16-mirrored`.

Important: this is the physical silkscreen layout only. It is not the USB/ALSA capture-channel order, so it does not by itself determine `--spatial-channel-map`.

## How To Continue

1. Confirm the board is up:
   - `ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2`
2. Watch the live service:
   - `ssh -t -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 'sudo journalctl -u yamnet-orangepi.service -f'`
3. If you need to restart it:
   - `ssh -t -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 'sudo systemctl restart yamnet-orangepi.service'`
4. If you need the exact service defaults, read:
   - `tools/orangepi/yamnet-orangepi.env`
5. If you need the full board history, read:
   - `tools/orangepi/HANDOFF.md`

## Recommended Channel-Map Workflow

Use a near-field click or phone chirp placed 1-2 cm above one mic at a time. Do not tap the PCB.

For each labeled mic (`MIC1` through `MIC16`):

- generate a short loud impulse near only that mic
- inspect the 16-channel capture
- record which captured channel had the strongest energy

Then build:

```text
MIC1 -> captured ch X
MIC2 -> captured ch Y
...
MIC16 -> captured ch Z
```

and convert that to:

```text
--spatial-channel-map X,Y,...,Z
```

If the next agent wants to automate that, build a simple helper around a one-shot 16-channel recording plus per-channel RMS peak extraction.

## Files That Matter

- `tools/orangepi/HANDOFF.md`
- `tools/orangepi/README.md`
- `tools/orangepi/yamnet-orangepi.env`
- `tools/orangepi/run_uma16_runtime.sh`
- `tools/orangepi/install_runtime_service.sh`
- `tools/orangepi/verify_orangepi_runtime.sh`
- `yamnet-rust/src/main.rs`

## Do Not Do

- Do not reintroduce Internet Sharing, NAT, `pf`, or IP forwarding on the Mac.
- Do not switch the preset back to `uma16` unless new evidence disproves the board photo.
- Do not touch `yamnet-rust/src/spatial.rs` or `yamnet-rust/src/ring_buffer.rs` unless explicitly necessary.
