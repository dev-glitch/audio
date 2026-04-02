#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
repo_root="$(cd "${project_dir}/.." && pwd)"

bin="${project_dir}/target/release/yamnet-rust"
if [[ ! -x "${bin}" ]]; then
  cargo build --manifest-path "${project_dir}/Cargo.toml" --release
fi

duration_sec="${DURATION_SEC:-60}"
input_device="${INPUT_DEVICE:-}"
channel_index="${CHANNEL_INDEX:-7}"
input_gain="${INPUT_GAIN:-64}"
spatial_channels="${SPATIAL_CHANNELS:-16}"
num_beams="${NUM_BEAMS:-3}"
hop_sec="${HOP_SEC:-0.48}"
threshold="${THRESHOLD:-0.05}"
smooth_window="${SMOOTH_WINDOW:-1}"
hysteresis_on="${HYSTERESIS_ON:-0.08}"
hysteresis_off="${HYSTERESIS_OFF:-0.04}"
doa_smooth_alpha="${DOA_SMOOTH_ALPHA:-0.6}"
doa_min_confidence="${DOA_MIN_CONFIDENCE:-0.15}"
doa_min_rms="${DOA_MIN_RMS:-0.01}"
model="${MODEL:-${repo_root}/yamnet.onnx}"
class_map="${CLASS_MAP:-${repo_root}/yamnet_class_map.csv}"
out_root="${OUT_ROOT:-/tmp/doa_fixed_source_check_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${out_root}"

extra_args=("$@")
common_args=(
  --model "${model}"
  --class-map "${class_map}"
  --channel-index "${channel_index}"
  --input-gain "${input_gain}"
  --spatial-channels "${spatial_channels}"
  --num-beams "${num_beams}"
  --beam-batch off
  --doa-sector front
  --doa-smooth-alpha "${doa_smooth_alpha}"
  --doa-min-confidence "${doa_min_confidence}"
  --doa-min-rms "${doa_min_rms}"
  --hop-sec "${hop_sec}"
  --threshold "${threshold}"
  --smooth-window "${smooth_window}"
  --hysteresis-on "${hysteresis_on}"
  --hysteresis-off "${hysteresis_off}"
  --startup-silence-sec 0
)
if [[ -n "${input_device}" ]]; then
  common_args+=(--input-device "${input_device}")
fi
if ((${#extra_args[@]} > 0)); then
  common_args+=("${extra_args[@]}")
fi

echo "Output directory: ${out_root}"
echo "Reference placement: keep the fixed metronome source near the Mac charging-port / UMA-16 USB side."
echo "Duration per preset: ${duration_sec}s"

run_capture() {
  local preset="$1"
  local csv_path="${out_root}/${preset}.csv"
  local runtime_log="${out_root}/${preset}.runtime.log"

  echo
  echo "Running ${preset} capture..."
  python3 - "${duration_sec}" "${runtime_log}" "${bin}" "${preset}" "${csv_path}" "${common_args[@]}" <<'PY'
import signal
import subprocess
import sys
import time

duration = float(sys.argv[1])
runtime_log = sys.argv[2]
bin_path = sys.argv[3]
preset = sys.argv[4]
csv_path = sys.argv[5]
extra = sys.argv[6:]

cmd = [bin_path, *extra, "--mic-preset", preset, "--doa-log-file", csv_path]
with open(runtime_log, "w", encoding="utf-8") as log_file:
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    try:
        time.sleep(duration)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
PY
}

run_capture "uma16"
run_capture "uma16-mirrored"

python3 - "${out_root}" <<'PY'
import csv
import json
import math
import pathlib
import sys
from collections import Counter

out_root = pathlib.Path(sys.argv[1])
summary_path = out_root / "summary.txt"
json_path = out_root / "summary.json"
recommend_path = out_root / "recommended_runtime_args.txt"

PRESETS = ("uma16", "uma16-mirrored")

def normalize(angle):
    if not math.isfinite(angle):
        return 0.0
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle

def angular_diff(a, b):
    return abs(normalize(a - b))

def percentile(values, q):
    if not values:
        return float("inf")
    idx = max(0, math.ceil(q * len(values)) - 1)
    idx = min(idx, len(values) - 1)
    return values[idx]

def summarize(csv_path):
    if not csv_path.exists():
        return {
            "csv_path": str(csv_path),
            "rows": 0,
            "valid_frames": 0,
            "mean_deg": None,
            "circ_std_deg": None,
            "p90_deg": None,
            "error": "missing_csv",
        }

    accepted = []
    total_rows = 0
    status_counts = Counter()
    reject_reason_counts = Counter()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_rows += 1
            status = row.get("status", "")
            reason = row.get("reason", "")
            if status:
                status_counts[status] += 1
            if reason and status != "accepted":
                reject_reason_counts[reason] += 1
            value = row.get("smoothed_doa_deg", "")
            if value:
                accepted.append(float(value))

    if not accepted:
        return {
            "csv_path": str(csv_path),
            "rows": total_rows,
            "valid_frames": 0,
            "mean_deg": None,
            "circ_std_deg": None,
            "p90_deg": None,
            "status_counts": dict(status_counts),
            "top_reject_reasons": reject_reason_counts.most_common(3),
            "error": None,
        }

    radians = [math.radians(v) for v in accepted]
    sin_sum = sum(math.sin(v) for v in radians)
    cos_sum = sum(math.cos(v) for v in radians)
    mean_deg = normalize(math.degrees(math.atan2(sin_sum, cos_sum)))
    r = math.hypot(sin_sum, cos_sum) / len(accepted)
    circ_std_deg = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(r, 1e-9)))))
    deviations = sorted(angular_diff(v, mean_deg) for v in accepted)
    p90_deg = percentile(deviations, 0.9)

    return {
        "csv_path": str(csv_path),
        "rows": total_rows,
        "valid_frames": len(accepted),
        "mean_deg": mean_deg,
        "circ_std_deg": circ_std_deg,
        "p90_deg": p90_deg,
        "status_counts": dict(status_counts),
        "top_reject_reasons": reject_reason_counts.most_common(3),
        "error": None,
    }

summaries = {preset: summarize(out_root / f"{preset}.csv") for preset in PRESETS}

summary_lines = [
    "Charging-port fixed-source DoA summary",
    "",
]
for preset in PRESETS:
    item = summaries[preset]
    summary_lines.append(f"{preset}:")
    summary_lines.append(f"  rows={item['rows']} valid_frames={item['valid_frames']}")
    if item.get("status_counts"):
        counts = ", ".join(f"{k}:{v}" for k, v in sorted(item["status_counts"].items()))
        summary_lines.append(f"  statuses={counts}")
    if item.get("error"):
        summary_lines.append(f"  error={item['error']}")
    if item["valid_frames"] > 0:
        summary_lines.append(
            f"  circular_mean_deg={item['mean_deg']:.2f} circular_std_deg={item['circ_std_deg']:.2f} p90_deg={item['p90_deg']:.2f}"
        )
    else:
        summary_lines.append("  no accepted DoA frames")
    if item.get("top_reject_reasons"):
        reasons = ", ".join(f"{name}:{count}" for name, count in item["top_reject_reasons"])
        if reasons:
            summary_lines.append(f"  top_reject_reasons={reasons}")
    summary_lines.append("")

eligible = [
    (preset, item)
    for preset, item in summaries.items()
    if item["valid_frames"] >= 20 and item["p90_deg"] is not None
]

recommendation = "No preset met the acceptance threshold. Keep the CSV logs and investigate channel ordering or placement."
if eligible:
    best_preset, best_item = min(
        eligible,
        key=lambda kv: (kv[1]["p90_deg"], kv[1]["circ_std_deg"], -kv[1]["valid_frames"]),
    )
    if best_item["p90_deg"] <= 15.0:
        offset = normalize(-best_item["mean_deg"])
        recommendation = (
            f"--mic-preset {best_preset} --doa-offset-deg {offset:.1f}\n"
            f"# Charging-port-side source mean = {best_item['mean_deg']:.2f} deg"
        )
        summary_lines.append(f"Recommended preset: {best_preset}")
        summary_lines.append(f"Recommended offset_deg: {offset:.2f}")
    else:
        summary_lines.append("No preset achieved p90 <= 15 deg. Diagnostics only; do not guess a channel map.")
else:
    summary_lines.append("No preset produced at least 20 accepted frames. Diagnostics only.")

summary_text = "\n".join(summary_lines).strip() + "\n"
summary_path.write_text(summary_text, encoding="utf-8")
json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
recommend_path.write_text(recommendation + "\n", encoding="utf-8")

print(summary_text)
print(f"Recommendation file: {recommend_path}")
PY
