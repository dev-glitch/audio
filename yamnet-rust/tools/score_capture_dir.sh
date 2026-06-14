#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
runtime_bin="${project_dir}/target/release/yamnet-rust"
report_bin="${project_dir}/target/release/runtime_log_report"

usage() {
  cat <<'EOF'
Usage:
  score_capture_dir.sh --captures DIR [options]

Required:
  --captures DIR              Directory containing replay manifest JSON files

Optional:
  --out-dir DIR               Output directory for run artifacts
  --known-angle DEG           Override known angle for every capture
  --model PATH                ONNX model path (default: ../yamnet_with_embeddings.onnx)
  --class-map PATH            Class map CSV path (default: ../yamnet_class_map.csv)
  --spatial-channel-map CSV   Channel map passed into replay runs
  --pattern GLOB              Filename glob to select manifests (default: *_manifest.json)
  --report-threshold-arg TOK  Extra runtime_log_report arg token appended to every report run (repeat once per token)
  --extra-args TOKEN          Extra runtime arg token appended to every run (repeat once per token)
  --orangepi-defaults         Replay with deployed Orange Pi DoA defaults unless explicit --extra-args override them
  --skip-runtime-log-report   Skip per-run runtime_log_report generation
  --skip-build                Reuse the existing release binaries instead of rebuilding
  --help                      Show this message

Behavior:
  - If --known-angle is not provided, the script reads `known_angle_deg` from
    each manifest JSON when present.
  - Each replay run writes `score.json`, DoA/recognition logs, and by default
    `runtime_log_report.json` + `runtime_log_report.txt`.
  - The top-level summary surfaces now include both replay-accuracy metrics and
    stickiness-oriented DoA tuning metrics for each capture.
EOF
}

captures_dir=""
out_dir=""
known_angle_override=""
model="${MODEL:-${project_dir}/../yamnet_with_embeddings.onnx}"
class_map="${CLASS_MAP:-${project_dir}/../yamnet_class_map.csv}"
spatial_channel_map=""
pattern="${PATTERN:-*_manifest.json}"
extra_args=()
report_threshold_args=()
build_enabled="on"
runtime_log_report_enabled="on"
orangepi_defaults_enabled="off"

while (($# > 0)); do
  case "$1" in
    --captures)
      captures_dir="${2:-}"
      shift 2
      ;;
    --out-dir)
      out_dir="${2:-}"
      shift 2
      ;;
    --known-angle)
      known_angle_override="${2:-}"
      shift 2
      ;;
    --model)
      model="${2:-}"
      shift 2
      ;;
    --class-map)
      class_map="${2:-}"
      shift 2
      ;;
    --spatial-channel-map)
      spatial_channel_map="${2:-}"
      shift 2
      ;;
    --pattern)
      pattern="${2:-}"
      shift 2
      ;;
    --report-threshold-arg)
      report_threshold_args+=("${2:-}")
      shift 2
      ;;
    --extra-args)
      extra_args+=("${2:-}")
      shift 2
      ;;
    --orangepi-defaults)
      orangepi_defaults_enabled="on"
      shift
      ;;
    --skip-runtime-log-report)
      runtime_log_report_enabled="off"
      shift
      ;;
    --skip-build)
      build_enabled="off"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${captures_dir}" ]]; then
  echo "Missing required --captures directory." >&2
  usage >&2
  exit 2
fi
if [[ ! -d "${captures_dir}" ]]; then
  echo "Captures directory not found: ${captures_dir}" >&2
  exit 2
fi
if [[ -z "${out_dir}" ]]; then
  out_dir="${project_dir}/capture_scores_$(date +%Y%m%d_%H%M%S)"
fi

mkdir -p "${out_dir}"

if [[ "${build_enabled}" == "on" ]]; then
  if [[ "${runtime_log_report_enabled}" == "on" ]]; then
    cargo build --manifest-path "${project_dir}/Cargo.toml" --release --bin yamnet-rust --bin runtime_log_report
  else
    cargo build --manifest-path "${project_dir}/Cargo.toml" --release --bin yamnet-rust
  fi
else
  if [[ ! -x "${runtime_bin}" ]]; then
    echo "Release binary not found and --skip-build was set: ${runtime_bin}" >&2
    exit 2
  fi
  if [[ "${runtime_log_report_enabled}" == "on" && ! -x "${report_bin}" ]]; then
    echo "Report binary not found and --skip-build was set: ${report_bin}" >&2
    exit 2
  fi
fi

python_args=(
  "${captures_dir}"
  "${out_dir}"
  "${known_angle_override}"
  "${model}"
  "${class_map}"
  "${spatial_channel_map}"
  "${pattern}"
  "${runtime_bin}"
  "${report_bin}"
  "${runtime_log_report_enabled}"
  "${orangepi_defaults_enabled}"
  "--extra-args-count" "${#extra_args[@]}"
)
if ((${#extra_args[@]} > 0)); then
  python_args+=("${extra_args[@]}")
fi
python_args+=("--report-args-count" "${#report_threshold_args[@]}")
if ((${#report_threshold_args[@]} > 0)); then
  python_args+=("${report_threshold_args[@]}")
fi

python3 - "${python_args[@]}" <<'PY'
import csv
import json
import math
import pathlib
import subprocess
import sys

captures_dir = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
known_angle_override = sys.argv[3].strip()
model = sys.argv[4]
class_map = sys.argv[5]
spatial_channel_map = sys.argv[6].strip()
pattern = sys.argv[7]
runtime_bin = sys.argv[8]
report_bin = sys.argv[9]
runtime_log_report_enabled = sys.argv[10] == "on"
orangepi_defaults_enabled = sys.argv[11] == "on"

idx = 12
if sys.argv[idx] != "--extra-args-count":
    raise SystemExit("expected --extra-args-count marker")
extra_count = int(sys.argv[idx + 1])
idx += 2
extra_args = list(sys.argv[idx : idx + extra_count])
idx += extra_count
if sys.argv[idx] != "--report-args-count":
    raise SystemExit("expected --report-args-count marker")
report_count = int(sys.argv[idx + 1])
idx += 2
report_args = list(sys.argv[idx : idx + report_count])


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def remove_if_exists(path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def nested(mapping, *keys):
    current = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def safe_float(value):
    try:
        result = float(value)
    except Exception:
        return None
    if not math.isfinite(result):
        return None
    return result


def count_map(value):
    if not isinstance(value, dict):
        return {}
    counts = {}
    for key, count in value.items():
        try:
            counts[str(key)] = int(count)
        except Exception:
            continue
    return counts


def dominant_count_key(counts):
    if not counts:
        return ""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def tsv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


ORANGEPI_REPLAY_DEFAULTS = [
    ("--mic-preset", "uma16"),
    ("--min-rms", "0.0001"),
    ("--startup-silence-sec", "0"),
    ("--startup-silence-rms", "0.0015"),
    ("--doa-output-frame", "uma16-board"),
    ("--doa-offset-deg", "-7"),
    ("--doa-min-rms", "0.0002"),
    ("--doa-min-confidence", "0.00002"),
    ("--doa-min-valid-pairs", "1"),
    ("--doa-smooth-alpha", "0.70"),
    ("--doa-hold-frames", "2"),
    ("--doa-sector", "full"),
    ("--doa-room-profile", "small"),
    ("--doa-lag-mode", "gcc-phat"),
    ("--doa-band-voting", "off"),
    ("--doa-band-count", "1"),
    ("--doa-beam-scan", "off"),
    ("--doa-beam-scan-step-deg", "5"),
    ("--doa-inlier-threshold-samples", "10"),
    ("--doa-jump-guard-deg", "15"),
    ("--doa-jump-confirm-frames", "12"),
]


def has_flag(args, flag):
    return any(arg == flag or arg.startswith(flag + "=") for arg in args)


def append_default_args(runtime_cmd, defaults, explicit_args):
    for flag, value in defaults:
        if has_flag(runtime_cmd, flag) or has_flag(explicit_args, flag):
            continue
        if value.startswith("-"):
            runtime_cmd.append(f"{flag}={value}")
        else:
            runtime_cmd.extend([flag, value])


def read_known_angle(path):
    data = load_json(path)
    value = data.get("known_angle_deg")
    return safe_float(value)


def read_spatial_channels(path):
    data = load_json(path)
    value = data.get("spatial_channels")
    try:
        value = int(value)
    except Exception:
        return None
    return value if value >= 1 else None


manifests = sorted(path for path in captures_dir.rglob(pattern) if path.is_file())
if not manifests:
    print(f"No manifests matched {pattern!r} under {captures_dir}", file=sys.stderr)
    sys.exit(2)

rows = []
for manifest in manifests:
    run_id = manifest.stem
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    score_file = run_dir / "score.json"
    doa_file = run_dir / "doa.csv"
    recognition_file = run_dir / "recognition.csv"
    multi_source_file = run_dir / "multi_source.jsonl"
    runtime_log = run_dir / "runtime.log"
    report_json = run_dir / "runtime_log_report.json"
    report_text = run_dir / "runtime_log_report.txt"

    # Re-running the same manifest into the same output directory should not
    # inherit stale artifacts from a previous attempt.
    for path in (score_file, doa_file, recognition_file, multi_source_file, runtime_log, report_json, report_text):
        remove_if_exists(path)

    known_angle = safe_float(known_angle_override) if known_angle_override else None
    spatial_channels = read_spatial_channels(manifest)
    if known_angle is None:
        known_angle = read_known_angle(manifest)
    if known_angle is None:
        print(
            f"Skipping {manifest}: no --known-angle override and no known_angle_deg field in manifest",
            file=sys.stderr,
        )
        score_file.write_text(
            json.dumps(
                {"run_id": run_id, "manifest": str(manifest), "status": "skipped_no_known_angle"},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        rows.append(
            {
                "run_id": run_id,
                "manifest": str(manifest),
                "status": "skipped_no_known_angle",
                "known_angle_deg": None,
                "spatial_channels": spatial_channels,
                "score_file": str(score_file),
            }
        )
        continue
    if spatial_channels is None:
        print(f"Skipping {manifest}: missing spatial_channels field in manifest", file=sys.stderr)
        score_file.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "manifest": str(manifest),
                    "known_angle_deg": known_angle,
                    "status": "skipped_no_spatial_channels",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        rows.append(
            {
                "run_id": run_id,
                "manifest": str(manifest),
                "status": "skipped_no_spatial_channels",
                "known_angle_deg": known_angle,
                "spatial_channels": None,
                "score_file": str(score_file),
            }
        )
        continue

    runtime_cmd = [
        runtime_bin,
        "--model",
        model,
        "--class-map",
        class_map,
        "--replay-capture",
        str(manifest),
        "--spatial-channels",
        str(spatial_channels),
        "--replay-known-angle-deg",
        f"{known_angle:g}",
        "--replay-score-file",
        str(score_file),
        "--doa-log-file",
        str(doa_file),
        "--recognition-log-file",
        str(recognition_file),
        "--multi-source",
        "on",
        "--max-sources",
        "3",
        "--multi-source-log-file",
        str(multi_source_file),
    ]
    if spatial_channel_map:
        runtime_cmd.extend(["--spatial-channel-map", spatial_channel_map])
    if orangepi_defaults_enabled:
        append_default_args(runtime_cmd, ORANGEPI_REPLAY_DEFAULTS, extra_args)
    runtime_cmd.extend(extra_args)

    with runtime_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(runtime_cmd, stdout=handle, stderr=subprocess.STDOUT)

    if not score_file.exists():
        score_file.write_text(
            json.dumps(
                {"run_id": run_id, "manifest": str(manifest), "status": "missing_score_file"},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    report_exit_code = None
    report_error = None
    if runtime_log_report_enabled:
        report_cmd = [
            report_bin,
            "--run-dir",
            str(run_dir),
            "--report-json",
            str(report_json),
            "--report-text",
            str(report_text),
        ] + report_args
        try:
            subprocess.run(report_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            report_exit_code = 0
        except subprocess.CalledProcessError as exc:
            report_exit_code = exc.returncode
            report_error = exc.stderr.decode("utf-8", errors="replace")

    score = load_json(score_file)
    report = load_json(report_json) if runtime_log_report_enabled and report_exit_code == 0 else {}
    run_report = report.get("runs", [{}])[0] if isinstance(report.get("runs"), list) and report.get("runs") else {}
    doa_reason_counts = count_map(nested(run_report, "doa", "reason_counts"))
    rows.append(
        {
            "run_id": run_id,
            "manifest": str(manifest),
            "known_angle_deg": known_angle,
            "spatial_channels": spatial_channels,
            "exit_code": result.returncode,
            "status": "ok" if result.returncode == 0 else "failed",
            "report_status": (
                "ok"
                if runtime_log_report_enabled and report_exit_code == 0
                else ("skipped" if not runtime_log_report_enabled else "failed")
            ),
            "report_exit_code": report_exit_code,
            "score_file": str(score_file),
            "doa_file": str(doa_file),
            "recognition_file": str(recognition_file),
            "multi_source_file": str(multi_source_file),
            "runtime_log": str(runtime_log),
            "runtime_log_report_json": str(report_json) if runtime_log_report_enabled else "",
            "runtime_log_report_text": str(report_text) if runtime_log_report_enabled else "",
            "mean_abs_error_deg": safe_float(score.get("mean_abs_error_deg")),
            "speech_weighted_mean_abs_error_deg": safe_float(score.get("speech_weighted_mean_abs_error_deg")),
            "mean_onset_resolution_frames": safe_float(score.get("mean_onset_resolution_frames")),
            "mean_geometry_pull_deg": safe_float(score.get("mean_geometry_pull_deg")),
            "mean_jitter_deg": safe_float(score.get("mean_jitter_deg")),
            "accepted_frames": score.get("accepted_frames"),
            "held_frames": score.get("held_frames"),
            "stale_frames": score.get("stale_frames"),
            "suppressed_frames": score.get("suppressed_frames"),
            "dominant_doa_reason": dominant_count_key(doa_reason_counts),
            "doa_reason_counts": doa_reason_counts,
            "sticky_status_rate": safe_float(nested(run_report, "tuning", "sticky_status_rate")),
            "lagged_output_rate": safe_float(nested(run_report, "tuning", "lagged_output_rate")),
            "raw_output_lag_p90_deg": safe_float(nested(run_report, "tuning", "raw_output_lag_deg", "p90")),
            "held_streak_p95_frames": safe_float(nested(run_report, "tuning", "held_streak_frames", "p95")),
            "stale_streak_p95_frames": safe_float(nested(run_report, "tuning", "stale_streak_frames", "p95")),
            "settle_p90_frames": safe_float(nested(run_report, "tuning", "turn_settle", "settle_frames", "p90")),
            "settled_turn_rate": safe_float(nested(run_report, "tuning", "turn_settle", "settled_rate")),
            "turn_events": nested(run_report, "tuning", "turn_settle", "turn_events"),
            "unresolved_turns": nested(run_report, "tuning", "turn_settle", "unresolved_turns"),
            "output_step_p90_deg": safe_float(nested(run_report, "tuning", "output_step_deg", "p90")),
            "report_failures": report.get("failures", []),
            "report_error": report_error,
        }
    )

fieldnames = [
    "run_id",
    "manifest",
    "known_angle_deg",
    "spatial_channels",
    "exit_code",
    "status",
    "report_status",
    "report_exit_code",
    "mean_abs_error_deg",
    "speech_weighted_mean_abs_error_deg",
    "mean_onset_resolution_frames",
    "mean_geometry_pull_deg",
    "mean_jitter_deg",
    "sticky_status_rate",
    "lagged_output_rate",
    "raw_output_lag_p90_deg",
    "held_streak_p95_frames",
    "stale_streak_p95_frames",
    "settle_p90_frames",
    "settled_turn_rate",
    "turn_events",
    "unresolved_turns",
    "output_step_p90_deg",
    "accepted_frames",
    "held_frames",
    "stale_frames",
    "suppressed_frames",
    "dominant_doa_reason",
    "doa_reason_counts",
    "score_file",
    "doa_file",
    "recognition_file",
    "multi_source_file",
    "runtime_log",
    "runtime_log_report_json",
    "runtime_log_report_text",
]

summary_tsv = out_dir / "summary.tsv"
with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: tsv_value(value) for key, value in row.items()})

summary_json = out_dir / "summary.json"
summary_json.write_text(
    json.dumps(
        {
            "captures": rows,
            "runtime_log_report_enabled": runtime_log_report_enabled,
            "runtime_report_threshold_args": report_args,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

print(f"Summary TSV: {summary_tsv}")
print(f"Summary JSON: {summary_json}")
PY
