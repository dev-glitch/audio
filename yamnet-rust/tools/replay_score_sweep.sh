#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"

runtime_bin="${project_dir}/target/release/yamnet-rust"
report_bin="${project_dir}/target/release/runtime_log_report"

usage() {
  cat <<'EOF'
Usage:
  replay_score_sweep.sh --capture /path/to/replay_manifest.json [options]

Required:
  --capture PATH                 Replay capture manifest produced by the runtime

Optional:
  --out-dir PATH                 Output directory for run logs, score JSONs, and runtime-log reports
  --known-angle DEG              Known source azimuth for scoring (default: from env REPLAY_KNOWN_ANGLE_DEG or manifest known_angle_deg)
  --model PATH                   ONNX model path (default: ../yamnet_with_embeddings.onnx)
  --class-map PATH               Class map CSV path (default: ../yamnet_class_map.csv)
  --spatial-channel-map CSV      Channel map passed into replay runs
  --room-profiles CSV            Comma-separated room profiles (default: small,default,open)
  --lag-modes CSV                Comma-separated lag modes (default: gcc-phat,xcorr)
  --band-voting-values CSV       Comma-separated band-voting values (default: on,off)
  --min-confidence-values CSV    Comma-separated DoA min-confidence values (default: 0.10,0.15,0.20)
  --sweep SPEC                   Extra sweep axis in the form flag=value1,value2 (repeatable)
  --report-threshold-arg TOKEN   Extra runtime_log_report arg token appended to every report run (repeat once per token)
  --extra-args TOKEN             Extra runtime arg token appended to every replay run (repeat once per token)
  --orangepi-defaults            Replay with deployed Orange Pi DoA defaults unless explicit sweep/extra args override them
  --skip-build                   Reuse the existing release binaries instead of rebuilding
  --help                         Show this message

Environment overrides:
  OUT_DIR, MODEL, CLASS_MAP, REPLAY_KNOWN_ANGLE_DEG

Behavior:
  - Every sweep run writes `score.json`, `runtime_log_report.json`, and
    `runtime_log_report.txt` under its run directory.
  - `summary.tsv` exposes replay accuracy plus stickiness-oriented DoA metrics.
  - `summary.json` includes the same metrics plus heuristic rankings for
    balanced tuning, settle speed, stability, and accuracy.

Examples:
  replay_score_sweep.sh --capture /tmp/doa_manifest.json \
    --sweep doa-hold-frames=0,1,2 \
    --sweep doa-smooth-alpha=0.35,0.55,0.75
EOF
}

capture=""
out_dir="${OUT_DIR:-}"
known_angle="${REPLAY_KNOWN_ANGLE_DEG:-}"
model="${MODEL:-${project_dir}/../yamnet_with_embeddings.onnx}"
class_map="${CLASS_MAP:-${project_dir}/../yamnet_class_map.csv}"
spatial_channel_map=""
room_profiles_csv="small,default,open"
lag_modes_csv="gcc-phat,xcorr"
band_voting_csv="on,off"
min_confidence_csv="0.10,0.15,0.20"
extra_args=()
report_threshold_args=()
sweep_specs=()
build_enabled="on"
orangepi_defaults_enabled="off"
min_confidence_values_explicit="off"

while (($# > 0)); do
  case "$1" in
    --capture)
      capture="${2:-}"
      shift 2
      ;;
    --out-dir)
      out_dir="${2:-}"
      shift 2
      ;;
    --known-angle)
      known_angle="${2:-}"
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
    --room-profiles)
      room_profiles_csv="${2:-}"
      shift 2
      ;;
    --lag-modes)
      lag_modes_csv="${2:-}"
      shift 2
      ;;
    --band-voting-values)
      band_voting_csv="${2:-}"
      shift 2
      ;;
    --min-confidence-values)
      min_confidence_csv="${2:-}"
      min_confidence_values_explicit="on"
      shift 2
      ;;
    --sweep)
      sweep_specs+=("${2:-}")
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

if [[ -z "${capture}" ]]; then
  echo "Missing required --capture manifest path." >&2
  usage >&2
  exit 2
fi
if [[ ! -f "${capture}" ]]; then
  echo "Capture manifest not found: ${capture}" >&2
  exit 2
fi
if [[ -z "${known_angle}" ]]; then
  known_angle="$(python3 - "${capture}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
try:
    data = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    print("")
    sys.exit(0)

value = data.get("known_angle_deg")
if value is None:
    print("")
    sys.exit(0)
try:
    value = float(value)
except Exception:
    print("")
    sys.exit(0)
if value != value or abs(value) == float("inf"):
    print("")
    sys.exit(0)
print(f"{value:g}")
PY
)"
fi
spatial_channels="$(python3 - "${capture}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
try:
    data = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    print("")
    sys.exit(0)

value = data.get("spatial_channels")
try:
    value = int(value)
except Exception:
    print("")
    sys.exit(0)
if value < 1:
    print("")
    sys.exit(0)
print(value)
PY
)"
if [[ -z "${known_angle}" ]]; then
  echo "Missing known angle. Pass --known-angle, set REPLAY_KNOWN_ANGLE_DEG, or store known_angle_deg in the manifest." >&2
  exit 2
fi
if [[ -z "${spatial_channels}" ]]; then
  echo "Missing spatial_channels in manifest: ${capture}" >&2
  exit 2
fi
if [[ -z "${out_dir}" ]]; then
  out_dir="${project_dir}/replay_scores_$(date +%Y%m%d_%H%M%S)"
fi

mkdir -p "${out_dir}"

if [[ "${build_enabled}" == "on" ]]; then
  cargo build --manifest-path "${project_dir}/Cargo.toml" --release --bin yamnet-rust --bin runtime_log_report
elif [[ ! -x "${runtime_bin}" || ! -x "${report_bin}" ]]; then
  echo "Release binaries not found and --skip-build was set: ${runtime_bin} ${report_bin}" >&2
  exit 2
fi

python_args=(
  "${capture}"
  "${out_dir}"
  "${known_angle}"
  "${model}"
  "${class_map}"
  "${spatial_channels}"
  "${spatial_channel_map}"
  "${runtime_bin}"
  "${report_bin}"
  "${room_profiles_csv}"
  "${lag_modes_csv}"
  "${band_voting_csv}"
  "${min_confidence_csv}"
  "${project_dir}"
  "${orangepi_defaults_enabled}"
  "${min_confidence_values_explicit}"
  "--extra-args-count" "${#extra_args[@]}"
)
if ((${#extra_args[@]} > 0)); then
  python_args+=("${extra_args[@]}")
fi
python_args+=("--report-args-count" "${#report_threshold_args[@]}")
if ((${#report_threshold_args[@]} > 0)); then
  python_args+=("${report_threshold_args[@]}")
fi
python_args+=("--sweep-count" "${#sweep_specs[@]}")
if ((${#sweep_specs[@]} > 0)); then
  python_args+=("${sweep_specs[@]}")
fi

python3 - "${python_args[@]}" <<'PY'
import csv
import itertools
import json
import math
import pathlib
import subprocess
import sys

capture = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
known_angle = float(sys.argv[3])
model = sys.argv[4]
class_map = sys.argv[5]
spatial_channels = int(sys.argv[6])
spatial_channel_map = sys.argv[7].strip()
runtime_bin = sys.argv[8]
report_bin = sys.argv[9]
room_profiles_csv = sys.argv[10]
lag_modes_csv = sys.argv[11]
band_voting_csv = sys.argv[12]
min_confidence_csv = sys.argv[13]
project_dir = pathlib.Path(sys.argv[14])
orangepi_defaults_enabled = sys.argv[15] == "on"
min_confidence_values_explicit = sys.argv[16] == "on"

idx = 17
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
idx += report_count
if sys.argv[idx] != "--sweep-count":
    raise SystemExit("expected --sweep-count marker")
sweep_count = int(sys.argv[idx + 1])
idx += 2
sweep_specs = list(sys.argv[idx : idx + sweep_count])


def split_csv(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def slug(text):
    out = []
    for char in text:
        if char.isalnum():
            out.append(char.lower())
        elif char in {".", "-"}:
            out.append("p" if char == "." else "-")
        else:
            out.append("_")
    return "".join(out).strip("_") or "value"


def parse_sweep_spec(spec):
    if "=" not in spec:
        raise SystemExit(f"invalid --sweep spec {spec!r}; expected flag=value1,value2")
    flag, values = spec.split("=", 1)
    flag = flag.strip().lstrip("-")
    parsed_values = split_csv(values)
    if not flag or not parsed_values:
        raise SystemExit(f"invalid --sweep spec {spec!r}; expected flag=value1,value2")
    return {"flag": flag, "values": parsed_values}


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


def metric_or_default(row, key, default):
    value = row.get(key)
    if value is None:
        return default
    return value


def ranking_cost(row, mode):
    inf = 1e9
    if mode == "balanced":
        return (
            metric_or_default(row, "speech_weighted_mean_abs_error_deg", inf) * 1.0
            + metric_or_default(row, "mean_onset_resolution_frames", 12.0) * 4.0
            + metric_or_default(row, "raw_output_lag_p90_deg", 90.0) * 0.5
            + metric_or_default(row, "held_streak_p95_frames", 8.0) * 3.0
            + metric_or_default(row, "settle_p90_frames", 12.0) * 4.0
            + metric_or_default(row, "lagged_output_rate", 1.0) * 40.0
            + metric_or_default(row, "sticky_status_rate", 1.0) * 25.0
            + (1.0 - metric_or_default(row, "settled_turn_rate", 0.0)) * 20.0
            + metric_or_default(row, "output_step_p90_deg", 90.0) * 0.15
        )
    if mode == "settle_speed":
        return (
            metric_or_default(row, "mean_onset_resolution_frames", 12.0) * 5.0
            + metric_or_default(row, "settle_p90_frames", 12.0) * 5.0
            + metric_or_default(row, "raw_output_lag_p90_deg", 90.0) * 0.4
            + (1.0 - metric_or_default(row, "settled_turn_rate", 0.0)) * 30.0
        )
    if mode == "stability":
        return (
            metric_or_default(row, "sticky_status_rate", 1.0) * 50.0
            + metric_or_default(row, "lagged_output_rate", 1.0) * 45.0
            + metric_or_default(row, "held_streak_p95_frames", 8.0) * 4.0
            + metric_or_default(row, "stale_streak_p95_frames", 8.0) * 3.0
            + metric_or_default(row, "output_step_p90_deg", 90.0) * 0.25
        )
    if mode == "accuracy":
        return (
            metric_or_default(row, "speech_weighted_mean_abs_error_deg", inf) * 1.0
            + metric_or_default(row, "mean_abs_error_deg", inf) * 0.6
            + metric_or_default(row, "mean_geometry_pull_deg", 45.0) * 0.2
        )
    raise ValueError(mode)


room_profiles = split_csv(room_profiles_csv)
lag_modes = split_csv(lag_modes_csv)
band_voting_values = split_csv(band_voting_csv)
if orangepi_defaults_enabled and not min_confidence_values_explicit:
    min_confidence_csv = "0.00002"
min_confidence_values = split_csv(min_confidence_csv)
sweeps = [parse_sweep_spec(spec) for spec in sweep_specs]

base_axes = [
    ("room_profile", room_profiles),
    ("lag_mode", lag_modes),
    ("band_voting", band_voting_values),
    ("min_confidence", min_confidence_values),
]
extra_axes = [(sweep["flag"], sweep["values"]) for sweep in sweeps]
all_axes = base_axes + extra_axes

runs = []
for run_idx, combo_values in enumerate(
    itertools.product(*(values for _, values in all_axes)), start=1
):
    combo = {name: value for (name, _), value in zip(all_axes, combo_values)}
    run_bits = [
        f"{run_idx:02d}",
        combo["room_profile"],
        combo["lag_mode"],
        combo["band_voting"],
        f"c{slug(combo['min_confidence'])}",
    ]
    for flag, _ in extra_axes:
        run_bits.append(f"{slug(flag)}_{slug(combo[flag])}")
    run_id = "_".join(run_bits)
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    score_file = run_dir / "score.json"
    recognition_file = run_dir / "recognition.csv"
    doa_file = run_dir / "doa.csv"
    multi_source_file = run_dir / "multi_source.jsonl"
    runtime_log = run_dir / "runtime.log"
    report_json = run_dir / "runtime_log_report.json"
    report_text = run_dir / "runtime_log_report.txt"

    # A reused run directory must not leak stale outputs into the current sweep.
    for path in (score_file, recognition_file, doa_file, multi_source_file, runtime_log, report_json, report_text):
        remove_if_exists(path)

    runtime_cmd = [
        runtime_bin,
        "--model",
        model,
        "--class-map",
        class_map,
        "--replay-capture",
        str(capture),
        "--spatial-channels",
        str(spatial_channels),
        "--replay-known-angle-deg",
        f"{known_angle:g}",
        "--replay-score-file",
        str(score_file),
        "--doa-room-profile",
        combo["room_profile"],
        "--doa-lag-mode",
        combo["lag_mode"],
        "--doa-band-voting",
        combo["band_voting"],
        "--doa-min-confidence",
        combo["min_confidence"],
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
    for flag, _ in extra_axes:
        runtime_cmd.extend([f"--{flag}", combo[flag]])
    if orangepi_defaults_enabled:
        append_default_args(runtime_cmd, ORANGEPI_REPLAY_DEFAULTS, extra_args)
    runtime_cmd.extend(extra_args)

    run_meta = {
        "run_id": run_id,
        "capture": str(capture),
        "known_angle_deg": known_angle,
        "room_profile": combo["room_profile"],
        "lag_mode": combo["lag_mode"],
        "band_voting": combo["band_voting"],
        "min_confidence": safe_float(combo["min_confidence"]),
        "sweep": {flag: combo[flag] for flag, _ in extra_axes},
        "runtime_cmd": runtime_cmd,
        "paths": {
            "run_dir": str(run_dir),
            "score_file": str(score_file),
            "recognition_file": str(recognition_file),
            "doa_file": str(doa_file),
            "multi_source_file": str(multi_source_file),
            "runtime_log": str(runtime_log),
            "runtime_log_report_json": str(report_json),
            "runtime_log_report_text": str(report_text),
        },
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"Running {run_id}", flush=True)
    with runtime_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(runtime_cmd, stdout=handle, stderr=subprocess.STDOUT)
    if not score_file.exists():
        score_file.write_text(
            json.dumps({"run_id": run_id, "error": "missing_score_file"}, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

    report_cmd = [
        report_bin,
        "--run-dir",
        str(run_dir),
        "--report-json",
        str(report_json),
        "--report-text",
        str(report_text),
    ] + report_args
    report_exit_code = 0
    report_error = None
    try:
        subprocess.run(report_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        report_exit_code = exc.returncode
        report_error = exc.stderr.decode("utf-8", errors="replace")

    score = load_json(score_file)
    report = load_json(report_json) if report_exit_code == 0 else {}
    run_report = report.get("runs", [{}])[0] if isinstance(report.get("runs"), list) and report.get("runs") else {}
    doa_reason_counts = count_map(nested(run_report, "doa", "reason_counts"))

    row = {
        "run_id": run_id,
        "status": "ok" if result.returncode == 0 else "failed",
        "exit_code": result.returncode,
        "report_exit_code": report_exit_code,
        "report_status": "ok" if report_exit_code == 0 and report else "failed",
        "room_profile": combo["room_profile"],
        "lag_mode": combo["lag_mode"],
        "band_voting": combo["band_voting"],
        "min_confidence": safe_float(combo["min_confidence"]),
        "score_file": str(score_file),
        "runtime_log_report_json": str(report_json),
        "runtime_log_report_text": str(report_text),
        "runtime_log": str(runtime_log),
        "sweep": {flag: combo[flag] for flag, _ in extra_axes},
        "mean_abs_error_deg": safe_float(score.get("mean_abs_error_deg")),
        "speech_weighted_mean_abs_error_deg": safe_float(score.get("speech_weighted_mean_abs_error_deg")),
        "mean_geometry_pull_deg": safe_float(score.get("mean_geometry_pull_deg")),
        "mean_jitter_deg": safe_float(score.get("mean_jitter_deg")),
        "mean_onset_resolution_frames": safe_float(score.get("mean_onset_resolution_frames")),
        "accepted_frames": score.get("accepted_frames"),
        "held_frames": score.get("held_frames"),
        "stale_frames": score.get("stale_frames"),
        "suppressed_frames": score.get("suppressed_frames"),
        "dominant_doa_reason": dominant_count_key(doa_reason_counts),
        "doa_reason_counts": doa_reason_counts,
        "sticky_status_rate": safe_float(nested(run_report, "tuning", "sticky_status_rate")),
        "lagged_output_rate": safe_float(nested(run_report, "tuning", "lagged_output_rate")),
        "raw_output_lag_mean_deg": safe_float(nested(run_report, "tuning", "raw_output_lag_deg", "mean")),
        "raw_output_lag_p90_deg": safe_float(nested(run_report, "tuning", "raw_output_lag_deg", "p90")),
        "raw_output_lag_p95_deg": safe_float(nested(run_report, "tuning", "raw_output_lag_deg", "p95")),
        "held_streak_p95_frames": safe_float(nested(run_report, "tuning", "held_streak_frames", "p95")),
        "stale_streak_p95_frames": safe_float(nested(run_report, "tuning", "stale_streak_frames", "p95")),
        "settle_p90_frames": safe_float(nested(run_report, "tuning", "turn_settle", "settle_frames", "p90")),
        "settle_p95_frames": safe_float(nested(run_report, "tuning", "turn_settle", "settle_frames", "p95")),
        "settled_turn_rate": safe_float(nested(run_report, "tuning", "turn_settle", "settled_rate")),
        "turn_events": nested(run_report, "tuning", "turn_settle", "turn_events"),
        "unresolved_turns": nested(run_report, "tuning", "turn_settle", "unresolved_turns"),
        "output_step_p90_deg": safe_float(nested(run_report, "tuning", "output_step_deg", "p90")),
        "report_failures": report.get("failures", []),
        "report_error": report_error,
    }
    row["balanced_cost"] = ranking_cost(row, "balanced")
    runs.append(row)

fieldnames = [
    "run_id",
    "status",
    "exit_code",
    "report_status",
    "report_exit_code",
    "room_profile",
    "lag_mode",
    "band_voting",
    "min_confidence",
]
for flag, _ in extra_axes:
    fieldnames.append(flag)
fieldnames.extend(
    [
        "balanced_cost",
        "mean_abs_error_deg",
        "speech_weighted_mean_abs_error_deg",
        "mean_onset_resolution_frames",
        "mean_geometry_pull_deg",
        "mean_jitter_deg",
        "sticky_status_rate",
        "lagged_output_rate",
        "raw_output_lag_mean_deg",
        "raw_output_lag_p90_deg",
        "raw_output_lag_p95_deg",
        "held_streak_p95_frames",
        "stale_streak_p95_frames",
        "settle_p90_frames",
        "settle_p95_frames",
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
        "runtime_log_report_json",
        "runtime_log_report_text",
        "runtime_log",
    ]
)

summary_tsv = out_dir / "summary.tsv"
with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for row in runs:
        tsv_row = dict(row)
        for flag, _ in extra_axes:
            tsv_row[flag] = row["sweep"].get(flag, "")
        writer.writerow({key: tsv_value(value) for key, value in tsv_row.items()})

rankings = {}
for mode in ("balanced", "settle_speed", "stability", "accuracy"):
    ordered = sorted(
        runs,
        key=lambda row: (ranking_cost(row, mode), row["run_id"]),
    )
    rankings[mode] = [
        {"run_id": row["run_id"], "cost": ranking_cost(row, mode)}
        for row in ordered[: min(10, len(ordered))]
    ]

summary_json = out_dir / "summary.json"
summary_json.write_text(
    json.dumps(
        {
            "capture": str(capture),
            "known_angle_deg": known_angle,
            "spatial_channels": spatial_channels,
            "sweep_axes": {
                "room_profile": room_profiles,
                "lag_mode": lag_modes,
                "band_voting": band_voting_values,
                "min_confidence": min_confidence_values,
                **{flag: values for flag, values in extra_axes},
            },
            "runtime_report_threshold_args": report_args,
            "runs": runs,
            "rankings": rankings,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

print(f"Sweep complete: {out_dir}")
print(f"Summary TSV: {summary_tsv}")
print(f"Summary JSON: {summary_json}")
PY
