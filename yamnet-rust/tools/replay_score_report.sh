#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  replay_score_report.sh --scores DIR [options]

Required:
  --scores DIR              Directory containing replay score JSON and DoA CSV files

Optional:
  --out-dir DIR             Output directory for report artifacts
  --top N                   Number of top/bottom runs and configs to print (default: 10)
  --help                    Show this message

Behavior:
  - Recursively scans for score JSON files under --scores.
  - Reads neighboring DoA CSV files when present for extra diagnostics.
  - Reads sibling run.json files when present so sweep configs can be aggregated.
  - Reads summary.json files when present so skipped runs are included too.
  - Writes per-run summaries, per-config aggregate summaries, histogram TSVs,
    and a compact markdown report.
EOF
}

scores_dir=""
out_dir=""
top_n=10

while (($# > 0)); do
  case "$1" in
    --scores)
      scores_dir="${2:-}"
      shift 2
      ;;
    --out-dir)
      out_dir="${2:-}"
      shift 2
      ;;
    --top)
      top_n="${2:-}"
      shift 2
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

if [[ -z "${scores_dir}" ]]; then
  echo "Missing required --scores directory." >&2
  usage >&2
  exit 2
fi
if [[ ! -d "${scores_dir}" ]]; then
  echo "Scores directory not found: ${scores_dir}" >&2
  exit 2
fi
if [[ -z "${out_dir}" ]]; then
  out_dir="${project_dir}/replay_reports_$(date +%Y%m%d_%H%M%S)"
fi
if ! [[ "${top_n}" =~ ^[0-9]+$ ]] || [[ "${top_n}" -lt 1 ]]; then
  echo "--top must be a positive integer." >&2
  exit 2
fi

mkdir -p "${out_dir}"

python3 - "${scores_dir}" "${out_dir}" "${top_n}" <<'PY'
import csv
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

scores_dir = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
top_n = int(sys.argv[3])


def read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def finite(value):
    try:
        value = float(value)
    except Exception:
        return None
    if not math.isfinite(value):
        return None
    return value


def pick_score_data(obj):
    if not isinstance(obj, dict):
        return None
    if "score" in obj and isinstance(obj["score"], dict):
        return obj["score"]
    return obj


def numeric(obj, *keys):
    for key in keys:
        if isinstance(obj, dict) and key in obj:
            value = finite(obj.get(key))
            if value is not None:
                return value
    return None


def text(obj, *keys):
    for key in keys:
        if isinstance(obj, dict) and obj.get(key) not in (None, ""):
            return str(obj.get(key))
    return ""


def mean(values):
    return (sum(values) / len(values)) if values else None


def pct(part, whole):
    return (100.0 * part / whole) if whole else None


def nearby_csv(path: pathlib.Path):
    candidates = [
        path / "doa.csv",
        path / "replay_doa.csv",
        path / "diagnostics_doa.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def nearby_run_json(path: pathlib.Path):
    candidate = path / "run.json"
    return candidate if candidate.exists() else None


def bucket_label(value, width):
    bucket = int(math.floor(value / width)) * width
    return f"{bucket:03d}-{bucket + width:03d}"


global_reason_totals = Counter()
global_geometry_pull_hist = Counter()
global_secondary_gap_hist = Counter()
global_angle_status_hist = defaultdict(Counter)


def doa_diagnostics(csv_path: pathlib.Path):
    stats = Counter()
    total = 0
    valid_pairs = []
    confidences = []
    geometry_pulls = []
    secondary_gaps = []
    stale_frames = 0
    accepted_frames = 0
    held_frames = 0
    suppressed_frames = 0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total += 1
            status = (row.get("status") or "").strip().lower() or "unknown"
            reason = (row.get("reason") or "").strip().lower() or "unknown"
            stats[f"status:{status}"] += 1
            stats[f"reason:{reason}"] += 1
            global_reason_totals[f"status:{status}"] += 1
            global_reason_totals[f"reason:{reason}"] += 1
            if status == "accepted":
                accepted_frames += 1
            elif status == "held":
                held_frames += 1
            elif status == "suppressed":
                suppressed_frames += 1
            elif status == "stale":
                stale_frames += 1
            valid = finite(row.get("valid_pairs"))
            if valid is not None:
                valid_pairs.append(valid)
            conf = finite(row.get("confidence"))
            if conf is not None:
                confidences.append(conf)
            pull = finite(row.get("geometry_pull_deg"))
            if pull is not None:
                geometry_pulls.append(pull)
                global_geometry_pull_hist[bucket_label(abs(pull), 10)] += 1
            gap = finite(row.get("secondary_gap_deg"))
            if gap is not None:
                secondary_gaps.append(gap)
                global_secondary_gap_hist[bucket_label(abs(gap), 10)] += 1
            smoothed = finite(row.get("smoothed_doa_deg"))
            if smoothed is not None:
                global_angle_status_hist[bucket_label(smoothed % 360.0, 15)][status] += 1

    return {
        "csv_path": str(csv_path),
        "rows": total,
        "accepted_frames": accepted_frames,
        "held_frames": held_frames,
        "stale_frames": stale_frames,
        "suppressed_frames": suppressed_frames,
        "accepted_rate_pct": pct(accepted_frames, total),
        "stale_rate_pct": pct(stale_frames, total),
        "suppressed_rate_pct": pct(suppressed_frames, total),
        "mean_valid_pairs": mean(valid_pairs),
        "mean_confidence": mean(confidences),
        "mean_geometry_pull_deg": mean(geometry_pulls),
        "mean_secondary_gap_deg": mean(secondary_gaps),
        "reason_counts": dict(stats),
    }


def base_row_from_score(score_path: pathlib.Path, data):
    if data is None:
        return {
            "run_id": score_path.parent.name,
            "score_file": str(score_path),
            "status": "invalid_json",
            "config_key": f"run:{score_path.parent.name}",
            "config_label": score_path.parent.name,
        }

    score = pick_score_data(data)
    if not isinstance(score, dict):
        score = {}
    run_meta_path = nearby_run_json(score_path.parent)
    run_meta = read_json(run_meta_path) if run_meta_path else {}
    if not isinstance(run_meta, dict):
        run_meta = {}
    run_id = text(data, "run_id") or text(score, "run_id") or text(run_meta, "run_id") or score_path.parent.name
    manifest = text(data, "manifest") or text(score, "manifest") or text(run_meta, "capture")
    known_angle = (
        numeric(data, "known_angle_deg")
        or numeric(score, "known_angle_deg")
        or numeric(run_meta, "known_angle_deg")
        or numeric(data, "known_angle", "expected_angle_deg")
        or numeric(score, "known_angle", "expected_angle_deg")
    )
    room_profile = text(run_meta, "room_profile") or text(data, "room_profile") or text(score, "room_profile")
    lag_mode = text(run_meta, "lag_mode") or text(data, "lag_mode") or text(score, "lag_mode")
    band_voting = text(run_meta, "band_voting") or text(data, "band_voting") or text(score, "band_voting")
    min_confidence = (
        numeric(run_meta, "min_confidence")
        or numeric(data, "min_confidence")
        or numeric(score, "min_confidence")
    )

    if room_profile or lag_mode or band_voting or min_confidence is not None:
        confidence_label = "" if min_confidence is None else f"{min_confidence:.3f}"
        config_key = f"{room_profile}|{lag_mode}|{band_voting}|{confidence_label}"
        config_label = (
            f"room={room_profile or '-'} lag={lag_mode or '-'} "
            f"band={band_voting or '-'} conf={confidence_label or '-'}"
        )
    else:
        config_key = f"run:{run_id}"
        config_label = run_id

    doa_path = nearby_csv(score_path.parent)
    doa = doa_diagnostics(doa_path) if doa_path else None

    row = {
        "run_id": run_id,
        "manifest": manifest,
        "score_file": str(score_path),
        "run_meta_file": str(run_meta_path) if run_meta_path else "",
        "doa_file": doa["csv_path"] if doa else "",
        "known_angle_deg": known_angle,
        "status": text(data, "status") or text(score, "status") or "ok",
        "exit_code": numeric(data, "exit_code"),
        "room_profile": room_profile,
        "lag_mode": lag_mode,
        "band_voting": band_voting,
        "min_confidence": min_confidence,
        "config_key": config_key,
        "config_label": config_label,
        "total_frames": numeric(score, "total_frames"),
        "output_frames": numeric(score, "output_frames"),
        "accepted_frames": numeric(score, "accepted_frames"),
        "held_frames": numeric(score, "held_frames"),
        "stale_frames": numeric(score, "stale_frames"),
        "suppressed_frames": numeric(score, "suppressed_frames"),
        "speech_like_frames": numeric(score, "speech_like_frames"),
        "speech_like_onsets": numeric(score, "speech_like_onsets"),
        "speech_onset_resolved": numeric(score, "speech_onset_resolved"),
        "mean_abs_error_deg": numeric(score, "mean_abs_error_deg"),
        "p50_abs_error_deg": numeric(score, "p50_abs_error_deg"),
        "p90_abs_error_deg": numeric(score, "p90_abs_error_deg"),
        "speech_weighted_mean_abs_error_deg": numeric(score, "speech_weighted_mean_abs_error_deg"),
        "mean_geometry_pull_deg": numeric(score, "mean_geometry_pull_deg"),
        "mean_jitter_deg": numeric(score, "mean_jitter_deg"),
        "mean_onset_resolution_frames": numeric(score, "mean_onset_resolution_frames"),
        "accepted_rate_pct": None,
        "stale_rate_pct": None,
        "suppressed_rate_pct": None,
        "mean_valid_pairs": None,
        "mean_confidence": None,
        "mean_secondary_gap_deg": None,
        "reason_counts": {},
    }
    if doa:
        row.update(
            {
                "accepted_rate_pct": doa["accepted_rate_pct"],
                "stale_rate_pct": doa["stale_rate_pct"],
                "suppressed_rate_pct": doa["suppressed_rate_pct"],
                "mean_valid_pairs": doa["mean_valid_pairs"],
                "mean_confidence": doa["mean_confidence"],
                "mean_secondary_gap_deg": doa["mean_secondary_gap_deg"],
                "reason_counts": dict(doa["reason_counts"]),
            }
        )

    primary_error = row["speech_weighted_mean_abs_error_deg"]
    if primary_error is None:
        primary_error = row["mean_abs_error_deg"]
    row["primary_error_deg"] = primary_error
    row["rank_key"] = (
        primary_error if primary_error is not None else float("inf"),
        row["p90_abs_error_deg"] if row["p90_abs_error_deg"] is not None else float("inf"),
        row["mean_jitter_deg"] if row["mean_jitter_deg"] is not None else float("inf"),
        row["stale_rate_pct"] if row["stale_rate_pct"] is not None else float("inf"),
        -1.0 * (row["accepted_rate_pct"] if row["accepted_rate_pct"] is not None else 0.0),
    )
    return row


records = []
seen_score_files = set()
for score_path in sorted(scores_dir.rglob("score.json")):
    data = read_json(score_path)
    row = base_row_from_score(score_path, data)
    records.append(row)
    seen_score_files.add(str(score_path.resolve()))

for summary_path in sorted(scores_dir.rglob("summary.json")):
    data = read_json(summary_path)
    if not isinstance(data, dict):
        continue
    captures = data.get("captures")
    if not isinstance(captures, list):
        continue
    for item in captures:
        if not isinstance(item, dict):
            continue
        score_file = item.get("score_file")
        if not score_file:
            continue
        score_path = pathlib.Path(score_file)
        try:
            score_key = str(score_path.resolve())
        except Exception:
            score_key = str(score_path)
        if score_key in seen_score_files:
            continue
        row = {
            "run_id": text(item, "run_id") or score_path.parent.name,
            "manifest": text(item, "manifest"),
            "score_file": str(score_path),
            "run_meta_file": "",
            "doa_file": text(item, "doa_file"),
            "known_angle_deg": numeric(item, "known_angle_deg"),
            "status": text(item, "status") or "unknown",
            "exit_code": numeric(item, "exit_code"),
            "room_profile": "",
            "lag_mode": "",
            "band_voting": "",
            "min_confidence": None,
            "config_key": f"run:{text(item, 'run_id') or score_path.parent.name}",
            "config_label": text(item, "run_id") or score_path.parent.name,
            "total_frames": None,
            "output_frames": None,
            "accepted_frames": None,
            "held_frames": None,
            "stale_frames": None,
            "suppressed_frames": None,
            "speech_like_frames": None,
            "speech_like_onsets": None,
            "speech_onset_resolved": None,
            "mean_abs_error_deg": None,
            "p50_abs_error_deg": None,
            "p90_abs_error_deg": None,
            "speech_weighted_mean_abs_error_deg": None,
            "mean_geometry_pull_deg": None,
            "mean_jitter_deg": None,
            "mean_onset_resolution_frames": None,
            "accepted_rate_pct": None,
            "stale_rate_pct": None,
            "suppressed_rate_pct": None,
            "mean_valid_pairs": None,
            "mean_confidence": None,
            "mean_secondary_gap_deg": None,
            "reason_counts": {},
            "primary_error_deg": None,
            "rank_key": (float("inf"), float("inf"), float("inf"), float("inf"), 0.0),
        }
        records.append(row)
        seen_score_files.add(score_key)

records.sort(key=lambda row: row["rank_key"])

config_groups = defaultdict(list)
for row in records:
    config_groups[row["config_key"]].append(row)


def group_summary(rows):
    manifests = set()
    reason_counts = Counter()
    for row in rows:
        if row.get("manifest"):
            manifests.add(row["manifest"])
        if isinstance(row.get("reason_counts"), dict):
            reason_counts.update(row["reason_counts"])

    def collect(key):
        values = []
        for row in rows:
            value = finite(row.get(key))
            if value is not None:
                values.append(value)
        return values

    primary_errors = collect("primary_error_deg")
    p90_errors = collect("p90_abs_error_deg")
    jitters = collect("mean_jitter_deg")
    stale_rates = collect("stale_rate_pct")
    accepted_rates = collect("accepted_rate_pct")
    confidences = collect("mean_confidence")
    secondary_gaps = collect("mean_secondary_gap_deg")
    geometry_pulls = collect("mean_geometry_pull_deg")
    onset_resolution = collect("mean_onset_resolution_frames")

    first = rows[0]
    summary = {
        "config_key": first["config_key"],
        "config_label": first["config_label"],
        "room_profile": first.get("room_profile", ""),
        "lag_mode": first.get("lag_mode", ""),
        "band_voting": first.get("band_voting", ""),
        "min_confidence": first.get("min_confidence"),
        "runs": len(rows),
        "captures": len(manifests),
        "mean_primary_error_deg": mean(primary_errors),
        "worst_primary_error_deg": max(primary_errors) if primary_errors else None,
        "mean_p90_abs_error_deg": mean(p90_errors),
        "mean_jitter_deg": mean(jitters),
        "mean_stale_rate_pct": mean(stale_rates),
        "mean_accepted_rate_pct": mean(accepted_rates),
        "mean_confidence": mean(confidences),
        "mean_secondary_gap_deg": mean(secondary_gaps),
        "mean_geometry_pull_deg": mean(geometry_pulls),
        "mean_onset_resolution_frames": mean(onset_resolution),
        "reason_counts": dict(reason_counts),
    }
    summary["rank_key"] = (
        summary["mean_primary_error_deg"] if summary["mean_primary_error_deg"] is not None else float("inf"),
        summary["mean_p90_abs_error_deg"] if summary["mean_p90_abs_error_deg"] is not None else float("inf"),
        summary["mean_jitter_deg"] if summary["mean_jitter_deg"] is not None else float("inf"),
        summary["mean_stale_rate_pct"] if summary["mean_stale_rate_pct"] is not None else float("inf"),
        -1.0 * (summary["mean_accepted_rate_pct"] if summary["mean_accepted_rate_pct"] is not None else 0.0),
        summary["worst_primary_error_deg"] if summary["worst_primary_error_deg"] is not None else float("inf"),
    )
    return summary


config_records = [group_summary(rows) for rows in config_groups.values()]
config_records.sort(key=lambda row: row["rank_key"])


def fmt(value, digits=3):
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            return f"{value:.{digits}f}"
        return ""
    return str(value)


summary_tsv = out_dir / "summary.tsv"
summary_json = out_dir / "summary.json"
config_tsv = out_dir / "config_summary.tsv"
config_json = out_dir / "config_summary.json"
report_md = out_dir / "report.md"
reason_tsv = out_dir / "reason_totals.tsv"
geometry_hist_tsv = out_dir / "geometry_pull_hist.tsv"
secondary_gap_hist_tsv = out_dir / "secondary_gap_hist.tsv"
angle_status_tsv = out_dir / "angle_status_hist.tsv"

with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(
        [
            "run_id",
            "status",
            "room_profile",
            "lag_mode",
            "band_voting",
            "min_confidence",
            "known_angle_deg",
            "primary_error_deg",
            "mean_abs_error_deg",
            "p90_abs_error_deg",
            "speech_weighted_mean_abs_error_deg",
            "mean_jitter_deg",
            "accepted_rate_pct",
            "stale_rate_pct",
            "suppressed_rate_pct",
            "mean_valid_pairs",
            "mean_confidence",
            "mean_secondary_gap_deg",
            "score_file",
            "doa_file",
            "manifest",
        ]
    )
    for row in records:
        writer.writerow(
            [
                row["run_id"],
                row["status"],
                row["room_profile"],
                row["lag_mode"],
                row["band_voting"],
                fmt(row["min_confidence"]),
                fmt(row["known_angle_deg"]),
                fmt(row["primary_error_deg"]),
                fmt(row["mean_abs_error_deg"]),
                fmt(row["p90_abs_error_deg"]),
                fmt(row["speech_weighted_mean_abs_error_deg"]),
                fmt(row["mean_jitter_deg"]),
                fmt(row["accepted_rate_pct"]),
                fmt(row["stale_rate_pct"]),
                fmt(row["suppressed_rate_pct"]),
                fmt(row["mean_valid_pairs"]),
                fmt(row["mean_confidence"]),
                fmt(row["mean_secondary_gap_deg"]),
                row["score_file"],
                row["doa_file"],
                row["manifest"],
            ]
        )

summary_json.write_text(
    json.dumps({"captures": records}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

with config_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(
        [
            "config_label",
            "room_profile",
            "lag_mode",
            "band_voting",
            "min_confidence",
            "runs",
            "captures",
            "mean_primary_error_deg",
            "worst_primary_error_deg",
            "mean_p90_abs_error_deg",
            "mean_jitter_deg",
            "mean_accepted_rate_pct",
            "mean_stale_rate_pct",
            "mean_confidence",
            "mean_secondary_gap_deg",
            "mean_geometry_pull_deg",
            "mean_onset_resolution_frames",
        ]
    )
    for row in config_records:
        writer.writerow(
            [
                row["config_label"],
                row["room_profile"],
                row["lag_mode"],
                row["band_voting"],
                fmt(row["min_confidence"]),
                row["runs"],
                row["captures"],
                fmt(row["mean_primary_error_deg"]),
                fmt(row["worst_primary_error_deg"]),
                fmt(row["mean_p90_abs_error_deg"]),
                fmt(row["mean_jitter_deg"]),
                fmt(row["mean_accepted_rate_pct"]),
                fmt(row["mean_stale_rate_pct"]),
                fmt(row["mean_confidence"]),
                fmt(row["mean_secondary_gap_deg"]),
                fmt(row["mean_geometry_pull_deg"]),
                fmt(row["mean_onset_resolution_frames"]),
            ]
        )

config_json.write_text(
    json.dumps({"configs": config_records}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

with reason_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(["reason", "count"])
    for reason, count in global_reason_totals.most_common():
        writer.writerow([reason, count])

with geometry_hist_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(["geometry_pull_abs_deg_bucket", "count"])
    for bucket, count in sorted(global_geometry_pull_hist.items()):
        writer.writerow([bucket, count])

with secondary_gap_hist_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(["secondary_gap_abs_deg_bucket", "count"])
    for bucket, count in sorted(global_secondary_gap_hist.items()):
        writer.writerow([bucket, count])

statuses = sorted({status for counts in global_angle_status_hist.values() for status in counts})
with angle_status_tsv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t")
    writer.writerow(["angle_bucket_deg", *statuses])
    for bucket in sorted(global_angle_status_hist):
        counts = global_angle_status_hist[bucket]
        writer.writerow([bucket, *[counts.get(status, 0) for status in statuses]])

best_runs = [row for row in records[:top_n] if row.get("primary_error_deg") is not None]
worst_runs = [
    row
    for row in sorted(records, key=lambda row: row["rank_key"], reverse=True)[:top_n]
    if row.get("primary_error_deg") is not None
]
best_configs = [
    row for row in config_records[:top_n] if row.get("mean_primary_error_deg") is not None
]
worst_configs = [
    row
    for row in sorted(config_records, key=lambda row: row["rank_key"], reverse=True)[:top_n]
    if row.get("mean_primary_error_deg") is not None
]


def run_line(row):
    return (
        f'{row["run_id"]} | err={fmt(row["primary_error_deg"])}deg | '
        f'p90={fmt(row["p90_abs_error_deg"])}deg | '
        f'jitter={fmt(row["mean_jitter_deg"])}deg | '
        f'accepted={fmt(row["accepted_rate_pct"])}% | '
        f'stale={fmt(row["stale_rate_pct"])}% | '
        f'conf={fmt(row["mean_confidence"])}'
    )


def config_line(row):
    return (
        f'{row["config_label"]} | runs={row["runs"]} | '
        f'mean_err={fmt(row["mean_primary_error_deg"])}deg | '
        f'worst_err={fmt(row["worst_primary_error_deg"])}deg | '
        f'mean_jitter={fmt(row["mean_jitter_deg"])}deg | '
        f'mean_stale={fmt(row["mean_stale_rate_pct"])}%'
    )


report = []
report.append("# Replay Score Report")
report.append("")
report.append(f"- Scores dir: `{scores_dir}`")
report.append(f"- Output dir: `{out_dir}`")
report.append(f"- Runs scanned: `{len(records)}`")
report.append(f"- Config groups: `{len(config_records)}`")
report.append("")
report.append("## Best Configs")
for row in best_configs:
    report.append(f"- {config_line(row)}")
report.append("")
report.append("## Worst Configs")
for row in worst_configs:
    report.append(f"- {config_line(row)}")
report.append("")
report.append("## Best Runs")
for row in best_runs:
    report.append(f"- {run_line(row)}")
report.append("")
report.append("## Worst Runs")
for row in worst_runs:
    report.append(f"- {run_line(row)}")
report.append("")
report.append("## Common Failure Reasons")
for reason, count in global_reason_totals.most_common(15):
    report.append(f"- {reason}: {count}")
report.append("")
report.append("## Output Files")
for path in [
    summary_tsv,
    summary_json,
    config_tsv,
    config_json,
    reason_tsv,
    geometry_hist_tsv,
    secondary_gap_hist_tsv,
    angle_status_tsv,
]:
    report.append(f"- `{path}`")
report.append("")
report_md.write_text("\n".join(report), encoding="utf-8")

print(f"Run summary TSV: {summary_tsv}")
print(f"Run summary JSON: {summary_json}")
print(f"Config summary TSV: {config_tsv}")
print(f"Config summary JSON: {config_json}")
print(f"Reason totals TSV: {reason_tsv}")
print(f"Geometry histogram TSV: {geometry_hist_tsv}")
print(f"Secondary-gap histogram TSV: {secondary_gap_hist_tsv}")
print(f"Angle/status histogram TSV: {angle_status_tsv}")
print(f"Report MD: {report_md}")
print("")
print("Best configs:")
for row in best_configs:
    print(f"  {config_line(row)}")
print("")
print("Worst runs:")
for row in worst_runs:
    print(f"  {run_line(row)}")
PY
