#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
binary="${project_dir}/target/release/yamnet-rust"

usage() {
  cat <<'EOF'
Usage:
  score_capture_dir.sh --captures DIR [options]

Required:
  --captures DIR            Directory containing replay manifest JSON files

Optional:
  --out-dir DIR             Output directory for run artifacts
  --known-angle DEG         Override known angle for every capture
  --model PATH              ONNX model path (default: ../yamnet_with_embeddings.onnx)
  --class-map PATH          Class map CSV path (default: ../yamnet_class_map.csv)
  --spatial-channel-map CSV Channel map passed into replay runs
  --pattern GLOB            Filename glob to select manifests (default: *_manifest.json)
  --extra-args TOKEN        Extra runtime arg token appended to every run (repeat once per token)
  --skip-build              Reuse the existing release binary instead of rebuilding
  --help                    Show this message

Behavior:
  - If --known-angle is not provided, the script reads known_angle_deg from each
    manifest JSON when present.
  - Each replay run writes its own score JSON, DoA CSV, recognition CSV,
    multi-source JSONL, and runtime log under the output directory.
  - The script also writes summary.tsv and summary.json at the top level of the
    output directory.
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
build_enabled="on"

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
    --extra-args)
      extra_args+=("${2:-}")
      shift 2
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
  cargo build --manifest-path "${project_dir}/Cargo.toml" --release
elif [[ ! -x "${binary}" ]]; then
  echo "Release binary not found and --skip-build was set: ${binary}" >&2
  exit 2
fi

python_args=(
  "${captures_dir}"
  "${out_dir}"
  "${known_angle_override}"
  "${model}"
  "${class_map}"
  "${spatial_channel_map}"
  "${pattern}"
  "${binary}"
)
if ((${#extra_args[@]} > 0)); then
  python_args+=("${extra_args[@]}")
fi

python3 - "${python_args[@]}" <<'PY'
import json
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
binary = sys.argv[8]
extra_args = list(sys.argv[9:])

manifests = sorted(path for path in captures_dir.rglob(pattern) if path.is_file())
if not manifests:
    print(f"No manifests matched {pattern!r} under {captures_dir}", file=sys.stderr)
    sys.exit(2)

def read_known_angle(path: pathlib.Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    value = data.get("known_angle_deg")
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    if not (value == value and abs(value) != float("inf")):
        return None
    return value


def read_spatial_channels(path: pathlib.Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    value = data.get("spatial_channels")
    try:
        value = int(value)
    except Exception:
        return None
    return value if value >= 1 else None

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

    known_angle = known_angle_override if known_angle_override != "" else None
    spatial_channels = read_spatial_channels(manifest)
    if known_angle is None:
        manifest_angle = read_known_angle(manifest)
        if manifest_angle is None:
            print(
                f"Skipping {manifest}: no --known-angle override and no known_angle_deg field in manifest",
                file=sys.stderr,
            )
            score_file.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "manifest": str(manifest),
                        "status": "skipped_no_known_angle",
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
                    "score_file": str(score_file),
                    "status": "skipped_no_known_angle",
                    "known_angle_deg": None,
                    "spatial_channels": spatial_channels,
                }
            )
            continue
        known_angle = f"{manifest_angle:g}"
    if spatial_channels is None:
        print(
            f"Skipping {manifest}: missing spatial_channels field in manifest",
            file=sys.stderr,
        )
        score_file.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "manifest": str(manifest),
                    "known_angle_deg": float(known_angle),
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
                "score_file": str(score_file),
                "status": "skipped_no_spatial_channels",
                "known_angle_deg": float(known_angle),
                "spatial_channels": None,
            }
        )
        continue

    cmd = [
        binary,
        "--model",
        model,
        "--class-map",
        class_map,
        "--replay-capture",
        str(manifest),
        "--spatial-channels",
        str(spatial_channels),
        "--replay-known-angle-deg",
        known_angle,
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
        cmd.extend(["--spatial-channel-map", spatial_channel_map])
    cmd.extend(extra_args)

    with runtime_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)

    if not score_file.exists():
        score_file.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "manifest": str(manifest),
                    "status": "missing_score_file",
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
            "score_file": str(score_file),
            "doa_file": str(doa_file),
            "recognition_file": str(recognition_file),
            "multi_source_file": str(multi_source_file),
            "runtime_log": str(runtime_log),
            "known_angle_deg": float(known_angle),
            "spatial_channels": spatial_channels,
            "exit_code": result.returncode,
            "status": "ok" if result.returncode == 0 else "failed",
        }
    )

summary_tsv = out_dir / "summary.tsv"
with summary_tsv.open("w", encoding="utf-8") as handle:
    handle.write(
        "run_id\tmanifest\tknown_angle_deg\tspatial_channels\texit_code\tstatus\tscore_file\tdoa_file\trecognition_file\tmulti_source_file\truntime_log\n"
    )
    for row in rows:
        handle.write(
            "{run_id}\t{manifest}\t{known_angle_deg}\t{spatial_channels}\t{exit_code}\t{status}\t{score_file}\t{doa_file}\t{recognition_file}\t{multi_source_file}\t{runtime_log}\n".format(
                run_id=row["run_id"],
                manifest=row["manifest"],
                known_angle_deg="" if row.get("known_angle_deg") is None else row["known_angle_deg"],
                spatial_channels="" if row.get("spatial_channels") is None else row["spatial_channels"],
                exit_code=row.get("exit_code", ""),
                status=row["status"],
                score_file=row["score_file"],
                doa_file=row.get("doa_file", ""),
                recognition_file=row.get("recognition_file", ""),
                multi_source_file=row.get("multi_source_file", ""),
                runtime_log=row.get("runtime_log", ""),
            )
        )

summary_json = out_dir / "summary.json"
summary_json.write_text(
    json.dumps({"captures": rows}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

print(f"Summary TSV: {summary_tsv}")
print(f"Summary JSON: {summary_json}")
PY
