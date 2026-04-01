#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"

bin="${project_dir}/target/release/yamnet-rust"
if [[ ! -x "${bin}" ]]; then
  cargo build --manifest-path "${project_dir}/Cargo.toml" --release
fi

usage() {
  cat <<'EOF'
Usage:
  replay_score_sweep.sh --capture /path/to/replay_manifest.json [options]

Required:
  --capture PATH            Replay capture manifest produced by the runtime

Optional:
  --out-dir PATH            Output directory for run logs and JSON scores
  --known-angle DEG         Known source azimuth for scoring (default: from env REPLAY_KNOWN_ANGLE_DEG or manifest known_angle_deg)
  --model PATH              ONNX model path (default: ../yamnet_with_embeddings.onnx)
  --class-map PATH          Class map CSV path (default: ../yamnet_class_map.csv)
  --spatial-channel-map CSV Channel map passed into replay runs
  --extra-args TOKEN        Extra runtime arg token appended to every run (repeat once per token)
  --help                    Show this message

Environment overrides:
  OUT_DIR, MODEL, CLASS_MAP, REPLAY_KNOWN_ANGLE_DEG

The script sweeps a compact DoA matrix across room profiles, lag modes, and
band-voting settings, then writes one JSON score per run plus a summary file.
EOF
}

capture=""
out_dir="${OUT_DIR:-}"
known_angle="${REPLAY_KNOWN_ANGLE_DEG:-}"
model="${MODEL:-${project_dir}/../yamnet_with_embeddings.onnx}"
class_map="${CLASS_MAP:-${project_dir}/../yamnet_class_map.csv}"
spatial_channel_map=""
extra_args=()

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
    --extra-args)
      extra_args+=("${2:-}")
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

matrix_profiles=(small default open)
matrix_lag_modes=(gcc-phat xcorr)
matrix_band_voting=(on off)
matrix_confidence=(0.10 0.15 0.20)

summary_tsv="${out_dir}/summary.tsv"
summary_json="${out_dir}/summary.json"
echo -e "run_id\troom_profile\tlag_mode\tband_voting\tmin_confidence\tscore_file" > "${summary_tsv}"

run_idx=0
for room_profile in "${matrix_profiles[@]}"; do
  for lag_mode in "${matrix_lag_modes[@]}"; do
    for band_voting in "${matrix_band_voting[@]}"; do
      for min_confidence in "${matrix_confidence[@]}"; do
        run_idx=$((run_idx + 1))
        run_id="$(printf '%02d_%s_%s_%s_c%s' "${run_idx}" "${room_profile}" "${lag_mode}" "${band_voting}" "${min_confidence//./p}")"
        run_dir="${out_dir}/${run_id}"
        mkdir -p "${run_dir}"
        score_file="${run_dir}/score.json"
        runtime_log="${run_dir}/runtime.log"
        run_json="${run_dir}/run.json"

        cat > "${run_json}" <<EOF
{
  "run_id": "${run_id}",
  "capture": "${capture}",
  "room_profile": "${room_profile}",
  "lag_mode": "${lag_mode}",
  "band_voting": "${band_voting}",
  "min_confidence": ${min_confidence},
  "known_angle_deg": ${known_angle}
}
EOF

        cmd=(
          "${bin}"
          --model "${model}"
          --class-map "${class_map}"
          --replay-capture "${capture}"
          --spatial-channels "${spatial_channels}"
          --replay-known-angle-deg "${known_angle}"
          --replay-score-file "${score_file}"
          --doa-room-profile "${room_profile}"
          --doa-lag-mode "${lag_mode}"
          --doa-band-voting "${band_voting}"
          --doa-min-confidence "${min_confidence}"
          --doa-log-file "${run_dir}/doa.csv"
          --recognition-log-file "${run_dir}/recognition.csv"
        )
        if [[ -n "${spatial_channel_map}" ]]; then
          cmd+=(--spatial-channel-map "${spatial_channel_map}")
        fi
        if ((${#extra_args[@]} > 0)); then
          cmd+=("${extra_args[@]}")
        fi

        echo "Running ${run_id}"
        if ! "${cmd[@]}" > "${runtime_log}" 2>&1; then
          echo "Run failed: ${run_id}" >&2
        fi
        if [[ ! -s "${score_file}" ]]; then
          cat > "${score_file}" <<EOF
{
  "run_id": "${run_id}",
  "error": "missing_score_file"
}
EOF
        fi

        echo -e "${run_id}\t${room_profile}\t${lag_mode}\t${band_voting}\t${min_confidence}\t${score_file}" >> "${summary_tsv}"
      done
    done
  done
done

python3 - "${summary_tsv}" "${summary_json}" <<'PY'
import json
import pathlib
import sys

summary_tsv = pathlib.Path(sys.argv[1])
summary_json = pathlib.Path(sys.argv[2])
rows = []
with summary_tsv.open("r", encoding="utf-8") as handle:
    next(handle)
    for line in handle:
        line = line.rstrip("\n")
        if not line:
            continue
        run_id, room_profile, lag_mode, band_voting, min_confidence, score_file = line.split("\t")
        rows.append(
            {
                "run_id": run_id,
                "room_profile": room_profile,
                "lag_mode": lag_mode,
                "band_voting": band_voting,
                "min_confidence": float(min_confidence),
                "score_file": score_file,
            }
        )

summary_json.write_text(json.dumps({"runs": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

echo "Sweep complete: ${out_dir}"
echo "Summary TSV: ${summary_tsv}"
echo "Summary JSON: ${summary_json}"
