#!/usr/bin/env bash
set -euo pipefail

TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/${TARGET_USER}/yamnet}"
speech_only="off"
from_beginning="off"
deg_360="off"
show_deg="off"
multi_source_jsonl="/tmp/yamnet-orangepi-multi-source.jsonl"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Streams a merged, live recognition + DoA view from the Orange Pi in one terminal.

Options:
  --host HOST         Orange Pi host (default: ${TARGET_HOST})
  --user USER         SSH user (default: ${TARGET_USER})
  --port PORT         SSH port (default: ${TARGET_PORT})
  --key PATH          SSH private key (default: ${SSH_KEY_PATH})
  --remote-root PATH  Remote repo root (default: ${REMOTE_ROOT})
  --speech-only       Only print rows where top1 label is Speech
  --from-beginning    Replay existing merged rows before following new data
  --show-deg          Include numeric final/raw angle columns (debug mode)
  --deg-360           Display final/output angle in [0, 360)
  --multi-source-jsonl PATH
                      Path to multi-source JSONL log (default: ${multi_source_jsonl})
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      TARGET_HOST="$2"
      shift 2
      ;;
    --user)
      TARGET_USER="$2"
      shift 2
      ;;
    --port)
      TARGET_PORT="$2"
      shift 2
      ;;
    --key)
      SSH_KEY_PATH="$2"
      shift 2
      ;;
    --remote-root)
      REMOTE_ROOT="$2"
      shift 2
      ;;
    --speech-only)
      speech_only="on"
      shift
      ;;
    --from-beginning)
      from_beginning="on"
      shift
      ;;
    --deg-360)
      deg_360="on"
      shift
      ;;
    --show-deg)
      show_deg="on"
      shift
      ;;
    --multi-source-jsonl)
      multi_source_jsonl="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

remote_py="${REMOTE_ROOT}/tools/orangepi/live_recognition_doa_view.py"
speech_flag=""
if [[ "${speech_only}" == "on" ]]; then
  speech_flag=" --speech-only"
fi
from_beginning_flag=""
if [[ "${from_beginning}" == "on" ]]; then
  from_beginning_flag=" --from-beginning"
fi
deg_360_flag=""
if [[ "${deg_360}" == "on" ]]; then
  deg_360_flag=" --deg-360"
fi
show_deg_flag=""
if [[ "${show_deg}" == "on" ]]; then
  show_deg_flag=" --show-deg"
fi
multi_source_jsonl_flag=""
if [[ -n "${multi_source_jsonl}" ]]; then
  multi_source_jsonl_flag=" --multi-source-jsonl '${multi_source_jsonl}'"
fi

exec ssh \
  -i "${SSH_KEY_PATH}" \
  -p "${TARGET_PORT}" \
  -o ConnectTimeout=10 \
  -o StrictHostKeyChecking=accept-new \
  "${TARGET_USER}@${TARGET_HOST}" \
  "python3 '${remote_py}'${speech_flag}${from_beginning_flag}${show_deg_flag}${deg_360_flag}${multi_source_jsonl_flag}"
