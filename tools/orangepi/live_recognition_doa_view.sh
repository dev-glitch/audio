#!/usr/bin/env bash
set -euo pipefail

TARGET_HOST="${TARGET_HOST:-192.168.77.2}"
TARGET_USER="${TARGET_USER:-orangepi}"
TARGET_PORT="${TARGET_PORT:-22}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519_orangepi}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/${TARGET_USER}/yamnet}"
mode="text"
speech_only="off"
from_beginning="off"
deg_360="off"
show_deg="off"
poll_sec="0.02"
top_sources="3"
window_rows="600"
RECOGNITION_LOG_FILE="${RECOGNITION_LOG_FILE:-/tmp/yamnet-orangepi-recognition.csv}"
DOA_LOG_FILE="${DOA_LOG_FILE:-/tmp/yamnet-orangepi-doa.csv}"
MULTI_SOURCE_LOG_FILE="${MULTI_SOURCE_LOG_FILE:-/tmp/yamnet-orangepi-multi-source.jsonl}"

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
  --mode MODE         View mode: text or compass (default: ${mode})
  --speech-only       Only print/update rows where top1 label is Speech
  --from-beginning    Replay existing merged rows before following new data
  --show-deg          Include numeric final/raw angle columns (text mode)
  --deg-360           Display final/output angle in [0, 360) when --show-deg is set
  --poll-sec SEC      Refresh interval in seconds (default: ${poll_sec})
  --top-sources N     Number of source slots/cards to render (default: ${top_sources})
  --window-rows N     In-memory timestamp cache size (default: ${window_rows})
  --multi-source-jsonl PATH
                      Path to multi-source JSONL log (default: ${MULTI_SOURCE_LOG_FILE})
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
    --mode)
      mode="$2"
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
    --poll-sec)
      poll_sec="$2"
      shift 2
      ;;
    --top-sources)
      top_sources="$2"
      shift 2
      ;;
    --window-rows)
      window_rows="$2"
      shift 2
      ;;
    --multi-source-jsonl)
      MULTI_SOURCE_LOG_FILE="$2"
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

ssh_cmd=(
  ssh
  -i "${SSH_KEY_PATH}"
  -p "${TARGET_PORT}"
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o StrictHostKeyChecking=accept-new
  "${TARGET_USER}@${TARGET_HOST}"
)

if ! "${ssh_cmd[@]}" "true" >/dev/null 2>&1; then
  cat >&2 <<EOF
remote live view unavailable: ssh to ${TARGET_USER}@${TARGET_HOST}:${TARGET_PORT} failed
check the direct ethernet link, board power, and that the Mac/Pi still own 192.168.77.1/24 and 192.168.77.2/24
EOF
  exit 1
fi

if ! "${ssh_cmd[@]}" "command -v python3 >/dev/null 2>&1"; then
  echo "remote live view unavailable: python3 is required on ${TARGET_USER}@${TARGET_HOST}" >&2
  exit 1
fi

exec "${ssh_cmd[@]}" \
  python3 -u - \
  --recognition-csv "${RECOGNITION_LOG_FILE}" \
  --doa-csv "${DOA_LOG_FILE}" \
  --multi-source-jsonl "${MULTI_SOURCE_LOG_FILE}" \
  --mode "${mode}" \
  --speech-only "${speech_only}" \
  --from-beginning "${from_beginning}" \
  --show-deg "${show_deg}" \
  --deg-360 "${deg_360}" \
  --poll-sec "${poll_sec}" \
  --top-sources "${top_sources}" \
  --window-rows "${window_rows}" <<'PY'
import argparse
import csv
import json
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

ARROWS = ["↓", "↗", "→", "↘", "↑", "↙", "←", "↖"]


def normalize_360(value: float) -> float:
    return value % 360.0


def angle_to_arrow(angle_deg: float) -> str:
    idx = int(((normalize_360(angle_deg) + 22.5) % 360.0) // 45.0)
    return ARROWS[idx % len(ARROWS)]


def ts_to_int(value) -> int:
    if value is None:
        return -1
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return -1


def parse_float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clamp_sources(value: int) -> int:
    return max(1, min(value, 6))


def clamp_cache(value: int) -> int:
    return max(100, value)


def format_score(value) -> str:
    number = parse_float(value)
    if number is None:
        return "-"
    return f"{number:.3f}"


def shorten(text: str, width: int) -> str:
    text = text or "-"
    if len(text) <= width:
        return text
    if width <= 1:
        return text[:width]
    return text[: width - 1] + "…"


def parse_label_scores(text: str, limit: int) -> list[dict]:
    entries: list[dict] = []
    for chunk in (text or "").split("|"):
        if not chunk:
            continue
        label, _, score_text = chunk.partition(":")
        label = label.strip().strip('"')
        if not label:
            continue
        score = parse_float(score_text.strip())
        entries.append({"label": label, "label_score": score})
        if len(entries) >= limit:
            break
    return entries


class CsvFollower:
    def __init__(self, path: Path, start_at_end: bool) -> None:
        self.path = path
        self.start_at_end = start_at_end
        self.file = None
        self.inode = None
        self.offset = 0
        self.headers: list[str] = []
        self.bootstrapped = False

    def _reset(self) -> None:
        if self.file is not None:
            self.file.close()
        self.file = None
        self.inode = None
        self.offset = 0
        self.headers = []

    def _open_if_needed(self) -> bool:
        if not self.path.exists():
            self._reset()
            return False

        stat = self.path.stat()
        if (
            self.file is None
            or self.inode != stat.st_ino
            or stat.st_size < self.offset
        ):
            self._reset()
            self.file = self.path.open("r", newline="")
            self.inode = stat.st_ino
            header_line = self.file.readline()
            if header_line:
                self.headers = next(csv.reader([header_line.rstrip("\n")]), [])
            if self.start_at_end and not self.bootstrapped:
                self.file.seek(0, 2)
            self.offset = self.file.tell()
            self.bootstrapped = True
        return True

    def read_updates(self) -> list[dict[str, str]]:
        if not self._open_if_needed() or not self.headers:
            return []

        self.file.seek(self.offset)
        out: list[dict[str, str]] = []
        while True:
            line = self.file.readline()
            if not line:
                break
            self.offset = self.file.tell()
            line = line.rstrip("\n")
            if not line:
                continue
            values = next(csv.reader([line]), [])
            row = {
                header: values[idx] if idx < len(values) else ""
                for idx, header in enumerate(self.headers)
            }
            if row.get("timestamp_ms", "").strip():
                out.append(row)
        return out


class JsonlFollower:
    def __init__(self, path: Path, start_at_end: bool) -> None:
        self.path = path
        self.start_at_end = start_at_end
        self.file = None
        self.inode = None
        self.offset = 0
        self.bootstrapped = False

    def _reset(self) -> None:
        if self.file is not None:
            self.file.close()
        self.file = None
        self.inode = None
        self.offset = 0

    def _open_if_needed(self) -> bool:
        if not self.path.exists():
            self._reset()
            return False

        stat = self.path.stat()
        if (
            self.file is None
            or self.inode != stat.st_ino
            or stat.st_size < self.offset
        ):
            self._reset()
            self.file = self.path.open("r")
            self.inode = stat.st_ino
            if self.start_at_end and not self.bootstrapped:
                self.file.seek(0, 2)
            self.offset = self.file.tell()
            self.bootstrapped = True
        return True

    def read_updates(self) -> list[dict]:
        if not self._open_if_needed():
            return []

        self.file.seek(self.offset)
        out: list[dict] = []
        while True:
            line = self.file.readline()
            if not line:
                break
            self.offset = self.file.tell()
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and ts_to_int(value.get("timestamp_ms")) >= 0:
                out.append(value)
        return out


def upsert_row(state: OrderedDict[str, dict], row: dict, limit: int) -> None:
    timestamp_ms = str(row.get("timestamp_ms", "")).strip()
    if not timestamp_ms:
        return
    state[timestamp_ms] = row
    state.move_to_end(timestamp_ms)
    while len(state) > limit:
        state.popitem(last=False)


def final_angle_fields(doa: dict[str, str], deg_360: bool) -> tuple[str, str, str]:
    raw = (doa.get("raw_doa_deg") or "").strip() or "-"
    smooth = (doa.get("smoothed_doa_deg") or "").strip()
    final_angle = smooth or raw
    arrow = "?"
    angle = parse_float(final_angle)
    if angle is not None:
        arrow = angle_to_arrow(angle)
        if deg_360:
            final_angle = f"{normalize_360(angle):.6f}"
    return final_angle, raw, arrow


def candidate_sort_key(candidate: dict, order: int) -> tuple[int, int]:
    rank = ts_to_int(candidate.get("rank"))
    if rank < 0:
        rank = 999
    return (rank, order)


def multi_source_entries(frame: dict | None, limit: int) -> list[dict]:
    if not isinstance(frame, dict):
        return []

    candidates: list[dict] = []
    primary = frame.get("primary")
    if isinstance(primary, dict):
        candidates.append(primary)
    raw_candidates = frame.get("candidates")
    if isinstance(raw_candidates, list):
        for candidate in raw_candidates:
            if isinstance(candidate, dict):
                candidates.append(candidate)
    if not candidates:
        raw_sources = frame.get("sources")
        if isinstance(raw_sources, list):
            for source in raw_sources:
                if isinstance(source, dict):
                    candidates.append(source)

    indexed = sorted(
        enumerate(candidates),
        key=lambda item: candidate_sort_key(item[1], item[0]),
    )
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for _, candidate in indexed:
        label = (
            str(candidate.get("label") or candidate.get("name") or candidate.get("source_type") or "")
            .strip()
        )
        if not label:
            continue
        angle = parse_float(candidate.get("angle_deg"))
        arrow = str(candidate.get("arrow") or "").strip()
        if not arrow and angle is not None:
            arrow = angle_to_arrow(angle)
        if not arrow:
            arrow = "?"
        key = (label, arrow)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "label": label,
                "arrow": arrow,
                "angle_deg": angle,
                "confidence": parse_float(candidate.get("confidence")),
                "beam_score": parse_float(candidate.get("beam_score")),
                "label_score": parse_float(candidate.get("custom_score"))
                or parse_float(candidate.get("human_score")),
                "source_type": str(candidate.get("source_type") or "-").strip() or "-",
            }
        )
        if len(out) >= limit:
            break
    return out


def fallback_entries(rec: dict[str, str], doa: dict[str, str], limit: int) -> list[dict]:
    shown = parse_label_scores(rec.get("shown_labels", ""), limit)
    if not shown:
        label = (rec.get("top1_label") or "").strip()
        if label:
            shown = [{"label": label, "label_score": parse_float(rec.get("top1_score"))}]

    final_angle, _, arrow = final_angle_fields(doa, False)
    angle = parse_float(final_angle)
    out: list[dict] = []
    for idx, item in enumerate(shown[:limit]):
        out.append(
            {
                "label": item["label"],
                "arrow": arrow if idx == 0 and angle is not None else "?",
                "angle_deg": angle if idx == 0 else None,
                "confidence": parse_float(doa.get("confidence")) if idx == 0 else None,
                "beam_score": None,
                "label_score": item.get("label_score"),
                "source_type": "primary-doa" if idx == 0 and angle is not None else "recognition-only",
            }
        )
    return out


def build_source_slots(
    rec: dict[str, str],
    doa: dict[str, str],
    multi: dict | None,
    limit: int,
) -> tuple[list[dict], bool]:
    entries = multi_source_entries(multi, limit)
    if entries:
        while len(entries) < limit:
            entries.append({})
        return entries[:limit], True

    entries = fallback_entries(rec, doa, limit)
    while len(entries) < limit:
        entries.append({})
    return entries[:limit], False


def text_header(args: argparse.Namespace) -> str:
    source_headers = [f"src{idx}" for idx in range(1, args.top_sources + 1)]
    if args.show_deg == "on":
        base = [
            "ts",
            "top1",
            "score",
            "dir",
            "final_deg",
            "raw_deg",
            *source_headers,
            "conf",
            "rec_status/reason",
            "doa_status/reason",
        ]
    else:
        base = [
            "ts",
            "top1",
            "score",
            "dir",
            *source_headers,
            "conf",
            "rec_status/reason",
            "doa_status/reason",
        ]
    return " | ".join(base)


def render_text_frame(
    timestamp_ms: str,
    rec: dict[str, str],
    doa: dict[str, str],
    multi: dict | None,
    args: argparse.Namespace,
) -> str | None:
    label = (rec.get("top1_label") or "").strip() or "(none)"
    if args.speech_only == "on" and label != "Speech":
        return None

    final_angle, raw_angle, primary_arrow = final_angle_fields(doa, args.deg_360 == "on")
    score = format_score(rec.get("top1_score"))
    conf = format_score(doa.get("confidence"))
    rec_status = f"{rec.get('status') or '-'}" + f"/{rec.get('reason') or '-'}"
    doa_status = f"{doa.get('status') or '-'}" + f"/{doa.get('reason') or '-'}"
    source_slots, has_multi = build_source_slots(rec, doa, multi, args.top_sources)

    source_cells = []
    for slot in source_slots:
        if not slot:
            source_cells.append("-")
            continue
        text = f"{slot.get('arrow') or '?'} {slot.get('label') or '-'}"
        if not has_multi and slot.get("source_type") == "recognition-only":
            text = f"? {slot.get('label') or '-'}"
        source_cells.append(shorten(text, 24))

    fields = [timestamp_ms, shorten(label, 24), score, primary_arrow]
    if args.show_deg == "on":
        fields.extend([final_angle, raw_angle])
    fields.extend(source_cells)
    fields.extend([conf, rec_status, doa_status])
    return " | ".join(fields)


def render_source_card(slot: dict, index: int, width: int) -> list[str]:
    title = f" Source {index} "
    label = slot.get("label") or "-"
    arrow = slot.get("arrow") or "?"
    angle = slot.get("angle_deg")
    angle_text = "-" if angle is None else f"{angle:.1f} deg"
    label_score = slot.get("label_score")
    score_text = "-" if label_score is None else f"{label_score:.3f}"
    conf = slot.get("confidence")
    conf_text = "-" if conf is None else f"{conf:.3f}"
    source_type = slot.get("source_type") or "-"

    body = [
        f"Label: {label}",
        f"Score: {score_text}",
        f"Dir:   {arrow} {angle_text}",
        f"Conf:  {conf_text}",
        f"Type:  {source_type}",
    ]

    lines = [f"╭{title:─^{width - 2}}╮"]
    for line in body:
        lines.append(f"│ {shorten(line, width - 4):<{width - 4}} │")
    lines.append(f"╰{'─' * (width - 2)}╯")
    return lines


def combine_cards(cards: list[list[str]], term_width: int) -> list[str]:
    if not cards:
        return []
    card_width = len(cards[0][0])
    joiner = "  "
    max_per_row = max(1, term_width // (card_width + len(joiner)))
    if max_per_row <= 1:
        lines: list[str] = []
        for card in cards:
            lines.extend(card)
        return lines

    lines: list[str] = []
    for start in range(0, len(cards), max_per_row):
        group = cards[start : start + max_per_row]
        group_height = max(len(card) for card in group)
        for row_idx in range(group_height):
            row = []
            for card in group:
                row.append(card[row_idx] if row_idx < len(card) else " " * card_width)
            lines.append(joiner.join(row))
        if start + max_per_row < len(cards):
            lines.append("")
    return lines


def render_compass_dashboard(
    timestamp_ms: str,
    rec: dict[str, str],
    doa: dict[str, str],
    multi: dict | None,
    args: argparse.Namespace,
) -> str | None:
    label = (rec.get("top1_label") or "").strip() or "(none)"
    if args.speech_only == "on" and label != "Speech":
        return None

    final_angle, raw_angle, primary_arrow = final_angle_fields(doa, args.deg_360 == "on")
    source_slots, has_multi = build_source_slots(rec, doa, multi, args.top_sources)
    term_width = shutil.get_terminal_size((120, 40)).columns
    top1_score = format_score(rec.get("top1_score"))
    doa_conf = format_score(doa.get("confidence"))
    rec_status = f"{rec.get('status') or '-'}" + f"/{rec.get('reason') or '-'}"
    doa_status = f"{doa.get('status') or '-'}" + f"/{doa.get('reason') or '-'}"

    lines = [
        "Orange Pi YAMNet Live Compass",
        (
            f"ts={timestamp_ms}  top1={label} ({top1_score})  "
            f"primary={primary_arrow} {final_angle}  conf={doa_conf}"
        ),
        f"rec={rec_status}  doa={doa_status}",
    ]
    if args.show_deg == "on":
        lines.append(f"raw_doa={raw_angle}")
    if not has_multi:
        lines.append(
            "multi-source unavailable for this frame; showing recognition/primary-DoA fallback"
        )
    lines.append("")

    cards = [render_source_card(slot, idx + 1, 28) for idx, slot in enumerate(source_slots)]
    lines.extend(combine_cards(cards, term_width))
    return "\n".join(lines)


def clear_and_print(text: str) -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        print(text, flush=True)


def mature_common_timestamps(
    rec_rows: OrderedDict[str, dict],
    doa_rows: OrderedDict[str, dict],
    multi_rows: OrderedDict[str, dict],
    multi_stream_seen: bool,
    last_emitted_ts: int,
) -> list[str]:
    common = sorted(
        (ts for ts in rec_rows.keys() if ts in doa_rows),
        key=ts_to_int,
    )
    if not common:
        return []

    ready: list[str] = []
    for idx, timestamp_ms in enumerate(common):
        ts_value = ts_to_int(timestamp_ms)
        if ts_value <= last_emitted_ts:
            continue
        is_newest = idx == len(common) - 1
        has_multi = timestamp_ms in multi_rows
        if not is_newest or has_multi or not multi_stream_seen:
            ready.append(timestamp_ms)
    return ready


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recognition-csv", required=True)
    parser.add_argument("--doa-csv", required=True)
    parser.add_argument("--multi-source-jsonl", required=True)
    parser.add_argument("--mode", choices=("text", "compass"), default="text")
    parser.add_argument("--speech-only", choices=("on", "off"), default="off")
    parser.add_argument("--from-beginning", choices=("on", "off"), default="off")
    parser.add_argument("--show-deg", choices=("on", "off"), default="off")
    parser.add_argument("--deg-360", choices=("on", "off"), default="off")
    parser.add_argument("--poll-sec", type=float, default=0.05)
    parser.add_argument("--top-sources", type=int, default=3)
    parser.add_argument("--window-rows", type=int, default=600)
    args = parser.parse_args()
    args.top_sources = clamp_sources(args.top_sources)
    args.window_rows = clamp_cache(args.window_rows)
    args.poll_sec = max(args.poll_sec, 0.02)

    rec_follower = CsvFollower(
        Path(args.recognition_csv),
        start_at_end=args.from_beginning != "on",
    )
    doa_follower = CsvFollower(
        Path(args.doa_csv),
        start_at_end=args.from_beginning != "on",
    )
    multi_follower = JsonlFollower(
        Path(args.multi_source_jsonl),
        start_at_end=args.from_beginning != "on",
    )

    rec_rows: OrderedDict[str, dict] = OrderedDict()
    doa_rows: OrderedDict[str, dict] = OrderedDict()
    multi_rows: OrderedDict[str, dict] = OrderedDict()
    multi_stream_seen = False
    last_emitted_ts = -1
    latest_dashboard = None

    if args.mode == "text":
        print(text_header(args), flush=True)

    while True:
        changed = False
        for row in rec_follower.read_updates():
            upsert_row(rec_rows, row, args.window_rows)
            changed = True
        for row in doa_follower.read_updates():
            upsert_row(doa_rows, row, args.window_rows)
            changed = True
        for row in multi_follower.read_updates():
            upsert_row(multi_rows, row, args.window_rows)
            multi_stream_seen = True
            changed = True

        ready = mature_common_timestamps(
            rec_rows,
            doa_rows,
            multi_rows,
            multi_stream_seen,
            last_emitted_ts,
        )
        if ready:
            for timestamp_ms in ready:
                rec = rec_rows[timestamp_ms]
                doa = doa_rows[timestamp_ms]
                multi = multi_rows.get(timestamp_ms)
                if args.mode == "text":
                    line = render_text_frame(timestamp_ms, rec, doa, multi, args)
                    if line is not None:
                        print(line, flush=True)
                else:
                    latest_dashboard = render_compass_dashboard(
                        timestamp_ms,
                        rec,
                        doa,
                        multi,
                        args,
                    )
                last_emitted_ts = ts_to_int(timestamp_ms)

        if args.mode == "compass" and changed and latest_dashboard is not None:
            clear_and_print(latest_dashboard)

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
PY
