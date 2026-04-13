#!/usr/bin/env python3
"""Live merged view of recognition + DoA + multi-source logs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def _read_recent_rows(path: Path, max_rows: int) -> List[List[str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
    except FileNotFoundError:
        return []

    if not rows:
        return []

    start = 1 if rows[0] and rows[0][0] == "timestamp_ms" else 0
    data = [row for row in rows[start:] if row and row[0].strip()]
    if len(data) > max_rows:
        data = data[-max_rows:]
    return data


def _read_recent_jsonl(path: Path, max_rows: int) -> List[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            lines = [line.rstrip("\n") for line in fh if line.strip()]
    except FileNotFoundError:
        return []

    if len(lines) > max_rows:
        lines = lines[-max_rows:]

    rows: List[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("timestamp_ms") not in (None, ""):
            rows.append(row)
    return rows


def _by_ts(rows: List[List[str]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for row in rows:
        out[row[0]] = row
    return out


def _json_by_ts(rows: List[dict[str, Any]]) -> Dict[str, dict[str, Any]]:
    out: Dict[str, dict[str, Any]] = {}
    for row in rows:
        ts = row.get("timestamp_ms")
        if ts is None:
            continue
        out[str(ts)] = row
    return out


def _max_ts(rows: List[List[str]]) -> int:
    max_seen = -1
    for row in rows:
        if not row:
            continue
        try:
            ts = int(row[0])
        except (ValueError, TypeError):
            continue
        if ts > max_seen:
            max_seen = ts
    return max_seen


def _normalize_360(value: float) -> float:
    return value % 360.0


def _angle_to_arrow(angle_deg: float) -> str:
    # 0 deg = forward (down), +90 = right, 180 = back (up), -90 = left.
    # Up/down are intentionally inverted for operator preference.
    arrows = ["↓", "↗", "→", "↘", "↑", "↙", "←", "↖"]
    idx = int(((_normalize_360(angle_deg) + 22.5) % 360.0) // 45.0)
    return arrows[idx]


def _candidate_sort_key(candidate: dict[str, Any], order: int) -> tuple[int, int]:
    rank = candidate.get("rank")
    try:
        rank_key = int(rank)
    except (TypeError, ValueError):
        rank_key = 999
    return rank_key, order


def _format_candidate(candidate: dict[str, Any]) -> str | None:
    label = candidate.get("label") or candidate.get("name") or candidate.get("source_type")
    if not label:
        return None

    arrow = candidate.get("arrow")
    if not arrow:
        angle = candidate.get("angle_deg")
        try:
            arrow = _angle_to_arrow(float(angle))
        except (TypeError, ValueError):
            arrow = "?"
    return f"{arrow} {label}"


def _format_sources(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "-"

    candidates: List[dict[str, Any]] = []
    primary = entry.get("primary")
    if isinstance(primary, dict):
        candidates.append(primary)

    raw_candidates = entry.get("candidates")
    if isinstance(raw_candidates, list):
        for candidate in raw_candidates:
            if isinstance(candidate, dict):
                candidates.append(candidate)

    raw_sources = entry.get("sources")
    if isinstance(raw_sources, list) and not candidates:
        for source in raw_sources:
            if isinstance(source, dict):
                candidates.append(source)

    if not candidates:
        return "-"

    unique: List[str] = []
    seen: set[str] = set()
    for order, candidate in sorted(enumerate(candidates), key=lambda item: _candidate_sort_key(item[1], item[0])):
        text = _format_candidate(candidate)
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return " | ".join(unique) if unique else "-"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recognition-csv",
        default="/tmp/yamnet-orangepi-recognition.csv",
        help="Path to recognition CSV log.",
    )
    parser.add_argument(
        "--doa-csv",
        default="/tmp/yamnet-orangepi-doa.csv",
        help="Path to DoA CSV log.",
    )
    parser.add_argument(
        "--multi-source-jsonl",
        default="/tmp/yamnet-orangepi-multi-source.jsonl",
        help="Path to multi-source JSONL log.",
    )
    parser.add_argument(
        "--speech-only",
        action="store_true",
        help="Only print rows where top1 label is 'Speech'.",
    )
    parser.add_argument(
        "--from-beginning",
        action="store_true",
        help=(
            "Print existing merged rows first. By default the viewer starts from current "
            "file tails and only prints fresh rows appended after launch."
        ),
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=0.10,
        help="Polling interval in seconds.",
    )
    parser.add_argument(
        "--window-rows",
        type=int,
        default=300,
        help="Number of recent rows to scan in each file per poll.",
    )
    parser.add_argument(
        "--deg-360",
        action="store_true",
        help="Display final/output angle in [0, 360) instead of [-180, 180].",
    )
    parser.add_argument(
        "--show-deg",
        action="store_true",
        help="Show numeric final/raw angle columns in addition to the direction arrow.",
    )
    args = parser.parse_args()

    rec_path = Path(args.recognition_csv)
    doa_path = Path(args.doa_csv)
    multi_path = Path(args.multi_source_jsonl)
    window_rows = max(50, args.window_rows)
    poll_sec = max(0.02, args.poll_sec)

    last_seen_ts = -1
    if args.show_deg:
        print(
            "ts | label | score | dir | angle_deg(final) | raw_deg | sources | conf | rec_status/reason | doa_status/reason",
            flush=True,
        )
    else:
        print(
            "ts | label | score | dir | sources | conf | rec_status/reason | doa_status/reason",
            flush=True,
        )

    if not args.from_beginning:
        rec_rows = _read_recent_rows(rec_path, window_rows)
        doa_rows = _read_recent_rows(doa_path, window_rows)
        if rec_rows and doa_rows:
            rec_by_ts = _by_ts(rec_rows)
            doa_by_ts = _by_ts(doa_rows)
            common = [ts for ts in rec_by_ts if ts in doa_by_ts]
            if common:
                parsed_common = [int(ts) for ts in common if ts.isdigit()]
                if parsed_common:
                    last_seen_ts = max(parsed_common)
                else:
                    last_seen_ts = min(_max_ts(rec_rows), _max_ts(doa_rows))
            else:
                # No exact overlap yet; anchor to the older file tail so only new overlap prints.
                last_seen_ts = min(_max_ts(rec_rows), _max_ts(doa_rows))

    while True:
        rec_rows = _read_recent_rows(rec_path, window_rows)
        doa_rows = _read_recent_rows(doa_path, window_rows)
        if not rec_rows or not doa_rows:
            time.sleep(poll_sec)
            continue

        rec_by_ts = _by_ts(rec_rows)
        doa_by_ts = _by_ts(doa_rows)
        multi_by_ts = _json_by_ts(_read_recent_jsonl(multi_path, window_rows))
        common = [ts for ts in rec_by_ts if ts in doa_by_ts]
        if not common:
            time.sleep(poll_sec)
            continue

        def ts_key(v: str) -> int:
            try:
                return int(v)
            except ValueError:
                return -1

        for ts in sorted(common, key=ts_key):
            ts_int = ts_key(ts)
            if ts_int <= last_seen_ts:
                continue

            rec = rec_by_ts[ts]
            doa = doa_by_ts[ts]
            multi = multi_by_ts.get(ts)

            label = rec[5] if len(rec) > 5 and rec[5] else "(none)"
            if args.speech_only and label != "Speech":
                last_seen_ts = ts_int
                continue

            score = rec[6] if len(rec) > 6 and rec[6] else "-"
            rec_status = rec[2] if len(rec) > 2 else "-"
            rec_reason = rec[3] if len(rec) > 3 else "-"
            raw = doa[2] if len(doa) > 2 and doa[2] else "-"
            smooth = doa[5] if len(doa) > 5 and doa[5] else ""
            conf = doa[6] if len(doa) > 6 and doa[6] else "-"
            doa_status = doa[13] if len(doa) > 13 else "-"
            doa_reason = doa[14] if len(doa) > 14 else "-"
            sources = _format_sources(multi)

            final_angle = smooth if smooth else raw
            arrow = "?"
            if final_angle and final_angle != "-":
                try:
                    arrow = _angle_to_arrow(float(final_angle))
                except ValueError:
                    arrow = "?"

            if args.show_deg and final_angle != "-" and args.deg_360:
                try:
                    final_angle = f"{_normalize_360(float(final_angle)):.6f}"
                except ValueError:
                    pass

            if args.show_deg:
                print(
                    f"{ts} | {label} | {score} | {arrow} | {final_angle} | {raw} | {sources} | {conf} | "
                    f"{rec_status}/{rec_reason} | {doa_status}/{doa_reason}",
                    flush=True,
                )
            else:
                print(
                    f"{ts} | {label} | {score} | {arrow} | {sources} | {conf} | "
                    f"{rec_status}/{rec_reason} | {doa_status}/{doa_reason}",
                    flush=True,
                )
            last_seen_ts = ts_int

        time.sleep(poll_sec)


if __name__ == "__main__":
    raise SystemExit(main())
