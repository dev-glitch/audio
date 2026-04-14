#!/usr/bin/env python3
"""Live merged view of recognition + DoA + multi-source logs."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from runtime_log_utils import (
    angle_to_arrow,
    format_sources,
    merge_runtime_rows,
    normalize_360,
    read_recent_csv_rows,
    read_recent_jsonl_rows,
    rows_by_ts,
    ts_to_int,
)

_format_sources = format_sources


def _max_ts(rows: list[dict[str, str]]) -> int:
    max_seen = -1
    for row in rows:
        ts = ts_to_int(row.get("timestamp_ms"))
        if ts > max_seen:
            max_seen = ts
    return max_seen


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
        rec_rows = read_recent_csv_rows(rec_path, window_rows)
        doa_rows = read_recent_csv_rows(doa_path, window_rows)
        if rec_rows and doa_rows:
            rec_by_ts = rows_by_ts(rec_rows)
            doa_by_ts = rows_by_ts(doa_rows)
            common = [ts for ts in rec_by_ts if ts in doa_by_ts]
            if common:
                parsed_common = [ts_to_int(ts) for ts in common if ts_to_int(ts) >= 0]
                if parsed_common:
                    last_seen_ts = max(parsed_common)
                else:
                    last_seen_ts = min(_max_ts(rec_rows), _max_ts(doa_rows))
            else:
                # No exact overlap yet; anchor to the older file tail so only new overlap prints.
                last_seen_ts = min(_max_ts(rec_rows), _max_ts(doa_rows))

    while True:
        rec_rows = read_recent_csv_rows(rec_path, window_rows)
        doa_rows = read_recent_csv_rows(doa_path, window_rows)
        if not rec_rows or not doa_rows:
            time.sleep(poll_sec)
            continue

        merged = merge_runtime_rows(
            rec_rows,
            doa_rows,
            read_recent_jsonl_rows(multi_path, window_rows),
        )
        if not merged:
            time.sleep(poll_sec)
            continue

        for frame in merged:
            ts = str(frame["timestamp_ms"])
            ts_int = ts_to_int(ts)
            if ts_int <= last_seen_ts:
                continue

            rec = frame["recognition"]
            doa = frame["doa"]
            multi = frame["multi_source"]

            label = rec.get("top1_label") or "(none)"
            if args.speech_only and label != "Speech":
                last_seen_ts = ts_int
                continue

            score = rec.get("top1_score") or "-"
            rec_status = rec.get("status") or "-"
            rec_reason = rec.get("reason") or "-"
            raw = doa.get("raw_doa_deg") or "-"
            smooth = doa.get("smoothed_doa_deg") or ""
            conf = doa.get("confidence") or "-"
            doa_status = doa.get("status") or "-"
            doa_reason = doa.get("reason") or "-"
            sources = format_sources(multi)

            final_angle = smooth if smooth else raw
            arrow = "?"
            if final_angle and final_angle != "-":
                try:
                    arrow = angle_to_arrow(float(final_angle))
                except ValueError:
                    arrow = "?"

            if args.show_deg and final_angle != "-" and args.deg_360:
                try:
                    final_angle = f"{normalize_360(float(final_angle)):.6f}"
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
