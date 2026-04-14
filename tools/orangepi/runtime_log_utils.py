#!/usr/bin/env python3
"""Shared helpers for Orange Pi runtime log parsing and formatting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [row for row in reader if row.get("timestamp_ms", "").strip()]
    except FileNotFoundError:
        return []
    return rows


def read_recent_csv_rows(path: Path, max_rows: int) -> list[dict[str, str]]:
    rows = read_csv_rows(path)
    if len(rows) > max_rows:
        rows = rows[-max_rows:]
    return rows


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            lines = [line.rstrip("\n") for line in fh if line.strip()]
    except FileNotFoundError:
        return []

    rows: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("timestamp_ms") not in (None, ""):
            rows.append(row)
    return rows


def read_recent_jsonl_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows = read_jsonl_rows(path)
    if len(rows) > max_rows:
        rows = rows[-max_rows:]
    return rows


def rows_by_ts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        ts = row.get("timestamp_ms")
        if ts in (None, ""):
            continue
        out[str(ts)] = row
    return out


def ts_to_int(value: str | int | None) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1


def normalize_360(value: float) -> float:
    return value % 360.0


def angle_to_arrow(angle_deg: float) -> str:
    arrows = ["↓", "↗", "→", "↘", "↑", "↙", "←", "↖"]
    idx = int(((normalize_360(angle_deg) + 22.5) % 360.0) // 45.0)
    return arrows[idx]


def candidate_sort_key(candidate: dict[str, Any], order: int) -> tuple[int, int]:
    rank = candidate.get("rank")
    try:
        rank_key = int(rank)
    except (TypeError, ValueError):
        rank_key = 999
    return rank_key, order


def format_candidate(candidate: dict[str, Any]) -> str | None:
    label = candidate.get("label") or candidate.get("name") or candidate.get("source_type")
    if not label:
        return None

    arrow = candidate.get("arrow")
    if not arrow:
        angle = candidate.get("angle_deg")
        try:
            arrow = angle_to_arrow(float(angle))
        except (TypeError, ValueError):
            arrow = "?"
    return f"{arrow} {label}"


def candidate_texts(entry: dict[str, Any] | None) -> list[str]:
    if not entry:
        return []

    candidates: list[dict[str, Any]] = []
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

    unique: list[str] = []
    seen: set[str] = set()
    for order, candidate in sorted(
        enumerate(candidates),
        key=lambda item: candidate_sort_key(item[1], item[0]),
    ):
        text = format_candidate(candidate)
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def format_sources(entry: dict[str, Any] | None) -> str:
    texts = candidate_texts(entry)
    return " | ".join(texts) if texts else "-"


def merge_runtime_rows(
    recognition_rows: list[dict[str, str]],
    doa_rows: list[dict[str, str]],
    multi_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rec_by_ts = rows_by_ts(recognition_rows)
    doa_by_ts = rows_by_ts(doa_rows)
    multi_by_ts = rows_by_ts(multi_rows)
    merged: list[dict[str, Any]] = []

    common = sorted((ts for ts in rec_by_ts if ts in doa_by_ts), key=ts_to_int)
    for ts in common:
        merged.append(
            {
                "timestamp_ms": ts,
                "recognition": rec_by_ts[ts],
                "doa": doa_by_ts[ts],
                "multi_source": multi_by_ts.get(ts),
            }
        )
    return merged
