#!/usr/bin/env python3
"""Summarize recognition + DoA + multi-source runtime logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from runtime_log_utils import candidate_texts, merge_runtime_rows, read_csv_rows, read_jsonl_rows


DEFAULT_RECOGNITION = "/tmp/yamnet-orangepi-recognition.csv"
DEFAULT_DOA = "/tmp/yamnet-orangepi-doa.csv"
DEFAULT_MULTI = "/tmp/yamnet-orangepi-multi-source.jsonl"


def _counter_to_sorted_dict(counter: Counter[str | int]) -> dict[str, int]:
    def key_fn(item: tuple[str | int, int]) -> tuple[int, str]:
        key = item[0]
        try:
            return 0, f"{int(key):09d}"
        except (TypeError, ValueError):
            return 1, str(key)

    return {str(key): value for key, value in sorted(counter.items(), key=key_fn)}


def summarize_run(
    *,
    name: str,
    recognition_csv: Path,
    doa_csv: Path,
    multi_source_jsonl: Path,
) -> dict[str, Any]:
    recognition_rows = read_csv_rows(recognition_csv)
    doa_rows = read_csv_rows(doa_csv)
    multi_rows = read_jsonl_rows(multi_source_jsonl)
    merged = merge_runtime_rows(recognition_rows, doa_rows, multi_rows)

    rec_timestamps = {row["timestamp_ms"] for row in recognition_rows}
    doa_timestamps = {row["timestamp_ms"] for row in doa_rows}
    multi_timestamps = {str(row["timestamp_ms"]) for row in multi_rows if row.get("timestamp_ms") not in (None, "")}

    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    source_count_distribution: Counter[int] = Counter()
    source_type_distribution: Counter[str] = Counter()
    blank_source_frames = 0
    multi_source_frames = 0
    candidate_churn_events = 0
    silence_custom_head_activations = 0
    custom_head_frames = 0
    last_signature: tuple[str, ...] | None = None

    for frame in merged:
        rec = frame["recognition"]
        doa = frame["doa"]
        multi = frame["multi_source"]

        doa_status = (doa.get("status") or "missing").strip() or "missing"
        doa_reason = (doa.get("reason") or "missing").strip() or "missing"
        status_counts[doa_status] += 1
        reason_counts[doa_reason] += 1

        signature = tuple(candidate_texts(multi))
        source_count_distribution[len(signature)] += 1
        if len(signature) == 0:
            blank_source_frames += 1
        if len(signature) >= 2:
            multi_source_frames += 1
        if last_signature is not None and signature != last_signature:
            candidate_churn_events += 1
        last_signature = signature

        if isinstance(multi, dict):
            for candidate in multi.get("candidates", []):
                if not isinstance(candidate, dict):
                    continue
                source_type = (candidate.get("source_type") or "unknown").strip() or "unknown"
                source_type_distribution[source_type] += 1

        custom_heads = (rec.get("custom_heads") or "").strip()
        if custom_heads:
            custom_head_frames += 1

        if (rec.get("top1_label") or "") == "Silence" and (
            (rec.get("reason") or "") == "custom_head_latched" or bool(custom_heads)
        ):
            silence_custom_head_activations += 1

    merged_frames = len(merged)
    status_ratios = {
        key: (value / merged_frames if merged_frames else 0.0)
        for key, value in _counter_to_sorted_dict(status_counts).items()
    }

    return {
        "name": name,
        "paths": {
            "recognition_csv": str(recognition_csv),
            "doa_csv": str(doa_csv),
            "multi_source_jsonl": str(multi_source_jsonl),
        },
        "files_present": {
            "recognition_csv": recognition_csv.exists(),
            "doa_csv": doa_csv.exists(),
            "multi_source_jsonl": multi_source_jsonl.exists(),
        },
        "row_counts": {
            "recognition": len(recognition_rows),
            "doa": len(doa_rows),
            "multi_source": len(multi_rows),
            "merged": merged_frames,
        },
        "timestamp_overlap": {
            "recognition_only": len(rec_timestamps - doa_timestamps),
            "doa_only": len(doa_timestamps - rec_timestamps),
            "multi_only": len(multi_timestamps - rec_timestamps.intersection(doa_timestamps)),
        },
        "doa": {
            "status_counts": _counter_to_sorted_dict(status_counts),
            "status_ratios": status_ratios,
            "reason_counts": _counter_to_sorted_dict(reason_counts),
        },
        "sources": {
            "count_distribution": _counter_to_sorted_dict(source_count_distribution),
            "max_observed_sources": max(source_count_distribution.keys(), default=0),
            "blank_source_frames": blank_source_frames,
            "blank_source_rate": (blank_source_frames / merged_frames if merged_frames else 0.0),
            "multi_source_frames": multi_source_frames,
            "multi_source_rate": (multi_source_frames / merged_frames if merged_frames else 0.0),
            "candidate_churn_events": candidate_churn_events,
            "candidate_churn_rate": (
                candidate_churn_events / (merged_frames - 1) if merged_frames > 1 else 0.0
            ),
            "source_type_distribution": _counter_to_sorted_dict(source_type_distribution),
        },
        "custom_heads": {
            "frames_with_custom_heads": custom_head_frames,
            "silence_dominant_activations": silence_custom_head_activations,
        },
    }


def collect_run_summaries(
    *,
    run_dir: Path | None,
    scores_dir: Path | None,
    recognition_csv: Path,
    doa_csv: Path,
    multi_source_jsonl: Path,
) -> list[dict[str, Any]]:
    if scores_dir is not None:
        summaries: list[dict[str, Any]] = []
        for child in sorted(path for path in scores_dir.iterdir() if path.is_dir()):
            rec = child / "recognition.csv"
            doa = child / "doa.csv"
            multi = child / "multi_source.jsonl"
            if not rec.exists() and not doa.exists() and not multi.exists():
                continue
            summaries.append(
                summarize_run(
                    name=child.name,
                    recognition_csv=rec,
                    doa_csv=doa,
                    multi_source_jsonl=multi,
                )
            )
        return summaries

    if run_dir is not None:
        recognition_csv = run_dir / "recognition.csv"
        doa_csv = run_dir / "doa.csv"
        multi_source_jsonl = run_dir / "multi_source.jsonl"
        return [
            summarize_run(
                name=run_dir.name,
                recognition_csv=recognition_csv,
                doa_csv=doa_csv,
                multi_source_jsonl=multi_source_jsonl,
            )
        ]

    return [
        summarize_run(
            name="runtime_logs",
            recognition_csv=recognition_csv,
            doa_csv=doa_csv,
            multi_source_jsonl=multi_source_jsonl,
        )
    ]


def evaluate_failures(
    summaries: list[dict[str, Any]],
    *,
    require_multi_source_log: bool,
    max_observed_sources: int | None,
    max_silence_custom_head_activations: int | None,
) -> list[str]:
    failures: list[str] = []
    for summary in summaries:
        name = summary["name"]
        files_present = summary["files_present"]
        if not files_present["recognition_csv"]:
            failures.append(f"{name}: missing recognition CSV")
        if not files_present["doa_csv"]:
            failures.append(f"{name}: missing DoA CSV")
        if require_multi_source_log and not files_present["multi_source_jsonl"]:
            failures.append(f"{name}: missing multi-source JSONL")
        if max_observed_sources is not None:
            observed = int(summary["sources"]["max_observed_sources"])
            if observed > max_observed_sources:
                failures.append(
                    f"{name}: observed {observed} retained sources, exceeds limit {max_observed_sources}"
                )
        if max_silence_custom_head_activations is not None:
            activations = int(summary["custom_heads"]["silence_dominant_activations"])
            if activations > max_silence_custom_head_activations:
                failures.append(
                    f"{name}: silence-dominant custom-head activations {activations} exceed "
                    f"limit {max_silence_custom_head_activations}"
                )
    return failures


def build_report(
    summaries: list[dict[str, Any]],
    *,
    require_multi_source_log: bool,
    max_observed_sources: int | None,
    max_silence_custom_head_activations: int | None,
) -> dict[str, Any]:
    failures = evaluate_failures(
        summaries,
        require_multi_source_log=require_multi_source_log,
        max_observed_sources=max_observed_sources,
        max_silence_custom_head_activations=max_silence_custom_head_activations,
    )
    totals = {
        "runs": len(summaries),
        "merged_frames": sum(item["row_counts"]["merged"] for item in summaries),
        "blank_source_frames": sum(item["sources"]["blank_source_frames"] for item in summaries),
        "multi_source_frames": sum(item["sources"]["multi_source_frames"] for item in summaries),
        "silence_dominant_custom_head_activations": sum(
            item["custom_heads"]["silence_dominant_activations"] for item in summaries
        ),
    }
    return {
        "ok": not failures,
        "thresholds": {
            "require_multi_source_log": require_multi_source_log,
            "max_observed_sources": max_observed_sources,
            "max_silence_custom_head_activations": max_silence_custom_head_activations,
        },
        "totals": totals,
        "runs": summaries,
        "failures": failures,
    }


def build_text_report(report: dict[str, Any]) -> str:
    lines = [
        f"runtime_log_report ok={report['ok']}",
        f"runs={report['totals']['runs']}",
        f"merged_frames={report['totals']['merged_frames']}",
        f"blank_source_frames={report['totals']['blank_source_frames']}",
        f"multi_source_frames={report['totals']['multi_source_frames']}",
        "thresholds="
        + json.dumps(report["thresholds"], sort_keys=True, separators=(",", ":")),
    ]
    for run in report["runs"]:
        lines.append(f"[{run['name']}]")
        lines.append(
            "  rows "
            f"recognition={run['row_counts']['recognition']} "
            f"doa={run['row_counts']['doa']} "
            f"multi={run['row_counts']['multi_source']} "
            f"merged={run['row_counts']['merged']}"
        )
        lines.append(
            "  doa "
            f"status={json.dumps(run['doa']['status_counts'], sort_keys=True)} "
            f"reason={json.dumps(run['doa']['reason_counts'], sort_keys=True)}"
        )
        lines.append(
            "  sources "
            f"dist={json.dumps(run['sources']['count_distribution'], sort_keys=True)} "
            f"max={run['sources']['max_observed_sources']} "
            f"blank_rate={run['sources']['blank_source_rate']:.3f} "
            f"multi_rate={run['sources']['multi_source_rate']:.3f} "
            f"churn_rate={run['sources']['candidate_churn_rate']:.3f}"
        )
        lines.append(
            "  custom_heads "
            f"frames={run['custom_heads']['frames_with_custom_heads']} "
            f"silence_dominant={run['custom_heads']['silence_dominant_activations']}"
        )
    for failure in report["failures"]:
        lines.append(f"FAIL: {failure}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--scores-dir", type=Path)
    parser.add_argument("--recognition-csv", type=Path, default=Path(DEFAULT_RECOGNITION))
    parser.add_argument("--doa-csv", type=Path, default=Path(DEFAULT_DOA))
    parser.add_argument("--multi-source-jsonl", type=Path, default=Path(DEFAULT_MULTI))
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--report-text", type=Path)
    parser.add_argument("--require-multi-source-log", action="store_true")
    parser.add_argument("--max-observed-sources", type=int)
    parser.add_argument("--max-silence-custom-head-activations", type=int)
    parser.add_argument("--fail-on-thresholds", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.run_dir is not None and args.scores_dir is not None:
        raise SystemExit("pass either --run-dir or --scores-dir, not both")

    summaries = collect_run_summaries(
        run_dir=args.run_dir,
        scores_dir=args.scores_dir,
        recognition_csv=args.recognition_csv,
        doa_csv=args.doa_csv,
        multi_source_jsonl=args.multi_source_jsonl,
    )
    if not summaries:
        raise SystemExit("no runtime log sets found")

    report = build_report(
        summaries,
        require_multi_source_log=args.require_multi_source_log,
        max_observed_sources=args.max_observed_sources,
        max_silence_custom_head_activations=args.max_silence_custom_head_activations,
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.report_text is not None:
        args.report_text.parent.mkdir(parents=True, exist_ok=True)
        args.report_text.write_text(build_text_report(report), encoding="utf-8")

    print("runtime log report OK" if report["ok"] else "runtime log report FAILED")
    for failure in report["failures"]:
        print(f"  - {failure}")
    if args.fail_on_thresholds and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
