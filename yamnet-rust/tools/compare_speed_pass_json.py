#!/usr/bin/env python3
"""Summarize or compare speed_pass JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percent_regression(baseline: float, candidate: float) -> float:
    if baseline <= 0.0:
        return 0.0 if candidate <= 0.0 else float("inf")
    return (candidate - baseline) * 100.0 / baseline


def metric_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    path: tuple[str, ...],
) -> tuple[float, float, float]:
    baseline_value = float(resolve_path(baseline, path))
    candidate_value = float(resolve_path(candidate, path))
    return baseline_value, candidate_value, percent_regression(baseline_value, candidate_value)


def resolve_path(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = data
    for part in path:
        current = current[part]
    return current


def collect_summary_files(directory: Path) -> list[Path]:
    summary_files: list[Path] = []
    for path in sorted(directory.glob("*.json")):
        if not path.is_file() or path.name.endswith("_report.json"):
            continue
        try:
            payload = load_json(path)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("timings"), dict)
            and isinstance(payload["timings"].get("stage"), dict)
            and isinstance(payload["timings"].get("inference"), dict)
        ):
            summary_files.append(path)
    return summary_files


def compare_pair(
    name: str,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_regression_pct: float,
    min_regression_ms: float,
    max_deadline_miss_pct: float,
) -> dict[str, Any]:
    failures: list[str] = []

    for key in ("hop_sec", "batch_size", "model"):
        if baseline.get(key) != candidate.get(key):
            failures.append(
                f"{key} mismatch: baseline={baseline.get(key)!r} candidate={candidate.get(key)!r}"
            )

    metric_specs = (
        ("fft", ("timings", "fft")),
        ("inference", ("timings", "inference")),
        ("stage", ("timings", "stage")),
    )

    metrics: dict[str, Any] = {}
    for metric_name, path in metric_specs:
        baseline_stats = resolve_path(baseline, path)
        candidate_stats = resolve_path(candidate, path)
        baseline_mean = float(baseline_stats["mean_ms"])
        candidate_mean = float(candidate_stats["mean_ms"])
        baseline_p95, candidate_p95, regression_pct = metric_regression(
            baseline, candidate, path + ("p95_ms",)
        )
        regression_ms = candidate_p95 - baseline_p95
        metrics[metric_name] = {
            "baseline_mean_ms": baseline_mean,
            "baseline_p95_ms": baseline_p95,
            "candidate_mean_ms": candidate_mean,
            "candidate_p95_ms": candidate_p95,
            "regression_pct": regression_pct,
            "regression_ms": regression_ms,
        }
        if regression_pct > max_regression_pct and regression_ms > min_regression_ms:
            failures.append(
                f"{metric_name} p95 regression {regression_pct:.2f}% / {regression_ms:.3f} ms exceeds thresholds"
            )

    deadline_miss_pct = float(candidate.get("deadline_miss_pct", 0.0))
    metrics["deadline_miss_pct"] = deadline_miss_pct
    if deadline_miss_pct > max_deadline_miss_pct:
        failures.append(
            f"deadline_miss_pct {deadline_miss_pct:.2f}% exceeds {max_deadline_miss_pct:.2f}%"
        )

    return {
        "name": name,
        "ok": not failures,
        "failures": failures,
        "metrics": metrics,
    }


def build_directory_report(
    current_dir: Path,
    baseline_dir: Path | None,
    *,
    max_regression_pct: float,
    min_regression_ms: float,
    max_deadline_miss_pct: float,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    failures: list[str] = []

    for current_path in collect_summary_files(current_dir):
        current = load_json(current_path)
        if baseline_dir is None:
            entry = {
                "name": current_path.name,
                "ok": True,
                "failures": [],
                "metrics": {
                    "fft_p95_ms": current["timings"]["fft"]["p95_ms"],
                    "inference_p95_ms": current["timings"]["inference"]["p95_ms"],
                    "stage_p95_ms": current["timings"]["stage"]["p95_ms"],
                    "deadline_miss_pct": current.get("deadline_miss_pct", 0.0),
                },
            }
        else:
            baseline_path = baseline_dir / current_path.name
            if not baseline_path.exists():
                entry = {
                    "name": current_path.name,
                    "ok": False,
                    "failures": [f"missing baseline file: {baseline_path}"],
                    "metrics": {},
                }
            else:
                baseline = load_json(baseline_path)
                entry = compare_pair(
                    current_path.name,
                    baseline,
                    current,
                    max_regression_pct=max_regression_pct,
                    min_regression_ms=min_regression_ms,
                    max_deadline_miss_pct=max_deadline_miss_pct,
                )
        entries.append(entry)
        failures.extend(f"{entry['name']}: {msg}" for msg in entry["failures"])

    return {
        "ok": not failures,
        "baseline_dir": None if baseline_dir is None else str(baseline_dir),
        "current_dir": str(current_dir),
        "entries": entries,
        "failures": failures,
    }


def build_text_report(report: dict[str, Any]) -> str:
    lines = [
        f"speed_pass report ok={report['ok']}",
        f"current_dir={report.get('current_dir')}",
    ]
    if report.get("baseline_dir"):
        lines.append(f"baseline_dir={report['baseline_dir']}")
    for entry in report["entries"]:
        lines.append(f"[{entry['name']}] ok={entry['ok']}")
        metrics = entry.get("metrics", {})
        for metric_name in ("fft", "inference", "stage"):
            metric = metrics.get(metric_name)
            if isinstance(metric, dict):
                lines.append(
                    "  - "
                    f"{metric_name} p95 baseline={metric['baseline_p95_ms']:.3f}ms "
                    f"candidate={metric['candidate_p95_ms']:.3f}ms "
                    f"delta={metric['regression_ms']:+.3f}ms "
                    f"({metric['regression_pct']:+.2f}%)"
                )
        for metric_name in ("fft_p95_ms", "inference_p95_ms", "stage_p95_ms"):
            metric_value = metrics.get(metric_name)
            if isinstance(metric_value, (int, float)):
                lines.append(f"  - {metric_name}={float(metric_value):.3f}ms")
        if "deadline_miss_pct" in metrics:
            lines.append(
                f"  - deadline_miss_pct={float(metrics['deadline_miss_pct']):.2f}%"
            )
        for failure in entry["failures"]:
            lines.append(f"  - {failure}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize or compare speed_pass JSON artifacts.")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--current-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--report-text", type=Path)
    parser.add_argument("--max-regression-pct", type=float, default=10.0)
    parser.add_argument("--min-regression-ms", type=float, default=0.25)
    parser.add_argument("--max-deadline-miss-pct", type=float, default=0.0)
    parser.add_argument("--fail-on-regression", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.current_dir is not None:
        report = build_directory_report(
            args.current_dir,
            args.baseline_dir,
            max_regression_pct=args.max_regression_pct,
            min_regression_ms=args.min_regression_ms,
            max_deadline_miss_pct=args.max_deadline_miss_pct,
        )
    elif args.baseline is not None and args.candidate is not None:
        pair = compare_pair(
            args.candidate.name,
            load_json(args.baseline),
            load_json(args.candidate),
            max_regression_pct=args.max_regression_pct,
            min_regression_ms=args.min_regression_ms,
            max_deadline_miss_pct=args.max_deadline_miss_pct,
        )
        report = {
            "ok": pair["ok"],
            "baseline_dir": str(args.baseline.parent),
            "current_dir": str(args.candidate.parent),
            "entries": [pair],
            "failures": [f"{pair['name']}: {msg}" for msg in pair["failures"]],
        }
    else:
        raise SystemExit("pass either --current-dir [--baseline-dir] or --baseline/--candidate")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.report_text is not None:
        args.report_text.parent.mkdir(parents=True, exist_ok=True)
        args.report_text.write_text(build_text_report(report), encoding="utf-8")

    print("speed_pass regression gate OK" if report["ok"] else "speed_pass regression gate FAILED")
    for failure in report["failures"]:
        print(f"  - {failure}")

    if args.fail_on_regression and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
