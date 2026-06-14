#!/usr/bin/env python3
"""Offline DoA replay optimizer over known-angle capture manifests."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Config:
    name: str
    extra_args: list[str]


PROFILES: dict[str, list[Config]] = {
    "safe": [
        Config("baseline", []),
        Config("beam5", ["--doa-beam-scan", "on", "--doa-beam-scan-step-deg", "5"]),
        Config(
            "beam5_small_room",
            [
                "--doa-beam-scan",
                "on",
                "--doa-beam-scan-step-deg",
                "5",
                "--doa-room-profile",
                "small",
            ],
        ),
        Config(
            "beam5_small_room_band_vote",
            [
                "--doa-beam-scan",
                "on",
                "--doa-beam-scan-step-deg",
                "5",
                "--doa-room-profile",
                "small",
                "--doa-band-voting",
                "on",
            ],
        ),
    ],
    "wide": [
        Config("baseline", []),
        Config("beam7_5", ["--doa-beam-scan", "on", "--doa-beam-scan-step-deg", "7.5"]),
        Config("beam5", ["--doa-beam-scan", "on", "--doa-beam-scan-step-deg", "5"]),
        Config("beam3_5", ["--doa-beam-scan", "on", "--doa-beam-scan-step-deg", "3.5"]),
        Config(
            "beam5_small_room",
            [
                "--doa-beam-scan",
                "on",
                "--doa-beam-scan-step-deg",
                "5",
                "--doa-room-profile",
                "small",
            ],
        ),
        Config(
            "beam5_small_room_band_vote",
            [
                "--doa-beam-scan",
                "on",
                "--doa-beam-scan-step-deg",
                "5",
                "--doa-room-profile",
                "small",
                "--doa-band-voting",
                "on",
            ],
        ),
        Config(
            "beam5_small_room_min_conf",
            [
                "--doa-beam-scan",
                "on",
                "--doa-beam-scan-step-deg",
                "5",
                "--doa-room-profile",
                "small",
                "--doa-min-confidence",
                "0.00002",
            ],
        ),
    ],
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Run replay scoring over known-angle capture manifests for a small DoA arg grid."
        )
    )
    parser.add_argument("--captures", required=True, type=Path)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root,
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=repo_root / "artifacts" / "orangepi_doa_replay_optimize",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="safe",
    )
    parser.add_argument("--model", type=Path, default=repo_root / "yamnet_with_embeddings.onnx")
    parser.add_argument("--class-map", type=Path, default=repo_root / "yamnet_class_map.csv")
    parser.add_argument("--spatial-channel-map", default="")
    parser.add_argument("--known-angle", type=float, default=None)
    return parser.parse_args()


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def add_counts(target: dict[str, int], value: object) -> None:
    if not isinstance(value, dict):
        return
    for key, count in value.items():
        try:
            target[str(key)] = target.get(str(key), 0) + int(count)
        except Exception:
            continue


def dominant_count_key(counts: dict[str, int]) -> str:
    if not counts:
        return ""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def sum_int(rows: list[dict[str, object]], key: str) -> int | None:
    total = 0
    seen = False
    for row in rows:
        value = row.get(key)
        try:
            total += int(value)
            seen = True
        except Exception:
            continue
    return total if seen else None


def score_config(summary_json: Path) -> dict[str, object]:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    captures = data.get("captures", [])
    ok_rows = [row for row in captures if row.get("status") == "ok"]
    mae = [float(row["mean_abs_error_deg"]) for row in ok_rows if row.get("mean_abs_error_deg") is not None]
    speech_mae = [
        float(row["speech_weighted_mean_abs_error_deg"])
        for row in ok_rows
        if row.get("speech_weighted_mean_abs_error_deg") is not None
    ]
    lag = [float(row["raw_output_lag_p90_deg"]) for row in ok_rows if row.get("raw_output_lag_p90_deg") is not None]
    held = [float(row["held_streak_p95_frames"]) for row in ok_rows if row.get("held_streak_p95_frames") is not None]
    reason_counts: dict[str, int] = {}
    for row in ok_rows:
        add_counts(reason_counts, row.get("doa_reason_counts"))
    return {
        "runs_total": len(captures),
        "runs_ok": len(ok_rows),
        "mean_abs_error_deg": mean(mae),
        "speech_weighted_mean_abs_error_deg": mean(speech_mae),
        "raw_output_lag_p90_deg": mean(lag),
        "held_streak_p95_frames": mean(held),
        "accepted_frames": sum_int(ok_rows, "accepted_frames"),
        "held_frames": sum_int(ok_rows, "held_frames"),
        "stale_frames": sum_int(ok_rows, "stale_frames"),
        "suppressed_frames": sum_int(ok_rows, "suppressed_frames"),
        "dominant_doa_reason": dominant_count_key(reason_counts),
        "doa_reason_counts": reason_counts,
    }


def objective(row: dict[str, object]) -> float:
    mae = row.get("mean_abs_error_deg")
    speech = row.get("speech_weighted_mean_abs_error_deg")
    lag = row.get("raw_output_lag_p90_deg")
    held = row.get("held_streak_p95_frames")
    ok = row.get("runs_ok")
    total = row.get("runs_total")
    if not isinstance(ok, int) or not isinstance(total, int) or ok == 0:
        return math.inf
    fail_ratio = 1.0 - (ok / max(total, 1))
    return (
        (float(mae) if mae is not None else 180.0)
        + 0.5 * (float(speech) if speech is not None else 180.0)
        + 0.25 * (float(lag) if lag is not None else 180.0)
        + 0.25 * (float(held) if held is not None else 180.0)
        + 100.0 * fail_ratio
    )


def main() -> int:
    args = parse_args()
    if not args.captures.is_dir():
        print(f"captures directory not found: {args.captures}", file=sys.stderr)
        return 2
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    score_script = args.repo_root / "yamnet-rust" / "tools" / "score_capture_dir.sh"
    configs = PROFILES[args.profile]
    results: list[dict[str, object]] = []
    first = True
    for cfg in configs:
        cfg_out = out_dir / cfg.name
        cmd = [
            "bash",
            str(score_script),
            "--captures",
            str(args.captures),
            "--out-dir",
            str(cfg_out),
            "--model",
            str(args.model),
            "--class-map",
            str(args.class_map),
            "--orangepi-defaults",
        ]
        if args.spatial_channel_map.strip():
            cmd += ["--spatial-channel-map", args.spatial_channel_map.strip()]
        if args.known_angle is not None:
            cmd += ["--known-angle", f"{args.known_angle:g}"]
        if not first:
            cmd += ["--skip-build"]
        for token in cfg.extra_args:
            cmd += ["--extra-args", token]
        first = False
        completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        summary_json = cfg_out / "summary.json"
        metrics = {}
        if summary_json.exists():
            metrics = score_config(summary_json)
        row: dict[str, object] = {
            "config": cfg.name,
            "extra_args": cfg.extra_args,
            "exit_code": completed.returncode,
            "summary_json": str(summary_json),
            "stdout_tail": completed.stdout[-1500:],
            "stderr_tail": completed.stderr[-1500:],
            **metrics,
        }
        row["objective"] = objective(row) if metrics else math.inf
        results.append(row)
        print(
            f"[{cfg.name}] exit={completed.returncode} objective={row['objective']:.3f}",
            flush=True,
        )

    ranked = sorted(results, key=lambda row: float(row.get("objective", math.inf)))
    best = ranked[0] if ranked else None
    leaderboard_json = out_dir / "leaderboard.json"
    leaderboard_json.write_text(
        json.dumps({"profile": args.profile, "captures": str(args.captures), "ranked": ranked}, indent=2) + "\n",
        encoding="utf-8",
    )
    report_md = out_dir / "leaderboard.md"
    lines = [
        f"# DoA Replay Optimizer ({args.profile})",
        "",
        f"- Captures: `{args.captures}`",
        f"- Output: `{out_dir}`",
        "",
        "| rank | config | objective | mean_abs_error_deg | speech_weighted_mean_abs_error_deg | lag_p90 | held_p95 | accepted/held/stale/suppressed | dominant_reason | ok/total |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for i, row in enumerate(ranked, start=1):
        lines.append(
            "| {} | {} | {:.3f} | {} | {} | {} | {} | {}/{}/{}/{} | {} | {}/{} |".format(
                i,
                row.get("config", ""),
                float(row.get("objective", math.inf)),
                f"{row.get('mean_abs_error_deg'):.3f}" if isinstance(row.get("mean_abs_error_deg"), float) else "-",
                f"{row.get('speech_weighted_mean_abs_error_deg'):.3f}"
                if isinstance(row.get("speech_weighted_mean_abs_error_deg"), float)
                else "-",
                f"{row.get('raw_output_lag_p90_deg'):.3f}"
                if isinstance(row.get("raw_output_lag_p90_deg"), float)
                else "-",
                f"{row.get('held_streak_p95_frames'):.3f}"
                if isinstance(row.get("held_streak_p95_frames"), float)
                else "-",
                row.get("accepted_frames", "-"),
                row.get("held_frames", "-"),
                row.get("stale_frames", "-"),
                row.get("suppressed_frames", "-"),
                row.get("dominant_doa_reason", ""),
                row.get("runs_ok", "-"),
                row.get("runs_total", "-"),
            )
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if best is not None:
        print(f"Best config: {best.get('config')}")
        print(f"Best args: {' '.join(best.get('extra_args', []))}")
    print(f"Leaderboard JSON: {leaderboard_json}")
    print(f"Leaderboard Markdown: {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
