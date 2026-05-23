#!/usr/bin/env python3
"""Closed-loop Orange Pi DoA tuner for fixed known source angles.

Runs bounded UMA16 runtime trials, scores multi-source candidates against known
angles, then tries the next runtime parameter set. This intentionally changes
only environment/CLI parameters for each trial; it does not edit service files
or require sudo.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DEFAULT_TARGETS = "90,180"
DEFAULT_TRIAL_SEC = 55.0
DEFAULT_TOLERANCE_DEG = 10.0
DEFAULT_HIT_RATE = 0.95
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IDENTITY_CHANNEL_MAP = ",".join(str(index) for index in range(16))


@dataclass(frozen=True)
class TrialConfig:
    name: str
    beam_step_deg: float
    smooth_alpha: float
    hold_frames: int
    min_confidence: float
    min_valid_pairs: int | None
    max_sources: int
    num_beams: int
    spatial_channel_map: str
    doa_offset_deg: float
    gcc_min_hz: float | None
    gcc_max_hz: float | None
    room_profile: str | None
    lag_mode: str | None
    band_voting: str | None

    def env(self, log_prefix: Path) -> dict[str, str]:
        extra_args = [
            "--doa-beam-scan",
            "on",
            "--doa-beam-scan-step-deg",
            f"{self.beam_step_deg:g}",
            f"--doa-offset-deg={self.doa_offset_deg:g}",
        ]
        if self.gcc_min_hz is not None:
            extra_args.extend(["--doa-gcc-min-hz", f"{self.gcc_min_hz:g}"])
        if self.gcc_max_hz is not None:
            extra_args.extend(["--doa-gcc-max-hz", f"{self.gcc_max_hz:g}"])
        if self.room_profile is not None:
            extra_args.extend(["--doa-room-profile", self.room_profile])
        if self.lag_mode is not None:
            extra_args.extend(["--doa-lag-mode", self.lag_mode])
        if self.band_voting is not None:
            extra_args.extend(["--doa-band-voting", self.band_voting])
        env = {
            "YAMNET_DOA_LOG_FILE": str(log_prefix.with_suffix(".doa.csv")),
            "YAMNET_MULTI_SOURCE_LOG_FILE": str(log_prefix.with_suffix(".multi.jsonl")),
            "YAMNET_RECOGNITION_LOG_FILE": str(log_prefix.with_suffix(".recognition.csv")),
            "YAMNET_EXTRA_ARGS": " ".join(extra_args),
            "YAMNET_DOA_SMOOTH_ALPHA": f"{self.smooth_alpha:g}",
            "YAMNET_DOA_HOLD_FRAMES": str(self.hold_frames),
            "YAMNET_DOA_MIN_CONFIDENCE": f"{self.min_confidence:g}",
            "YAMNET_DOA_MIN_VALID_PAIRS": ""
            if self.min_valid_pairs is None
            else str(self.min_valid_pairs),
            "YAMNET_MAX_SOURCES": str(self.max_sources),
            "YAMNET_NUM_BEAMS": str(self.num_beams),
            "YAMNET_SPATIAL_CHANNEL_MAP": self.spatial_channel_map,
            "YAMNET_TUNED_ENV_FILE": "off",
        }
        return env


@dataclass
class TrialScore:
    rows: int
    both_hit_rate: float
    target_hit_rates: list[float]
    target_median_errors: list[float]
    target_p90_errors: list[float]
    primary_target_hit_rate: float
    primary_confidence_mean: float | None
    primary_beam_score_mean: float | None
    matched_confidence_mean: float | None
    matched_beam_score_mean: float | None
    score: float


@dataclass
class AggregateScore:
    trials: int
    mean_both_hit_rate: float
    min_both_hit_rate: float
    collapse_count: int
    mean_primary_target_hit_rate: float
    mean_score: float
    min_score: float
    min_target_hit_rates: list[float]
    max_target_p90_errors: list[float]
    mean_primary_confidence: float | None
    mean_primary_beam_score: float | None
    mean_matched_confidence: float | None
    mean_matched_beam_score: float | None
    confidence: str
    stable: bool


@dataclass(frozen=True)
class CandidateObservation:
    angle_deg: float
    confidence: float | None
    beam_score: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated Orange Pi UMA16 DoA trials against known source angles "
            "and search runtime tuning parameters."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--targets", default=DEFAULT_TARGETS)
    parser.add_argument("--tolerance-deg", type=float, default=DEFAULT_TOLERANCE_DEG)
    parser.add_argument("--target-hit-rate", type=float, default=DEFAULT_HIT_RATE)
    parser.add_argument("--trial-sec", type=float, default=DEFAULT_TRIAL_SEC)
    parser.add_argument("--warmup-rows", type=int, default=30)
    parser.add_argument(
        "--max-sweeps",
        type=int,
        default=0,
        help="Number of full config sweeps to run. 0 means repeat forever.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=0,
        help="Maximum number of individual trials to run. 0 means no trial limit.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path("/tmp/yamnet-doa-tune"),
        help="Directory for per-trial stdout/stderr and runtime logs.",
    )
    parser.add_argument(
        "--summary-jsonl",
        type=Path,
        default=Path("/tmp/yamnet-doa-tune-summary.jsonl"),
    )
    parser.add_argument(
        "--best-env-file",
        type=Path,
        default=None,
        help=(
            "Path to write the best repo-local env file. Defaults to "
            "<repo-root>/tools/orangepi/doa_tuned_best.env."
        ),
    )
    parser.add_argument(
        "--promotion-report",
        type=Path,
        default=None,
        help=(
            "Path to write a promotion report. Defaults to "
            "<repo-root>/tools/orangepi/doa_tuned_best_report.md."
        ),
    )
    parser.add_argument(
        "--min-promotion-trials",
        type=int,
        default=3,
        help="Require this many successful repeats before marking a config stable.",
    )
    parser.add_argument(
        "--repeat-each-config",
        type=int,
        default=3,
        help="Run each config this many times before moving on.",
    )
    parser.add_argument(
        "--min-stable-hit-rate",
        type=float,
        default=0.90,
        help="Minimum worst-run both-source hit rate for stable promotion.",
    )
    parser.add_argument(
        "--profile-set",
        choices=["safe", "bedroom", "focused", "wide"],
        default="bedroom",
        help="Search breadth. focused uses current live evidence; wide is exhaustive/slow.",
    )
    parser.add_argument(
        "--early-prune-zero-rows",
        type=int,
        default=1,
        help="Abandon a config after this many zero-row repeats. 0 disables.",
    )
    parser.add_argument(
        "--early-prune-both-below",
        type=float,
        default=0.20,
        help="After two repeats, abandon configs whose best both-hit rate is below this. 0 disables.",
    )
    parser.add_argument(
        "--collapse-both-below",
        type=float,
        default=0.35,
        help="Count a repeat as a collapse when both-source hit rate is below this.",
    )
    parser.add_argument(
        "--collapse-p90-above",
        type=float,
        default=60.0,
        help="Count a repeat as a collapse when any target p90 error exceeds this many degrees.",
    )
    parser.add_argument(
        "--beam-steps",
        default=None,
        help="Comma-separated beam scan step grid. Defaults depend on --profile-set.",
    )
    parser.add_argument(
        "--offsets",
        default=None,
        help="Comma-separated DoA offset grid. Defaults depend on --profile-set.",
    )
    parser.add_argument(
        "--room-profiles",
        default=None,
        help=(
            "Comma-separated room profile grid. Use none/off/null for no room profile. "
            "Defaults depend on --profile-set."
        ),
    )
    parser.add_argument(
        "--smooth-alphas",
        default=None,
        help="Comma-separated YAMNET_DOA_SMOOTH_ALPHA grid override.",
    )
    parser.add_argument(
        "--hold-frames",
        default=None,
        help="Comma-separated YAMNET_DOA_HOLD_FRAMES grid override.",
    )
    parser.add_argument(
        "--min-confidences",
        default=None,
        help="Comma-separated YAMNET_DOA_MIN_CONFIDENCE grid override.",
    )
    parser.add_argument(
        "--min-valid-pairs",
        default=None,
        help=(
            "Comma-separated YAMNET_DOA_MIN_VALID_PAIRS grid override. "
            "Use low values only for low_pairs/beam-scan diagnostics."
        ),
    )
    parser.add_argument(
        "--channel-maps",
        default=None,
        help=(
            "Semicolon-separated spatial channel-map grid. Defaults keep UMA16 mirrored "
            "identity first."
        ),
    )
    parser.add_argument(
        "--repeat-trials",
        type=int,
        default=None,
        help=(
            "Trials to run per config during each sweep. Defaults to --min-promotion-trials "
            "so promotion is never based on one lucky trial."
        ),
    )
    parser.add_argument(
        "--promotion-json",
        type=Path,
        default=None,
        help=(
            "Path to write the best promotion JSON. Defaults to "
            "<repo-root>/tools/orangepi/doa_tuned_best_promotion.json."
        ),
    )
    parser.add_argument(
        "--keep-service-running",
        action="store_true",
        help=(
            "Do not kill an existing yamnet-rust before each trial. Not recommended "
            "when the systemd service is active."
        ),
    )
    parser.add_argument(
        "--systemd-service-env-file",
        type=Path,
        default=None,
        help=(
            "Run trials through an already-enabled systemd service by writing this "
            "repo-local tuned env file, killing the user-owned yamnet-rust process, "
            "and letting systemd restart it. Use when sudo is unavailable."
        ),
    )
    parser.add_argument(
        "--service-restart-grace-sec",
        type=float,
        default=4.0,
        help="Seconds to wait after killing yamnet-rust in --systemd-service-env-file mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned configs without running the runtime.",
    )
    return parser.parse_args()


def parse_targets(value: str) -> list[float]:
    targets = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        target = float(part)
        if not math.isfinite(target):
            raise ValueError(f"target is not finite: {part}")
        targets.append(normalize_angle_deg(target))
    if not targets:
        raise ValueError("at least one target angle is required")
    return targets


def normalize_angle_deg(angle: float) -> float:
    normalized = math.fmod(angle, 360.0)
    if normalized < 0.0:
        normalized += 360.0
    return normalized


def angle_distance_deg(a: float, b: float) -> float:
    delta = abs(normalize_angle_deg(a) - normalize_angle_deg(b))
    return min(delta, 360.0 - delta)


def p90(values: list[float]) -> float:
    if not values:
        return 180.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(math.ceil(0.90 * len(ordered))) - 1)
    return ordered[index]


def parse_float_grid(value: str, field_name: str) -> list[float]:
    parsed = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        number = float(part)
        if not math.isfinite(number):
            raise ValueError(f"{field_name} contains non-finite value: {part}")
        parsed.append(number)
    if not parsed:
        raise ValueError(f"{field_name} must contain at least one value")
    return parsed


def parse_int_grid(value: str, field_name: str) -> list[int]:
    parsed = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        number = int(part)
        if number < 0:
            raise ValueError(f"{field_name} contains negative value: {part}")
        parsed.append(number)
    if not parsed:
        raise ValueError(f"{field_name} must contain at least one value")
    return parsed


def parse_channel_maps(value: str | None, default_maps: list[str]) -> list[str]:
    if value is None:
        maps = list(default_maps)
    else:
        maps = [part.strip() for part in value.split(";") if part.strip()]
        if not maps:
            raise ValueError("--channel-maps must contain at least one map")
    if maps[0] != DEFAULT_IDENTITY_CHANNEL_MAP:
        maps.insert(0, DEFAULT_IDENTITY_CHANNEL_MAP)
    return list(dict.fromkeys(maps))


def parse_room_profiles(value: str | None, default_profiles: list[str | None]) -> list[str | None]:
    if value is None:
        return list(default_profiles)
    profiles: list[str | None] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        if token.lower() in {"none", "off", "null"}:
            profiles.append(None)
        else:
            profiles.append(token)
    if not profiles:
        raise ValueError("--room-profiles must contain at least one profile")
    deduped: list[str | None] = []
    for profile in profiles:
        if profile not in deduped:
            deduped.append(profile)
    return deduped


def candidate_configs(args: argparse.Namespace) -> list[TrialConfig]:
    identity_map = DEFAULT_IDENTITY_CHANNEL_MAP
    reversed_map = "15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0"
    half_swap_map = "8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7"
    even_odd_swap_map = "1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14"
    if args.profile_set == "safe":
        beam_steps = [5.0]
        alphas = [0.70]
        holds = [2]
        min_confs = [0.00002]
        min_valid_pairs_values = [None]
        max_sources_values = [3]
        channel_maps = [identity_map]
        offsets = [0.0]
        gcc_bands = [(None, None)]
        room_profiles = [None]
        lag_modes = [None]
        band_voting = [None]
    elif args.profile_set == "focused":
        # Derived from the first live bedroom run: identity map, max_sources=3,
        # room_profile=small, and beam scan are the repeatable positives so far.
        beam_steps = [5.0, 3.0]
        alphas = [0.55, 0.70, 0.85, 0.90]
        holds = [2, 4, 6, 8, 10]
        min_confs = [0.00001, 0.00002, 0.00005]
        min_valid_pairs_values = [None]
        max_sources_values = [3]
        channel_maps = [identity_map]
        offsets = [0.0]
        gcc_bands = [(None, None)]
        room_profiles = ["small"]
        lag_modes = [None]
        band_voting = [None]
    elif args.profile_set == "wide":
        beam_steps = [5.0, 3.0, 2.0, 8.0]
        alphas = [0.70, 0.55, 0.85]
        holds = [2, 4, 6]
        min_confs = [0.00002, 0.00001]
        min_valid_pairs_values = [None]
        max_sources_values = [3, 4]
        channel_maps = [identity_map, half_swap_map, even_odd_swap_map, reversed_map]
        offsets = [0.0, -10.0, 10.0]
        gcc_bands = [(None, None)]
        room_profiles = [None]
        lag_modes = [None]
        band_voting = [None]
    else:
        beam_steps = [5.0, 3.0, 8.0]
        alphas = [0.70, 0.55, 0.85]
        holds = [2, 4, 6]
        min_confs = [0.00002, 0.00001]
        min_valid_pairs_values = [None]
        max_sources_values = [3, 4]
        channel_maps = [identity_map, half_swap_map, even_odd_swap_map]
        offsets = [0.0]
        gcc_bands = [(None, None)]
        room_profiles = [None]
        lag_modes = [None]
        band_voting = [None]

    if args.beam_steps is not None:
        beam_steps = parse_float_grid(args.beam_steps, "--beam-steps")
    if args.offsets is not None:
        offsets = parse_float_grid(args.offsets, "--offsets")
    if args.room_profiles is not None:
        room_profiles = parse_room_profiles(args.room_profiles, room_profiles)
    if args.smooth_alphas is not None:
        alphas = parse_float_grid(args.smooth_alphas, "--smooth-alphas")
    if args.hold_frames is not None:
        holds = [int(value) for value in parse_float_grid(args.hold_frames, "--hold-frames")]
    if args.min_confidences is not None:
        min_confs = parse_float_grid(args.min_confidences, "--min-confidences")
    if args.min_valid_pairs is not None:
        min_valid_pairs_values = parse_int_grid(args.min_valid_pairs, "--min-valid-pairs")
    channel_maps = parse_channel_maps(args.channel_maps, channel_maps)

    configs: list[TrialConfig] = []
    for (
        beam_step,
        alpha,
        hold,
        min_conf,
        min_valid_pairs,
        max_sources,
        channel_map,
        offset,
        gcc_band,
        room_profile,
        lag_mode,
        band_vote,
    ) in itertools.product(
        beam_steps,
        alphas,
        holds,
        min_confs,
        min_valid_pairs_values,
        max_sources_values,
        channel_maps,
        offsets,
        gcc_bands,
        room_profiles,
        lag_modes,
        band_voting,
    ):
        gcc_min, gcc_max = gcc_band
        map_name = "identity"
        if channel_map == half_swap_map:
            map_name = "halfswap"
        elif channel_map == even_odd_swap_map:
            map_name = "pairswap"
        elif channel_map == reversed_map:
            map_name = "reverse"
        band_name = "full" if gcc_min is None else f"{gcc_min:g}-{gcc_max:g}"
        profile_name = room_profile or "default"
        lag_name = lag_mode or "default"
        vote_name = band_vote or "default"
        pairs_name = "default" if min_valid_pairs is None else str(min_valid_pairs)
        profile_changes = sum(
            [
                channel_map != identity_map,
                offset != 0.0,
                gcc_min is not None,
                room_profile is not None,
                lag_mode is not None,
                band_vote is not None,
            ]
        )
        if args.profile_set == "bedroom" and profile_changes > 1:
            continue
        configs.append(
            TrialConfig(
                name=(
                    f"scan{beam_step:g}_alpha{alpha:g}_hold{hold}_"
                    f"conf{min_conf:g}_pairs{pairs_name}_src{max_sources}_map{map_name}_"
                    f"off{offset:g}_band{band_name}_room{profile_name}_"
                    f"lag{lag_name}_vote{vote_name}"
                ),
                beam_step_deg=beam_step,
                smooth_alpha=alpha,
                hold_frames=hold,
                min_confidence=min_conf,
                min_valid_pairs=min_valid_pairs,
                max_sources=max_sources,
                num_beams=3,
                spatial_channel_map=channel_map,
                doa_offset_deg=offset,
                gcc_min_hz=gcc_min,
                gcc_max_hz=gcc_max,
                room_profile=room_profile,
                lag_mode=lag_mode,
                band_voting=band_vote,
            )
        )
    # Put the last known good manual setting first.
    explicit_offset_order = {offset: index for index, offset in enumerate(offsets)}
    configs.sort(
        key=lambda cfg: (
            cfg.beam_step_deg != 5.0,
            cfg.smooth_alpha != 0.70,
            cfg.hold_frames != 2,
            cfg.min_confidence != 0.00002,
            cfg.min_valid_pairs is not None,
            cfg.max_sources != 3,
            cfg.spatial_channel_map != identity_map,
            explicit_offset_order.get(cfg.doa_offset_deg, 0)
            if args.offsets is not None
            else cfg.doa_offset_deg != 0.0,
            cfg.gcc_min_hz is not None,
            cfg.room_profile is not None,
            cfg.lag_mode is not None,
            cfg.band_voting is not None,
        )
    )
    return configs


def kill_existing_runtime() -> None:
    result = subprocess.run(
        ["pgrep", "-n", "yamnet-rust"],
        text=True,
        capture_output=True,
        check=False,
    )
    pid = result.stdout.strip()
    if not pid:
        return
    try:
        os.kill(int(pid), signal.SIGTERM)
    except (OSError, ValueError) as exc:
        print(f"warn: could not terminate existing yamnet-rust pid={pid}: {exc}")
        return
    time.sleep(1.0)


def write_env_vars(path: Path, env: dict[str, str], header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [*header]
    for key in sorted(env):
        if key == "YAMNET_TUNED_ENV_FILE":
            continue
        lines.append(f"{key}={json.dumps(env[key])}")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def run_trial(
    repo_root: Path,
    config: TrialConfig,
    trial_index: int,
    trial_sec: float,
    logs_dir: Path,
    keep_service_running: bool,
    systemd_service_env_file: Path | None = None,
    service_restart_grace_sec: float = 4.0,
) -> tuple[Path, int]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_prefix = logs_dir / f"trial-{trial_index:04d}-{config.name}"
    env = os.environ.copy()
    env.update(config.env(log_prefix))

    if systemd_service_env_file is not None:
        write_env_vars(
            systemd_service_env_file,
            config.env(log_prefix),
            [
                "# Generated by tools/orangepi/tune_doa_known_sources.py",
                "# Active trial env for yamnet-orangepi.service; overwritten each trial.",
                f"# trial_index={trial_index} config={config.name}",
            ],
        )
        for suffix in (".doa.csv", ".multi.jsonl", ".recognition.csv"):
            log_prefix.with_suffix(suffix).unlink(missing_ok=True)
        kill_existing_runtime()
        time.sleep(service_restart_grace_sec)
        time.sleep(trial_sec)
        return Path(env["YAMNET_MULTI_SOURCE_LOG_FILE"]), 0

    if not keep_service_running:
        kill_existing_runtime()

    stdout_path = log_prefix.with_suffix(".stdout")
    stderr_path = log_prefix.with_suffix(".stderr")

    script = repo_root / "tools" / "orangepi" / "run_uma16_runtime.sh"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        proc = subprocess.Popen(
            [str(script)],
            cwd=str(repo_root),
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=trial_sec)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=4.0)

    return Path(env["YAMNET_MULTI_SOURCE_LOG_FILE"]), proc.returncode or 0


def load_candidate_rows(path: Path) -> list[list[CandidateObservation]]:
    rows: list[list[CandidateObservation]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidates = payload.get("candidates") or []
            candidates_out: list[CandidateObservation] = []
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                angle = candidate.get("angle_deg")
                if not isinstance(angle, (int, float)) or not math.isfinite(float(angle)):
                    continue
                confidence = candidate.get("confidence")
                if not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)):
                    confidence = None
                else:
                    confidence = float(confidence)
                beam_score = candidate.get("beam_score")
                if not isinstance(beam_score, (int, float)) or not math.isfinite(float(beam_score)):
                    beam_score = None
                else:
                    beam_score = float(beam_score)
                candidates_out.append(
                    CandidateObservation(
                        angle_deg=normalize_angle_deg(float(angle)),
                        confidence=confidence,
                        beam_score=beam_score,
                    )
                )
            rows.append(candidates_out)
    return rows


def score_rows(
    rows: list[list[CandidateObservation]],
    targets: list[float],
    tolerance_deg: float,
    warmup_rows: int,
) -> TrialScore:
    scored_rows = rows[min(warmup_rows, len(rows)) :]
    if not scored_rows:
        empty = [180.0 for _ in targets]
        return TrialScore(
            0, 0.0, [0.0 for _ in targets], empty, empty, 0.0, None, None, None, None, -1000.0
        )

    hit_counts = [0 for _ in targets]
    errors_by_target: list[list[float]] = [[] for _ in targets]
    both_hits = 0
    primary_hits = 0
    primary_confidences: list[float] = []
    primary_beam_scores: list[float] = []
    matched_confidences: list[float] = []
    matched_beam_scores: list[float] = []

    for candidates in scored_rows:
        angles = [item.angle_deg for item in candidates]
        if candidates:
            if candidates[0].confidence is not None:
                primary_confidences.append(candidates[0].confidence)
            if candidates[0].beam_score is not None:
                primary_beam_scores.append(candidates[0].beam_score)
        row_hits = []
        for target_index, target in enumerate(targets):
            if candidates:
                best_candidate = min(
                    candidates, key=lambda item: angle_distance_deg(item.angle_deg, target)
                )
                best_error = angle_distance_deg(best_candidate.angle_deg, target)
            else:
                best_candidate = None
                best_error = 180.0
            errors_by_target[target_index].append(best_error)
            hit = best_error <= tolerance_deg
            row_hits.append(hit)
            hit_counts[target_index] += int(hit)
            if hit and best_candidate is not None:
                if best_candidate.confidence is not None:
                    matched_confidences.append(best_candidate.confidence)
                if best_candidate.beam_score is not None:
                    matched_beam_scores.append(best_candidate.beam_score)
        both_hits += int(all(row_hits))
        if angles and any(angle_distance_deg(angles[0], target) <= tolerance_deg for target in targets):
            primary_hits += 1

    total = float(len(scored_rows))
    hit_rates = [count / total for count in hit_counts]
    median_errors = [median(values) if values else 180.0 for values in errors_by_target]
    p90_errors = [p90(values) for values in errors_by_target]
    both_hit_rate = both_hits / total
    primary_target_hit_rate = primary_hits / total
    primary_confidence_mean = (
        sum(primary_confidences) / len(primary_confidences) if primary_confidences else None
    )
    primary_beam_score_mean = (
        sum(primary_beam_scores) / len(primary_beam_scores) if primary_beam_scores else None
    )
    matched_confidence_mean = (
        sum(matched_confidences) / len(matched_confidences) if matched_confidences else None
    )
    matched_beam_score_mean = (
        sum(matched_beam_scores) / len(matched_beam_scores) if matched_beam_scores else None
    )
    miss_penalty = sum(1.0 - rate for rate in hit_rates) * 20.0
    error_penalty = sum(median_errors) * 0.5 + sum(p90_errors) * 0.1
    metrics_bonus = 0.0
    if matched_confidence_mean is not None:
        metrics_bonus += matched_confidence_mean * 5.0
    if matched_beam_score_mean is not None:
        metrics_bonus += matched_beam_score_mean * 2.0
    score = (
        both_hit_rate * 100.0
        + primary_target_hit_rate * 5.0
        - miss_penalty
        - error_penalty
        + metrics_bonus
    )
    return TrialScore(
        rows=len(scored_rows),
        both_hit_rate=both_hit_rate,
        target_hit_rates=hit_rates,
        target_median_errors=median_errors,
        target_p90_errors=p90_errors,
        primary_target_hit_rate=primary_target_hit_rate,
        primary_confidence_mean=primary_confidence_mean,
        primary_beam_score_mean=primary_beam_score_mean,
        matched_confidence_mean=matched_confidence_mean,
        matched_beam_score_mean=matched_beam_score_mean,
        score=score,
    )


def write_summary(
    summary_path: Path,
    trial_index: int,
    config: TrialConfig,
    score: TrialScore,
    multi_source_log: Path,
    returncode: int,
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_unix": time.time(),
        "trial_index": trial_index,
        "config": config.__dict__,
        "score": score.__dict__,
        "multi_source_log": str(multi_source_log),
        "returncode": returncode,
    }
    with summary_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def aggregate_scores(
    scores: list[TrialScore],
    tolerance_deg: float,
    collapse_both_below: float,
    collapse_p90_above: float,
) -> AggregateScore:
    trials = len(scores)
    target_count = len(scores[0].target_hit_rates) if scores else 0
    if trials == 0:
        return AggregateScore(
            0, 0.0, 0.0, 0, 0.0, -1000.0, -1000.0, [], [], None, None, None, None, "none", False
        )
    mean_both = sum(score.both_hit_rate for score in scores) / trials
    min_both = min(score.both_hit_rate for score in scores)
    mean_primary = sum(score.primary_target_hit_rate for score in scores) / trials
    mean_score = sum(score.score for score in scores) / trials
    min_score = min(score.score for score in scores)
    min_target_hit_rates = [
        min(score.target_hit_rates[index] for score in scores)
        for index in range(target_count)
    ]
    max_target_p90_errors = [
        max(score.target_p90_errors[index] for score in scores)
        for index in range(target_count)
    ]
    primary_confidences = [
        score.primary_confidence_mean
        for score in scores
        if score.primary_confidence_mean is not None
    ]
    primary_beam_scores = [
        score.primary_beam_score_mean
        for score in scores
        if score.primary_beam_score_mean is not None
    ]
    matched_confidences = [
        score.matched_confidence_mean
        for score in scores
        if score.matched_confidence_mean is not None
    ]
    matched_beam_scores = [
        score.matched_beam_score_mean
        for score in scores
        if score.matched_beam_score_mean is not None
    ]
    collapse_count = sum(
        1
        for score in scores
        if score.both_hit_rate < collapse_both_below
        or any(err > collapse_p90_above for err in score.target_p90_errors)
    )
    stable = (
        collapse_count == 0
        and min_both > 0.0
        and all(err <= tolerance_deg for err in max_target_p90_errors)
    )
    if trials >= 5 and min_both >= 0.95 and stable:
        confidence = "high"
    elif trials >= 3 and min_both >= 0.90 and stable:
        confidence = "medium"
    elif trials >= 2 and stable:
        confidence = "low"
    else:
        confidence = "insufficient"
    return AggregateScore(
        trials=trials,
        mean_both_hit_rate=mean_both,
        min_both_hit_rate=min_both,
        collapse_count=collapse_count,
        mean_primary_target_hit_rate=mean_primary,
        mean_score=mean_score,
        min_score=min_score,
        min_target_hit_rates=min_target_hit_rates,
        max_target_p90_errors=max_target_p90_errors,
        mean_primary_confidence=(
            sum(primary_confidences) / len(primary_confidences)
            if primary_confidences
            else None
        ),
        mean_primary_beam_score=(
            sum(primary_beam_scores) / len(primary_beam_scores) if primary_beam_scores else None
        ),
        mean_matched_confidence=(
            sum(matched_confidences) / len(matched_confidences)
            if matched_confidences
            else None
        ),
        mean_matched_beam_score=(
            sum(matched_beam_scores) / len(matched_beam_scores)
            if matched_beam_scores
            else None
        ),
        confidence=confidence,
        stable=stable,
    )


def aggregate_is_better(candidate: AggregateScore, incumbent: AggregateScore | None) -> bool:
    if incumbent is None:
        return True
    confidence_rank = {"none": 0, "insufficient": 1, "low": 2, "medium": 3, "high": 4}
    candidate_key = (
        confidence_rank.get(candidate.confidence, 0),
        candidate.trials,
        int(candidate.stable),
        -candidate.collapse_count,
        candidate.min_both_hit_rate,
        candidate.mean_both_hit_rate,
        -sum(candidate.max_target_p90_errors),
        candidate.mean_score,
    )
    incumbent_key = (
        confidence_rank.get(incumbent.confidence, 0),
        incumbent.trials,
        int(incumbent.stable),
        -incumbent.collapse_count,
        incumbent.min_both_hit_rate,
        incumbent.mean_both_hit_rate,
        -sum(incumbent.max_target_p90_errors),
        incumbent.mean_score,
    )
    return candidate_key > incumbent_key


def print_result(prefix: str, config: TrialConfig, score: TrialScore) -> None:
    rates = ",".join(f"{rate:.3f}" for rate in score.target_hit_rates)
    med = ",".join(f"{err:.1f}" for err in score.target_median_errors)
    p90s = ",".join(f"{err:.1f}" for err in score.target_p90_errors)
    metrics_parts = []
    if score.matched_confidence_mean is not None:
        metrics_parts.append(f"match_conf={score.matched_confidence_mean:.5f}")
    if score.matched_beam_score_mean is not None:
        metrics_parts.append(f"match_beam={score.matched_beam_score_mean:.5f}")
    metrics = f" metrics[{','.join(metrics_parts)}]" if metrics_parts else ""
    print(
        f"{prefix} {config.name} rows={score.rows} both={score.both_hit_rate:.3f} "
        f"target_rates=[{rates}] med_err=[{med}] p90_err=[{p90s}] "
        f"primary_target={score.primary_target_hit_rate:.3f} score={score.score:.2f}{metrics}",
        flush=True,
    )


def config_export(config: TrialConfig) -> str:
    env = config.env(Path("/tmp/yamnet-final-tune"))
    stable_items = [
        ("YAMNET_EXTRA_ARGS", env["YAMNET_EXTRA_ARGS"]),
        ("YAMNET_DOA_SMOOTH_ALPHA", env["YAMNET_DOA_SMOOTH_ALPHA"]),
        ("YAMNET_DOA_HOLD_FRAMES", env["YAMNET_DOA_HOLD_FRAMES"]),
        ("YAMNET_DOA_MIN_CONFIDENCE", env["YAMNET_DOA_MIN_CONFIDENCE"]),
        ("YAMNET_DOA_MIN_VALID_PAIRS", env["YAMNET_DOA_MIN_VALID_PAIRS"]),
        ("YAMNET_MAX_SOURCES", env["YAMNET_MAX_SOURCES"]),
        ("YAMNET_NUM_BEAMS", env["YAMNET_NUM_BEAMS"]),
        ("YAMNET_SPATIAL_CHANNEL_MAP", env["YAMNET_SPATIAL_CHANNEL_MAP"]),
    ]
    return " ".join(f"{key}={json.dumps(value)}" for key, value in stable_items)


def write_best_env_file(
    path: Path,
    config: TrialConfig,
    aggregate: AggregateScore,
    targets: list[float],
    tolerance_deg: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    env = config.env(Path("/tmp/yamnet-final-tune"))
    stable_keys = [
        "YAMNET_EXTRA_ARGS",
        "YAMNET_DOA_SMOOTH_ALPHA",
        "YAMNET_DOA_HOLD_FRAMES",
        "YAMNET_DOA_MIN_CONFIDENCE",
        "YAMNET_DOA_MIN_VALID_PAIRS",
        "YAMNET_MAX_SOURCES",
        "YAMNET_NUM_BEAMS",
        "YAMNET_SPATIAL_CHANNEL_MAP",
    ]
    lines = [
        "# Generated by tools/orangepi/tune_doa_known_sources.py",
        "# Repo-local best repeated DoA tuning parameters. Safe to delete to restore launcher defaults.",
        f"# targets={','.join(f'{target:g}' for target in targets)} tolerance_deg={tolerance_deg:g}",
        (
            f"# trials={aggregate.trials} confidence={aggregate.confidence} "
            f"mean_both_hit_rate={aggregate.mean_both_hit_rate:.6f} "
            f"min_both_hit_rate={aggregate.min_both_hit_rate:.6f} "
            f"min_target_hit_rates={','.join(f'{rate:.6f}' for rate in aggregate.min_target_hit_rates)} "
            f"max_target_p90_errors={','.join(f'{err:.3f}' for err in aggregate.max_target_p90_errors)} "
            f"mean_score={aggregate.mean_score:.6f}"
        ),
    ]
    lines.extend(f"{key}={json.dumps(env[key])}" for key in stable_keys)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def promotion_payload(
    config: TrialConfig,
    aggregate: AggregateScore,
    targets: list[float],
    tolerance_deg: float,
    min_promotion_trials: int,
    min_stable_hit_rate: float,
) -> dict[str, object]:
    stable = (
        aggregate.trials >= min_promotion_trials
        and aggregate.min_both_hit_rate >= min_stable_hit_rate
        and aggregate.stable
    )
    env = config.env(Path("/tmp/yamnet-final-tune"))
    stable_keys = [
        "YAMNET_EXTRA_ARGS",
        "YAMNET_DOA_SMOOTH_ALPHA",
        "YAMNET_DOA_HOLD_FRAMES",
        "YAMNET_DOA_MIN_CONFIDENCE",
        "YAMNET_DOA_MIN_VALID_PAIRS",
        "YAMNET_MAX_SOURCES",
        "YAMNET_NUM_BEAMS",
        "YAMNET_SPATIAL_CHANNEL_MAP",
    ]
    return {
        "generated_unix": time.time(),
        "stable_for_prod": stable,
        "confidence": aggregate.confidence,
        "targets_deg": targets,
        "tolerance_deg": tolerance_deg,
        "required_trials": min_promotion_trials,
        "required_min_both_hit_rate": min_stable_hit_rate,
        "aggregate": aggregate.__dict__,
        "config": config.__dict__,
        "env": {key: env[key] for key in stable_keys},
        "env_export": config_export(config),
        "notes": [
            "No sudo was used or required by this tuner.",
            "No systemd service file or /etc/default/yamnet-orangepi edit is performed by this tuner.",
            "Confirm with a fresh physical-source run before copying these env values into a service environment.",
        ],
    }


def write_promotion_json(
    path: Path,
    config: TrialConfig,
    aggregate: AggregateScore,
    targets: list[float],
    tolerance_deg: float,
    min_promotion_trials: int,
    min_stable_hit_rate: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = promotion_payload(
        config,
        aggregate,
        targets,
        tolerance_deg,
        min_promotion_trials,
        min_stable_hit_rate,
    )
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def write_promotion_report(
    path: Path,
    config: TrialConfig,
    aggregate: AggregateScore,
    targets: list[float],
    tolerance_deg: float,
    min_promotion_trials: int,
    min_stable_hit_rate: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    env_text = config_export(config)
    stable = bool(
        promotion_payload(
            config,
            aggregate,
            targets,
            tolerance_deg,
            min_promotion_trials,
            min_stable_hit_rate,
        )["stable_for_prod"]
    )
    lines = [
        "# DoA Tuner Promotion Report",
        "",
        f"- generated_unix: `{time.time():.0f}`",
        f"- targets_deg: `{','.join(f'{target:g}' for target in targets)}`",
        f"- tolerance_deg: `{tolerance_deg:g}`",
        f"- stable_for_prod: `{'yes' if stable else 'no'}`",
        f"- confidence: `{aggregate.confidence}`",
        f"- repeated_trials: `{aggregate.trials}`",
        f"- collapse_count: `{aggregate.collapse_count}`",
        f"- required_trials: `{min_promotion_trials}`",
        f"- mean_both_hit_rate: `{aggregate.mean_both_hit_rate:.6f}`",
        f"- min_both_hit_rate: `{aggregate.min_both_hit_rate:.6f}`",
        f"- mean_primary_target_hit_rate: `{aggregate.mean_primary_target_hit_rate:.6f}`",
        f"- required_min_both_hit_rate: `{min_stable_hit_rate:.6f}`",
        f"- min_target_hit_rates: `{','.join(f'{rate:.6f}' for rate in aggregate.min_target_hit_rates)}`",
        f"- max_target_p90_errors: `{','.join(f'{err:.3f}' for err in aggregate.max_target_p90_errors)}`",
        f"- mean_score: `{aggregate.mean_score:.6f}`",
        f"- min_score: `{aggregate.min_score:.6f}`",
        "",
        "## Best Config",
        "",
        "```json",
        json.dumps(config.__dict__, indent=2, sort_keys=True),
        "```",
        "",
        "## Env",
        "",
        "```bash",
        env_text,
        "```",
        "",
        "## Promotion Rule",
        "",
        (
            "Promote only when `stable_for_prod` is `yes`, then confirm with a fresh "
            "physical-source run. This report can overfit a small bedroom and should "
            "not be treated as a universal geometry calibration by itself."
        ),
    ]
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def main() -> int:
    args = parse_args()
    targets = parse_targets(args.targets)
    configs = candidate_configs(args)
    best_env_file = args.best_env_file or (
        args.repo_root / "tools" / "orangepi" / "doa_tuned_best.env"
    )
    promotion_report = args.promotion_report or (
        args.repo_root / "tools" / "orangepi" / "doa_tuned_best_report.md"
    )
    promotion_json = args.promotion_json or (
        args.repo_root / "tools" / "orangepi" / "doa_tuned_best_promotion.json"
    )
    repeat_each_config = args.repeat_trials or args.min_promotion_trials
    if repeat_each_config < 1:
        raise ValueError("--repeat-trials must be at least 1")
    print(
        f"targets={targets} tolerance={args.tolerance_deg:g} configs={len(configs)} "
        f"repeat_trials={repeat_each_config}"
    )
    if args.dry_run:
        for index, config in enumerate(configs, start=1):
            print(f"# config {index}/{len(configs)} repeats={repeat_each_config}")
            print(config_export(config))
        print(f"# best_env_file {best_env_file}")
        print(f"# promotion_report {promotion_report}")
        print(f"# promotion_json {promotion_json}")
        return 0

    best: tuple[TrialConfig, TrialScore] | None = None
    best_aggregate: tuple[TrialConfig, AggregateScore] | None = None
    scores_by_config: dict[str, list[TrialScore]] = collections.defaultdict(list)
    trial_index = 0
    sweep = 0
    try:
        while args.max_sweeps == 0 or sweep < args.max_sweeps:
            sweep += 1
            print(f"sweep={sweep}", flush=True)
            for config in configs:
                for _repeat_index in range(max(1, repeat_each_config)):
                    trial_index += 1
                    multi_log, returncode = run_trial(
                        args.repo_root,
                        config,
                        trial_index,
                        args.trial_sec,
                        args.logs_dir,
                        args.keep_service_running,
                        args.systemd_service_env_file,
                        args.service_restart_grace_sec,
                    )
                    rows = load_candidate_rows(multi_log)
                    score = score_rows(rows, targets, args.tolerance_deg, args.warmup_rows)
                    write_summary(
                        args.summary_jsonl,
                        trial_index,
                        config,
                        score,
                        multi_log,
                        returncode,
                    )
                    print_result("trial", config, score)
                    scores_by_config[config.name].append(score)
                    aggregate = aggregate_scores(
                        scores_by_config[config.name],
                        args.tolerance_deg,
                        args.collapse_both_below,
                        args.collapse_p90_above,
                    )
                    stable_for_prod = (
                        aggregate.trials >= args.min_promotion_trials
                        and aggregate.min_both_hit_rate >= args.min_stable_hit_rate
                        and aggregate.stable
                    )
                    if aggregate_is_better(
                        aggregate,
                        best_aggregate[1] if best_aggregate is not None else None,
                    ):
                        best_aggregate = (config, aggregate)
                        write_promotion_report(
                            promotion_report,
                            config,
                            aggregate,
                            targets,
                            args.tolerance_deg,
                            args.min_promotion_trials,
                            args.min_stable_hit_rate,
                        )
                        write_promotion_json(
                            promotion_json,
                            config,
                            aggregate,
                            targets,
                            args.tolerance_deg,
                            args.min_promotion_trials,
                            args.min_stable_hit_rate,
                        )
                        if stable_for_prod:
                            write_best_env_file(
                                best_env_file,
                                config,
                                aggregate,
                                targets,
                                args.tolerance_deg,
                            )
                        print(
                            "champion "
                            f"{config.name} trials={aggregate.trials} "
                            f"stable_for_prod={'yes' if stable_for_prod else 'no'} "
                            f"min_both={aggregate.min_both_hit_rate:.3f} "
                            f"mean_both={aggregate.mean_both_hit_rate:.3f} "
                            f"max_p90=[{','.join(f'{err:.1f}' for err in aggregate.max_target_p90_errors)}] "
                            f"report={promotion_report} json={promotion_json}",
                            flush=True,
                        )
                    if best is None or score.score > best[1].score:
                        best = (config, score)
                        print_result("best", config, score)
                        print(f"best_env {config_export(config)}", flush=True)
                        print(f"promotion_report {promotion_report}", flush=True)
                    if args.max_trials > 0 and trial_index >= args.max_trials:
                        print("trial limit reached", flush=True)
                        if best is not None:
                            print_result("final_best", best[0], best[1])
                            print(f"final_best_env {config_export(best[0])}", flush=True)
                        if best_aggregate is not None:
                            print(
                                f"final_champion_report {promotion_report}",
                                flush=True,
                            )
                            print(
                                f"final_champion_json {promotion_json}",
                                flush=True,
                            )
                        return 0
                    config_scores = scores_by_config[config.name]
                    if (
                        args.early_prune_zero_rows > 0
                        and len(config_scores) >= args.early_prune_zero_rows
                        and all(item.rows == 0 for item in config_scores)
                    ):
                        print(
                            f"prune {config.name} reason=zero_rows repeats={len(config_scores)}",
                            flush=True,
                        )
                        break
                    if (
                        args.early_prune_both_below > 0.0
                        and len(config_scores) >= 2
                        and max(item.both_hit_rate for item in config_scores)
                        < args.early_prune_both_below
                    ):
                        print(
                            f"prune {config.name} reason=low_both "
                            f"best={max(item.both_hit_rate for item in config_scores):.3f}",
                            flush=True,
                        )
                        break
                    if (
                        stable_for_prod
                        and aggregate.mean_both_hit_rate >= args.target_hit_rate
                    ):
                        write_promotion_report(
                            promotion_report,
                            config,
                            aggregate,
                            targets,
                            args.tolerance_deg,
                            args.min_promotion_trials,
                            args.min_stable_hit_rate,
                        )
                        write_promotion_json(
                            promotion_json,
                            config,
                            aggregate,
                            targets,
                            args.tolerance_deg,
                            args.min_promotion_trials,
                            args.min_stable_hit_rate,
                        )
                        write_best_env_file(
                            best_env_file,
                            config,
                            aggregate,
                            targets,
                            args.tolerance_deg,
                        )
                        print("target reached", flush=True)
                        print(f"final_env {config_export(config)}", flush=True)
                        print(f"final_env_file {best_env_file}", flush=True)
                        print(f"final_champion_report {promotion_report}", flush=True)
                        print(f"final_champion_json {promotion_json}", flush=True)
                        return 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
    finally:
        if not args.keep_service_running:
            kill_existing_runtime()

    if best is not None:
        print_result("final_best", best[0], best[1])
        print(f"final_best_env {config_export(best[0])}")
    if best_aggregate is not None:
        print(f"final_champion_report {promotion_report}")
        print(f"final_champion_json {promotion_json}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
