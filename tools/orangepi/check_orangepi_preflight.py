#!/usr/bin/env python3
"""Host-side preflight checks for the Orange Pi runtime workflow."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import check_orangepi_defaults as defaults_check


REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools" / "orangepi"
RUNTIME_DIR = REPO_ROOT / "yamnet-rust"
DEFAULT_TARGET_TRIPLE = "aarch64-unknown-linux-gnu"

LIVE_VIEW_PY_PATH = TOOLS_DIR / "live_recognition_doa_view.py"
LIVE_VIEW_SH_PATH = TOOLS_DIR / "live_recognition_doa_view.sh"
SERVICE_PATH = TOOLS_DIR / "yamnet-orangepi.service"
REMOTE_VERIFY_PATH = TOOLS_DIR / "verify_runtime_bundle_remote.sh"


@dataclass(frozen=True)
class ModeSpec:
    required_paths: tuple[Path, ...]


MODES: dict[str, ModeSpec] = {
    "runtime": ModeSpec(
        required_paths=(
            TOOLS_DIR / "run_uma16_runtime.sh",
            TOOLS_DIR / "yamnet-orangepi.env",
            TOOLS_DIR / "live_recognition_doa_view.sh",
            TOOLS_DIR / "live_recognition_doa_view.py",
            TOOLS_DIR / "summarize_runtime_logs.py",
            TOOLS_DIR / "runtime_log_utils.py",
            TOOLS_DIR / "yamnet-orangepi.service",
            TOOLS_DIR / "verify_runtime_bundle_remote.sh",
            REPO_ROOT / "yamnet_with_embeddings.onnx",
            REPO_ROOT / "yamnet_class_map.csv",
            RUNTIME_DIR / "models" / "rescue_combined_head.json",
        )
    ),
    "bootstrap": ModeSpec(
        required_paths=(
            TOOLS_DIR / "bootstrap_orangepi_headless.sh",
            TOOLS_DIR / "run_uma16_runtime.sh",
            TOOLS_DIR / "yamnet-orangepi.env",
            TOOLS_DIR / "live_recognition_doa_view.py",
            TOOLS_DIR / "summarize_runtime_logs.py",
            TOOLS_DIR / "runtime_log_utils.py",
            REPO_ROOT / "yamnet_with_embeddings.onnx",
            REPO_ROOT / "yamnet_class_map.csv",
            RUNTIME_DIR / "models" / "rescue_combined_head.json",
        )
    ),
    "deploy-bundle": ModeSpec(
        required_paths=(
            TOOLS_DIR / "deploy_direct_link_bundle.sh",
            REPO_ROOT / "yamnet_with_embeddings.onnx",
            REPO_ROOT / "yamnet_class_map.csv",
            RUNTIME_DIR / "models" / "rescue_combined_head.json",
        )
    ),
    "service-install": ModeSpec(
        required_paths=(
            TOOLS_DIR / "install_runtime_service.sh",
            TOOLS_DIR / "run_uma16_runtime.sh",
            TOOLS_DIR / "yamnet-orangepi.env",
            TOOLS_DIR / "yamnet-orangepi.service",
            TOOLS_DIR / "verify_runtime_bundle_remote.sh",
        )
    ),
}


LIVE_VIEW_DEFAULT_RE = re.compile(
    r'--(?P<flag>recognition-csv|doa-csv|multi-source-jsonl)".*?default="(?P<value>[^"]+)"',
    re.S,
)
LIVE_VIEW_SHELL_MULTI_RE = re.compile(r'^multi_source_jsonl="(?P<value>[^"]+)"$', re.M)
SERVICE_EXEC_RE = re.compile(r"^(?P<key>ExecStart|ExecStartPre)=(?P<value>.+)$", re.M)


def parse_live_view_defaults(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for match in LIVE_VIEW_DEFAULT_RE.finditer(text):
        defaults[match.group("flag").replace("-", "_")] = match.group("value")
    return defaults


def parse_live_view_wrapper_defaults(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    match = LIVE_VIEW_SHELL_MULTI_RE.search(text)
    if match:
        defaults["multi_source_jsonl"] = match.group("value")
    return defaults


def parse_service_execs(text: str) -> dict[str, str]:
    return {match.group("key"): match.group("value").strip() for match in SERVICE_EXEC_RE.finditer(text)}


def required_paths_for_mode(mode: str, target_triple: str) -> tuple[Path, ...]:
    spec = MODES[mode]
    paths = list(spec.required_paths)
    if mode == "deploy-bundle":
        paths.extend(
            (
                RUNTIME_DIR / "target" / target_triple / "release" / "yamnet-rust",
                RUNTIME_DIR / "target" / target_triple / "release" / "speed_pass",
            )
        )
    return tuple(paths)


def check_preflight(*, mode: str, target_triple: str) -> list[str]:
    issues: list[str] = []

    for path in required_paths_for_mode(mode, target_triple):
        if not path.exists():
            issues.append(f"missing required file: {path}")

    issues.extend(defaults_check.check_defaults())

    env_defaults = defaults_check.parse_env_defaults(defaults_check.ENV_PATH.read_text(encoding="utf-8"))
    run_defaults = defaults_check.parse_run_script_defaults(
        defaults_check.RUN_SCRIPT_PATH.read_text(encoding="utf-8")
    )
    live_view_defaults = parse_live_view_defaults(LIVE_VIEW_PY_PATH.read_text(encoding="utf-8"))
    wrapper_defaults = parse_live_view_wrapper_defaults(LIVE_VIEW_SH_PATH.read_text(encoding="utf-8"))
    service_execs = parse_service_execs(SERVICE_PATH.read_text(encoding="utf-8"))

    for field in ("recognition_log_file", "doa_log_file", "multi_source_log_file"):
        expected = env_defaults.get(field)
        runtime_default = run_defaults.get(field)
        if expected != runtime_default:
            issues.append(
                f"launcher/env drift for {field!r}: env={expected!r} run_script={runtime_default!r}"
            )

    expected_live_view = {
        "recognition_csv": env_defaults.get("recognition_log_file"),
        "doa_csv": env_defaults.get("doa_log_file"),
        "multi_source_jsonl": env_defaults.get("multi_source_log_file"),
    }
    for key, expected in expected_live_view.items():
        actual = live_view_defaults.get(key)
        if actual != expected:
            issues.append(f"live_recognition_doa_view.py default for {key!r} expected {expected!r}, got {actual!r}")

    wrapper_multi = wrapper_defaults.get("multi_source_jsonl")
    if wrapper_multi != env_defaults.get("multi_source_log_file"):
        issues.append(
            "live_recognition_doa_view.sh default multi_source_jsonl expected "
            f"{env_defaults.get('multi_source_log_file')!r}, got {wrapper_multi!r}"
        )

    expected_exec_start = "/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh"
    expected_exec_start_pre = "/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh"
    if service_execs.get("ExecStart") != expected_exec_start:
        issues.append(
            f"yamnet-orangepi.service ExecStart expected {expected_exec_start!r}, got {service_execs.get('ExecStart')!r}"
        )
    if service_execs.get("ExecStartPre") != expected_exec_start_pre:
        issues.append(
            "yamnet-orangepi.service ExecStartPre expected "
            f"{expected_exec_start_pre!r}, got {service_execs.get('ExecStartPre')!r}"
        )

    return issues


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=sorted(MODES),
        default="runtime",
        help="Preflight surface to validate.",
    )
    parser.add_argument(
        "--target-triple",
        default=DEFAULT_TARGET_TRIPLE,
        help="Target triple used for deploy-bundle artifact checks.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    issues = check_preflight(mode=args.mode, target_triple=args.target_triple)
    if issues:
        print("Orange Pi preflight failed:")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print(f"Orange Pi preflight OK ({args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
