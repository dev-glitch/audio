#!/usr/bin/env python3
"""Check that Orange Pi runtime defaults stay aligned across the repo.

This intentionally treats the Orange Pi preset as the runtime source of truth.
Some CLI defaults are intentionally different because the Orange Pi launchers
override them, so the check only enforces exact CLI defaults where the CLI and
Orange Pi preset are supposed to match.
"""

from __future__ import annotations

import argparse
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_PATH = REPO_ROOT / "yamnet-rust" / "src" / "cli.rs"
RUN_SCRIPT_PATH = REPO_ROOT / "tools" / "orangepi" / "run_uma16_runtime.sh"
ENV_PATH = REPO_ROOT / "tools" / "orangepi" / "yamnet-orangepi.env"
BOOTSTRAP_PATH = REPO_ROOT / "tools" / "orangepi" / "bootstrap_orangepi_headless.sh"


@dataclass(frozen=True)
class FieldSpec:
    key: str
    runtime_default: str
    cli_default: str | None = None
    sources: tuple[str, ...] = ("run_uma16_runtime.sh", "yamnet-orangepi.env", "bootstrap_orangepi_headless.sh")
    require_cli: bool = True


FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("input_device", "uma"),
    FieldSpec("channel_mode", "first", "first"),
    FieldSpec("input_gain", "16"),
    FieldSpec("mic_preset", "uma16-mirrored"),
    FieldSpec("spatial_channels", "16"),
    FieldSpec("spatial_channel_map", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"),
    FieldSpec("num_beams", "3"),
    FieldSpec("hop_sec", "0.48"),
    FieldSpec("startup_silence_sec", "0"),
    FieldSpec("startup_silence_rms", "0.0015", "0.0015"),
    FieldSpec("min_rms", "0.0001"),
    FieldSpec("doa_min_rms", "0.0002"),
    FieldSpec("doa_min_confidence", "0.00002"),
    FieldSpec("doa_smooth_alpha", "0.92"),
    FieldSpec("doa_hold_frames", "8"),
    FieldSpec("doa_sector", "full", "full"),
    FieldSpec(
        "multi_source",
        "on",
        sources=("run_uma16_runtime.sh", "yamnet-orangepi.env"),
        require_cli=False,
    ),
    FieldSpec(
        "max_sources",
        "3",
        sources=("run_uma16_runtime.sh", "yamnet-orangepi.env"),
        require_cli=False,
    ),
    FieldSpec(
        "multi_source_log_file",
        "/tmp/yamnet-orangepi-multi-source.jsonl",
        sources=("run_uma16_runtime.sh", "yamnet-orangepi.env"),
        require_cli=False,
    ),
    FieldSpec("recognition_log_file", "/tmp/yamnet-orangepi-recognition.csv"),
    FieldSpec("doa_log_file", "/tmp/yamnet-orangepi-doa.csv"),
)

CLI_FIELD_RE = re.compile(
    r"#\[arg\((?P<attrs>.*?)\)\]\s+pub\(crate\)\s+(?P<field>\w+):",
    re.S,
)


def _normalize_cli_default(raw: str) -> str:
    raw = raw.strip()
    enum_match = re.fullmatch(r"([A-Za-z0-9_]+)::([A-Za-z0-9_]+)", raw)
    if enum_match:
        return enum_match.group(2).replace("_", "-").lower()
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]
    return raw


def _extract_attr_default(attrs: str) -> str | None:
    match = re.search(r"default_value_t\s*=\s*([^,\]]+)", attrs)
    if match:
        return _normalize_cli_default(match.group(1))
    match = re.search(r'default_value\s*=\s*"([^"]*)"', attrs)
    if match:
        return match.group(1)
    return None


def parse_cli_fields(text: str) -> dict[str, str | None]:
    fields: dict[str, str | None] = {}
    for match in CLI_FIELD_RE.finditer(text):
        field = match.group("field")
        fields[field] = _extract_attr_default(match.group("attrs"))
    return fields


def parse_env_defaults(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith("YAMNET_") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        defaults[name.removeprefix("YAMNET_").lower()] = value
    return defaults


RUN_ASSIGN_RE = re.compile(
    r'^(?P<name>[A-Z0-9_]+)="\$\{YAMNET_(?P<env>[A-Z0-9_]+):-?(?P<value>[^"]*)\}"$'
)


def parse_run_script_defaults(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = RUN_ASSIGN_RE.match(line)
        if match:
            defaults[match.group("env").lower()] = match.group("value")
    return defaults


BOOTSTRAP_ASSIGN_RE = re.compile(
    r'^(?P<name>[A-Z0-9_]+)="\$\{(?P<var>[A-Z0-9_]+):-?(?P<value>[^"]*)\}"$'
)


def _resolve_token(token: str, variables: dict[str, str]) -> str:
    match = re.fullmatch(r"\$\{(?P<name>[A-Z0-9_]+)\}", token)
    if match:
        return variables.get(match.group("name"), token)
    return token


def parse_bootstrap_defaults(text: str) -> dict[str, str]:
    vars_seen: dict[str, str] = {}
    defaults: dict[str, str] = {}
    in_defaults = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not in_defaults:
            match = BOOTSTRAP_ASSIGN_RE.match(stripped)
            if match:
                vars_seen[match.group("name")] = match.group("value")
                vars_seen[match.group("var")] = match.group("value")
            if stripped == "LIVE_ARGS_DEFAULT=(":
                in_defaults = True
            continue
        if stripped == ")":
            break
        if not stripped.startswith("--"):
            continue
        parts = shlex.split(stripped, comments=False, posix=True)
        if not parts:
            continue
        flag = parts[0].removeprefix("--").replace("-", "_")
        if len(parts) > 1:
            defaults[flag] = _resolve_token(parts[1], vars_seen)
    return defaults


def check_defaults() -> list[str]:
    cli_fields = parse_cli_fields(CLI_PATH.read_text(encoding="utf-8"))
    run_defaults = parse_run_script_defaults(RUN_SCRIPT_PATH.read_text(encoding="utf-8"))
    env_defaults = parse_env_defaults(ENV_PATH.read_text(encoding="utf-8"))
    bootstrap_defaults = parse_bootstrap_defaults(BOOTSTRAP_PATH.read_text(encoding="utf-8"))

    issues: list[str] = []
    runtime_sources = {
        "run_uma16_runtime.sh": run_defaults,
        "yamnet-orangepi.env": env_defaults,
        "bootstrap_orangepi_headless.sh": bootstrap_defaults,
    }

    for field in FIELDS:
        if field.require_cli and field.key not in cli_fields:
            issues.append(f"cli.rs is missing field '{field.key}'")
            continue
        if field.require_cli and field.cli_default is not None and cli_fields[field.key] != field.cli_default:
            issues.append(
                f"cli.rs default for '{field.key}' changed: expected {field.cli_default!r}, "
                f"got {cli_fields[field.key]!r}"
            )
        for source_name in field.sources:
            defaults = runtime_sources[source_name]
            actual = defaults.get(field.key)
            if actual != field.runtime_default:
                issues.append(
                    f"{source_name} default for '{field.key}' drifted: "
                    f"expected {field.runtime_default!r}, got {actual!r}"
                )
    return issues


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(list(argv) if argv is not None else None)
    issues = check_defaults()
    if issues:
        print("Orange Pi defaults drift detected:", flush=True)
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("Orange Pi defaults are aligned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
