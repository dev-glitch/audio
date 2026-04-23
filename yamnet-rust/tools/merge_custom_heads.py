#!/usr/bin/env python3
"""Compatibility wrapper for the Rust `merge_custom_heads` CLI."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def resolve_command() -> list[str]:
    crate_dir = Path(__file__).resolve().parents[1]
    exe_name = "merge_custom_heads.exe" if os.name == "nt" else "merge_custom_heads"
    for candidate in (
        crate_dir / "target" / "release" / exe_name,
        crate_dir / "target" / "debug" / exe_name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]
    return [
        "cargo",
        "run",
        "--quiet",
        "--manifest-path",
        str(crate_dir / "Cargo.toml"),
        "--bin",
        "merge_custom_heads",
        "--",
    ]


def main() -> None:
    command = resolve_command()
    os.execvp(command[0], command + sys.argv[1:])


if __name__ == "__main__":
    main()
