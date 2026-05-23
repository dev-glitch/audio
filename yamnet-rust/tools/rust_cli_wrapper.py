from __future__ import annotations

import os
import sys
from pathlib import Path


def exec_rust_cli(bin_name: str) -> None:
    crate_dir = Path(__file__).resolve().parents[1]
    exe_name = f"{bin_name}.exe" if os.name == "nt" else bin_name
    for candidate in (
        crate_dir / "target" / "release" / exe_name,
        crate_dir / "target" / "debug" / exe_name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            os.execvp(str(candidate), [str(candidate), *sys.argv[1:]])

    command = [
        "cargo",
        "run",
        "--quiet",
        "--manifest-path",
        str(crate_dir / "Cargo.toml"),
        "--bin",
        bin_name,
        "--",
    ]
    os.execvp(command[0], [*command, *sys.argv[1:]])
