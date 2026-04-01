#!/usr/bin/env python3
"""Back up and optionally wipe the visible TI-Nspire filesystem via n-link."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKUP_ROOT = REPO_ROOT / "ti-nspire-transfer" / "backups"
DEFAULT_NLINK = REPO_ROOT / "ti-nspire-transfer" / "work" / "vendor" / "n-link" / "macos" / "n-link"


@dataclass(frozen=True)
class RemoteTree:
    directories: list[str]
    files: list[str]


class NLinkError(RuntimeError):
    pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ti_nspire_backup.py",
        description="Back up the connected TI-Nspire and optionally wipe the visible file tree.",
    )
    parser.add_argument(
        "--nlink",
        type=Path,
        default=DEFAULT_NLINK,
        help="Path to the patched n-link binary.",
    )
    parser.add_argument(
        "--backup-root",
        type=Path,
        default=DEFAULT_BACKUP_ROOT,
        help="Directory that will store timestamped calculator backups.",
    )
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="Delete the backed-up files and directories from the calculator after download.",
    )
    return parser.parse_args(argv)


def iso_utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def render_command(argv: Sequence[str], cwd: Path | None = None) -> str:
    command = shlex.join([str(item) for item in argv])
    if cwd is None:
        return command
    return f"(cd {shlex.quote(str(cwd))} && {command})"


def ensure_nlink(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise SystemExit(f"n-link executable not found: {resolved}")
    return resolved


def run_nlink(nlink: Path, argv: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run([str(nlink), *argv], cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit(f"Unable to execute n-link at {nlink}: {exc}") from exc


def assert_ok(result: subprocess.CompletedProcess[str], *, allow_missing: bool = False) -> None:
    stderr = result.stderr.strip()
    if "Couldn't find any device" in stderr:
        raise NLinkError("No TI-Nspire device was detected by n-link.")
    if allow_missing and "Failed to list directory" in stderr:
        return
    if stderr:
        raise NLinkError(stderr)


def remote_join(parent: str, name: str) -> str:
    if parent in {"", "/"}:
        return name
    return f"{parent}/{name}"


def list_dir(nlink: Path, remote_dir: str) -> list[tuple[str, bool]]:
    result = run_nlink(nlink, ["ls", remote_dir])
    assert_ok(result)
    entries: list[tuple[str, bool]] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        is_dir = line.endswith("/")
        name = line[:-1] if is_dir else line
        entries.append((name, is_dir))
    return entries


def walk_tree(nlink: Path, remote_dir: str = "/") -> RemoteTree:
    directories: list[str] = []
    files: list[str] = []
    for name, is_dir in list_dir(nlink, remote_dir):
        child = remote_join(remote_dir, name)
        if is_dir:
            directories.append(child)
            subtree = walk_tree(nlink, child)
            directories.extend(subtree.directories)
            files.extend(subtree.files)
        else:
            files.append(child)
    return RemoteTree(directories=directories, files=files)


def download_file(nlink: Path, remote_path: str, backup_dir: Path) -> None:
    remote = PurePosixPath(remote_path)
    local_dir = backup_dir / remote.parent.as_posix()
    local_dir.mkdir(parents=True, exist_ok=True)
    print(render_command([nlink, "download", remote_path, "."], cwd=local_dir))
    result = run_nlink(nlink, ["download", remote_path, "."], cwd=local_dir)
    assert_ok(result)


def backup_tree(nlink: Path, backup_root: Path) -> tuple[Path, RemoteTree]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_dir = backup_root.expanduser().resolve() / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    tree = walk_tree(nlink, "/")
    for remote_path in tree.files:
        download_file(nlink, remote_path, backup_dir)

    manifest = {
        "generated_at": iso_utc_now(),
        "files": tree.files,
        "directories": tree.directories,
    }
    (backup_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return backup_dir, tree


def wipe_tree(nlink: Path, tree: RemoteTree) -> None:
    for remote_path in tree.files:
        print(render_command([nlink, "rm", remote_path]))
        result = run_nlink(nlink, ["rm", remote_path])
        assert_ok(result)

    for remote_path in sorted(tree.directories, key=lambda item: len(PurePosixPath(item).parts), reverse=True):
        print(render_command([nlink, "rmdir", remote_path]))
        result = run_nlink(nlink, ["rmdir", remote_path])
        assert_ok(result)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    nlink = ensure_nlink(args.nlink)
    backup_dir, tree = backup_tree(nlink, args.backup_root)
    print(f"Backup written: {backup_dir}")
    print(f"Backed up {len(tree.files)} files and {len(tree.directories)} directories.")
    if args.wipe:
        wipe_tree(nlink, tree)
        print("Visible calculator files and directories removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
