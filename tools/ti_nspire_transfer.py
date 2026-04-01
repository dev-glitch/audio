#!/usr/bin/env python3
"""Stage Ndless and third-party TI-Nspire payloads for n-link transfers.

The helper keeps the workflow deterministic:
- map the calculator OS to the right Ndless release and installer
- cache the Ndless release bundle under ti-nspire-transfer/work/vendor
- stage uploadable files in flat local folders
- rename third-party payloads so the final file name ends in .tns
- invoke n-link's CLI and verify the resulting remote folder contents

The CLI intentionally does not trust n-link's process exit code because the
current n-link CLI reports transfer errors on stderr but still exits 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_ROOT = REPO_ROOT / "ti-nspire-transfer" / "work"
DEFAULT_NLINK = "n-link"
NDLESS_RELEASE_API = "https://api.github.com/repos/ndless-nspire/Ndless/releases/tags/{tag}"
NDLESS_RELEASE_DOWNLOAD = (
    "https://github.com/ndless-nspire/Ndless/releases/download/{tag}/{asset}"
)
DEFAULT_UPLOAD_BATCH_SIZE = 20
RETRY_ATTEMPTS = 5
RETRY_DELAY_SEC = 0.35


@dataclass(frozen=True)
class NdlessSpec:
    calc_os: str
    release_tag: str
    release_asset: str
    installer_name: str
    resources_name: str = "ndless_resources.tns"
    install_instruction: str = ""
    retry_instruction: str = "If it fails or reboots early, try again once."
    boot1_instruction: str | None = None

    @property
    def release_download_url(self) -> str:
        return NDLESS_RELEASE_DOWNLOAD.format(tag=self.release_tag, asset=self.release_asset)


@dataclass(frozen=True)
class StagedFile:
    kind: str
    source_path: Path
    relative_path: str
    staged_name: str
    staged_path: Path
    remote_dir: str


@dataclass(frozen=True)
class RemoteListing:
    exists: bool
    names: list[str]
    stdout: str
    stderr: str


@dataclass
class TransferPlan:
    spec: NdlessSpec
    stage_root: Path
    vendor_dir: Path
    stage_ndless_dir: Path
    stage_apps_dir: Path
    ndless_archive: Path
    ndless_files: list[StagedFile]
    app_files: list[StagedFile]
    app_batches: list[list[StagedFile]]
    source_dir: Path | None
    nlink: str
    dest_root: str
    apps_root: str


NDLESS_SPECS: dict[str, NdlessSpec] = {
    "6.2.0.333": NdlessSpec(
        calc_os="6.2.0.333",
        release_tag="r2021",
        release_asset="ndless-r2021.zip",
        installer_name="ndless_installer_4.5.5-6.2.0.tns",
        install_instruction="Press any alphanumeric key, then wait for the install/reboot cycle.",
    ),
    "4.5.5.79": NdlessSpec(
        calc_os="4.5.5.79",
        release_tag="r2021",
        release_asset="ndless-r2021.zip",
        installer_name="ndless_installer_4.5.5-6.2.0.tns",
        install_instruction="Press the boot1 key that matches your calculator, then wait.",
        boot1_instruction="Confirm your boot1 version first: Home -> Settings -> Status -> About.",
    ),
    "5.2.0.771": NdlessSpec(
        calc_os="5.2.0.771",
        release_tag="r2021",
        release_asset="ndless-r2021.zip",
        installer_name="ndless_installer_5.2.0-5.3.0.tns",
        install_instruction="Open the installer and wait for it to finish.",
    ),
    "5.3.0.564": NdlessSpec(
        calc_os="5.3.0.564",
        release_tag="r2021",
        release_asset="ndless-r2021.zip",
        installer_name="ndless_installer_5.2.0-5.3.0.tns",
        install_instruction="Open the installer and wait for it to finish.",
    ),
}


class NLinkError(RuntimeError):
    pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ti_nspire_transfer.py",
        description=(
            "Stage Ndless and third-party TI-Nspire payloads, then transfer them "
            "via n-link."
        ),
        epilog=(
            "See ti-nspire-transfer/README.md for Linux setup commands and the "
            "physical post-install checklist."
        ),
    )
    parser.add_argument("--calc-os", required=True, help="TI-Nspire OS version, e.g. 6.2.0.333")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Recursively scan this directory for third-party payloads to rename and upload.",
    )
    parser.add_argument(
        "--stage-root",
        type=Path,
        default=DEFAULT_STAGE_ROOT,
        help="Workspace root for cached downloads, staged uploads, and manifests.",
    )
    parser.add_argument(
        "--nlink",
        default=DEFAULT_NLINK,
        help="Path to n-link (AppImage, installed binary, or local build).",
    )
    parser.add_argument(
        "--dest-root",
        default="ndless",
        help="Remote folder for Ndless files on the calculator.",
    )
    parser.add_argument(
        "--apps-root",
        default="apps",
        help="Remote folder for staged third-party .tns payloads.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_UPLOAD_BATCH_SIZE,
        help="Maximum number of app payloads per n-link upload invocation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the staging plan and n-link commands without downloading or transferring.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download Ndless and stage local uploads, but stop before any calculator transfer.",
    )
    return parser.parse_args(argv)


def resolve_spec(calc_os: str) -> NdlessSpec:
    calc_os = calc_os.strip()
    spec = NDLESS_SPECS.get(calc_os)
    if spec is None:
        supported = ", ".join(sorted(NDLESS_SPECS))
        raise SystemExit(f"Unsupported TI-Nspire OS version: {calc_os}. Supported versions: {supported}")
    return spec


def iso_utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def render_command(argv: Sequence[str], cwd: Path | None = None) -> str:
    command = shlex.join([str(item) for item in argv])
    if cwd is None:
        return command
    return f"(cd {shlex.quote(str(cwd))} && {command})"


def normalize_component(component: str) -> str:
    normalized = unicodedata.normalize("NFKD", component).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "item"


def slugify_relative_parent(relative_path: Path) -> str:
    parts = [normalize_component(part) for part in relative_path.parts if part not in {"", "."}]
    if not parts:
        return "root"
    return "__".join(parts)


def is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def scan_source_files(source_dir: Path, stage_root: Path) -> list[Path]:
    source_dir = source_dir.expanduser().resolve()
    stage_root = stage_root.expanduser().resolve()
    files: list[Path] = []

    for root, dirs, filenames in os.walk(source_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        root_path = Path(root)
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            candidate = root_path / filename
            if not candidate.is_file():
                continue
            if is_under(candidate, stage_root):
                continue
            files.append(candidate)

    files.sort(key=lambda path: (len(path.relative_to(source_dir).parts), str(path.relative_to(source_dir))))
    return files


def choose_staged_name(relative_path: Path, used_names: set[str]) -> str:
    base_name = relative_path.name
    candidate = base_name if base_name.endswith(".tns") else f"{base_name}.tns"
    if candidate not in used_names:
        return candidate

    root = candidate[:-4]  # Preserve the original stem and append a slug before the final .tns suffix.
    slug = slugify_relative_parent(relative_path.parent)
    disambiguated = f"{root}__{slug}.tns"
    counter = 2
    while disambiguated in used_names:
        disambiguated = f"{root}__{slug}__{counter}.tns"
        counter += 1
    return disambiguated


def chunked(items: Sequence[StagedFile], size: int) -> list[list[StagedFile]]:
    if size <= 0:
        raise SystemExit("--batch-size must be greater than zero")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def plan_source_uploads(source_dir: Path, stage_apps_dir: Path, stage_root: Path) -> list[StagedFile]:
    source_dir = source_dir.expanduser().resolve()
    stage_apps_dir = stage_apps_dir.expanduser().resolve()

    used_names: set[str] = set()
    plans: list[StagedFile] = []
    for source_path in scan_source_files(source_dir, stage_root):
        relative_path = source_path.relative_to(source_dir)
        staged_name = choose_staged_name(relative_path, used_names)
        used_names.add(staged_name)
        plans.append(
            StagedFile(
                kind="app",
                source_path=source_path,
                relative_path=str(relative_path),
                staged_name=staged_name,
                staged_path=stage_apps_dir / staged_name,
                remote_dir="apps",
            )
        )
    return plans


def extract_zip_member(zip_path: Path, member_name: str, output_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        exact_matches = [info for info in archive.infolist() if info.filename.rstrip("/") == member_name]
        if len(exact_matches) == 1:
            chosen = exact_matches[0]
        else:
            basename_matches = [
                info for info in archive.infolist() if not info.is_dir() and Path(info.filename).name == member_name
            ]
            if len(basename_matches) == 0:
                raise RuntimeError(f"{member_name} was not found inside {zip_path.name}")
            if len(basename_matches) > 1:
                raise RuntimeError(f"{member_name} was found more than once inside {zip_path.name}")
            chosen = basename_matches[0]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(chosen) as src, output_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def download_file(url: str, destination: Path, expected_digest: str | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    hasher = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "ti-nspire-transfer/1.0"})

    try:
        with urllib.request.urlopen(request) as response, tmp_path.open("wb") as dst:
            while True:
                chunk = response.read(1024 * 64)
                if not chunk:
                    break
                dst.write(chunk)
                hasher.update(chunk)
        if expected_digest and hasher.hexdigest() != expected_digest:
            raise RuntimeError(
                f"Digest mismatch for {destination.name}: expected {expected_digest}, got {hasher.hexdigest()}"
            )
        tmp_path.replace(destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def fetch_release_asset(spec: NdlessSpec) -> tuple[str, str | None]:
    url = NDLESS_RELEASE_API.format(tag=spec.release_tag)
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "ti-nspire-transfer/1.0"},
    )
    with urllib.request.urlopen(request) as response:
        release = json.loads(response.read().decode("utf-8"))

    for asset in release.get("assets", []):
        if asset.get("name") == spec.release_asset:
            digest = asset.get("digest")
            if digest and digest.startswith("sha256:"):
                digest = digest.split(":", 1)[1]
            return asset["browser_download_url"], digest

    raise RuntimeError(f"Asset {spec.release_asset} was not present in the {spec.release_tag} release")


def ensure_ndless_bundle(spec: NdlessSpec, vendor_dir: Path) -> tuple[Path, Path, Path]:
    vendor_dir = vendor_dir.expanduser().resolve()
    bundle_zip = vendor_dir / spec.release_asset
    installer_path = vendor_dir / spec.installer_name
    resources_path = vendor_dir / spec.resources_name

    if not bundle_zip.exists() or not (installer_path.exists() and resources_path.exists()):
        try:
            download_url, digest = fetch_release_asset(spec)
        except Exception:
            # Fallback to the known browser download URL if the GitHub API is unavailable.
            download_url, digest = spec.release_download_url, None

        if not bundle_zip.exists():
            print(f"Downloading Ndless bundle: {download_url}")
            download_file(download_url, bundle_zip, digest)
        elif digest:
            current = hashlib.sha256(bundle_zip.read_bytes()).hexdigest()
            if current != digest:
                print("Cached Ndless bundle checksum mismatch; re-downloading.")
                download_file(download_url, bundle_zip, digest)

    if not installer_path.exists():
        extract_zip_member(bundle_zip, spec.installer_name, installer_path)
    if not resources_path.exists():
        extract_zip_member(bundle_zip, spec.resources_name, resources_path)

    return bundle_zip, installer_path, resources_path


def ensure_local_stage_file(source_path: Path, staged_path: Path) -> None:
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = staged_path.with_suffix(staged_path.suffix + ".tmp")
    shutil.copyfile(source_path, tmp_path)
    tmp_path.chmod(stat.S_IMODE(source_path.stat().st_mode) | stat.S_IWUSR)
    tmp_path.replace(staged_path)


def build_transfer_plan(args: argparse.Namespace, spec: NdlessSpec) -> TransferPlan:
    stage_root = args.stage_root.expanduser().resolve()
    vendor_dir = stage_root / "vendor" / "ndless" / spec.release_tag
    stage_ndless_dir = stage_root / "stage" / "ndless"
    stage_apps_dir = stage_root / "stage" / "apps"
    ndless_archive = vendor_dir / spec.release_asset

    app_files: list[StagedFile] = []
    if args.source_dir is not None:
        app_files = plan_source_uploads(args.source_dir, stage_apps_dir, stage_root)

    ndless_files = [
        StagedFile(
            kind="ndless",
            source_path=vendor_dir / spec.installer_name,
            relative_path=spec.installer_name,
            staged_name=spec.installer_name,
            staged_path=stage_ndless_dir / spec.installer_name,
            remote_dir=args.dest_root,
        ),
        StagedFile(
            kind="ndless",
            source_path=vendor_dir / spec.resources_name,
            relative_path=spec.resources_name,
            staged_name=spec.resources_name,
            staged_path=stage_ndless_dir / spec.resources_name,
            remote_dir=args.dest_root,
        ),
    ]

    app_batches = chunked(app_files, args.batch_size) if app_files else []
    return TransferPlan(
        spec=spec,
        stage_root=stage_root,
        vendor_dir=vendor_dir,
        stage_ndless_dir=stage_ndless_dir,
        stage_apps_dir=stage_apps_dir,
        ndless_archive=ndless_archive,
        ndless_files=ndless_files,
        app_files=app_files,
        app_batches=app_batches,
        source_dir=args.source_dir.expanduser().resolve() if args.source_dir else None,
        nlink=args.nlink,
        dest_root=args.dest_root,
        apps_root=args.apps_root,
    )


def write_manifest(plan: TransferPlan) -> Path:
    manifest_dir = plan.stage_root / "manifests"
    manifest_path = manifest_dir / "transfer_manifest.json"
    write_json(
        manifest_path,
        {
            "generated_at": iso_utc_now(),
            "calc_os": plan.spec.calc_os,
            "ndless": {
                "release_tag": plan.spec.release_tag,
                "release_asset": plan.spec.release_asset,
                "installer_name": plan.spec.installer_name,
                "resources_name": plan.spec.resources_name,
                "install_instruction": plan.spec.install_instruction,
                "boot1_instruction": plan.spec.boot1_instruction,
            },
            "source_dir": str(plan.source_dir) if plan.source_dir else None,
            "stage_root": str(plan.stage_root),
            "vendor_dir": str(plan.vendor_dir),
            "stage_ndless_dir": str(plan.stage_ndless_dir),
            "stage_apps_dir": str(plan.stage_apps_dir),
            "ndless_archive": str(plan.ndless_archive),
            "ndless_files": [
                {
                    "kind": item.kind,
                    "source_path": str(item.source_path),
                    "relative_path": item.relative_path,
                    "staged_name": item.staged_name,
                    "staged_path": str(item.staged_path),
                    "remote_dir": item.remote_dir,
                }
                for item in plan.ndless_files
            ],
            "app_files": [
                {
                    "kind": item.kind,
                    "source_path": str(item.source_path),
                    "relative_path": item.relative_path,
                    "staged_name": item.staged_name,
                    "staged_path": str(item.staged_path),
                    "remote_dir": item.remote_dir,
                }
                for item in plan.app_files
            ],
            "app_batches": [
                {
                    "batch_index": index,
                    "remote_dir": plan.apps_root,
                    "files": [item.staged_name for item in batch],
                }
                for index, batch in enumerate(plan.app_batches, start=1)
            ],
        },
    )
    return manifest_path


def ensure_nlink_executable(nlink: str) -> str:
    if os.sep in nlink or (os.altsep and os.altsep in nlink):
        resolved = Path(nlink).expanduser().resolve()
        if not resolved.exists():
            raise SystemExit(f"n-link executable not found: {resolved}")
        return str(resolved)

    resolved = shutil.which(nlink)
    if resolved:
        return resolved
    raise SystemExit(f"n-link executable not found on PATH: {nlink}")


def run_nlink(nlink: str, argv: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    command = [nlink, *argv]
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit(f"Unable to execute n-link at {nlink}: {exc}") from exc


def parse_ls_output(stdout: str) -> list[str]:
    entries: list[str] = []
    for line in stdout.splitlines():
        entry = line.strip()
        if not entry:
            continue
        if entry.endswith("/"):
            entry = entry[:-1]
        entries.append(entry)
    return entries


def list_remote_dir(nlink: str, remote_dir: str) -> RemoteListing:
    result = run_nlink(nlink, ["ls", remote_dir])
    stderr = result.stderr.strip()
    stdout = result.stdout.strip()
    if "Couldn't find any device" in stderr:
        raise NLinkError("No TI-Nspire device was detected by n-link.")
    exists = "Failed to list directory" not in stderr
    names = parse_ls_output(stdout) if exists else []
    return RemoteListing(exists=exists, names=names, stdout=stdout, stderr=stderr)


def ensure_remote_dir(nlink: str, remote_dir: str, verbose: bool = True) -> None:
    listing = list_remote_dir(nlink, remote_dir)
    if listing.exists:
        if verbose:
            print(f"Remote folder already exists: {remote_dir}")
        return

    if verbose:
        print(f"Creating remote folder: {remote_dir}")
    run_nlink(nlink, ["mkdir", remote_dir])

    for _ in range(RETRY_ATTEMPTS):
        listing = list_remote_dir(nlink, remote_dir)
        if listing.exists:
            return
        time.sleep(RETRY_DELAY_SEC)

    raise NLinkError(
        f"Failed to create or list remote folder {remote_dir}. Last stderr: {listing.stderr or '<empty>'}"
    )


def verify_remote_names(nlink: str, remote_dir: str, expected_names: Sequence[str]) -> list[str]:
    expected = {name for name in expected_names}
    last_listing: RemoteListing | None = None
    for _ in range(RETRY_ATTEMPTS):
        listing = list_remote_dir(nlink, remote_dir)
        last_listing = listing
        if listing.exists and expected.issubset(set(listing.names)):
            return listing.names
        time.sleep(RETRY_DELAY_SEC)

    assert last_listing is not None
    missing = sorted(expected - set(last_listing.names))
    raise NLinkError(
        f"Remote folder {remote_dir} is missing expected files: {', '.join(missing)}. "
        f"Current listing: {', '.join(last_listing.names) or '<empty>'}. "
        f"Last stderr: {last_listing.stderr or '<empty>'}"
    )


def upload_batch(nlink: str, batch: Sequence[StagedFile], cwd: Path, remote_dir: str) -> None:
    expected_names = [item.staged_name for item in batch]
    command = ["upload", *expected_names, remote_dir]
    print(render_command([nlink, *command], cwd=cwd))
    run_nlink(nlink, command, cwd=cwd)
    verify_remote_names(nlink, remote_dir, expected_names)


def stage_ndless_files(plan: TransferPlan) -> None:
    _bundle_zip, installer_source, resources_source = ensure_ndless_bundle(plan.spec, plan.vendor_dir)
    ensure_local_stage_file(installer_source, plan.ndless_files[0].staged_path)
    ensure_local_stage_file(resources_source, plan.ndless_files[1].staged_path)


def stage_app_files(plan: TransferPlan) -> None:
    for item in plan.app_files:
        ensure_local_stage_file(item.source_path, item.staged_path)


def emit_staging_summary(plan: TransferPlan) -> None:
    print(f"Ndless release: {plan.spec.release_tag} for OS {plan.spec.calc_os}")
    print(f"Ndless installer: {plan.spec.installer_name}")
    print(f"Ndless resources: {plan.spec.resources_name}")
    print(f"Workspace: {plan.stage_root}")
    print(f"Staged Ndless folder: {plan.stage_ndless_dir}")
    if plan.source_dir is not None:
        print(f"Source folder: {plan.source_dir}")
        print(f"Staged apps folder: {plan.stage_apps_dir}")

    if plan.app_files:
        print("Planned app renames:")
        for item in plan.app_files:
            print(f"  {item.relative_path} -> {item.staged_name}")
    else:
        print("No third-party app payloads were discovered.")


def emit_dry_run_commands(plan: TransferPlan) -> None:
    print("Planned n-link commands:")
    print(render_command([plan.nlink, "mkdir", plan.dest_root]))
    print(render_command([plan.nlink, "upload", plan.ndless_files[0].staged_name, plan.ndless_files[1].staged_name, plan.dest_root], cwd=plan.stage_ndless_dir))
    print(render_command([plan.nlink, "ls", plan.dest_root]))
    if plan.source_dir is not None:
        print(render_command([plan.nlink, "mkdir", plan.apps_root]))
        for batch in plan.app_batches:
            print(render_command([plan.nlink, "upload", *[item.staged_name for item in batch], plan.apps_root], cwd=plan.stage_apps_dir))
        print(render_command([plan.nlink, "ls", plan.apps_root]))


def build_checklist(spec: NdlessSpec, dest_root: str, apps_root: str, has_apps: bool) -> list[str]:
    steps = [f"Confirm the handheld is on TI-Nspire OS {spec.calc_os}."]
    if spec.boot1_instruction:
        steps.append(spec.boot1_instruction)
    steps.append(f"Open the {dest_root} folder on the calculator.")
    steps.append(f"Launch {spec.installer_name}.")
    steps.append(spec.install_instruction)
    steps.append(spec.retry_instruction)
    steps.append(
        f"Keep {spec.resources_name} in the same folder; Ndless needs it for installation and uninstall."
    )
    if has_apps:
        steps.append(f"Open one renamed .tns file from {apps_root} to confirm the payload is recognized.")
    return steps


def print_checklist(spec: NdlessSpec, dest_root: str, apps_root: str, has_apps: bool) -> None:
    print("\nPhysical checklist:")
    for index, step in enumerate(build_checklist(spec, dest_root, apps_root, has_apps), start=1):
        print(f"{index}. {step}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be greater than zero")
    if args.dry_run and args.prepare_only:
        raise SystemExit("--dry-run cannot be combined with --prepare-only")
    spec = resolve_spec(args.calc_os)
    if not args.dry_run and not args.prepare_only:
        args.nlink = ensure_nlink_executable(args.nlink)

    plan = build_transfer_plan(args, spec)
    emit_staging_summary(plan)

    if args.dry_run:
        print("\nDry run only. No files were downloaded or transferred.")
        emit_dry_run_commands(plan)
        print_checklist(plan.spec, plan.dest_root, plan.apps_root, bool(plan.app_files))
        return 0

    plan.stage_root.mkdir(parents=True, exist_ok=True)
    plan.vendor_dir.mkdir(parents=True, exist_ok=True)
    plan.stage_ndless_dir.mkdir(parents=True, exist_ok=True)
    if plan.source_dir is not None:
        plan.stage_apps_dir.mkdir(parents=True, exist_ok=True)

    stage_ndless_files(plan)
    if plan.app_files:
        stage_app_files(plan)

    manifest_path = write_manifest(plan)
    print(f"Manifest written: {manifest_path}")

    if args.prepare_only:
        print("\nPrepare-only mode. Local files were staged, but no calculator transfer was attempted.")
        print_checklist(plan.spec, plan.dest_root, plan.apps_root, bool(plan.app_files))
        return 0

    ensure_remote_dir(plan.nlink, plan.dest_root)
    upload_batch(plan.nlink, plan.ndless_files, plan.stage_ndless_dir, plan.dest_root)
    print(f"Verified remote folder: {plan.dest_root}")

    if plan.source_dir is not None:
        ensure_remote_dir(plan.nlink, plan.apps_root)
    if plan.app_batches:
        for batch_index, batch in enumerate(plan.app_batches, start=1):
            print(f"Uploading app batch {batch_index}/{len(plan.app_batches)}")
            upload_batch(plan.nlink, batch, plan.stage_apps_dir, plan.apps_root)
    if plan.source_dir is not None:
        print(f"Verified remote folder: {plan.apps_root}")

    print_checklist(plan.spec, plan.dest_root, plan.apps_root, bool(plan.app_files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
