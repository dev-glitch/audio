#!/usr/bin/env python3
"""
Download a small, license-filtered subset of FSD50K from the Hugging Face mirror.

Why this exists:
- We want a few specific human-sound classes (e.g. Whispering/Sigh/Gasp) for training
  custom YAMNet embedding heads, without downloading the full dataset.
- The official FSD50K audio release is large; this script streams only what we need.

Outputs (by default):
  ../data/fsd50k_subset/<label>/{train,val}/*.wav

Notes:
- This script filters clip licenses to CC0 and CC-BY (any version), excluding NC/SA/sampling+.
- Audio is decoded via `datasets` (ffmpeg-backed) and re-saved as 16kHz mono WAV (PCM16).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf
from datasets import load_dataset
from scipy import signal

HF_DATASET = "philgzl/fsd50k"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"

TARGET_SR = 16000


@dataclass
class DownloadConfig:
    out_root: Path
    cache_root: Path
    labels: str
    max_per_label: int
    max_duration_sec: float
    val_ratio_eval: float
    streaming: bool
    seed: int
    wanted_labels: Set[str]

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> DownloadConfig:
        wanted_labels = {s.strip() for s in args.labels.split(",") if s.strip()}
        return cls(
            out_root=args.out_root,
            cache_root=args.cache_root,
            labels=args.labels,
            max_per_label=args.max_per_label,
            max_duration_sec=args.max_duration_sec,
            val_ratio_eval=args.val_ratio_eval,
            streaming=args.streaming,
            seed=args.seed,
            wanted_labels=wanted_labels,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("../data/fsd50k_subset"),
        help="Output root for the subset (created if missing).",
    )
    p.add_argument(
        "--cache-root",
        type=Path,
        default=Path("../data/fsd50k_cache"),
        help="Cache dir for ground_truth/metadata CSV+JSON (created if missing).",
    )
    p.add_argument(
        "--labels",
        type=str,
        default="Whispering,Sigh,Gasp",
        help="Comma-separated FSD50K class labels to download (must match dev/eval CSV label strings).",
    )
    p.add_argument(
        "--max-per-label",
        type=int,
        default=10_000,
        help="Max clips per label to export (after license filtering).",
    )
    p.add_argument(
        "--max-duration-sec",
        type=float,
        default=4.0,
        help="If a clip is longer than this, randomly crop to this duration to limit patch explosion.",
    )
    p.add_argument(
        "--val-ratio-eval",
        type=float,
        default=0.15,
        help="When using eval split (no official train/val), hold out this fraction as val via stable hashing.",
    )
    p.add_argument(
        "--streaming",
        action="store_true",
        help="Use HF streaming mode (lower disk, slower). "
             "Default downloads parquet shards to cache_dir for faster random access.",
    )
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def normalize_label(s: str) -> str:
    # Lowercase and replace non-alnum with underscores for folder names.
    out = []
    prev_us = False
    for ch in s.strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_us = False
        else:
            if not prev_us:
                out.append("_")
                prev_us = True
    norm = "".join(out).strip("_")
    return norm


def ok_license(license_url: Optional[str]) -> bool:
    if not license_url:
        return False
    u = license_url.lower()
    if "creativecommons.org/publicdomain/zero" in u:
        return True
    if "creativecommons.org/licenses/by/" in u and "by-nc" not in u and "by-sa" not in u:
        return True
    return False


def stable_val_split(key: str, val_ratio: float) -> str:
    import hashlib

    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    value = int(h[:8], 16) / 0xFFFFFFFF
    return "val" if value < val_ratio else "train"


def ensure_hf_file(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    # Use curl if available (it is usually present); fall back to requests.
    import subprocess

    try:
        subprocess.run(["curl", "-L", "-m", "120", "-o", str(path), url], check=True)
        return
    except Exception:
        pass

    import requests

    r = requests.get(url, timeout=120)
    r.raise_for_status()
    path.write_bytes(r.content)


def load_split_tables(cache_root: Path) -> Tuple[List[dict], List[dict], Dict[str, dict], Dict[str, dict]]:
    dev_csv = cache_root / "ground_truth" / "dev.csv"
    eval_csv = cache_root / "ground_truth" / "eval.csv"
    dev_meta = cache_root / "metadata" / "dev_clips_info_FSD50K.json"
    eval_meta = cache_root / "metadata" / "eval_clips_info_FSD50K.json"

    ensure_hf_file(f"{HF_BASE}/ground_truth/dev.csv", dev_csv)
    ensure_hf_file(f"{HF_BASE}/ground_truth/eval.csv", eval_csv)
    ensure_hf_file(f"{HF_BASE}/metadata/dev_clips_info_FSD50K.json", dev_meta)
    ensure_hf_file(f"{HF_BASE}/metadata/eval_clips_info_FSD50K.json", eval_meta)

    def read_csv(path: Path) -> List[dict]:
        with path.open(newline="") as f:
            r = csv.DictReader(f)
            return list(r)

    dev_rows = read_csv(dev_csv)
    eval_rows = read_csv(eval_csv)
    dev_meta_map = json.loads(dev_meta.read_text())
    eval_meta_map = json.loads(eval_meta.read_text())
    return dev_rows, eval_rows, dev_meta_map, eval_meta_map


def build_wanted_maps(
    dev_rows: List[dict],
    eval_rows: List[dict],
    dev_meta: Dict[str, dict],
    eval_meta: Dict[str, dict],
    config: DownloadConfig,
) -> Tuple[Dict[str, Tuple[str, str, str]], Dict[str, Tuple[str, str, str]]]:
    """
    Returns:
      wanted_dev: name -> (norm_label, split, fname)
      wanted_eval: name -> (norm_label, split, fname)
    """
    rng = random.Random(config.seed)

    per_label_dev: Dict[str, List[Tuple[str, str]]] = {lab: [] for lab in config.wanted_labels}
    per_label_eval: Dict[str, List[Tuple[str, str]]] = {lab: [] for lab in config.wanted_labels}

    for row in dev_rows:
        fname = row["fname"]
        license_url = dev_meta.get(fname, {}).get("license")
        if not ok_license(license_url):
            continue
        labels = {s.strip() for s in row["labels"].split(",") if s.strip()}
        hit = labels & config.wanted_labels
        if not hit:
            continue
        split = row.get("split", "train")
        for lab in hit:
            per_label_dev[lab].append((fname, split))

    for row in eval_rows:
        fname = row["fname"]
        license_url = eval_meta.get(fname, {}).get("license")
        if not ok_license(license_url):
            continue
        labels = {s.strip() for s in row["labels"].split(",") if s.strip()}
        hit = labels & config.wanted_labels
        if not hit:
            continue
        split = stable_val_split(fname, config.val_ratio_eval)
        for lab in hit:
            per_label_eval[lab].append((fname, split))

    # Sample / cap deterministically.
    wanted_dev: Dict[str, Tuple[str, str, str]] = {}
    wanted_eval: Dict[str, Tuple[str, str, str]] = {}

    for lab in sorted(config.wanted_labels):
        items = per_label_dev[lab]
        rng.shuffle(items)
        items = items[: config.max_per_label]
        for fname, split in items:
            name = f"dev_audio/{fname}_0.ogg"
            wanted_dev[name] = (normalize_label(lab), split, fname)

    for lab in sorted(config.wanted_labels):
        items = per_label_eval[lab]
        rng.shuffle(items)
        items = items[: config.max_per_label]
        for fname, split in items:
            name = f"eval_audio/{fname}_0.ogg"
            wanted_eval[name] = (normalize_label(lab), split, fname)

    return wanted_dev, wanted_eval


def crop_audio(x: np.ndarray, sr: int, max_dur_sec: float, rng: random.Random) -> np.ndarray:
    if max_dur_sec <= 0:
        return x
    max_len = int(max_dur_sec * sr)
    if len(x) <= max_len:
        return x
    start = rng.randint(0, len(x) - max_len)
    return x[start : start + max_len]


def to_wav_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim != 1:
        x = np.mean(x, axis=-1)
    if sr != TARGET_SR:
        x = signal.resample_poly(x, TARGET_SR, sr).astype(np.float32)
    # Clamp (datasets decoding can produce tiny overshoots)
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    return x


def export_split(
    split_name: str,
    wanted: Dict[str, Tuple[str, str, str]],
    cache_dir: Path,
    seed_offset: int,
    config: DownloadConfig,
) -> List[dict]:
    if not wanted:
        return []

    rng = random.Random(config.seed + seed_offset)
    config.out_root.mkdir(parents=True, exist_ok=True)

    remaining = dict(wanted)  # name -> (label, split, fname)
    manifest: List[dict] = []

    if config.streaming:
        ds = load_dataset(HF_DATASET, split=split_name, streaming=True)
        it: Iterable[dict] = ds
        for ex in it:
            name = ex["name"]
            info = remaining.pop(name, None)
            if info is None:
                continue
            manifest.append(_export_one(ex, split_name, info, config.out_root, config.max_duration_sec, rng))
            if len(manifest) % 25 == 0:
                print(f"{split_name}: exported {len(manifest)} clips...")
            if not remaining:
                break
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset(HF_DATASET, split=split_name, cache_dir=str(cache_dir))
        # Index names for fast lookup.
        name_to_idx: Dict[str, int] = {}
        for idx, name in enumerate(ds["name"]):
            name_to_idx[name] = idx
        for wanted_name, info in list(remaining.items()):
            idx = name_to_idx.get(wanted_name)
            if idx is None:
                continue
            ex = ds[int(idx)]
            manifest.append(_export_one(ex, split_name, info, config.out_root, config.max_duration_sec, rng))
            remaining.pop(wanted_name, None)
            if len(manifest) % 25 == 0:
                print(f"{split_name}: exported {len(manifest)} clips...")

    if remaining:
        missing = len(remaining)
        print(f"warning: {missing} wanted items not found in HF split '{split_name}' (name mismatch?)")

    return manifest


def _export_one(
    ex: dict,
    split_name: str,
    info: Tuple[str, str, str],
    out_root: Path,
    max_duration_sec: float,
    rng: random.Random,
) -> dict:
    norm_label, split, fname = info
    audio = ex["audio"]
    arr = np.asarray(audio["array"], dtype=np.float32)
    sr = int(audio["sampling_rate"])

    arr = crop_audio(arr, sr, max_duration_sec, rng)
    wav = to_wav_16k(arr, sr)

    out_dir = out_root / norm_label / ("val" if split == "val" else "train")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}_{fname}.wav"
    sf.write(out_path, wav, TARGET_SR, subtype="PCM_16")

    return {
        "source_split": split_name,
        "name": ex["name"],
        "fname": fname,
        "label": norm_label,
        "split": split,
        "out_path": str(out_path),
    }


def main() -> None:
    args = parse_args()
    config = DownloadConfig.from_args(args)

    dev_rows, eval_rows, dev_meta, eval_meta = load_split_tables(config.cache_root)
    wanted_dev, wanted_eval = build_wanted_maps(
        dev_rows=dev_rows,
        eval_rows=eval_rows,
        dev_meta=dev_meta,
        eval_meta=eval_meta,
        config=config,
    )

    print("wanted counts:")
    for lab in sorted(config.wanted_labels):
        norm = normalize_label(lab)
        dev_n = sum(1 for v in wanted_dev.values() if v[0] == norm)
        eval_n = sum(1 for v in wanted_eval.values() if v[0] == norm)
        print(f"  {lab} -> {norm}: dev={dev_n} eval={eval_n}")

    cache_dir = config.cache_root / "hf_datasets_cache"
    manifest: List[dict] = []
    manifest += export_split(
        split_name="dev",
        wanted=wanted_dev,
        cache_dir=cache_dir,
        seed_offset=0,
        config=config,
    )
    manifest += export_split(
        split_name="eval",
        wanted=wanted_eval,
        cache_dir=cache_dir,
        seed_offset=1,
        config=config,
    )

    config.out_root.mkdir(parents=True, exist_ok=True)
    (config.out_root / "MANIFEST.json").write_text(json.dumps({"entries": manifest}, indent=2))
    print(f"wrote manifest: {config.out_root / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
