#!/usr/bin/env python3
"""
Train multiple binary custom heads from YAMNet features.

Data sources:
- ESC-50 (required)
- Mini Speech Commands (optional) for speech/talking coverage

Augmentations:
- waveform gain + shift + noise
- SpecAugment-style time/frequency masking
- optional positive mix with crackling_fire backgrounds
"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

SAMPLE_RATE = 16000
PATCH_SAMPLES = int(0.96 * SAMPLE_RATE)  # 15360
HOP_SAMPLES = int(0.48 * SAMPLE_RATE)  # 7680
WIN_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512
PATCH_FRAMES = 96
MEL_BANDS = 64
MEL_MIN_HZ = 125.0
MEL_MAX_HZ = 7500.0
LOG_OFFSET = 0.001

HARD_NEGATIVE_LABELS = {
    "crackling_fire",
    "siren",
    "engine",
    "helicopter",
    "chainsaw",
    "hand_saw",
    "vacuum_cleaner",
    "thunderstorm",
    "wind",
    "rain",
}

HEAD_DEFS = {
    "distress_proxy": {
        "positive_labels": ["crying_baby"],
        "class_names": ["background", "distress_proxy"],
        "use_speech_data": False,
    },
    "human_vocalization_strict": {
        "positive_labels": ["crying_baby", "laughing"],
        "class_names": ["background", "human_vocalization"],
        "use_speech_data": True,
    },
    "human_presence_nonresp": {
        "positive_labels": ["crying_baby", "laughing", "clapping", "footsteps"],
        "class_names": ["background", "human_presence_nonresp"],
        "use_speech_data": True,
    },
    "knock_tap_door": {
        "positive_labels": ["door_wood_knock", "door_wood_creaks"],
        "class_names": ["background", "knock_tap_door"],
        "use_speech_data": False,
    },
    "rescue_combined": {
        "positive_labels": [
            "speech",
            "mantra",
            "chant",
            "crying_baby",
            "laughing",
            "whispering",
            "sigh",
            "gasp",
            "door_wood_knock",
            "door_wood_creaks",
            "wood",
            "sawing",
            "hammer",
            "thump_and_thud",
            "scratching_performance_technique",
            "breathing",
            "sniff",
            "scratch",
            "stomach_rumble",
            "heart_sounds_heartbeat",
            "heart_murmur",
            "pulse",
            "throbbing",
            "clapping",
            "footsteps",
        ],
        "class_names": ["background", "rescue_combined"],
        "use_speech_data": True,
        # Additional YAMNet classes OR-ed at runtime for behavior cues not reliably present in local labels.
        # 36: Breathing
        # 41: Snort
        # 45: Sniff
        # 52: Stomach rumble
        # 59: Heart sounds, heartbeat
        # 60: Heart murmur
        # 210: Scratching (performance technique)
        # 360: Chopping (food)
        # 432: Chop
        # 499: Pulse
        # 516: Throbbing
        # 468: Scratch
        # 462: Whack, thwack
        "extra_yamnet_class_ids": [36, 41, 45, 52, 59, 60, 210, 360, 432, 462, 468, 499, 516],
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--esc50-root", type=Path, required=True)
    p.add_argument("--speech-root", type=Path, default=Path("../data/mini_speech_commands"))
    p.add_argument(
        "--extra-audio-root",
        type=Path,
        action="append",
        default=[],
        help="Optional extra labeled audio root(s) with layout: <root>/<label>/(train|val)/*.wav. "
        "Used for labels not present in ESC-50 (e.g., whispering/sigh/gasp).",
    )
    p.add_argument("--max-extra-files-per-label", type=int, default=250)
    p.add_argument("--model-onnx", type=Path, default=Path("../yamnet_with_embeddings.onnx"))
    p.add_argument(
        "--embed-batch-size",
        type=int,
        default=64,
        help="Batch size for ONNX embedding extraction. Larger is faster (less Python overhead) but uses more RAM.",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print progress every N mel patches enqueued during feature extraction (0 disables).",
    )
    p.add_argument("--output-dir", type=Path, default=Path("models"))
    p.add_argument(
        "--heads",
        type=str,
        default="distress_proxy,human_vocalization_strict,human_presence_nonresp,knock_tap_door,rescue_combined",
        help=f"Comma-separated head names. Available: {','.join(HEAD_DEFS.keys())}",
    )
    p.add_argument("--max-files-per-label", type=int, default=80)
    p.add_argument("--max-speech-files", type=int, default=1800)
    p.add_argument("--augment-copies", type=int, default=2)
    p.add_argument("--negative-ratio", type=float, default=1.8)
    p.add_argument("--hard-negative-boost", type=float, default=1.5)
    p.add_argument("--speech-val-ratio", type=float, default=0.15)
    p.add_argument("--mix-fire-aug", type=int, default=1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument(
        "--calibration",
        type=str,
        choices=["off", "platt"],
        default="platt",
        help="Probability calibration mode applied to head logits before threshold sweep/export.",
    )
    p.add_argument(
        "--threshold-objective",
        type=str,
        choices=["balanced_f1"],
        default="balanced_f1",
        help="Objective used for threshold recommendation.",
    )
    p.add_argument(
        "--threshold-grid-points",
        type=int,
        default=401,
        help="Number of candidate thresholds in [0,1] for recommendation sweep.",
    )
    p.add_argument(
        "--hysteresis-gap",
        type=float,
        default=0.12,
        help="Default gap for recommended off-threshold: off=max(0,on-gap).",
    )
    p.add_argument(
        "--ensemble-members",
        type=int,
        default=1,
        help="Number of logistic members to train per head. >1 exports binary_logreg_ensemble.",
    )
    p.add_argument(
        "--ensemble-seed-stride",
        type=int,
        default=997,
        help="Seed stride between ensemble members.",
    )
    p.add_argument(
        "--ensemble-bootstrap-ratio",
        type=float,
        default=1.0,
        help="Bootstrap sample ratio per member. 1.0 samples train size with replacement.",
    )
    p.add_argument(
        "--label-pack-config",
        type=Path,
        default=None,
        help="Optional JSON/YAML file with per-head positives/hard_negatives/aux_negatives overrides.",
    )
    return p.parse_args()


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_mel_filterbank():
    fft_bins = N_FFT // 2 + 1
    mel_min = hz_to_mel(MEL_MIN_HZ)
    mel_max = hz_to_mel(MEL_MAX_HZ)
    mel_points = np.linspace(mel_min, mel_max, MEL_BANDS + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, fft_bins)

    fb = np.zeros((MEL_BANDS, fft_bins), dtype=np.float32)
    for i in range(MEL_BANDS):
        low, center, high = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        left = (fft_freqs >= low) & (fft_freqs <= center)
        right = (fft_freqs > center) & (fft_freqs <= high)
        if center > low:
            fb[i, left] = (fft_freqs[left] - low) / (center - low)
        if high > center:
            fb[i, right] = (high - fft_freqs[right]) / (high - center)
    return fb


MEL_FILTERBANK = make_mel_filterbank()
WINDOW = np.hanning(WIN_LENGTH).astype(np.float32)


def load_audio(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = signal.resample_poly(x, SAMPLE_RATE, sr).astype(np.float32)
    return x.astype(np.float32)


def is_ignored_audio_path(path: Path) -> bool:
    if path.name.startswith(".") or path.name.startswith("._"):
        return True
    return any(part == "__MACOSX" for part in path.parts)


def patchify(x: np.ndarray) -> List[np.ndarray]:
    if len(x) < PATCH_SAMPLES:
        x = np.pad(x, (0, PATCH_SAMPLES - len(x)))
    patches = []
    for start in range(0, len(x) - PATCH_SAMPLES + 1, HOP_SAMPLES):
        patches.append(x[start : start + PATCH_SAMPLES])
    if not patches:
        patches.append(x[:PATCH_SAMPLES])
    return patches


def augment_waveform(x: np.ndarray, rng: random.Random) -> np.ndarray:
    y = x.copy()
    y *= rng.uniform(0.7, 1.2)

    shift = rng.randint(-1600, 1600)
    if shift > 0:
        y = np.pad(y, (shift, 0))[: len(x)]
    elif shift < 0:
        y = np.pad(y, (0, -shift))[-shift : -shift + len(x)]

    rms = np.sqrt(np.mean(y**2) + 1e-10)
    noise_std = rng.uniform(0.0, 0.06) * rms
    if noise_std > 0:
        y += np.random.normal(0.0, noise_std, size=y.shape).astype(np.float32)
    return y.astype(np.float32)


def to_log_mel(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - float(np.mean(x))

    spec = np.zeros((PATCH_FRAMES, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(PATCH_FRAMES):
        start = i * HOP_LENGTH
        frame = x[start : start + WIN_LENGTH]
        if len(frame) < WIN_LENGTH:
            frame = np.pad(frame, (0, WIN_LENGTH - len(frame)))
        frame = frame * WINDOW
        fft_in = np.zeros(N_FFT, dtype=np.float32)
        fft_in[:WIN_LENGTH] = frame
        spec[i] = np.abs(np.fft.rfft(fft_in))

    mel = np.dot(spec, MEL_FILTERBANK.T).astype(np.float32)
    return np.log(mel + LOG_OFFSET).astype(np.float32)


def augment_log_mel(mel: np.ndarray, rng: random.Random) -> np.ndarray:
    out = mel.copy()

    t_width = rng.randint(0, 16)
    if t_width > 0:
        t0 = rng.randint(0, max(0, PATCH_FRAMES - t_width))
        out[t0 : t0 + t_width, :] = out.mean()

    f_width = rng.randint(0, 8)
    if f_width > 0:
        f0 = rng.randint(0, max(0, MEL_BANDS - f_width))
        out[:, f0 : f0 + f_width] = out.mean()

    return out


def discover_model_outputs(sess: ort.InferenceSession) -> Tuple[str, str, int]:
    in_name = sess.get_inputs()[0].name
    outputs = sess.get_outputs()

    emb_name = None
    emb_dim = None
    score_name = outputs[0].name
    score_dim = outputs[0].shape[-1]

    for out in outputs:
        last_dim = out.shape[-1] if isinstance(out.shape[-1], int) else None
        if last_dim == 1024:
            emb_name = out.name
            emb_dim = 1024
        if last_dim == 521:
            score_name = out.name
            score_dim = 521

    if emb_name is not None:
        return in_name, emb_name, emb_dim
    return in_name, score_name, score_dim


def extract_features_batch(sess: ort.InferenceSession, in_name: str, out_name: str, mels: np.ndarray) -> np.ndarray:
    """
    Run ONNX in batches to reduce Python overhead.

    mels: (B, 96, 64) float32
    returns: (B, D) float32
    """
    if mels.ndim != 3:
        raise ValueError(f"Expected mels with shape (B, 96, 64), got {mels.shape}")
    out = sess.run([out_name], {in_name: mels.astype(np.float32)})[0]
    return out.astype(np.float32)


def load_esc50_rows(esc50_root: Path, max_files_per_label: int, rng: random.Random) -> Dict[str, List[dict]]:
    meta_path = esc50_root / "meta" / "esc50.csv"
    audio_root = esc50_root / "audio"
    by_label: Dict[str, List[dict]] = {}

    with meta_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["category"]
            by_label.setdefault(label, []).append(
                {
                    "path": audio_root / row["filename"],
                    "fold": int(row["fold"]),
                    "label": label,
                    "source": "esc50",
                }
            )

    for label in by_label:
        rng.shuffle(by_label[label])
        by_label[label] = by_label[label][:max_files_per_label]

    return by_label


def stable_split(path: Path, val_ratio: float) -> str:
    h = hashlib.md5(str(path).encode("utf-8")).hexdigest()
    value = int(h[:8], 16) / 0xFFFFFFFF
    return "val" if value < val_ratio else "train"


def load_speech_rows(speech_root: Path, max_files: int, val_ratio: float, rng: random.Random) -> List[dict]:
    if not speech_root.exists():
        return []

    files = [
        p
        for p in speech_root.rglob("*.wav")
        if "_background_noise_" not in p.parts and not is_ignored_audio_path(p)
    ]
    rng.shuffle(files)
    files = files[:max_files]

    out = []
    for p in files:
        out.append(
            {
                "path": p,
                "fold": None,
                "label": "speech",
                "source": "mini_speech_commands",
                "split": stable_split(p, val_ratio),
            }
        )
    return out


def load_extra_labeled_audio_rows(
    roots: Sequence[Path], max_files_per_label: int, val_ratio: float, rng: random.Random
) -> List[dict]:
    rows: List[dict] = []
    for root in roots:
        if not root.exists():
            continue
        for label_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
            label = label_dir.name
            files = [
                p
                for p in label_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in (".wav", ".flac", ".ogg")
                and not is_ignored_audio_path(p)
            ]
            rng.shuffle(files)
            files = files[:max_files_per_label]
            for p in files:
                if "val" in p.parts:
                    split = "val"
                elif "train" in p.parts:
                    split = "train"
                else:
                    split = stable_split(p, val_ratio)
                rows.append(
                    {
                        "path": p,
                        "fold": None,
                        "label": label,
                        "source": "extra_audio",
                        "split": split,
                    }
                )
    return rows


def build_fire_patch_pool(esc_rows_by_label: Dict[str, List[dict]], rng: random.Random, cap: int = 400) -> List[np.ndarray]:
    rows = list(esc_rows_by_label.get("crackling_fire", []))
    if not rows:
        return []
    rng.shuffle(rows)
    patches: List[np.ndarray] = []
    for row in rows:
        try:
            wav = load_audio(row["path"])
        except Exception:
            continue
        for patch in patchify(wav):
            patches.append(patch)
            if len(patches) >= cap:
                return patches
    return patches


def mix_with_background(fg: np.ndarray, bg: np.ndarray, rng: random.Random) -> np.ndarray:
    if len(bg) < len(fg):
        bg = np.pad(bg, (0, len(fg) - len(bg)))
    elif len(bg) > len(fg):
        start = rng.randint(0, len(bg) - len(fg))
        bg = bg[start : start + len(fg)]

    fg_rms = np.sqrt(np.mean(fg**2) + 1e-10)
    bg_rms = np.sqrt(np.mean(bg**2) + 1e-10)
    snr_db = rng.uniform(-5.0, 8.0)
    bg_scale = fg_rms / (10 ** (snr_db / 20.0) * bg_rms + 1e-8)
    mixed = fg + bg * bg_scale
    mixed = np.clip(mixed, -1.0, 1.0)
    return mixed.astype(np.float32)


def build_feature_dataset(
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    positives: Sequence[dict],
    negatives: Sequence[dict],
    negative_ratio: float,
    augment_copies: int,
    mix_fire_aug: int,
    fire_patch_pool: Sequence[np.ndarray],
    rng: random.Random,
    batch_size: int,
    progress_every: int,
):
    train_x, train_y = [], []
    val_x, val_y = [], []
    skipped_files = 0

    batch_mels: List[np.ndarray] = []
    batch_targets: List[int] = []
    batch_is_val: List[bool] = []
    enqueued = 0
    t0 = time.time()

    def flush_batch():
        nonlocal batch_mels, batch_targets, batch_is_val
        if not batch_mels:
            return
        mels = np.stack(batch_mels, axis=0).astype(np.float32)
        feats = extract_features_batch(sess, in_name, out_name, mels)
        for feat, y, is_val in zip(feats, batch_targets, batch_is_val):
            if is_val:
                val_x.append(feat)
                val_y.append(y)
            else:
                train_x.append(feat)
                train_y.append(y)
        batch_mels = []
        batch_targets = []
        batch_is_val = []

    def enqueue(mel: np.ndarray, y: int, is_val: bool):
        nonlocal enqueued
        batch_mels.append(mel)
        batch_targets.append(int(y))
        batch_is_val.append(bool(is_val))
        enqueued += 1
        if len(batch_mels) >= batch_size:
            flush_batch()
        if progress_every and (enqueued % progress_every == 0):
            elapsed = time.time() - t0
            print(
                f"  ... feature extraction: mels={enqueued} train={len(train_x)} val={len(val_x)} elapsed={elapsed:.1f}s",
                flush=True,
            )

    target_neg = int(len(positives) * max(0.1, negative_ratio))
    negatives = list(negatives)
    rng.shuffle(negatives)
    negatives = negatives[:target_neg]
    all_samples = list(positives) + list(negatives)
    rng.shuffle(all_samples)

    for sample in all_samples:
        try:
            wav = load_audio(sample["path"])
        except Exception:
            skipped_files += 1
            continue
        patches = patchify(wav)
        is_positive = sample["target"] == 1
        split = sample["split"]

        for patch in patches:
            base_mel = to_log_mel(patch)
            is_val = split == "val"
            enqueue(base_mel, sample["target"], is_val)
            if is_val:
                continue

            if is_positive:
                for _ in range(augment_copies):
                    aug_wav = augment_waveform(patch, rng)
                    aug_mel = augment_log_mel(to_log_mel(aug_wav), rng)
                    enqueue(aug_mel, 1, False)

                if fire_patch_pool:
                    for _ in range(max(0, mix_fire_aug)):
                        fire_patch = fire_patch_pool[rng.randrange(len(fire_patch_pool))]
                        mixed = mix_with_background(patch, fire_patch, rng)
                        mixed_mel = augment_log_mel(to_log_mel(mixed), rng)
                        enqueue(mixed_mel, 1, False)

    flush_batch()

    if skipped_files:
        print(f"skipped unreadable audio files: {skipped_files}", flush=True)

    return (
        np.asarray(train_x, dtype=np.float32),
        np.asarray(train_y, dtype=np.int64),
        np.asarray(val_x, dtype=np.float32),
        np.asarray(val_y, dtype=np.int64),
    )


def logistic_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out.astype(np.float32)


def balanced_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    if len(f1) < 2:
        return 0.0
    return float((f1[0] + f1[1]) * 0.5)


def sweep_thresholds(
    y_true: np.ndarray, probs: np.ndarray, grid_points: int
) -> Dict[str, float]:
    thresholds = np.linspace(0.0, 1.0, max(11, int(grid_points)), dtype=np.float32)
    best = {
        "threshold": 0.5,
        "balanced_f1": -1.0,
        "f1_pos": 0.0,
        "precision_pos": 0.0,
        "recall_pos": 0.0,
    }
    for t in thresholds:
        pred = (probs >= t).astype(np.int64)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, pred, labels=[0, 1], zero_division=0
        )
        if len(f1) < 2:
            continue
        bf1 = float((f1[0] + f1[1]) * 0.5)
        f1_pos = float(f1[1])
        if bf1 > best["balanced_f1"] or (math.isclose(bf1, best["balanced_f1"]) and t > best["threshold"]):
            best = {
                "threshold": float(t),
                "balanced_f1": bf1,
                "f1_pos": f1_pos,
                "precision_pos": float(precision[1]),
                "recall_pos": float(recall[1]),
            }
    return best


def fit_platt_calibration(logits: np.ndarray, y_true: np.ndarray, seed: int) -> Optional[Tuple[float, float]]:
    if np.unique(y_true).size < 2:
        return None
    platt = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
    platt.fit(logits.reshape(-1, 1), y_true)
    a = float(platt.coef_[0][0])
    b = float(platt.intercept_[0])
    if not np.isfinite(a) or not np.isfinite(b):
        return None
    return a, b


def load_label_pack_config(path: Optional[Path]) -> Dict[str, dict]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"label pack config not found: {path}")
    raw = path.read_text()
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        try:
            import yaml  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "YAML label pack requires pyyaml; install it or provide JSON config."
            ) from exc
        data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("label pack config must deserialize to a dictionary")
    if "heads" in data:
        heads = data.get("heads")
        if not isinstance(heads, dict):
            raise ValueError("label pack config key 'heads' must be a dictionary")
        data = heads
    return data


def resolve_head_overrides(head_name: str, base_spec: dict, label_pack: Dict[str, dict]) -> dict:
    spec = dict(base_spec)
    override = label_pack.get(head_name)
    if not isinstance(override, dict):
        return spec

    positives = override.get("positives")
    hard_negatives = override.get("hard_negatives")
    aux_negatives = override.get("aux_negatives")
    if positives is not None:
        spec["positive_labels"] = [str(x) for x in positives]
    if hard_negatives is not None:
        spec["hard_negative_labels"] = [str(x) for x in hard_negatives]
    if aux_negatives is not None:
        spec["aux_negative_labels"] = [str(x) for x in aux_negatives]
    if "use_speech_data" in override:
        spec["use_speech_data"] = bool(override["use_speech_data"])
    return spec


def train_member(
    train_x: np.ndarray,
    train_y: np.ndarray,
    seed: int,
    bootstrap_ratio: float,
) -> Tuple[StandardScaler, LogisticRegression]:
    sample_size = max(1, int(round(len(train_x) * max(0.1, bootstrap_ratio))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(train_x), size=sample_size, endpoint=False)
    x = train_x[idx]
    y = train_y[idx]

    scaler = StandardScaler()
    xn = scaler.fit_transform(x)
    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
    )
    clf.fit(xn, y)
    return scaler, clf


def member_logit(scaler: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    xn = scaler.transform(x)
    z = clf.decision_function(xn)
    return np.asarray(z, dtype=np.float32)


def main():
    args = parse_args()
    if args.ensemble_members < 1:
        raise ValueError("--ensemble-members must be >= 1")
    if args.threshold_grid_points < 11:
        raise ValueError("--threshold-grid-points must be >= 11")

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    label_pack = load_label_pack_config(args.label_pack_config)

    requested_heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    for h in requested_heads:
        if h not in HEAD_DEFS:
            raise ValueError(f"Unknown head '{h}'. Available: {sorted(HEAD_DEFS.keys())}")

    sess = ort.InferenceSession(str(args.model_onnx), providers=["CPUExecutionProvider"])
    in_name, out_name, feat_dim = discover_model_outputs(sess)
    print(f"Feature output: {out_name} (dim={feat_dim})")

    esc_rows_by_label = load_esc50_rows(args.esc50_root, args.max_files_per_label, rng)
    print(f"Loaded ESC-50 labels: {len(esc_rows_by_label)}")

    speech_rows = load_speech_rows(args.speech_root, args.max_speech_files, args.speech_val_ratio, rng)
    print(f"Loaded speech rows: {len(speech_rows)} from {args.speech_root}")

    extra_rows = load_extra_labeled_audio_rows(
        args.extra_audio_root, args.max_extra_files_per_label, args.speech_val_ratio, rng
    )
    if extra_rows:
        roots = ", ".join(str(p) for p in args.extra_audio_root)
        print(f"Loaded extra labeled rows: {len(extra_rows)} from {roots}")

    fire_patch_pool = build_fire_patch_pool(esc_rows_by_label, rng)
    print(f"Fire patch pool size: {len(fire_patch_pool)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for head_name in requested_heads:
        spec = resolve_head_overrides(head_name, HEAD_DEFS[head_name], label_pack)
        positive_labels = set(spec["positive_labels"])
        hard_negative_labels = set(spec.get("hard_negative_labels", HARD_NEGATIVE_LABELS))
        aux_negative_labels = set(spec.get("aux_negative_labels", []))

        positives: List[dict] = []
        negatives: List[dict] = []
        hard_negatives: List[dict] = []
        aux_negatives: List[dict] = []

        for label, rows in esc_rows_by_label.items():
            for row in rows:
                sample = dict(row)
                sample["split"] = "val" if sample["fold"] == 5 else "train"
                if label in positive_labels:
                    sample["target"] = 1
                    positives.append(sample)
                else:
                    sample["target"] = 0
                    negatives.append(sample)
                    if label in hard_negative_labels:
                        hard_negatives.append(sample)
                    if label in aux_negative_labels:
                        aux_negatives.append(sample)

        if spec["use_speech_data"] and speech_rows:
            for row in speech_rows:
                sample = dict(row)
                sample["target"] = 1
                positives.append(sample)

        if extra_rows:
            for row in extra_rows:
                sample = dict(row)
                if sample["label"] in positive_labels:
                    sample["target"] = 1
                    positives.append(sample)
                else:
                    sample["target"] = 0
                    negatives.append(sample)
                    if sample["label"] in hard_negative_labels:
                        hard_negatives.append(sample)
                    if sample["label"] in aux_negative_labels:
                        aux_negatives.append(sample)

        if aux_negatives:
            negatives.extend(aux_negatives)

        boost_copies = max(0, int(round(args.hard_negative_boost)) - 1)
        for _ in range(boost_copies):
            negatives.extend(hard_negatives)

        print(
            f"\n=== Head: {head_name} ===\n"
            f"positive labels: {sorted(positive_labels)}\n"
            f"positives={len(positives)} negatives={len(negatives)} "
            f"hard_neg={len(hard_negatives)} aux_neg={len(aux_negatives)}"
        )

        train_x, train_y, val_x, val_y = build_feature_dataset(
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            positives=positives,
            negatives=negatives,
            negative_ratio=args.negative_ratio,
            augment_copies=args.augment_copies,
            mix_fire_aug=args.mix_fire_aug,
            fire_patch_pool=fire_patch_pool,
            rng=rng,
            batch_size=int(args.embed_batch_size),
            progress_every=int(args.progress_every),
        )

        print(
            f"feature sets: train={train_x.shape} val={val_x.shape} "
            f"pos_train={(train_y == 1).sum()} neg_train={(train_y == 0).sum()}"
        )

        trained_members: List[Tuple[StandardScaler, LogisticRegression, int]] = []
        val_member_logits: List[np.ndarray] = []
        for member_idx in range(args.ensemble_members):
            member_seed = int(args.seed + member_idx * args.ensemble_seed_stride)
            scaler, clf = train_member(
                train_x=train_x,
                train_y=train_y,
                seed=member_seed,
                bootstrap_ratio=args.ensemble_bootstrap_ratio,
            )
            val_logit = member_logit(scaler, clf, val_x)
            trained_members.append((scaler, clf, member_seed))
            val_member_logits.append(val_logit)

        val_logits = np.mean(np.stack(val_member_logits, axis=0), axis=0).astype(np.float32)
        raw_probs = logistic_sigmoid(val_logits)

        calibration = None
        calibrated_probs = raw_probs
        if args.calibration == "platt":
            calibration = fit_platt_calibration(val_logits, val_y, args.seed)
            if calibration is not None:
                a, b = calibration
                calibrated_probs = logistic_sigmoid((a * val_logits + b).astype(np.float32))

        sweep = sweep_thresholds(val_y, calibrated_probs, args.threshold_grid_points)
        rec_on = float(sweep["threshold"])
        rec_off = float(max(0.0, min(rec_on - 1e-4, rec_on - args.hysteresis_gap)))
        val_pred = (calibrated_probs >= rec_on).astype(np.int64)

        print(classification_report(val_y, val_pred, digits=4))
        print(
            f"threshold objective={args.threshold_objective} best_on={rec_on:.4f} "
            f"recommended_off={rec_off:.4f} balanced_f1={sweep['balanced_f1']:.4f} "
            f"f1_pos={sweep['f1_pos']:.4f}"
        )

        root_scaler, root_clf, _root_seed = trained_members[0]
        model_type = (
            "binary_logreg_ensemble" if args.ensemble_members > 1 else "binary_logreg"
        )

        artifact = {
            "version": 4,
            "type": "binary_logreg",
            "model_type": model_type,
            "head_name": head_name,
            "class_names": spec["class_names"],
            "feature_output": out_name,
            "feature_dim": int(train_x.shape[1]),
            "positive_labels": sorted(positive_labels),
            "uses_speech_data": bool(spec["use_speech_data"] and speech_rows),
            "scaler_mean": root_scaler.mean_.astype(float).tolist(),
            "scaler_std": root_scaler.scale_.astype(float).tolist(),
            "weights": root_clf.coef_[0].astype(float).tolist(),
            "bias": float(root_clf.intercept_[0]),
            "recommended_thresholds": {
                "on": rec_on,
                "off": rec_off,
                "objective": args.threshold_objective,
            },
            "meta": {
                "esc50_root": str(args.esc50_root),
                "speech_root": str(args.speech_root),
                "extra_audio_roots": [str(p) for p in args.extra_audio_root],
                "label_pack_config": str(args.label_pack_config) if args.label_pack_config else None,
                "augment_copies": int(args.augment_copies),
                "mix_fire_aug": int(args.mix_fire_aug),
                "negative_ratio": float(args.negative_ratio),
                "hard_negative_boost": float(args.hard_negative_boost),
                "hard_negative_labels": sorted(hard_negative_labels),
                "aux_negative_labels": sorted(aux_negative_labels),
                "ensemble_members": int(args.ensemble_members),
                "ensemble_seed_stride": int(args.ensemble_seed_stride),
                "ensemble_bootstrap_ratio": float(args.ensemble_bootstrap_ratio),
                "calibration": args.calibration,
                "threshold_grid_points": int(args.threshold_grid_points),
                "seed": int(args.seed),
                "val_metrics": sweep,
            },
        }
        if calibration is not None:
            artifact["calibration"] = {
                "type": "platt",
                "a": float(calibration[0]),
                "b": float(calibration[1]),
            }
        if args.ensemble_members > 1:
            artifact["ensemble_members"] = [
                {
                    "scaler_mean": scaler.mean_.astype(float).tolist(),
                    "scaler_std": scaler.scale_.astype(float).tolist(),
                    "weights": clf.coef_[0].astype(float).tolist(),
                    "bias": float(clf.intercept_[0]),
                    "seed": int(member_seed),
                }
                for scaler, clf, member_seed in trained_members
            ]
        if "extra_yamnet_class_ids" in spec:
            artifact["extra_yamnet_class_ids"] = list(spec["extra_yamnet_class_ids"])

        out_path = args.output_dir / f"{head_name}_head.json"
        with out_path.open("w") as f:
            json.dump(artifact, f, indent=2)
        print(f"saved head: {out_path}")


if __name__ == "__main__":
    main()
