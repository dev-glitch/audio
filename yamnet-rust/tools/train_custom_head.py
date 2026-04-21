#!/usr/bin/env python3
"""
Train a small custom classifier head from YAMNet features using ESC-50.

This script supports:
- waveform augmentation (gain, noise, time shift)
- SpecAugment-style masking in log-mel space
- feature extraction from ONNX outputs (embeddings preferred, scores fallback)
"""

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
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


@dataclass
class FeatureDatasetConfig:
    negative_ratio: float
    augment_copies: int
    batch_size: int = 32


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--esc50-root", type=Path, required=True)
    p.add_argument("--model-onnx", type=Path, default=Path("../yamnet_with_embeddings.onnx"))
    p.add_argument("--output-json", type=Path, default=Path("../human_rescue_head.json"))
    p.add_argument(
        "--positive-labels",
        type=str,
        default="crying_baby,laughing,coughing,sneezing",
        help="Comma-separated ESC-50 categories treated as positive (human-like) class.",
    )
    p.add_argument("--max-files-per-label", type=int, default=80)
    p.add_argument("--augment-copies", type=int, default=2)
    p.add_argument("--negative-ratio", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=1337)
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
    gain = rng.uniform(0.7, 1.2)
    y *= gain

    shift = rng.randint(-1600, 1600)
    if shift != 0:
        if shift > 0:
            y = np.pad(y, (shift, 0))[: len(x)]
        else:
            y = np.pad(y, (0, -shift))[-shift : -shift + len(x)]

    rms = np.sqrt(np.mean(y**2) + 1e-10)
    noise_std = rng.uniform(0.0, 0.06) * rms
    if noise_std > 0:
        y += np.random.normal(0.0, noise_std, size=y.shape).astype(np.float32)
    return y.astype(np.float32)


def to_log_mel(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - float(np.mean(x))

    req_len = (PATCH_FRAMES - 1) * HOP_LENGTH + WIN_LENGTH
    if len(x) < req_len:
        x = np.pad(x, (0, req_len - len(x)))

    strides = (x.strides[0] * HOP_LENGTH, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(PATCH_FRAMES, WIN_LENGTH), strides=strides)
    frames = frames * WINDOW

    fft_in = np.zeros((PATCH_FRAMES, N_FFT), dtype=np.float32)
    fft_in[:, :WIN_LENGTH] = frames
    spec = np.abs(np.fft.rfft(fft_in, axis=1))

    mel = np.dot(spec, MEL_FILTERBANK.T).astype(np.float32)
    return np.log(mel + LOG_OFFSET).astype(np.float32)


def augment_log_mel(mel: np.ndarray, rng: random.Random) -> np.ndarray:
    out = mel.copy()
    # Time mask
    t_width = rng.randint(0, 16)
    if t_width > 0:
        t0 = rng.randint(0, max(0, PATCH_FRAMES - t_width))
        out[t0 : t0 + t_width, :] = out.mean()
    # Freq mask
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

    for o in outputs:
        last_dim = o.shape[-1] if isinstance(o.shape[-1], int) else None
        if last_dim == 1024:
            emb_name = o.name
            emb_dim = 1024
        if last_dim == 521:
            score_name = o.name
            score_dim = 521

    if emb_name is not None:
        return in_name, emb_name, emb_dim
    return in_name, score_name, score_dim


def extract_feature(sess: ort.InferenceSession, in_name: str, out_name: str, mel: np.ndarray) -> np.ndarray:
    inp = mel[np.newaxis, :, :].astype(np.float32)
    out = sess.run([out_name], {in_name: inp})[0]
    return out[0].astype(np.float32)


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


def load_esc50_samples(esc50_root: Path, positive_labels: set, max_files_per_label: int, rng: random.Random):
    meta_path = esc50_root / "meta" / "esc50.csv"
    audio_root = esc50_root / "audio"
    by_label = {}

    with meta_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["category"]
            by_label.setdefault(label, []).append(row)

    for label in by_label:
        rng.shuffle(by_label[label])
        by_label[label] = by_label[label][:max_files_per_label]

    positives = []
    negatives = []
    for label, rows in by_label.items():
        for row in rows:
            sample = {
                "path": audio_root / row["filename"],
                "fold": int(row["fold"]),
                "target": 1 if label in positive_labels else 0,
                "label": label,
            }
            if sample["target"] == 1:
                positives.append(sample)
            else:
                negatives.append(sample)

    return positives, negatives


def build_feature_dataset(
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    positives: list,
    negatives: list,
    config: FeatureDatasetConfig,
    rng: random.Random,
):
    train_x, train_y = [], []
    val_x, val_y = [], []

    target_neg = int(len(positives) * max(0.1, config.negative_ratio))
    rng.shuffle(negatives)
    negatives = negatives[:target_neg]
    all_samples = positives + negatives
    rng.shuffle(all_samples)

    batch_mels = []
    batch_targets = []
    batch_is_val = []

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
        batch_mels.append(mel)
        batch_targets.append(int(y))
        batch_is_val.append(is_val)
        if len(batch_mels) >= config.batch_size:
            flush_batch()

    for sample in all_samples:
        wav = load_audio(sample["path"])
        patches = patchify(wav)
        is_val = sample["fold"] == 5

        for patch in patches:
            base_mel = to_log_mel(patch)
            enqueue(base_mel, sample["target"], is_val)

            if not is_val:
                for _ in range(config.augment_copies):
                    aug_wav = augment_waveform(patch, rng)
                    aug_mel = to_log_mel(aug_wav)
                    aug_mel = augment_log_mel(aug_mel, rng)
                    enqueue(aug_mel, sample["target"], False)

    flush_batch()

    return (
        np.asarray(train_x, dtype=np.float32),
        np.asarray(train_y, dtype=np.int64),
        np.asarray(val_x, dtype=np.float32),
        np.asarray(val_y, dtype=np.int64),
    )


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    positive_labels = {x.strip() for x in args.positive_labels.split(",") if x.strip()}
    print(f"Positive labels: {sorted(positive_labels)}")

    sess = ort.InferenceSession(str(args.model_onnx), providers=["CPUExecutionProvider"])
    in_name, out_name, feat_dim = discover_model_outputs(sess)
    print(f"Feature output: {out_name} (dim={feat_dim})")

    positives, negatives = load_esc50_samples(args.esc50_root, positive_labels, args.max_files_per_label, rng)
    print(f"Loaded ESC-50 rows: positives={len(positives)} negatives={len(negatives)}")

    config = FeatureDatasetConfig(
        negative_ratio=args.negative_ratio,
        augment_copies=args.augment_copies,
    )

    train_x, train_y, val_x, val_y = build_feature_dataset(
        sess=sess,
        in_name=in_name,
        out_name=out_name,
        positives=positives,
        negatives=negatives,
        config=config,
        rng=rng,
    )

    print(
        f"Feature sets: train={train_x.shape} val={val_x.shape} "
        f"pos_train={(train_y == 1).sum()} neg_train={(train_y == 0).sum()}"
    )

    scaler = StandardScaler()
    train_xn = scaler.fit_transform(train_x)
    val_xn = scaler.transform(val_x)

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=args.seed,
    )
    clf.fit(train_xn, train_y)
    val_pred = clf.predict(val_xn)
    print(classification_report(val_y, val_pred, digits=4))

    artifact = {
        "version": 1,
        "type": "binary_logreg",
        "class_names": ["background", "human_vocalization"],
        "feature_output": out_name,
        "feature_dim": int(train_x.shape[1]),
        "positive_labels": sorted(positive_labels),
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_std": scaler.scale_.astype(float).tolist(),
        "weights": clf.coef_[0].astype(float).tolist(),
        "bias": float(clf.intercept_[0]),
        "meta": {
            "esc50_root": str(args.esc50_root),
            "augment_copies": int(args.augment_copies),
            "negative_ratio": float(args.negative_ratio),
            "seed": int(args.seed),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w") as f:
        json.dump(artifact, f)
    print(f"Saved custom head: {args.output_json}")


if __name__ == "__main__":
    main()
