#!/usr/bin/env python3
"""
Deterministic evaluation for custom YAMNet heads with threshold sweep export.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from sklearn.metrics import classification_report, precision_recall_fscore_support

import train_custom_heads as tch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--esc50-root", type=Path, required=True)
    p.add_argument("--speech-root", type=Path, default=Path("../data/mini_speech_commands/mini_speech_commands"))
    p.add_argument("--extra-audio-root", type=Path, action="append", default=[])
    p.add_argument("--max-files-per-label", type=int, default=80)
    p.add_argument("--max-speech-files", type=int, default=3000)
    p.add_argument("--max-extra-files-per-label", type=int, default=800)
    p.add_argument("--model-onnx", type=Path, default=Path("../yamnet_with_embeddings.onnx"))
    p.add_argument("--artifact-dir", type=Path, default=Path("models"))
    p.add_argument(
        "--heads",
        type=str,
        default="distress_proxy,human_vocalization_strict,human_presence_nonresp,knock_tap_door,rescue_combined",
    )
    p.add_argument("--negative-ratio", type=float, default=2.0)
    p.add_argument("--embed-batch-size", type=int, default=128)
    p.add_argument("--progress-every", type=int, default=2000)
    p.add_argument("--speech-val-ratio", type=float, default=0.15)
    p.add_argument("--threshold-grid-points", type=int, default=401)
    p.add_argument("--label-pack-config", type=Path, default=None)
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--thresholds-out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def safe_std(std: np.ndarray) -> np.ndarray:
    out = std.astype(np.float32).copy()
    out[np.abs(out) < 1e-6] = 1.0
    return out


def member_logit(member: dict, x: np.ndarray) -> np.ndarray:
    mean = np.asarray(member["scaler_mean"], dtype=np.float32)
    std = safe_std(np.asarray(member["scaler_std"], dtype=np.float32))
    weights = np.asarray(member["weights"], dtype=np.float32)
    bias = float(member["bias"])

    raw_w = weights / std
    raw_b = bias - float(np.dot(mean, raw_w))
    z = x @ raw_w + raw_b
    return np.asarray(z, dtype=np.float32)


def artifact_logits(artifact: dict, x: np.ndarray) -> np.ndarray:
    model_type = artifact.get("model_type", "binary_logreg")
    if model_type == "binary_logreg_ensemble":
        members = artifact.get("ensemble_members", [])
        if not members:
            raise ValueError("ensemble artifact missing ensemble_members")
        logits = [member_logit(m, x) for m in members]
        return np.mean(np.stack(logits, axis=0), axis=0).astype(np.float32)

    member = {
        "scaler_mean": artifact["scaler_mean"],
        "scaler_std": artifact["scaler_std"],
        "weights": artifact["weights"],
        "bias": artifact["bias"],
    }
    return member_logit(member, x)


def apply_calibration(artifact: dict, logits: np.ndarray) -> np.ndarray:
    cal = artifact.get("calibration")
    if not isinstance(cal, dict):
        return tch.logistic_sigmoid(logits)
    if cal.get("type") != "platt":
        return tch.logistic_sigmoid(logits)
    a = float(cal.get("a", 1.0))
    b = float(cal.get("b", 0.0))
    return tch.logistic_sigmoid((a * logits + b).astype(np.float32))


def eval_head(
    head_name: str,
    spec: dict,
    artifact: dict,
    sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    esc_rows_by_label: Dict[str, List[dict]],
    speech_rows: Sequence[dict],
    extra_rows: Sequence[dict],
    fire_patch_pool: Sequence[np.ndarray],
    args: argparse.Namespace,
    rng: random.Random,
) -> Dict[str, object]:
    positive_labels = set(spec["positive_labels"])
    hard_negative_labels = set(spec.get("hard_negative_labels", tch.HARD_NEGATIVE_LABELS))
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

    if spec.get("use_speech_data", False) and speech_rows:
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

    train_x, train_y, val_x, val_y = tch.build_feature_dataset(
        sess=sess,
        in_name=in_name,
        out_name=out_name,
        positives=positives,
        negatives=negatives,
        negative_ratio=args.negative_ratio,
        augment_copies=0,
        mix_fire_aug=0,
        fire_patch_pool=fire_patch_pool,
        rng=rng,
        batch_size=int(args.embed_batch_size),
        progress_every=int(args.progress_every),
    )

    if val_x.size == 0:
        raise RuntimeError(f"No validation features produced for head '{head_name}'")

    logits = artifact_logits(artifact, val_x)
    probs = apply_calibration(artifact, logits)
    sweep = tch.sweep_thresholds(val_y, probs, args.threshold_grid_points)

    threshold = float(sweep["threshold"])
    pred = (probs >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        val_y, pred, labels=[0, 1], zero_division=0
    )

    print(f"\n=== Eval: {head_name} ===")
    print(f"validation shape: X={val_x.shape} y={val_y.shape}")
    print(classification_report(val_y, pred, digits=4))

    artifact_thresholds = artifact.get("recommended_thresholds")
    report = {
        "head": head_name,
        "validation_shape": [int(val_x.shape[0]), int(val_x.shape[1])],
        "threshold_sweep": sweep,
        "recommended_thresholds": {
            "on": float(sweep["threshold"]),
            "off": float(max(0.0, min(float(sweep["threshold"]) - 1e-4, float(sweep["threshold"]) - 0.12))),
            "objective": "balanced_f1",
        },
        "artifact_thresholds": artifact_thresholds,
        "metrics_at_recommended_on": {
            "precision_pos": float(precision[1]),
            "recall_pos": float(recall[1]),
            "f1_pos": float(f1[1]),
            "balanced_f1": float((f1[0] + f1[1]) * 0.5),
        },
        "calibration_in_artifact": bool(isinstance(artifact.get("calibration"), dict)),
        "model_type": artifact.get("model_type", "binary_logreg"),
    }
    return report


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    label_pack = tch.load_label_pack_config(args.label_pack_config)

    requested_heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    for h in requested_heads:
        if h not in tch.HEAD_DEFS:
            raise ValueError(f"Unknown head '{h}'. Available: {sorted(tch.HEAD_DEFS.keys())}")

    sess = ort.InferenceSession(str(args.model_onnx), providers=["CPUExecutionProvider"])
    in_name, out_name, feat_dim = tch.discover_model_outputs(sess)
    print(f"Feature output: {out_name} (dim={feat_dim})")

    esc_rows_by_label = tch.load_esc50_rows(args.esc50_root, args.max_files_per_label, rng)
    speech_rows = tch.load_speech_rows(args.speech_root, args.max_speech_files, args.speech_val_ratio, rng)
    extra_rows = tch.load_extra_labeled_audio_rows(
        args.extra_audio_root, args.max_extra_files_per_label, args.speech_val_ratio, rng
    )
    fire_patch_pool = tch.build_fire_patch_pool(esc_rows_by_label, rng)

    results: Dict[str, object] = {
        "seed": int(args.seed),
        "heads": {},
    }

    thresholds_out: Dict[str, dict] = {}
    for head_name in requested_heads:
        spec = tch.resolve_head_overrides(head_name, tch.HEAD_DEFS[head_name], label_pack)
        artifact_path = args.artifact_dir / f"{head_name}_head.json"
        if not artifact_path.exists():
            raise FileNotFoundError(f"artifact not found for head '{head_name}': {artifact_path}")
        artifact = json.loads(artifact_path.read_text())

        report = eval_head(
            head_name=head_name,
            spec=spec,
            artifact=artifact,
            sess=sess,
            in_name=in_name,
            out_name=out_name,
            esc_rows_by_label=esc_rows_by_label,
            speech_rows=speech_rows,
            extra_rows=extra_rows,
            fire_patch_pool=fire_patch_pool,
            args=args,
            rng=rng,
        )
        results["heads"][head_name] = report
        thresholds_out[head_name] = report["recommended_thresholds"]

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2))
        print(f"saved report: {args.output_json}")

    if args.thresholds_out is not None:
        args.thresholds_out.parent.mkdir(parents=True, exist_ok=True)
        args.thresholds_out.write_text(json.dumps(thresholds_out, indent=2))
        print(f"saved thresholds: {args.thresholds_out}")


if __name__ == "__main__":
    main()
