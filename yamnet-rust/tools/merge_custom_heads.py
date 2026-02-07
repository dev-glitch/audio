#!/usr/bin/env python3
"""
Merge multiple binary logistic custom heads into one by averaging their raw-logit models.

For each head:
  z = sum_j ((x_j - mean_j) / std_j * w_j) + b
Rewritten in raw feature space:
  z = sum_j (a_j * x_j) + c
where:
  a_j = w_j / std_j
  c = b - sum_j(mean_j * w_j / std_j)

Merged head:
  z_merged = average_i(z_i)
"""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head-name", type=str, default="rescue_combined")
    p.add_argument(
        "--add-labels",
        type=str,
        default="",
        help="Comma-separated extra positive labels to include in metadata.",
    )
    return p.parse_args()


def load_head(path: Path):
    with path.open() as f:
        return json.load(f)


def to_raw_linear(head):
    mean = np.asarray(head["scaler_mean"], dtype=np.float32)
    std = np.asarray(head["scaler_std"], dtype=np.float32)
    w = np.asarray(head["weights"], dtype=np.float32)
    b = float(head["bias"])

    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    a = w / std
    c = b - float(np.dot(mean, a))
    return a, c


def main():
    args = parse_args()
    heads = [load_head(p) for p in args.inputs]
    if not heads:
        raise ValueError("No inputs provided")

    feature_dim = int(heads[0]["feature_dim"])
    feature_output = heads[0].get("feature_output", "embeddings")
    for h in heads:
        if int(h["feature_dim"]) != feature_dim:
            raise ValueError("All heads must have matching feature_dim")

    raw_ws = []
    raw_bs = []
    positive_labels = set()
    for h in heads:
        a, c = to_raw_linear(h)
        raw_ws.append(a)
        raw_bs.append(c)
        for label in h.get("positive_labels", []):
            positive_labels.add(label)
    for label in [x.strip() for x in args.add_labels.split(",") if x.strip()]:
        positive_labels.add(label)

    merged_w = np.mean(np.stack(raw_ws, axis=0), axis=0)
    merged_b = float(np.mean(np.asarray(raw_bs, dtype=np.float32)))

    artifact = {
        "version": 3,
        "type": "binary_logreg",
        "head_name": args.head_name,
        "class_names": ["background", args.head_name],
        "feature_output": feature_output,
        "feature_dim": feature_dim,
        "positive_labels": sorted(positive_labels),
        "scaler_mean": np.zeros(feature_dim, dtype=np.float32).astype(float).tolist(),
        "scaler_std": np.ones(feature_dim, dtype=np.float32).astype(float).tolist(),
        "weights": merged_w.astype(float).tolist(),
        "bias": merged_b,
        "meta": {
            "merged_from": [str(p) for p in args.inputs],
            "merge_method": "average_raw_logit",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(artifact, f)
    print(f"saved merged head: {args.output}")


if __name__ == "__main__":
    main()
