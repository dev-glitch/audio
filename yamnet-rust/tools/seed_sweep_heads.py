#!/usr/bin/env python3
"""
Train/evaluate custom-head artifacts across seeds and promote the best candidate.

Selection metric:
1) deterministic eval balanced_f1 (higher is better)
2) deterministic eval f1_pos (tie-break)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_csv_ints(raw: str) -> List[int]:
    out: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    if not out:
        raise ValueError("No seeds provided")
    return out


def parse_csv_heads(raw: str) -> List[str]:
    heads = [h.strip() for h in raw.split(",") if h.strip()]
    if not heads:
        raise ValueError("No heads provided")
    return heads


def run_cmd(cmd: List[str], cwd: Path) -> None:
    pretty = " ".join(cmd)
    print(f"$ {pretty}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--heads", type=str, default="rescue_combined")
    p.add_argument("--seeds", type=str, required=True, help="Comma-separated seed list, e.g. 1337,2027,4242")
    p.add_argument("--eval-seed", type=int, default=1388, help="Deterministic evaluation seed")
    p.add_argument("--work-dir", type=Path, default=Path("models/seed_sweeps"))
    p.add_argument("--promote", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--update-threshold-file", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--threshold-file",
        type=Path,
        default=Path("models/recommended_thresholds_post_changes.json"),
    )

    p.add_argument("--esc50-root", type=Path, default=Path("../data/esc50"))
    p.add_argument("--speech-root", type=Path, default=Path("../data/mini_speech_commands"))
    p.add_argument("--extra-audio-root", type=Path, action="append", default=[])
    p.add_argument("--model-onnx", type=Path, default=Path("../yamnet_with_embeddings.onnx"))
    p.add_argument("--label-pack-config", type=Path, default=Path("configs/accuracy_pack_labels.yaml"))

    p.add_argument("--max-files-per-label", type=int, default=80)
    p.add_argument("--max-speech-files", type=int, default=2500)
    p.add_argument("--max-extra-files-per-label", type=int, default=250)
    p.add_argument("--augment-copies", type=int, default=3)
    p.add_argument("--negative-ratio", type=float, default=2.0)
    p.add_argument("--hard-negative-boost", type=float, default=2.0)
    p.add_argument("--speech-val-ratio", type=float, default=0.15)
    p.add_argument("--mix-fire-aug", type=int, default=2)
    p.add_argument("--embed-batch-size", type=int, default=128)
    p.add_argument("--progress-every", type=int, default=10000)
    p.add_argument("--threshold-grid-points", type=int, default=401)
    p.add_argument("--hysteresis-gap", type=float, default=0.12)
    p.add_argument("--calibration", choices=["off", "platt"], default="platt")
    p.add_argument("--ensemble-members", type=int, default=1)
    p.add_argument("--ensemble-seed-stride", type=int, default=997)
    p.add_argument("--ensemble-bootstrap-ratio", type=float, default=1.0)
    p.add_argument("--python-bin", type=str, default=sys.executable)
    return p


def build_train_cmd(args: argparse.Namespace, seed: int, head: str, out_dir: Path) -> List[str]:
    cmd = [
        args.python_bin,
        "tools/train_custom_heads.py",
        "--esc50-root",
        str(args.esc50_root),
        "--speech-root",
        str(args.speech_root),
        "--model-onnx",
        str(args.model_onnx),
        "--output-dir",
        str(out_dir),
        "--heads",
        head,
        "--seed",
        str(seed),
        "--max-files-per-label",
        str(args.max_files_per_label),
        "--max-speech-files",
        str(args.max_speech_files),
        "--max-extra-files-per-label",
        str(args.max_extra_files_per_label),
        "--augment-copies",
        str(args.augment_copies),
        "--negative-ratio",
        str(args.negative_ratio),
        "--hard-negative-boost",
        str(args.hard_negative_boost),
        "--speech-val-ratio",
        str(args.speech_val_ratio),
        "--mix-fire-aug",
        str(args.mix_fire_aug),
        "--embed-batch-size",
        str(args.embed_batch_size),
        "--progress-every",
        str(args.progress_every),
        "--calibration",
        args.calibration,
        "--threshold-grid-points",
        str(args.threshold_grid_points),
        "--hysteresis-gap",
        str(args.hysteresis_gap),
        "--ensemble-members",
        str(args.ensemble_members),
        "--ensemble-seed-stride",
        str(args.ensemble_seed_stride),
        "--ensemble-bootstrap-ratio",
        str(args.ensemble_bootstrap_ratio),
    ]
    for extra_root in args.extra_audio_root:
        cmd.extend(["--extra-audio-root", str(extra_root)])
    if args.label_pack_config:
        cmd.extend(["--label-pack-config", str(args.label_pack_config)])
    return cmd


def build_eval_cmd(args: argparse.Namespace, head: str, artifact_dir: Path, out_json: Path, out_thresholds: Path) -> List[str]:
    cmd = [
        args.python_bin,
        "tools/eval_custom_heads.py",
        "--esc50-root",
        str(args.esc50_root),
        "--speech-root",
        str(args.speech_root),
        "--model-onnx",
        str(args.model_onnx),
        "--artifact-dir",
        str(artifact_dir),
        "--heads",
        head,
        "--seed",
        str(args.eval_seed),
        "--max-files-per-label",
        str(args.max_files_per_label),
        "--max-speech-files",
        str(args.max_speech_files),
        "--max-extra-files-per-label",
        str(args.max_extra_files_per_label),
        "--negative-ratio",
        str(args.negative_ratio),
        "--embed-batch-size",
        str(args.embed_batch_size),
        "--progress-every",
        str(args.progress_every),
        "--speech-val-ratio",
        str(args.speech_val_ratio),
        "--threshold-grid-points",
        str(args.threshold_grid_points),
        "--output-json",
        str(out_json),
        "--thresholds-out",
        str(out_thresholds),
    ]
    for extra_root in args.extra_audio_root:
        cmd.extend(["--extra-audio-root", str(extra_root)])
    if args.label_pack_config:
        cmd.extend(["--label-pack-config", str(args.label_pack_config)])
    return cmd


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    seeds = parse_csv_ints(args.seeds)
    heads = parse_csv_heads(args.heads)

    repo_root = Path(__file__).resolve().parent.parent
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_root = repo_root / args.work_dir / f"sweep_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "run_timestamp": timestamp,
        "heads": {},
        "seeds": seeds,
        "eval_seed": int(args.eval_seed),
        "work_dir": str(run_root.relative_to(repo_root)),
        "promote": bool(args.promote),
    }

    for head in heads:
        head_runs: List[Dict[str, Any]] = []
        print(f"\n=== Seed sweep: {head} ===", flush=True)

        for seed in seeds:
            seed_dir = run_root / head / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = seed_dir / f"{head}_head.json"
            eval_report_path = seed_dir / "eval_report.json"
            eval_thresholds_path = seed_dir / "eval_thresholds.json"

            run_cmd(build_train_cmd(args, seed, head, seed_dir), cwd=repo_root)
            run_cmd(
                build_eval_cmd(args, head, seed_dir, eval_report_path, eval_thresholds_path),
                cwd=repo_root,
            )

            artifact = load_json(artifact_path)
            eval_report = load_json(eval_report_path)
            head_report = eval_report["heads"][head]
            det_metrics = head_report["metrics_at_recommended_on"]
            det_sweep = head_report["threshold_sweep"]
            train_metrics = artifact.get("meta", {}).get("val_metrics", {})

            row = {
                "seed": int(seed),
                "artifact_path": str(artifact_path),
                "eval_report_path": str(eval_report_path),
                "train_balanced_f1": float(train_metrics.get("balanced_f1", 0.0)),
                "train_f1_pos": float(train_metrics.get("f1_pos", 0.0)),
                "det_balanced_f1": float(det_metrics.get("balanced_f1", 0.0)),
                "det_f1_pos": float(det_metrics.get("f1_pos", 0.0)),
                "det_threshold_on": float(head_report["recommended_thresholds"]["on"]),
                "det_threshold_off": float(head_report["recommended_thresholds"]["off"]),
                "det_threshold_sweep": det_sweep,
            }
            head_runs.append(row)
            print(
                f"seed={seed} train_bf1={row['train_balanced_f1']:.4f} "
                f"det_bf1={row['det_balanced_f1']:.4f} det_f1_pos={row['det_f1_pos']:.4f} "
                f"on/off={row['det_threshold_on']:.4f}/{row['det_threshold_off']:.4f}",
                flush=True,
            )

        best = max(head_runs, key=lambda r: (r["det_balanced_f1"], r["det_f1_pos"]))
        print(
            f"best seed for {head}: {best['seed']} "
            f"(det_bf1={best['det_balanced_f1']:.4f}, det_f1_pos={best['det_f1_pos']:.4f})",
            flush=True,
        )

        promoted_path = None
        if args.promote:
            promoted_path = repo_root / "models" / f"{head}_head.json"
            promoted_artifact = load_json(Path(best["artifact_path"]))
            promoted_artifact["recommended_thresholds"] = {
                "on": best["det_threshold_on"],
                "off": best["det_threshold_off"],
                "objective": "balanced_f1",
            }
            meta = promoted_artifact.setdefault("meta", {})
            meta["deterministic_eval"] = {
                "seed": int(args.eval_seed),
                "balanced_f1": float(best["det_balanced_f1"]),
                "f1_pos": float(best["det_f1_pos"]),
                "threshold_sweep": best["det_threshold_sweep"],
            }
            save_json(promoted_path, promoted_artifact)
            print(f"promoted artifact: {promoted_path}", flush=True)

            if args.update_threshold_file:
                threshold_file = repo_root / args.threshold_file
                if threshold_file.exists():
                    payload = load_json(threshold_file)
                    if not isinstance(payload, dict):
                        payload = {}
                else:
                    payload = {}
                payload[head] = promoted_artifact["recommended_thresholds"]
                save_json(threshold_file, payload)
                print(f"updated thresholds: {threshold_file}", flush=True)

        summary["heads"][head] = {
            "runs": head_runs,
            "best": best,
            "promoted_path": str(promoted_path) if promoted_path else None,
        }

    summary_path = run_root / "seed_sweep_report.json"
    save_json(summary_path, summary)
    print(f"\nSaved sweep report: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
