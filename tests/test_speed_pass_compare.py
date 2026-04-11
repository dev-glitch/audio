from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "yamnet-rust" / "tools"))

import compare_speed_pass_json as helper  # noqa: E402


def sample_summary(stage_mean: float, stage_p95: float, inference_mean: float, miss_pct: float):
    return {
        "model": "../yamnet_with_embeddings.onnx",
        "hop_sec": 0.48,
        "batch_size": 3,
        "deadline_miss_pct": miss_pct,
        "timings": {
            "fft": {"mean_ms": 1.0, "p95_ms": 1.0},
            "stage": {"mean_ms": stage_mean, "p95_ms": stage_p95},
            "inference": {"mean_ms": inference_mean, "p95_ms": inference_mean},
        },
    }


class SpeedPassCompareTests(unittest.TestCase):
    def test_compare_pair_accepts_within_thresholds(self) -> None:
        result = helper.compare_pair(
            "baseline.json",
            sample_summary(10.0, 12.0, 8.0, 0.0),
            sample_summary(10.5, 12.8, 8.3, 0.0),
            max_regression_pct=10.0,
            min_regression_ms=0.25,
            max_deadline_miss_pct=0.0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["failures"], [])

    def test_compare_pair_flags_regressions(self) -> None:
        result = helper.compare_pair(
            "baseline.json",
            sample_summary(10.0, 12.0, 8.0, 0.0),
            sample_summary(12.5, 14.0, 9.5, 1.0),
            max_regression_pct=10.0,
            min_regression_ms=0.25,
            max_deadline_miss_pct=0.0,
        )
        self.assertFalse(result["ok"])
        self.assertGreaterEqual(len(result["failures"]), 3)

    def test_directory_report_collects_matching_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            baseline_dir = tmp_path / "baseline"
            current_dir = tmp_path / "current"
            baseline_dir.mkdir()
            current_dir.mkdir()

            (baseline_dir / "baseline.json").write_text(
                json.dumps(sample_summary(10.0, 12.0, 8.0, 0.0)),
                encoding="utf-8",
            )
            (current_dir / "baseline.json").write_text(
                json.dumps(sample_summary(10.2, 12.1, 8.1, 0.0)),
                encoding="utf-8",
            )

            report = helper.build_directory_report(
                current_dir,
                baseline_dir,
                max_regression_pct=10.0,
                min_regression_ms=0.25,
                max_deadline_miss_pct=0.0,
            )

        self.assertTrue(report["ok"])
        self.assertEqual(len(report["entries"]), 1)
        self.assertEqual(report["entries"][0]["name"], "baseline.json")


if __name__ == "__main__":
    unittest.main()
