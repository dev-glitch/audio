from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "orangepi"))

import summarize_runtime_logs as runtime_report  # noqa: E402


RECOGNITION_HEADER = (
    "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,"
    "shown_labels,suppressed_labels,targets,custom_heads\n"
)
DOA_HEADER = (
    "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,smoothed_doa_deg,"
    "confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,"
    "valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,"
    "preset,sector\n"
)


class RuntimeLogReportTests(unittest.TestCase):
    def test_summarize_run_tracks_sources_and_silence_custom_heads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "recognition.csv").write_text(
                RECOGNITION_HEADER
                + '100,0.0005,monitoring,custom_head_latched,balanced,Silence,0.9999,"Silence:1.0",,,"rescue_combined:0.51"\n'
                + '200,0.0042,active,targets_latched,balanced,Speech,0.83,"Speech:0.83",,Speech,\n',
                encoding="utf-8",
            )
            (run_dir / "doa.csv").write_text(
                DOA_HEADER
                + "100,0.0005,,,,,0.000001,0.02,,,,,0,suppressed,low_confidence,,,0,default,gcc-phat,uma16-mirrored,full\n"
                + "200,0.0042,90.0,90.0,,90.0,0.250000,0.31,0.0,,0.1,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
                encoding="utf-8",
            )
            (run_dir / "multi_source.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp_ms": 200,
                        "rms": 0.0042,
                        "primary": {"rank": 1, "angle_deg": 90.0, "label": "Speech"},
                        "candidates": [
                            {"rank": 1, "angle_deg": 90.0, "label": "Speech", "source_type": "human_vocalization"}
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            summary = runtime_report.summarize_run(
                name="sample",
                recognition_csv=run_dir / "recognition.csv",
                doa_csv=run_dir / "doa.csv",
                multi_source_jsonl=run_dir / "multi_source.jsonl",
            )

        self.assertEqual(summary["row_counts"]["merged"], 2)
        self.assertEqual(summary["sources"]["count_distribution"], {"0": 1, "1": 1})
        self.assertEqual(summary["sources"]["max_observed_sources"], 1)
        self.assertEqual(summary["custom_heads"]["silence_dominant_activations"], 1)
        self.assertEqual(summary["doa"]["status_counts"]["accepted"], 1)
        self.assertEqual(summary["doa"]["status_counts"]["suppressed"], 1)

    def test_build_report_flags_threshold_failures(self) -> None:
        summary = {
            "name": "run_a",
            "files_present": {
                "recognition_csv": True,
                "doa_csv": True,
                "multi_source_jsonl": False,
            },
            "row_counts": {"merged": 4},
            "sources": {"max_observed_sources": 2, "blank_source_frames": 1, "multi_source_frames": 3},
            "custom_heads": {"silence_dominant_activations": 2},
        }

        report = runtime_report.build_report(
            [summary],
            require_multi_source_log=True,
            max_observed_sources=1,
            max_silence_custom_head_activations=0,
        )

        self.assertFalse(report["ok"])
        self.assertEqual(len(report["failures"]), 3)


if __name__ == "__main__":
    unittest.main()
