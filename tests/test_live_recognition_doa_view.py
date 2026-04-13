from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "orangepi"))

import live_recognition_doa_view as live_view  # noqa: E402


class LiveRecognitionDoaViewTests(unittest.TestCase):
    def test_format_sources_dedupes_primary_and_keeps_rank_order(self) -> None:
        entry = {
            "primary": {"rank": 1, "angle_deg": 0.0, "label": "Speech"},
            "candidates": [
                {"rank": 1, "angle_deg": 0.0, "label": "Speech"},
                {"rank": 2, "angle_deg": 90.0, "label": "rescue_combined"},
            ],
        }

        self.assertEqual(
            live_view._format_sources(entry),
            "↓ Speech | → rescue_combined",
        )

    def test_format_sources_handles_empty_or_missing_entries(self) -> None:
        self.assertEqual(live_view._format_sources(None), "-")
        self.assertEqual(live_view._format_sources({}), "-")

    def test_format_sources_supports_legacy_sources_key(self) -> None:
        entry = {
            "sources": [
                {"rank": 2, "angle_deg": -90.0, "label": "Whispering"},
                {"rank": 1, "angle_deg": 180.0, "label": "Speech"},
            ]
        }

        self.assertEqual(
            live_view._format_sources(entry),
            "↑ Speech | ← Whispering",
        )


if __name__ == "__main__":
    unittest.main()
