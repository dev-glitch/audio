from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "orangepi"))

import check_orangepi_preflight as preflight  # noqa: E402


class OrangePiPreflightTests(unittest.TestCase):
    def test_runtime_preflight_passes_for_current_repo(self) -> None:
        issues = preflight.check_preflight(mode="runtime", target_triple="unused")
        self.assertEqual(issues, [])

    def test_parse_service_execs_extracts_start_and_prestart(self) -> None:
        parsed = preflight.parse_service_execs(
            "ExecStartPre=/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh\n"
            "ExecStart=/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh\n"
        )
        self.assertEqual(
            parsed["ExecStartPre"],
            "/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh",
        )
        self.assertEqual(
            parsed["ExecStart"],
            "/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh",
        )


if __name__ == "__main__":
    unittest.main()
