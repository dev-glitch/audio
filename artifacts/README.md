# Validation Summary

Raw field recordings and machine logs are excluded from this repository because
they may contain recoverable voices or machine-specific data.

In a private June 2026 known-angle Orange Pi and UMA-16 validation run, the
promoted direction-of-arrival configuration produced:

| Source angle | Mean absolute error |
| ---: | ---: |
| 0 degrees | 3.5003 degrees |
| 90 degrees | 1.7506 degrees |
| 180 degrees | 0.8016 degrees |
| 270 degrees | 4.6801 degrees |

Average MAE was **2.6832 degrees** and maximum MAE was **4.6801 degrees**.
These measurements describe one private test setup, not general field
performance.

The repeatable capture and scoring workflow is implemented in
[`tools/orangepi/run_known_angle_capture_roundtrip.sh`](../tools/orangepi/run_known_angle_capture_roundtrip.sh).
