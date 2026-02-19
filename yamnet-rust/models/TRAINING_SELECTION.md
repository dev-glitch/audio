# Training Selection (Consolidated)

This repository keeps only canonical runtime head artifacts in `models/`.
Seed-by-seed experiment checkpoints and eval dumps were consolidated into canonical heads and removed.

## Canonical Heads
- `models/distress_proxy_head.json`
- `models/human_vocalization_strict_head.json`
- `models/human_presence_nonresp_head.json`
- `models/knock_tap_door_head.json`
- `models/rescue_combined_head.json`

## Rescue Combined (Current)
- Includes prior promoted wood/chopping coverage from experiments.
- Includes heart/stomach/throbbing related runtime OR classes.
- Excludes general rumble (`487`) by design.

Current `extra_yamnet_class_ids` in `rescue_combined_head.json`:
- `[52, 59, 60, 360, 432, 462, 499, 516]`

## Thresholds
Recommended thresholds are maintained in:
- `models/recommended_thresholds_post_changes.json`
