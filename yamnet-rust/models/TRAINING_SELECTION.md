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
- Includes scratching/sniffing expansion with online FSD50K pulls and 3-seed retrain.

Current `extra_yamnet_class_ids` in `rescue_combined_head.json`:
- `[36, 41, 45, 52, 59, 60, 210, 360, 432, 462, 468, 499, 516]`

## Scratch + Sniff Expansion (2026-02-19)
- Added online FSD50K labels:
  - `Scratching_(performance_technique)` -> `scratching_performance_technique`
  - `Breathing` -> `breathing`
- Added rescue positive-label metadata:
  - `scratching_performance_technique`, `breathing`, `sniff`, `scratch`
- Trained seeds (`rescue_combined` only):
  - `1337`: balanced_f1 `0.7570`, f1_pos `0.6277`, on/off `0.4100/0.2900`
  - `2027`: balanced_f1 `0.7615`, f1_pos `0.6356`, on/off `0.4000/0.2800`
  - `4242`: balanced_f1 `0.7572`, f1_pos `0.6331`, on/off `0.3900/0.2700`
- Selected and promoted: `seed=2027`.
- Deterministic eval (`seed=1388`, same recipe):
  - Baseline: balanced_f1 `0.7413`, f1_pos `0.6320`
  - Candidate(2027): balanced_f1 `0.7487`, f1_pos `0.6410`

## Heavy Seed Refresh (2026-02-20)
- Re-ran heavy training profile with expanded extra-audio pack and latest label config.
- First completed seed in this pass:
  - `1337`: balanced_f1 `0.7629`, f1_pos `0.6407`, on/off `0.4250/0.3050`
- Prior promoted artifact (`seed=2027`) carried:
  - balanced_f1 `0.7615`, f1_pos `0.6356`, on/off `0.4000/0.2800`
- New promotion decision:
  - Promoted `seed=1337` (higher balanced_f1 and higher f1_pos on training-val metrics).

## Thresholds
Recommended thresholds are maintained in:
- `models/recommended_thresholds_post_changes.json`
