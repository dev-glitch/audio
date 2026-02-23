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

## Post-Panic Deterministic Re-Gate (2026-02-20)
- Re-established deterministic baseline after host restart:
  - Current promoted (`1337`): balanced_f1 `0.748330`, f1_pos `0.638039`, on/off `0.4250/0.3050`.
- Heavy retrain candidates evaluated with deterministic gate (`seed=1388`, same recipe):
  - `6061`: train balanced_f1 `0.7535`, deterministic balanced_f1 `0.746822` (not promoted).
  - `7079`: train balanced_f1 `0.7622`, deterministic balanced_f1 `0.751234`, f1_pos `0.654017`.
- Promotion decision:
  - Promoted `seed=7079` over `1337` on deterministic balanced_f1 and f1_pos.
  - Runtime thresholds updated to deterministic recommendation: on/off `0.3625/0.2425`.

## Automated Seed Sweep Refresh (2026-02-22)
- Added reusable workflow script: `tools/seed_sweep_heads.py`
- Recipe used:
  - head: `rescue_combined`
  - train seeds: `7079`, `8123`, `9461`
  - deterministic eval seed: `1388`
  - data roots: `../data/fsd50k_subset`, `../data/fsd50k_accuracy_pack`
  - label-pack config: `configs/accuracy_pack_labels.yaml`
- Train-val metrics:
  - `7079`: balanced_f1 `0.7622`, f1_pos `0.6467`, on/off `0.3800/0.2600`
  - `8123`: balanced_f1 `0.7553`, f1_pos `0.6323`, on/off `0.4050/0.2850`
  - `9461`: balanced_f1 `0.7634`, f1_pos `0.6535`, on/off `0.4025/0.2825`
- Deterministic eval metrics (`seed=1388`):
  - `7079`: balanced_f1 `0.7519`, f1_pos `0.6533`, on/off `0.3800/0.2600`
  - `8123`: balanced_f1 `0.7450`, f1_pos `0.6366`, on/off `0.4150/0.2950`
  - `9461`: balanced_f1 `0.7541`, f1_pos `0.6543`, on/off `0.4075/0.2875`
- Promotion decision:
  - Promoted `seed=9461` over `7079` on deterministic balanced_f1 (primary) and f1_pos (tie-break).
  - Canonical artifact updated: `models/rescue_combined_head.json`
  - Threshold registry updated: `models/recommended_thresholds_post_changes.json`

## Thresholds
Recommended thresholds are maintained in:
- `models/recommended_thresholds_post_changes.json`
