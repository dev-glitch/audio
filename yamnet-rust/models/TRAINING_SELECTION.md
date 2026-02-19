# Training Selection (2026-02-14)

## Scope
- Retraining scope: custom heads only (YAMNet backbone unchanged).
- Seeds trained: `1337`, `2027`, `4242`.
- Training command:

```bash
../yamnet-env/bin/python tools/train_custom_heads.py \
  --esc50-root ../data/esc50 \
  --speech-root ../data/mini_speech_commands/mini_speech_commands \
  --extra-audio-root ../data/fsd50k_subset \
  --model-onnx ../yamnet_with_embeddings.onnx \
  --output-dir models/retrained_seed<SEED> \
  --heads distress_proxy,human_vocalization_strict,human_presence_nonresp,knock_tap_door,rescue_combined \
  --max-files-per-label 80 \
  --max-speech-files 3000 \
  --max-extra-files-per-label 800 \
  --augment-copies 3 \
  --mix-fire-aug 2 \
  --negative-ratio 2.0 \
  --hard-negative-boost 2.0 \
  --embed-batch-size 128 \
  --progress-every 2000 \
  --seed <SEED>
```

## Selection Policy
1. Choose best seed per head by positive-class validation F1 from training logs:
- `models/retrained_seed1337/train.log`
- `models/retrained_seed2027/train.log`
- `models/retrained_seed4242/train.log`
2. Apply no-regression gate vs current baseline artifacts using deterministic offline evaluation on shared validation construction per head.
3. Promote candidate only when deterministic eval F1 is not lower than baseline F1.

Detailed report artifact:
- `models/retrained_selection_report.json`
- Report baseline source: `git HEAD` pre-promotion artifacts.
- Report eval sampling seeds per head: `distress_proxy=1000`, `human_vocalization_strict=1097`, `human_presence_nonresp=1194`, `knock_tap_door=1291`, `rescue_combined=1388`.

## Logged Validation F1 (Positive Class)

| Head | Seed 1337 | Seed 2027 | Seed 4242 | Best by Log |
|---|---:|---:|---:|---|
| `distress_proxy` | 0.7953 | 0.9388 | 0.9091 | `2027` |
| `human_vocalization_strict` | 0.8190 | 0.8215 | 0.8257 | `4242` |
| `human_presence_nonresp` | 0.7729 | 0.7747 | 0.7835 | `4242` |
| `knock_tap_door` | 0.7427 | 0.8228 | 0.7951 | `2027` |
| `rescue_combined` | 0.7465 | 0.7475 | 0.7519 | `4242` |

## Deterministic No-Regression Gate and Final Selection

| Head | Baseline Eval F1 | Candidate Seed | Candidate Eval F1 | Final Selection |
|---|---:|---|---:|---|
| `distress_proxy` | 0.8875 | `2027` | 0.9452 | Promote `2027` |
| `human_vocalization_strict` | 0.7507 | `4242` | 0.8204 | Promote `4242` |
| `human_presence_nonresp` | N/A | `4242` | 0.7758 | Promote `4242` (new head) |
| `knock_tap_door` | 0.7669 | `2027` | 0.8228 | Promote `2027` |
| `rescue_combined` | 0.7431 | `4242` | 0.7471 | Promote `4242` |

## Canonical Artifacts After Promotion
- `models/distress_proxy_head.json` -> from `models/retrained_seed2027/distress_proxy_head.json`
- `models/human_vocalization_strict_head.json` -> from `models/retrained_seed4242/human_vocalization_strict_head.json`
- `models/human_presence_nonresp_head.json` -> from `models/retrained_seed4242/human_presence_nonresp_head.json`
- `models/knock_tap_door_head.json` -> from `models/retrained_seed2027/knock_tap_door_head.json`
- `models/rescue_combined_head.json` -> from `models/retrained_seed4242/rescue_combined_head.json`

## Rescue Combined Chop+Wood Expansion (2026-02-19)

### Scope
- Goal: add explicit wood/chopping coverage to `rescue_combined`.
- Label changes applied to `rescue_combined` positives:
  - `wood`
  - `sawing`
  - `hammer`
  - `thump_and_thud`
  - `stomach_rumble`
  - `heart_sounds_heartbeat`
  - `heart_murmur`
  - `pulse`
  - `throbbing`
- Runtime OR safety net retained:
  - `extra_yamnet_class_ids = [52, 59, 60, 360, 432, 462, 499, 516]`
  - Coverage includes stomach/heart/throbbing-related YAMNet classes in addition to chopping cues.
  - General `Rumble` (`487`) is intentionally excluded.

### Training Command
```bash
../yamnet-env/bin/python tools/train_custom_heads.py \
  --esc50-root ../data/esc50 \
  --speech-root ../data/mini_speech_commands/mini_speech_commands \
  --extra-audio-root ../data/fsd50k_subset \
  --extra-audio-root ../data/fsd50k_accuracy_pack \
  --model-onnx ../yamnet_with_embeddings.onnx \
  --output-dir models/chopwood_seed<SEED> \
  --heads rescue_combined \
  --label-pack-config configs/accuracy_pack_labels.yaml \
  --max-files-per-label 80 \
  --max-speech-files 3000 \
  --max-extra-files-per-label 800 \
  --augment-copies 3 \
  --mix-fire-aug 2 \
  --negative-ratio 2.0 \
  --hard-negative-boost 2.0 \
  --embed-batch-size 128 \
  --progress-every 2000 \
  --seed <SEED>
```

### Seed Results (`rescue_combined` train-time sweep)
| Seed | Balanced F1 | F1 Pos | Rec On | Rec Off |
|---|---:|---:|---:|---:|
| `1337` | 0.7546 | 0.6223 | 0.3350 | 0.2150 |
| `2027` | 0.7549 | 0.6144 | 0.3800 | 0.2600 |
| `4242` | 0.7553 | 0.6140 | 0.3925 | 0.2725 |

Selection: `seed=4242` (best balanced F1).

### Deterministic Eval (same data recipe, `seed=1388`)
- Baseline artifact (`models/rescue_combined_head.json` before promotion):
  - balanced_f1: `0.7247`
  - f1_pos: `0.5952`
- Candidate artifact (`models/chopwood_seed4242/rescue_combined_head.json`):
  - balanced_f1: `0.7424`
  - f1_pos: `0.6163`
- Delta (candidate - baseline):
  - balanced_f1: `+0.0177`
  - f1_pos: `+0.0211`

### Promotion
- `models/rescue_combined_head.json` <- `models/chopwood_seed4242/rescue_combined_head.json`
- `models/recommended_thresholds_post_changes.json` `rescue_combined` updated to:
  - `on: 0.3925`
  - `off: 0.2725`
