# Python Surface Ownership

This repo is Rust-owned for runtime, replay scoring, live reporting, and Orange Pi service tooling. Python remains intentional only where it fronts external ML/data toolchains that Rust would mostly wrap rather than simplify.

## Keep Python

- `tools/train_custom_heads.py`: owns multi-head training, augmentation, scikit-learn logistic regression, ONNX Runtime embedding extraction, and JSON artifact export.
- `tools/train_custom_head.py`: legacy/small single-head trainer; keep until all ad hoc training notes have moved to the multi-head path.
- `tools/eval_custom_heads.py`: owns deterministic custom-head validation and threshold sweeps; it imports the training feature builders to avoid a second feature pipeline.
- `tools/seed_sweep_heads.py`: orchestration wrapper around training/eval for repeated seed selection and artifact promotion.
- `tools/download_fsd50k_subset.py`: owns Hugging Face dataset streaming, license filtering, audio decode/resample, and data layout.
- `tools/export_yamnet_with_embeddings.py`: owns TensorFlow/tf2onnx export of the embedding-capable YAMNet artifact.
- `tools/convert_yamnet_to_rknn.py`: owns RKNN Toolkit conversion, because the vendor API is Python-first.
- `tools/orangepi/tune_doa_known_sources.py` and `tools/orangepi/optimize_doa_replay.py`: stay Python as bounded operator/tuning orchestrators around Rust binaries and JSON/CSV artifacts.

## Rust-Owned Or Wrapped

- Runtime inference, capture, DoA, custom-head loading, live view, runtime-log reporting, backend comparison primitives, and perf regression comparison stay in Rust.
- `tools/merge_custom_heads.py` and `tools/max7219_bridge_permute.py` are compatibility wrappers only; the implementations are Rust CLIs.
- New runtime-adjacent reporting or validation logic should land in Rust first, then expose shell/Python wrappers only when operator ergonomics require them.

## Revisit Criteria

Move a remaining Python script only if the Rust version would remove a dependency from the supported operator path or share runtime code directly. Do not rewrite Python solely to reduce language count while the script depends on TensorFlow, scikit-learn, Hugging Face datasets, soundfile/scipy, or RKNN Toolkit.
