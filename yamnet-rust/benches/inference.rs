use criterion::{black_box, criterion_group, criterion_main, Criterion};
use std::path::PathBuf;
use yamnet_rust::inference::YamnetModel;
use yamnet_rust::inference::{EMBEDDING_LEN, INPUT_LEN};

fn model_path() -> PathBuf {
    std::env::var("YAMNET_BENCH_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../yamnet_with_embeddings.onnx"))
}

fn ort_threads() -> usize {
    std::env::var("YAMNET_BENCH_ORT_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 4)
        })
}

fn synth_input() -> Vec<f32> {
    (0..INPUT_LEN)
        .map(|i| {
            let t = i as f32;
            0.08 * (t * 0.0173).sin() + 0.04 * (t * 0.0097).cos()
        })
        .collect()
}

fn bench_onnx_single_vs_batched(c: &mut Criterion) {
    let path = model_path();
    let mut model = YamnetModel::new(&path, ort_threads()).expect("load ONNX model for bench");
    let single = synth_input();
    let batch_size = 3usize;
    let mut batched = vec![0.0f32; INPUT_LEN * batch_size];
    for chunk in batched.chunks_mut(INPUT_LEN) {
        chunk.copy_from_slice(&single);
    }

    c.bench_function("onnx_predict_scores_single", |b| {
        b.iter(|| {
            let scores = model.predict(black_box(&single)).expect("predict");
            black_box(scores.len());
        })
    });

    c.bench_function("onnx_predict_scores_batched", |b| {
        b.iter(|| {
            let scores = model
                .predict_batch_scores(black_box(&batched), batch_size)
                .expect("batched predict");
            black_box(scores.len());
        })
    });

    c.bench_function("onnx_predict_embeddings_single", |b| {
        b.iter(|| {
            let view = model
                .predict_with_embeddings(black_box(&single))
                .expect("predict with embeddings");
            black_box(view.scores.len());
            if let Some(embeddings) = view.embeddings {
                black_box(embeddings.len());
                black_box(EMBEDDING_LEN);
            }
        })
    });

    c.bench_function("onnx_predict_embeddings_batched", |b| {
        b.iter(|| {
            let view = model
                .predict_batch_with_embeddings(black_box(&batched), batch_size)
                .expect("batched predict with embeddings");
            black_box(view.len());
            if let Some(embeddings) = view.embeddings {
                black_box(embeddings.len());
                black_box(EMBEDDING_LEN);
            }
        })
    });
}

criterion_group!(benches, bench_onnx_single_vs_batched);
criterion_main!(benches);
