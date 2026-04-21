use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::feature_extraction::FeatureExtractor;

fn criterion_benchmark(c: &mut Criterion) {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.5; yamnet_rust::CHUNK_SAMPLES];

    c.bench_function("compute_log_mel_spectrogram", |b| {
        b.iter(|| {
            let res = extractor.compute_log_mel_spectrogram(black_box(&waveform));
            black_box(res.len());
        })
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
