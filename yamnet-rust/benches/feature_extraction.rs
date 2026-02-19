use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::feature_extraction::FeatureExtractor;
use yamnet_rust::CHUNK_SAMPLES;

fn bench_log_mel_spectrogram(c: &mut Criterion) {
    let mut extractor = FeatureExtractor::new();
    let waveform: Vec<f32> = (0..CHUNK_SAMPLES)
        .map(|i| (i as f32 * 0.01).sin() * 0.1)
        .collect();

    c.bench_function("log_mel_spectrogram", |b| {
        b.iter(|| {
            let result = extractor.compute_log_mel_spectrogram(black_box(&waveform));
            black_box(result);
        })
    });
}

fn bench_log_mel_silent(c: &mut Criterion) {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.0f32; CHUNK_SAMPLES];

    c.bench_function("log_mel_spectrogram_silent", |b| {
        b.iter(|| {
            let result = extractor.compute_log_mel_spectrogram(black_box(&waveform));
            black_box(result);
        })
    });
}

criterion_group!(benches, bench_log_mel_spectrogram, bench_log_mel_silent);
criterion_main!(benches);
