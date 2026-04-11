use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::feature_extraction::FeatureExtractor;
use yamnet_rust::CHUNK_SAMPLES;
use yamnet_rust::{MEL_BANDS, PATCH_FRAMES};

const LOG_MEL_LEN: usize = PATCH_FRAMES * MEL_BANDS;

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

fn bench_log_mel_into(c: &mut Criterion) {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.0f32; CHUNK_SAMPLES];
    let mut out = Vec::with_capacity(LOG_MEL_LEN);

    c.bench_function("log_mel_spectrogram_into", |b| {
        b.iter(|| {
            extractor.compute_log_mel_spectrogram_into(black_box(&waveform), &mut out);
            black_box(&out);
        })
    });
}

fn bench_log_mel_then_copy(c: &mut Criterion) {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.0f32; CHUNK_SAMPLES];
    let mut out = Vec::with_capacity(LOG_MEL_LEN);

    c.bench_function("log_mel_spectrogram_then_copy", |b| {
        b.iter(|| {
            out.clear();
            let spec = extractor.compute_log_mel_spectrogram(black_box(&waveform));
            out.extend_from_slice(spec);
            black_box(&out);
        })
    });
}

criterion_group!(
    benches,
    bench_log_mel_spectrogram,
    bench_log_mel_silent,
    bench_log_mel_into,
    bench_log_mel_then_copy
);
criterion_main!(benches);
