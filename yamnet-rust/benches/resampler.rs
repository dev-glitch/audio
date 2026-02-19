use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::resampler::{decimate_fir, design_lowpass_fir, Resampler};

fn bench_decimate_fir_3x(c: &mut Criterion) {
    let taps = design_lowpass_fir(31, 0.15);
    let input: Vec<f32> = (0..48000).map(|i| (i as f32 * 0.001).sin()).collect();
    let mut output = Vec::new();

    c.bench_function("decimate_fir_3x_48000", |b| {
        b.iter(|| {
            decimate_fir(black_box(&input), 3, &taps, &mut output);
            black_box(&output);
        })
    });
}

fn bench_resampler_48k_to_16k(c: &mut Criterion) {
    let resampler = Resampler::new(48000);
    let input: Vec<f32> = (0..46080).map(|i| (i as f32 * 0.001).sin()).collect();
    let mut output = Vec::new();

    c.bench_function("resampler_48k_to_16k", |b| {
        b.iter(|| {
            let result = resampler.process(black_box(&input), &mut output);
            black_box(result);
        })
    });
}

criterion_group!(benches, bench_decimate_fir_3x, bench_resampler_48k_to_16k);
criterion_main!(benches);
