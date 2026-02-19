use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::ring_buffer::{compute_rms, AudioRingBuffer};

fn bench_push_slice(c: &mut Criterion) {
    let mut ring = AudioRingBuffer::new(48000);
    let chunk: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.001).sin()).collect();

    c.bench_function("ring_buffer_push_4800", |b| {
        b.iter(|| {
            ring.push_slice(black_box(&chunk));
        })
    });
}

fn bench_latest_slices(c: &mut Criterion) {
    let mut ring = AudioRingBuffer::new(48000);
    // Fill the buffer
    let chunk: Vec<f32> = (0..48000).map(|i| (i as f32 * 0.001).sin()).collect();
    ring.push_slice(&chunk);

    c.bench_function("ring_buffer_latest_slices_15360", |b| {
        b.iter(|| {
            let (a, b_slice) = ring.latest_slices(black_box(15360));
            black_box((a, b_slice));
        })
    });
}

fn bench_compute_rms(c: &mut Criterion) {
    let samples: Vec<f32> = (0..15360).map(|i| (i as f32 * 0.001).sin()).collect();

    c.bench_function("compute_rms_15360", |b| {
        b.iter(|| {
            let rms = compute_rms(black_box(&samples));
            black_box(rms);
        })
    });
}

criterion_group!(
    benches,
    bench_push_slice,
    bench_latest_slices,
    bench_compute_rms
);
criterion_main!(benches);
