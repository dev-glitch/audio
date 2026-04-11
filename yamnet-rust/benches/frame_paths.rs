use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::ring_buffer::transpose_interleaved_to_planar;
use yamnet_rust::spatial_calibration::apply_channel_calibration;

fn bench_transpose_interleaved_to_planar(c: &mut Criterion) {
    let spatial_channels = 16usize;
    let device_chunk = 7_680usize;
    let input: Vec<f32> = (0..device_chunk * spatial_channels)
        .map(|i| (i as f32 * 0.001).sin() * 0.1)
        .collect();
    let mut output = vec![0.0f32; input.len()];

    c.bench_function("transpose_interleaved_to_planar_16ch", |b| {
        b.iter(|| {
            transpose_interleaved_to_planar(
                black_box(&input),
                spatial_channels,
                device_chunk,
                black_box(output.as_mut_slice()),
            );
            black_box(&output);
        })
    });
}

fn bench_transpose_then_calibrate(c: &mut Criterion) {
    let spatial_channels = 16usize;
    let device_chunk = 7_680usize;
    let input: Vec<f32> = (0..device_chunk * spatial_channels)
        .map(|i| (i as f32 * 0.001).cos() * 0.1)
        .collect();
    let mut planar = vec![0.0f32; input.len()];
    let mut calibrated = vec![0.0f32; input.len()];

    c.bench_function("transpose_then_calibrate_16ch", |b| {
        b.iter(|| {
            transpose_interleaved_to_planar(
                black_box(&input),
                spatial_channels,
                device_chunk,
                black_box(planar.as_mut_slice()),
            );
            for ch in 0..spatial_channels {
                let start = ch * device_chunk;
                let end = start + device_chunk;
                apply_channel_calibration(
                    &planar[start..end],
                    &mut calibrated[start..end],
                    1.0,
                    0.0,
                );
            }
            black_box(&calibrated);
        })
    });
}

criterion_group!(
    benches,
    bench_transpose_interleaved_to_planar,
    bench_transpose_then_calibrate
);
criterion_main!(benches);
