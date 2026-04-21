use criterion::{black_box, criterion_group, criterion_main, Criterion};
use yamnet_rust::spatial::SpatialFilterScaffold;

fn bench_delay_and_sum(c: &mut Criterion) {
    let mut spatial = SpatialFilterScaffold::from_channels(4, 16_000, 4);

    // Create dummy channel data (4 channels, 15360 samples each = ~0.96s at 16kHz)
    let chan0 = vec![0.5f32; 15360];
    let chan1 = vec![0.5f32; 15360];
    let chan2 = vec![0.5f32; 15360];
    let chan3 = vec![0.5f32; 15360];

    let channels: Vec<&[f32]> = vec![&chan0, &chan1, &chan2, &chan3];

    c.bench_function("spatial_process_multichannel", |b| {
        b.iter(|| {
            spatial.process_multichannel(black_box(&channels), |beam_id, doa, beam| {
                black_box((beam_id, doa, beam[0]));
            })
        });
    });
}

criterion_group!(benches, bench_delay_and_sum);
criterion_main!(benches);
