use criterion::{black_box, criterion_group, criterion_main, Criterion};

// Copy the original function to benchmark against
fn decimate_fir_original(input: &[f32], ratio: usize, taps: &[f32], output: &mut Vec<f32>) {
    output.clear();
    if ratio == 0 || input.is_empty() {
        return;
    }

    let out_len = input.len() / ratio;
    let half = taps.len() / 2;
    output.resize(out_len, 0.0);

    for (out_idx, dst) in output.iter_mut().enumerate() {
        let center = out_idx * ratio;
        let mut acc = 0.0f32;

        for (tap_idx, &coef) in taps.iter().enumerate() {
            let src = center as isize + tap_idx as isize - half as isize;
            let src = src.clamp(0, (input.len() - 1) as isize) as usize;
            acc += input[src] * coef;
        }

        *dst = acc;
    }
}

// Optimized function avoiding explicit enumeration inside the loop
fn decimate_fir_optimized(input: &[f32], ratio: usize, taps: &[f32], output: &mut Vec<f32>) {
    output.clear();
    if ratio == 0 || input.is_empty() {
        return;
    }

    let out_len = input.len() / ratio;
    let half = taps.len() / 2;
    output.resize(out_len, 0.0);

    let input_len = input.len() as isize;
    let num_taps = taps.len();

    for (out_idx, dst) in output.iter_mut().enumerate() {
        let center = out_idx * ratio;
        let mut acc = 0.0f32;

        let start_src = center as isize - half as isize;
        let end_src = start_src + num_taps as isize;

        if start_src >= 0 && end_src <= input_len {
            // Hot path: guaranteed to be in bounds.
            let start = start_src as usize;

            // Unsafe approach could be faster, but let's stick to safe array indexing
            let slice = &input[start..start + num_taps];
            for i in 0..num_taps {
                acc += slice[i] * taps[i];
            }
        } else {
            // Boundary cases: needs clamp.
            for (tap_idx, &coef) in taps.iter().enumerate() {
                let src = center as isize + tap_idx as isize - half as isize;
                let src = src.clamp(0, input_len - 1) as usize;
                acc += input[src] * coef;
            }
        }

        *dst = acc;
    }
}

pub fn criterion_benchmark(c: &mut Criterion) {
    let input: Vec<f32> = (0..16000).map(|x| (x as f32).sin()).collect();
    let taps: Vec<f32> = vec![0.1; 128];
    let ratio = 4;
    let mut output = Vec::new();

    c.bench_function("decimate_fir_original", |b| {
        b.iter(|| {
            decimate_fir_original(
                black_box(&input),
                black_box(ratio),
                black_box(&taps),
                black_box(&mut output),
            )
        })
    });

    c.bench_function("decimate_fir_optimized", |b| {
        b.iter(|| {
            decimate_fir_optimized(
                black_box(&input),
                black_box(ratio),
                black_box(&taps),
                black_box(&mut output),
            )
        })
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
