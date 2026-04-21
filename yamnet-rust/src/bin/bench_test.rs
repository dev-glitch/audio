use std::time::Instant;
use yamnet_rust::feature_extraction::FeatureExtractor;

fn main() {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.5; yamnet_rust::CHUNK_SAMPLES]; // dummy data

    // Warmup
    for _ in 0..10 {
        std::hint::black_box(extractor.compute_log_mel_spectrogram(&waveform));
    }

    let start = Instant::now();
    let iters = 1000;
    for _ in 0..iters {
        std::hint::black_box(extractor.compute_log_mel_spectrogram(&waveform));
    }
    let elapsed = start.elapsed();
    println!("Elapsed for {} iterations: {:?}", iters, elapsed);
    println!("Avg per iteration: {:?}", elapsed / iters);
}
