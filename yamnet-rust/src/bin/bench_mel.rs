use std::time::Instant;
use yamnet_rust::feature_extraction::FeatureExtractor;

fn main() {
    let mut extractor = FeatureExtractor::new();
    let waveform = vec![0.0f32; 16000]; // 1 second of audio at 16kHz

    // Warmup
    for _ in 0..10 {
        extractor.compute_log_mel_spectrogram(&waveform);
    }

    let start = Instant::now();
    let iters = 1000;
    for _ in 0..iters {
        extractor.compute_log_mel_spectrogram(&waveform);
    }
    let elapsed = start.elapsed();
    println!("Elapsed time for {} iterations: {:?}", iters, elapsed);
    println!("Average time per iteration: {:?}", elapsed / iters);
}
