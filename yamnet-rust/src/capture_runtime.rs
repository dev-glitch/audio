use std::time::{Duration, Instant};
use yamnet_rust::{
    audio_capture::{AudioCapture, ChannelMode},
    capture_dump::{CaptureRecorder, IncidentCaptureManager},
    ring_buffer::{compute_rms, AudioRingBuffer, InterleavedRingBuffer},
};

pub(crate) fn drain_capture_queues(
    capture: &AudioCapture,
    audio_ring: &mut AudioRingBuffer,
    mut spatial_ring: Option<&mut InterleavedRingBuffer>,
    mut recorder: Option<&mut CaptureRecorder>,
    mut incident_manager: Option<&mut IncidentCaptureManager>,
) -> bool {
    let mut received_any = false;
    while let Some(chunk) = capture.buffer_queue.pop() {
        if let Some(recorder) = recorder.as_mut() {
            recorder.record_mono_chunk(&chunk);
        }
        if let Some(manager) = incident_manager.as_mut() {
            if let Err(err) = manager.observe_mono_chunk(&chunk) {
                eprintln!("Incident capture mono observe error: {}", err);
            }
        }
        audio_ring.push_slice(&chunk);
        capture.recycle_mono_chunk(chunk);
        received_any = true;
    }

    if let (Some(q), Some(ring)) = (capture.interleaved_queue.as_ref(), spatial_ring.as_mut()) {
        while let Some(chunk) = q.pop() {
            if let Some(recorder) = recorder.as_mut() {
                recorder.record_interleaved_chunk(&chunk);
            }
            if let Some(manager) = incident_manager.as_mut() {
                if let Err(err) = manager.observe_interleaved_chunk(&chunk) {
                    eprintln!("Incident capture spatial observe error: {}", err);
                }
            }
            ring.push_interleaved(&chunk);
            capture.recycle_interleaved_chunk(chunk);
            received_any = true;
        }
    }

    received_any
}

pub(crate) fn channel_mode_name(mode: ChannelMode) -> &'static str {
    match mode {
        ChannelMode::First => "first",
        ChannelMode::Average => "average",
        ChannelMode::Auto => "auto",
        ChannelMode::Select(_) => "select",
    }
}

pub(crate) fn run_startup_silence_check(
    capture: &AudioCapture,
    audio_ring: &mut AudioRingBuffer,
    spatial_ring: Option<&mut InterleavedRingBuffer>,
    window_sec: f32,
    min_rms: f32,
    strict_startup: bool,
) -> anyhow::Result<Option<f32>> {
    if window_sec <= 0.0 || min_rms <= 0.0 {
        return Ok(None);
    }

    let target_samples = ((capture.actual_sample_rate as f32 * window_sec).ceil() as usize).max(1);
    let startup_deadline =
        Instant::now() + Duration::from_secs_f32(window_sec.clamp(0.1, 10.0) + 2.0);
    let mut window = Vec::with_capacity(target_samples);
    let mut spatial_ring = spatial_ring;

    while Instant::now() < startup_deadline {
        let got_any =
            drain_capture_queues(capture, audio_ring, spatial_ring.as_deref_mut(), None, None);
        if audio_ring.len() >= target_samples {
            break;
        }
        if !got_any {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    if audio_ring.len() < target_samples {
        let msg = format!(
            "Startup audio validation timed out before collecting {} samples (received {}).",
            target_samples,
            audio_ring.len()
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        eprintln!("⚠ {msg}");
        return Ok(None);
    }

    audio_ring.latest_into(target_samples, &mut window);
    let rms = compute_rms(&window);
    if !rms.is_finite() || rms < min_rms {
        let msg = format!(
            "Startup audio validation failed: RMS {:.6} below threshold {:.6} over {:.2}s window.",
            rms, min_rms, window_sec
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        eprintln!("⚠ {msg}");
        return Ok(Some(rms));
    }

    Ok(Some(rms))
}
