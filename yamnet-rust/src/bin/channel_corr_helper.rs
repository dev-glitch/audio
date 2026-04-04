use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use std::cmp::Ordering;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use yamnet_rust::audio_capture::{AudioCapture, ChannelMode};
use yamnet_rust::capture_dump::CaptureRecorder;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum SessionModeArg {
    Mapping,
    KnownAngleCapture,
}

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Noise/tap helper to map captured channel indices to physical microphone positions"
)]
struct Args {
    /// List available input devices and exit.
    #[arg(long, default_value_t = false)]
    list_input_devices: bool,

    /// Select input device by substring match (case-insensitive) or numeric index.
    #[arg(long)]
    input_device: Option<String>,

    /// Number of channels to capture for correlation/mapping.
    #[arg(long, default_value_t = 2)]
    channels: usize,

    /// Number of tap rounds. Usually match your physical mic count.
    #[arg(long, default_value_t = 2)]
    rounds: usize,

    /// Session mode.
    #[arg(long, value_enum, default_value_t = SessionModeArg::Mapping)]
    session_mode: SessionModeArg,

    /// Optional physical labels (comma-separated), one per round.
    ///
    /// Example: --labels front_left,front_right
    #[arg(long, value_delimiter = ',')]
    labels: Vec<String>,

    /// Capture window per round.
    #[arg(long, default_value_t = 1.2)]
    sample_sec: f32,

    /// Countdown before each round (seconds).
    #[arg(long, default_value_t = 2.0)]
    countdown_sec: f32,

    /// Extra delay between rounds (seconds).
    #[arg(long, default_value_t = 3.0)]
    inter_round_sec: f32,

    /// Maximum lag (in samples) used for pairwise normalized correlation.
    #[arg(long, default_value_t = 64)]
    max_lag: i32,

    /// Queue capacity for capture buffers.
    #[arg(long, default_value_t = 64)]
    capture_queue_capacity: usize,

    /// Output artifact path (saved in repo by default).
    #[arg(long, default_value = "configs/channel_map_latest.json")]
    output_file: String,

    /// Enforce a one-to-one mic->channel mapping using global score optimization.
    ///
    /// For UMA16 this should stay enabled.
    #[arg(long, default_value_t = true)]
    enforce_one_to_one: bool,

    /// Directory used for known-angle capture manifests.
    #[arg(long, default_value = "captures/known_angles")]
    capture_dir: String,

    /// Prefix used for known-angle capture artifacts.
    #[arg(long, default_value = "known_angle")]
    capture_name_prefix: String,

    /// Optional explicit known-angle list in degrees.
    ///
    /// Example: --angles-deg 0,15,30,45
    #[arg(long, value_delimiter = ',')]
    angles_deg: Vec<f32>,

    /// Starting angle used when generating a known-angle sweep.
    #[arg(long, default_value_t = 0.0)]
    angle_start_deg: f32,

    /// Step size used when generating a known-angle sweep.
    #[arg(long, default_value_t = 15.0)]
    angle_step_deg: f32,

    /// Number of generated angles when `--angles-deg` is not provided.
    #[arg(long, default_value_t = 24)]
    angle_count: usize,

    /// Optional notes stored in known-angle capture manifests and session artifact.
    #[arg(long)]
    capture_notes: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct LagCorr {
    lag_samples: i32,
    corr: f32,
}

#[derive(Debug, Serialize)]
struct RoundResult {
    round: usize,
    label: String,
    strongest_channel: usize,
    strongest_score: f32,
    rms: Vec<f32>,
    peaks: Vec<f32>,
    scores: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct MappingArtifact {
    input_device: String,
    actual_channels: u16,
    sample_rate_hz: u32,
    used_channels: usize,
    sample_sec: f32,
    countdown_sec: f32,
    inter_round_sec: f32,
    max_lag_samples: i32,
    labels: Vec<String>,
    mapping_mode: String,
    mapping: Vec<usize>,
    strongest_mapping: Vec<usize>,
    spatial_channel_map_csv: String,
    rounds: Vec<RoundResult>,
}

#[derive(Debug, Serialize)]
struct KnownAngleRoundArtifact {
    round: usize,
    label: String,
    known_angle_deg: f32,
    manifest_path: String,
    mono_frames: usize,
    spatial_frames: usize,
    strongest_channel: usize,
    strongest_score: f32,
    rms: Vec<f32>,
    peaks: Vec<f32>,
    scores: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct KnownAngleCaptureArtifact {
    input_device: String,
    actual_channels: u16,
    sample_rate_hz: u32,
    used_channels: usize,
    sample_sec: f32,
    countdown_sec: f32,
    inter_round_sec: f32,
    capture_dir: String,
    capture_name_prefix: String,
    notes: Option<String>,
    angles_deg: Vec<f32>,
    captures: Vec<KnownAngleRoundArtifact>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.list_input_devices {
        AudioCapture::list_input_devices()?;
        return Ok(());
    }

    let channels = args.channels.max(2);
    let queue_capacity = args.capture_queue_capacity.max(4);
    let prefer_uma16 = args.input_device.is_none() && channels > 1;

    let capture =
        AudioCapture::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
            queue_capacity,
            ChannelMode::First,
            args.input_device.as_deref(),
            Some(channels),
            prefer_uma16,
            1.0,
            Some(channels),
            Some(queue_capacity),
            Some(queue_capacity.saturating_mul(2)),
        )?;

    if capture.interleaved_queue.is_none() || capture.interleaved_channels < 2 {
        anyhow::bail!(
            "Selected device does not expose >=2 interleaved channels (resolved {}).",
            capture.interleaved_channels
        );
    }

    let used_channels = (capture.interleaved_channels as usize).min(channels);
    let sample_rate = capture.actual_sample_rate;
    let sample_sec = args.sample_sec.clamp(0.1, 10.0);
    let countdown_sec = args.countdown_sec.clamp(0.0, 10.0);
    let inter_round_sec = args.inter_round_sec.clamp(0.0, 30.0);
    let target_frames = ((sample_rate as f32) * sample_sec).ceil() as usize;
    let timeout_sec = sample_sec + 2.0;
    let max_lag = args.max_lag.max(1);

    let labels = if args.labels.is_empty() {
        (0..args.rounds.max(1))
            .map(|i| format!("mic{}", i + 1))
            .collect::<Vec<_>>()
    } else {
        args.labels
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
    };
    let rounds = if args.labels.is_empty() {
        args.rounds.max(1)
    } else {
        labels.len().max(1)
    };
    let mut round_labels = labels;
    if round_labels.len() < rounds {
        for i in round_labels.len()..rounds {
            round_labels.push(format!("mic{}", i + 1));
        }
    }
    round_labels.truncate(rounds);

    println!(
        "Input device: {} | {}ch @ {}Hz (using {}ch)",
        capture.device_name, capture.actual_channels, sample_rate, used_channels
    );
    if prefer_uma16 {
        println!("Device selection: UMA-16 preferred (override with --input-device)");
    }
    println!(
        "Channel helper: mode={:?} window={:.2}s countdown={:.1}s between_rounds={:.1}s max_lag={} samples",
        args.session_mode, sample_sec, countdown_sec, inter_round_sec, max_lag
    );
    if args.session_mode == SessionModeArg::Mapping {
        println!(
            "Mapping mode: {}",
            if args.enforce_one_to_one {
                "one-to-one preferred"
            } else {
                "per-round dominant only"
            }
        );
        println!(
            "Tip: play a short noise burst near the target mic each round (tap/sweep/click). Keep other sounds quiet.\n"
        );
    } else {
        println!(
            "Known-angle capture: generated manifests will be saved under '{}'",
            args.capture_dir
        );
        println!(
            "Tip: keep the box orientation fixed, use the cable-entry side as 0 deg, and present the source at each prompted azimuth.\n"
        );
    }

    if args.session_mode == SessionModeArg::KnownAngleCapture {
        if !args.angle_start_deg.is_finite() || !args.angle_step_deg.is_finite() {
            anyhow::bail!("--angle-start-deg/--angle-step-deg must be finite");
        }
        let angles = resolve_angles_deg(&args)?;
        let capture_labels = resolve_known_angle_labels(&args, &angles)?;
        run_known_angle_capture(
            &args,
            &capture,
            used_channels,
            sample_rate,
            sample_sec,
            countdown_sec,
            inter_round_sec,
            target_frames,
            timeout_sec,
            max_lag,
            angles,
            capture_labels,
        )?;
        return Ok(());
    }

    println!("Tap rounds: {}", rounds,);
    println!(
        "Tip: play a short noise burst near the target mic each round (tap/sweep/click). Keep other sounds quiet.\n"
    );

    let mut strongest_mapping: Vec<usize> = Vec::with_capacity(rounds);
    let mut round_results: Vec<RoundResult> = Vec::with_capacity(rounds);
    let mut all_scores: Vec<Vec<f32>> = Vec::with_capacity(rounds);
    for (round, label) in round_labels.iter().enumerate() {
        println!(
            "Round {}/{} [{}]: position the noise near this mic label, then wait...",
            round + 1,
            rounds,
            label
        );
        countdown(countdown_sec);
        flush_capture_queues(&capture);

        let chunk = collect_interleaved_window(
            &capture,
            used_channels,
            target_frames,
            Duration::from_secs_f32(timeout_sec),
        )?;
        let planar = deinterleave(&chunk, used_channels);

        let rms = channel_rms(&planar);
        let peaks = channel_peak_abs(&planar);
        let scores = channel_scores(&rms, &peaks);
        let (dominant, dominant_score) = dominant_channel(&scores);
        strongest_mapping.push(dominant);
        all_scores.push(scores.clone());

        println!(
            "Captured {} frames",
            planar.first().map(|v| v.len()).unwrap_or(0)
        );
        println!("Per-channel RMS / peak:");
        for ch in 0..used_channels {
            println!("  ch{:02}: rms={:.6} peak={:.6}", ch, rms[ch], peaks[ch]);
        }
        print_channel_grid(&scores, dominant);
        println!("Dominant channel for this tap: ch{}\n", dominant);

        round_results.push(RoundResult {
            round: round + 1,
            label: label.clone(),
            strongest_channel: dominant,
            strongest_score: dominant_score,
            rms: rms.clone(),
            peaks: peaks.clone(),
            scores,
        });

        println!("Pairwise lag/correlation (a,b):");
        for a in 0..used_channels {
            for b in (a + 1)..used_channels {
                let lc = best_lag_corr(&planar[a], &planar[b], max_lag);
                println!(
                    "  ({:02},{:02}) lag={:+4} corr={:.4}",
                    a, b, lc.lag_samples, lc.corr
                );
            }
        }
        println!();

        if round + 1 < rounds && inter_round_sec > 0.0 {
            println!("Waiting {:.1}s before next round...\n", inter_round_sec);
            std::thread::sleep(Duration::from_secs_f32(inter_round_sec));
        }
    }

    let mut mapping_mode = "dominant_per_round".to_string();
    let mut mapping = strongest_mapping.clone();
    if args.enforce_one_to_one {
        if rounds > used_channels {
            println!(
                "⚠ One-to-one mapping not possible: rounds ({}) > channels ({}). Falling back to per-round dominant mapping.",
                rounds, used_channels
            );
        } else if rounds <= 16 && used_channels <= 16 {
            if let Some(unique_map) = best_one_to_one_mapping(&all_scores, used_channels) {
                mapping_mode = "one_to_one".to_string();
                mapping = unique_map;
            } else {
                println!(
                    "⚠ One-to-one optimization failed; falling back to per-round dominant mapping."
                );
            }
        } else {
            println!(
                "⚠ One-to-one optimization currently capped at 16x16. Falling back to per-round dominant mapping."
            );
        }
    }

    println!("\nStrongest per-round mapping (can contain duplicates):");
    for (idx, &ch) in strongest_mapping.iter().enumerate() {
        println!("  {} -> ch{}", round_labels[idx], ch);
    }

    println!("\nFinal mapping [{}]:", mapping_mode);
    for (idx, &ch) in mapping.iter().enumerate() {
        println!("  {} -> ch{}", round_labels[idx], ch);
    }

    let map_csv = mapping
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");
    println!("\nCandidate --spatial-channel-map: {}", map_csv);

    let artifact = MappingArtifact {
        input_device: capture.device_name.clone(),
        actual_channels: capture.actual_channels,
        sample_rate_hz: sample_rate,
        used_channels,
        sample_sec,
        countdown_sec,
        inter_round_sec,
        max_lag_samples: max_lag,
        labels: round_labels,
        mapping_mode,
        mapping,
        strongest_mapping,
        spatial_channel_map_csv: map_csv.clone(),
        rounds: round_results,
    };

    let out_path = PathBuf::from(&args.output_file);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory '{}'", parent.display())
            })?;
        }
    }
    let payload = serde_json::to_string_pretty(&artifact)?;
    fs::write(&out_path, payload)
        .with_context(|| format!("Failed to write '{}'", out_path.display()))?;
    println!("Saved mapping artifact: {}", out_path.display());

    Ok(())
}

fn resolve_angles_deg(args: &Args) -> Result<Vec<f32>> {
    if !args.angles_deg.is_empty() {
        let mut angles = Vec::with_capacity(args.angles_deg.len());
        for &angle in &args.angles_deg {
            if !angle.is_finite() {
                anyhow::bail!("--angles-deg values must be finite");
            }
            angles.push(angle);
        }
        return Ok(angles);
    }
    let count = args.angle_count.max(1);
    let mut angles = Vec::with_capacity(count);
    for idx in 0..count {
        angles.push(args.angle_start_deg + idx as f32 * args.angle_step_deg);
    }
    Ok(angles)
}

fn resolve_known_angle_labels(args: &Args, angles_deg: &[f32]) -> Result<Vec<String>> {
    if args.labels.is_empty() {
        return Ok(angles_deg
            .iter()
            .map(|&angle| {
                format!(
                    "{}_{:03.0}deg",
                    args.capture_name_prefix,
                    normalize_angle_360(angle)
                )
            })
            .collect());
    }

    let labels = args
        .labels
        .iter()
        .map(|label| label.trim().to_string())
        .filter(|label| !label.is_empty())
        .collect::<Vec<_>>();
    if labels.len() != angles_deg.len() {
        anyhow::bail!(
            "--labels count ({}) must match known-angle rounds ({}) in known-angle mode",
            labels.len(),
            angles_deg.len()
        );
    }
    Ok(labels)
}

#[allow(clippy::too_many_arguments)]
fn run_known_angle_capture(
    args: &Args,
    capture: &AudioCapture,
    used_channels: usize,
    sample_rate: u32,
    sample_sec: f32,
    countdown_sec: f32,
    inter_round_sec: f32,
    target_frames: usize,
    timeout_sec: f32,
    max_lag: i32,
    angles_deg: Vec<f32>,
    capture_labels: Vec<String>,
) -> Result<()> {
    let capture_dir = PathBuf::from(&args.capture_dir);
    fs::create_dir_all(&capture_dir).with_context(|| {
        format!(
            "Failed to create capture directory '{}'",
            capture_dir.display()
        )
    })?;

    let mut captures: Vec<KnownAngleRoundArtifact> = Vec::with_capacity(angles_deg.len());
    for (round, angle_deg) in angles_deg.iter().copied().enumerate() {
        let label = capture_labels.get(round).cloned().unwrap_or_else(|| {
            format!(
                "{}_{:03.0}deg",
                args.capture_name_prefix,
                normalize_angle_360(angle_deg)
            )
        });
        println!(
            "Round {}/{} [{} | {:.1} deg]: place the source at this azimuth, keep the box orientation fixed, then wait...",
            round + 1,
            angles_deg.len(),
            label,
            angle_deg
        );
        countdown(countdown_sec);
        flush_capture_queues(capture);

        let (mono, interleaved) = collect_capture_window(
            capture,
            used_channels,
            target_frames,
            Duration::from_secs_f32(timeout_sec),
        )?;
        let planar = deinterleave(&interleaved, used_channels);
        let rms = channel_rms(&planar);
        let peaks = channel_peak_abs(&planar);
        let scores = channel_scores(&rms, &peaks);
        let (dominant, dominant_score) = dominant_channel(&scores);

        println!(
            "Captured {} mono frames / {} spatial frames",
            mono.len(),
            interleaved.len() / used_channels.max(1)
        );
        println!("Per-channel RMS / peak:");
        for ch in 0..used_channels {
            println!("  ch{:02}: rms={:.6} peak={:.6}", ch, rms[ch], peaks[ch]);
        }
        print_channel_grid(&scores, dominant);
        println!("Dominant channel for this angle: ch{}\n", dominant);

        println!("Pairwise lag/correlation (a,b):");
        for a in 0..used_channels {
            for b in (a + 1)..used_channels {
                let lc = best_lag_corr(&planar[a], &planar[b], max_lag);
                println!(
                    "  ({:02},{:02}) lag={:+4} corr={:.4}",
                    a, b, lc.lag_samples, lc.corr
                );
            }
        }
        println!();

        let frames = mono
            .len()
            .min(interleaved.len() / used_channels.max(1))
            .max(1);
        let prefix = capture_dir.join(label.clone());
        let mut recorder = CaptureRecorder::with_target_frames(
            &prefix,
            frames,
            sample_rate,
            used_channels,
            capture.device_name.clone(),
            "first",
        );
        let note = args.capture_notes.as_deref().map(|template| {
            let rendered = render_capture_notes(template, &label, angle_deg);
            format!(
                "{rendered};session_mode=known_angle_capture;round={};angle_deg={:.1}",
                round + 1,
                angle_deg
            )
        });
        recorder.set_metadata(
            Some(label.clone()),
            Some("known_angle_capture".to_string()),
            note,
            Some(angle_deg),
        );
        recorder.record_mono_chunk(&mono[..frames]);
        recorder.record_interleaved_chunk(&interleaved[..frames * used_channels.max(1)]);
        let manifest = recorder.finalize()?;
        println!("Saved capture: {}\n", manifest.display());

        captures.push(KnownAngleRoundArtifact {
            round: round + 1,
            label,
            known_angle_deg: angle_deg,
            manifest_path: manifest.display().to_string(),
            mono_frames: frames,
            spatial_frames: frames,
            strongest_channel: dominant,
            strongest_score: dominant_score,
            rms,
            peaks,
            scores,
        });

        if round + 1 < angles_deg.len() && inter_round_sec > 0.0 {
            println!("Waiting {:.1}s before next round...\n", inter_round_sec);
            std::thread::sleep(Duration::from_secs_f32(inter_round_sec));
        }
    }

    let artifact = KnownAngleCaptureArtifact {
        input_device: capture.device_name.clone(),
        actual_channels: capture.actual_channels,
        sample_rate_hz: sample_rate,
        used_channels,
        sample_sec,
        countdown_sec,
        inter_round_sec,
        capture_dir: capture_dir.display().to_string(),
        capture_name_prefix: args.capture_name_prefix.clone(),
        notes: args.capture_notes.clone(),
        angles_deg,
        captures,
    };
    let out_path = resolved_output_path(args, SessionModeArg::KnownAngleCapture);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory '{}'", parent.display())
            })?;
        }
    }
    let payload = serde_json::to_string_pretty(&artifact)?;
    fs::write(&out_path, payload)
        .with_context(|| format!("Failed to write '{}'", out_path.display()))?;
    println!("Saved known-angle capture artifact: {}", out_path.display());

    Ok(())
}

fn countdown(seconds: f32) {
    if seconds <= 0.0 {
        return;
    }
    let total = seconds.ceil() as i32;
    for s in (1..=total).rev() {
        println!("  {}...", s);
        std::thread::sleep(Duration::from_secs(1));
    }
    println!("  play noise now");
}

fn render_capture_notes(template: &str, label: &str, angle_deg: f32) -> String {
    template
        .replace("{label}", label)
        .replace("{angle}", &format!("{angle_deg:.1}"))
}

fn flush_capture_queues(capture: &AudioCapture) {
    while let Some(chunk) = capture.buffer_queue.pop() {
        capture.recycle_mono_chunk(chunk);
    }
    if let Some(queue) = capture.interleaved_queue.as_ref() {
        while let Some(chunk) = queue.pop() {
            capture.recycle_interleaved_chunk(chunk);
        }
    }
}

fn collect_interleaved_window(
    capture: &AudioCapture,
    channels: usize,
    target_frames: usize,
    timeout: Duration,
) -> Result<Vec<f32>> {
    let queue = capture
        .interleaved_queue
        .as_ref()
        .context("interleaved queue unavailable")?;
    let mut out = Vec::<f32>::with_capacity(target_frames.saturating_mul(channels));
    let deadline = Instant::now() + timeout;

    while out.len() < target_frames.saturating_mul(channels) {
        if let Some(chunk) = queue.pop() {
            out.extend_from_slice(&chunk);
            capture.recycle_interleaved_chunk(chunk);
            continue;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    if out.len() < channels.saturating_mul(128) {
        anyhow::bail!(
            "Not enough audio captured ({} samples). Check permissions/input device.",
            out.len()
        );
    }
    let frames = out.len() / channels;
    out.truncate(frames * channels);
    Ok(out)
}

fn collect_capture_window(
    capture: &AudioCapture,
    channels: usize,
    target_frames: usize,
    timeout: Duration,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let interleaved_queue = capture
        .interleaved_queue
        .as_ref()
        .context("interleaved queue unavailable")?;
    let mut mono = Vec::<f32>::with_capacity(target_frames);
    let mut interleaved = Vec::<f32>::with_capacity(target_frames.saturating_mul(channels));
    let deadline = Instant::now() + timeout;

    while mono.len() < target_frames || interleaved.len() < target_frames.saturating_mul(channels) {
        let mut got_any = false;
        while let Some(chunk) = capture.buffer_queue.pop() {
            mono.extend_from_slice(&chunk);
            capture.recycle_mono_chunk(chunk);
            got_any = true;
            if mono.len() >= target_frames {
                break;
            }
        }
        while let Some(chunk) = interleaved_queue.pop() {
            interleaved.extend_from_slice(&chunk);
            capture.recycle_interleaved_chunk(chunk);
            got_any = true;
            if interleaved.len() >= target_frames.saturating_mul(channels) {
                break;
            }
        }
        if mono.len() >= target_frames
            && interleaved.len() >= target_frames.saturating_mul(channels)
        {
            break;
        }
        if !got_any {
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    if mono.len() < 128 || interleaved.len() < channels.saturating_mul(128) {
        anyhow::bail!(
            "Not enough audio captured (mono={} samples, spatial={} samples). Check permissions/input device.",
            mono.len(),
            interleaved.len()
        );
    }
    let frames = mono.len().min(interleaved.len() / channels.max(1));
    mono.truncate(frames);
    interleaved.truncate(frames.saturating_mul(channels));
    Ok((mono, interleaved))
}

fn deinterleave(interleaved: &[f32], channels: usize) -> Vec<Vec<f32>> {
    let frames = interleaved.len() / channels.max(1);
    let mut planar = vec![Vec::<f32>::with_capacity(frames); channels];
    for frame in interleaved.chunks_exact(channels) {
        for (ch, &v) in frame.iter().enumerate() {
            planar[ch].push(v);
        }
    }
    planar
}

fn channel_rms(planar: &[Vec<f32>]) -> Vec<f32> {
    planar
        .iter()
        .map(|ch| {
            if ch.is_empty() {
                return 0.0;
            }
            let mut sum = 0.0f32;
            for &v in ch {
                sum = v.mul_add(v, sum);
            }
            (sum / ch.len() as f32).sqrt()
        })
        .collect()
}

fn channel_peak_abs(planar: &[Vec<f32>]) -> Vec<f32> {
    planar
        .iter()
        .map(|ch| ch.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())))
        .collect()
}

fn channel_scores(rms: &[f32], peaks: &[f32]) -> Vec<f32> {
    rms.iter()
        .zip(peaks.iter())
        .map(|(&r, &p)| r * 0.7 + p * 0.3)
        .collect()
}

fn dominant_channel(scores: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, &score) in scores.iter().enumerate() {
        if score > best_score {
            best_score = score;
            best = i;
        }
    }
    (best, best_score)
}

fn print_channel_grid(scores: &[f32], dominant: usize) {
    if scores.is_empty() {
        return;
    }
    let (rows, cols) = grid_dimensions(scores.len());
    let max_score = scores.iter().copied().fold(0.0f32, f32::max).max(1e-12);
    println!("Channel activity grid (row-major channels, '*' marks dominant):");
    for r in 0..rows {
        let mut line = String::new();
        for c in 0..cols {
            let ch = r * cols + c;
            if ch >= scores.len() {
                continue;
            }
            let marker = if ch == dominant { '*' } else { ' ' };
            let bar = level_bar(scores[ch] / max_score, 8);
            line.push_str(&format!("{}{:02}[{}] ", marker, ch, bar));
        }
        println!("  {}", line.trim_end());
    }
}

fn grid_dimensions(channels: usize) -> (usize, usize) {
    match channels {
        0 => (0, 0),
        1 => (1, 1),
        2 => (1, 2),
        3 => (1, 3),
        4 => (2, 2),
        5 | 6 => (2, 3),
        7 | 8 => (2, 4),
        9 => (3, 3),
        10..=12 => (3, 4),
        13..=16 => (4, 4),
        n => {
            let cols = 4usize.min(n);
            let rows = n.div_ceil(cols);
            (rows, cols)
        }
    }
}

fn level_bar(norm: f32, width: usize) -> String {
    let clamped = norm.clamp(0.0, 1.0);
    let filled = (clamped * width as f32).round() as usize;
    let mut out = String::with_capacity(width);
    for i in 0..width {
        out.push(if i < filled { '#' } else { '.' });
    }
    out
}

fn normalize_angle_360(angle_deg: f32) -> f32 {
    let mut angle = angle_deg % 360.0;
    if angle < 0.0 {
        angle += 360.0;
    }
    angle
}

fn resolved_output_path(args: &Args, session_mode: SessionModeArg) -> PathBuf {
    if session_mode == SessionModeArg::KnownAngleCapture
        && args.output_file == "configs/channel_map_latest.json"
    {
        PathBuf::from("configs/known_angle_capture_latest.json")
    } else {
        PathBuf::from(&args.output_file)
    }
}

fn best_one_to_one_mapping(scores: &[Vec<f32>], channels: usize) -> Option<Vec<usize>> {
    let rounds = scores.len();
    if rounds == 0 || rounds > channels || rounds > 16 || channels > 16 {
        return None;
    }
    if scores.iter().any(|row| row.len() < channels) {
        return None;
    }

    let mask_count = 1usize << channels;
    let states = (rounds + 1) * mask_count;
    let mut dp = vec![f32::NEG_INFINITY; states];
    let mut parent_mask = vec![usize::MAX; states];
    let mut parent_choice = vec![usize::MAX; states];

    let idx = |row: usize, mask: usize| -> usize { row * mask_count + mask };
    dp[idx(0, 0)] = 0.0;

    for row in 0..rounds {
        for mask in 0..mask_count {
            let base_score = dp[idx(row, mask)];
            if !base_score.is_finite() {
                continue;
            }
            for (ch, &score) in scores[row].iter().take(channels).enumerate() {
                if (mask & (1usize << ch)) != 0 {
                    continue;
                }
                let new_mask = mask | (1usize << ch);
                let cand = base_score + score;
                let dst = idx(row + 1, new_mask);
                if cand > dp[dst] {
                    dp[dst] = cand;
                    parent_mask[dst] = mask;
                    parent_choice[dst] = ch;
                }
            }
        }
    }

    let mut best_mask = None;
    let mut best_score = f32::NEG_INFINITY;
    for mask in 0..mask_count {
        if (mask.count_ones() as usize) != rounds {
            continue;
        }
        let score = dp[idx(rounds, mask)];
        if score > best_score {
            best_score = score;
            best_mask = Some(mask);
        }
    }
    let mut mask = best_mask?;

    let mut out = vec![0usize; rounds];
    for row_rev in (1..=rounds).rev() {
        let at = idx(row_rev, mask);
        let choice = parent_choice[at];
        let prev_mask = parent_mask[at];
        if choice == usize::MAX || prev_mask == usize::MAX {
            return None;
        }
        out[row_rev - 1] = choice;
        mask = prev_mask;
    }
    Some(out)
}

fn best_lag_corr(a: &[f32], b: &[f32], max_lag: i32) -> LagCorr {
    let mut best = LagCorr {
        lag_samples: 0,
        corr: f32::NEG_INFINITY,
    };
    let mut second = f32::NEG_INFINITY;

    for lag in -max_lag..=max_lag {
        let (a_start, b_start) = if lag >= 0 {
            (lag as usize, 0usize)
        } else {
            (0usize, (-lag) as usize)
        };
        let n = a
            .len()
            .saturating_sub(a_start)
            .min(b.len().saturating_sub(b_start));
        if n < 128 {
            continue;
        }
        let aa = &a[a_start..a_start + n];
        let bb = &b[b_start..b_start + n];

        let mut ab = 0.0f32;
        let mut a2 = 0.0f32;
        let mut b2 = 0.0f32;
        for i in 0..n {
            let av = aa[i];
            let bv = bb[i];
            ab = av.mul_add(bv, ab);
            a2 = av.mul_add(av, a2);
            b2 = bv.mul_add(bv, b2);
        }
        let denom = (a2 * b2).sqrt().max(1e-12);
        let corr = ab / denom;

        match corr.partial_cmp(&best.corr).unwrap_or(Ordering::Equal) {
            Ordering::Greater => {
                second = best.corr;
                best = LagCorr {
                    lag_samples: lag,
                    corr,
                };
            }
            _ if corr > second => second = corr,
            _ => {}
        }
    }

    if !second.is_finite() {
        return best;
    }
    best
}
