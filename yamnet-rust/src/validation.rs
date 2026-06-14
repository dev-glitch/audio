use crate::cli::{Args, ToggleArg};
use crate::config::{AudioTuningConfig, DetectionTuningConfig};

pub(crate) fn validate_cli_args(args: &Args) -> anyhow::Result<()> {
    validate_pair(
        args.custom_head_on,
        args.custom_head_off,
        "--custom-head-on/off",
        "--custom-head-on",
        "--custom-head-off",
    )?;
    validate_pair(
        args.hysteresis_on,
        args.hysteresis_off,
        "--hysteresis-on/off",
        "--hysteresis-on",
        "--hysteresis-off",
    )?;

    if args.replay_capture.is_some() && args.capture_prefix.is_some() {
        anyhow::bail!("--replay-capture and --capture-prefix cannot be used together");
    }
    if !args.capture_sec.is_finite() || args.capture_sec <= 0.0 {
        anyhow::bail!(
            "--capture-sec must be finite and > 0.0, got {}",
            args.capture_sec
        );
    }
    if let Some(value) = args.capture_known_angle_deg {
        if !value.is_finite() {
            anyhow::bail!("--capture-known-angle-deg must be finite, got {}", value);
        }
    }
    if !args.incident_preroll_sec.is_finite() || args.incident_preroll_sec < 0.0 {
        anyhow::bail!(
            "--incident-preroll-sec must be finite and >= 0.0, got {}",
            args.incident_preroll_sec
        );
    }
    if args.incident_preroll_sec > 30.0 {
        eprintln!(
            "⚠ --incident-preroll-sec={:.1} is large. Estimated preroll memory with 16ch@48kHz: ~{:.0}MB. Consider reducing.",
            args.incident_preroll_sec,
            args.incident_preroll_sec * 48000.0 * 16.0 * 4.0 / 1_048_576.0
        );
    }
    if !args.incident_postroll_sec.is_finite() || args.incident_postroll_sec <= 0.0 {
        anyhow::bail!(
            "--incident-postroll-sec must be finite and > 0.0, got {}",
            args.incident_postroll_sec
        );
    }
    if !args.incident_cooldown_sec.is_finite() || args.incident_cooldown_sec < 0.0 {
        anyhow::bail!(
            "--incident-cooldown-sec must be finite and >= 0.0, got {}",
            args.incident_cooldown_sec
        );
    }
    if let Some(value) = args.replay_known_angle_deg {
        if !value.is_finite() {
            anyhow::bail!("--replay-known-angle-deg must be finite, got {}", value);
        }
    }
    if matches!(args.adaptive_detection_profile, ToggleArg::On) {
        eprintln!(
            "⚠ --adaptive-detection-profile is reserved and currently ignored; use explicit --detection-profile or --hop-sec/--smooth-window tuning instead."
        );
    }
    if args.capture_prefix.is_none()
        && (args.capture_label.is_some()
            || args.capture_notes.is_some()
            || args.capture_known_angle_deg.is_some())
    {
        eprintln!(
            "⚠ --capture-label/--capture-notes/--capture-known-angle-deg currently apply only to --capture-prefix sessions."
        );
    }

    if let Some(value) = args.smooth_window {
        if value == 0 {
            anyhow::bail!("--smooth-window must be >= 1");
        }
    }
    if let Some(value) = args.idle_hop_multiplier {
        if value == 0 {
            anyhow::bail!("--idle-hop-multiplier must be >= 1");
        }
    }
    if let Some(value) = args.idle_onset_rms_ratio {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--idle-onset-rms-ratio must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.noise_alpha {
        if !value.is_finite() || !(0.0..1.0).contains(&value) {
            anyhow::bail!(
                "--noise-alpha must be finite and within [0, 1), got {}",
                value
            );
        }
    }
    if let Some(value) = args.noise_reduction {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--noise-reduction must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.noise_update_rms {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!(
                "--noise-update-rms must be finite and >= 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.hop_sec {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!("--hop-sec must be finite and > 0.0, got {}", value);
        }
    }

    if !args.input_gain.is_finite() || args.input_gain <= 0.0 {
        anyhow::bail!(
            "--input-gain must be finite and > 0.0, got {}",
            args.input_gain
        );
    }
    if args.input_gain > 100.0 {
        anyhow::bail!(
            "--input-gain must be <= 100.0 to prevent NaN propagation, got {}",
            args.input_gain
        );
    }
    if args.backend_fallback_threshold == 0 {
        anyhow::bail!("--backend-fallback-threshold must be >= 1");
    }
    if args.max_sources == 0 {
        anyhow::bail!("--max-sources must be >= 1");
    }
    if args.latency_report_sec <= 0.0 {
        anyhow::bail!("--latency-report-sec must be > 0.0");
    }
    if args.latency_report_window == 0 {
        anyhow::bail!("--latency-report-window must be >= 1");
    }
    if !args.doa_min_confidence.is_finite() || args.doa_min_confidence < 0.0 {
        anyhow::bail!(
            "--doa-min-confidence must be finite and >= 0.0, got {}",
            args.doa_min_confidence
        );
    }
    if let Some(value) = args.doa_gcc_min_hz {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--doa-gcc-min-hz must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.doa_gcc_max_hz {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--doa-gcc-max-hz must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.doa_inlier_threshold_samples {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-inlier-threshold-samples must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.doa_robust_err_scale_samples {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-robust-err-scale-samples must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if args.doa_band_count == 0 {
        anyhow::bail!("--doa-band-count must be >= 1");
    }
    if !args.doa_beam_scan_step_deg.is_finite() || args.doa_beam_scan_step_deg <= 0.0 {
        anyhow::bail!(
            "--doa-beam-scan-step-deg must be finite and > 0.0, got {}",
            args.doa_beam_scan_step_deg
        );
    }
    if let Some(value) = args.doa_jump_guard_deg {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-jump-guard-deg must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.doa_jump_confirm_frames {
        if value == 0 {
            anyhow::bail!("--doa-jump-confirm-frames must be >= 1");
        }
    }
    if let Some(value) = args.doa_onset_rms_ratio {
        if !value.is_finite() {
            anyhow::bail!("--doa-onset-rms-ratio must be finite, got {}", value);
        }
    }

    Ok(())
}

pub(crate) fn validate_resolved_tunings(
    detection_tuning: &DetectionTuningConfig,
    audio_tuning: &AudioTuningConfig,
) -> anyhow::Result<()> {
    if !detection_tuning.hop_sec.is_finite() || detection_tuning.hop_sec <= 0.0 {
        anyhow::bail!(
            "Resolved hop_sec must be finite and > 0.0, got {}",
            detection_tuning.hop_sec
        );
    }
    if detection_tuning.smooth_window == 0 {
        anyhow::bail!("Resolved smooth_window must be >= 1");
    }
    if !audio_tuning.noise_alpha.is_finite() || !(0.0..1.0).contains(&audio_tuning.noise_alpha) {
        anyhow::bail!(
            "Resolved noise_alpha must be finite and within [0, 1), got {}",
            audio_tuning.noise_alpha
        );
    }
    if !audio_tuning.noise_reduction.is_finite() || audio_tuning.noise_reduction < 0.0 {
        anyhow::bail!(
            "Resolved noise_reduction must be finite and >= 0.0, got {}",
            audio_tuning.noise_reduction
        );
    }
    if !audio_tuning.noise_update_rms.is_finite() || audio_tuning.noise_update_rms < 0.0 {
        anyhow::bail!(
            "Resolved noise_update_rms must be finite and >= 0.0, got {}",
            audio_tuning.noise_update_rms
        );
    }
    Ok(())
}

fn validate_pair(
    on: f32,
    off: f32,
    name: &str,
    on_name: &str,
    off_name: &str,
) -> anyhow::Result<()> {
    if !on.is_finite() || !off.is_finite() {
        anyhow::bail!("{name} must be finite values, got on={on} off={off}");
    }
    if !(0.0..=1.0).contains(&on) || !(0.0..=1.0).contains(&off) {
        anyhow::bail!("{name} must be within [0, 1], got on={on} off={off}");
    }
    if on < off {
        anyhow::bail!("{on_name} ({on}) must be >= {off_name} ({off})");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_cli_args, validate_resolved_tunings};
    use crate::cli::Args;
    use crate::config::{AudioTuningConfig, DetectionTuningConfig};
    use clap::Parser;

    fn default_args() -> Args {
        Args::parse_from(["yamnet-rust"])
    }

    #[test]
    fn cli_validation_preserves_custom_head_threshold_error_text() {
        let mut args = default_args();
        args.custom_head_on = 2.0;
        args.custom_head_off = 0.5;
        let err = validate_cli_args(&args).expect_err("validation should fail");
        assert_eq!(
            err.to_string(),
            "--custom-head-on/off must be within [0, 1], got on=2 off=0.5"
        );
    }

    #[test]
    fn cli_validation_rejects_zero_latency_window() {
        let mut args = default_args();
        args.latency_report_window = 0;
        let err = validate_cli_args(&args).expect_err("validation should fail");
        assert_eq!(err.to_string(), "--latency-report-window must be >= 1");
    }

    #[test]
    fn resolved_tuning_validation_rejects_invalid_noise_alpha() {
        let err = validate_resolved_tunings(
            &DetectionTuningConfig {
                hop_sec: 0.48,
                smooth_window: 4,
                idle_hop_multiplier: 1,
                idle_onset_rms_ratio: 1.1,
                idle_active_hold_frames: 3,
            },
            &AudioTuningConfig {
                noise_alpha: 1.0,
                noise_reduction: 0.1,
                noise_update_rms: 0.03,
            },
        )
        .expect_err("resolved tuning should fail");
        assert_eq!(
            err.to_string(),
            "Resolved noise_alpha must be finite and within [0, 1), got 1"
        );
    }
}

#[cfg(test)]
mod orangepi_defaults_tests {
    use crate::cli::Args;
    use clap::CommandFactory;

    #[test]
    fn orangepi_launcher_and_env_defaults_stay_aligned() {
        let launcher = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tools/orangepi/run_uma16_runtime.sh"
        ));
        let env_file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tools/orangepi/yamnet-orangepi.env"
        ));
        let mut help = Vec::new();
        Args::command()
            .write_long_help(&mut help)
            .expect("help should render");
        let help = String::from_utf8(help).expect("help should be utf-8");

        for (needle, label) in [
            (
                "INPUT_DEVICE=\"${YAMNET_INPUT_DEVICE:-uma}\"",
                "launcher input device",
            ),
            (
                "CHANNEL_MODE=\"${YAMNET_CHANNEL_MODE:-first}\"",
                "launcher channel mode",
            ),
            (
                "INPUT_GAIN=\"${YAMNET_INPUT_GAIN:-16}\"",
                "launcher input gain",
            ),
            (
                "MIC_PRESET=\"${YAMNET_MIC_PRESET:-uma16}\"",
                "launcher mic preset",
            ),
            (
                "SPATIAL_CHANNELS=\"${YAMNET_SPATIAL_CHANNELS:-16}\"",
                "launcher spatial channels",
            ),
            ("NUM_BEAMS=\"${YAMNET_NUM_BEAMS:-3}\"", "launcher num beams"),
            ("HOP_SEC=\"${YAMNET_HOP_SEC:-0.48}\"", "launcher hop sec"),
            (
                "STARTUP_SILENCE_SEC=\"${YAMNET_STARTUP_SILENCE_SEC:-0}\"",
                "launcher startup silence sec",
            ),
            (
                "STARTUP_SILENCE_RMS=\"${YAMNET_STARTUP_SILENCE_RMS:-0.0015}\"",
                "launcher startup silence rms",
            ),
            ("MIN_RMS=\"${YAMNET_MIN_RMS:-0.0001}\"", "launcher min rms"),
            (
                "DOA_MIN_RMS=\"${YAMNET_DOA_MIN_RMS:-0.0002}\"",
                "launcher doa min rms",
            ),
            (
                "DOA_MIN_CONFIDENCE=\"${YAMNET_DOA_MIN_CONFIDENCE:-0.00002}\"",
                "launcher doa min confidence",
            ),
            (
                "DOA_MIN_VALID_PAIRS=\"${YAMNET_DOA_MIN_VALID_PAIRS:-1}\"",
                "launcher doa min valid pairs",
            ),
            (
                "DOA_OFFSET_DEG=\"${YAMNET_DOA_OFFSET_DEG:--7}\"",
                "launcher doa offset",
            ),
            (
                "DOA_SMOOTH_ALPHA=\"${YAMNET_DOA_SMOOTH_ALPHA:-0.70}\"",
                "launcher doa smooth alpha",
            ),
            (
                "DOA_HOLD_FRAMES=\"${YAMNET_DOA_HOLD_FRAMES:-2}\"",
                "launcher doa hold frames",
            ),
            (
                "RECOGNITION_LOG_FILE=\"${YAMNET_RECOGNITION_LOG_FILE:-/tmp/yamnet-orangepi-recognition.csv}\"",
                "launcher recognition log file",
            ),
            (
                "DOA_LOG_FILE=\"${YAMNET_DOA_LOG_FILE:-/tmp/yamnet-orangepi-doa.csv}\"",
                "launcher doa log file",
            ),
        ] {
            assert!(launcher.contains(needle), "{label} drifted");
        }

        for (needle, label) in [
            ("YAMNET_INPUT_DEVICE=uma", "env input device"),
            ("YAMNET_CHANNEL_MODE=first", "env channel mode"),
            ("YAMNET_INPUT_GAIN=16", "env input gain"),
            ("YAMNET_MIC_PRESET=uma16", "env mic preset"),
            ("YAMNET_SPATIAL_CHANNELS=16", "env spatial channels"),
            ("YAMNET_NUM_BEAMS=3", "env num beams"),
            ("YAMNET_HOP_SEC=0.48", "env hop sec"),
            ("YAMNET_STARTUP_SILENCE_SEC=0", "env startup silence sec"),
            (
                "YAMNET_STARTUP_SILENCE_RMS=0.0015",
                "env startup silence rms",
            ),
            ("YAMNET_MIN_RMS=0.0001", "env min rms"),
            ("YAMNET_DOA_MIN_RMS=0.0002", "env doa min rms"),
            (
                "YAMNET_DOA_MIN_CONFIDENCE=0.00002",
                "env doa min confidence",
            ),
            ("YAMNET_DOA_MIN_VALID_PAIRS=1", "env doa min valid pairs"),
            ("YAMNET_DOA_OFFSET_DEG=-7", "env doa offset"),
            ("YAMNET_DOA_SMOOTH_ALPHA=0.70", "env doa smooth alpha"),
            ("YAMNET_DOA_HOLD_FRAMES=2", "env doa hold frames"),
            (
                "YAMNET_RECOGNITION_LOG_FILE=/tmp/yamnet-orangepi-recognition.csv",
                "env recognition log file",
            ),
            (
                "YAMNET_DOA_LOG_FILE=/tmp/yamnet-orangepi-doa.csv",
                "env doa log file",
            ),
        ] {
            assert!(env_file.contains(needle), "{label} drifted");
        }

        for (needle, label) in [
            ("--channel-mode", "cli channel mode flag"),
            ("--input-device", "cli input device flag"),
            ("--input-gain", "cli input gain flag"),
            ("--mic-preset", "cli mic preset flag"),
            ("--spatial-channels", "cli spatial channels flag"),
            ("--num-beams", "cli num beams flag"),
            ("--hop-sec", "cli hop sec flag"),
            ("--doa-min-rms", "cli doa min rms flag"),
            ("--doa-min-confidence", "cli doa min confidence flag"),
            ("--doa-min-valid-pairs", "cli doa min valid pairs flag"),
            ("--doa-offset-deg", "cli doa offset flag"),
            ("--doa-smooth-alpha", "cli doa smooth alpha flag"),
            ("--doa-hold-frames", "cli doa hold frames flag"),
            (
                "--doa-inlier-threshold-samples",
                "cli doa inlier threshold flag",
            ),
            ("--doa-jump-guard-deg", "cli doa jump guard flag"),
            ("--doa-jump-confirm-frames", "cli doa jump confirm flag"),
        ] {
            assert!(help.contains(needle), "{label} missing from CLI help");
        }

        assert!(help.contains("[default: first]"));
        assert!(help.contains("[default: auto]"));
    }
}
