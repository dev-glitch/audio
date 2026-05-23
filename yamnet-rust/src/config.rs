use crate::cli::{
    AudioProfileArg, CustomHeadThresholdSourceArg, DetectionProfileArg, DoaLagModeArg,
    DoaRoomProfileArg, RuntimeProfileArg, ToggleArg,
};
use crate::doa_tracker::DoaTrackerConfig;
use yamnet_rust::spatial::{SpatialDoaConfig, TdoaLagMode};

#[derive(Clone, Copy, Debug)]
pub(crate) struct DetectionTuningConfig {
    pub(crate) hop_sec: f32,
    pub(crate) smooth_window: usize,
    pub(crate) idle_hop_multiplier: usize,
    pub(crate) idle_onset_rms_ratio: f32,
    pub(crate) idle_active_hold_frames: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AudioTuningConfig {
    pub(crate) noise_alpha: f32,
    pub(crate) noise_reduction: f32,
    pub(crate) noise_update_rms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptiveIdleConfig {
    pub(crate) hop_multiplier: usize,
    pub(crate) onset_rms_ratio: f32,
    pub(crate) active_hold_frames: usize,
}

impl AdaptiveIdleConfig {
    pub(crate) fn sanitized(self) -> Self {
        Self {
            hop_multiplier: self.hop_multiplier.max(1),
            onset_rms_ratio: if self.onset_rms_ratio.is_finite() && self.onset_rms_ratio > 0.0 {
                self.onset_rms_ratio
            } else {
                1.10
            },
            active_hold_frames: self.active_hold_frames,
        }
    }
}

#[derive(Debug)]
pub(crate) struct AdaptiveIdleController {
    config: AdaptiveIdleConfig,
    pub(crate) prev_rms: Option<f32>,
    idle_phase: usize,
    active_cooldown_frames: usize,
}

impl AdaptiveIdleController {
    pub(crate) fn new(config: AdaptiveIdleConfig) -> Self {
        Self {
            config: config.sanitized(),
            prev_rms: None,
            idle_phase: 0,
            active_cooldown_frames: 0,
        }
    }

    pub(crate) fn set_prev_rms(&mut self, rms: f32) {
        self.prev_rms = Some(rms);
        self.idle_phase = 0;
    }

    pub(crate) fn should_skip(&mut self, rms: f32) -> bool {
        if self.prev_rms.is_none() {
            self.prev_rms = Some(rms);
            self.idle_phase = 0;
            return false;
        }
        let onset = self
            .prev_rms
            .is_some_and(|prev| prev > 1e-6 && rms / prev >= self.config.onset_rms_ratio);
        self.prev_rms = Some(rms);

        if self.config.hop_multiplier <= 1 || self.active_cooldown_frames > 0 || onset {
            self.idle_phase = 0;
            return false;
        }

        self.idle_phase += 1;
        if self.idle_phase < self.config.hop_multiplier {
            return true;
        }
        self.idle_phase = 0;
        false
    }

    pub(crate) fn note_inference_activity(&mut self, active: bool) {
        if active {
            self.active_cooldown_frames = self.config.active_hold_frames;
            self.idle_phase = 0;
        } else if self.active_cooldown_frames > 0 {
            self.active_cooldown_frames -= 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RuntimeProfile {
    OrangePi,
    M4,
    Generic,
}

fn room_profile_defaults(profile: DoaRoomProfileArg) -> (SpatialDoaConfig, DoaTrackerConfig) {
    match profile {
        DoaRoomProfileArg::Small => (
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                gcc_phat_min_hz: 350.0,
                gcc_phat_max_hz: 3200.0,
                robust_err_scale_samples: 0.65,
                pair_inlier_threshold_samples: 0.90,
                band_voting_enabled: true,
                band_count: 3,
                beam_scan_enabled: false,
                beam_scan_step_deg: 5.0,
            },
            DoaTrackerConfig {
                jump_guard_deg: 55.0,
                jump_confirm_frames: 3,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.005,
            },
        ),
        DoaRoomProfileArg::Default => (SpatialDoaConfig::default(), DoaTrackerConfig::default()),
        DoaRoomProfileArg::Open => (
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                gcc_phat_min_hz: 150.0,
                gcc_phat_max_hz: 6500.0,
                robust_err_scale_samples: 1.15,
                pair_inlier_threshold_samples: 1.60,
                band_voting_enabled: true,
                band_count: 3,
                beam_scan_enabled: false,
                beam_scan_step_deg: 5.0,
            },
            DoaTrackerConfig {
                jump_guard_deg: 100.0,
                jump_confirm_frames: 1,
                onset_rms_ratio: 0.0,
                onset_quiet_floor: 0.005,
            },
        ),
    }
}

fn detection_profile_defaults(profile: DetectionProfileArg) -> DetectionTuningConfig {
    match profile {
        DetectionProfileArg::Fast => DetectionTuningConfig {
            hop_sec: 0.64,
            smooth_window: 3,
            idle_hop_multiplier: 2,
            idle_onset_rms_ratio: 1.08,
            idle_active_hold_frames: 2,
        },
        DetectionProfileArg::Balanced => DetectionTuningConfig {
            hop_sec: 0.48,
            smooth_window: 4,
            idle_hop_multiplier: 1,
            idle_onset_rms_ratio: 1.10,
            idle_active_hold_frames: 3,
        },
        DetectionProfileArg::Accurate => DetectionTuningConfig {
            hop_sec: 0.32,
            smooth_window: 6,
            idle_hop_multiplier: 1,
            idle_onset_rms_ratio: 1.04,
            idle_active_hold_frames: 4,
        },
    }
}

pub(crate) fn resolve_detection_tuning(
    profile: DetectionProfileArg,
    hop_sec: Option<f32>,
    smooth_window: Option<usize>,
    idle_hop_multiplier: Option<usize>,
    idle_onset_rms_ratio: Option<f32>,
    idle_active_hold_frames: Option<usize>,
) -> DetectionTuningConfig {
    let mut tuning = detection_profile_defaults(profile);
    if let Some(value) = hop_sec {
        tuning.hop_sec = value;
    }
    if let Some(value) = smooth_window {
        tuning.smooth_window = value;
    }
    if let Some(value) = idle_hop_multiplier {
        tuning.idle_hop_multiplier = value;
    }
    if let Some(value) = idle_onset_rms_ratio {
        tuning.idle_onset_rms_ratio = value;
    }
    if let Some(value) = idle_active_hold_frames {
        tuning.idle_active_hold_frames = value;
    }
    tuning
}

fn audio_profile_defaults(profile: AudioProfileArg) -> AudioTuningConfig {
    match profile {
        AudioProfileArg::Clean => AudioTuningConfig {
            noise_alpha: 0.985,
            noise_reduction: 0.05,
            noise_update_rms: 0.02,
        },
        AudioProfileArg::Default => AudioTuningConfig {
            noise_alpha: 0.97,
            noise_reduction: 0.10,
            noise_update_rms: 0.03,
        },
        AudioProfileArg::Noisy => AudioTuningConfig {
            noise_alpha: 0.94,
            noise_reduction: 0.18,
            noise_update_rms: 0.05,
        },
    }
}

pub(crate) fn resolve_audio_tuning(
    profile: AudioProfileArg,
    noise_alpha: Option<f32>,
    noise_reduction: Option<f32>,
    noise_update_rms: Option<f32>,
) -> AudioTuningConfig {
    let mut tuning = audio_profile_defaults(profile);
    if let Some(value) = noise_alpha {
        tuning.noise_alpha = value;
    }
    if let Some(value) = noise_reduction {
        tuning.noise_reduction = value;
    }
    if let Some(value) = noise_update_rms {
        tuning.noise_update_rms = value;
    }
    tuning
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_spatial_doa_config(
    profile: DoaRoomProfileArg,
    lag_mode: Option<DoaLagModeArg>,
    gcc_min_hz: Option<f32>,
    gcc_max_hz: Option<f32>,
    robust_err_scale_samples: Option<f32>,
    pair_inlier_threshold_samples: Option<f32>,
    band_voting: Option<ToggleArg>,
    band_count: Option<usize>,
    beam_scan: Option<ToggleArg>,
    beam_scan_step_deg: Option<f32>,
) -> SpatialDoaConfig {
    let (mut spatial, _) = room_profile_defaults(profile);
    if let Some(mode) = lag_mode {
        spatial.lag_mode = match mode {
            DoaLagModeArg::XCorr => TdoaLagMode::XCorr,
            DoaLagModeArg::GccPhat => TdoaLagMode::GccPhat,
        };
    }
    if let Some(value) = gcc_min_hz {
        spatial.gcc_phat_min_hz = value;
    }
    if let Some(value) = gcc_max_hz {
        spatial.gcc_phat_max_hz = value;
    }
    if let Some(value) = robust_err_scale_samples {
        spatial.robust_err_scale_samples = value;
    }
    if let Some(value) = pair_inlier_threshold_samples {
        spatial.pair_inlier_threshold_samples = value;
    }
    if let Some(value) = band_voting {
        spatial.band_voting_enabled = matches!(value, ToggleArg::On);
    }
    if let Some(value) = band_count {
        spatial.band_count = value;
    }
    if let Some(value) = beam_scan {
        spatial.beam_scan_enabled = matches!(value, ToggleArg::On);
    }
    if let Some(value) = beam_scan_step_deg {
        spatial.beam_scan_step_deg = value;
    }
    spatial
}

pub(crate) fn resolve_doa_tracker_config(
    profile: DoaRoomProfileArg,
    jump_guard_deg: Option<f32>,
    jump_confirm_frames: Option<usize>,
    onset_rms_ratio: Option<f32>,
) -> DoaTrackerConfig {
    let (_, mut tracker) = room_profile_defaults(profile);
    if let Some(value) = jump_guard_deg {
        tracker.jump_guard_deg = value;
    }
    if let Some(value) = jump_confirm_frames {
        tracker.jump_confirm_frames = value;
    }
    if let Some(value) = onset_rms_ratio {
        tracker.onset_rms_ratio = value;
    }
    tracker
}

pub(crate) fn detect_runtime_profile(requested: RuntimeProfileArg) -> RuntimeProfile {
    match requested {
        RuntimeProfileArg::Orangepi => RuntimeProfile::OrangePi,
        RuntimeProfileArg::M4 => RuntimeProfile::M4,
        RuntimeProfileArg::Auto => {
            if cfg!(target_os = "linux") && std::env::consts::ARCH == "aarch64" {
                let candidates = [
                    "/proc/device-tree/model",
                    "/sys/firmware/devicetree/base/model",
                ];
                for path in candidates {
                    if let Ok(model) = std::fs::read_to_string(path) {
                        let lower = model.to_lowercase();
                        if lower.contains("orange pi")
                            || lower.contains("rk3588")
                            || lower.contains("rockchip")
                        {
                            return RuntimeProfile::OrangePi;
                        }
                    }
                }
            }
            if cfg!(target_os = "macos") && std::env::consts::ARCH == "aarch64" {
                return RuntimeProfile::M4;
            }
            RuntimeProfile::Generic
        }
    }
}

pub(crate) fn default_ort_threads(profile: RuntimeProfile, user_override: Option<usize>) -> usize {
    if let Some(v) = user_override {
        return v.max(1);
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    match profile {
        RuntimeProfile::OrangePi => 2usize.min(avail).max(1),
        RuntimeProfile::M4 => 6usize.min(avail).max(1),
        RuntimeProfile::Generic => 4usize.min(avail).max(1),
    }
}

pub(crate) fn default_capture_capacities(
    profile: RuntimeProfile,
    queue_override: Option<usize>,
    pool_override: Option<usize>,
) -> (usize, usize) {
    let default_queue = match profile {
        RuntimeProfile::OrangePi => 128,
        RuntimeProfile::M4 => 64,
        RuntimeProfile::Generic => 64,
    };
    let queue = queue_override.unwrap_or(default_queue).max(4);
    let default_pool = match profile {
        RuntimeProfile::OrangePi => queue.saturating_mul(3),
        RuntimeProfile::M4 => queue.saturating_mul(2),
        RuntimeProfile::Generic => queue.saturating_mul(2),
    }
    .max(8);
    let pool = pool_override.unwrap_or(default_pool).max(queue);
    (queue, pool)
}

pub(crate) fn resolve_doa_min_rms(
    spatial_enabled: bool,
    min_rms: f32,
    user_override: Option<f32>,
) -> anyhow::Result<f32> {
    let resolved = user_override.unwrap_or_else(|| {
        if spatial_enabled {
            min_rms.max(0.01)
        } else {
            min_rms.max(0.0)
        }
    });
    if !resolved.is_finite() || resolved < 0.0 {
        anyhow::bail!("--doa-min-rms must be finite and >= 0.0, got {resolved}");
    }
    Ok(resolved)
}

pub(crate) fn min_required_doa_pairs(spatial_channels: usize) -> usize {
    let total_pairs = spatial_channels.saturating_sub(1) * spatial_channels / 2;
    if total_pairs == 0 {
        return 0;
    }

    let floor = if spatial_channels >= 8 {
        6
    } else if spatial_channels >= 4 {
        3
    } else {
        1
    };

    floor.min(total_pairs)
}

pub(crate) fn resolve_doa_min_valid_pairs(
    spatial_enabled: bool,
    spatial_channels: usize,
    user_override: Option<usize>,
) -> usize {
    if !spatial_enabled {
        return 0;
    }
    let total_pairs = spatial_channels.saturating_sub(1) * spatial_channels / 2;
    user_override
        .unwrap_or_else(|| min_required_doa_pairs(spatial_channels))
        .min(total_pairs)
}

pub(crate) fn resolve_custom_head_thresholds(
    source: CustomHeadThresholdSourceArg,
    global_on: f32,
    global_off: f32,
    artifact: Option<(f32, f32)>,
) -> (f32, f32, bool) {
    match source {
        CustomHeadThresholdSourceArg::Global => (global_on, global_off, false),
        CustomHeadThresholdSourceArg::Artifact => {
            if let Some((on, off)) = artifact {
                (on, off, true)
            } else {
                (global_on, global_off, false)
            }
        }
    }
}

pub(crate) fn resolve_spatial_channels(
    requested_channels: usize,
    available_channels: usize,
    strict_startup: bool,
) -> anyhow::Result<usize> {
    if requested_channels <= 1 {
        return Ok(1);
    }
    if available_channels >= requested_channels {
        return Ok(requested_channels);
    }
    if strict_startup {
        anyhow::bail!(
            "Requested --spatial-channels {} but selected device can only provide {} spatial channel(s).",
            requested_channels,
            available_channels
        );
    }
    Ok(available_channels)
}

#[cfg(test)]
mod tests {
    use super::{
        min_required_doa_pairs, resolve_audio_tuning, resolve_custom_head_thresholds,
        resolve_detection_tuning, resolve_doa_min_rms, resolve_doa_min_valid_pairs,
        resolve_doa_tracker_config, resolve_spatial_channels, resolve_spatial_doa_config,
        AdaptiveIdleConfig, AdaptiveIdleController,
    };
    use crate::cli::{
        AudioProfileArg, CustomHeadThresholdSourceArg, DetectionProfileArg, DoaLagModeArg,
        DoaRoomProfileArg, ToggleArg,
    };
    use yamnet_rust::spatial::TdoaLagMode;

    #[test]
    fn strict_spatial_resolution_fails_on_mismatch() {
        let err = resolve_spatial_channels(8, 4, true).expect_err("strict mode should fail");
        assert!(err
            .to_string()
            .contains("Requested --spatial-channels 8 but selected device can only provide 4"));
    }

    #[test]
    fn lenient_spatial_resolution_falls_back() {
        let resolved =
            resolve_spatial_channels(8, 4, false).expect("lenient mode should fall back");
        assert_eq!(resolved, 4);
    }

    #[test]
    fn threshold_source_global_ignores_artifact() {
        let (on, off, used_artifact) = resolve_custom_head_thresholds(
            CustomHeadThresholdSourceArg::Global,
            0.7,
            0.5,
            Some((0.9, 0.1)),
        );
        assert_eq!(on, 0.7);
        assert_eq!(off, 0.5);
        assert!(!used_artifact);
    }

    #[test]
    fn threshold_source_artifact_prefers_artifact_then_falls_back() {
        let (on_art, off_art, used_artifact) = resolve_custom_head_thresholds(
            CustomHeadThresholdSourceArg::Artifact,
            0.7,
            0.5,
            Some((0.66, 0.44)),
        );
        assert_eq!(on_art, 0.66);
        assert_eq!(off_art, 0.44);
        assert!(used_artifact);

        let (on_fallback, off_fallback, used_artifact) =
            resolve_custom_head_thresholds(CustomHeadThresholdSourceArg::Artifact, 0.7, 0.5, None);
        assert_eq!(on_fallback, 0.7);
        assert_eq!(off_fallback, 0.5);
        assert!(!used_artifact);
    }

    #[test]
    fn accurate_detection_profile_prefers_more_frequent_updates() {
        let fast =
            resolve_detection_tuning(DetectionProfileArg::Fast, None, None, None, None, None);
        let accurate =
            resolve_detection_tuning(DetectionProfileArg::Accurate, None, None, None, None, None);
        assert!(accurate.hop_sec < fast.hop_sec);
        assert!(accurate.smooth_window > fast.smooth_window);
        assert_eq!(fast.idle_hop_multiplier, 2);
        assert_eq!(accurate.idle_hop_multiplier, 1);
    }

    #[test]
    fn explicit_detection_overrides_beat_profile_defaults() {
        let tuning = resolve_detection_tuning(
            DetectionProfileArg::Fast,
            Some(0.22),
            Some(7),
            Some(3),
            Some(1.03),
            Some(5),
        );
        assert!((tuning.hop_sec - 0.22).abs() < 1e-6);
        assert_eq!(tuning.smooth_window, 7);
        assert_eq!(tuning.idle_hop_multiplier, 3);
        assert!((tuning.idle_onset_rms_ratio - 1.03).abs() < 1e-6);
        assert_eq!(tuning.idle_active_hold_frames, 5);
    }

    #[test]
    fn noisy_audio_profile_prefers_stronger_noise_suppression() {
        let clean = resolve_audio_tuning(AudioProfileArg::Clean, None, None, None);
        let noisy = resolve_audio_tuning(AudioProfileArg::Noisy, None, None, None);
        assert!(noisy.noise_reduction > clean.noise_reduction);
        assert!(noisy.noise_update_rms >= clean.noise_update_rms);
        assert!(noisy.noise_alpha < clean.noise_alpha);
    }

    #[test]
    fn explicit_audio_overrides_beat_profile_defaults() {
        let tuning =
            resolve_audio_tuning(AudioProfileArg::Noisy, Some(0.91), Some(0.12), Some(0.08));
        assert!((tuning.noise_alpha - 0.91).abs() < 1e-6);
        assert!((tuning.noise_reduction - 0.12).abs() < 1e-6);
        assert!((tuning.noise_update_rms - 0.08).abs() < 1e-6);
    }

    #[test]
    fn adaptive_idle_skips_only_after_inactive_frame() {
        let mut idle = AdaptiveIdleController::new(AdaptiveIdleConfig {
            hop_multiplier: 2,
            onset_rms_ratio: 1.08,
            active_hold_frames: 2,
        });
        assert!(!idle.should_skip(0.02));
        idle.note_inference_activity(false);
        assert!(idle.should_skip(0.021));
        assert!(!idle.should_skip(0.021));
        idle.note_inference_activity(true);
        assert!(!idle.should_skip(0.021));
    }

    #[test]
    fn adaptive_idle_backs_off_on_onset() {
        let mut idle = AdaptiveIdleController::new(AdaptiveIdleConfig {
            hop_multiplier: 3,
            onset_rms_ratio: 1.05,
            active_hold_frames: 0,
        });
        assert!(!idle.should_skip(0.02));
        idle.note_inference_activity(false);
        assert!(idle.should_skip(0.0205));
        assert!(!idle.should_skip(0.023));
    }

    #[test]
    fn doa_min_rms_defaults_to_spatial_floor() {
        let resolved =
            resolve_doa_min_rms(true, 0.0, None).expect("default DoA RMS should resolve");
        assert!((resolved - 0.01).abs() < 1e-6);
        assert_eq!(min_required_doa_pairs(16), 6);
        assert_eq!(min_required_doa_pairs(4), 3);
        assert_eq!(min_required_doa_pairs(2), 1);
    }

    #[test]
    fn doa_min_valid_pairs_can_be_overridden_for_diagnostics() {
        assert_eq!(resolve_doa_min_valid_pairs(true, 16, None), 6);
        assert_eq!(resolve_doa_min_valid_pairs(true, 16, Some(1)), 1);
        assert_eq!(resolve_doa_min_valid_pairs(true, 2, Some(99)), 1);
        assert_eq!(resolve_doa_min_valid_pairs(false, 16, Some(1)), 0);
    }

    #[test]
    fn small_room_profile_prefers_tighter_reflection_guards() {
        let spatial = resolve_spatial_doa_config(
            DoaRoomProfileArg::Small,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let tracker = resolve_doa_tracker_config(DoaRoomProfileArg::Small, None, None, None);
        assert_eq!(spatial.lag_mode, TdoaLagMode::GccPhat);
        assert!(spatial.gcc_phat_min_hz >= 300.0);
        assert!(spatial.gcc_phat_max_hz <= 4000.0);
        assert!(spatial.pair_inlier_threshold_samples < 1.0);
        assert!(tracker.jump_guard_deg < 60.0);
        assert_eq!(tracker.jump_confirm_frames, 3);
    }

    #[test]
    fn explicit_doa_overrides_beat_room_profile_defaults() {
        let spatial = resolve_spatial_doa_config(
            DoaRoomProfileArg::Small,
            Some(DoaLagModeArg::XCorr),
            Some(123.0),
            Some(4567.0),
            Some(1.4),
            Some(2.2),
            None,
            None,
            Some(ToggleArg::On),
            Some(4.0),
        );
        let tracker =
            resolve_doa_tracker_config(DoaRoomProfileArg::Small, Some(88.0), Some(4), Some(1.5));
        assert_eq!(spatial.lag_mode, TdoaLagMode::XCorr);
        assert_eq!(spatial.gcc_phat_min_hz, 123.0);
        assert_eq!(spatial.gcc_phat_max_hz, 4567.0);
        assert_eq!(spatial.robust_err_scale_samples, 1.4);
        assert_eq!(spatial.pair_inlier_threshold_samples, 2.2);
        assert!(spatial.beam_scan_enabled);
        assert_eq!(spatial.beam_scan_step_deg, 4.0);
        assert_eq!(tracker.jump_guard_deg, 88.0);
        assert_eq!(tracker.jump_confirm_frames, 4);
        assert_eq!(tracker.onset_rms_ratio, 1.5);
    }
}
