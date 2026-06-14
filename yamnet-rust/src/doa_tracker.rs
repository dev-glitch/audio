use yamnet_rust::spatial::{normalize_angle_deg, DoaEstimate};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DoaFrameDecision {
    pub(crate) raw_deg: Option<f32>,
    pub(crate) geometry_deg: Option<f32>,
    pub(crate) secondary_deg: Option<f32>,
    pub(crate) provisional_output_deg: Option<f32>,
    pub(crate) output_deg: Option<f32>,
    pub(crate) confidence: f32,
    pub(crate) beam_score: f32,
    pub(crate) geometry_pull_deg: Option<f32>,
    pub(crate) secondary_gap_deg: Option<f32>,
    pub(crate) best_err: Option<f32>,
    pub(crate) second_err: Option<f32>,
    pub(crate) valid_pairs: usize,
    pub(crate) status: DoaDecisionStatus,
    pub(crate) reason: DoaDecisionReason,
    pub(crate) jump_deg: Option<f32>,
    pub(crate) rms_ratio: Option<f32>,
    pub(crate) stale_frames: usize,
}

impl DoaFrameDecision {
    pub(crate) fn display_output_deg(self) -> Option<f32> {
        self.provisional_output_deg.or(self.output_deg)
    }

    pub(crate) fn display_status_name(self) -> &'static str {
        if self.provisional_output_deg.is_some() {
            "pending"
        } else {
            self.status.display_name()
        }
    }

    pub(crate) fn has_provisional_override(self) -> bool {
        self.provisional_output_deg.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum DoaDecisionStatus {
    Accepted,
    Held,
    Stale,
    #[default]
    Suppressed,
}

impl DoaDecisionStatus {
    pub(crate) fn csv_name(self) -> &'static str {
        match self {
            DoaDecisionStatus::Accepted => "accepted",
            DoaDecisionStatus::Held => "held",
            DoaDecisionStatus::Stale => "stale",
            DoaDecisionStatus::Suppressed => "suppressed",
        }
    }

    pub(crate) fn display_name(self) -> &'static str {
        match self {
            DoaDecisionStatus::Accepted => "fresh",
            DoaDecisionStatus::Held => "hold",
            DoaDecisionStatus::Stale => "stale",
            DoaDecisionStatus::Suppressed => "suppressed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum DoaDecisionReason {
    Accepted,
    AcceptedStrongJump,
    AcceptedOnsetJump,
    AcceptedConfirmedJump,
    #[default]
    NoEstimate,
    LowRms,
    LowConfidence,
    LowPairs,
    InvalidAngle,
    JumpGuardPending,
}

impl DoaDecisionReason {
    pub(crate) fn csv_name(self) -> &'static str {
        match self {
            DoaDecisionReason::Accepted => "accepted",
            DoaDecisionReason::AcceptedStrongJump => "accepted_strong_jump",
            DoaDecisionReason::AcceptedOnsetJump => "accepted_onset_jump",
            DoaDecisionReason::AcceptedConfirmedJump => "accepted_confirmed_jump",
            DoaDecisionReason::NoEstimate => "no_estimate",
            DoaDecisionReason::LowRms => "low_rms",
            DoaDecisionReason::LowConfidence => "low_confidence",
            DoaDecisionReason::LowPairs => "low_pairs",
            DoaDecisionReason::InvalidAngle => "invalid_angle",
            DoaDecisionReason::JumpGuardPending => "jump_guard_pending",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DoaJumpAction {
    AcceptNormal,
    AcceptStrongJump,
    AcceptOnsetJump,
    AcceptConfirmedJump,
    Delay,
}

const DOA_STALE_RESET_MULTIPLIER: usize = 3;
const DOA_WEAK_CONF_MULTIPLIER: f32 = 3.0;
const DOA_WEAK_CONF_MIN_BEAM_SCORE: f32 = 0.18;
const DOA_WEAK_CONF_MIN_ERR_CONTRAST: f32 = 0.12;

struct DoaSmoother {
    alpha: f32,
    state_xy: Option<(f32, f32)>,
}

impl DoaSmoother {
    fn new(alpha: f32) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 0.9999),
            state_xy: None,
        }
    }

    fn update_deg(&mut self, doa_deg: f32) -> f32 {
        if self.alpha <= 0.0 {
            return doa_deg;
        }
        let rad = doa_deg.to_radians();
        let x = rad.cos();
        let y = rad.sin();
        let (sx, sy) = match self.state_xy {
            None => (x, y),
            Some((sx, sy)) => {
                let a = self.alpha;
                let nx = a.mul_add(sx - x, x);
                let ny = a.mul_add(sy - y, y);
                let norm = nx.mul_add(nx, ny * ny).sqrt().max(1e-9);
                (nx / norm, ny / norm)
            }
        };
        self.state_xy = Some((sx, sy));
        sy.atan2(sx).to_degrees()
    }

    /// Hard-reset the smoother to a new angle. Used when a jump is accepted
    /// so the new direction takes effect immediately instead of requiring
    /// ~log(0.5)/log(alpha) frames to converge through EWA blending.
    fn reset_to_deg(&mut self, doa_deg: f32) {
        let rad = doa_deg.to_radians();
        self.state_xy = Some((rad.cos(), rad.sin()));
    }

    fn clear(&mut self) {
        self.state_xy = None;
    }
}

pub(crate) struct DoaTracker {
    smoother: DoaSmoother,
    last_output_deg: Option<f32>,
    rejected_frames: usize,
    hold_frames: usize,
    pub(crate) prev_rms: Option<f32>,
    pending_jump_deg: Option<f32>,
    pending_jump_streak: usize,
    config: DoaTrackerConfig,
}

impl DoaTracker {
    #[cfg(test)]
    fn new(alpha: f32, hold_frames: usize) -> Self {
        Self::with_config(alpha, hold_frames, DoaTrackerConfig::default())
    }

    pub(crate) fn with_config(alpha: f32, hold_frames: usize, config: DoaTrackerConfig) -> Self {
        Self {
            smoother: DoaSmoother::new(alpha),
            last_output_deg: None,
            rejected_frames: 0,
            hold_frames,
            prev_rms: None,
            pending_jump_deg: None,
            pending_jump_streak: 0,
            config: config.sanitized(),
        }
    }

    pub(crate) fn update(
        &mut self,
        estimate: Option<DoaEstimate>,
        rms: f32,
        min_rms: f32,
        min_confidence: f32,
        min_valid_pairs: usize,
        offset_deg: f32,
    ) -> DoaFrameDecision {
        let rms_ratio = compute_rms_ratio(self.prev_rms, rms);
        let jump_deg = estimate.as_ref().and_then(|est| {
            self.last_output_deg.map(|prev| {
                let candidate_output = normalize_angle_deg(est.raw_deg + offset_deg);
                angle_distance_deg(candidate_output, prev)
            })
        });
        let mut decision = DoaFrameDecision {
            raw_deg: estimate.as_ref().map(|est| est.raw_deg),
            geometry_deg: estimate.as_ref().map(|est| est.geometry_deg),
            secondary_deg: estimate.as_ref().and_then(|est| est.secondary_deg),
            provisional_output_deg: None,
            output_deg: None,
            confidence: estimate.as_ref().map(|est| est.confidence).unwrap_or(0.0),
            beam_score: estimate.as_ref().map(|est| est.beam_score).unwrap_or(0.0),
            geometry_pull_deg: estimate
                .as_ref()
                .map(|est| angle_distance_deg(est.raw_deg, est.geometry_deg)),
            secondary_gap_deg: estimate.as_ref().and_then(|est| {
                est.secondary_deg
                    .map(|secondary| angle_distance_deg(est.geometry_deg, secondary))
            }),
            best_err: estimate
                .as_ref()
                .and_then(|est| est.best_err.is_finite().then_some(est.best_err)),
            second_err: estimate
                .as_ref()
                .and_then(|est| est.second_err.is_finite().then_some(est.second_err)),
            valid_pairs: estimate.as_ref().map(|est| est.valid_pairs).unwrap_or(0),
            status: DoaDecisionStatus::Suppressed,
            reason: DoaDecisionReason::NoEstimate,
            jump_deg,
            rms_ratio,
            stale_frames: self.rejected_frames,
        };

        let accepted = match estimate.as_ref() {
            None => {
                decision.reason = DoaDecisionReason::NoEstimate;
                false
            }
            Some(_) if rms < min_rms => {
                decision.reason = DoaDecisionReason::LowRms;
                false
            }
            Some(est) if est.confidence < min_confidence => {
                decision.reason = DoaDecisionReason::LowConfidence;
                false
            }
            Some(est) if est.valid_pairs < min_valid_pairs => {
                decision.reason = DoaDecisionReason::LowPairs;
                false
            }
            Some(est) if weak_confidence_without_support(est, min_confidence) => {
                decision.reason = DoaDecisionReason::LowConfidence;
                false
            }
            Some(est) if !est.raw_deg.is_finite() => {
                decision.reason = DoaDecisionReason::InvalidAngle;
                false
            }
            Some(_) => true,
        };

        if accepted {
            let est = estimate.as_ref().expect("accepted estimate must exist");
            let raw = est.raw_deg;
            let candidate_output = normalize_angle_deg(raw + offset_deg);
            match self.jump_action(candidate_output, est.confidence, min_confidence, rms) {
                DoaJumpAction::Delay => {
                    decision.provisional_output_deg = Some(candidate_output);
                    decision.reason = DoaDecisionReason::JumpGuardPending;
                    let delayed = self.reject(decision);
                    self.prev_rms = Some(rms);
                    return delayed;
                }
                DoaJumpAction::AcceptNormal => {
                    decision.reason = DoaDecisionReason::Accepted;
                }
                DoaJumpAction::AcceptStrongJump => {
                    decision.reason = DoaDecisionReason::AcceptedStrongJump;
                }
                DoaJumpAction::AcceptOnsetJump => {
                    decision.reason = DoaDecisionReason::AcceptedOnsetJump;
                }
                DoaJumpAction::AcceptConfirmedJump => {
                    decision.reason = DoaDecisionReason::AcceptedConfirmedJump;
                }
            }

            self.clear_pending_jump();
            // On accepted jumps, hard-reset the smoother so the new angle
            // takes effect immediately. Without this, alpha=0.92 means the
            // new angle only gets 8% weight and it takes ~12 frames (~6s)
            // to converge — the primary cause of the -66° sticking bug.
            let is_jump = matches!(
                decision.reason,
                DoaDecisionReason::AcceptedStrongJump
                    | DoaDecisionReason::AcceptedOnsetJump
                    | DoaDecisionReason::AcceptedConfirmedJump
            );
            let smoothed = if is_jump {
                self.smoother.reset_to_deg(raw);
                raw
            } else {
                self.smoother.update_deg(raw)
            };
            let output = normalize_angle_deg(smoothed + offset_deg);
            self.last_output_deg = Some(output);
            self.rejected_frames = 0;
            decision.stale_frames = 0;
            decision.output_deg = Some(output);
            decision.status = DoaDecisionStatus::Accepted;
            self.prev_rms = Some(rms);
            return decision;
        }

        self.clear_pending_jump();
        let rejected = self.reject(decision);
        self.prev_rms = Some(rms);
        rejected
    }

    fn jump_action(
        &mut self,
        candidate_output: f32,
        confidence: f32,
        min_confidence: f32,
        rms: f32,
    ) -> DoaJumpAction {
        const DOA_JUMP_CONFIDENCE_MARGIN: f32 = 0.20;
        const DOA_JUMP_CONFIDENCE_FLOOR: f32 = 0.45;

        let Some(prev) = self.last_output_deg else {
            return DoaJumpAction::AcceptNormal;
        };
        let jump_deg = angle_distance_deg(candidate_output, prev);
        if jump_deg <= self.config.jump_guard_deg {
            return DoaJumpAction::AcceptNormal;
        }

        let strong_jump = confidence
            >= (min_confidence + DOA_JUMP_CONFIDENCE_MARGIN).max(DOA_JUMP_CONFIDENCE_FLOOR);
        if strong_jump {
            return DoaJumpAction::AcceptStrongJump;
        }
        if self.has_fresh_onset(rms) {
            return DoaJumpAction::AcceptOnsetJump;
        }

        let pending_match_deg = (self.config.jump_guard_deg * 0.4).clamp(10.0, 30.0);

        match self.pending_jump_deg {
            Some(pending) if angle_distance_deg(candidate_output, pending) <= pending_match_deg => {
                self.pending_jump_streak = self.pending_jump_streak.saturating_add(1);
            }
            _ => {
                self.pending_jump_deg = Some(candidate_output);
                self.pending_jump_streak = 1;
            }
        }

        if self.pending_jump_streak < self.config.jump_confirm_frames {
            DoaJumpAction::Delay
        } else {
            DoaJumpAction::AcceptConfirmedJump
        }
    }

    fn clear_pending_jump(&mut self) {
        self.pending_jump_deg = None;
        self.pending_jump_streak = 0;
    }

    fn has_fresh_onset(&self, rms: f32) -> bool {
        if self.config.onset_rms_ratio <= 0.0 {
            return false;
        }

        let Some(prev_rms) = self.prev_rms else {
            return false;
        };
        // Only trigger onset when transitioning from genuine quiet to sound.
        // The previous frame must be below the quiet floor — this prevents
        // normal speech-level fluctuations (which routinely exceed 8% RMS
        // change) from bypassing the jump guard on every frame.
        if prev_rms > self.config.onset_quiet_floor {
            return false;
        }
        rms >= prev_rms * self.config.onset_rms_ratio
    }

    fn reject(&mut self, mut decision: DoaFrameDecision) -> DoaFrameDecision {
        if let Some(prev) = self.last_output_deg {
            self.rejected_frames = self.rejected_frames.saturating_add(1);
            decision.output_deg = Some(prev);
            decision.stale_frames = self.rejected_frames;
            decision.status = if self.rejected_frames <= self.hold_frames {
                DoaDecisionStatus::Held
            } else {
                DoaDecisionStatus::Stale
            };
            let max_stale_frames = self
                .hold_frames
                .saturating_mul(DOA_STALE_RESET_MULTIPLIER)
                .max(self.hold_frames.saturating_add(1));
            if self.rejected_frames > max_stale_frames {
                self.last_output_deg = None;
                self.smoother.clear();
                self.rejected_frames = 0;
                decision.output_deg = None;
                decision.stale_frames = 0;
                decision.status = DoaDecisionStatus::Suppressed;
            }
            return decision;
        }

        self.last_output_deg = None;
        self.smoother.clear();
        self.rejected_frames = 0;
        decision.stale_frames = 0;
        decision.status = DoaDecisionStatus::Suppressed;
        decision
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DoaTrackerConfig {
    pub(crate) jump_guard_deg: f32,
    pub(crate) jump_confirm_frames: usize,
    pub(crate) onset_rms_ratio: f32,
    /// If previous-frame RMS is above this floor, onset detection is suppressed.
    /// This prevents normal speech-level fluctuations from triggering onset
    /// bypass. Only genuine silence → sound transitions (prev_rms below this
    /// floor, current rms above onset_rms_ratio × prev_rms) qualify.
    pub(crate) onset_quiet_floor: f32,
}

impl Default for DoaTrackerConfig {
    fn default() -> Self {
        Self {
            jump_guard_deg: 75.0,
            jump_confirm_frames: 2,
            onset_rms_ratio: 2.5,
            onset_quiet_floor: 0.005,
        }
    }
}

impl DoaTrackerConfig {
    fn sanitized(self) -> Self {
        Self {
            jump_guard_deg: if self.jump_guard_deg.is_finite() {
                self.jump_guard_deg.max(5.0)
            } else {
                75.0
            },
            jump_confirm_frames: self.jump_confirm_frames.max(1),
            onset_rms_ratio: if self.onset_rms_ratio.is_finite() {
                self.onset_rms_ratio
            } else {
                2.5
            },
            onset_quiet_floor: if self.onset_quiet_floor.is_finite() {
                self.onset_quiet_floor.max(0.0)
            } else {
                0.005
            },
        }
    }
}

pub(crate) fn angle_distance_deg(a: f32, b: f32) -> f32 {
    normalize_angle_deg(a - b).abs()
}

fn compute_rms_ratio(prev_rms: Option<f32>, rms: f32) -> Option<f32> {
    let prev = prev_rms?;
    if prev <= 1e-9 {
        if rms <= 1e-9 {
            Some(1.0)
        } else {
            None
        }
    } else {
        Some(rms / prev)
    }
}

fn weak_confidence_without_support(est: &DoaEstimate, min_confidence: f32) -> bool {
    let weak_confidence_floor =
        (min_confidence * DOA_WEAK_CONF_MULTIPLIER).max(min_confidence + 1e-6);
    if est.confidence >= weak_confidence_floor {
        return false;
    }
    if est.beam_score >= DOA_WEAK_CONF_MIN_BEAM_SCORE {
        return false;
    }

    let err_contrast = if est.best_err.is_finite() && est.second_err.is_finite() {
        let denom = est.second_err.abs().max(1e-6);
        ((est.second_err - est.best_err) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    err_contrast < DOA_WEAK_CONF_MIN_ERR_CONTRAST
}

#[cfg(test)]
mod tests {
    use super::{DoaDecisionReason, DoaDecisionStatus, DoaTracker, DoaTrackerConfig};
    use smallvec::SmallVec;
    use yamnet_rust::spatial::{DoaCandidate, DoaEstimate};

    #[allow(clippy::too_many_arguments)]
    fn estimate(
        raw_deg: f32,
        geometry_deg: f32,
        secondary_deg: Option<f32>,
        confidence: f32,
        beam_score: f32,
        best_err: f32,
        second_err: f32,
        valid_pairs: usize,
    ) -> DoaEstimate {
        let mut candidates = SmallVec::new();
        candidates.push(DoaCandidate {
            angle_deg: raw_deg,
            geometry_deg,
            confidence,
            beam_score,
            best_err,
            second_err,
            valid_pairs,
        });
        if let Some(secondary_deg) = secondary_deg {
            candidates.push(DoaCandidate {
                angle_deg: secondary_deg,
                geometry_deg: secondary_deg,
                confidence: confidence * 0.8,
                beam_score: 0.0,
                best_err: second_err,
                second_err: f32::INFINITY,
                valid_pairs,
            });
        }
        DoaEstimate {
            raw_deg,
            geometry_deg,
            secondary_deg,
            confidence,
            beam_score,
            best_err,
            second_err,
            valid_pairs,
            candidates,
        }
    }

    #[test]
    fn doa_tracker_holds_last_good_angle_for_three_frames() {
        let mut tracker = DoaTracker::new(0.0, 3);
        let accepted = tracker.update(
            Some(estimate(12.0, 12.0, Some(58.0), 0.8, 0.0, 0.1, 0.4, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));
        assert_eq!(accepted.provisional_output_deg, None);
        assert_eq!(accepted.status, DoaDecisionStatus::Accepted);
        assert_eq!(accepted.reason, DoaDecisionReason::Accepted);

        for _ in 0..3 {
            let held = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
            assert_eq!(held.output_deg, Some(12.0));
            assert_eq!(held.status, DoaDecisionStatus::Held);
            assert_eq!(held.reason, DoaDecisionReason::NoEstimate);
        }

        let stale = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
        assert_eq!(stale.output_deg, Some(12.0));
        assert_eq!(stale.status, DoaDecisionStatus::Stale);
        assert_eq!(stale.reason, DoaDecisionReason::NoEstimate);
        assert_eq!(stale.stale_frames, 4);
    }

    #[test]
    fn doa_tracker_delays_weak_large_jumps_until_confirmed() {
        let mut tracker = DoaTracker::new(0.0, 3);
        let accepted = tracker.update(
            Some(estimate(12.0, 12.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));

        let first_jump = tracker.update(
            Some(estimate(150.0, 150.0, Some(-40.0), 0.28, 0.0, 0.1, 0.5, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(first_jump.output_deg, Some(12.0));
        assert_eq!(first_jump.provisional_output_deg, Some(150.0));
        assert_eq!(first_jump.display_output_deg(), Some(150.0));
        assert_eq!(first_jump.status, DoaDecisionStatus::Held);
        assert_eq!(first_jump.reason, DoaDecisionReason::JumpGuardPending);
        assert_eq!(first_jump.display_status_name(), "pending");

        let confirmed_jump = tracker.update(
            Some(estimate(148.0, 148.0, Some(-44.0), 0.28, 0.0, 0.1, 0.5, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(confirmed_jump.output_deg, Some(148.0));
        assert_eq!(confirmed_jump.provisional_output_deg, None);
        assert_eq!(confirmed_jump.status, DoaDecisionStatus::Accepted);
        assert_eq!(
            confirmed_jump.reason,
            DoaDecisionReason::AcceptedConfirmedJump
        );
    }

    #[test]
    fn doa_tracker_allows_large_jump_on_fresh_onset() {
        // Onset bypass requires prev_rms <= onset_quiet_floor (0.004 here)
        // and current rms >= prev_rms * onset_rms_ratio.
        let mut tracker = DoaTracker::with_config(
            0.0,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 2,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.004,
            },
        );
        let accepted = tracker.update(
            Some(estimate(12.0, 12.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.003, // quiet frame: below onset_quiet_floor
            0.001,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));

        let onset_jump = tracker.update(
            Some(estimate(150.0, 150.0, Some(-42.0), 0.28, 0.0, 0.1, 0.5, 8)),
            0.012, // loud frame: 4× the prev_rms, well above onset_rms_ratio of 2.5×
            0.001,
            0.15,
            4,
            0.0,
        );
        assert_eq!(onset_jump.output_deg, Some(150.0));
        assert_eq!(onset_jump.status, DoaDecisionStatus::Accepted);
        assert_eq!(onset_jump.reason, DoaDecisionReason::AcceptedOnsetJump);
    }

    #[test]
    fn doa_tracker_onset_does_not_fire_during_normal_speech() {
        // Normal speech fluctuations (e.g. 0.10 -> 0.115, an 8% increase)
        // should NOT trigger onset bypass when prev_rms is above onset_quiet_floor.
        let mut tracker = DoaTracker::with_config(
            0.0,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 3,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.005,
            },
        );
        let accepted = tracker.update(
            Some(estimate(12.0, 12.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.10, // speech-level RMS, well above onset_quiet_floor
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));

        // Jump attempt during speech — onset should NOT fire, jump should be delayed
        let jump_attempt = tracker.update(
            Some(estimate(150.0, 150.0, Some(-42.0), 0.28, 0.0, 0.1, 0.5, 8)),
            0.115, // 15% increase, but prev is above quiet floor
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(jump_attempt.status, DoaDecisionStatus::Held);
        assert_eq!(jump_attempt.reason, DoaDecisionReason::JumpGuardPending);
    }

    #[test]
    fn doa_smoother_resets_on_accepted_jump() {
        // With alpha=0.92, a normal update from -60 to 45 would give ~-51.6
        // on the first frame. With reset, it should snap to 45 immediately.
        let mut tracker = DoaTracker::with_config(
            0.92,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 2,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.005,
            },
        );
        // Establish at -60 deg
        let est_a = tracker.update(
            Some(estimate(-60.0, -60.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.003, // quiet: below onset_quiet_floor
            0.001,
            0.001,
            4,
            0.0,
        );
        assert_eq!(est_a.status, DoaDecisionStatus::Accepted);
        let output_a = est_a.output_deg.unwrap();
        assert!(
            (output_a - (-60.0)).abs() < 2.0,
            "initial angle should be ~-60, got {}",
            output_a
        );

        // Jump to 45 deg via onset (prev was quiet)
        let est_b = tracker.update(
            Some(estimate(45.0, 45.0, None, 0.3, 0.0, 0.1, 0.4, 8)),
            0.12, // loud onset from quiet
            0.001,
            0.001,
            4,
            0.0,
        );
        assert_eq!(est_b.status, DoaDecisionStatus::Accepted);
        assert_eq!(est_b.reason, DoaDecisionReason::AcceptedOnsetJump);
        let output_b = est_b.output_deg.unwrap();
        // With smoother reset, output should snap to 45, not be pulled to ~-51.6
        assert!(
            (output_b - 45.0).abs() < 2.0,
            "jump output should snap to ~45 with smoother reset, got {}",
            output_b
        );
    }

    #[test]
    fn doa_smoother_resets_on_strong_large_jump() {
        let mut tracker = DoaTracker::with_config(
            0.92,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 2,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.005,
            },
        );
        let accepted = tracker.update(
            Some(estimate(-60.0, -60.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.status, DoaDecisionStatus::Accepted);

        let strong_jump = tracker.update(
            Some(estimate(45.0, 45.0, None, 0.50, 0.0, 0.1, 0.5, 8)),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(strong_jump.status, DoaDecisionStatus::Accepted);
        assert_eq!(strong_jump.reason, DoaDecisionReason::AcceptedStrongJump);
        let output = strong_jump.output_deg.unwrap();
        assert!(
            (output - 45.0).abs() < 2.0,
            "strong jump output should snap to ~45 with smoother reset, got {}",
            output
        );
    }

    #[test]
    fn doa_smoother_resets_on_confirmed_large_jump() {
        let mut tracker = DoaTracker::with_config(
            0.92,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 2,
                onset_rms_ratio: 2.5,
                onset_quiet_floor: 0.005,
            },
        );
        let accepted = tracker.update(
            Some(estimate(-60.0, -60.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.status, DoaDecisionStatus::Accepted);

        let pending = tracker.update(
            Some(estimate(45.0, 45.0, None, 0.28, 0.0, 0.1, 0.5, 8)),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(pending.status, DoaDecisionStatus::Held);
        assert_eq!(pending.reason, DoaDecisionReason::JumpGuardPending);

        let confirmed = tracker.update(
            Some(estimate(46.0, 46.0, None, 0.28, 0.0, 0.1, 0.5, 8)),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(confirmed.status, DoaDecisionStatus::Accepted);
        assert_eq!(confirmed.reason, DoaDecisionReason::AcceptedConfirmedJump);
        let output = confirmed.output_deg.unwrap();
        assert!(
            (output - 46.0).abs() < 2.0,
            "confirmed jump output should snap to ~46 with smoother reset, got {}",
            output
        );
    }

    #[test]
    fn doa_tracker_drops_stale_heading_after_extended_rejections() {
        let mut tracker = DoaTracker::new(0.0, 2);
        let accepted = tracker.update(
            Some(estimate(18.0, 18.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(18.0));

        let mut last = accepted;
        for _ in 0..8 {
            last = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
        }

        assert_eq!(last.status, DoaDecisionStatus::Suppressed);
        assert_eq!(last.output_deg, None);
        assert_eq!(last.reason, DoaDecisionReason::NoEstimate);
    }

    #[test]
    fn doa_tracker_resets_smoother_after_stale_heading_is_dropped() {
        let mut tracker = DoaTracker::new(0.70, 1);
        let accepted = tracker.update(
            Some(estimate(0.0, 0.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(0.0));

        let mut last = accepted;
        for _ in 0..4 {
            last = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
        }
        assert_eq!(last.status, DoaDecisionStatus::Suppressed);
        assert_eq!(last.output_deg, None);

        let reacquired = tracker.update(
            Some(estimate(90.0, 90.0, None, 0.8, 0.0, 0.1, 0.4, 8)),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(reacquired.status, DoaDecisionStatus::Accepted);
        let output = reacquired
            .output_deg
            .expect("accepted DoA should be visible");
        assert!(
            (output - 90.0).abs() <= 1.0,
            "fresh heading after stale reset should not be pulled by the old smoother state, got {output}"
        );
    }

    #[test]
    fn doa_tracker_rejects_weak_confidence_without_support() {
        let mut tracker = DoaTracker::new(0.0, 2);
        let decision = tracker.update(
            Some(estimate(
                24.0,
                24.0,
                None,
                0.00003,
                0.05,
                0.35,
                f32::INFINITY,
                8,
            )),
            0.1,
            0.01,
            0.00002,
            4,
            0.0,
        );
        assert_eq!(decision.status, DoaDecisionStatus::Suppressed);
        assert_eq!(decision.reason, DoaDecisionReason::LowConfidence);
        assert_eq!(decision.output_deg, None);
        assert_eq!(decision.provisional_output_deg, None);
    }

    #[test]
    fn doa_tracker_accepts_weak_confidence_when_beam_support_is_strong() {
        let mut tracker = DoaTracker::new(0.0, 2);
        let decision = tracker.update(
            Some(estimate(
                24.0,
                24.0,
                Some(66.0),
                0.00003,
                0.26,
                0.18,
                0.44,
                8,
            )),
            0.1,
            0.01,
            0.00002,
            4,
            0.0,
        );
        assert_eq!(decision.status, DoaDecisionStatus::Accepted);
        assert_eq!(decision.reason, DoaDecisionReason::Accepted);
        assert_eq!(decision.output_deg, Some(24.0));
    }
}
