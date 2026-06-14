use crate::cli::{DetectionProfileArg, DoaLagModeArg, DoaRoomProfileArg};
use crate::direction::MultiSourceCandidate;
use crate::doa_tracker::DoaFrameDecision;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use yamnet_rust::{
    display::angle_to_arrow,
    spatial::{DoaSector, MicPreset},
};

pub(crate) struct DoaLogWriter {
    writer: BufWriter<File>,
    room_profile: String,
    lag_mode: String,
    preset: String,
    sector: String,
    rows_since_flush: usize,
}

const FRAME_LOG_FLUSH_INTERVAL: usize = 16;

impl DoaLogWriter {
    pub(crate) fn new(
        path: &str,
        room_profile: DoaRoomProfileArg,
        lag_mode: DoaLagModeArg,
        preset: MicPreset,
        sector: DoaSector,
    ) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,provisional_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector"
        )?;
        writer.flush()?;

        Ok(Self {
            writer,
            room_profile: room_profile.cli_name().to_string(),
            lag_mode: lag_mode.cli_name().to_string(),
            preset: preset.cli_name().to_string(),
            sector: sector.cli_name().to_string(),
            rows_since_flush: 0,
        })
    }

    pub(crate) fn write_frame(
        &mut self,
        timestamp_ms: u128,
        rms: f32,
        decision: DoaFrameDecision,
    ) -> anyhow::Result<()> {
        writeln!(
            self.writer,
            "{timestamp_ms},{:.6},{},{},{},{},{},{:.6},{:.6},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            rms,
            csv_opt_f32(decision.raw_deg),
            csv_opt_f32(decision.geometry_deg),
            csv_opt_f32(decision.secondary_deg),
            csv_opt_f32(decision.provisional_output_deg),
            csv_opt_f32(decision.output_deg),
            decision.confidence,
            decision.beam_score,
            csv_opt_f32(decision.geometry_pull_deg),
            csv_opt_f32(decision.secondary_gap_deg),
            csv_opt_f32(decision.best_err),
            csv_opt_f32(decision.second_err),
            decision.valid_pairs,
            decision.status.csv_name(),
            decision.reason.csv_name(),
            csv_opt_f32(decision.jump_deg),
            csv_opt_f32(decision.rms_ratio),
            decision.stale_frames,
            self.room_profile,
            self.lag_mode,
            self.preset,
            self.sector
        )?;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= FRAME_LOG_FLUSH_INTERVAL {
            self.writer.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct MultiSourceLogCandidate<'a> {
    rank: usize,
    angle_deg: f32,
    arrow: &'a str,
    label: &'a str,
    source_type: &'a str,
    confidence: f32,
    beam_score: f32,
    custom_label: Option<&'a str>,
    custom_score: Option<f32>,
    human_label: Option<&'a str>,
    human_score: Option<f32>,
}

#[derive(Serialize)]
struct MultiSourceLogFrame<'a> {
    timestamp_ms: u128,
    rms: f32,
    primary: Option<MultiSourceLogCandidate<'a>>,
    candidates: Vec<MultiSourceLogCandidate<'a>>,
}

pub(crate) struct MultiSourceLogWriter {
    writer: BufWriter<File>,
    rows_since_flush: usize,
}

impl MultiSourceLogWriter {
    pub(crate) fn new(path: &str) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        Ok(Self {
            writer: BufWriter::new(file),
            rows_since_flush: 0,
        })
    }

    pub(crate) fn write_frame(
        &mut self,
        timestamp_ms: u128,
        rms: f32,
        candidates: &[MultiSourceCandidate],
    ) -> anyhow::Result<()> {
        let candidates_payload: Vec<MultiSourceLogCandidate<'_>> = candidates
            .iter()
            .map(|candidate| MultiSourceLogCandidate {
                rank: candidate.rank,
                angle_deg: candidate.angle_deg,
                arrow: angle_to_arrow(candidate.angle_deg),
                label: candidate.label.as_str(),
                source_type: candidate.source_type.as_str(),
                confidence: candidate.confidence,
                beam_score: candidate.beam_score,
                custom_label: candidate.custom_label.as_deref(),
                custom_score: candidate.custom_score,
                human_label: candidate.human_label.as_deref(),
                human_score: candidate.human_score,
            })
            .collect();
        let primary = candidates_payload
            .first()
            .map(|candidate| MultiSourceLogCandidate {
                rank: candidate.rank,
                angle_deg: candidate.angle_deg,
                arrow: candidate.arrow,
                label: candidate.label,
                source_type: candidate.source_type,
                confidence: candidate.confidence,
                beam_score: candidate.beam_score,
                custom_label: candidate.custom_label,
                custom_score: candidate.custom_score,
                human_label: candidate.human_label,
                human_score: candidate.human_score,
            });
        serde_json::to_writer(
            &mut self.writer,
            &MultiSourceLogFrame {
                timestamp_ms,
                rms,
                primary,
                candidates: candidates_payload,
            },
        )?;
        self.writer.write_all(b"\n")?;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= FRAME_LOG_FLUSH_INTERVAL {
            self.writer.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecognitionFrameStatus {
    Active,
    Monitoring,
    SkippedLowRms,
    SkippedIdle,
    NoPrediction,
}

impl RecognitionFrameStatus {
    fn csv_name(self) -> &'static str {
        match self {
            RecognitionFrameStatus::Active => "active",
            RecognitionFrameStatus::Monitoring => "monitoring",
            RecognitionFrameStatus::SkippedLowRms => "skipped_low_rms",
            RecognitionFrameStatus::SkippedIdle => "skipped_idle",
            RecognitionFrameStatus::NoPrediction => "no_prediction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecognitionFrameReason {
    TargetsLatched,
    CustomHeadLatched,
    MonitoringOnly,
    MinRms,
    AdaptiveIdle,
    NoValidBeam,
}

impl RecognitionFrameReason {
    fn csv_name(self) -> &'static str {
        match self {
            RecognitionFrameReason::TargetsLatched => "targets_latched",
            RecognitionFrameReason::CustomHeadLatched => "custom_head_latched",
            RecognitionFrameReason::MonitoringOnly => "monitoring_only",
            RecognitionFrameReason::MinRms => "min_rms",
            RecognitionFrameReason::AdaptiveIdle => "adaptive_idle",
            RecognitionFrameReason::NoValidBeam => "no_valid_beam",
        }
    }
}

pub(crate) struct RecognitionLogWriter {
    writer: BufWriter<File>,
    rows_since_flush: usize,
}

impl RecognitionLogWriter {
    pub(crate) fn new(path: &str) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,shown_labels,suppressed_labels,targets,custom_heads"
        )?;
        writer.flush()?;
        Ok(Self {
            writer,
            rows_since_flush: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_frame(
        &mut self,
        timestamp_ms: u128,
        rms: f32,
        status: RecognitionFrameStatus,
        reason: RecognitionFrameReason,
        detection_profile: DetectionProfileArg,
        top1_label: Option<&str>,
        top1_score: Option<f32>,
        shown_labels: &str,
        suppressed_labels: &str,
        targets: &str,
        custom_heads: &str,
    ) -> anyhow::Result<()> {
        writeln!(
            self.writer,
            "{timestamp_ms},{:.6},{},{},{},{},{},{},{},{},{}",
            rms,
            status.csv_name(),
            reason.csv_name(),
            detection_profile.cli_name(),
            csv_opt_text(top1_label),
            csv_opt_f32(top1_score),
            csv_text(shown_labels),
            csv_text(suppressed_labels),
            csv_text(targets),
            csv_text(custom_heads),
        )?;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= FRAME_LOG_FLUSH_INTERVAL {
            self.writer.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_recognition_log_if_enabled(
    log: Option<&mut RecognitionLogWriter>,
    timestamp_ms: u128,
    rms: f32,
    status: RecognitionFrameStatus,
    reason: RecognitionFrameReason,
    detection_profile: DetectionProfileArg,
    top1_label: Option<&str>,
    top1_score: Option<f32>,
    shown_labels: &str,
    suppressed_labels: &str,
    targets: &str,
    custom_heads: &str,
) {
    if let Some(log) = log {
        if let Err(err) = log.write_frame(
            timestamp_ms,
            rms,
            status,
            reason,
            detection_profile,
            top1_label,
            top1_score,
            shown_labels,
            suppressed_labels,
            targets,
            custom_heads,
        ) {
            eprintln!("Recognition log write error: {}", err);
        }
    }
}

pub(crate) fn write_multi_source_log_if_enabled(
    log: Option<&mut MultiSourceLogWriter>,
    timestamp_ms: u128,
    rms: f32,
    candidates: &[MultiSourceCandidate],
) {
    if let Some(log) = log {
        if let Err(err) = log.write_frame(timestamp_ms, rms, candidates) {
            eprintln!("Multi-source log write error: {}", err);
        }
    }
}

fn csv_opt_f32(value: Option<f32>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.6}"),
        _ => String::new(),
    }
}

fn csv_opt_text(value: Option<&str>) -> String {
    value.map(csv_text).unwrap_or_default()
}

fn csv_text(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let sanitized = value.replace('"', "'").replace(['\n', '\r'], " ");
    format!("\"{sanitized}\"")
}

#[cfg(test)]
mod tests {
    use super::{DoaLogWriter, MultiSourceLogWriter};
    use crate::cli::{DoaLagModeArg, DoaRoomProfileArg};
    use crate::direction::{MultiSourceCandidate, MultiSourceLabelType};
    use crate::doa_tracker::{DoaDecisionReason, DoaDecisionStatus, DoaFrameDecision};
    use serde_json::Value;
    use std::fs;
    use yamnet_rust::spatial::{DoaSector, MicPreset};

    #[test]
    fn doa_log_writer_emits_header_and_frame() {
        let path = std::env::temp_dir().join(format!(
            "yamnet_doa_log_test_{}_{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock should be after epoch")
                .as_nanos()
        ));
        let path_str = path.to_str().expect("temp path should be utf-8");
        let mut writer = DoaLogWriter::new(
            path_str,
            DoaRoomProfileArg::Small,
            DoaLagModeArg::GccPhat,
            MicPreset::Uma16,
            DoaSector::Front,
        )
        .expect("logger");
        writer
            .write_frame(
                123,
                0.25,
                DoaFrameDecision {
                    raw_deg: Some(15.0),
                    geometry_deg: Some(14.0),
                    secondary_deg: Some(-32.0),
                    provisional_output_deg: Some(16.0),
                    output_deg: Some(12.0),
                    confidence: 0.5,
                    beam_score: 0.33,
                    geometry_pull_deg: Some(1.0),
                    secondary_gap_deg: Some(44.0),
                    best_err: Some(0.1),
                    second_err: Some(0.3),
                    valid_pairs: 7,
                    status: DoaDecisionStatus::Accepted,
                    reason: DoaDecisionReason::AcceptedOnsetJump,
                    jump_deg: Some(38.0),
                    rms_ratio: Some(1.2),
                    stale_frames: 0,
                },
            )
            .expect("log write");
        writer
            .write_frame(
                124,
                0.300,
                DoaFrameDecision {
                    raw_deg: Some(80.0),
                    geometry_deg: Some(79.0),
                    secondary_deg: None,
                    provisional_output_deg: None,
                    output_deg: Some(80.0),
                    confidence: 0.28,
                    beam_score: 0.45,
                    geometry_pull_deg: Some(1.0),
                    secondary_gap_deg: None,
                    best_err: Some(0.2),
                    second_err: None,
                    valid_pairs: 8,
                    status: DoaDecisionStatus::Accepted,
                    reason: DoaDecisionReason::AcceptedConfirmedJump,
                    jump_deg: Some(90.0),
                    rms_ratio: None,
                    stale_frames: 0,
                },
            )
            .expect("log write");
        drop(writer);

        let contents = fs::read_to_string(&path).expect("log file should exist");
        let mut lines = contents.lines();
        let header = lines.next().expect("header line");
        let row = lines.next().expect("data row");
        let confirmed_row = lines.next().expect("confirmed jump row");
        assert_eq!(
            header,
            "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,provisional_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector"
        );
        assert!(row.contains("123,0.250000,15.000000,14.000000,-32.000000,16.000000,12.000000,0.500000,0.330000,1.000000,44.000000,0.100000,0.300000,7,accepted,accepted_onset_jump,38.000000,1.200000,0,small,gcc-phat,uma16,front"));
        assert!(confirmed_row.contains("124,0.300000,80.000000,79.000000,,,80.000000,0.280000,0.450000,1.000000,,0.200000,,8,accepted,accepted_confirmed_jump,90.000000,,0,small,gcc-phat,uma16,front"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn multi_source_log_writer_emits_jsonl_frame() {
        let path = std::env::temp_dir().join(format!(
            "yamnet_multi_source_log_test_{}_{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock should be after epoch")
                .as_nanos()
        ));
        let path_str = path.to_str().expect("temp path should be utf-8");
        let mut writer = MultiSourceLogWriter::new(path_str).expect("logger");
        writer
            .write_frame(
                456,
                0.12,
                &[MultiSourceCandidate {
                    rank: 1,
                    angle_deg: 90.0,
                    label: "Speech".to_string(),
                    source_type: MultiSourceLabelType::Human,
                    confidence: 0.44,
                    beam_score: 0.31,
                    custom_label: Some("rescue_combined".to_string()),
                    custom_score: Some(0.77),
                    human_label: Some("Speech".to_string()),
                    human_score: Some(0.61),
                }],
            )
            .expect("log write");
        drop(writer);

        let contents = fs::read_to_string(&path).expect("log file should exist");
        let row: Value = serde_json::from_str(contents.trim()).expect("valid jsonl row");
        assert_eq!(row["timestamp_ms"], 456);
        assert_eq!(row["primary"]["arrow"], "→");
        assert_eq!(row["primary"]["label"], "Speech");
        assert_eq!(row["primary"]["source_type"], "human_vocalization");
        assert_eq!(row["candidates"][0]["custom_label"], "rescue_combined");
        assert_eq!(row["candidates"][0]["human_score"], 0.61);

        let _ = fs::remove_file(path);
    }
}
