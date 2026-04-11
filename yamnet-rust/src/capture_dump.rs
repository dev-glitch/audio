use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const CAPTURE_MANIFEST_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplayCaptureManifest {
    pub version: u32,
    pub created_at_utc: String,
    pub device_name: String,
    pub channel_mode: String,
    pub sample_rate: u32,
    pub mono_channels: usize,
    pub spatial_channels: usize,
    pub mono_frames: usize,
    pub interleaved_frames: usize,
    pub mono_path: String,
    pub interleaved_path: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub trigger_reason: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub known_angle_deg: Option<f32>,
    #[serde(default)]
    pub trigger_timestamp_ms: Option<u128>,
    #[serde(default)]
    pub trigger_offset_frames: Option<usize>,
    #[serde(default)]
    pub pre_roll_frames: Option<usize>,
    #[serde(default)]
    pub post_roll_frames: Option<usize>,
}

pub struct CaptureRecorder {
    prefix: PathBuf,
    target_frames: usize,
    sample_rate: u32,
    device_name: String,
    channel_mode: String,
    spatial_channels: usize,
    mono: Vec<f32>,
    interleaved: Vec<f32>,
    label: Option<String>,
    trigger_reason: Option<String>,
    notes: Option<String>,
    known_angle_deg: Option<f32>,
    trigger_timestamp_ms: Option<u128>,
    trigger_offset_frames: Option<usize>,
    pre_roll_frames: Option<usize>,
    post_roll_frames: Option<usize>,
    finished: bool,
}

impl CaptureRecorder {
    pub fn new(
        prefix: impl Into<PathBuf>,
        capture_sec: f32,
        sample_rate: u32,
        spatial_channels: usize,
        device_name: impl Into<String>,
        channel_mode: impl Into<String>,
    ) -> Self {
        let target_frames =
            ((capture_sec.max(0.1) * sample_rate.max(1) as f32).ceil() as usize).max(1);
        Self::with_target_frames(
            prefix,
            target_frames,
            sample_rate,
            spatial_channels,
            device_name,
            channel_mode,
        )
    }

    pub fn with_target_frames(
        prefix: impl Into<PathBuf>,
        target_frames: usize,
        sample_rate: u32,
        spatial_channels: usize,
        device_name: impl Into<String>,
        channel_mode: impl Into<String>,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            target_frames: target_frames.max(1),
            sample_rate: sample_rate.max(1),
            device_name: device_name.into(),
            channel_mode: channel_mode.into(),
            spatial_channels,
            mono: Vec::with_capacity(target_frames),
            interleaved: Vec::with_capacity(target_frames.saturating_mul(spatial_channels.max(1))),
            label: None,
            trigger_reason: None,
            notes: None,
            known_angle_deg: None,
            trigger_timestamp_ms: None,
            trigger_offset_frames: None,
            pre_roll_frames: None,
            post_roll_frames: None,
            finished: false,
        }
    }

    pub fn target_frames(&self) -> usize {
        self.target_frames
    }

    pub fn set_metadata(
        &mut self,
        label: Option<String>,
        trigger_reason: Option<String>,
        notes: Option<String>,
        known_angle_deg: Option<f32>,
    ) {
        self.label = label;
        self.trigger_reason = trigger_reason;
        self.notes = notes;
        self.known_angle_deg = known_angle_deg.filter(|value| value.is_finite());
    }

    pub fn set_incident_metadata(
        &mut self,
        trigger_timestamp_ms: Option<u128>,
        trigger_offset_frames: Option<usize>,
        pre_roll_frames: Option<usize>,
        post_roll_frames: Option<usize>,
    ) {
        self.trigger_timestamp_ms = trigger_timestamp_ms;
        self.trigger_offset_frames = trigger_offset_frames;
        self.pre_roll_frames = pre_roll_frames;
        self.post_roll_frames = post_roll_frames;
    }

    pub fn is_complete(&self) -> bool {
        if self.finished {
            return true;
        }
        let mono_ready = self.mono.len() >= self.target_frames;
        let interleaved_ready = self.spatial_channels <= 1
            || self.interleaved.len() / self.spatial_channels >= self.target_frames;
        mono_ready && interleaved_ready
    }

    pub fn record_mono_chunk(&mut self, chunk: &[f32]) {
        if self.finished || chunk.is_empty() || self.mono.len() >= self.target_frames {
            return;
        }
        let remaining = self.target_frames - self.mono.len();
        self.mono
            .extend_from_slice(&chunk[..chunk.len().min(remaining)]);
    }

    pub fn record_interleaved_chunk(&mut self, chunk: &[f32]) {
        if self.finished
            || self.spatial_channels <= 1
            || chunk.is_empty()
            || self.interleaved.len() / self.spatial_channels >= self.target_frames
        {
            return;
        }
        let remaining_frames = self.target_frames - self.interleaved.len() / self.spatial_channels;
        let keep_samples = remaining_frames
            .saturating_mul(self.spatial_channels)
            .min(chunk.len());
        self.interleaved.extend_from_slice(&chunk[..keep_samples]);
    }

    pub fn finalize(&mut self) -> Result<PathBuf> {
        let manifest = self.build_manifest();
        let manifest_path = manifest_path_for_prefix(&self.prefix);
        if let Some(parent) = manifest_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        write_f32le(Path::new(&manifest.mono_path), &self.mono)?;
        if let Some(path) = &manifest.interleaved_path {
            write_f32le(Path::new(path), &self.interleaved)?;
        }
        let file = File::create(&manifest_path)?;
        serde_json::to_writer_pretty(BufWriter::new(file), &manifest)?;
        self.finished = true;
        Ok(manifest_path)
    }

    fn build_manifest(&self) -> ReplayCaptureManifest {
        ReplayCaptureManifest {
            version: CAPTURE_MANIFEST_VERSION,
            created_at_utc: Utc::now().to_rfc3339(),
            device_name: self.device_name.clone(),
            channel_mode: self.channel_mode.clone(),
            sample_rate: self.sample_rate,
            mono_channels: 1,
            spatial_channels: self.spatial_channels,
            mono_frames: self.mono.len(),
            interleaved_frames: if self.spatial_channels > 1 {
                self.interleaved.len() / self.spatial_channels
            } else {
                0
            },
            mono_path: data_path_for_prefix(&self.prefix, "mono")
                .to_string_lossy()
                .to_string(),
            interleaved_path: (self.spatial_channels > 1).then(|| {
                data_path_for_prefix(&self.prefix, "spatial")
                    .to_string_lossy()
                    .to_string()
            }),
            label: self.label.clone(),
            trigger_reason: self.trigger_reason.clone(),
            notes: self.notes.clone(),
            known_angle_deg: self.known_angle_deg,
            trigger_timestamp_ms: self.trigger_timestamp_ms,
            trigger_offset_frames: self.trigger_offset_frames,
            pre_roll_frames: self.pre_roll_frames,
            post_roll_frames: self.post_roll_frames,
        }
    }
}

pub struct IncidentCaptureManager {
    base_dir: PathBuf,
    pre_roll_frames: usize,
    post_roll_frames: usize,
    cooldown_ms: u128,
    sample_rate: u32,
    spatial_channels: usize,
    device_name: String,
    channel_mode: String,
    mono_history: VecDeque<f32>,
    interleaved_history: VecDeque<f32>,
    active: Option<CaptureRecorder>,
    completed_manifests: VecDeque<PathBuf>,
    cooldown_until_ms: u128,
}

impl IncidentCaptureManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base_dir: impl Into<PathBuf>,
        pre_roll_sec: f32,
        post_roll_sec: f32,
        cooldown_sec: f32,
        sample_rate: u32,
        spatial_channels: usize,
        device_name: impl Into<String>,
        channel_mode: impl Into<String>,
    ) -> Self {
        let sample_rate = sample_rate.max(1);
        let pre_roll_frames = ((pre_roll_sec.max(0.0) * sample_rate as f32).ceil() as usize).max(0);
        let post_roll_frames =
            ((post_roll_sec.max(0.1) * sample_rate as f32).ceil() as usize).max(1);
        let cooldown_ms = (cooldown_sec.max(0.0) * 1000.0).round() as u128;
        Self {
            base_dir: base_dir.into(),
            pre_roll_frames,
            post_roll_frames,
            cooldown_ms,
            sample_rate,
            spatial_channels,
            device_name: device_name.into(),
            channel_mode: channel_mode.into(),
            mono_history: VecDeque::with_capacity(pre_roll_frames.max(1)),
            interleaved_history: VecDeque::with_capacity(
                pre_roll_frames
                    .saturating_mul(spatial_channels.max(1))
                    .max(1),
            ),
            active: None,
            completed_manifests: VecDeque::new(),
            cooldown_until_ms: 0,
        }
    }

    pub fn observe_mono_chunk(&mut self, chunk: &[f32]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        push_history(&mut self.mono_history, chunk, self.pre_roll_frames);
        if let Some(active) = self.active.as_mut() {
            active.record_mono_chunk(chunk);
        }
        self.maybe_finalize_active()
    }

    pub fn observe_interleaved_chunk(&mut self, chunk: &[f32]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.spatial_channels > 1 {
            push_history(
                &mut self.interleaved_history,
                chunk,
                self.pre_roll_frames.saturating_mul(self.spatial_channels),
            );
            if let Some(active) = self.active.as_mut() {
                active.record_interleaved_chunk(chunk);
            }
        }
        self.maybe_finalize_active()
    }

    pub fn trigger(&mut self, label: &str, trigger_reason: &str, timestamp_ms: u128) -> Result<()> {
        if self.active.is_some() || timestamp_ms < self.cooldown_until_ms {
            return Ok(());
        }

        let total_frames = self
            .pre_roll_frames
            .saturating_add(self.post_roll_frames)
            .max(1);
        let safe_label = sanitize_label_fragment(label);
        let prefix = self
            .base_dir
            .join(format!("incident_{timestamp_ms:012}_{safe_label}"));
        let mut recorder = CaptureRecorder::with_target_frames(
            prefix,
            total_frames,
            self.sample_rate,
            self.spatial_channels,
            self.device_name.clone(),
            self.channel_mode.clone(),
        );
        recorder.set_metadata(
            Some(label.to_string()),
            Some(trigger_reason.to_string()),
            Some(format!(
                "incident_capture;preroll_sec={:.2};postroll_sec={:.2}",
                self.pre_roll_frames as f32 / self.sample_rate as f32,
                self.post_roll_frames as f32 / self.sample_rate as f32
            )),
            None,
        );
        recorder.set_incident_metadata(
            Some(timestamp_ms),
            Some(self.pre_roll_frames),
            Some(self.pre_roll_frames),
            Some(self.post_roll_frames),
        );

        if !self.mono_history.is_empty() {
            let prefill: Vec<f32> = self.mono_history.iter().copied().collect();
            recorder.record_mono_chunk(&prefill);
        }
        if self.spatial_channels > 1 && !self.interleaved_history.is_empty() {
            let prefill: Vec<f32> = self.interleaved_history.iter().copied().collect();
            recorder.record_interleaved_chunk(&prefill);
        }

        self.cooldown_until_ms = timestamp_ms.saturating_add(self.cooldown_ms);
        self.active = Some(recorder);
        self.maybe_finalize_active()
    }

    pub fn take_completed_manifests(&mut self) -> Vec<PathBuf> {
        self.completed_manifests.drain(..).collect()
    }

    pub fn finalize_active(&mut self) -> Result<Option<PathBuf>> {
        if let Some(active) = self.active.as_mut() {
            let path = active.finalize()?;
            self.active = None;
            self.completed_manifests.push_back(path.clone());
            Ok(Some(path))
        } else {
            Ok(None)
        }
    }

    fn maybe_finalize_active(&mut self) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(CaptureRecorder::is_complete)
        {
            let path = self
                .active
                .as_mut()
                .expect("active incident recorder must exist")
                .finalize()?;
            self.active = None;
            self.completed_manifests.push_back(path);
        }
        Ok(())
    }
}

pub struct ReplayCapture {
    manifest: ReplayCaptureManifest,
    mono: Vec<f32>,
    interleaved: Vec<f32>,
    cursor_frames: usize,
}

impl ReplayCapture {
    pub fn from_manifest(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open replay manifest at {}", path.display()))?;
        let manifest: ReplayCaptureManifest = serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("Failed to parse replay manifest at {}", path.display()))?;
        if manifest.version != CAPTURE_MANIFEST_VERSION {
            anyhow::bail!(
                "Unsupported capture manifest version {} (expected {})",
                manifest.version,
                CAPTURE_MANIFEST_VERSION
            );
        }
        let mono = read_f32le(Path::new(&manifest.mono_path))
            .with_context(|| format!("Failed to load mono capture {}", manifest.mono_path))?;
        if mono.len() < manifest.mono_frames {
            anyhow::bail!(
                "Mono capture shorter than manifest declares: {} < {} frames",
                mono.len(),
                manifest.mono_frames
            );
        }
        let interleaved = if let Some(path) = &manifest.interleaved_path {
            let data = read_f32le(Path::new(path))
                .with_context(|| format!("Failed to load spatial capture {}", path))?;
            let expected = manifest
                .interleaved_frames
                .saturating_mul(manifest.spatial_channels.max(1));
            if data.len() < expected {
                anyhow::bail!(
                    "Spatial capture shorter than manifest declares: {} < {} samples",
                    data.len(),
                    expected
                );
            }
            data
        } else {
            Vec::new()
        };

        Ok(Self {
            manifest,
            mono,
            interleaved,
            cursor_frames: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }

    pub fn spatial_channels(&self) -> usize {
        self.manifest.spatial_channels
    }

    pub fn device_name(&self) -> &str {
        &self.manifest.device_name
    }

    pub fn channel_mode(&self) -> &str {
        &self.manifest.channel_mode
    }

    pub fn label(&self) -> Option<&str> {
        self.manifest.label.as_deref()
    }

    pub fn known_angle_deg(&self) -> Option<f32> {
        self.manifest.known_angle_deg
    }

    pub fn total_frames(&self) -> usize {
        self.manifest
            .mono_frames
            .min(if self.manifest.spatial_channels > 1 {
                self.manifest.interleaved_frames
            } else {
                self.manifest.mono_frames
            })
    }

    pub fn is_exhausted(&self) -> bool {
        self.cursor_frames >= self.total_frames()
    }

    pub fn feed_next(
        &mut self,
        frames: usize,
        mono_out: &mut Vec<f32>,
        interleaved_out: &mut Vec<f32>,
    ) -> bool {
        if frames == 0 || self.is_exhausted() {
            mono_out.clear();
            interleaved_out.clear();
            return false;
        }
        let take_frames = frames.min(self.total_frames() - self.cursor_frames);
        let mono_start = self.cursor_frames;
        let mono_end = mono_start + take_frames;
        mono_out.clear();
        mono_out.extend_from_slice(&self.mono[mono_start..mono_end]);

        interleaved_out.clear();
        if self.manifest.spatial_channels > 1 {
            let ch = self.manifest.spatial_channels;
            let sample_start = mono_start * ch;
            let sample_end = mono_end * ch;
            interleaved_out.extend_from_slice(&self.interleaved[sample_start..sample_end]);
        }
        self.cursor_frames = mono_end;
        true
    }
}

fn manifest_path_for_prefix(prefix: &Path) -> PathBuf {
    with_suffix(prefix, "manifest.json")
}

fn data_path_for_prefix(prefix: &Path, label: &str) -> PathBuf {
    with_suffix(prefix, &format!("{label}.f32le"))
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let prefix_str = prefix.to_string_lossy();
    PathBuf::from(format!("{prefix_str}_{suffix}"))
}

fn push_history(history: &mut VecDeque<f32>, chunk: &[f32], max_len: usize) {
    if max_len == 0 || chunk.is_empty() {
        return;
    }
    // Fast path: if the chunk alone fills the history, just replace entirely.
    if chunk.len() >= max_len {
        history.clear();
        history.extend(&chunk[chunk.len() - max_len..]);
        return;
    }
    // Bulk drain excess upfront instead of per-sample pop_front.
    let overflow = (history.len() + chunk.len()).saturating_sub(max_len);
    if overflow > 0 {
        history.drain(..overflow);
    }
    history.extend(chunk.iter().copied());
}

fn sanitize_label_fragment(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if matches!(ch, '-' | '_' | ' ') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "incident".to_string()
    } else {
        trimmed.to_string()
    }
}

fn write_f32le(path: &Path, data: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for &value in data {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn read_f32le(path: &Path) -> Result<Vec<f32>> {
    let mut bytes = Vec::new();
    let mut reader = BufReader::new(File::open(path)?);
    reader.read_to_end(&mut bytes)?;
    if bytes.len() % std::mem::size_of::<f32>() != 0 {
        anyhow::bail!(
            "Capture file {} is not a multiple of 4 bytes",
            path.display()
        );
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{CaptureRecorder, IncidentCaptureManager, ReplayCapture};
    use std::fs;

    #[test]
    fn recorder_round_trips_manifest_and_samples() {
        let prefix = std::env::temp_dir().join(format!(
            "yamnet_capture_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let mut recorder = CaptureRecorder::new(&prefix, 0.1, 16_000, 2, "Test Device", "first");
        recorder.set_metadata(
            Some("known_angle_test".to_string()),
            Some("manual".to_string()),
            Some("bench".to_string()),
            Some(37.5),
        );
        recorder.record_mono_chunk(&vec![0.1; 900]);
        recorder.record_mono_chunk(&vec![0.2; 900]);
        recorder.record_interleaved_chunk(&vec![0.3; 1800]);
        recorder.record_interleaved_chunk(&vec![0.4; 1800]);
        assert!(recorder.is_complete());
        let manifest = recorder.finalize().expect("finalize should work");

        let mut replay = ReplayCapture::from_manifest(&manifest).expect("replay should load");
        let mut mono = Vec::new();
        let mut spatial = Vec::new();
        assert!(replay.feed_next(800, &mut mono, &mut spatial));
        assert_eq!(mono.len(), 800);
        assert_eq!(spatial.len(), 1600);
        assert_eq!(replay.sample_rate(), 16_000);
        assert_eq!(replay.spatial_channels(), 2);
        assert_eq!(replay.channel_mode(), "first");
        assert_eq!(replay.label(), Some("known_angle_test"));
        assert_eq!(replay.known_angle_deg(), Some(37.5));

        let _ = fs::remove_file(&manifest);
        let _ = fs::remove_file(format!("{}_mono.f32le", prefix.to_string_lossy()));
        let _ = fs::remove_file(format!("{}_spatial.f32le", prefix.to_string_lossy()));
    }

    #[test]
    fn incident_manager_keeps_preroll_and_postroll() {
        let base = std::env::temp_dir().join(format!(
            "yamnet_incident_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let mut manager =
            IncidentCaptureManager::new(&base, 0.5, 0.5, 0.0, 10, 2, "Test Device", "first");
        manager
            .observe_mono_chunk(&[1.0, 2.0, 3.0])
            .expect("observe mono");
        manager
            .observe_interleaved_chunk(&[11.0, 12.0, 21.0, 22.0, 31.0, 32.0])
            .expect("observe spatial");
        manager
            .observe_mono_chunk(&[4.0, 5.0, 6.0])
            .expect("observe mono");
        manager
            .observe_interleaved_chunk(&[41.0, 42.0, 51.0, 52.0, 61.0, 62.0])
            .expect("observe spatial");

        manager
            .trigger("speech_onset", "speech_like_onset", 1234)
            .expect("trigger incident");
        manager
            .observe_mono_chunk(&[7.0, 8.0, 9.0])
            .expect("observe mono");
        manager
            .observe_interleaved_chunk(&[71.0, 72.0, 81.0, 82.0, 91.0, 92.0])
            .expect("observe spatial");
        manager
            .observe_mono_chunk(&[10.0, 11.0])
            .expect("observe mono");
        manager
            .observe_interleaved_chunk(&[101.0, 102.0, 111.0, 112.0])
            .expect("observe spatial");

        let manifests = manager.take_completed_manifests();
        assert_eq!(manifests.len(), 1);
        let manifest = &manifests[0];
        let mut replay = ReplayCapture::from_manifest(manifest).expect("replay should load");
        let mut mono = Vec::new();
        let mut spatial = Vec::new();
        assert!(replay.feed_next(16, &mut mono, &mut spatial));
        assert_eq!(
            mono,
            vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
        assert_eq!(spatial.len(), 20);

        let _ = fs::remove_file(manifest);
        let prefix = manifest
            .to_string_lossy()
            .trim_end_matches("_manifest.json")
            .to_string();
        let _ = fs::remove_file(format!("{prefix}_mono.f32le"));
        let _ = fs::remove_file(format!("{prefix}_spatial.f32le"));
    }
}
