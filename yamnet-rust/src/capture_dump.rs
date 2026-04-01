use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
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
        Self {
            prefix: prefix.into(),
            target_frames,
            sample_rate: sample_rate.max(1),
            device_name: device_name.into(),
            channel_mode: channel_mode.into(),
            spatial_channels,
            mono: Vec::with_capacity(target_frames),
            interleaved: Vec::with_capacity(target_frames.saturating_mul(spatial_channels.max(1))),
            finished: false,
        }
    }

    pub fn target_frames(&self) -> usize {
        self.target_frames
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
        }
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
    use super::{CaptureRecorder, ReplayCapture};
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

        let _ = fs::remove_file(&manifest);
        let _ = fs::remove_file(format!("{}_mono.f32le", prefix.to_string_lossy()));
        let _ = fs::remove_file(format!("{}_spatial.f32le", prefix.to_string_lossy()));
    }
}
