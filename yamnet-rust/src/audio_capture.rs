//! Audio capture module optimized for UMA-16 (16-channel, 48kHz) and other devices.
//! Supports multi-channel input with configurable channel selection/averaging.

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use crossbeam::queue::ArrayQueue;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[derive(Clone, Debug)]
pub struct InputDeviceInfo {
    pub name: String,
    pub channels: u16,
    pub sample_rate: u32,
    pub sample_format: SampleFormat,
}

impl InputDeviceInfo {
    pub fn looks_like_uma16(&self) -> bool {
        let n = self.name.to_lowercase();
        // Keep this permissive; users may see "miniDSP UMA-16", "UMA16", etc.
        n.contains("uma-16") || n.contains("uma16") || n.contains("minidsp")
    }
}

/// Channel selection strategy for multi-channel devices
#[derive(Clone, Copy, Debug)]
pub enum ChannelMode {
    /// Use only the first channel
    First,
    /// Average all channels (simple beamforming)
    Average,
    /// Pick the loudest channel per callback buffer (energy-based)
    Auto,
    /// Use a specific channel (0-indexed)
    Select(usize),
}

pub struct AudioCapture {
    #[allow(dead_code)]
    stream: cpal::Stream,
    pub buffer_queue: Arc<ArrayQueue<Vec<f32>>>,
    /// Optional interleaved multi-channel capture queue (frame-major, channel-minor).
    pub interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    dropped_samples: Arc<AtomicU64>,
    pub actual_sample_rate: u32,
    pub actual_channels: u16,
    /// Number of channels stored in `interleaved_queue` (0 when disabled).
    pub interleaved_channels: u16,
    pub device_name: String,
}

impl AudioCapture {
    pub fn list_input_devices() -> Result<()> {
        let host = cpal::default_host();
        let devices = host
            .input_devices()
            .context("Failed to enumerate input devices")?;

        let mut any = false;
        for (idx, device) in devices.enumerate() {
            any = true;
            let name = device.name().unwrap_or_else(|_| "<unknown>".to_string());
            match device.default_input_config() {
                Ok(cfg) => {
                    println!(
                        "[{}] {} - {}ch @ {}Hz ({})",
                        idx,
                        name,
                        cfg.channels(),
                        cfg.sample_rate().0,
                        cfg.sample_format()
                    );
                }
                Err(err) => {
                    println!("[{}] {} - (no default config: {})", idx, name, err);
                }
            }
        }

        if !any {
            println!("No input devices found.");
        }

        Ok(())
    }

    pub fn probe_input_device(
        device_query: Option<&str>,
        prefer_uma16: bool,
    ) -> Result<InputDeviceInfo> {
        let host = cpal::default_host();
        let device = pick_input_device_auto(&host, device_query, prefer_uma16)?;

        let name = device
            .name()
            .context("Failed to query input device name")?;
        let default_config = device
            .default_input_config()
            .context("No default input config")?;

        Ok(InputDeviceInfo {
            name,
            channels: default_config.channels(),
            sample_rate: default_config.sample_rate().0,
            sample_format: default_config.sample_format(),
        })
    }

    pub fn new(buffer_size: usize) -> Result<Self> {
        Self::with_channel_mode(buffer_size, ChannelMode::Average)
    }

    pub fn with_channel_mode(buffer_size: usize, channel_mode: ChannelMode) -> Result<Self> {
        Self::with_device_and_channel_mode(buffer_size, channel_mode, None)
    }

    pub fn with_device_and_channel_mode(
        buffer_size: usize,
        channel_mode: ChannelMode,
        device_query: Option<&str>,
    ) -> Result<Self> {
        Self::with_device_and_channel_mode_and_interleaved(
            buffer_size,
            channel_mode,
            device_query,
            None,
        )
    }

    /// Create an audio capture stream and optionally also capture interleaved multi-channel frames.
    ///
    /// `interleaved_channels_limit`: if `Some(n)`, the interleaved queue stores the first `n`
    /// channels from the device (clamped to available channels). Interleaved capture is enabled
    /// only when `n >= 2` after clamping.
    pub fn with_device_and_channel_mode_and_interleaved(
        buffer_size: usize,
        channel_mode: ChannelMode,
        device_query: Option<&str>,
        interleaved_channels_limit: Option<usize>,
    ) -> Result<Self> {
        Self::with_device_and_channel_mode_and_interleaved_prefer(
            buffer_size,
            channel_mode,
            device_query,
            interleaved_channels_limit,
            false,
        )
    }

    /// Same as `with_device_and_channel_mode_and_interleaved`, but if `prefer_uma16` is true and
    /// `device_query` is None, attempts to select a UMA-16 device by name before falling back to
    /// the system default input device.
    pub fn with_device_and_channel_mode_and_interleaved_prefer(
        buffer_size: usize,
        channel_mode: ChannelMode,
        device_query: Option<&str>,
        interleaved_channels_limit: Option<usize>,
        prefer_uma16: bool,
    ) -> Result<Self> {
        let host = cpal::default_host();
        let device = pick_input_device_auto(&host, device_query, prefer_uma16)?;

        let device_name = device
            .name()
            .context("Failed to query input device name")?;
        println!("Input device: {}", device_name);

        // Get default config - most reliable cross-platform approach
        let default_config = device
            .default_input_config()
            .context("No default input config")?;

        let channels = default_config.channels();
        let sample_rate = default_config.sample_rate().0;
        let sample_format = default_config.sample_format();

        println!(
            "Device config: {}ch @ {}Hz ({})",
            channels, sample_rate, sample_format
        );

        // Use device's preferred buffer size
        let config = cpal::StreamConfig {
            channels,
            sample_rate: default_config.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let queue = Arc::new(ArrayQueue::new(buffer_size.max(4)));
        let interleaved_channels = interleaved_channels_limit
            .unwrap_or(0)
            .min(channels as usize);
        let (interleaved_queue, interleaved_channels) = if interleaved_channels >= 2 {
            (
                Some(Arc::new(ArrayQueue::new(buffer_size.max(4)))),
                interleaved_channels as u16,
            )
        } else {
            (None, 0u16)
        };
        let dropped_samples = Arc::new(AtomicU64::new(0));
        let ch_count = channels as usize;

        let stream = match sample_format {
            SampleFormat::F32 => build_input_stream::<f32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::I16 => build_input_stream::<i16>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::U16 => build_input_stream::<u16>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::I8 => build_input_stream::<i8>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::U8 => build_input_stream::<u8>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::I32 => build_input_stream::<i32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::U32 => build_input_stream::<u32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            SampleFormat::F64 => build_input_stream::<f64>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                interleaved_queue.clone(),
                interleaved_channels as usize,
                dropped_samples.clone(),
            )?,
            other => anyhow::bail!("Unsupported input sample format: {other}"),
        };

        stream.play()?;

        Ok(AudioCapture {
            stream,
            buffer_queue: queue,
            interleaved_queue,
            dropped_samples,
            actual_sample_rate: sample_rate,
            actual_channels: channels,
            interleaved_channels,
            device_name,
        })
    }

    pub fn take_dropped_samples(&self) -> u64 {
        self.dropped_samples.swap(0, Ordering::Relaxed)
    }
}

fn pick_input_device_auto(
    host: &cpal::Host,
    device_query: Option<&str>,
    prefer_uma16: bool,
) -> Result<cpal::Device> {
    if let Some(query) = device_query {
        return pick_input_device(host, query);
    }

    if prefer_uma16 {
        // Best-effort: try likely substrings without failing the run.
        for q in ["uma-16", "uma16", "minidsp"] {
            if let Ok(dev) = pick_input_device(host, q) {
                return Ok(dev);
            }
        }
    }

    host.default_input_device()
        .context("No input device available")
}

fn pick_input_device(host: &cpal::Host, query: &str) -> Result<cpal::Device> {
    let query = query.trim();
    if query.is_empty() {
        anyhow::bail!("Input device query was empty");
    }

    let devices = host
        .input_devices()
        .context("Failed to enumerate input devices")?;

    // If query is a number, treat it as an index from list_input_devices().
    if let Ok(wanted_idx) = query.parse::<usize>() {
        for (idx, device) in devices.enumerate() {
            if idx == wanted_idx {
                return Ok(device);
            }
        }
        anyhow::bail!("No input device at index {}", wanted_idx);
    }

    let q = query.to_lowercase();
    for device in devices {
        let name = match device.name() {
            Ok(n) => n,
            Err(_) => continue,
        };
        if name.to_lowercase().contains(&q) {
            return Ok(device);
        }
    }

    anyhow::bail!("No input device matched query '{}'", query);
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channel_mode: ChannelMode,
    channel_count: usize,
    queue: Arc<ArrayQueue<Vec<f32>>>,
    interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_channels: usize,
    dropped_samples: Arc<AtomicU64>,
) -> Result<cpal::Stream>
where
    T: Sample + SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            process_input_data::<T>(
                data,
                channel_mode,
                channel_count,
                &queue,
                interleaved_queue.as_deref(),
                interleaved_channels,
                &dropped_samples,
            )
        },
        |err| eprintln!("Audio error: {}", err),
        None,
    )?;

    Ok(stream)
}

fn process_input_data<T>(
    data: &[T],
    channel_mode: ChannelMode,
    channel_count: usize,
    queue: &ArrayQueue<Vec<f32>>,
    interleaved_queue: Option<&ArrayQueue<Vec<f32>>>,
    interleaved_channels: usize,
    dropped_samples: &AtomicU64,
) where
    T: Sample,
    f32: FromSample<T>,
{
    let frame_count = data.len() / channel_count.max(1);
    if frame_count == 0 {
        return;
    }

    let want_interleaved = interleaved_queue.is_some() && interleaved_channels > 0;
    let mut out = Vec::with_capacity(frame_count);
    let mut interleaved = if want_interleaved {
        Vec::with_capacity(frame_count * interleaved_channels)
    } else {
        Vec::new()
    };
    match channel_mode {
        ChannelMode::First => {
            for chunk in data.chunks_exact(channel_count) {
                if want_interleaved {
                    for (ch_idx, &sample) in chunk.iter().enumerate().take(interleaved_channels) {
                        let v = f32::from_sample(sample);
                        interleaved.push(v);
                        if ch_idx == 0 {
                            out.push(v);
                        }
                    }
                } else {
                    out.push(f32::from_sample(chunk[0]));
                }
            }
        }
        ChannelMode::Select(idx) => {
            let idx = idx.min(channel_count.saturating_sub(1));
            for chunk in data.chunks_exact(channel_count) {
                if want_interleaved {
                    let mut selected = 0.0f32;
                    for (ch_idx, &sample) in chunk.iter().enumerate().take(interleaved_channels) {
                        let v = f32::from_sample(sample);
                        interleaved.push(v);
                        if ch_idx == idx {
                            selected = v;
                        }
                    }
                    // If selected channel is outside the interleaved subset, fall back to direct read.
                    if idx >= interleaved_channels {
                        selected = f32::from_sample(chunk[idx]);
                    }
                    out.push(selected);
                } else {
                    out.push(f32::from_sample(chunk[idx]));
                }
            }
        }
        ChannelMode::Average => {
            if channel_count == 1 {
                for &sample in data {
                    out.push(f32::from_sample(sample));
                }
            } else {
                let inv_ch = 1.0 / channel_count as f32;
                for chunk in data.chunks_exact(channel_count) {
                    let mut sum = 0.0f32;
                    for (ch_idx, &sample) in chunk.iter().enumerate() {
                        let v = f32::from_sample(sample);
                        sum += v;
                        if ch_idx < interleaved_channels {
                            interleaved.push(v);
                        }
                    }
                    out.push(sum * inv_ch);
                }
            }
        }
        ChannelMode::Auto => {
            // First pass: channel energies (and optional interleaved capture subset).
            let mut energy = vec![0.0f32; channel_count.max(1)];
            for chunk in data.chunks_exact(channel_count) {
                for (ch_idx, &sample) in chunk.iter().enumerate() {
                    let v = f32::from_sample(sample);
                    energy[ch_idx] += v * v;
                    if want_interleaved && ch_idx < interleaved_channels {
                        interleaved.push(v);
                    }
                }
            }
            let mut best_idx = 0usize;
            let mut best_e = f32::NEG_INFINITY;
            for (i, &e) in energy.iter().enumerate() {
                if e > best_e {
                    best_e = e;
                    best_idx = i;
                }
            }

            // Second pass: extract the chosen channel.
            for chunk in data.chunks_exact(channel_count) {
                out.push(f32::from_sample(chunk[best_idx]));
            }
        }
    }

    push_chunk(queue, dropped_samples, out);
    if let Some(q) = interleaved_queue {
        if want_interleaved && !interleaved.is_empty() {
            push_chunk(q, dropped_samples, interleaved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{process_input_data, ChannelMode};
    use crossbeam::queue::ArrayQueue;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn interleaved_capture_works_in_first_mode() {
        // 4-channel input, 3 frames:
        // frame0: [0,1,2,3], frame1: [10,11,12,13], frame2: [20,21,22,23]
        let data: Vec<f32> = vec![
            0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
        ];

        let mono_q: ArrayQueue<Vec<f32>> = ArrayQueue::new(4);
        let inter_q: ArrayQueue<Vec<f32>> = ArrayQueue::new(4);
        let dropped = AtomicU64::new(0);

        process_input_data::<f32>(
            &data,
            ChannelMode::First,
            4,
            &mono_q,
            Some(&inter_q),
            2,
            &dropped,
        );

        let mono = mono_q.pop().expect("mono chunk should be produced");
        assert_eq!(mono, vec![0.0, 10.0, 20.0]);

        let inter = inter_q.pop().expect("interleaved chunk should be produced");
        assert_eq!(
            inter,
            vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            "expected first 2 channels interleaved per frame"
        );

        assert_eq!(dropped.load(Ordering::Relaxed), 0);
    }
}

#[inline]
fn push_chunk(queue: &ArrayQueue<Vec<f32>>, dropped_samples: &AtomicU64, chunk: Vec<f32>) {
    if let Some(evicted) = queue.force_push(chunk) {
        dropped_samples.fetch_add(evicted.len() as u64, Ordering::Relaxed);
    }
}
