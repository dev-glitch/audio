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
    pub max_channels: u16,
    pub sample_rate: u32,
    pub sample_format: SampleFormat,
}

impl InputDeviceInfo {
    pub fn looks_like_uma16(&self) -> bool {
        looks_like_uma16_name(&self.name)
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
    dropped_mono_samples: Arc<AtomicU64>,
    dropped_interleaved_samples: Arc<AtomicU64>,
    pub actual_sample_rate: u32,
    pub actual_channels: u16,
    /// Number of channels stored in `interleaved_queue` (0 when disabled).
    pub interleaved_channels: u16,
    pub device_name: String,
    buffer_pool: Arc<ArrayQueue<Vec<f32>>>,
    interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
}

struct CallbackContext {
    channel_mode: ChannelMode,
    channel_count: usize,
    queue: Arc<ArrayQueue<Vec<f32>>>,
    queue_pool: Arc<ArrayQueue<Vec<f32>>>,
    interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_channels: usize,
    input_gain: f32,
    dropped_mono_samples: Arc<AtomicU64>,
    dropped_interleaved_samples: Arc<AtomicU64>,
    auto_energy: Vec<f32>,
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
            let desc = inspect_input_device(device);
            match (
                desc.default_channels,
                desc.default_sample_rate,
                desc.default_sample_format,
            ) {
                (Some(ch), Some(rate), Some(fmt)) => {
                    println!(
                        "[{idx}] {} - default: {ch}ch @ {rate}Hz ({fmt}), max: {}ch",
                        desc.name,
                        desc.max_channels.unwrap_or(ch)
                    );
                }
                _ => {
                    if let Some(max_ch) = desc.max_channels {
                        println!(
                            "[{idx}] {} - default: unavailable, max: {max_ch}ch",
                            desc.name
                        );
                    } else {
                        println!("[{idx}] {} - default: unavailable", desc.name);
                    }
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
        let device = pick_input_device_auto(&host, device_query, prefer_uma16, 1)?;

        let name = resolved_device_name(&device, device_query, prefer_uma16);
        let default_config = device
            .default_input_config()
            .context("No default input config")?;

        Ok(InputDeviceInfo {
            name,
            channels: default_config.channels(),
            max_channels: max_supported_input_channels(&device)
                .unwrap_or(default_config.channels()),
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
        Self::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
            buffer_size,
            channel_mode,
            device_query,
            interleaved_channels_limit,
            prefer_uma16,
            1.0,
            interleaved_channels_limit,
            None,
            None,
        )
    }

    pub fn with_device_and_channel_mode_and_interleaved_prefer_and_gain(
        buffer_size: usize,
        channel_mode: ChannelMode,
        device_query: Option<&str>,
        interleaved_channels_limit: Option<usize>,
        prefer_uma16: bool,
        input_gain: f32,
        desired_min_channels: Option<usize>,
    ) -> Result<Self> {
        Self::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
            buffer_size,
            channel_mode,
            device_query,
            interleaved_channels_limit,
            prefer_uma16,
            input_gain,
            desired_min_channels,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
        buffer_size: usize,
        channel_mode: ChannelMode,
        device_query: Option<&str>,
        interleaved_channels_limit: Option<usize>,
        prefer_uma16: bool,
        input_gain: f32,
        desired_min_channels: Option<usize>,
        queue_capacity_override: Option<usize>,
        pool_capacity_override: Option<usize>,
    ) -> Result<Self> {
        let host = cpal::default_host();
        let desired_channels = desired_min_channels
            .or(interleaved_channels_limit)
            .unwrap_or(1)
            .max(1);
        let device = pick_input_device_auto(&host, device_query, prefer_uma16, desired_channels)?;

        let device_name = resolved_device_name(&device, device_query, prefer_uma16);
        println!("Input device: {device_name}");

        // Get default config - most reliable cross-platform approach
        let default_config = device
            .default_input_config()
            .context("No default input config")?;

        let channels = default_config.channels();
        let sample_rate = default_config.sample_rate().0;
        let sample_format = default_config.sample_format();

        println!("Device config: {channels}ch @ {sample_rate}Hz ({sample_format})");

        // Use device's preferred buffer size
        let config = cpal::StreamConfig {
            channels,
            sample_rate: default_config.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let queue_capacity = queue_capacity_override.unwrap_or(buffer_size).max(4);
        let pool_capacity = pool_capacity_override
            .unwrap_or_else(|| queue_capacity.saturating_mul(2))
            .max(8);

        let queue = Arc::new(ArrayQueue::new(queue_capacity));
        let queue_pool = Arc::new(ArrayQueue::new(pool_capacity));

        let interleaved_channels = interleaved_channels_limit
            .unwrap_or(0)
            .min(channels as usize);
        let (interleaved_queue, interleaved_pool, interleaved_channels) =
            if interleaved_channels >= 2 {
                (
                    Some(Arc::new(ArrayQueue::new(queue_capacity))),
                    Some(Arc::new(ArrayQueue::new(pool_capacity))),
                    interleaved_channels as u16,
                )
            } else {
                (None, None, 0u16)
            };

        let dropped_mono_samples = Arc::new(AtomicU64::new(0));
        let dropped_interleaved_samples = Arc::new(AtomicU64::new(0));
        let ch_count = channels as usize;
        let gain = sanitize_input_gain(input_gain);

        let stream = match sample_format {
            SampleFormat::F32 => build_input_stream::<f32>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::I16 => build_input_stream::<i16>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::U16 => build_input_stream::<u16>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::I8 => build_input_stream::<i8>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::U8 => build_input_stream::<u8>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::I32 => build_input_stream::<i32>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::U32 => build_input_stream::<u32>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            SampleFormat::F64 => build_input_stream::<f64>(
                &device,
                &config,
                CallbackContext {
                    channel_mode,
                    channel_count: ch_count,
                    queue: queue.clone(),
                    queue_pool: queue_pool.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    interleaved_channels: interleaved_channels as usize,
                    input_gain: gain,
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    auto_energy: vec![0.0; ch_count.max(1)],
                },
            )?,
            other => anyhow::bail!("Unsupported input sample format: {other}"),
        };

        stream.play()?;

        Ok(AudioCapture {
            stream,
            buffer_queue: queue,
            interleaved_queue,
            dropped_mono_samples,
            dropped_interleaved_samples,
            actual_sample_rate: sample_rate,
            actual_channels: channels,
            interleaved_channels,
            device_name,
            buffer_pool: queue_pool,
            interleaved_pool,
        })
    }

    pub fn take_dropped_samples(&self) -> u64 {
        self.take_dropped_mono_samples() + self.take_dropped_interleaved_samples()
    }

    pub fn take_dropped_mono_samples(&self) -> u64 {
        self.dropped_mono_samples.swap(0, Ordering::Relaxed)
    }

    pub fn take_dropped_interleaved_samples(&self) -> u64 {
        self.dropped_interleaved_samples.swap(0, Ordering::Relaxed)
    }

    pub fn recycle_mono_chunk(&self, chunk: Vec<f32>) {
        recycle_chunk_internal(&self.buffer_pool, chunk);
    }

    pub fn recycle_interleaved_chunk(&self, chunk: Vec<f32>) {
        if let Some(pool) = self.interleaved_pool.as_ref() {
            recycle_chunk_internal(pool, chunk);
        }
    }
}

struct InputDeviceDescriptor {
    name: String,
    default_channels: Option<u16>,
    default_sample_rate: Option<u32>,
    default_sample_format: Option<SampleFormat>,
    max_channels: Option<u16>,
}

impl InputDeviceDescriptor {
    fn channel_score(&self) -> u16 {
        self.max_channels.or(self.default_channels).unwrap_or(0)
    }
}

fn inspect_input_device(device: cpal::Device) -> InputDeviceDescriptor {
    let name = device.name().unwrap_or_else(|_| "<unknown>".to_string());
    let default_cfg = device.default_input_config().ok();
    InputDeviceDescriptor {
        max_channels: max_supported_input_channels(&device),
        default_channels: default_cfg
            .as_ref()
            .map(cpal::SupportedStreamConfig::channels),
        default_sample_rate: default_cfg.as_ref().map(|cfg| cfg.sample_rate().0),
        default_sample_format: default_cfg
            .as_ref()
            .map(cpal::SupportedStreamConfig::sample_format),
        name,
    }
}

fn max_supported_input_channels(device: &cpal::Device) -> Option<u16> {
    let configs = device.supported_input_configs().ok()?;
    configs.map(|cfg| cfg.channels()).max()
}

fn looks_like_uma16_name(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains("uma-16") || n.contains("uma16") || n.contains("minidsp")
}

fn resolved_device_name(
    device: &cpal::Device,
    device_query: Option<&str>,
    prefer_uma16: bool,
) -> String {
    device.name().unwrap_or_else(|_| {
        device_query
            .map(str::to_owned)
            .or_else(|| {
                if prefer_uma16 {
                    Some("UMA-16 (name unavailable)".to_string())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| "<unknown input device>".to_string())
    })
}

fn pick_input_device_auto(
    host: &cpal::Host,
    device_query: Option<&str>,
    prefer_uma16: bool,
    desired_min_channels: usize,
) -> Result<cpal::Device> {
    if let Some(query) = device_query {
        return pick_input_device(host, query);
    }

    let desired_channels = desired_min_channels.max(1) as u16;
    let devices = host
        .input_devices()
        .context("Failed to enumerate input devices")?;

    let mut best_uma: Option<(u8, u16, usize)> = None;
    let mut best_multichannel: Option<(u8, u16, usize)> = None;

    for (idx, device) in devices.enumerate() {
        let desc = inspect_input_device(device);
        let score = desc.channel_score();
        let meets = u8::from(score >= desired_channels);

        if prefer_uma16 && looks_like_uma16_name(&desc.name) {
            maybe_take_better((meets, score, idx), &mut best_uma);
            continue;
        }

        if desired_channels > 1 {
            maybe_take_better((meets, score, idx), &mut best_multichannel);
        }
    }

    if let Some((_, _, idx)) = best_uma {
        return pick_input_device_by_index(host, idx);
    }

    if let Some((_, _, idx)) = best_multichannel {
        return pick_input_device_by_index(host, idx);
    }

    host.default_input_device()
        .context("No input device available")
}

fn maybe_take_better<T>(
    candidate: (u8, u16, T),
    slot: &mut Option<(u8, u16, T)>,
) {
    let replace = match slot.as_ref() {
        None => true,
        Some((meets, score, _)) => (candidate.0, candidate.1) > (*meets, *score),
    };

    if replace {
        *slot = Some(candidate);
    }
}

fn pick_input_device_by_index(host: &cpal::Host, wanted_idx: usize) -> Result<cpal::Device> {
    let devices = host
        .input_devices()
        .context("Failed to enumerate input devices")?;
    for (idx, device) in devices.enumerate() {
        if idx == wanted_idx {
            return Ok(device);
        }
    }
    anyhow::bail!("No input device at index {wanted_idx}");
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
        return pick_input_device_by_index(host, wanted_idx);
    }

    let q = query.to_lowercase();
    let mut best_multichannel: Option<(u16, usize)> = None;
    let mut available_names: Vec<String> = Vec::new();
    for (idx, device) in devices.enumerate() {
        let desc = inspect_input_device(device);
        available_names.push(desc.name.clone());
        let score = desc.channel_score();
        match best_multichannel.as_ref() {
            Some((best_score, _)) if score <= *best_score => {}
            _ => best_multichannel = Some((score, idx)),
        }
        if desc.name.to_lowercase().contains(&q) {
            return pick_input_device_by_index(host, idx);
        }
    }

    if looks_like_uma16_name(query) {
        if let Some((score, idx)) = best_multichannel {
            if score >= 8 {
                eprintln!(
                    "⚠ Input device query '{query}' did not match by name; falling back to the highest-channel input device ({score}ch)."
                );
                return pick_input_device_by_index(host, idx);
            }
        }
    }

    if available_names.is_empty() {
        anyhow::bail!("No input device matched query '{query}'");
    }

    anyhow::bail!(
        "No input device matched query '{query}'. Available inputs: {}",
        available_names.join(", ")
    );
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut callback_ctx: CallbackContext,
) -> Result<cpal::Stream>
where
    T: Sample + SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            process_input_data::<T>(data, &mut callback_ctx);
        },
        |err| eprintln!("Audio error: {err}"),
        None,
    )?;

    Ok(stream)
}

fn process_input_data<T>(data: &[T], ctx: &mut CallbackContext)
where
    T: Sample,
    f32: FromSample<T>,
{
    let channel_count = ctx.channel_count;
    let frame_count = data.len() / channel_count.max(1);
    if frame_count == 0 {
        return;
    }

    let gain = ctx.input_gain;
    let maybe_interleaved_queue_pool = ctx
        .interleaved_queue
        .as_deref()
        .zip(ctx.interleaved_pool.as_deref());
    let want_interleaved = maybe_interleaved_queue_pool.is_some() && ctx.interleaved_channels > 0;

    let mut out = take_buffer(ctx.queue_pool.as_ref(), frame_count);
    out.resize(frame_count, 0.0);

    let mut interleaved = if let Some((_, pool)) = maybe_interleaved_queue_pool {
        let mut iv = take_buffer(pool, frame_count * ctx.interleaved_channels);
        iv.resize(frame_count * ctx.interleaved_channels, 0.0);
        iv
    } else {
        Vec::new()
    };

    match ctx.channel_mode {
        ChannelMode::First => {
            if want_interleaved {
                let inter_ch = ctx.interleaved_channels.min(channel_count);
                for (frame_idx, chunk) in data.chunks_exact(channel_count).enumerate() {
                    let mut first = 0.0f32;
                    let inter_base = frame_idx * ctx.interleaved_channels;
                    for (ch_idx, &sample) in chunk.iter().take(inter_ch).enumerate() {
                        let v = f32::from_sample(sample) * gain;
                        interleaved[inter_base + ch_idx] = v;
                        if ch_idx == 0 {
                            first = v;
                        }
                    }
                    out[frame_idx] = first;
                }
            } else if channel_count == 1 {
                for (dst, &sample) in out.iter_mut().zip(data.iter()) {
                    *dst = f32::from_sample(sample) * gain;
                }
            } else {
                for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(channel_count)) {
                    *dst = f32::from_sample(chunk[0]) * gain;
                }
            }
        }
        ChannelMode::Select(idx) => {
            let idx = idx.min(channel_count.saturating_sub(1));
            if want_interleaved {
                let inter_ch = ctx.interleaved_channels.min(channel_count);
                let idx_in_interleaved = idx < inter_ch;
                for (frame_idx, chunk) in data.chunks_exact(channel_count).enumerate() {
                    let mut selected = if idx_in_interleaved {
                        0.0f32
                    } else {
                        f32::from_sample(chunk[idx]) * gain
                    };
                    let inter_base = frame_idx * ctx.interleaved_channels;
                    for (ch_idx, &sample) in chunk.iter().take(inter_ch).enumerate() {
                        let v = f32::from_sample(sample) * gain;
                        interleaved[inter_base + ch_idx] = v;
                        if ch_idx == idx {
                            selected = v;
                        }
                    }
                    out[frame_idx] = selected;
                }
            } else if channel_count == 1 {
                for (dst, &sample) in out.iter_mut().zip(data.iter()) {
                    *dst = f32::from_sample(sample) * gain;
                }
            } else {
                for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(channel_count)) {
                    *dst = f32::from_sample(chunk[idx]) * gain;
                }
            }
        }
        ChannelMode::Average => {
            if channel_count == 1 {
                for (dst, &sample) in out.iter_mut().zip(data.iter()) {
                    *dst = f32::from_sample(sample) * gain;
                }
            } else {
                let inv_ch = 1.0 / channel_count as f32;
                if want_interleaved {
                    let inter_ch = ctx.interleaved_channels.min(channel_count);
                    for (frame_idx, (dst, chunk)) in out
                        .iter_mut()
                        .zip(data.chunks_exact(channel_count))
                        .enumerate()
                    {
                        let mut sum = 0.0f32;
                        let inter_base = frame_idx * ctx.interleaved_channels;
                        let (inter_part, tail_part) = chunk.split_at(inter_ch);
                        for (ch_idx, &sample) in inter_part.iter().enumerate() {
                            let v = f32::from_sample(sample) * gain;
                            sum += v;
                            interleaved[inter_base + ch_idx] = v;
                        }
                        for &sample in tail_part {
                            sum = gain.mul_add(f32::from_sample(sample), sum);
                        }
                        *dst = sum * inv_ch;
                    }
                } else {
                    for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(channel_count)) {
                        let mut sum = 0.0f32;
                        for &sample in chunk {
                            sum = gain.mul_add(f32::from_sample(sample), sum);
                        }
                        *dst = sum * inv_ch;
                    }
                }
            }
        }
        ChannelMode::Auto => {
            ctx.auto_energy.fill(0.0);
            if want_interleaved {
                let inter_ch = ctx.interleaved_channels.min(channel_count);
                for (frame_idx, chunk) in data.chunks_exact(channel_count).enumerate() {
                    let inter_base = frame_idx * ctx.interleaved_channels;
                    for (ch_idx, &sample) in chunk.iter().enumerate() {
                        let v = f32::from_sample(sample) * gain;
                        ctx.auto_energy[ch_idx] = v.mul_add(v, ctx.auto_energy[ch_idx]);
                        if ch_idx < inter_ch {
                            interleaved[inter_base + ch_idx] = v;
                        }
                    }
                }
            } else {
                for chunk in data.chunks_exact(channel_count) {
                    for (ch_idx, &sample) in chunk.iter().enumerate() {
                        let v = f32::from_sample(sample) * gain;
                        ctx.auto_energy[ch_idx] = v.mul_add(v, ctx.auto_energy[ch_idx]);
                    }
                }
            }

            let mut best_idx = 0usize;
            let mut best_e = f32::NEG_INFINITY;
            for (i, &e) in ctx.auto_energy.iter().enumerate() {
                if e > best_e {
                    best_e = e;
                    best_idx = i;
                }
            }

            // Second pass: extract the chosen channel.
            for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(channel_count)) {
                *dst = f32::from_sample(chunk[best_idx]) * gain;
            }
        }
    }

    push_chunk(
        ctx.queue.as_ref(),
        ctx.queue_pool.as_ref(),
        &ctx.dropped_mono_samples,
        out,
    );
    if let Some((q, pool)) = maybe_interleaved_queue_pool {
        if want_interleaved && !interleaved.is_empty() {
            push_chunk(q, pool, &ctx.dropped_interleaved_samples, interleaved);
        } else {
            recycle_chunk_internal(pool, interleaved);
        }
    }
}

#[inline]
fn take_buffer(pool: &ArrayQueue<Vec<f32>>, min_capacity: usize) -> Vec<f32> {
    let mut out = pool.pop().unwrap_or_default();
    out.clear();
    if out.capacity() < min_capacity {
        out.reserve(min_capacity - out.capacity());
    }
    out
}

#[inline]
fn push_chunk(
    queue: &ArrayQueue<Vec<f32>>,
    recycle_pool: &ArrayQueue<Vec<f32>>,
    dropped_samples: &AtomicU64,
    chunk: Vec<f32>,
) {
    if chunk.is_empty() {
        recycle_chunk_internal(recycle_pool, chunk);
        return;
    }

    if let Some(evicted) = queue.force_push(chunk) {
        dropped_samples.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        recycle_chunk_internal(recycle_pool, evicted);
    }
}

#[inline]
fn recycle_chunk_internal(pool: &ArrayQueue<Vec<f32>>, mut chunk: Vec<f32>) {
    chunk.clear();
    let _ = pool.push(chunk);
}

#[inline]
fn sanitize_input_gain(input_gain: f32) -> f32 {
    if !input_gain.is_finite() {
        return 1.0;
    }
    input_gain.clamp(0.0, 64.0)
}

#[cfg(test)]
mod tests {
    use super::{process_input_data, CallbackContext, ChannelMode};
    use crossbeam::queue::ArrayQueue;
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };

    #[allow(clippy::too_many_arguments)]
    fn make_ctx(
        channel_mode: ChannelMode,
        channel_count: usize,
        queue: Arc<ArrayQueue<Vec<f32>>>,
        queue_pool: Arc<ArrayQueue<Vec<f32>>>,
        inter_q: Option<Arc<ArrayQueue<Vec<f32>>>>,
        inter_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
        inter_channels: usize,
        gain: f32,
        dropped_mono: Arc<AtomicU64>,
        dropped_inter: Arc<AtomicU64>,
    ) -> CallbackContext {
        CallbackContext {
            channel_mode,
            channel_count,
            queue,
            queue_pool,
            interleaved_queue: inter_q,
            interleaved_pool: inter_pool,
            interleaved_channels: inter_channels,
            input_gain: gain,
            dropped_mono_samples: dropped_mono,
            dropped_interleaved_samples: dropped_inter,
            auto_energy: vec![0.0; channel_count.max(1)],
        }
    }

    #[test]
    fn interleaved_capture_works_in_first_mode() {
        // 4-channel input, 3 frames:
        // frame0: [0,1,2,3], frame1: [10,11,12,13], frame2: [20,21,22,23]
        let data: Vec<f32> = vec![
            0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
        ];

        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        let inter_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        let inter_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        let dropped_mono = Arc::new(AtomicU64::new(0));
        let dropped_inter = Arc::new(AtomicU64::new(0));
        let mut ctx = make_ctx(
            ChannelMode::First,
            4,
            mono_q.clone(),
            mono_pool,
            Some(inter_q.clone()),
            Some(inter_pool),
            2,
            1.0,
            dropped_mono.clone(),
            dropped_inter.clone(),
        );
        process_input_data::<f32>(&data, &mut ctx);

        let mono = mono_q.pop().expect("mono chunk should be produced");
        assert_eq!(mono, vec![0.0, 10.0, 20.0]);

        let inter = inter_q.pop().expect("interleaved chunk should be produced");
        assert_eq!(
            inter,
            vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            "expected first 2 channels interleaved per frame"
        );

        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn select_mode_falls_back_when_selected_channel_not_in_interleaved_subset() {
        // 4-channel, 2 frames, select ch3 while interleaving only first 2 channels.
        let data: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];

        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        let inter_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        let inter_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        let dropped_mono = Arc::new(AtomicU64::new(0));
        let dropped_inter = Arc::new(AtomicU64::new(0));
        let mut ctx = make_ctx(
            ChannelMode::Select(3),
            4,
            mono_q.clone(),
            mono_pool,
            Some(inter_q.clone()),
            Some(inter_pool),
            2,
            1.0,
            dropped_mono.clone(),
            dropped_inter.clone(),
        );
        process_input_data::<f32>(&data, &mut ctx);

        let mono = mono_q.pop().expect("mono chunk should be produced");
        assert_eq!(mono, vec![3.0, 13.0]);

        let inter = inter_q.pop().expect("interleaved chunk should be produced");
        assert_eq!(inter, vec![0.0, 1.0, 10.0, 11.0]);
        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn input_gain_is_applied() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];

        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        let dropped_mono = Arc::new(AtomicU64::new(0));
        let dropped_inter = Arc::new(AtomicU64::new(0));
        let mut ctx = make_ctx(
            ChannelMode::First,
            2,
            mono_q.clone(),
            mono_pool,
            None,
            None,
            0,
            2.0,
            dropped_mono.clone(),
            dropped_inter.clone(),
        );
        process_input_data::<f32>(&data, &mut ctx);

        let mono = mono_q.pop().expect("mono chunk should be produced");
        assert_eq!(mono, vec![2.0, 6.0]);
        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    }
}
