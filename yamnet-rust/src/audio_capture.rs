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

/// Channel selection strategy for multi-channel devices
#[derive(Clone, Copy, Debug)]
pub enum ChannelMode {
    /// Use only the first channel
    First,
    /// Average all channels (simple beamforming)
    Average,
    /// Use a specific channel (0-indexed)
    Select(usize),
}

pub struct AudioCapture {
    #[allow(dead_code)]
    stream: cpal::Stream,
    pub buffer_queue: Arc<ArrayQueue<Vec<f32>>>,
    dropped_samples: Arc<AtomicU64>,
    pub actual_sample_rate: u32,
    pub actual_channels: u16,
}

impl AudioCapture {
    pub fn new(buffer_size: usize) -> Result<Self> {
        Self::with_channel_mode(buffer_size, ChannelMode::Average)
    }

    pub fn with_channel_mode(buffer_size: usize, channel_mode: ChannelMode) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No input device available")?;

        let device_name = device.name()?;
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
        let dropped_samples = Arc::new(AtomicU64::new(0));
        let ch_count = channels as usize;

        let stream = match sample_format {
            SampleFormat::F32 => build_input_stream::<f32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::I16 => build_input_stream::<i16>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::U16 => build_input_stream::<u16>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::I8 => build_input_stream::<i8>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::U8 => build_input_stream::<u8>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::I32 => build_input_stream::<i32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::U32 => build_input_stream::<u32>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            SampleFormat::F64 => build_input_stream::<f64>(
                &device,
                &config,
                channel_mode,
                ch_count,
                queue.clone(),
                dropped_samples.clone(),
            )?,
            other => anyhow::bail!("Unsupported input sample format: {other}"),
        };

        stream.play()?;

        Ok(AudioCapture {
            stream,
            buffer_queue: queue,
            dropped_samples,
            actual_sample_rate: sample_rate,
            actual_channels: channels,
        })
    }

    pub fn take_dropped_samples(&self) -> u64 {
        self.dropped_samples.swap(0, Ordering::Relaxed)
    }
}

fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channel_mode: ChannelMode,
    channel_count: usize,
    queue: Arc<ArrayQueue<Vec<f32>>>,
    dropped_samples: Arc<AtomicU64>,
) -> Result<cpal::Stream>
where
    T: Sample + SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            process_input_data::<T>(data, channel_mode, channel_count, &queue, &dropped_samples)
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
    dropped_samples: &AtomicU64,
) where
    T: Sample,
    f32: FromSample<T>,
{
    let frame_count = data.len() / channel_count.max(1);
    if frame_count == 0 {
        return;
    }

    let mut out = Vec::with_capacity(frame_count);
    match channel_mode {
        ChannelMode::First => {
            for chunk in data.chunks_exact(channel_count) {
                out.push(f32::from_sample(chunk[0]));
            }
        }
        ChannelMode::Select(idx) => {
            let idx = idx.min(channel_count.saturating_sub(1));
            for chunk in data.chunks_exact(channel_count) {
                out.push(f32::from_sample(chunk[idx]));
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
                    for &sample in chunk {
                        sum += f32::from_sample(sample);
                    }
                    out.push(sum * inv_ch);
                }
            }
        }
    }

    push_chunk(queue, dropped_samples, out);
}

#[inline]
fn push_chunk(queue: &ArrayQueue<Vec<f32>>, dropped_samples: &AtomicU64, chunk: Vec<f32>) {
    if let Some(evicted) = queue.force_push(chunk) {
        dropped_samples.fetch_add(evicted.len() as u64, Ordering::Relaxed);
    }
}
