//! Audio capture module optimized for UMA-16 (16-channel, 48kHz) and other devices.
//! Supports multi-channel input with configurable channel selection/averaging.

// Newbie note: Import a name so this file can refer to it directly.
use anyhow::{Context, Result};
// Newbie note: Import a name so this file can refer to it directly.
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
// Newbie note: Import a name so this file can refer to it directly.
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
// Newbie note: Import a name so this file can refer to it directly.
use crossbeam::queue::ArrayQueue;
// Newbie note: Import a name so this file can refer to it directly.
use std::sync::{
    // Newbie note: Execute this statement: atomic::{AtomicU64, Ordering},
    atomic::{AtomicU64, Ordering},
    // Newbie note: Execute this statement: Arc,
    Arc,
// Newbie note: End the current block and complete this statement.
};

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Debug)]
// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct InputDeviceInfo {
    // Newbie note: Execute this statement: pub name: String,
    pub name: String,
    // Newbie note: Execute this statement: pub channels: u16,
    pub channels: u16,
    // Newbie note: Execute this statement: pub max_channels: u16,
    pub max_channels: u16,
    // Newbie note: Execute this statement: pub sample_rate: u32,
    pub sample_rate: u32,
    // Newbie note: Execute this statement: pub sample_format: SampleFormat,
    pub sample_format: SampleFormat,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl InputDeviceInfo {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn looks_like_uma16(&self) -> bool {
        // Newbie note: Execute this statement: looks_like_uma16_name(&self.name)
        looks_like_uma16_name(&self.name)
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

/// Channel selection strategy for multi-channel devices
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug)]
// Newbie note: Declare a public enum so code can choose from named variants.
pub enum ChannelMode {
    /// Use only the first channel
    // Newbie note: Execute this statement: First,
    First,
    /// Average all channels (simple beamforming)
    // Newbie note: Execute this statement: Average,
    Average,
    /// Pick the loudest channel per callback buffer (energy-based)
    // Newbie note: Execute this statement: Auto,
    Auto,
    /// Use a specific channel (0-indexed)
    // Newbie note: Execute this statement: Select(usize),
    Select(usize),
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct AudioCapture {
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(dead_code)]
    // Newbie note: Execute this statement: stream: cpal::Stream,
    stream: cpal::Stream,
    // Newbie note: Execute this statement: pub buffer_queue: Arc<ArrayQueue<Vec<f32>>>,
    pub buffer_queue: Arc<ArrayQueue<Vec<f32>>>,
    /// Optional interleaved multi-channel capture queue (frame-major, channel-minor).
    // Newbie note: Execute this statement: pub interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    pub interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    // Newbie note: Execute this statement: dropped_mono_samples: Arc<AtomicU64>,
    dropped_mono_samples: Arc<AtomicU64>,
    // Newbie note: Execute this statement: dropped_interleaved_samples: Arc<AtomicU64>,
    dropped_interleaved_samples: Arc<AtomicU64>,
    // Newbie note: Execute this statement: pub actual_sample_rate: u32,
    pub actual_sample_rate: u32,
    // Newbie note: Execute this statement: pub actual_channels: u16,
    pub actual_channels: u16,
    /// Number of channels stored in `interleaved_queue` (0 when disabled).
    // Newbie note: Execute this statement: pub interleaved_channels: u16,
    pub interleaved_channels: u16,
    // Newbie note: Execute this statement: pub device_name: String,
    pub device_name: String,
    // Newbie note: Execute this statement: buffer_pool: Arc<ArrayQueue<Vec<f32>>>,
    buffer_pool: Arc<ArrayQueue<Vec<f32>>>,
    // Newbie note: Execute this statement: interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct CallbackContext {
    // Newbie note: Execute this statement: channel_mode: ChannelMode,
    channel_mode: ChannelMode,
    // Newbie note: Execute this statement: channel_count: usize,
    channel_count: usize,
    // Newbie note: Execute this statement: queue: Arc<ArrayQueue<Vec<f32>>>,
    queue: Arc<ArrayQueue<Vec<f32>>>,
    // Newbie note: Execute this statement: queue_pool: Arc<ArrayQueue<Vec<f32>>>,
    queue_pool: Arc<ArrayQueue<Vec<f32>>>,
    // Newbie note: Execute this statement: interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_queue: Option<Arc<ArrayQueue<Vec<f32>>>>,
    // Newbie note: Execute this statement: interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
    interleaved_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
    // Newbie note: Execute this statement: interleaved_channels: usize,
    interleaved_channels: usize,
    // Newbie note: Execute this statement: input_gain: f32,
    input_gain: f32,
    // Newbie note: Execute this statement: dropped_mono_samples: Arc<AtomicU64>,
    dropped_mono_samples: Arc<AtomicU64>,
    // Newbie note: Execute this statement: dropped_interleaved_samples: Arc<AtomicU64>,
    dropped_interleaved_samples: Arc<AtomicU64>,
    // Newbie note: Execute this statement: auto_energy: Vec<f32>,
    auto_energy: Vec<f32>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl AudioCapture {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn list_input_devices() -> Result<()> {
        // Newbie note: Create a local variable for temporary data.
        let host = cpal::default_host();
        // Newbie note: Create a local variable for temporary data.
        let devices = host
            // Newbie note: Execute this statement: .input_devices()
            .input_devices()
            // Newbie note: Execute this statement: .context("Failed to enumerate input devices")?;
            .context("Failed to enumerate input devices")?;

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut any = false;
        // Newbie note: Loop over values and run this code for each one.
        for (idx, device) in devices.enumerate() {
            // Newbie note: Execute this statement: any = true;
            any = true;
            // Newbie note: Create a local variable for temporary data.
            let desc = inspect_input_device(device);
            // Newbie note: Branch on pattern matches to handle different cases cleanly.
            match (
                // Newbie note: Execute this statement: desc.default_channels,
                desc.default_channels,
                // Newbie note: Execute this statement: desc.default_sample_rate,
                desc.default_sample_rate,
                // Newbie note: Execute this statement: desc.default_sample_format,
                desc.default_sample_format,
            // Newbie note: Start a new block for: ).
            ) {
                // Newbie note: Start a new block for: (Some(ch), Some(rate), Some(fmt)) =>.
                (Some(ch), Some(rate), Some(fmt)) => {
                    // Newbie note: Execute this statement: println!(
                    println!(
                        // Newbie note: Execute this statement: "[{idx}] {} - default: {ch}ch @ {rate}Hz ({fmt}), max: {}ch",
                        "[{idx}] {} - default: {ch}ch @ {rate}Hz ({fmt}), max: {}ch",
                        // Newbie note: Execute this statement: desc.name,
                        desc.name,
                        // Newbie note: Execute this statement: desc.max_channels.unwrap_or(ch)
                        desc.max_channels.unwrap_or(ch)
                    // Newbie note: Execute this statement: );
                    );
                // Newbie note: End the current block of code.
                }
                // Newbie note: Start a new block for: _ =>.
                _ => {
                    // Newbie note: Check a condition and run this block only when it is true.
                    if let Some(max_ch) = desc.max_channels {
                        // Newbie note: Execute this statement: println!(
                        println!(
                            // Newbie note: Execute this statement: "[{idx}] {} - default: unavailable, max: {max_ch}ch",
                            "[{idx}] {} - default: unavailable, max: {max_ch}ch",
                            // Newbie note: Execute this statement: desc.name
                            desc.name
                        // Newbie note: Execute this statement: );
                        );
                    // Newbie note: Start a new block for: } else.
                    } else {
                        // Newbie note: Execute this statement: println!("[{idx}] {} - default: unavailable", desc.name);
                        println!("[{idx}] {} - default: unavailable", desc.name);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if !any {
            // Newbie note: Execute this statement: println!("No input devices found.");
            println!("No input devices found.");
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: Ok(())
        Ok(())
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn probe_input_device(
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
        // Newbie note: Execute this statement: prefer_uma16: bool,
        prefer_uma16: bool,
    // Newbie note: Start a new block for: ) -> Result<InputDeviceInfo>.
    ) -> Result<InputDeviceInfo> {
        // Newbie note: Create a local variable for temporary data.
        let host = cpal::default_host();
        // Newbie note: Create a local variable for temporary data.
        let device = pick_input_device_auto(&host, device_query, prefer_uma16, 1)?;

        // Newbie note: Create a local variable for temporary data.
        let name = device.name().context("Failed to query input device name")?;
        // Newbie note: Create a local variable for temporary data.
        let default_config = device
            // Newbie note: Execute this statement: .default_input_config()
            .default_input_config()
            // Newbie note: Execute this statement: .context("No default input config")?;
            .context("No default input config")?;

        // Newbie note: Start a new block for: Ok(InputDeviceInfo.
        Ok(InputDeviceInfo {
            // Newbie note: Execute this statement: name,
            name,
            // Newbie note: Execute this statement: channels: default_config.channels(),
            channels: default_config.channels(),
            // Newbie note: Execute this statement: max_channels: max_supported_input_channels(&device)
            max_channels: max_supported_input_channels(&device)
                // Newbie note: Execute this statement: .unwrap_or(default_config.channels()),
                .unwrap_or(default_config.channels()),
            // Newbie note: Execute this statement: sample_rate: default_config.sample_rate().0,
            sample_rate: default_config.sample_rate().0,
            // Newbie note: Execute this statement: sample_format: default_config.sample_format(),
            sample_format: default_config.sample_format(),
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new(buffer_size: usize) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_channel_mode(buffer_size, ChannelMode::Average)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_channel_mode(buffer_size: usize, channel_mode: ChannelMode) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_device_and_channel_mode(buffer_size, channel_mode, None)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_device_and_channel_mode(
        // Newbie note: Execute this statement: buffer_size: usize,
        buffer_size: usize,
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
    // Newbie note: Start a new block for: ) -> Result<Self>.
    ) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_device_and_channel_mode_and_interleaved(
            // Newbie note: Execute this statement: buffer_size,
            buffer_size,
            // Newbie note: Execute this statement: channel_mode,
            channel_mode,
            // Newbie note: Execute this statement: device_query,
            device_query,
            // Newbie note: Execute this statement: None,
            None,
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: End the current block of code.
    }

    /// Create an audio capture stream and optionally also capture interleaved multi-channel frames.
    ///
    /// `interleaved_channels_limit`: if `Some(n)`, the interleaved queue stores the first `n`
    /// channels from the device (clamped to available channels). Interleaved capture is enabled
    /// only when `n >= 2` after clamping.
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_device_and_channel_mode_and_interleaved(
        // Newbie note: Execute this statement: buffer_size: usize,
        buffer_size: usize,
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
        // Newbie note: Execute this statement: interleaved_channels_limit: Option<usize>,
        interleaved_channels_limit: Option<usize>,
    // Newbie note: Start a new block for: ) -> Result<Self>.
    ) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_device_and_channel_mode_and_interleaved_prefer(
            // Newbie note: Execute this statement: buffer_size,
            buffer_size,
            // Newbie note: Execute this statement: channel_mode,
            channel_mode,
            // Newbie note: Execute this statement: device_query,
            device_query,
            // Newbie note: Execute this statement: interleaved_channels_limit,
            interleaved_channels_limit,
            // Newbie note: Execute this statement: false,
            false,
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: End the current block of code.
    }

    /// Same as `with_device_and_channel_mode_and_interleaved`, but if `prefer_uma16` is true and
    /// `device_query` is None, attempts to select a UMA-16 device by name before falling back to
    /// the system default input device.
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_device_and_channel_mode_and_interleaved_prefer(
        // Newbie note: Execute this statement: buffer_size: usize,
        buffer_size: usize,
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
        // Newbie note: Execute this statement: interleaved_channels_limit: Option<usize>,
        interleaved_channels_limit: Option<usize>,
        // Newbie note: Execute this statement: prefer_uma16: bool,
        prefer_uma16: bool,
    // Newbie note: Start a new block for: ) -> Result<Self>.
    ) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
            // Newbie note: Execute this statement: buffer_size,
            buffer_size,
            // Newbie note: Execute this statement: channel_mode,
            channel_mode,
            // Newbie note: Execute this statement: device_query,
            device_query,
            // Newbie note: Execute this statement: interleaved_channels_limit,
            interleaved_channels_limit,
            // Newbie note: Execute this statement: prefer_uma16,
            prefer_uma16,
            // Newbie note: Execute this statement: 1.0,
            1.0,
            // Newbie note: Execute this statement: interleaved_channels_limit,
            interleaved_channels_limit,
            // Newbie note: Execute this statement: None,
            None,
            // Newbie note: Execute this statement: None,
            None,
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_device_and_channel_mode_and_interleaved_prefer_and_gain(
        // Newbie note: Execute this statement: buffer_size: usize,
        buffer_size: usize,
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
        // Newbie note: Execute this statement: interleaved_channels_limit: Option<usize>,
        interleaved_channels_limit: Option<usize>,
        // Newbie note: Execute this statement: prefer_uma16: bool,
        prefer_uma16: bool,
        // Newbie note: Execute this statement: input_gain: f32,
        input_gain: f32,
        // Newbie note: Execute this statement: desired_min_channels: Option<usize>,
        desired_min_channels: Option<usize>,
    // Newbie note: Start a new block for: ) -> Result<Self>.
    ) -> Result<Self> {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
            // Newbie note: Execute this statement: buffer_size,
            buffer_size,
            // Newbie note: Execute this statement: channel_mode,
            channel_mode,
            // Newbie note: Execute this statement: device_query,
            device_query,
            // Newbie note: Execute this statement: interleaved_channels_limit,
            interleaved_channels_limit,
            // Newbie note: Execute this statement: prefer_uma16,
            prefer_uma16,
            // Newbie note: Execute this statement: input_gain,
            input_gain,
            // Newbie note: Execute this statement: desired_min_channels,
            desired_min_channels,
            // Newbie note: Execute this statement: None,
            None,
            // Newbie note: Execute this statement: None,
            None,
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(clippy::too_many_arguments)]
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
        // Newbie note: Execute this statement: buffer_size: usize,
        buffer_size: usize,
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: device_query: Option<&str>,
        device_query: Option<&str>,
        // Newbie note: Execute this statement: interleaved_channels_limit: Option<usize>,
        interleaved_channels_limit: Option<usize>,
        // Newbie note: Execute this statement: prefer_uma16: bool,
        prefer_uma16: bool,
        // Newbie note: Execute this statement: input_gain: f32,
        input_gain: f32,
        // Newbie note: Execute this statement: desired_min_channels: Option<usize>,
        desired_min_channels: Option<usize>,
        // Newbie note: Execute this statement: queue_capacity_override: Option<usize>,
        queue_capacity_override: Option<usize>,
        // Newbie note: Execute this statement: pool_capacity_override: Option<usize>,
        pool_capacity_override: Option<usize>,
    // Newbie note: Start a new block for: ) -> Result<Self>.
    ) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let host = cpal::default_host();
        // Newbie note: Create a local variable for temporary data.
        let desired_channels = desired_min_channels
            // Newbie note: Execute this statement: .or(interleaved_channels_limit)
            .or(interleaved_channels_limit)
            // Newbie note: Execute this statement: .unwrap_or(1)
            .unwrap_or(1)
            // Newbie note: Execute this statement: .max(1);
            .max(1);
        // Newbie note: Create a local variable for temporary data.
        let device = pick_input_device_auto(&host, device_query, prefer_uma16, desired_channels)?;

        // Newbie note: Create a local variable for temporary data.
        let device_name = device.name().context("Failed to query input device name")?;
        // Newbie note: Execute this statement: println!("Input device: {device_name}");
        println!("Input device: {device_name}");

        // Get default config - most reliable cross-platform approach
        // Newbie note: Create a local variable for temporary data.
        let default_config = device
            // Newbie note: Execute this statement: .default_input_config()
            .default_input_config()
            // Newbie note: Execute this statement: .context("No default input config")?;
            .context("No default input config")?;

        // Newbie note: Create a local variable for temporary data.
        let channels = default_config.channels();
        // Newbie note: Create a local variable for temporary data.
        let sample_rate = default_config.sample_rate().0;
        // Newbie note: Create a local variable for temporary data.
        let sample_format = default_config.sample_format();

        // Newbie note: Execute this statement: println!("Device config: {channels}ch @ {sample_rate}Hz ({sample_format})");
        println!("Device config: {channels}ch @ {sample_rate}Hz ({sample_format})");

        // Use device's preferred buffer size
        // Newbie note: Create a local variable for temporary data.
        let config = cpal::StreamConfig {
            // Newbie note: Execute this statement: channels,
            channels,
            // Newbie note: Execute this statement: sample_rate: default_config.sample_rate(),
            sample_rate: default_config.sample_rate(),
            // Newbie note: Execute this statement: buffer_size: cpal::BufferSize::Default,
            buffer_size: cpal::BufferSize::Default,
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let queue_capacity = queue_capacity_override.unwrap_or(buffer_size).max(4);
        // Newbie note: Create a local variable for temporary data.
        let pool_capacity = pool_capacity_override
            // Newbie note: Execute this statement: .unwrap_or_else(|| queue_capacity.saturating_mul(2))
            .unwrap_or_else(|| queue_capacity.saturating_mul(2))
            // Newbie note: Execute this statement: .max(8);
            .max(8);

        // Newbie note: Create a local variable for temporary data.
        let queue = Arc::new(ArrayQueue::new(queue_capacity));
        // Newbie note: Create a local variable for temporary data.
        let queue_pool = Arc::new(ArrayQueue::new(pool_capacity));

        // Newbie note: Create a local variable for temporary data.
        let interleaved_channels = interleaved_channels_limit
            // Newbie note: Execute this statement: .unwrap_or(0)
            .unwrap_or(0)
            // Newbie note: Execute this statement: .min(channels as usize);
            .min(channels as usize);
        // Newbie note: Create a local variable for temporary data.
        let (interleaved_queue, interleaved_pool, interleaved_channels) =
            // Newbie note: Check a condition and run this block only when it is true.
            if interleaved_channels >= 2 {
                // Newbie note: Open a grouped expression or argument list.
                (
                    // Newbie note: Execute this statement: Some(Arc::new(ArrayQueue::new(queue_capacity))),
                    Some(Arc::new(ArrayQueue::new(queue_capacity))),
                    // Newbie note: Execute this statement: Some(Arc::new(ArrayQueue::new(pool_capacity))),
                    Some(Arc::new(ArrayQueue::new(pool_capacity))),
                    // Newbie note: Execute this statement: interleaved_channels as u16,
                    interleaved_channels as u16,
                // Newbie note: Close this grouped expression or argument list.
                )
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: (None, None, 0u16)
                (None, None, 0u16)
            // Newbie note: End the current block and complete this statement.
            };

        // Newbie note: Create a local variable for temporary data.
        let dropped_mono_samples = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a local variable for temporary data.
        let dropped_interleaved_samples = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a local variable for temporary data.
        let ch_count = channels as usize;
        // Newbie note: Create a local variable for temporary data.
        let gain = sanitize_input_gain(input_gain);

        // Newbie note: Create a local variable for temporary data.
        let stream = match sample_format {
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::F32 => build_input_stream::<f32>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::I16 => build_input_stream::<i16>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::U16 => build_input_stream::<u16>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::I8 => build_input_stream::<i8>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::U8 => build_input_stream::<u8>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::I32 => build_input_stream::<i32>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::U32 => build_input_stream::<u32>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Define trait requirements for this generic type parameter.
            SampleFormat::F64 => build_input_stream::<f64>(
                // Newbie note: Execute this statement: &device,
                &device,
                // Newbie note: Execute this statement: &config,
                &config,
                // Newbie note: Start a new block for: CallbackContext.
                CallbackContext {
                    // Newbie note: Execute this statement: channel_mode,
                    channel_mode,
                    // Newbie note: Execute this statement: channel_count: ch_count,
                    channel_count: ch_count,
                    // Newbie note: Execute this statement: queue: queue.clone(),
                    queue: queue.clone(),
                    // Newbie note: Execute this statement: queue_pool: queue_pool.clone(),
                    queue_pool: queue_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_queue: interleaved_queue.clone(),
                    interleaved_queue: interleaved_queue.clone(),
                    // Newbie note: Execute this statement: interleaved_pool: interleaved_pool.clone(),
                    interleaved_pool: interleaved_pool.clone(),
                    // Newbie note: Execute this statement: interleaved_channels: interleaved_channels as usize,
                    interleaved_channels: interleaved_channels as usize,
                    // Newbie note: Execute this statement: input_gain: gain,
                    input_gain: gain,
                    // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono_samples.clone(),
                    dropped_mono_samples: dropped_mono_samples.clone(),
                    // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    dropped_interleaved_samples: dropped_interleaved_samples.clone(),
                    // Newbie note: Execute this statement: auto_energy: vec![0.0; ch_count.max(1)],
                    auto_energy: vec![0.0; ch_count.max(1)],
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: )?,
            )?,
            // Newbie note: Execute this statement: other => anyhow::bail!("Unsupported input sample format: {other}"),
            other => anyhow::bail!("Unsupported input sample format: {other}"),
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Execute this statement: stream.play()?;
        stream.play()?;

        // Newbie note: Start a new block for: Ok(AudioCapture.
        Ok(AudioCapture {
            // Newbie note: Execute this statement: stream,
            stream,
            // Newbie note: Execute this statement: buffer_queue: queue,
            buffer_queue: queue,
            // Newbie note: Execute this statement: interleaved_queue,
            interleaved_queue,
            // Newbie note: Execute this statement: dropped_mono_samples,
            dropped_mono_samples,
            // Newbie note: Execute this statement: dropped_interleaved_samples,
            dropped_interleaved_samples,
            // Newbie note: Execute this statement: actual_sample_rate: sample_rate,
            actual_sample_rate: sample_rate,
            // Newbie note: Execute this statement: actual_channels: channels,
            actual_channels: channels,
            // Newbie note: Execute this statement: interleaved_channels,
            interleaved_channels,
            // Newbie note: Execute this statement: device_name,
            device_name,
            // Newbie note: Execute this statement: buffer_pool: queue_pool,
            buffer_pool: queue_pool,
            // Newbie note: Execute this statement: interleaved_pool,
            interleaved_pool,
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn take_dropped_samples(&self) -> u64 {
        // Newbie note: Execute this statement: self.take_dropped_mono_samples() + self.take_dropped_interleaved_samples()
        self.take_dropped_mono_samples() + self.take_dropped_interleaved_samples()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn take_dropped_mono_samples(&self) -> u64 {
        // Newbie note: Execute this statement: self.dropped_mono_samples.swap(0, Ordering::Relaxed)
        self.dropped_mono_samples.swap(0, Ordering::Relaxed)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn take_dropped_interleaved_samples(&self) -> u64 {
        // Newbie note: Execute this statement: self.dropped_interleaved_samples.swap(0, Ordering::Relaxed)
        self.dropped_interleaved_samples.swap(0, Ordering::Relaxed)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn recycle_mono_chunk(&self, chunk: Vec<f32>) {
        // Newbie note: Execute this statement: recycle_chunk_internal(&self.buffer_pool, chunk);
        recycle_chunk_internal(&self.buffer_pool, chunk);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn recycle_interleaved_chunk(&self, chunk: Vec<f32>) {
        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(pool) = self.interleaved_pool.as_ref() {
            // Newbie note: Execute this statement: recycle_chunk_internal(pool, chunk);
            recycle_chunk_internal(pool, chunk);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct InputDeviceDescriptor {
    // Newbie note: Execute this statement: device: cpal::Device,
    device: cpal::Device,
    // Newbie note: Execute this statement: name: String,
    name: String,
    // Newbie note: Execute this statement: default_channels: Option<u16>,
    default_channels: Option<u16>,
    // Newbie note: Execute this statement: default_sample_rate: Option<u32>,
    default_sample_rate: Option<u32>,
    // Newbie note: Execute this statement: default_sample_format: Option<SampleFormat>,
    default_sample_format: Option<SampleFormat>,
    // Newbie note: Execute this statement: max_channels: Option<u16>,
    max_channels: Option<u16>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl InputDeviceDescriptor {
    // Newbie note: Declare a function/method that performs a specific task.
    fn channel_score(&self) -> u16 {
        // Newbie note: Execute this statement: self.max_channels.or(self.default_channels).unwrap_or(0)
        self.max_channels.or(self.default_channels).unwrap_or(0)
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn inspect_input_device(device: cpal::Device) -> InputDeviceDescriptor {
    // Newbie note: Create a local variable for temporary data.
    let name = device.name().unwrap_or_else(|_| "<unknown>".to_string());
    // Newbie note: Create a local variable for temporary data.
    let default_cfg = device.default_input_config().ok();
    // Newbie note: Start a new block for: InputDeviceDescriptor.
    InputDeviceDescriptor {
        // Newbie note: Execute this statement: max_channels: max_supported_input_channels(&device),
        max_channels: max_supported_input_channels(&device),
        // Newbie note: Execute this statement: default_channels: default_cfg
        default_channels: default_cfg
            // Newbie note: Execute this statement: .as_ref()
            .as_ref()
            // Newbie note: Execute this statement: .map(cpal::SupportedStreamConfig::channels),
            .map(cpal::SupportedStreamConfig::channels),
        // Newbie note: Execute this statement: default_sample_rate: default_cfg.as_ref().map(|cfg| cfg.sample_rate().0),
        default_sample_rate: default_cfg.as_ref().map(|cfg| cfg.sample_rate().0),
        // Newbie note: Execute this statement: default_sample_format: default_cfg
        default_sample_format: default_cfg
            // Newbie note: Execute this statement: .as_ref()
            .as_ref()
            // Newbie note: Execute this statement: .map(cpal::SupportedStreamConfig::sample_format),
            .map(cpal::SupportedStreamConfig::sample_format),
        // Newbie note: Execute this statement: device,
        device,
        // Newbie note: Execute this statement: name,
        name,
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn max_supported_input_channels(device: &cpal::Device) -> Option<u16> {
    // Newbie note: Create a local variable for temporary data.
    let configs = device.supported_input_configs().ok()?;
    // Newbie note: Execute this statement: configs.map(|cfg| cfg.channels()).max()
    configs.map(|cfg| cfg.channels()).max()
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn looks_like_uma16_name(name: &str) -> bool {
    // Newbie note: Create a local variable for temporary data.
    let n = name.to_lowercase();
    // Newbie note: Execute this statement: n.contains("uma-16") || n.contains("uma16") || n.contains("minidsp")
    n.contains("uma-16") || n.contains("uma16") || n.contains("minidsp")
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn pick_input_device_auto(
    // Newbie note: Execute this statement: host: &cpal::Host,
    host: &cpal::Host,
    // Newbie note: Execute this statement: device_query: Option<&str>,
    device_query: Option<&str>,
    // Newbie note: Execute this statement: prefer_uma16: bool,
    prefer_uma16: bool,
    // Newbie note: Execute this statement: desired_min_channels: usize,
    desired_min_channels: usize,
// Newbie note: Start a new block for: ) -> Result<cpal::Device>.
) -> Result<cpal::Device> {
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some(query) = device_query {
        // Newbie note: Return a value early from this function.
        return pick_input_device(host, query);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let desired_channels = desired_min_channels.max(1) as u16;
    // Newbie note: Create a local variable for temporary data.
    let devices = host
        // Newbie note: Execute this statement: .input_devices()
        .input_devices()
        // Newbie note: Execute this statement: .context("Failed to enumerate input devices")?;
        .context("Failed to enumerate input devices")?;

    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_uma: Option<(u8, u16, cpal::Device)> = None;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_multichannel: Option<(u8, u16, cpal::Device)> = None;

    // Newbie note: Loop over values and run this code for each one.
    for device in devices {
        // Newbie note: Create a local variable for temporary data.
        let desc = inspect_input_device(device);
        // Newbie note: Create a local variable for temporary data.
        let score = desc.channel_score();
        // Newbie note: Create a local variable for temporary data.
        let meets = u8::from(score >= desired_channels);

        // Newbie note: Check a condition and run this block only when it is true.
        if prefer_uma16 && looks_like_uma16_name(&desc.name) {
            // Newbie note: Execute this statement: maybe_take_better((meets, score, desc.device), &mut best_uma);
            maybe_take_better((meets, score, desc.device), &mut best_uma);
            // Newbie note: Skip the rest of this loop iteration and move to the next one.
            continue;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if desired_channels > 1 {
            // Newbie note: Execute this statement: maybe_take_better((meets, score, desc.device), &mut best_multichannel);
            maybe_take_better((meets, score, desc.device), &mut best_multichannel);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if let Some((_, _, device)) = best_uma {
        // Newbie note: Return a value early from this function.
        return Ok(device);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if let Some((_, _, device)) = best_multichannel {
        // Newbie note: Return a value early from this function.
        return Ok(device);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: host.default_input_device()
    host.default_input_device()
        // Newbie note: Execute this statement: .context("No input device available")
        .context("No input device available")
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn maybe_take_better(
    // Newbie note: Execute this statement: candidate: (u8, u16, cpal::Device),
    candidate: (u8, u16, cpal::Device),
    // Newbie note: Execute this statement: slot: &mut Option<(u8, u16, cpal::Device)>,
    slot: &mut Option<(u8, u16, cpal::Device)>,
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Create a local variable for temporary data.
    let replace = match slot.as_ref() {
        // Newbie note: Execute this statement: None => true,
        None => true,
        // Newbie note: Execute this statement: Some((meets, score, _)) => (candidate.0, candidate.1) > (*meets, *score),
        Some((meets, score, _)) => (candidate.0, candidate.1) > (*meets, *score),
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Check a condition and run this block only when it is true.
    if replace {
        // Newbie note: Execute this statement: *slot = Some(candidate);
        *slot = Some(candidate);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn pick_input_device(host: &cpal::Host, query: &str) -> Result<cpal::Device> {
    // Newbie note: Create a local variable for temporary data.
    let query = query.trim();
    // Newbie note: Check a condition and run this block only when it is true.
    if query.is_empty() {
        // Newbie note: Execute this statement: anyhow::bail!("Input device query was empty");
        anyhow::bail!("Input device query was empty");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let devices = host
        // Newbie note: Execute this statement: .input_devices()
        .input_devices()
        // Newbie note: Execute this statement: .context("Failed to enumerate input devices")?;
        .context("Failed to enumerate input devices")?;

    // If query is a number, treat it as an index from list_input_devices().
    // Newbie note: Check a condition and run this block only when it is true.
    if let Ok(wanted_idx) = query.parse::<usize>() {
        // Newbie note: Loop over values and run this code for each one.
        for (idx, device) in devices.enumerate() {
            // Newbie note: Check a condition and run this block only when it is true.
            if idx == wanted_idx {
                // Newbie note: Return a value early from this function.
                return Ok(device);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: anyhow::bail!("No input device at index {wanted_idx}");
        anyhow::bail!("No input device at index {wanted_idx}");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let q = query.to_lowercase();
    // Newbie note: Loop over values and run this code for each one.
    for device in devices {
        // Newbie note: Create a local variable for temporary data.
        let name = match device.name() {
            // Newbie note: Execute this statement: Ok(n) => n,
            Ok(n) => n,
            // Newbie note: Execute this statement: Err(_) => continue,
            Err(_) => continue,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Check a condition and run this block only when it is true.
        if name.to_lowercase().contains(&q) {
            // Newbie note: Return a value early from this function.
            return Ok(device);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: anyhow::bail!("No input device matched query '{query}'");
    anyhow::bail!("No input device matched query '{query}'");
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn build_input_stream<T>(
    // Newbie note: Execute this statement: device: &cpal::Device,
    device: &cpal::Device,
    // Newbie note: Execute this statement: config: &cpal::StreamConfig,
    config: &cpal::StreamConfig,
    // Newbie note: Execute this statement: mut callback_ctx: CallbackContext,
    mut callback_ctx: CallbackContext,
// Newbie note: Execute this statement: ) -> Result<cpal::Stream>
) -> Result<cpal::Stream>
// Newbie note: Start extra trait bounds that constrain generic types.
where
    // Newbie note: Define trait requirements for this generic type parameter.
    T: Sample + SizedSample,
    // Newbie note: Execute this statement: f32: FromSample<T>,
    f32: FromSample<T>,
// Newbie note: Start a new block of code.
{
    // Newbie note: Create a local variable for temporary data.
    let stream = device.build_input_stream(
        // Newbie note: Execute this statement: config,
        config,
        // Newbie note: Start a new block for: move |data: &[T], _: &_|.
        move |data: &[T], _: &_| {
            // Newbie note: Execute this statement: process_input_data::<T>(data, &mut callback_ctx);
            process_input_data::<T>(data, &mut callback_ctx);
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Execute this statement: |err| eprintln!("Audio error: {err}"),
        |err| eprintln!("Audio error: {err}"),
        // Newbie note: Execute this statement: None,
        None,
    // Newbie note: Execute this statement: )?;
    )?;

    // Newbie note: Execute this statement: Ok(stream)
    Ok(stream)
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn process_input_data<T>(
    // Newbie note: Execute this statement: data: &[T],
    data: &[T],
    // Newbie note: Execute this statement: ctx: &mut CallbackContext,
    ctx: &mut CallbackContext,
// Newbie note: Execute this statement: ) where
) where
    // Newbie note: Define trait requirements for this generic type parameter.
    T: Sample,
    // Newbie note: Execute this statement: f32: FromSample<T>,
    f32: FromSample<T>,
// Newbie note: Start a new block of code.
{
    // Newbie note: Create a local variable for temporary data.
    let channel_count = ctx.channel_count;
    // Newbie note: Create a local variable for temporary data.
    let frame_count = data.len() / channel_count.max(1);
    // Newbie note: Check a condition and run this block only when it is true.
    if frame_count == 0 {
        // Newbie note: Execute this statement: return;
        return;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let gain = ctx.input_gain;
    // Newbie note: Create a local variable for temporary data.
    let maybe_interleaved_queue_pool = ctx
        // Newbie note: Execute this statement: .interleaved_queue
        .interleaved_queue
        // Newbie note: Execute this statement: .as_deref()
        .as_deref()
        // Newbie note: Execute this statement: .zip(ctx.interleaved_pool.as_deref());
        .zip(ctx.interleaved_pool.as_deref());
    // Newbie note: Create a local variable for temporary data.
    let want_interleaved = maybe_interleaved_queue_pool.is_some() && ctx.interleaved_channels > 0;

    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = take_buffer(ctx.queue_pool.as_ref(), frame_count);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut interleaved = if let Some((_, pool)) = maybe_interleaved_queue_pool {
        // Newbie note: Execute this statement: take_buffer(pool, frame_count * ctx.interleaved_channels)
        take_buffer(pool, frame_count * ctx.interleaved_channels)
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Define trait requirements for this generic type parameter.
        Vec::new()
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match ctx.channel_mode {
        // Newbie note: Define trait requirements for this generic type parameter.
        ChannelMode::First => {
            // Newbie note: Loop over values and run this code for each one.
            for chunk in data.chunks_exact(channel_count) {
                // Newbie note: Check a condition and run this block only when it is true.
                if want_interleaved {
                    // Newbie note: Loop over values and run this code for each one.
                    for (ch_idx, &sample) in chunk.iter().enumerate().take(ctx.interleaved_channels)
                    // Newbie note: Start a new block of code.
                    {
                        // Newbie note: Create a local variable for temporary data.
                        let v = f32::from_sample(sample) * gain;
                        // Newbie note: Execute this statement: interleaved.push(v);
                        interleaved.push(v);
                        // Newbie note: Check a condition and run this block only when it is true.
                        if ch_idx == 0 {
                            // Newbie note: Execute this statement: out.push(v);
                            out.push(v);
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Execute this statement: out.push(f32::from_sample(chunk[0]) * gain);
                    out.push(f32::from_sample(chunk[0]) * gain);
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        ChannelMode::Select(idx) => {
            // Newbie note: Create a local variable for temporary data.
            let idx = idx.min(channel_count.saturating_sub(1));
            // Newbie note: Loop over values and run this code for each one.
            for chunk in data.chunks_exact(channel_count) {
                // Newbie note: Check a condition and run this block only when it is true.
                if want_interleaved {
                    // Newbie note: Create a mutable local variable that can be updated later.
                    let mut selected = 0.0f32;
                    // Newbie note: Loop over values and run this code for each one.
                    for (ch_idx, &sample) in chunk.iter().enumerate().take(ctx.interleaved_channels)
                    // Newbie note: Start a new block of code.
                    {
                        // Newbie note: Create a local variable for temporary data.
                        let v = f32::from_sample(sample) * gain;
                        // Newbie note: Execute this statement: interleaved.push(v);
                        interleaved.push(v);
                        // Newbie note: Check a condition and run this block only when it is true.
                        if ch_idx == idx {
                            // Newbie note: Execute this statement: selected = v;
                            selected = v;
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }
                    // If selected channel is outside the interleaved subset, fall back to direct read.
                    // Newbie note: Check a condition and run this block only when it is true.
                    if idx >= ctx.interleaved_channels {
                        // Newbie note: Execute this statement: selected = f32::from_sample(chunk[idx]) * gain;
                        selected = f32::from_sample(chunk[idx]) * gain;
                    // Newbie note: End the current block of code.
                    }
                    // Newbie note: Execute this statement: out.push(selected);
                    out.push(selected);
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Execute this statement: out.push(f32::from_sample(chunk[idx]) * gain);
                    out.push(f32::from_sample(chunk[idx]) * gain);
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        ChannelMode::Average => {
            // Newbie note: Check a condition and run this block only when it is true.
            if channel_count == 1 {
                // Newbie note: Loop over values and run this code for each one.
                for &sample in data {
                    // Newbie note: Execute this statement: out.push(f32::from_sample(sample) * gain);
                    out.push(f32::from_sample(sample) * gain);
                // Newbie note: End the current block of code.
                }
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Create a local variable for temporary data.
                let inv_ch = 1.0 / channel_count as f32;
                // Newbie note: Loop over values and run this code for each one.
                for chunk in data.chunks_exact(channel_count) {
                    // Newbie note: Create a mutable local variable that can be updated later.
                    let mut sum = 0.0f32;
                    // Newbie note: Loop over values and run this code for each one.
                    for (ch_idx, &sample) in chunk.iter().enumerate() {
                        // Newbie note: Create a local variable for temporary data.
                        let v = f32::from_sample(sample) * gain;
                        // Newbie note: Execute this statement: sum += v;
                        sum += v;
                        // Newbie note: Check a condition and run this block only when it is true.
                        if ch_idx < ctx.interleaved_channels {
                            // Newbie note: Execute this statement: interleaved.push(v);
                            interleaved.push(v);
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }
                    // Newbie note: Execute this statement: out.push(sum * inv_ch);
                    out.push(sum * inv_ch);
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        ChannelMode::Auto => {
            // Newbie note: Execute this statement: ctx.auto_energy.fill(0.0);
            ctx.auto_energy.fill(0.0);
            // Newbie note: Loop over values and run this code for each one.
            for chunk in data.chunks_exact(channel_count) {
                // Newbie note: Loop over values and run this code for each one.
                for (ch_idx, &sample) in chunk.iter().enumerate() {
                    // Newbie note: Create a local variable for temporary data.
                    let v = f32::from_sample(sample) * gain;
                    // Newbie note: Execute this statement: ctx.auto_energy[ch_idx] += v * v;
                    ctx.auto_energy[ch_idx] += v * v;
                    // Newbie note: Check a condition and run this block only when it is true.
                    if want_interleaved && ch_idx < ctx.interleaved_channels {
                        // Newbie note: Execute this statement: interleaved.push(v);
                        interleaved.push(v);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }

            // Newbie note: Create a mutable local variable that can be updated later.
            let mut best_idx = 0usize;
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut best_e = f32::NEG_INFINITY;
            // Newbie note: Loop over values and run this code for each one.
            for (i, &e) in ctx.auto_energy.iter().enumerate() {
                // Newbie note: Check a condition and run this block only when it is true.
                if e > best_e {
                    // Newbie note: Execute this statement: best_e = e;
                    best_e = e;
                    // Newbie note: Execute this statement: best_idx = i;
                    best_idx = i;
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }

            // Second pass: extract the chosen channel.
            // Newbie note: Loop over values and run this code for each one.
            for chunk in data.chunks_exact(channel_count) {
                // Newbie note: Execute this statement: out.push(f32::from_sample(chunk[best_idx]) * gain);
                out.push(f32::from_sample(chunk[best_idx]) * gain);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: push_chunk(
    push_chunk(
        // Newbie note: Execute this statement: ctx.queue.as_ref(),
        ctx.queue.as_ref(),
        // Newbie note: Execute this statement: ctx.queue_pool.as_ref(),
        ctx.queue_pool.as_ref(),
        // Newbie note: Execute this statement: &ctx.dropped_mono_samples,
        &ctx.dropped_mono_samples,
        // Newbie note: Execute this statement: out,
        out,
    // Newbie note: Execute this statement: );
    );
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some((q, pool)) = maybe_interleaved_queue_pool {
        // Newbie note: Check a condition and run this block only when it is true.
        if want_interleaved && !interleaved.is_empty() {
            // Newbie note: Execute this statement: push_chunk(q, pool, &ctx.dropped_interleaved_samples, interleaved);
            push_chunk(q, pool, &ctx.dropped_interleaved_samples, interleaved);
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: recycle_chunk_internal(pool, interleaved);
            recycle_chunk_internal(pool, interleaved);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn take_buffer(pool: &ArrayQueue<Vec<f32>>, min_capacity: usize) -> Vec<f32> {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = pool.pop().unwrap_or_default();
    // Newbie note: Execute this statement: out.clear();
    out.clear();
    // Newbie note: Check a condition and run this block only when it is true.
    if out.capacity() < min_capacity {
        // Newbie note: Execute this statement: out.reserve(min_capacity - out.capacity());
        out.reserve(min_capacity - out.capacity());
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: out
    out
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn push_chunk(
    // Newbie note: Execute this statement: queue: &ArrayQueue<Vec<f32>>,
    queue: &ArrayQueue<Vec<f32>>,
    // Newbie note: Execute this statement: recycle_pool: &ArrayQueue<Vec<f32>>,
    recycle_pool: &ArrayQueue<Vec<f32>>,
    // Newbie note: Execute this statement: dropped_samples: &AtomicU64,
    dropped_samples: &AtomicU64,
    // Newbie note: Execute this statement: chunk: Vec<f32>,
    chunk: Vec<f32>,
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Check a condition and run this block only when it is true.
    if chunk.is_empty() {
        // Newbie note: Execute this statement: recycle_chunk_internal(recycle_pool, chunk);
        recycle_chunk_internal(recycle_pool, chunk);
        // Newbie note: Execute this statement: return;
        return;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if let Some(evicted) = queue.force_push(chunk) {
        // Newbie note: Execute this statement: dropped_samples.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        dropped_samples.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        // Newbie note: Execute this statement: recycle_chunk_internal(recycle_pool, evicted);
        recycle_chunk_internal(recycle_pool, evicted);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn recycle_chunk_internal(pool: &ArrayQueue<Vec<f32>>, mut chunk: Vec<f32>) {
    // Newbie note: Execute this statement: chunk.clear();
    chunk.clear();
    // Newbie note: Create a local variable for temporary data.
    let _ = pool.push(chunk);
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn sanitize_input_gain(input_gain: f32) -> f32 {
    // Newbie note: Check a condition and run this block only when it is true.
    if !input_gain.is_finite() {
        // Newbie note: Return a value early from this function.
        return 1.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: input_gain.clamp(0.0, 64.0)
    input_gain.clamp(0.0, 64.0)
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{process_input_data, CallbackContext, ChannelMode};
    // Newbie note: Import a name so this file can refer to it directly.
    use crossbeam::queue::ArrayQueue;
    // Newbie note: Import a name so this file can refer to it directly.
    use std::sync::{
        // Newbie note: Execute this statement: atomic::{AtomicU64, Ordering},
        atomic::{AtomicU64, Ordering},
        // Newbie note: Execute this statement: Arc,
        Arc,
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(clippy::too_many_arguments)]
    // Newbie note: Declare a function/method that performs a specific task.
    fn make_ctx(
        // Newbie note: Execute this statement: channel_mode: ChannelMode,
        channel_mode: ChannelMode,
        // Newbie note: Execute this statement: channel_count: usize,
        channel_count: usize,
        // Newbie note: Execute this statement: queue: Arc<ArrayQueue<Vec<f32>>>,
        queue: Arc<ArrayQueue<Vec<f32>>>,
        // Newbie note: Execute this statement: queue_pool: Arc<ArrayQueue<Vec<f32>>>,
        queue_pool: Arc<ArrayQueue<Vec<f32>>>,
        // Newbie note: Execute this statement: inter_q: Option<Arc<ArrayQueue<Vec<f32>>>>,
        inter_q: Option<Arc<ArrayQueue<Vec<f32>>>>,
        // Newbie note: Execute this statement: inter_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
        inter_pool: Option<Arc<ArrayQueue<Vec<f32>>>>,
        // Newbie note: Execute this statement: inter_channels: usize,
        inter_channels: usize,
        // Newbie note: Execute this statement: gain: f32,
        gain: f32,
        // Newbie note: Execute this statement: dropped_mono: Arc<AtomicU64>,
        dropped_mono: Arc<AtomicU64>,
        // Newbie note: Execute this statement: dropped_inter: Arc<AtomicU64>,
        dropped_inter: Arc<AtomicU64>,
    // Newbie note: Start a new block for: ) -> CallbackContext.
    ) -> CallbackContext {
        // Newbie note: Start a new block for: CallbackContext.
        CallbackContext {
            // Newbie note: Execute this statement: channel_mode,
            channel_mode,
            // Newbie note: Execute this statement: channel_count,
            channel_count,
            // Newbie note: Execute this statement: queue,
            queue,
            // Newbie note: Execute this statement: queue_pool,
            queue_pool,
            // Newbie note: Execute this statement: interleaved_queue: inter_q,
            interleaved_queue: inter_q,
            // Newbie note: Execute this statement: interleaved_pool: inter_pool,
            interleaved_pool: inter_pool,
            // Newbie note: Execute this statement: interleaved_channels: inter_channels,
            interleaved_channels: inter_channels,
            // Newbie note: Execute this statement: input_gain: gain,
            input_gain: gain,
            // Newbie note: Execute this statement: dropped_mono_samples: dropped_mono,
            dropped_mono_samples: dropped_mono,
            // Newbie note: Execute this statement: dropped_interleaved_samples: dropped_inter,
            dropped_interleaved_samples: dropped_inter,
            // Newbie note: Execute this statement: auto_energy: vec![0.0; channel_count.max(1)],
            auto_energy: vec![0.0; channel_count.max(1)],
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn interleaved_capture_works_in_first_mode() {
        // 4-channel input, 3 frames:
        // frame0: [0,1,2,3], frame1: [10,11,12,13], frame2: [20,21,22,23]
        // Newbie note: Create a local variable for temporary data.
        let data: Vec<f32> = vec![
            // Newbie note: Execute this statement: 0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
            0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
        // Newbie note: Execute this statement: ];
        ];

        // Newbie note: Create a local variable for temporary data.
        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        // Newbie note: Create a local variable for temporary data.
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        // Newbie note: Create a local variable for temporary data.
        let inter_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        // Newbie note: Create a local variable for temporary data.
        let inter_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        // Newbie note: Create a local variable for temporary data.
        let dropped_mono = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a local variable for temporary data.
        let dropped_inter = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut ctx = make_ctx(
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelMode::First,
            // Newbie note: Execute this statement: 4,
            4,
            // Newbie note: Execute this statement: mono_q.clone(),
            mono_q.clone(),
            // Newbie note: Execute this statement: mono_pool,
            mono_pool,
            // Newbie note: Execute this statement: Some(inter_q.clone()),
            Some(inter_q.clone()),
            // Newbie note: Execute this statement: Some(inter_pool),
            Some(inter_pool),
            // Newbie note: Execute this statement: 2,
            2,
            // Newbie note: Execute this statement: 1.0,
            1.0,
            // Newbie note: Execute this statement: dropped_mono.clone(),
            dropped_mono.clone(),
            // Newbie note: Execute this statement: dropped_inter.clone(),
            dropped_inter.clone(),
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Execute this statement: process_input_data::<f32>(&data, &mut ctx);
        process_input_data::<f32>(&data, &mut ctx);

        // Newbie note: Create a local variable for temporary data.
        let mono = mono_q.pop().expect("mono chunk should be produced");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(mono, vec![0.0, 10.0, 20.0]);

        // Newbie note: Create a local variable for temporary data.
        let inter = inter_q.pop().expect("interleaved chunk should be produced");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(
            // Newbie note: Execute this statement: inter,
            inter,
            // Newbie note: Execute this statement: vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            // Newbie note: Execute this statement: "expected first 2 channels interleaved per frame"
            "expected first 2 channels interleaved per frame"
        // Newbie note: Execute this statement: );
        );

        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn select_mode_falls_back_when_selected_channel_not_in_interleaved_subset() {
        // 4-channel, 2 frames, select ch3 while interleaving only first 2 channels.
        // Newbie note: Create a local variable for temporary data.
        let data: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];

        // Newbie note: Create a local variable for temporary data.
        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        // Newbie note: Create a local variable for temporary data.
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        // Newbie note: Create a local variable for temporary data.
        let inter_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        // Newbie note: Create a local variable for temporary data.
        let inter_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        // Newbie note: Create a local variable for temporary data.
        let dropped_mono = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a local variable for temporary data.
        let dropped_inter = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut ctx = make_ctx(
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelMode::Select(3),
            // Newbie note: Execute this statement: 4,
            4,
            // Newbie note: Execute this statement: mono_q.clone(),
            mono_q.clone(),
            // Newbie note: Execute this statement: mono_pool,
            mono_pool,
            // Newbie note: Execute this statement: Some(inter_q.clone()),
            Some(inter_q.clone()),
            // Newbie note: Execute this statement: Some(inter_pool),
            Some(inter_pool),
            // Newbie note: Execute this statement: 2,
            2,
            // Newbie note: Execute this statement: 1.0,
            1.0,
            // Newbie note: Execute this statement: dropped_mono.clone(),
            dropped_mono.clone(),
            // Newbie note: Execute this statement: dropped_inter.clone(),
            dropped_inter.clone(),
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Execute this statement: process_input_data::<f32>(&data, &mut ctx);
        process_input_data::<f32>(&data, &mut ctx);

        // Newbie note: Create a local variable for temporary data.
        let mono = mono_q.pop().expect("mono chunk should be produced");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(mono, vec![3.0, 13.0]);

        // Newbie note: Create a local variable for temporary data.
        let inter = inter_q.pop().expect("interleaved chunk should be produced");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(inter, vec![0.0, 1.0, 10.0, 11.0]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn input_gain_is_applied() {
        // Newbie note: Create a local variable for temporary data.
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];

        // Newbie note: Create a local variable for temporary data.
        let mono_q: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(4));
        // Newbie note: Create a local variable for temporary data.
        let mono_pool: Arc<ArrayQueue<Vec<f32>>> = Arc::new(ArrayQueue::new(8));
        // Newbie note: Create a local variable for temporary data.
        let dropped_mono = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a local variable for temporary data.
        let dropped_inter = Arc::new(AtomicU64::new(0));
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut ctx = make_ctx(
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelMode::First,
            // Newbie note: Execute this statement: 2,
            2,
            // Newbie note: Execute this statement: mono_q.clone(),
            mono_q.clone(),
            // Newbie note: Execute this statement: mono_pool,
            mono_pool,
            // Newbie note: Execute this statement: None,
            None,
            // Newbie note: Execute this statement: None,
            None,
            // Newbie note: Execute this statement: 0,
            0,
            // Newbie note: Execute this statement: 2.0,
            2.0,
            // Newbie note: Execute this statement: dropped_mono.clone(),
            dropped_mono.clone(),
            // Newbie note: Execute this statement: dropped_inter.clone(),
            dropped_inter.clone(),
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Execute this statement: process_input_data::<f32>(&data, &mut ctx);
        process_input_data::<f32>(&data, &mut ctx);

        // Newbie note: Create a local variable for temporary data.
        let mono = mono_q.pop().expect("mono chunk should be produced");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(mono, vec![2.0, 6.0]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_mono.load(Ordering::Relaxed), 0);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(dropped_inter.load(Ordering::Relaxed), 0);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
