//! Audio ring buffers for mono and interleaved multi-channel data.

pub struct AudioRingBuffer {
    buffer: Vec<f32>,
    write_idx: usize,
    len: usize,
}

pub struct InterleavedRingBuffer {
    buffer: Vec<f32>,
    write_frame: usize,
    len_frames: usize,
    channels: usize,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buffer: vec![0.0; cap],
            write_idx: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn push_slice(&mut self, samples: &[f32]) {
        let cap = self.buffer.len();
        let n = samples.len();
        if n == 0 {
            return;
        }
        // If input is larger than capacity, keep only the tail.
        let (src, write_n) = if n >= cap {
            (&samples[n - cap..], cap)
        } else {
            (samples, n)
        };
        let first = write_n.min(cap - self.write_idx);
        self.buffer[self.write_idx..self.write_idx + first].copy_from_slice(&src[..first]);
        let remaining = write_n - first;
        if remaining > 0 {
            self.buffer[..remaining].copy_from_slice(&src[first..first + remaining]);
        }
        self.write_idx = (self.write_idx + write_n) % cap;
        self.len = (self.len + n).min(cap);
    }

    #[inline]
    pub fn latest_into(&self, count: usize, out: &mut Vec<f32>) {
        let n = count.min(self.len);
        out.clear();
        out.resize(n, 0.0);
        if n == 0 {
            return;
        }

        let cap = self.buffer.len();
        let end = self.write_idx;
        let start = (end + cap - n) % cap;
        if start + n <= cap {
            out.copy_from_slice(&self.buffer[start..start + n]);
        } else {
            let first = cap - start;
            out[..first].copy_from_slice(&self.buffer[start..]);
            out[first..].copy_from_slice(&self.buffer[..(n - first)]);
        }
    }

    /// Return up to two contiguous slices covering the latest `count` samples (zero-copy).
    #[inline]
    pub fn latest_slices(&self, count: usize) -> (&[f32], &[f32]) {
        let n = count.min(self.len);
        if n == 0 {
            return (&[], &[]);
        }
        let cap = self.buffer.len();
        let start = (self.write_idx + cap - n) % cap;
        if start + n <= cap {
            (&self.buffer[start..start + n], &[])
        } else {
            (&self.buffer[start..], &self.buffer[..(n - (cap - start))])
        }
    }
}

impl InterleavedRingBuffer {
    pub fn new(capacity_frames: usize, channels: usize) -> Self {
        let ch = channels.max(1);
        let cap_frames = capacity_frames.max(1);
        Self {
            buffer: vec![0.0; cap_frames * ch],
            write_frame: 0,
            len_frames: 0,
            channels: ch,
        }
    }

    pub fn len_frames(&self) -> usize {
        self.len_frames
    }

    pub fn push_interleaved(&mut self, interleaved: &[f32]) {
        let ch = self.channels;
        if ch == 0 {
            return;
        }
        let frame_count = interleaved.len() / ch;
        if frame_count == 0 {
            return;
        }

        let cap_frames = self.buffer.len() / ch;
        let mut frames_remaining = frame_count.min(cap_frames);

        // If input block is larger than capacity, keep only the tail.
        let start_sample = (frame_count - frames_remaining) * ch;
        let src = &interleaved[start_sample..start_sample + frames_remaining * ch];

        let first_frames = frames_remaining.min(cap_frames - self.write_frame);
        let first_samples = first_frames * ch;
        let dst_start = self.write_frame * ch;
        self.buffer[dst_start..dst_start + first_samples].copy_from_slice(&src[..first_samples]);
        self.write_frame = (self.write_frame + first_frames) % cap_frames;
        frames_remaining -= first_frames;

        if frames_remaining > 0 {
            let remaining_samples = frames_remaining * ch;
            self.buffer[..remaining_samples]
                .copy_from_slice(&src[first_samples..first_samples + remaining_samples]);
            self.write_frame = frames_remaining % cap_frames;
        }

        self.len_frames = (self.len_frames + frame_count).min(cap_frames);
    }

    pub fn latest_into_frames(&self, frames: usize, out: &mut Vec<f32>) {
        let ch = self.channels;
        let n = frames.min(self.len_frames);
        out.clear();
        out.resize(n * ch, 0.0);
        if n == 0 {
            return;
        }

        let cap_frames = self.buffer.len() / ch;
        let end = self.write_frame;
        let start = (end + cap_frames - n) % cap_frames;
        if start + n <= cap_frames {
            out.copy_from_slice(&self.buffer[start * ch..(start + n) * ch]);
        } else {
            let first = cap_frames - start;
            out[..first * ch].copy_from_slice(&self.buffer[start * ch..]);
            out[first * ch..].copy_from_slice(&self.buffer[..(n - first) * ch]);
        }
    }
}

#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for &x in samples {
        acc = x.mul_add(x, acc);
    }
    (acc / samples.len() as f32).sqrt()
}

#[inline]
pub fn transpose_interleaved_to_planar(
    interleaved: &[f32],
    spatial_channels: usize,
    device_chunk: usize,
    planar_out: &mut [f32],
) {
    debug_assert_eq!(interleaved.len(), device_chunk * spatial_channels);
    debug_assert_eq!(planar_out.len(), device_chunk * spatial_channels);

    // Blocked transpose: process BLOCK-sized time windows to keep reads
    // within L1 cache. Without blocking, each read strides by spatial_channels
    // (16 for UMA-16), causing a cache miss nearly every access. The blocked
    // version loads a small tile of interleaved data into cache and processes
    // all channels within that tile before advancing.
    const BLOCK: usize = 16; // matches 64-byte cache line / 4 bytes per f32
    let mut t_block = 0;
    while t_block < device_chunk {
        let t_end = (t_block + BLOCK).min(device_chunk);
        for ch in 0..spatial_channels {
            let dst_base = ch * device_chunk;
            for t in t_block..t_end {
                planar_out[dst_base + t] = interleaved[t * spatial_channels + ch];
            }
        }
        t_block = t_end;
    }
}
