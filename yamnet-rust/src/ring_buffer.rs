pub struct AudioRingBuffer {
    pub buffer: Vec<f32>,
    pub write_idx: usize,
    pub len: usize,
}

pub struct InterleavedRingBuffer {
    pub buffer: Vec<f32>,
    pub write_frame: usize,
    pub len_frames: usize,
    pub channels: usize,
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

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn push_slice(&mut self, samples: &[f32]) {
        let cap = self.buffer.len();
        for &sample in samples {
            self.buffer[self.write_idx] = sample;
            self.write_idx += 1;
            if self.write_idx == cap {
                self.write_idx = 0;
            }
            if self.len < cap {
                self.len += 1;
            }
        }
    }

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
