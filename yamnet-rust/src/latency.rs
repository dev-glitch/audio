/// Latency profiling and CSV logging.
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct LatencySample {
    pub fft_ms: f32,
    pub inference_ms: f32,
    pub stage_ms: f32,
    pub loop_ms: f32,
    pub frame_period_ms: f32,
}

pub struct LatencyRecordInput<'a> {
    pub frame_start: Instant,
    pub frame_done: Instant,
    pub backend: &'a str,
    pub ok_beams: usize,
    pub rms: f32,
    pub total_fft: Duration,
    pub total_inference: Duration,
}

pub struct LatencyDebug {
    samples: VecDeque<LatencySample>,
    window_cap: usize,
    report_interval: Duration,
    last_report: Instant,
    last_frame_start: Option<Instant>,
    start_time: Instant,
    writer: Option<BufWriter<File>>,
    sort_scratch: Vec<f32>,
}

impl LatencyDebug {
    pub fn maybe_new(
        enabled: bool,
        log_path: Option<&str>,
        report_interval_sec: f32,
        window_cap: usize,
    ) -> anyhow::Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }

        let mut writer = if let Some(path) = log_path {
            let file = File::create(path).map_err(|err| {
                anyhow::anyhow!("failed to create latency log file '{}': {}", path, err)
            })?;
            Some(BufWriter::new(file))
        } else {
            None
        };

        if let Some(w) = writer.as_mut() {
            writeln!(
                w,
                "t_sec,backend,ok_beams,rms,fft_ms,inference_ms,stage_ms,loop_ms,frame_period_ms"
            )
            .map_err(|err| anyhow::anyhow!("failed to write latency CSV header: {}", err))?;
            w.flush()
                .map_err(|err| anyhow::anyhow!("failed to flush latency CSV header: {}", err))?;
        }

        let interval = Duration::from_secs_f32(report_interval_sec.clamp(0.1, 120.0));
        let now = Instant::now();
        Ok(Some(Self {
            samples: VecDeque::with_capacity(window_cap.max(16)),
            window_cap: window_cap.max(16),
            report_interval: interval,
            last_report: now,
            last_frame_start: None,
            start_time: now,
            writer,
            sort_scratch: Vec::with_capacity(window_cap.max(16)),
        }))
    }

    pub fn record(&mut self, input: LatencyRecordInput<'_>) {
        let fft_ms = input.total_fft.as_secs_f32() * 1000.0;
        let inference_ms = input.total_inference.as_secs_f32() * 1000.0;
        let stage_ms = fft_ms + inference_ms;
        let loop_ms = input
            .frame_done
            .duration_since(input.frame_start)
            .as_secs_f32()
            * 1000.0;
        let frame_period_ms = self
            .last_frame_start
            .map(|prev| input.frame_start.duration_since(prev).as_secs_f32() * 1000.0)
            .unwrap_or(f32::NAN);
        self.last_frame_start = Some(input.frame_start);

        if self.samples.len() == self.window_cap {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(LatencySample {
            fft_ms,
            inference_ms,
            stage_ms,
            loop_ms,
            frame_period_ms,
        });

        if let Some(w) = self.writer.as_mut() {
            let t_sec = input
                .frame_done
                .duration_since(self.start_time)
                .as_secs_f32();
            if let Err(err) = writeln!(
                w,
                "{:.3},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3}",
                t_sec,
                input.backend,
                input.ok_beams,
                input.rms,
                fft_ms,
                inference_ms,
                stage_ms,
                loop_ms,
                frame_period_ms
            ) {
                eprintln!(
                    "Latency debug warning: disabling CSV logging after write failure: {}",
                    err
                );
                self.writer = None;
            }
        }

        self.maybe_report(input.frame_done);
    }

    pub fn maybe_report(&mut self, now: Instant) {
        if now.duration_since(self.last_report) < self.report_interval {
            return;
        }
        self.last_report = now;

        let (fft_mean, fft_p50, fft_p95) = match self.stats(|s| s.fft_ms) {
            Some(v) => v,
            None => return,
        };
        let (inf_mean, inf_p50, inf_p95) = match self.stats(|s| s.inference_ms) {
            Some(v) => v,
            None => return,
        };
        let (stage_mean, stage_p50, stage_p95) = match self.stats(|s| s.stage_ms) {
            Some(v) => v,
            None => return,
        };
        let (loop_mean, loop_p50, loop_p95) = match self.stats(|s| s.loop_ms) {
            Some(v) => v,
            None => return,
        };
        let (period_mean, period_p50, period_p95) =
            self.stats(|s| s.frame_period_ms)
                .unwrap_or((f32::NAN, f32::NAN, f32::NAN));

        eprintln!(
            "Latency stats (n={}): fft ms mean/p50/p95={:.2}/{:.2}/{:.2} | inf ms mean/p50/p95={:.2}/{:.2}/{:.2} | stage ms mean/p50/p95={:.2}/{:.2}/{:.2} | loop ms mean/p50/p95={:.2}/{:.2}/{:.2} | frame_period ms mean/p50/p95={:.2}/{:.2}/{:.2}",
            self.samples.len(),
            fft_mean, fft_p50, fft_p95,
            inf_mean, inf_p50, inf_p95,
            stage_mean, stage_p50, stage_p95,
            loop_mean, loop_p50, loop_p95,
            period_mean, period_p50, period_p95
        );

        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }

    pub fn stats<F>(&mut self, map: F) -> Option<(f32, f32, f32)>
    where
        F: Fn(&LatencySample) -> f32,
    {
        self.sort_scratch.clear();
        self.sort_scratch
            .extend(self.samples.iter().map(&map).filter(|v| v.is_finite()));
        if self.sort_scratch.is_empty() {
            return None;
        }
        self.sort_scratch.sort_by(f32::total_cmp);
        let len = self.sort_scratch.len();
        let mean = self.sort_scratch.iter().sum::<f32>() / len as f32;
        let p50 = self.sort_scratch[len / 2];
        let p95_idx = ((len as f32 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(len.saturating_sub(1));
        let p95 = self.sort_scratch[p95_idx];
        Some((mean, p50, p95))
    }
}
