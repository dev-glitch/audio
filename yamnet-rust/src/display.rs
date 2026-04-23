use crate::classifier::Classifier;
use chrono::Local;
use console::{style, Term};
use std::fmt::Write as _;
use std::io::Result;

pub struct CustomHeadView<'a> {
    pub label: &'a str,
    pub score: f32,
    pub active: bool,
}

pub struct DoaView<'a> {
    pub output_deg: f32,
    pub status: &'a str,
    pub confidence: f32,
    pub secondary_deg: Option<f32>,
    pub beam_score: Option<f32>,
    pub confirmed_output_deg: Option<f32>,
    pub confirmed_status: Option<&'a str>,
}

pub struct SourceView<'a> {
    pub arrow: &'a str,
    pub label: &'a str,
}

pub struct DisplayFrame<'a> {
    pub classifier: &'a Classifier,
    pub targets: &'a [(usize, f32)],
    pub top_k: &'a [(usize, f32)],
    pub rms: f32,
    pub custom_heads: &'a [CustomHeadView<'a>],
    pub sources: &'a [SourceView<'a>],
    pub doa: Option<DoaView<'a>>,
}

pub struct Display {
    term: Term,
    output_buf: String,
    full_buf: String,
}

fn format_confidence(value: f32) -> String {
    if value.abs() >= 0.01 {
        format!("{value:.2}")
    } else {
        format!("{value:.2e}")
    }
}

pub fn angle_to_arrow(angle_deg: f32) -> &'static str {
    let normalized = angle_deg.rem_euclid(360.0);
    let arrows = ["↓", "↗", "→", "↘", "↑", "↙", "←", "↖"];
    let idx = (((normalized + 22.5) % 360.0) / 45.0).floor() as usize;
    arrows[idx.min(arrows.len() - 1)]
}

impl Default for Display {
    fn default() -> Self {
        Self::new()
    }
}

impl Display {
    pub fn new() -> Self {
        Display {
            term: Term::stdout(),
            output_buf: String::with_capacity(512),
            full_buf: String::with_capacity(1024),
        }
    }

    pub fn print_welcome(&self) -> Result<()> {
        self.term
            .write_line(&style("=").dim().bold().to_string().repeat(60))?;
        self.term.write_line(&format!(
            "🎤 {}",
            style("YAMNET RUST AUDIO CLASSIFIER").bold().cyan()
        ))?;
        self.term
            .write_line(&style("=").dim().bold().to_string().repeat(60))?;
        self.term.write_line("Listening... (Ctrl+C to stop)")?;
        self.term
            .write_line(&style("-").dim().to_string().repeat(60))?;
        Ok(())
    }

    pub fn update(&mut self, frame: DisplayFrame<'_>) -> Result<()> {
        let DisplayFrame {
            classifier,
            targets,
            top_k,
            rms,
            custom_heads,
            sources,
            doa,
        } = frame;
        let timestamp = Local::now().format("%H:%M:%S");
        self.output_buf.clear();

        for custom in custom_heads {
            let label = if custom.active {
                style(custom.label).bold().yellow().to_string()
            } else {
                style(custom.label).yellow().to_string()
            };
            let state = if custom.active {
                style("ACTIVE").bold().red().to_string()
            } else {
                style("monitor").dim().to_string()
            };
            let _ = writeln!(
                self.output_buf,
                ">>> {}: {:.1}% ({})",
                label,
                custom.score * 100.0,
                state
            );
        }

        if !targets.is_empty() {
            self.output_buf.push_str(">>> ");
            for (i, (class_id, score)) in targets.iter().enumerate() {
                if i > 0 {
                    self.output_buf.push_str(" | ");
                }
                let label = classifier.target_label(*class_id);
                let _ = write!(
                    self.output_buf,
                    "{}: {:.1}%",
                    style(label).bold().red(),
                    score * 100.0
                );
            }
            self.output_buf.push('\n');
        }

        if !top_k.is_empty() {
            self.output_buf.push_str("    ");
            for (i, (class_id, score)) in top_k.iter().enumerate() {
                if i > 0 {
                    self.output_buf.push_str(" | ");
                }
                let _ = write!(
                    self.output_buf,
                    "{}: {:.1}%",
                    classifier.class_name(*class_id),
                    score * 100.0
                );
            }
            self.output_buf.push('\n');
        }

        if !sources.is_empty() {
            self.output_buf.push_str("    sources: ");
            for (idx, source) in sources.iter().enumerate() {
                if idx > 0 {
                    self.output_buf.push_str(" | ");
                }
                let _ = write!(self.output_buf, "{} {}", source.arrow, source.label);
            }
            self.output_buf.push('\n');
        }

        if !self.output_buf.is_empty() {
            self.full_buf.clear();
            if let Some(doa) = doa {
                let _ = write!(
                    self.full_buf,
                    "\n[{}] (RMS: {:.4}, DoA: {:.1}deg, {}, conf: {}",
                    timestamp,
                    rms,
                    doa.output_deg,
                    doa.status,
                    format_confidence(doa.confidence)
                );
                if let Some(secondary_deg) = doa.secondary_deg {
                    let _ = write!(self.full_buf, ", alt: {:.1}deg", secondary_deg);
                }
                if let Some(beam_score) = doa.beam_score {
                    let _ = write!(self.full_buf, ", beam: {:.2}", beam_score);
                }
                if let (Some(confirmed_output_deg), Some(confirmed_status)) =
                    (doa.confirmed_output_deg, doa.confirmed_status)
                {
                    let _ = write!(
                        self.full_buf,
                        ", confirmed: {:.1}deg {}",
                        confirmed_output_deg, confirmed_status
                    );
                }
                self.full_buf.push_str(")\n");
            } else {
                let _ = write!(self.full_buf, "\n[{}] (RMS: {:.4})\n", timestamp, rms);
            }
            self.full_buf.push_str(self.output_buf.trim_end());
            self.full_buf.push('\n');
            self.term.write_str(&self.full_buf)?;
        }

        Ok(())
    }
}
