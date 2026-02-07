use crate::classifier::Classifier;
use chrono::Local;
use console::{style, Term};
use std::io::Result;

pub struct CustomHeadView<'a> {
    pub label: &'a str,
    pub score: f32,
    pub active: bool,
}

pub struct Display {
    term: Term,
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

    pub fn update(
        &self,
        classifier: &Classifier,
        targets: &[(usize, f32)],
        top_k: &[(usize, f32)],
        rms: f32,
        custom_heads: &[CustomHeadView<'_>],
    ) -> Result<()> {
        let timestamp = Local::now().format("%H:%M:%S");
        let mut output = String::new();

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
            output.push_str(&format!(
                ">>> {}: {:.1}% ({})\n",
                label,
                custom.score * 100.0,
                state
            ));
        }

        if !targets.is_empty() {
            let target_str: Vec<String> = targets
                .iter()
                .map(|(class_id, score)| {
                    let label = classifier.target_label(*class_id);
                    format!("{}: {:.1}%", style(label).bold().red(), score * 100.0)
                })
                .collect();
            output.push_str(&format!(">>> {}\n", target_str.join(" | ")));
        }

        if !top_k.is_empty() {
            let top_str: Vec<String> = top_k
                .iter()
                .map(|(class_id, score)| {
                    format!(
                        "{}: {:.1}%",
                        classifier.class_name(*class_id),
                        score * 100.0
                    )
                })
                .collect();
            output.push_str(&format!("    {}\n", top_str.join(" | ")));
        }

        if !output.is_empty() {
            let mut full_output = String::with_capacity(512);
            full_output.push_str(&format!("\n[{}] (RMS: {:.4})\n", timestamp, rms));
            full_output.push_str(output.trim_end());
            self.term.write_str(&full_output)?;
        } else {
            // Optional: Print quiet status in place or just nothing
            // self.term.write_line(&format!("[{}] (quiet)", timestamp))?;
            // Or better, clear line and print quiet
            // self.term.clear_last_lines(1)?;
            // self.term.write_line(&format!("[{}] (quiet)", timestamp))?;
        }

        Ok(())
    }
}
