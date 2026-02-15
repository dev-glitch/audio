// Newbie note: Import a name so this file can refer to it directly.
use crate::classifier::Classifier;
// Newbie note: Import a name so this file can refer to it directly.
use chrono::Local;
// Newbie note: Import a name so this file can refer to it directly.
use console::{style, Term};
// Newbie note: Import a name so this file can refer to it directly.
use std::io::Result;

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct CustomHeadView<'a> {
    // Newbie note: Execute this statement: pub label: &'a str,
    pub label: &'a str,
    // Newbie note: Execute this statement: pub score: f32,
    pub score: f32,
    // Newbie note: Execute this statement: pub active: bool,
    pub active: bool,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct Display {
    // Newbie note: Execute this statement: term: Term,
    term: Term,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Default for Display {
    // Newbie note: Declare a function/method that performs a specific task.
    fn default() -> Self {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::new()
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Display {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new() -> Self {
        // Newbie note: Start a new block for: Display.
        Display {
            // Newbie note: Execute this statement: term: Term::stdout(),
            term: Term::stdout(),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn print_welcome(&self) -> Result<()> {
        // Newbie note: Execute this statement: self.term
        self.term
            // Newbie note: Execute this statement: .write_line(&style("=").dim().bold().to_string().repeat(60))?;
            .write_line(&style("=").dim().bold().to_string().repeat(60))?;
        // Newbie note: Execute this statement: self.term.write_line(&format!(
        self.term.write_line(&format!(
            // Newbie note: Execute this statement: "🎤 {}",
            "🎤 {}",
            // Newbie note: Execute this statement: style("YAMNET RUST AUDIO CLASSIFIER").bold().cyan()
            style("YAMNET RUST AUDIO CLASSIFIER").bold().cyan()
        // Newbie note: Execute this statement: ))?;
        ))?;
        // Newbie note: Execute this statement: self.term
        self.term
            // Newbie note: Execute this statement: .write_line(&style("=").dim().bold().to_string().repeat(60))?;
            .write_line(&style("=").dim().bold().to_string().repeat(60))?;
        // Newbie note: Execute this statement: self.term.write_line("Listening... (Ctrl+C to stop)")?;
        self.term.write_line("Listening... (Ctrl+C to stop)")?;
        // Newbie note: Execute this statement: self.term
        self.term
            // Newbie note: Execute this statement: .write_line(&style("-").dim().to_string().repeat(60))?;
            .write_line(&style("-").dim().to_string().repeat(60))?;
        // Newbie note: Execute this statement: Ok(())
        Ok(())
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn update(
        // Newbie note: Execute this statement: &self,
        &self,
        // Newbie note: Execute this statement: classifier: &Classifier,
        classifier: &Classifier,
        // Newbie note: Execute this statement: targets: &[(usize, f32)],
        targets: &[(usize, f32)],
        // Newbie note: Execute this statement: top_k: &[(usize, f32)],
        top_k: &[(usize, f32)],
        // Newbie note: Execute this statement: rms: f32,
        rms: f32,
        // Newbie note: Execute this statement: custom_heads: &[CustomHeadView<'_>],
        custom_heads: &[CustomHeadView<'_>],
        // Newbie note: Execute this statement: doa_deg: Option<f32>,
        doa_deg: Option<f32>,
    // Newbie note: Start a new block for: ) -> Result<()>.
    ) -> Result<()> {
        // Newbie note: Create a local variable for temporary data.
        let timestamp = Local::now().format("%H:%M:%S");
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut output = String::new();

        // Newbie note: Loop over values and run this code for each one.
        for custom in custom_heads {
            // Newbie note: Create a local variable for temporary data.
            let label = if custom.active {
                // Newbie note: Execute this statement: style(custom.label).bold().yellow().to_string()
                style(custom.label).bold().yellow().to_string()
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: style(custom.label).yellow().to_string()
                style(custom.label).yellow().to_string()
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Create a local variable for temporary data.
            let state = if custom.active {
                // Newbie note: Execute this statement: style("ACTIVE").bold().red().to_string()
                style("ACTIVE").bold().red().to_string()
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: style("monitor").dim().to_string()
                style("monitor").dim().to_string()
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Execute this statement: output.push_str(&format!(
            output.push_str(&format!(
                // Newbie note: Execute this statement: ">>> {}: {:.1}% ({})\n",
                ">>> {}: {:.1}% ({})\n",
                // Newbie note: Execute this statement: label,
                label,
                // Newbie note: Execute this statement: custom.score * 100.0,
                custom.score * 100.0,
                // Newbie note: Execute this statement: state
                state
            // Newbie note: Execute this statement: ));
            ));
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if !targets.is_empty() {
            // Newbie note: Create a local variable for temporary data.
            let target_str: Vec<String> = targets
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Start a new block for: .map(|(class_id, score)|.
                .map(|(class_id, score)| {
                    // Newbie note: Create a local variable for temporary data.
                    let label = classifier.target_label(*class_id);
                    // Newbie note: Execute this statement: format!("{}: {:.1}%", style(label).bold().red(), score * 100.0)
                    format!("{}: {:.1}%", style(label).bold().red(), score * 100.0)
                // Newbie note: Execute this statement: })
                })
                // Newbie note: Execute this statement: .collect();
                .collect();
            // Newbie note: Execute this statement: output.push_str(&format!(">>> {}\n", target_str.join(" | ")));
            output.push_str(&format!(">>> {}\n", target_str.join(" | ")));
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if !top_k.is_empty() {
            // Newbie note: Create a local variable for temporary data.
            let top_str: Vec<String> = top_k
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Start a new block for: .map(|(class_id, score)|.
                .map(|(class_id, score)| {
                    // Newbie note: Execute this statement: format!(
                    format!(
                        // Newbie note: Execute this statement: "{}: {:.1}%",
                        "{}: {:.1}%",
                        // Newbie note: Execute this statement: classifier.class_name(*class_id),
                        classifier.class_name(*class_id),
                        // Newbie note: Execute this statement: score * 100.0
                        score * 100.0
                    // Newbie note: Close this grouped expression or argument list.
                    )
                // Newbie note: Execute this statement: })
                })
                // Newbie note: Execute this statement: .collect();
                .collect();
            // Newbie note: Execute this statement: output.push_str(&format!("    {}\n", top_str.join(" | ")));
            output.push_str(&format!("    {}\n", top_str.join(" | ")));
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if !output.is_empty() {
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut full_output = String::with_capacity(512);
            // Newbie note: Check a condition and run this block only when it is true.
            if let Some(doa) = doa_deg {
                // Newbie note: Execute this statement: full_output.push_str(&format!(
                full_output.push_str(&format!(
                    // Newbie note: Execute this statement: "\n[{}] (RMS: {:.4}, DoA: {:.1}deg)\n",
                    "\n[{}] (RMS: {:.4}, DoA: {:.1}deg)\n",
                    // Newbie note: Execute this statement: timestamp, rms, doa
                    timestamp, rms, doa
                // Newbie note: Execute this statement: ));
                ));
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: full_output.push_str(&format!("\n[{}] (RMS: {:.4})\n", timestamp, rms));
                full_output.push_str(&format!("\n[{}] (RMS: {:.4})\n", timestamp, rms));
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: full_output.push_str(output.trim_end());
            full_output.push_str(output.trim_end());
            // Newbie note: Execute this statement: full_output.push('\n');
            full_output.push('\n');
            // Newbie note: Execute this statement: self.term.write_str(&full_output)?;
            self.term.write_str(&full_output)?;
        // Newbie note: Start a new block for: } else.
        } else {
            // Optional: Print quiet status in place or just nothing
            // self.term.write_line(&format!("[{}] (quiet)", timestamp))?;
            // Or better, clear line and print quiet
            // self.term.clear_last_lines(1)?;
            // self.term.write_line(&format!("[{}] (quiet)", timestamp))?;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: Ok(())
        Ok(())
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
