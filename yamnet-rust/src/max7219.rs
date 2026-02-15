// Newbie note: Import a name so this file can refer to it directly.
use std::fs;
// Newbie note: Import a name so this file can refer to it directly.
use std::io::{Error, ErrorKind, Result};
// Newbie note: Import a name so this file can refer to it directly.
use std::path::{Path, PathBuf};
// Newbie note: Import a name so this file can refer to it directly.
use std::time::{SystemTime, UNIX_EPOCH};

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Debug, Default)]
// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct Max7219Config {
    // Newbie note: Execute this statement: pub frame_path: Option<String>,
    pub frame_path: Option<String>,
    // Newbie note: Execute this statement: pub bridge_path: Option<String>,
    pub bridge_path: Option<String>,
    // Newbie note: Execute this statement: pub health_path: Option<String>,
    pub health_path: Option<String>,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct Max7219Scaffold {
    // Newbie note: Execute this statement: frame_path: Option<PathBuf>,
    frame_path: Option<PathBuf>,
    // Newbie note: Execute this statement: bridge_path: Option<PathBuf>,
    bridge_path: Option<PathBuf>,
    // Newbie note: Execute this statement: health_path: Option<PathBuf>,
    health_path: Option<PathBuf>,
    // Newbie note: Execute this statement: last_bucket: Option<i32>,
    last_bucket: Option<i32>,
    // Newbie note: Execute this statement: writes_ok: u64,
    writes_ok: u64,
    // Newbie note: Execute this statement: writes_failed: u64,
    writes_failed: u64,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Max7219Scaffold {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new(config: Max7219Config) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let scaffold = Self {
            // Newbie note: Execute this statement: frame_path: config.frame_path.map(PathBuf::from),
            frame_path: config.frame_path.map(PathBuf::from),
            // Newbie note: Execute this statement: bridge_path: config.bridge_path.map(PathBuf::from),
            bridge_path: config.bridge_path.map(PathBuf::from),
            // Newbie note: Execute this statement: health_path: config.health_path.map(PathBuf::from),
            health_path: config.health_path.map(PathBuf::from),
            // Newbie note: Execute this statement: last_bucket: None,
            last_bucket: None,
            // Newbie note: Execute this statement: writes_ok: 0,
            writes_ok: 0,
            // Newbie note: Execute this statement: writes_failed: 0,
            writes_failed: 0,
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(path) = scaffold.bridge_path.as_ref() {
            // Newbie note: Execute this statement: validate_bridge_path(path)?;
            validate_bridge_path(path)?;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: scaffold.write_health("init", None)?;
        scaffold.write_health("init", None)?;
        // Newbie note: Execute this statement: Ok(scaffold)
        Ok(scaffold)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn enabled(&self) -> bool {
        // Newbie note: Execute this statement: self.frame_path.is_some() || self.bridge_path.is_some()
        self.frame_path.is_some() || self.bridge_path.is_some()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn update_direction(&mut self, doa_deg: Option<f32>) -> Result<()> {
        // Newbie note: Check a condition and run this block only when it is true.
        if !self.enabled() {
            // Newbie note: Return a value early from this function.
            return Ok(());
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let Some(doa) = doa_deg else {
            // Newbie note: Return a value early from this function.
            return Ok(());
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let bucket = direction_bucket(doa);
        // Newbie note: Check a condition and run this block only when it is true.
        if self.last_bucket == Some(bucket) {
            // Newbie note: Return a value early from this function.
            return Ok(());
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: self.last_bucket = Some(bucket);
        self.last_bucket = Some(bucket);

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut canvas = [[0u8; 16]; 16];
        // Newbie note: Execute this statement: draw_arrow(&mut canvas, bucket);
        draw_arrow(&mut canvas, bucket);
        // Newbie note: Create a local variable for temporary data.
        let modules = split_2x2_modules(&canvas);
        // Newbie note: Create a local variable for temporary data.
        let payload = render_frame_payload(bucket, &modules);

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut errors = Vec::new();

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(path) = self.frame_path.as_ref() {
            // Newbie note: Check a condition and run this block only when it is true.
            if let Err(err) = fs::write(path, payload.as_bytes()) {
                // Newbie note: Execute this statement: errors.push(format!("frame write failed ({}): {err}", path.display()));
                errors.push(format!("frame write failed ({}): {err}", path.display()));
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(path) = self.bridge_path.as_ref() {
            // Newbie note: Check a condition and run this block only when it is true.
            if let Err(err) = fs::write(path, payload.as_bytes()) {
                // Newbie note: Execute this statement: errors.push(format!("bridge write failed ({}): {err}", path.display()));
                errors.push(format!("bridge write failed ({}): {err}", path.display()));
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if errors.is_empty() {
            // Newbie note: Execute this statement: self.writes_ok = self.writes_ok.saturating_add(1);
            self.writes_ok = self.writes_ok.saturating_add(1);
            // Newbie note: Execute this statement: self.write_health("healthy", None)?;
            self.write_health("healthy", None)?;
            // Newbie note: Return a value early from this function.
            return Ok(());
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: self.writes_failed = self.writes_failed.saturating_add(1);
        self.writes_failed = self.writes_failed.saturating_add(1);
        // Newbie note: Create a local variable for temporary data.
        let error_text = errors.join("; ");
        // Newbie note: Execute this statement: self.write_health("degraded", Some(&error_text))?;
        self.write_health("degraded", Some(&error_text))?;
        // Newbie note: Execute this statement: Err(Error::other(error_text))
        Err(Error::other(error_text))
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn write_health(&self, status: &str, last_error: Option<&str>) -> Result<()> {
        // Newbie note: Create a local variable for temporary data.
        let Some(path) = self.health_path.as_ref() else {
            // Newbie note: Return a value early from this function.
            return Ok(());
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let epoch_ms = SystemTime::now()
            // Newbie note: Execute this statement: .duration_since(UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            // Newbie note: Execute this statement: .unwrap_or_default()
            .unwrap_or_default()
            // Newbie note: Execute this statement: .as_millis();
            .as_millis();

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut out = String::new();
        // Newbie note: Execute this statement: out.push_str(&format!("timestamp_ms={epoch_ms}\n"));
        out.push_str(&format!("timestamp_ms={epoch_ms}\n"));
        // Newbie note: Execute this statement: out.push_str(&format!("status={status}\n"));
        out.push_str(&format!("status={status}\n"));
        // Newbie note: Execute this statement: out.push_str(&format!("writes_ok={}\n", self.writes_ok));
        out.push_str(&format!("writes_ok={}\n", self.writes_ok));
        // Newbie note: Execute this statement: out.push_str(&format!("writes_failed={}\n", self.writes_failed));
        out.push_str(&format!("writes_failed={}\n", self.writes_failed));
        // Newbie note: Execute this statement: out.push_str(&format!("last_bucket={}\n", self.last_bucket.unwrap_or(-1)));
        out.push_str(&format!("last_bucket={}\n", self.last_bucket.unwrap_or(-1)));
        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(bridge) = self.bridge_path.as_ref() {
            // Newbie note: Execute this statement: out.push_str(&format!("bridge_path={}\n", bridge.display()));
            out.push_str(&format!("bridge_path={}\n", bridge.display()));
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(err) = last_error {
            // Newbie note: Execute this statement: out.push_str(&format!("last_error={err}\n"));
            out.push_str(&format!("last_error={err}\n"));
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: fs::write(path, out)
        fs::write(path, out)
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn validate_bridge_path(path: &Path) -> Result<()> {
    // Newbie note: Create a local variable for temporary data.
    let meta = fs::metadata(path).map_err(|err| {
        // Newbie note: Define trait requirements for this generic type parameter.
        Error::new(
            // Newbie note: Define trait requirements for this generic type parameter.
            ErrorKind::NotFound,
            // Newbie note: Execute this statement: format!(
            format!(
                // Newbie note: Execute this statement: "MAX7219 bridge path '{}' is not available: {err}",
                "MAX7219 bridge path '{}' is not available: {err}",
                // Newbie note: Execute this statement: path.display()
                path.display()
            // Newbie note: Finish one argument or item and keep the call/list going.
            ),
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: Execute this statement: })?;
    })?;

    // Newbie note: Check a condition and run this block only when it is true.
    if meta.permissions().readonly() {
        // Newbie note: Return a value early from this function.
        return Err(Error::new(
            // Newbie note: Define trait requirements for this generic type parameter.
            ErrorKind::PermissionDenied,
            // Newbie note: Execute this statement: format!("MAX7219 bridge path '{}' is read-only", path.display()),
            format!("MAX7219 bridge path '{}' is read-only", path.display()),
        // Newbie note: Execute this statement: ));
        ));
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: Ok(())
    Ok(())
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn render_frame_payload(bucket: i32, modules: &[[u8; 8]; 4]) -> String {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = String::new();
    // Newbie note: Execute this statement: out.push_str(&format!("bucket={bucket}\n"));
    out.push_str(&format!("bucket={bucket}\n"));
    // Newbie note: Execute this statement: out.push_str("module_order=TL,TR,BL,BR\n");
    out.push_str("module_order=TL,TR,BL,BR\n");
    // Newbie note: Loop over values and run this code for each one.
    for (idx, module) in modules.iter().enumerate() {
        // Newbie note: Execute this statement: out.push_str(&format!("M{idx}:"));
        out.push_str(&format!("M{idx}:"));
        // Newbie note: Loop over values and run this code for each one.
        for row in module {
            // Newbie note: Execute this statement: out.push_str(&format!(" {:02X}", row));
            out.push_str(&format!(" {:02X}", row));
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: out.push('\n');
        out.push('\n');
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: out
    out
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn direction_bucket(doa_deg: f32) -> i32 {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut angle = doa_deg;
    // Newbie note: Repeat this block while the condition stays true.
    while angle < 0.0 {
        // Newbie note: Execute this statement: angle += 360.0;
        angle += 360.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Repeat this block while the condition stays true.
    while angle >= 360.0 {
        // Newbie note: Execute this statement: angle -= 360.0;
        angle -= 360.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: ((angle / 45.0).round() as i32) % 8
    ((angle / 45.0).round() as i32) % 8
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn draw_arrow(canvas: &mut [[u8; 16]; 16], bucket: i32) {
    // Newbie note: Create a local variable for temporary data.
    let cx = 7.5f32;
    // Newbie note: Create a local variable for temporary data.
    let cy = 7.5f32;
    // Newbie note: Create a local variable for temporary data.
    let dir = match bucket {
        // Newbie note: Execute this statement: 0 => (1.0f32, 0.0f32),
        0 => (1.0f32, 0.0f32),
        // Newbie note: Execute this statement: 1 => (0.707f32, -0.707f32),
        1 => (0.707f32, -0.707f32),
        // Newbie note: Execute this statement: 2 => (0.0f32, -1.0f32),
        2 => (0.0f32, -1.0f32),
        // Newbie note: Execute this statement: 3 => (-0.707f32, -0.707f32),
        3 => (-0.707f32, -0.707f32),
        // Newbie note: Execute this statement: 4 => (-1.0f32, 0.0f32),
        4 => (-1.0f32, 0.0f32),
        // Newbie note: Execute this statement: 5 => (-0.707f32, 0.707f32),
        5 => (-0.707f32, 0.707f32),
        // Newbie note: Execute this statement: 6 => (0.0f32, 1.0f32),
        6 => (0.0f32, 1.0f32),
        // Newbie note: Execute this statement: _ => (0.707f32, 0.707f32),
        _ => (0.707f32, 0.707f32),
    // Newbie note: End the current block and complete this statement.
    };

    // Shaft
    // Newbie note: Loop over values and run this code for each one.
    for step in 0..6 {
        // Newbie note: Create a local variable for temporary data.
        let x = (cx + dir.0 * step as f32).round() as i32;
        // Newbie note: Create a local variable for temporary data.
        let y = (cy + dir.1 * step as f32).round() as i32;
        // Newbie note: Execute this statement: set_px(canvas, x, y);
        set_px(canvas, x, y);
    // Newbie note: End the current block of code.
    }
    // Arrow head
    // Newbie note: Create a local variable for temporary data.
    let tip_x = (cx + dir.0 * 6.5).round() as i32;
    // Newbie note: Create a local variable for temporary data.
    let tip_y = (cy + dir.1 * 6.5).round() as i32;
    // Newbie note: Execute this statement: set_px(canvas, tip_x, tip_y);
    set_px(canvas, tip_x, tip_y);
    // Newbie note: Create a local variable for temporary data.
    let left = (-dir.1, dir.0);
    // Newbie note: Create a local variable for temporary data.
    let right = (dir.1, -dir.0);
    // Newbie note: Execute this statement: set_px(
    set_px(
        // Newbie note: Execute this statement: canvas,
        canvas,
        // Newbie note: Execute this statement: (tip_x as f32 - dir.0 * 1.5 + left.0 * 1.5).round() as i32,
        (tip_x as f32 - dir.0 * 1.5 + left.0 * 1.5).round() as i32,
        // Newbie note: Execute this statement: (tip_y as f32 - dir.1 * 1.5 + left.1 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + left.1 * 1.5).round() as i32,
    // Newbie note: Execute this statement: );
    );
    // Newbie note: Execute this statement: set_px(
    set_px(
        // Newbie note: Execute this statement: canvas,
        canvas,
        // Newbie note: Execute this statement: (tip_x as f32 - dir.0 * 1.5 + right.0 * 1.5).round() as i32,
        (tip_x as f32 - dir.0 * 1.5 + right.0 * 1.5).round() as i32,
        // Newbie note: Execute this statement: (tip_y as f32 - dir.1 * 1.5 + right.1 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + right.1 * 1.5).round() as i32,
    // Newbie note: Execute this statement: );
    );
    // Center marker
    // Newbie note: Execute this statement: set_px(canvas, cx.round() as i32, cy.round() as i32);
    set_px(canvas, cx.round() as i32, cy.round() as i32);
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn set_px(canvas: &mut [[u8; 16]; 16], x: i32, y: i32) {
    // Newbie note: Check a condition and run this block only when it is true.
    if (0..16).contains(&x) && (0..16).contains(&y) {
        // Newbie note: Execute this statement: canvas[y as usize][x as usize] = 1;
        canvas[y as usize][x as usize] = 1;
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn split_2x2_modules(canvas: &[[u8; 16]; 16]) -> [[u8; 8]; 4] {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = [[0u8; 8]; 4];
    // Newbie note: Loop over values and run this code for each one.
    for (module_idx, module) in out.iter_mut().enumerate() {
        // Newbie note: Create a local variable for temporary data.
        let module_x = if module_idx % 2 == 0 { 0 } else { 8 };
        // Newbie note: Create a local variable for temporary data.
        let module_y = if module_idx < 2 { 0 } else { 8 };
        // Newbie note: Loop over values and run this code for each one.
        for (row, slot) in module.iter_mut().enumerate() {
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut row_bits = 0u8;
            // Newbie note: Loop over values and run this code for each one.
            for col in 0..8 {
                // Newbie note: Create a local variable for temporary data.
                let x = module_x + col;
                // Newbie note: Create a local variable for temporary data.
                let y = module_y + row;
                // Newbie note: Check a condition and run this block only when it is true.
                if canvas[y][x] != 0 {
                    // Newbie note: Execute this statement: row_bits |= 1 << (7 - col);
                    row_bits |= 1 << (7 - col);
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: *slot = row_bits;
            *slot = row_bits;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: out
    out
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{
        // Newbie note: Execute this statement: draw_arrow, render_frame_payload, split_2x2_modules, Max7219Config, Max7219Scaffold,
        draw_arrow, render_frame_payload, split_2x2_modules, Max7219Config, Max7219Scaffold,
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn arrow_generates_non_empty_frame() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut canvas = [[0u8; 16]; 16];
        // Newbie note: Execute this statement: draw_arrow(&mut canvas, 0);
        draw_arrow(&mut canvas, 0);
        // Newbie note: Create a local variable for temporary data.
        let modules = split_2x2_modules(&canvas);
        // Newbie note: Create a local variable for temporary data.
        let count = modules
            // Newbie note: Execute this statement: .iter()
            .iter()
            // Newbie note: Execute this statement: .flat_map(|m| m.iter())
            .flat_map(|m| m.iter())
            // Newbie note: Execute this statement: .filter(|&&row| row != 0)
            .filter(|&&row| row != 0)
            // Newbie note: Execute this statement: .count();
            .count();
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(count > 0);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn payload_contains_expected_markers() {
        // Newbie note: Create a local variable for temporary data.
        let modules = [[0u8; 8]; 4];
        // Newbie note: Create a local variable for temporary data.
        let payload = render_frame_payload(3, &modules);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(payload.contains("bucket=3"));
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(payload.contains("module_order=TL,TR,BL,BR"));
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(payload.contains("M0:"));
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn health_file_is_written() {
        // Newbie note: Create a local variable for temporary data.
        let tmp = std::env::temp_dir();
        // Newbie note: Create a local variable for temporary data.
        let frame_path = tmp.join(format!(
            // Newbie note: Execute this statement: "yamnet_max7219_frame_{}_{}.txt",
            "yamnet_max7219_frame_{}_{}.txt",
            // Newbie note: Execute this statement: std::process::id(),
            std::process::id(),
            // Newbie note: Execute this statement: std::thread::current().name().unwrap_or("t")
            std::thread::current().name().unwrap_or("t")
        // Newbie note: Execute this statement: ));
        ));
        // Newbie note: Create a local variable for temporary data.
        let health_path = tmp.join(format!(
            // Newbie note: Execute this statement: "yamnet_max7219_health_{}_{}.txt",
            "yamnet_max7219_health_{}_{}.txt",
            // Newbie note: Execute this statement: std::process::id(),
            std::process::id(),
            // Newbie note: Execute this statement: std::thread::current().name().unwrap_or("t")
            std::thread::current().name().unwrap_or("t")
        // Newbie note: Execute this statement: ));
        ));

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut scaffold = Max7219Scaffold::new(Max7219Config {
            // Newbie note: Execute this statement: frame_path: Some(frame_path.display().to_string()),
            frame_path: Some(frame_path.display().to_string()),
            // Newbie note: Execute this statement: bridge_path: None,
            bridge_path: None,
            // Newbie note: Execute this statement: health_path: Some(health_path.display().to_string()),
            health_path: Some(health_path.display().to_string()),
        // Newbie note: Execute this statement: })
        })
        // Newbie note: Execute this statement: .expect("scaffold should build");
        .expect("scaffold should build");

        // Newbie note: Execute this statement: scaffold
        scaffold
            // Newbie note: Execute this statement: .update_direction(Some(90.0))
            .update_direction(Some(90.0))
            // Newbie note: Execute this statement: .expect("update should succeed");
            .expect("update should succeed");

        // Newbie note: Create a local variable for temporary data.
        let health = std::fs::read_to_string(&health_path).expect("health file should exist");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(health.contains("status=healthy"));

        // Newbie note: Create a local variable for temporary data.
        let _ = std::fs::remove_file(frame_path);
        // Newbie note: Create a local variable for temporary data.
        let _ = std::fs::remove_file(health_path);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
