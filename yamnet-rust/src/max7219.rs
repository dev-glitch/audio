use std::fs;
use std::io::{Error, ErrorKind, Result};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Default)]
pub struct Max7219Config {
    pub frame_path: Option<String>,
    pub bridge_path: Option<String>,
    pub health_path: Option<String>,
}

pub struct Max7219Scaffold {
    frame_path: Option<PathBuf>,
    bridge_path: Option<PathBuf>,
    health_path: Option<PathBuf>,
    last_bucket: Option<i32>,
    writes_ok: u64,
    writes_failed: u64,
}

impl Max7219Scaffold {
    pub fn new(config: Max7219Config) -> Result<Self> {
        let scaffold = Self {
            frame_path: config.frame_path.map(PathBuf::from),
            bridge_path: config.bridge_path.map(PathBuf::from),
            health_path: config.health_path.map(PathBuf::from),
            last_bucket: None,
            writes_ok: 0,
            writes_failed: 0,
        };

        if let Some(path) = scaffold.bridge_path.as_ref() {
            validate_bridge_path(path)?;
        }

        scaffold.write_health("init", None)?;
        Ok(scaffold)
    }

    pub fn enabled(&self) -> bool {
        self.frame_path.is_some() || self.bridge_path.is_some()
    }

    pub fn update_direction(&mut self, doa_deg: Option<f32>) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }

        let Some(doa) = doa_deg else {
            return Ok(());
        };

        let bucket = direction_bucket(doa);
        if self.last_bucket == Some(bucket) {
            return Ok(());
        }
        self.last_bucket = Some(bucket);

        let mut canvas = [[0u8; 16]; 16];
        draw_arrow(&mut canvas, bucket);
        let modules = split_2x2_modules(&canvas);
        let payload = render_frame_payload(bucket, &modules);

        let mut errors = Vec::new();

        if let Some(path) = self.frame_path.as_ref() {
            if let Err(err) = fs::write(path, payload.as_bytes()) {
                errors.push(format!("frame write failed ({}): {err}", path.display()));
            }
        }

        if let Some(path) = self.bridge_path.as_ref() {
            if let Err(err) = fs::write(path, payload.as_bytes()) {
                errors.push(format!("bridge write failed ({}): {err}", path.display()));
            }
        }

        if errors.is_empty() {
            self.writes_ok = self.writes_ok.saturating_add(1);
            self.write_health("healthy", None)?;
            return Ok(());
        }

        self.writes_failed = self.writes_failed.saturating_add(1);
        let error_text = errors.join("; ");
        self.write_health("degraded", Some(&error_text))?;
        Err(Error::other(error_text))
    }

    fn write_health(&self, status: &str, last_error: Option<&str>) -> Result<()> {
        let Some(path) = self.health_path.as_ref() else {
            return Ok(());
        };

        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();

        let mut out = String::new();
        out.push_str(&format!("timestamp_ms={epoch_ms}\n"));
        out.push_str(&format!("status={status}\n"));
        out.push_str(&format!("writes_ok={}\n", self.writes_ok));
        out.push_str(&format!("writes_failed={}\n", self.writes_failed));
        out.push_str(&format!("last_bucket={}\n", self.last_bucket.unwrap_or(-1)));
        if let Some(bridge) = self.bridge_path.as_ref() {
            out.push_str(&format!("bridge_path={}\n", bridge.display()));
        }
        if let Some(err) = last_error {
            out.push_str(&format!("last_error={err}\n"));
        }

        fs::write(path, out)
    }
}

fn validate_bridge_path(path: &Path) -> Result<()> {
    let meta = fs::metadata(path).map_err(|err| {
        Error::new(
            ErrorKind::NotFound,
            format!(
                "MAX7219 bridge path '{}' is not available: {err}",
                path.display()
            ),
        )
    })?;

    if meta.permissions().readonly() {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("MAX7219 bridge path '{}' is read-only", path.display()),
        ));
    }

    Ok(())
}

fn render_frame_payload(bucket: i32, modules: &[[u8; 8]; 4]) -> String {
    let mut out = String::new();
    out.push_str(&format!("bucket={bucket}\n"));
    out.push_str("module_order=TL,TR,BL,BR\n");
    for (idx, module) in modules.iter().enumerate() {
        out.push_str(&format!("M{idx}:"));
        for row in module {
            out.push_str(&format!(" {:02X}", row));
        }
        out.push('\n');
    }
    out
}

fn direction_bucket(doa_deg: f32) -> i32 {
    let mut angle = doa_deg;
    while angle < 0.0 {
        angle += 360.0;
    }
    while angle >= 360.0 {
        angle -= 360.0;
    }
    ((angle / 45.0).round() as i32) % 8
}

fn draw_arrow(canvas: &mut [[u8; 16]; 16], bucket: i32) {
    let cx = 7.5f32;
    let cy = 7.5f32;
    let dir = match bucket {
        0 => (1.0f32, 0.0f32),
        1 => (0.707f32, -0.707f32),
        2 => (0.0f32, -1.0f32),
        3 => (-0.707f32, -0.707f32),
        4 => (-1.0f32, 0.0f32),
        5 => (-0.707f32, 0.707f32),
        6 => (0.0f32, 1.0f32),
        _ => (0.707f32, 0.707f32),
    };

    // Shaft
    for step in 0..6 {
        let x = (cx + dir.0 * step as f32).round() as i32;
        let y = (cy + dir.1 * step as f32).round() as i32;
        set_px(canvas, x, y);
    }
    // Arrow head
    let tip_x = (cx + dir.0 * 6.5).round() as i32;
    let tip_y = (cy + dir.1 * 6.5).round() as i32;
    set_px(canvas, tip_x, tip_y);
    let left = (-dir.1, dir.0);
    let right = (dir.1, -dir.0);
    set_px(
        canvas,
        (tip_x as f32 - dir.0 * 1.5 + left.0 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + left.1 * 1.5).round() as i32,
    );
    set_px(
        canvas,
        (tip_x as f32 - dir.0 * 1.5 + right.0 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + right.1 * 1.5).round() as i32,
    );
    // Center marker
    set_px(canvas, cx.round() as i32, cy.round() as i32);
}

fn set_px(canvas: &mut [[u8; 16]; 16], x: i32, y: i32) {
    if (0..16).contains(&x) && (0..16).contains(&y) {
        canvas[y as usize][x as usize] = 1;
    }
}

fn split_2x2_modules(canvas: &[[u8; 16]; 16]) -> [[u8; 8]; 4] {
    let mut out = [[0u8; 8]; 4];
    for (module_idx, module) in out.iter_mut().enumerate() {
        let module_x = if module_idx % 2 == 0 { 0 } else { 8 };
        let module_y = if module_idx < 2 { 0 } else { 8 };
        for (row, slot) in module.iter_mut().enumerate() {
            let mut row_bits = 0u8;
            for col in 0..8 {
                let x = module_x + col;
                let y = module_y + row;
                if canvas[y][x] != 0 {
                    row_bits |= 1 << (7 - col);
                }
            }
            *slot = row_bits;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        draw_arrow, render_frame_payload, split_2x2_modules, Max7219Config, Max7219Scaffold,
    };

    #[test]
    fn arrow_generates_non_empty_frame() {
        let mut canvas = [[0u8; 16]; 16];
        draw_arrow(&mut canvas, 0);
        let modules = split_2x2_modules(&canvas);
        let count = modules
            .iter()
            .flat_map(|m| m.iter())
            .filter(|&&row| row != 0)
            .count();
        assert!(count > 0);
    }

    #[test]
    fn payload_contains_expected_markers() {
        let modules = [[0u8; 8]; 4];
        let payload = render_frame_payload(3, &modules);
        assert!(payload.contains("bucket=3"));
        assert!(payload.contains("module_order=TL,TR,BL,BR"));
        assert!(payload.contains("M0:"));
    }

    #[test]
    fn health_file_is_written() {
        let tmp = std::env::temp_dir();
        let frame_path = tmp.join(format!(
            "yamnet_max7219_frame_{}_{}.txt",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        let health_path = tmp.join(format!(
            "yamnet_max7219_health_{}_{}.txt",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));

        let mut scaffold = Max7219Scaffold::new(Max7219Config {
            frame_path: Some(frame_path.display().to_string()),
            bridge_path: None,
            health_path: Some(health_path.display().to_string()),
        })
        .expect("scaffold should build");

        scaffold
            .update_direction(Some(90.0))
            .expect("update should succeed");

        let health = std::fs::read_to_string(&health_path).expect("health file should exist");
        assert!(health.contains("status=healthy"));

        let _ = std::fs::remove_file(frame_path);
        let _ = std::fs::remove_file(health_path);
    }
}
