use std::fs;
use std::io::Result;
use std::path::PathBuf;

pub struct Max7219Scaffold {
    frame_path: Option<PathBuf>,
    last_bucket: Option<i32>,
}

impl Max7219Scaffold {
    pub fn new(frame_path: Option<String>) -> Self {
        if let Some(path_str) = &frame_path {
            if let Some(parent) = std::path::Path::new(path_str).parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        eprintln!(
                            "⚠ Warning: MAX7219 frame file directory cannot be created: {}",
                            e
                        );
                    }
                }
            }
        }
        Self {
            frame_path: frame_path.map(PathBuf::from),
            last_bucket: None,
        }
    }

    pub fn enabled(&self) -> bool {
        self.frame_path.is_some()
    }

    pub fn update_direction(&mut self, doa_deg: Option<f32>) -> Result<()> {
        let Some(path) = self.frame_path.as_ref() else {
            return Ok(());
        };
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

        let mut out = String::new();
        out.push_str(&format!("bucket={}\n", bucket));
        out.push_str("module_order=TL,TR,BL,BR\n");
        for (idx, module) in modules.iter().enumerate() {
            out.push_str(&format!("M{}:", idx));
            for row in module {
                out.push_str(&format!(" {:02X}", row));
            }
            out.push('\n');
        }
        fs::write(path, out)?;
        Ok(())
    }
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
    for module_idx in 0..4 {
        let module_x = if module_idx % 2 == 0 { 0 } else { 8 };
        let module_y = if module_idx < 2 { 0 } else { 8 };
        for row in 0..8 {
            let mut row_bits = 0u8;
            for col in 0..8 {
                let x = module_x + col;
                let y = module_y + row;
                if canvas[y][x] != 0 {
                    row_bits |= 1 << (7 - col);
                }
            }
            out[module_idx][row] = row_bits;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{draw_arrow, split_2x2_modules};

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
}
