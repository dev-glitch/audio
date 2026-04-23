use crate::runtime_log_tools::{
    angle_to_arrow, format_sources, merge_runtime_rows, normalize_360, read_recent_csv_rows,
    read_recent_jsonl_rows, rows_by_ts_csv, ts_to_int, CsvRow, MergedRuntimeRow,
};
use std::path::Path;
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct LiveViewOptions<'a> {
    pub recognition_csv: &'a Path,
    pub doa_csv: &'a Path,
    pub multi_source_jsonl: &'a Path,
    pub speech_only: bool,
    pub from_beginning: bool,
    pub poll_sec: f64,
    pub window_rows: usize,
    pub deg_360: bool,
    pub show_deg: bool,
}

pub fn run_live_view(options: &LiveViewOptions<'_>) -> anyhow::Result<()> {
    let window_rows = options.window_rows.max(50);
    let poll_sec = options.poll_sec.max(0.02);
    let mut last_seen_ts = -1;

    if options.show_deg {
        println!(
            "ts | label | score | dir | angle_deg(fast) | angle_deg(confirmed) | raw_deg | sources | conf | rec_status/reason | doa_status/reason"
        );
    } else {
        println!(
            "ts | label | score | dir | sources | conf | rec_status/reason | doa_status/reason"
        );
    }

    if !options.from_beginning {
        let rec_rows = read_recent_csv_rows(options.recognition_csv, window_rows)?;
        let doa_rows = read_recent_csv_rows(options.doa_csv, window_rows)?;
        last_seen_ts = anchor_last_seen_ts(&rec_rows, &doa_rows);
    }

    loop {
        let rec_rows = read_recent_csv_rows(options.recognition_csv, window_rows)?;
        let doa_rows = read_recent_csv_rows(options.doa_csv, window_rows)?;
        if rec_rows.is_empty() || doa_rows.is_empty() {
            thread::sleep(Duration::from_secs_f64(poll_sec));
            continue;
        }

        let merged = merge_runtime_rows(
            &rec_rows,
            &doa_rows,
            &read_recent_jsonl_rows(options.multi_source_jsonl, window_rows)?,
        );
        if merged.is_empty() {
            thread::sleep(Duration::from_secs_f64(poll_sec));
            continue;
        }

        for frame in &merged {
            let ts_int = ts_to_int(Some(frame.timestamp_ms.as_str()));
            if ts_int <= last_seen_ts {
                continue;
            }

            if let Some(line) = render_frame(frame, options) {
                println!("{line}");
            }
            last_seen_ts = ts_int;
        }

        thread::sleep(Duration::from_secs_f64(poll_sec));
    }
}

pub fn render_frame(frame: &MergedRuntimeRow, options: &LiveViewOptions<'_>) -> Option<String> {
    let rec = &frame.recognition;
    let doa = &frame.doa;

    let label = rec
        .get("top1_label")
        .map(String::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("(none)");
    if options.speech_only && label != "Speech" {
        return None;
    }

    let score = rec.get("top1_score").map(String::as_str).unwrap_or("-");
    let rec_status = rec.get("status").map(String::as_str).unwrap_or("-");
    let rec_reason = rec.get("reason").map(String::as_str).unwrap_or("-");
    let raw = doa
        .get("raw_doa_deg")
        .map(String::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("-");
    let provisional = doa
        .get("provisional_doa_deg")
        .map(String::as_str)
        .filter(|value| !value.is_empty());
    let smooth = doa
        .get("smoothed_doa_deg")
        .map(String::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or("");
    let conf = doa.get("confidence").map(String::as_str).unwrap_or("-");
    let doa_status = doa.get("status").map(String::as_str).unwrap_or("-");
    let doa_reason = doa.get("reason").map(String::as_str).unwrap_or("-");
    let sources = format_sources(frame.multi_source.as_ref());
    let doa_status_display = if provisional.is_some() {
        format!("pending->{doa_status}")
    } else {
        doa_status.to_string()
    };

    let mut fast_angle = if let Some(provisional) = provisional {
        provisional.to_string()
    } else if smooth.is_empty() {
        raw.to_string()
    } else {
        smooth.to_string()
    };
    let mut confirmed_angle = if smooth.is_empty() {
        "-".to_string()
    } else {
        smooth.to_string()
    };
    let arrow = if fast_angle == "-" {
        "?".to_string()
    } else {
        fast_angle
            .parse::<f64>()
            .ok()
            .map(|angle| angle_to_arrow(angle).to_string())
            .unwrap_or_else(|| "?".to_string())
    };

    if options.show_deg && options.deg_360 {
        if fast_angle != "-" {
            if let Ok(angle) = fast_angle.parse::<f64>() {
                fast_angle = format!("{:.6}", normalize_360(angle));
            }
        }
        if confirmed_angle != "-" {
            if let Ok(angle) = confirmed_angle.parse::<f64>() {
                confirmed_angle = format!("{:.6}", normalize_360(angle));
            }
        }
    }

    Some(if options.show_deg {
        format!(
            "{} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {}/{}",
            frame.timestamp_ms,
            label,
            score,
            arrow,
            fast_angle,
            confirmed_angle,
            raw,
            sources,
            conf,
            rec_status,
            rec_reason,
            doa_status_display,
            doa_reason
        )
    } else {
        format!(
            "{} | {} | {} | {} | {} | {} | {}/{} | {}/{}",
            frame.timestamp_ms,
            label,
            score,
            arrow,
            sources,
            conf,
            rec_status,
            rec_reason,
            doa_status_display,
            doa_reason
        )
    })
}

pub fn anchor_last_seen_ts(rec_rows: &[CsvRow], doa_rows: &[CsvRow]) -> i64 {
    if rec_rows.is_empty() || doa_rows.is_empty() {
        return -1;
    }

    let rec_by_ts = rows_by_ts_csv(rec_rows);
    let doa_by_ts = rows_by_ts_csv(doa_rows);
    let common = rec_by_ts
        .keys()
        .filter(|ts| doa_by_ts.contains_key(*ts))
        .cloned()
        .collect::<Vec<_>>();

    if !common.is_empty() {
        let parsed = common
            .iter()
            .filter_map(|ts| {
                let value = ts_to_int(Some(ts.as_str()));
                (value >= 0).then_some(value)
            })
            .collect::<Vec<_>>();
        if let Some(max_ts) = parsed.into_iter().max() {
            return max_ts;
        }
        return max_ts(rec_rows).min(max_ts(doa_rows));
    }

    max_ts(rec_rows).min(max_ts(doa_rows))
}

fn max_ts(rows: &[CsvRow]) -> i64 {
    rows.iter()
        .filter_map(|row| row.get("timestamp_ms"))
        .map(|value| ts_to_int(Some(value.as_str())))
        .max()
        .unwrap_or(-1)
}
