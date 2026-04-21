use anyhow::Context;
use csv::StringRecord;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub type CsvRow = BTreeMap<String, String>;
pub type JsonRow = Map<String, Value>;

#[derive(Clone, Debug, PartialEq)]
pub struct MergedRuntimeRow {
    pub timestamp_ms: String,
    pub recognition: CsvRow,
    pub doa: CsvRow,
    pub multi_source: Option<JsonRow>,
}

pub fn read_csv_rows(path: &Path) -> anyhow::Result<Vec<CsvRow>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err).with_context(|| format!("open CSV {}", path.display())),
    };

    let mut reader = csv::ReaderBuilder::new().flexible(true).from_reader(file);
    let headers = reader
        .headers()
        .with_context(|| format!("read CSV headers from {}", path.display()))?
        .clone();

    let mut rows = Vec::new();
    for record in reader.records() {
        let record = record.with_context(|| format!("read CSV record from {}", path.display()))?;
        let row = row_from_record(&headers, &record);
        if row
            .get("timestamp_ms")
            .map(|value| !value.trim().is_empty())
            .unwrap_or(false)
        {
            rows.push(row);
        }
    }
    Ok(rows)
}

pub fn read_recent_csv_rows(path: &Path, max_rows: usize) -> anyhow::Result<Vec<CsvRow>> {
    let mut rows = read_csv_rows(path)?;
    if rows.len() > max_rows {
        let keep_from = rows.len() - max_rows;
        rows.drain(0..keep_from);
    }
    Ok(rows)
}

pub fn read_jsonl_rows(path: &Path) -> anyhow::Result<Vec<JsonRow>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err).with_context(|| format!("open JSONL {}", path.display())),
    };

    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line.with_context(|| format!("read JSONL line from {}", path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Value::Object(map) = value {
            if !json_value_missing(map.get("timestamp_ms")) {
                rows.push(map);
            }
        }
    }
    Ok(rows)
}

pub fn read_recent_jsonl_rows(path: &Path, max_rows: usize) -> anyhow::Result<Vec<JsonRow>> {
    let mut rows = read_jsonl_rows(path)?;
    if rows.len() > max_rows {
        let keep_from = rows.len() - max_rows;
        rows.drain(0..keep_from);
    }
    Ok(rows)
}

pub fn rows_by_ts_csv(rows: &[CsvRow]) -> BTreeMap<String, CsvRow> {
    let mut out = BTreeMap::new();
    for row in rows {
        if let Some(ts) = row.get("timestamp_ms").filter(|value| !value.is_empty()) {
            out.insert(ts.clone(), row.clone());
        }
    }
    out
}

pub fn rows_by_ts_json(rows: &[JsonRow]) -> BTreeMap<String, JsonRow> {
    let mut out = BTreeMap::new();
    for row in rows {
        if let Some(ts) = row
            .get("timestamp_ms")
            .and_then(value_to_string)
            .filter(|value| !value.is_empty())
        {
            out.insert(ts, row.clone());
        }
    }
    out
}

pub fn ts_to_int(value: Option<&str>) -> i64 {
    value.and_then(|raw| raw.parse::<i64>().ok()).unwrap_or(-1)
}

pub fn normalize_360(value: f64) -> f64 {
    value.rem_euclid(360.0)
}

pub fn angle_to_arrow(angle_deg: f64) -> &'static str {
    const ARROWS: [&str; 8] = ["↓", "↗", "→", "↘", "↑", "↙", "←", "↖"];
    let idx = (((normalize_360(angle_deg) + 22.5) % 360.0) / 45.0).floor() as usize;
    ARROWS[idx % ARROWS.len()]
}

pub fn candidate_texts(entry: Option<&JsonRow>) -> Vec<String> {
    let Some(entry) = entry else {
        return Vec::new();
    };

    let mut candidates: Vec<&JsonRow> = Vec::new();
    if let Some(Value::Object(primary)) = entry.get("primary") {
        candidates.push(primary);
    }

    if let Some(Value::Array(raw_candidates)) = entry.get("candidates") {
        for candidate in raw_candidates {
            if let Value::Object(candidate) = candidate {
                candidates.push(candidate);
            }
        }
    }

    if candidates.is_empty() {
        if let Some(Value::Array(raw_sources)) = entry.get("sources") {
            for source in raw_sources {
                if let Value::Object(source) = source {
                    candidates.push(source);
                }
            }
        }
    }

    let mut indexed = candidates.into_iter().enumerate().collect::<Vec<_>>();
    indexed.sort_by_key(|(order, candidate)| candidate_sort_key(candidate, *order));

    let mut rendered = Vec::new();
    let mut seen = HashSet::new();
    for (_, candidate) in indexed {
        let Some(text) = format_candidate(candidate) else {
            continue;
        };
        if seen.insert(text.clone()) {
            rendered.push(text);
        }
    }
    rendered
}

pub fn format_sources(entry: Option<&JsonRow>) -> String {
    let texts = candidate_texts(entry);
    if texts.is_empty() {
        "-".to_string()
    } else {
        texts.join(" | ")
    }
}

pub fn merge_runtime_rows(
    recognition_rows: &[CsvRow],
    doa_rows: &[CsvRow],
    multi_rows: &[JsonRow],
) -> Vec<MergedRuntimeRow> {
    let rec_by_ts = rows_by_ts_csv(recognition_rows);
    let doa_by_ts = rows_by_ts_csv(doa_rows);
    let multi_by_ts = rows_by_ts_json(multi_rows);

    let mut common = rec_by_ts
        .keys()
        .filter(|ts| doa_by_ts.contains_key(*ts))
        .cloned()
        .collect::<Vec<_>>();
    common.sort_by_key(|ts| ts_to_int(Some(ts.as_str())));

    common
        .into_iter()
        .map(|ts| MergedRuntimeRow {
            timestamp_ms: ts.clone(),
            recognition: rec_by_ts
                .get(&ts)
                .cloned()
                .expect("recognition row exists for merged timestamp"),
            doa: doa_by_ts
                .get(&ts)
                .cloned()
                .expect("doa row exists for merged timestamp"),
            multi_source: multi_by_ts.get(&ts).cloned(),
        })
        .collect()
}

pub fn json_string<'a>(map: &'a JsonRow, key: &str) -> Option<&'a str> {
    map.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}

pub fn json_f64(map: &JsonRow, key: &str) -> Option<f64> {
    match map.get(key) {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::String(text)) => text.parse::<f64>().ok(),
        _ => None,
    }
}

fn row_from_record(headers: &StringRecord, record: &StringRecord) -> CsvRow {
    let mut row = CsvRow::new();
    for (header, value) in headers.iter().zip(record.iter()) {
        row.insert(header.to_string(), value.to_string());
    }
    row
}

fn value_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

fn json_value_missing(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.trim().is_empty(),
        _ => false,
    }
}

fn candidate_sort_key(candidate: &JsonRow, order: usize) -> (i64, usize) {
    let rank = candidate
        .get("rank")
        .and_then(|value| match value {
            Value::Number(number) => number.as_i64(),
            Value::String(text) => text.parse::<i64>().ok(),
            _ => None,
        })
        .unwrap_or(999);
    (rank, order)
}

fn format_candidate(candidate: &JsonRow) -> Option<String> {
    let label = json_string(candidate, "label")
        .or_else(|| json_string(candidate, "name"))
        .or_else(|| json_string(candidate, "source_type"))?;

    let arrow = json_string(candidate, "arrow")
        .map(str::to_owned)
        .or_else(|| json_f64(candidate, "angle_deg").map(|angle| angle_to_arrow(angle).to_string()))
        .unwrap_or_else(|| "?".to_string());

    Some(format!("{arrow} {label}"))
}
