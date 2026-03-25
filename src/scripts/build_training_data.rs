//! Build slim training CSVs for Transformer training on Vast GPU instances.
//!
//! Produces 153-column gzipped CSVs matching csv_header_raw() exactly, plus labels:
//!   timestamp_ms,exchange,symbol (3) + 71 target ALL_RAW_FEATURES + 71 btc_ ALL_RAW_FEATURES
//!   + 7 labels + label_regime = 153 columns total.
//!
//! Two-pass per file (same pattern as build_training_data.rs):
//!   Pass 1: read timestamps + mid_price → compute 7 label columns
//!   Pass 2: re-read CSV, select only ALL_RAW_FEATURES columns, append BTC + labels, write to output dir
//!
//! Output: {output_dir}/{session_dir}/research_{symbol}.csv.gz
//!
//! Cross-boundary constant: ALL_RAW_FEATURES must match the 71 raw feature columns
//! in csv_header_raw() from src/indication/perps_features.rs exactly (71 entries).
//!
//! Usage:
//!     cargo build --bin vast_training_data --release
//!     ./target/release/vast_training_data --sessions S7,S8 --output-dir logs/slim
//!
//! Author: Mason Nguyen
//! Date: 2026-03-24

use clap::Parser;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

// =============================================================================
// Cross-boundary constants
// =============================================================================

/// 71 raw features per symbol. BTC gets the same 71 (prefixed btc_) = 142 total.
/// Order matches csv_header_raw() in src/indication/perps_features.rs exactly.
/// Cross-boundary constant: must match the 71-feature raw column layout.
const ALL_RAW_FEATURES: &[&str] = &[
    // Price (6)
    "mid_price", "best_bid", "best_ask",
    "spread_bps", "spread_absolute", "mid_return_bps",
    // Orderbook qty (16)
    "bid_qty_1", "ask_qty_1",
    "bid_qty_level_2", "ask_qty_level_2",
    "bid_qty_3", "ask_qty_3",
    "bid_qty_5", "ask_qty_5",
    "bid_qty_10", "ask_qty_10",
    "bid_qty_20", "ask_qty_20",
    "bid_qty_50", "ask_qty_50",
    "bid_qty_100", "ask_qty_100",
    // Orderbook dollar (10)
    "bid_dollar_1", "ask_dollar_1",
    "bid_dollar_5", "ask_dollar_5",
    "bid_dollar_10", "ask_dollar_10",
    "bid_dollar_20", "ask_dollar_20",
    "bid_dollar_50", "ask_dollar_50",
    // Trade flow (11)
    "buy_volume", "sell_volume", "total_volume",
    "buy_count", "sell_count",
    "large_buy_count", "large_sell_count",
    "flow_imbalance", "trade_imbalance", "large_trade_imbalance", "avg_trade_size",
    // Cross-venue (9)
    "funding_rate", "predicted_funding_rate", "mark_price", "index_price", "oi_contracts",
    "liq_long_notional", "liq_short_notional", "liq_count", "liq_net_notional",
    // Positioning (9)
    "ls_ratio", "long_account", "short_account",
    "taker_buy_sell_ratio", "taker_buy_vol", "taker_sell_vol",
    "top_ls_ratio", "top_long_account", "top_short_account",
    // 24h ticker (10)
    "ticker_volume_24h", "ticker_base_volume_24h", "ticker_trade_count_24h", "ticker_price_change_pct_24h",
    "ticker_high_24h", "ticker_low_24h", "ticker_open_24h",
    "ticker_last_price", "ticker_last_qty", "ticker_weighted_avg_price",
];

/// 5-minute forward window in milliseconds.
const WINDOW_5M: i64 = 300_000;

/// Regime UP threshold in bps.
const REGIME_UP_BPS: f64 = 20.0;

/// Regime DOWN threshold in bps.
const REGIME_DOWN_BPS: f64 = -20.0;

// =============================================================================
// CLI
// =============================================================================

#[derive(Parser)]
#[command(name = "vast_training_data")]
#[command(about = "Build slim training CSVs (140 features + labels) for Vast GPU Transformer training")]
struct Args {
    /// Directory containing session folders with research_*.csv.gz files
    #[arg(long, default_value = "logs")]
    logs_dir: PathBuf,

    /// Directory to write slim output CSVs. If omitted, writes in-place (atomic rename).
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// Path to sessions config JSON (session → directory mapping)
    #[arg(long, default_value = "config/sessions.json")]
    sessions_config: PathBuf,

    /// Comma-separated session names (e.g., S9,S10). Default: all sessions
    #[arg(long)]
    sessions: Option<String>,

    /// Comma-separated symbols (e.g., BTC,ETH). Default: auto-discovered from first session dir
    #[arg(long)]
    symbols: Option<String>,
}

// =============================================================================
// Per-file statistics
// =============================================================================

struct FileStats {
    session: String,
    total_rows: u64,
    nan_5m: u64,
    regime_up: u64,
    regime_down: u64,
    regime_flat: u64,
    output_size_mb: f64,
    elapsed_secs: f64,
}

// =============================================================================
// Session / symbol discovery
// =============================================================================

/// Load session mapping from config/sessions.json.
/// Returns Vec<(session_name, dir_name)> sorted by session number.
fn load_sessions_config(config_path: &std::path::Path) -> Vec<(String, String)> {
    let data = fs::read_to_string(config_path)
        .unwrap_or_else(|e| panic!("Cannot read sessions config {}: {}", config_path.display(), e));
    let map: HashMap<String, String> = serde_json::from_str(&data)
        .unwrap_or_else(|e| panic!("Cannot parse sessions config JSON: {}", e));
    let mut sessions: Vec<(String, String)> = map.into_iter().collect();
    sessions.sort_by_key(|(name, _)| {
        name.trim_start_matches('S').parse::<u32>().unwrap_or(0)
    });
    sessions
}

/// Discover symbols from research CSV files in the given session directory.
/// Looks for files named research_<SYMBOL>.csv.gz and returns sorted symbol list.
fn discover_symbols(session_dir: &std::path::Path) -> Vec<String> {
    let mut symbols = Vec::new();
    if let Ok(entries) = fs::read_dir(session_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("research_") && name.ends_with(".csv.gz") {
                let sym = name
                    .trim_start_matches("research_")
                    .trim_end_matches(".csv.gz")
                    .to_string();
                if !sym.is_empty() {
                    symbols.push(sym);
                }
            }
        }
    }
    symbols.sort();
    symbols
}

// =============================================================================
// Core algorithms — O(n) forward label computation (copied from build_training_data.rs)
// =============================================================================

/// Compute forward return in bps using O(n) trailing pointer.
///
/// For each i, find smallest j where timestamps[j] >= timestamps[i] + window_ms.
/// Returns (prices[j] - prices[i]) / prices[i] * 10000.
/// Rows where no future j exists get NaN.
fn compute_forward_returns(timestamps: &[i64], prices: &[f64], window_ms: i64) -> Vec<f64> {
    let n = timestamps.len();
    let mut result = vec![f64::NAN; n];
    let mut j = 0usize;

    for i in 0..n {
        let target = timestamps[i] + window_ms;
        while j < n && timestamps[j] < target {
            j += 1;
        }
        if j < n {
            result[i] = (prices[j] - prices[i]) / prices[i] * 10000.0;
        }
    }

    result
}

/// Compute max price gain in forward window using O(n) sliding window max.
///
/// For each i, find max(prices[k] for k in (i, j]) where
/// timestamps[k] < timestamps[i] + window_ms. Returns gain in bps.
fn compute_max_forward_gain(timestamps: &[i64], prices: &[f64], window_ms: i64) -> Vec<f64> {
    let n = timestamps.len();
    let mut result = vec![f64::NAN; n];
    if n == 0 {
        return result;
    }
    let last_ts = timestamps[n - 1];
    let mut max_deque: VecDeque<usize> = VecDeque::new();
    let mut right = 0usize;

    for i in 0..n {
        let window_end = timestamps[i] + window_ms;

        if last_ts < window_end {
            continue;
        }

        while right < n && timestamps[right] < window_end {
            while let Some(&back) = max_deque.back() {
                if prices[back] <= prices[right] {
                    max_deque.pop_back();
                } else {
                    break;
                }
            }
            max_deque.push_back(right);
            right += 1;
        }

        while let Some(&front) = max_deque.front() {
            if front <= i {
                max_deque.pop_front();
            } else {
                break;
            }
        }

        if let Some(&front) = max_deque.front() {
            result[i] = ((prices[front] - prices[i]) / prices[i] * 10000.0).max(0.0);
        }
    }

    result
}

/// Compute max forward drawdown in bps using O(n) sliding window min.
///
/// For each i, find min(prices[k] for k in (i, j]) where
/// timestamps[k] < timestamps[i] + window_ms. Returns drawdown as
/// positive bps: (prices[i] - min_price) / prices[i] * 10000.
fn compute_max_forward_drawdown(timestamps: &[i64], prices: &[f64], window_ms: i64) -> Vec<f64> {
    let n = timestamps.len();
    let mut result = vec![f64::NAN; n];
    if n == 0 {
        return result;
    }
    let last_ts = timestamps[n - 1];
    let mut min_deque: VecDeque<usize> = VecDeque::new();
    let mut right = 0usize;

    for i in 0..n {
        let window_end = timestamps[i] + window_ms;

        if last_ts < window_end {
            continue;
        }

        while right < n && timestamps[right] < window_end {
            while let Some(&back) = min_deque.back() {
                if prices[back] >= prices[right] {
                    min_deque.pop_back();
                } else {
                    break;
                }
            }
            min_deque.push_back(right);
            right += 1;
        }

        while let Some(&front) = min_deque.front() {
            if front <= i {
                min_deque.pop_front();
            } else {
                break;
            }
        }

        if let Some(&front) = min_deque.front() {
            result[i] = ((prices[i] - prices[front]) / prices[i] * 10000.0).max(0.0);
        }
    }

    result
}

/// Compute seconds until the max forward price within the window.
///
/// For each tick i, scans forward within window_ms to find the index k where
/// prices[k] is the maximum. Returns (timestamps[k] - timestamps[i]) / 1000.0.
/// Rows where no full forward window exists get NaN.
///
/// Time: O(n*k) where k is average window size in ticks.
fn compute_time_to_peak_5m(timestamps: &[i64], prices: &[f64], window_ms: i64) -> Vec<f64> {
    let n = timestamps.len();
    let mut result = vec![f64::NAN; n];
    if n == 0 {
        return result;
    }
    let last_ts = timestamps[n - 1];

    for i in 0..n {
        let window_end = timestamps[i] + window_ms;
        if last_ts < window_end {
            continue;
        }

        let mut max_price = f64::NEG_INFINITY;
        let mut peak_idx = i;
        let mut j = i + 1;
        while j < n && timestamps[j] < window_end {
            if prices[j] > max_price {
                max_price = prices[j];
                peak_idx = j;
            }
            j += 1;
        }
        if peak_idx > i {
            result[i] = (timestamps[peak_idx] - timestamps[i]) as f64 / 1000.0;
        } else {
            result[i] = 0.0;
        }
    }

    result
}

/// Compute seconds until the MIN forward price within the window.
///
/// Mirror of compute_time_to_peak_5m but finds the minimum price index.
/// For each tick i, scans forward within window_ms to find the index k where
/// prices[k] is the minimum. Returns (timestamps[k] - timestamps[i]) / 1000.0.
/// Rows where no full forward window exists get NaN.
///
/// Time: O(n*k) where k is average window size in ticks.
fn compute_time_to_trough_5m(timestamps: &[i64], prices: &[f64], window_ms: i64) -> Vec<f64> {
    let n = timestamps.len();
    let mut result = vec![f64::NAN; n];
    if n == 0 {
        return result;
    }
    let last_ts = timestamps[n - 1];

    for i in 0..n {
        let window_end = timestamps[i] + window_ms;
        if last_ts < window_end {
            continue;
        }

        let mut min_price = f64::INFINITY;
        let mut trough_idx = i;
        let mut j = i + 1;
        while j < n && timestamps[j] < window_end {
            if prices[j] < min_price {
                min_price = prices[j];
                trough_idx = j;
            }
            j += 1;
        }
        if trough_idx > i {
            result[i] = (timestamps[trough_idx] - timestamps[i]) as f64 / 1000.0;
        } else {
            result[i] = 0.0;
        }
    }

    result
}

// =============================================================================
// BTC data loading — forward-fill by timestamp
// =============================================================================

/// BTC data for one session: sorted timestamps + feature matrix.
///
/// rows[i] is a Vec of length ALL_RAW_FEATURES.len() with the feature values
/// for tick i. Missing columns in the source CSV are filled with 0.0.
struct BtcSessionData {
    timestamps: Vec<i64>,
    rows: Vec<Vec<f64>>,
}

/// Load BTC's research CSV for a session into memory.
///
/// Discovers which of ALL_RAW_FEATURES exist in the CSV header. Missing
/// features get 0.0. Sorts result by timestamp.
///
/// Returns None if the BTC file is not found for this session.
fn load_btc_session_data(session_dir: &std::path::Path) -> Option<BtcSessionData> {
    let candidates = [
        session_dir.join("research_BTC.csv.gz"),
        session_dir.join("research_BTC_USDT.csv.gz"),
        session_dir.join("research_BTCUSDT.csv.gz"),
        session_dir.join("research_BTC.csv"),
        session_dir.join("research_BTC_USDT.csv"),
        session_dir.join("research_BTCUSDT.csv"),
    ];
    let btc_path = candidates.iter().find(|p| p.exists())?;

    let is_gz = btc_path.extension().map_or(false, |e| e == "gz");
    let reader: Box<dyn BufRead> = if is_gz {
        let file = std::fs::File::open(btc_path).ok()?;
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)))
    } else {
        let file = std::fs::File::open(btc_path).ok()?;
        Box::new(BufReader::with_capacity(1 << 20, file))
    };
    let mut lines = reader.lines();

    let header_line = lines.next()?.ok()?;
    let header_fields: Vec<&str> = header_line.split(',').collect();

    let ts_idx = header_fields.iter().position(|&c| c == "timestamp_ms")?;

    // For each ALL_RAW_FEATURES entry, find its column index.
    // Try both the bare name and the r_-prefixed variant for legacy CSVs.
    let feature_indices: Vec<Option<usize>> = ALL_RAW_FEATURES.iter().map(|feat| {
        header_fields.iter().position(|&c| c == *feat)
            .or_else(|| {
                let r_name = format!("r_{}", feat);
                header_fields.iter().position(|&c| c == r_name.as_str())
            })
    }).collect();

    let n_features = ALL_RAW_FEATURES.len();
    let mut timestamps: Vec<i64> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();

    for line_result in lines {
        let line = line_result.ok()?;
        let fields: Vec<&str> = line.split(',').collect();

        let ts: i64 = match fields.get(ts_idx).and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };

        let mut row = Vec::with_capacity(n_features);
        for idx_opt in &feature_indices {
            let val = match idx_opt {
                Some(col_idx) => {
                    let s = fields.get(*col_idx).copied().unwrap_or("");
                    if s.is_empty() { 0.0 } else { s.parse::<f64>().unwrap_or(0.0) }
                }
                None => 0.0,
            };
            row.push(val);
        }
        timestamps.push(ts);
        rows.push(row);
    }

    if timestamps.is_empty() {
        return None;
    }

    // Sort by timestamp to guarantee binary search correctness
    let mut pairs: Vec<(i64, Vec<f64>)> = timestamps.into_iter().zip(rows.into_iter()).collect();
    pairs.sort_unstable_by_key(|(ts, _)| *ts);
    let (timestamps, rows) = pairs.into_iter().unzip();

    Some(BtcSessionData { timestamps, rows })
}

/// Look up BTC features for a given target timestamp using forward-fill.
///
/// Returns a reference to the most recent BTC tick at or before target_ts.
/// Returns None if target_ts is before all BTC ticks in the session.
fn lookup_btc_features<'a>(btc: &'a BtcSessionData, target_ts: i64) -> Option<&'a Vec<f64>> {
    let pos = btc.timestamps.partition_point(|&ts| ts <= target_ts);
    if pos == 0 {
        None
    } else {
        Some(&btc.rows[pos - 1])
    }
}

// =============================================================================
// Output helpers
// =============================================================================

/// Write comma + f64 value (empty field if NaN or infinite).
#[inline]
fn write_f64(w: &mut impl Write, v: f64) {
    if v.is_nan() || v.is_infinite() {
        write!(w, ",").unwrap();
    } else {
        write!(w, ",{:.6}", v).unwrap();
    }
}

/// Parse a CSV field to f64, treating empty strings as NaN.
#[inline]
fn parse_f64_or_nan(s: &str) -> f64 {
    if s.is_empty() {
        f64::NAN
    } else {
        s.parse().unwrap_or(f64::NAN)
    }
}

fn format_count(n: u64) -> String {
    let s = n.to_string();
    let mut result = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(ch);
    }
    result.chars().rev().collect()
}

// =============================================================================
// File processing — two-pass approach
// =============================================================================

fn process_file(
    csv_path: &PathBuf,
    output_dir: Option<&PathBuf>,
    session: &str,
    symbol: &str,
    btc_data: &Option<Arc<BtcSessionData>>,
) -> FileStats {
    let t0 = Instant::now();

    // ── Pass 1: Read timestamps + mid_price, compute all 7 label columns ──────
    let is_gz = csv_path.extension().map_or(false, |e| e == "gz");
    let reader1: Box<dyn BufRead> = if is_gz {
        let file = std::fs::File::open(csv_path).expect("Cannot open input CSV (pass 1)");
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)))
    } else {
        let file = std::fs::File::open(csv_path).expect("Cannot open input CSV (pass 1)");
        Box::new(BufReader::with_capacity(1 << 20, file))
    };
    let mut lines1 = reader1.lines();

    let header1 = lines1.next().expect("Empty CSV (pass 1)").expect("Read error (pass 1)");
    let header_fields1: Vec<&str> = header1.split(',').collect();

    let ts_idx_p1 = header_fields1.iter().position(|&c| c == "timestamp_ms")
        .expect("Missing timestamp_ms column");
    let price_idx_p1 = header_fields1.iter().position(|&c| c == "mid_price")
        .expect("Missing mid_price column");

    let mut timestamps: Vec<i64> = Vec::new();
    let mut prices: Vec<f64> = Vec::new();

    for line_result in lines1 {
        let line = line_result.expect("Read error (pass 1)");
        let fields: Vec<&str> = line.split(',').collect();

        let ts: i64 = fields[ts_idx_p1].parse().expect("Bad timestamp_ms");
        let price: f64 = fields[price_idx_p1].parse().expect("Bad mid_price");
        timestamps.push(ts);
        prices.push(price);
    }

    let n = timestamps.len();
    if n == 0 {
        return FileStats {
            session: session.to_string(),
            total_rows: 0,
            nan_5m: 0,
            regime_up: 0,
            regime_down: 0,
            regime_flat: 0,
            output_size_mb: 0.0,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
    }

    // Guard: timestamps must be monotonically non-decreasing for sliding-window algos
    debug_assert!(
        timestamps.windows(2).all(|w| w[0] <= w[1]),
        "Timestamps not sorted in {} — sliding-window algorithms will produce wrong results",
        csv_path.display()
    );

    // Compute all 7 label columns
    let fwd_5m = compute_forward_returns(&timestamps, &prices, WINDOW_5M);
    let max_gain_5m = compute_max_forward_gain(&timestamps, &prices, WINDOW_5M);
    let max_dd_5m = compute_max_forward_drawdown(&timestamps, &prices, WINDOW_5M);
    let time_to_peak_5m = compute_time_to_peak_5m(&timestamps, &prices, WINDOW_5M);
    let time_to_trough_5m = compute_time_to_trough_5m(&timestamps, &prices, WINDOW_5M);

    // reversal_risk_5m: max_dd / max(max_gain, 0.01)  — 0 = clean, 1+ = fully reversed
    let reversal_risk_5m: Vec<f64> = (0..n).map(|i| {
        if max_dd_5m[i].is_nan() || max_gain_5m[i].is_nan() {
            f64::NAN
        } else {
            max_dd_5m[i] / max_gain_5m[i].max(0.01)
        }
    }).collect();

    // short_reversal_risk_5m: max_gain / max(max_dd, 0.01)
    let short_reversal_risk_5m: Vec<f64> = (0..n).map(|i| {
        if max_gain_5m[i].is_nan() || max_dd_5m[i].is_nan() {
            f64::NAN
        } else {
            max_gain_5m[i] / max_dd_5m[i].max(0.01)
        }
    }).collect();

    drop(prices);

    // ── Pass 2: Re-read CSV, select ALL_RAW_FEATURES + BTC + labels, write output ─
    let reader2: Box<dyn BufRead> = if is_gz {
        let file = std::fs::File::open(csv_path).expect("Cannot open input CSV (pass 2)");
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)))
    } else {
        let file = std::fs::File::open(csv_path).expect("Cannot open input CSV (pass 2)");
        Box::new(BufReader::with_capacity(1 << 20, file))
    };
    let mut lines2 = reader2.lines();

    let header2 = lines2.next().expect("Empty CSV (pass 2)").expect("Read error (pass 2)");
    let header_fields2: Vec<&str> = header2.split(',').collect();

    // Find timestamp_ms column in pass-2 header
    let ts_idx_p2 = header_fields2.iter().position(|&c| c == "timestamp_ms")
        .expect("Missing timestamp_ms column (pass 2)");

    // For each ALL_RAW_FEATURES entry, find its column index in the header.
    // Try both the bare name and the r_-prefixed variant for legacy CSVs.
    // None means column is absent — will write empty field.
    let feature_indices: Vec<Option<usize>> = ALL_RAW_FEATURES.iter().map(|feat| {
        header_fields2.iter().position(|&c| c == *feat)
            .or_else(|| {
                let r_name = format!("r_{}", feat);
                header_fields2.iter().position(|&c| c == r_name.as_str())
            })
    }).collect();

    // Output path: in-place (temp + atomic rename) or to output_dir
    let (out_path, tmp_path) = match output_dir {
        Some(dir) => {
            let out_session_dir = dir.join(csv_path.parent().unwrap().file_name().unwrap());
            fs::create_dir_all(&out_session_dir)
                .unwrap_or_else(|e| panic!("Cannot create output dir {}: {}", out_session_dir.display(), e));
            let out = out_session_dir.join(format!("research_{}.csv.gz", symbol));
            (out.clone(), out)
        }
        None => {
            // In-place: write to .tmp.gz, then atomic rename over source
            let tmp = csv_path.with_extension("tmp.gz");
            (csv_path.clone(), tmp)
        }
    };
    let out_file = std::fs::File::create(&tmp_path)
        .unwrap_or_else(|e| panic!("Cannot create output file {}: {}", tmp_path.display(), e));
    let gz_writer = GzEncoder::new(out_file, Compression::fast());
    let mut writer = BufWriter::new(gz_writer);

    // Write header: timestamp_ms,exchange,symbol,{71 ALL_RAW_FEATURES},{71 btc_ALL_RAW_FEATURES},{7 labels},label_regime
    // Total: 3 metadata + 71 target + 71 btc + 7 labels + 1 label_regime = 153 columns
    write!(writer, "timestamp_ms,exchange,symbol").unwrap();
    for feat in ALL_RAW_FEATURES {
        write!(writer, ",{}", feat).unwrap();
    }
    for feat in ALL_RAW_FEATURES {
        write!(writer, ",btc_{}", feat).unwrap();
    }
    writeln!(
        writer,
        ",forward_5m_bps,\
         max_forward_gain_5m_bps,\
         max_forward_drawdown_5m_bps,\
         time_to_peak_5m_s,\
         time_to_trough_5m_s,\
         reversal_risk_5m,\
         short_reversal_risk_5m,\
         label_regime"
    ).unwrap();

    // Zero BTC row used as fallback when BTC data is unavailable
    let btc_zero_row: Vec<f64> = vec![0.0; ALL_RAW_FEATURES.len()];

    let mut nan_5m = 0u64;
    let mut regime_up = 0u64;
    let mut regime_down = 0u64;
    let mut regime_flat = 0u64;
    let mut rows_written = 0u64;

    for (i, line_result) in lines2.enumerate() {
        let line = line_result.expect("Read error (pass 2)");
        let fields: Vec<&str> = line.split(',').collect();

        // timestamp_ms, exchange, symbol
        let row_ts: i64 = fields.get(ts_idx_p2)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        write!(writer, "{},binance,{}", row_ts, symbol).unwrap();

        // 71 target ALL_RAW_FEATURES
        for idx_opt in &feature_indices {
            match idx_opt {
                Some(col_idx) => {
                    let s = fields.get(*col_idx).copied().unwrap_or("");
                    let v = parse_f64_or_nan(s);
                    write_f64(&mut writer, v);
                }
                None => {
                    write!(writer, ",").unwrap();
                }
            }
        }

        // 71 btc_ ALL_RAW_FEATURES (forward-fill from BTC session data)
        {
            let btc_row: &Vec<f64> = match btc_data {
                Some(arc) => lookup_btc_features(arc, row_ts).unwrap_or(&btc_zero_row),
                None => &btc_zero_row,
            };
            for val in btc_row.iter() {
                write_f64(&mut writer, *val);
            }
        }

        // 7 label columns
        write_f64(&mut writer, fwd_5m[i]);
        write_f64(&mut writer, max_gain_5m[i]);
        write_f64(&mut writer, max_dd_5m[i]);
        write_f64(&mut writer, time_to_peak_5m[i]);
        write_f64(&mut writer, time_to_trough_5m[i]);
        write_f64(&mut writer, reversal_risk_5m[i]);
        write_f64(&mut writer, short_reversal_risk_5m[i]);

        // label_regime from forward_5m_bps
        if fwd_5m[i].is_nan() {
            writeln!(writer, ",").unwrap();
        } else if fwd_5m[i] > REGIME_UP_BPS {
            regime_up += 1;
            writeln!(writer, ",UP").unwrap();
        } else if fwd_5m[i] < REGIME_DOWN_BPS {
            regime_down += 1;
            writeln!(writer, ",DOWN").unwrap();
        } else {
            regime_flat += 1;
            writeln!(writer, ",FLAT").unwrap();
        }

        if fwd_5m[i].is_nan() {
            nan_5m += 1;
        }
        rows_written += 1;
    }

    // Verify pass-1 and pass-2 processed the same number of rows
    assert_eq!(
        rows_written, n as u64,
        "Pass-1 ({} rows) and pass-2 ({} rows) row count mismatch for {}/{}",
        n, rows_written, session, symbol
    );
    drop(timestamps);

    writer.into_inner()
        .expect("BufWriter flush failed")
        .finish()
        .expect("Gzip finish failed");

    // Atomic rename for in-place mode (tmp → source)
    if tmp_path != out_path {
        fs::rename(&tmp_path, &out_path)
            .unwrap_or_else(|e| panic!("Cannot rename {} → {}: {}", tmp_path.display(), out_path.display(), e));
    }

    let output_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);

    FileStats {
        session: session.to_string(),
        total_rows: n as u64,
        nan_5m,
        regime_up,
        regime_down,
        regime_flat,
        output_size_mb: output_size as f64 / (1024.0 * 1024.0),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    }
}

// =============================================================================
// Validation summary
// =============================================================================

fn print_summary(all_stats: &[FileStats]) {
    if all_stats.is_empty() {
        println!("\nNo files processed.");
        return;
    }

    let total_rows: u64 = all_stats.iter().map(|s| s.total_rows).sum();
    let total_size: f64 = all_stats.iter().map(|s| s.output_size_mb).sum();
    let total_up: u64 = all_stats.iter().map(|s| s.regime_up).sum();
    let total_down: u64 = all_stats.iter().map(|s| s.regime_down).sum();
    let total_flat: u64 = all_stats.iter().map(|s| s.regime_flat).sum();
    let labeled = total_up + total_down + total_flat;
    let total_nan_5m: u64 = all_stats.iter().map(|s| s.nan_5m).sum();
    let labeled_rows = total_rows.saturating_sub(total_nan_5m);

    println!();
    println!("====================================================================================================");
    println!("SLIM TRAINING DATA — VALIDATION SUMMARY");
    println!("====================================================================================================");
    println!("  Files processed:    {}", all_stats.len());
    println!("  Total rows:         {:>12}", format_count(total_rows));
    println!("  Total output size:  {:>10.1} MB ({:.2} GB)", total_size, total_size / 1024.0);
    println!("  Features per row:   142 (71 target + 71 BTC) + 8 labels/regime + 3 metadata = 153 columns");
    println!();

    if labeled_rows > 0 {
        println!("  Labeled rows (fwd_5m not NaN): {:>12}  ({:.1}%)",
            format_count(labeled_rows), labeled_rows as f64 / total_rows as f64 * 100.0);
        println!();
    }

    if labeled > 0 {
        println!("  Regime label distribution (from forward_5m_bps):");
        println!("    UP   (> +20 bps): {:>12}  ({:.1}%)", format_count(total_up),   total_up   as f64 / labeled as f64 * 100.0);
        println!("    DOWN (< -20 bps): {:>12}  ({:.1}%)", format_count(total_down), total_down as f64 / labeled as f64 * 100.0);
        println!("    FLAT (else):      {:>12}  ({:.1}%)", format_count(total_flat), total_flat as f64 / labeled as f64 * 100.0);
        println!();
    }

    // Per-session breakdown
    let mut session_names: Vec<String> = all_stats.iter().map(|s| s.session.clone()).collect();
    session_names.sort_by_key(|s| s.trim_start_matches('S').parse::<u32>().unwrap_or(0));
    session_names.dedup();

    println!("  {:<8} {:>12} {:>10} {:>6} {:>6} {:>6} {:>7}",
        "Session", "Rows", "Size MB", "UP%", "DOWN%", "FLAT%", "Time");
    println!("  {}", "-".repeat(64));

    for session in &session_names {
        let ss: Vec<&FileStats> = all_stats.iter().filter(|s| &s.session == session).collect();
        let rows: u64 = ss.iter().map(|s| s.total_rows).sum();
        let size: f64 = ss.iter().map(|s| s.output_size_mb).sum();
        let up: u64 = ss.iter().map(|s| s.regime_up).sum();
        let down: u64 = ss.iter().map(|s| s.regime_down).sum();
        let flat: u64 = ss.iter().map(|s| s.regime_flat).sum();
        let elapsed: f64 = ss.iter().map(|s| s.elapsed_secs).sum();
        let total = up + down + flat;

        if total > 0 {
            println!("  {:<8} {:>12} {:>10.1} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}s",
                session, format_count(rows), size,
                up   as f64 / total as f64 * 100.0,
                down as f64 / total as f64 * 100.0,
                flat as f64 / total as f64 * 100.0,
                elapsed,
            );
        } else {
            println!("  {:<8} {:>12} {:>10.1}   N/A   N/A   N/A {:>5.1}s",
                session, format_count(rows), size, elapsed);
        }
    }

    println!();
    println!("====================================================================================================");
}

// =============================================================================
// Main
// =============================================================================

fn main() {
    // Use all available cores for max parallelism
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build_global()
        .ok();

    let args = Args::parse();

    // Validate ALL_RAW_FEATURES count at startup — must match csv_header_raw() exactly
    assert_eq!(ALL_RAW_FEATURES.len(), 71,
        "ALL_RAW_FEATURES must have exactly 71 entries (matches csv_header_raw in perps_features.rs), got {}",
        ALL_RAW_FEATURES.len());

    // Load session mapping from config/sessions.json
    let all_sessions = load_sessions_config(&args.sessions_config);

    // Parse session filter
    let sessions: Vec<String> = match &args.sessions {
        Some(s) => s.split(',').map(|s| s.trim().to_string()).collect(),
        None => all_sessions.iter().map(|(name, _)| name.clone()).collect(),
    };

    // Validate requested sessions
    let valid_names: Vec<&str> = all_sessions.iter().map(|(name, _)| name.as_str()).collect();
    for s in &sessions {
        if !valid_names.contains(&s.as_str()) {
            eprintln!("Error: Unknown session '{}'. Valid: {:?}", s, valid_names);
            std::process::exit(1);
        }
    }

    // Build session name → dir name lookup
    let session_map: HashMap<&str, &str> = all_sessions.iter()
        .map(|(name, dir)| (name.as_str(), dir.as_str()))
        .collect();

    // Parse symbol filter
    let symbols: Vec<String> = match &args.symbols {
        Some(s) => s.split(',').map(|s| s.trim().to_string()).collect(),
        None => {
            let first_session = sessions.first()
                .expect("No sessions available to discover symbols from");
            let dir_name = session_map[first_session.as_str()];
            let session_dir = args.logs_dir.join(dir_name);
            let discovered = discover_symbols(&session_dir);
            if discovered.is_empty() {
                eprintln!("Error: No research_*.csv.gz files found in {}", session_dir.display());
                std::process::exit(1);
            }
            discovered
        }
    };

    println!("====================================================================================================");
    println!("VAST TRAINING DATA — Slim CSV Builder (Binance Perps)");
    println!("====================================================================================================");
    println!("  Logs dir:    {}", args.logs_dir.canonicalize().unwrap_or(args.logs_dir.clone()).display());
    println!("  Mode:        {}", match &args.output_dir {
        Some(d) => format!("output to {}", d.canonicalize().unwrap_or(d.clone()).display()),
        None => "in-place (atomic rename)".to_string(),
    });
    println!("  Sessions:    {:?}", sessions);
    println!("  Symbols:     {:?}", symbols);
    println!("  Columns:     153 (3 meta + 71 target + 71 btc + 7 labels + 1 label_regime)");
    println!("  ALL_RAW_FEATURES: {} features (matches csv_header_raw in perps_features.rs)", ALL_RAW_FEATURES.len());
    println!("====================================================================================================");
    println!();

    // Count total files across all sessions for progress reporting
    let mut total_files = 0usize;
    for session_name in &sessions {
        let dir_name = session_map[session_name.as_str()];
        let session_dir = args.logs_dir.join(dir_name);
        for symbol in &symbols {
            let gz_path = session_dir.join(format!("research_{}.csv.gz", symbol));
            let csv_path = if gz_path.exists() {
                gz_path
            } else {
                session_dir.join(format!("research_{}.csv", symbol))
            };
            if csv_path.exists() {
                total_files += 1;
            }
        }
    }

    let completed = AtomicUsize::new(0);
    let pipeline_start = Instant::now();

    println!("  Processing {} files with {} threads ...\n",
             total_files, rayon::current_num_threads());

    // Process one session at a time.
    // BTC data (~500 MB per session) is loaded once per session, shared across
    // all symbol threads via Arc, then dropped before loading the next session.
    let mut all_stats: Vec<FileStats> = Vec::new();

    for session_name in &sessions {
        let dir_name = session_map[session_name.as_str()];
        let session_dir = args.logs_dir.join(dir_name);

        // Load BTC data for this session (once, shared via Arc across rayon threads)
        let btc_option = load_btc_session_data(&session_dir);
        if btc_option.is_none() {
            println!("  [BTC] No BTC data found for {} — btc_ columns will be zero", session_name);
        } else {
            let n_btc_rows = btc_option.as_ref().map(|b| b.timestamps.len()).unwrap_or(0);
            println!("  [BTC] Loaded {} rows for {}", format_count(n_btc_rows as u64), session_name);
        }
        let btc_shared: Option<Arc<BtcSessionData>> = btc_option.map(Arc::new);

        // Build work items for this session
        let mut session_items: Vec<(String, PathBuf)> = Vec::new();
        for symbol in &symbols {
            let gz_path = session_dir.join(format!("research_{}.csv.gz", symbol));
            let csv_path = if gz_path.exists() {
                gz_path
            } else {
                session_dir.join(format!("research_{}.csv", symbol))
            };

            if !csv_path.exists() {
                println!("  SKIP {}/{} — file not found", session_name, symbol);
                continue;
            }

            session_items.push((symbol.to_string(), csv_path));
        }

        // Process all symbols in this session in parallel
        let session_stats: Vec<FileStats> = session_items.par_iter()
            .map(|(symbol, csv_path)| {
                let stats = process_file(
                    csv_path,
                    args.output_dir.as_ref(),
                    session_name,
                    symbol,
                    &btc_shared,
                );

                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                println!("  [{:>3}/{}] {}/{} {:>10} rows  {:>7.1} MB  {:>5.1}s",
                    done, total_files,
                    session_name, symbol,
                    format_count(stats.total_rows),
                    stats.output_size_mb,
                    stats.elapsed_secs,
                );

                stats
            })
            .collect();

        all_stats.extend(session_stats);

        // Drop BTC data for this session before loading the next (~500 MB freed here)
        drop(btc_shared);
    }

    let total_elapsed = pipeline_start.elapsed().as_secs_f64();
    println!("\nTotal time: {:.1}s ({:.1} min)", total_elapsed, total_elapsed / 60.0);

    print_summary(&all_stats);
}
