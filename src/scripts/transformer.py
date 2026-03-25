#!/usr/bin/env python3
"""Shared Transformer model, dataset, constants, and utilities for all training scripts.

This module contains the TradingTransformer model, TickSequenceDataset, data loading,
normalization, and training utilities. It is imported by:
  - train_transformer_combined.py (VRAM-resident training)
  - train_transformer_doublebuffer.py (RAM-resident double-buffered training)
  - train_transformer_chunked_streaming.py (chunked streaming training)
  - hardware_probe.py (VRAM measurement)
"""

import gc
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# =============================================================================
# Logging
# =============================================================================

class _TeeLogger:
    """Duplicate stdout to a log file."""

    def __init__(self, log_path):
        self.terminal = sys.stdout
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "w", buffering=1)

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


_cpu_prev = None


def _item(t):
    """Extract Python float from tensor or passthrough."""
    return t.item() if isinstance(t, torch.Tensor) else float(t)


def _hw() -> str:
    """One-line hardware status: CPU | RAM | SWAP | GPU | VRAM."""
    global _cpu_prev
    parts = []

    try:
        with open("/proc/stat") as f:
            vals = [int(v) for v in f.readline().split()[1:]]
        total, idle = sum(vals), vals[3] + vals[4]
        if _cpu_prev is not None:
            dt, di = total - _cpu_prev[0], idle - _cpu_prev[1]
            parts.append(f"CPU: {(1.0 - di / max(dt, 1)) * 100:.0f}%")
        _cpu_prev = (total, idle)
    except Exception:
        pass

    try:
        with open("/proc/meminfo") as f:
            mem = {}
            for line in f:
                t = line.split()
                if t[0] in ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"):
                    mem[t[0]] = int(t[1]) / 1_048_576
        total, avail = mem.get("MemTotal:", 0), mem.get("MemAvailable:", 0)
        parts.append(f"RAM: {total - avail:.1f}/{total:.1f}GB")
        swap_used = mem.get("SwapTotal:", 0) - mem.get("SwapFree:", 0)
        if swap_used > 0.1:
            parts.append(f"SWAP: {swap_used:.1f}/{mem.get('SwapTotal:', 0):.1f}GB")
    except Exception:
        pass

    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], timeout=2, stderr=subprocess.DEVNULL,
        ).decode().strip()
        gu, vu, vt = out.split(", ")
        parts.append(f"GPU: {gu}%")
        parts.append(f"VRAM: {int(vu)/1024:.1f}/{int(vt)/1024:.1f}GB")
    except Exception:
        pass

    return " | ".join(parts) if parts else "HW: unknown"


# =============================================================================
# Worker Architecture Constants
# =============================================================================
# See docs/Tasks/training_workers.md for full terminology and design rationale.

N_DECOMPRESSORS = os.cpu_count()         # CPU cores for parallel gzip decompression
N_LOADERS = 1                            # Main thread assembles chunks → numpy array
N_TRANSFERERS = 1                        # Single DMA transfer: RAM → VRAM via PCIe
N_PRELOADERS = 1                         # Background thread preloads next session

# =============================================================================
# Sessions & Symbols (auto-discovered from session directories)
# =============================================================================

TRAIN_SESSIONS = ["S1", "S2", "S3", "S4", "S5", "S6"]
VAL_SESSION = "S7"
TEST_SESSIONS = ["S8"]


def discover_symbols(logs_dir, session_name):
    """Auto-discover symbols from research_*.csv.gz files in a session directory."""
    session_dir = logs_dir / SESSIONS_MAP[session_name]
    symbols = []
    for path in sorted(session_dir.glob("research_*.csv.gz")):
        sym = path.stem.replace("research_", "").replace(".csv", "")
        symbols.append(sym)
    return symbols


def build_file_lists(logs_dir):
    """Build train/val/test file lists by discovering symbols per session.

    Train: S1-S6 (all symbols per session, auto-discovered)
    Val:   S7 (all symbols, full session)
    Test:  S8 (all symbols, full session)
    """
    train_files = []
    for session in TRAIN_SESSIONS:
        if session in SESSIONS_MAP:
            train_files += [(session, sym) for sym in discover_symbols(logs_dir, session)]

    val_files = []
    if VAL_SESSION in SESSIONS_MAP:
        val_files = [(VAL_SESSION, sym) for sym in discover_symbols(logs_dir, VAL_SESSION)]

    test_files = []
    for session in TEST_SESSIONS:
        if session in SESSIONS_MAP:
            test_files += [(session, sym) for sym in discover_symbols(logs_dir, session)]

    return train_files, val_files, test_files


# =============================================================================
# Feature & label constants
# =============================================================================

# 50 raw features per symbol. BTC gets the same 50 (prefixed btc_) = 100 total.
# CSV contains ~300 columns — only these 50 are used. Everything else is excluded.
RAW_FEATURES = [
    # Price/spread (3)
    "spread_bps", "spread_absolute", "mid_return_bps",

    # Orderbook depth (26)
    "bid_qty_1", "ask_qty_1",
    "bid_qty_level_2", "ask_qty_level_2",
    "bid_qty_3", "ask_qty_3",
    "bid_qty_5", "ask_qty_5",
    "bid_qty_10", "ask_qty_10",
    "bid_qty_20", "ask_qty_20",
    "bid_qty_50", "ask_qty_50",
    "bid_qty_100", "ask_qty_100",
    "bid_dollar_1", "ask_dollar_1",
    "bid_dollar_5", "ask_dollar_5",
    "bid_dollar_10", "ask_dollar_10",
    "bid_dollar_20", "ask_dollar_20",
    "bid_dollar_50", "ask_dollar_50",

    # Trade flow (9)
    "buy_volume", "sell_volume", "total_volume",
    "buy_count", "sell_count",
    "flow_imbalance", "trade_imbalance", "large_trade_imbalance", "avg_trade_size",

    # Cross-venue (7)
    "funding_rate", "predicted_funding_rate", "oi_contracts",
    "liq_long_notional", "liq_short_notional", "liq_count", "liq_net_notional",

    # Positioning (3)
    "ls_ratio", "taker_buy_sell_ratio", "top_ls_ratio",

    # 24h ticker (2)
    "ticker_volume_24h", "ticker_price_change_pct_24h",
]
# Total: 50 features. BTC mirrors these exact 50 as btc_* columns = 100 total.
#
# EXCLUDED from CSV (DO NOT ADD — these exist in CSV but are intentionally dropped):
#   mid_price, best_bid, best_ask    — absolute price levels, constant after quantile norm
#   microprice                        — computed from bid/ask qty, Transformer learns this
#   bid_levels_count, ask_levels_count — computed from depth levels
#   avg_buy_size, avg_sell_size       — = volume/count, Transformer learns this
#   large_buy_count, large_sell_count — computed from trade flow
#   total_count                       — = buy_count + sell_count
#   tick_count                        — computed aggregation
#   ticker_trade_count_24h            — constant within 10-min window
#   All 200+ computed features (EMAs, divergences, rolling stats) — Transformer learns
#     its own temporal aggregations from raw features via attention.
#
# NOTE: ticker_price_change_pct_24h was previously excluded with the rationale
#   "constant within 10-min window". It is now INCLUDED because it varies between
#   sequences (regime context — a sequence at open-of-day vs end-of-day sees different
#   24h change values), providing the model with inter-sequence market regime signal.
assert len(RAW_FEATURES) == 50, f"Expected 50 RAW_FEATURES, got {len(RAW_FEATURES)}"

# =============================================================================
# Hybrid normalization feature classification
# =============================================================================

# Features normalized with POOLED quantile boundaries (comparable across symbols).
# These are in relative units (bps, ratios, counts) — a 0.9 quantile means the same
# signal regardless of which symbol it is.
RATIO_FEATURES = {
    "spread_bps", "mid_return_bps",
    "flow_imbalance", "trade_imbalance", "large_trade_imbalance",
    "funding_rate", "predicted_funding_rate",
    "ls_ratio", "taker_buy_sell_ratio", "top_ls_ratio",
    "ticker_price_change_pct_24h",
}
# liq_count is PER-SYMBOL (not pooled): raw event count that scales with symbol
# activity level — BTC sees 10-50x more liquidations than small alts.
# Same reasoning as buy_count/sell_count being per-symbol.

# Features normalized with PER-SYMBOL quantile boundaries (incomparable scales).
# BTC bid_qty_1 and DOGE bid_qty_1 are on completely different scales.
# Per-symbol quantile makes 0.9 mean "high for THIS symbol."
# Everything not in RATIO_FEATURES is treated as ABSOLUTE (per-symbol boundaries).


# 7 multi-output labels (order matters — indices below depend on it)
LABEL_COLS = [
    "forward_5m_bps",              # [0] direction: encoded to FLAT/LONG/SHORT
    "max_forward_gain_5m_bps",     # [1] LONG magnitude regression
    "max_forward_drawdown_5m_bps", # [2] SHORT magnitude regression
    "time_to_peak_5m_s",           # [3] LONG timing regression
    "time_to_trough_5m_s",         # [4] SHORT timing regression
    "reversal_risk_5m",            # [5] LONG reversal regression
    "short_reversal_risk_5m",      # [6] SHORT reversal regression
]

DIRECTION_THRESHOLD_BPS = 20.0

_IDX_FWD = 0
_IDX_LONG_MAG = 1
_IDX_SHORT_MAG = 2
_IDX_LONG_TTP = 3
_IDX_SHORT_TTP = 4
_IDX_LONG_REV = 5
_IDX_SHORT_REV = 6


def _load_sessions_config(config_path="config/sessions.json"):
    with open(config_path) as f:
        return json.load(f)


SESSIONS_MAP = _load_sessions_config()


def discover_features(logs_dir, session_dir, symbol):
    """Discover feature columns from the CSV header.

    Returns all RAW_FEATURES present in the CSV plus any btc_* columns
    that build_training_data has pre-embedded. Label columns are excluded.
    """
    import pandas as pd
    path = logs_dir / session_dir / f"research_{symbol}.csv.gz"
    all_cols = pd.read_csv(path, nrows=0).columns.tolist()
    all_cols_set = set(all_cols)
    label_set = set(LABEL_COLS)

    # Target raw features (in RAW_FEATURES order, skipping missing)
    found = [c for c in RAW_FEATURES if c in all_cols_set]
    missing = [c for c in RAW_FEATURES if c not in all_cols_set]
    if missing:
        print(f"  WARNING: {len(missing)} RAW_FEATURES not in CSV: {missing}")

    # BTC pre-embedded features: only keep btc_ mirrors of RAW_FEATURES (same feature set).
    # build_training_data.rs embeds ALL BTC columns, but we filter to match target features.
    raw_set = set(RAW_FEATURES)
    btc_cols = [f"btc_{c}" for c in found if c in raw_set
                and f"btc_{c}" in all_cols_set and f"btc_{c}" not in label_set]
    if btc_cols:
        print(f"  Found {len(btc_cols)} btc_* columns (mirroring {len(found)} target features)")
    if len(btc_cols) != len(found):
        missing_btc = [f"btc_{c}" for c in found if f"btc_{c}" not in all_cols_set]
        if missing_btc:
            print(f"  WARNING: {len(missing_btc)} btc_ mirrors missing: {missing_btc}")

    return found + btc_cols


# =============================================================================
# Data loading (BTC features pre-embedded in CSV by build_training_data)
# =============================================================================

def _load_one_file(args_tuple):
    """Worker: load one research CSV → (session, symbol, full_rows, features, labels).

    BTC features are pre-embedded in CSV by build_training_data.
    Features include target + btc_ columns. Labels kept as NaN for masking.
    """
    import pandas as pd
    path, feature_cols, label_cols, subsample_rate, session, symbol = args_tuple
    use_cols = set(feature_cols + label_cols)
    dtype_map = {c: np.float32 for c in feature_cols + label_cols}
    full_rows = 0
    file_chunks = []

    for chunk in pd.read_csv(path, usecols=lambda c: c in use_cols,
                             dtype=dtype_map, chunksize=100_000):
        full_rows += len(chunk)
        if subsample_rate > 1:
            chunk = chunk.iloc[::subsample_rate]
        file_chunks.append(chunk)

    if not file_chunks:
        return session, symbol, 0, None, None

    df = pd.concat(file_chunks, ignore_index=True)
    del file_chunks

    # Backfill missing columns (schema differences across sessions)
    missing = [c for c in feature_cols + label_cols if c not in df.columns]
    if missing:
        fill = np.zeros((len(df), len(missing)), dtype=np.float32)
        fill_df = pd.DataFrame(fill, columns=missing, index=df.index)
        # Labels get NaN, features get 0
        for c in missing:
            if c in label_cols:
                fill_df[c] = np.nan
        df = pd.concat([df, fill_df], axis=1)

    feats = df[feature_cols].values.astype(np.float32)
    np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    labels = df[label_cols].values.astype(np.float32)
    del df
    return session, symbol, full_rows, feats, labels


def load_file_list(logs_dir, file_list, feature_cols, label_cols, subsample_rate):
    """Load research CSVs → (features, labels, groups).

    Same pattern as train_gpt2.py: ProcessPoolExecutor with RAM-capped workers,
    chunks accumulate, then copy into assembly array.
    """
    file_tasks = []
    for session, symbol in file_list:
        session_dir = SESSIONS_MAP[session]
        path = logs_dir / session_dir / f"research_{symbol}.csv.gz"
        if path.exists():
            file_tasks.append(
                (str(path), feature_cols, label_cols, subsample_rate, session, symbol))
        else:
            print(f"  SKIP {session}/{symbol} -- not found")

    total_files = len(file_tasks)
    if total_files == 0:
        print("ERROR: No data files found.")
        sys.exit(1)

    # Decompressors: all CPU cores. RAM is free because training data lives on VRAM.
    n_decompressors = min(total_files, N_DECOMPRESSORS)

    print(f"  Loading {total_files} files ({n_decompressors} decompressors, "
          f"subsample={subsample_rate})... [{_hw()}]")

    chunks, groups, total_rows = [], [], 0
    with ProcessPoolExecutor(max_workers=n_decompressors) as pool:
        futures = {pool.submit(_load_one_file, t): t for t in file_tasks}
        for i, future in enumerate(futures, 1):
            session, symbol, full_rows, feats, labs = future.result()
            n_rows = feats.shape[0] if feats is not None else 0
            if n_rows > 0:
                chunks.append((feats, labs))
                groups.append((session, symbol, n_rows))
                total_rows += n_rows
            print(f"  [{i:>3}/{total_files}] {session}/{symbol}: "
                  f"{full_rows:>10,} → {n_rows:>10,} rows  [{_hw()}]")

    if not chunks:
        print("ERROR: No data files found.")
        sys.exit(1)

    n_features = chunks[0][0].shape[1]
    n_labels = chunks[0][1].shape[1] if chunks[0][1].ndim > 1 else 1
    features = np.empty((total_rows, n_features), dtype=np.float32)
    labels_arr = np.empty((total_rows, n_labels), dtype=np.float32)
    labels_arr[:] = np.nan
    offset = 0
    for feats, labs in chunks:
        n = feats.shape[0]
        features[offset:offset + n] = feats
        labels_arr[offset:offset + n] = labs
        offset += n
    del chunks
    gc.collect()

    # Evict page cache from gzip decompression
    for task in file_tasks:
        try:
            fd = os.open(task[0], os.O_RDONLY)
            fsize = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, fsize, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except (OSError, AttributeError):
            pass

    print(f"    {offset:,} rows, {n_features} features  [{_hw()}]")
    return features, labels_arr, groups


# =============================================================================
# Normalization & label encoding
# =============================================================================

def compute_quantile_stats(features, n_quantiles=1001):
    """Quantile boundaries per feature (subsampled to 500K rows)."""
    percentiles = np.linspace(0, 100, n_quantiles)
    uniform = np.linspace(0, 1, n_quantiles).astype(np.float32)
    step = max(1, features.shape[0] // 500_000)
    sample = features[::step]
    boundaries = np.empty((features.shape[1], n_quantiles), dtype=np.float32)
    for i in range(features.shape[1]):
        boundaries[i] = np.percentile(sample[:, i], percentiles)
    return {"boundaries": boundaries, "uniform": uniform}


def apply_quantile_transform_hybrid(features, groups, feature_cols,
                                     per_symbol_stats, pooled_stats,
                                     btc_stats, n_target_features):
    """Apply hybrid quantile normalization in-place.

    For each symbol's row slice:
    - Target ratio features (col name in RATIO_FEATURES): pooled boundaries.
    - Target absolute features (all others up to n_target_features): per-symbol
      boundaries, with pooled as fallback for unknown symbols.
    - BTC columns (index >= n_target_features):
        ratio features → pooled boundaries.
        absolute features → btc_stats boundaries.

    uniform is taken from pooled_stats (same grid for all stat objects).
    """
    uniform = pooled_stats["uniform"]

    # Pre-classify each column index once — avoids per-row string lookups.
    # For btc_ columns we strip the prefix to look up the base feature name.
    col_is_ratio = []
    for col in feature_cols:
        base = col[4:] if col.startswith("btc_") else col
        col_is_ratio.append(base in RATIO_FEATURES)

    def _apply_col(col_data, boundaries):
        b = boundaries
        if b[-1] - b[0] < 1e-10:
            col_data[:] = 0.5
        else:
            col_data[:] = np.interp(col_data, b, uniform)

    offset = 0
    for _, symbol, n_rows in groups:
        sym_stats = per_symbol_stats.get(symbol, pooled_stats)
        row_slice = features[offset:offset + n_rows]

        for i, is_ratio in enumerate(col_is_ratio):
            if i < n_target_features:
                # Target symbol column
                stats = pooled_stats if is_ratio else sym_stats
            else:
                # BTC column
                stats = pooled_stats if is_ratio else btc_stats
            _apply_col(row_slice[:, i], stats["boundaries"][i])

        offset += n_rows


def encode_direction(raw_bps, threshold_bps=DIRECTION_THRESHOLD_BPS):
    """Signed bps → 3-class int64: 0=FLAT, 1=LONG, 2=SHORT. NaN → -1 (ignored in loss)."""
    labels = np.full(len(raw_bps), -1, dtype=np.int64)
    valid = ~np.isnan(raw_bps)
    labels[valid & (np.abs(raw_bps) <= threshold_bps)] = 0
    labels[valid & (raw_bps > threshold_bps)] = 1
    labels[valid & (raw_bps < -threshold_bps)] = 2
    return labels


# =============================================================================
# Dataset
# =============================================================================

class TickSequenceDataset(Dataset):
    """Builds sequences from contiguous tick data, respecting group boundaries.

    features: (N, 66) float32
    labels:   (N, 7)  float32
        col 0 — forward_5m_bps              → encoded to direction classes
        col 1 — max_forward_gain_5m_bps     → LONG magnitude
        col 2 — max_forward_drawdown_5m_bps → SHORT magnitude
        col 3 — time_to_peak_5m_s           → LONG timing
        col 4 — time_to_trough_5m_s         → SHORT timing
        col 5 — reversal_risk_5m            → LONG reversal
        col 6 — short_reversal_risk_5m      → SHORT reversal
    """

    def __init__(self, features, labels, seq_len, groups, seq_stride=1):
        self.seq_len = seq_len

        dir_raw = labels[:, _IDX_FWD]
        dir_labels = encode_direction(dir_raw)

        # Normalize regression labels to ~[0,1] so MSE is O(1) and comparable
        # to the direction CrossEntropy loss (~1.1). NaN values are preserved
        # (not zeroed) so the isnan mask in _compute_loss skips missing targets.
        _LABEL_SCALE_MAG = 100.0   # bps, typical range 0–200
        _LABEL_SCALE_TTP = 300.0   # seconds, range 0–300
        _LABEL_SCALE_REV = 10.0    # ratio, typically 0–10+

        long_mag_labels = labels[:, _IDX_LONG_MAG].astype(np.float32) / _LABEL_SCALE_MAG
        short_mag_labels = labels[:, _IDX_SHORT_MAG].astype(np.float32) / _LABEL_SCALE_MAG
        long_ttp_labels = labels[:, _IDX_LONG_TTP].astype(np.float32) / _LABEL_SCALE_TTP
        short_ttp_labels = labels[:, _IDX_SHORT_TTP].astype(np.float32) / _LABEL_SCALE_TTP
        long_rev_labels = labels[:, _IDX_LONG_REV].astype(np.float32) / _LABEL_SCALE_REV
        short_rev_labels = labels[:, _IDX_SHORT_REV].astype(np.float32) / _LABEL_SCALE_REV
        # NaN stays as NaN — do NOT nan_to_num here.

        index_chunks = []
        offset = 0
        for _, _, n_rows in groups:
            if n_rows >= seq_len:
                index_chunks.append(
                    np.arange(offset, offset + n_rows - seq_len + 1,
                              seq_stride, dtype=np.int64))
            offset += n_rows

        self.valid_indices = (
            np.concatenate(index_chunks) if index_chunks
            else np.array([], dtype=np.int64))

        np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        self.features = torch.from_numpy(features)
        self.dir_labels = torch.from_numpy(dir_labels)
        self.long_mag_labels = torch.from_numpy(long_mag_labels)
        self.short_mag_labels = torch.from_numpy(short_mag_labels)
        self.long_ttp_labels = torch.from_numpy(long_ttp_labels)
        self.short_ttp_labels = torch.from_numpy(short_ttp_labels)
        self.long_rev_labels = torch.from_numpy(long_rev_labels)
        self.short_rev_labels = torch.from_numpy(short_rev_labels)
        np.nan_to_num(dir_raw, nan=0.0, copy=False)
        self.raw_bps = torch.from_numpy(dir_raw.astype(np.float32))

        print(f"    {len(self.valid_indices):,} sequences from "
              f"{len(self.features):,} rows  [{_hw()}]")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        start = self.valid_indices[idx]
        end = start + self.seq_len
        feats = self.features[start:end]                    # (seq_len, 66)
        dir_label = self.dir_labels[end - 1]                # scalar int64
        long_mag_label = self.long_mag_labels[end - 1]      # scalar float32
        short_mag_label = self.short_mag_labels[end - 1]    # scalar float32
        long_ttp_label = self.long_ttp_labels[end - 1]      # scalar float32
        short_ttp_label = self.short_ttp_labels[end - 1]    # scalar float32
        long_rev_label = self.long_rev_labels[end - 1]      # scalar float32
        short_rev_label = self.short_rev_labels[end - 1]    # scalar float32
        return (feats, dir_label,
                long_mag_label, short_mag_label,
                long_ttp_label, short_ttp_label,
                long_rev_label, short_rev_label)

    def get_sequence_raw_bps(self):
        return self.raw_bps[self.valid_indices + self.seq_len - 1].numpy()


# =============================================================================
# Model
# =============================================================================

class TradingTransformer(nn.Module):
    """Custom Transformer for tick data prediction.

    Input:  (batch, seq_len, n_features)  — e.g. 3000 × 66
    Output: direction (batch, 3),
            long_magnitude (batch,), short_magnitude (batch,),
            long_time_to_peak (batch,), short_time_to_peak (batch,),
            long_reversal_risk (batch,), short_reversal_risk (batch,)

    Architecture:
        1. Patch embedding: (B, seq_len, n_features)
                          → reshape to (B, n_patches, patch_size × n_features)
                          → Linear → LayerNorm → Dropout
        2. Add learnable positional encoding: (1, n_patches, d_model)
        3. Bidirectional TransformerEncoder (norm_first=True, GELU activation)
        4. Last patch pooling → 7 output heads
    """

    def __init__(self, n_features, seq_len, patch_size,
                 d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.1):
        super().__init__()
        assert seq_len % patch_size == 0, (
            f"seq_len ({seq_len}) must be divisible by patch_size ({patch_size})"
        )
        self.n_patches = seq_len // patch_size
        self.patch_size = patch_size
        self.n_features = n_features
        patch_dim = n_features * patch_size  # e.g. 66 × 60 = 3960

        # Patch projection
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.patch_norm = nn.LayerNorm(d_model)
        self.patch_dropout = nn.Dropout(dropout)

        # Learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)

        # Bidirectional Transformer encoder (no causal mask)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False)

        # Output heads (7 targets)
        self.direction_head = nn.Linear(d_model, 3)
        self.long_magnitude_head = nn.Linear(d_model, 1)
        self.short_magnitude_head = nn.Linear(d_model, 1)
        self.long_time_to_peak_head = nn.Linear(d_model, 1)
        self.short_time_to_peak_head = nn.Linear(d_model, 1)
        self.long_reversal_risk_head = nn.Linear(d_model, 1)
        self.short_reversal_risk_head = nn.Linear(d_model, 1)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.patch_proj.weight, nonlinearity="relu")
        nn.init.zeros_(self.patch_proj.bias)
        for head in [self.direction_head,
                     self.long_magnitude_head, self.short_magnitude_head,
                     self.long_time_to_peak_head, self.short_time_to_peak_head,
                     self.long_reversal_risk_head, self.short_reversal_risk_head]:
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        # x: (B, seq_len, n_features)
        B = x.shape[0]

        # Patch: (B, seq_len, n_features) → (B, n_patches, patch_dim)
        x = x.view(B, self.n_patches, self.patch_size * self.n_features)
        x = self.patch_proj(x)           # (B, n_patches, d_model)
        x = self.patch_norm(x)
        x = self.patch_dropout(x)

        x = x + self.pos_encoding        # broadcast over batch

        x = self.encoder(x)              # (B, n_patches, d_model)

        # Pool: last patch (most recent ticks)
        x = x[:, -1, :]                  # (B, d_model)

        direction = self.direction_head(x)                                          # (B, 3) logits
        long_magnitude = F.relu(self.long_magnitude_head(x)).squeeze(-1)           # (B,) ≥ 0
        short_magnitude = F.relu(self.short_magnitude_head(x)).squeeze(-1)         # (B,) ≥ 0
        long_time_to_peak = F.relu(self.long_time_to_peak_head(x)).squeeze(-1)     # (B,) ≥ 0
        short_time_to_peak = F.relu(self.short_time_to_peak_head(x)).squeeze(-1)   # (B,) ≥ 0
        long_reversal_risk = F.relu(self.long_reversal_risk_head(x)).squeeze(-1)   # (B,) ≥ 0
        short_reversal_risk = F.relu(self.short_reversal_risk_head(x)).squeeze(-1) # (B,) ≥ 0

        return (direction, long_magnitude, short_magnitude,
                long_time_to_peak, short_time_to_peak,
                long_reversal_risk, short_reversal_risk)


# =============================================================================
# Loss
# =============================================================================

def _compute_loss(dir_logits,
                  long_magnitude, short_magnitude,
                  long_time_to_peak, short_time_to_peak,
                  long_reversal_risk, short_reversal_risk,
                  dir_y, long_mag_y, short_mag_y, long_ttp_y, short_ttp_y,
                  long_rev_y, short_rev_y,
                  dir_criterion, mag_weight, ttp_weight, rev_weight, device):
    """Multi-output loss: direction CE + (LONG+SHORT) magnitude/ttp/reversal MSE."""
    loss_dir = dir_criterion(dir_logits, dir_y)

    def _mse(pred, target):
        mask = ~torch.isnan(target)
        return (F.mse_loss(pred[mask], target[mask])
                if mask.any() else torch.zeros(1, device=device).squeeze())

    loss_long_mag = _mse(long_magnitude, long_mag_y)
    loss_short_mag = _mse(short_magnitude, short_mag_y)
    loss_long_ttp = _mse(long_time_to_peak, long_ttp_y)
    loss_short_ttp = _mse(short_time_to_peak, short_ttp_y)
    loss_long_rev = _mse(long_reversal_risk, long_rev_y)
    loss_short_rev = _mse(short_reversal_risk, short_rev_y)

    total = (loss_dir
             + mag_weight * (loss_long_mag + loss_short_mag)
             + ttp_weight * (loss_long_ttp + loss_short_ttp)
             + rev_weight * (loss_long_rev + loss_short_rev))
    return (total, loss_dir,
            loss_long_mag, loss_short_mag,
            loss_long_ttp, loss_short_ttp,
            loss_long_rev, loss_short_rev)


# =============================================================================
# Training & Evaluation
# =============================================================================

def train_one_step(model, gpu_data, batch_size, optimizer, scheduler, scaler,
                    device, dir_criterion, mag_weight, ttp_weight, rev_weight):
    """Train one step (one session) — all data on GPU, no DataLoader, no CPU→GPU transfer.

    gpu_data: dict with keys 'valid_indices', 'seq_len', 'dir_labels', 'long_mag',
              'short_mag', 'long_ttp', 'short_ttp', 'long_rev', 'short_rev', 'features'
              All tensors on device.
    """
    model.train()
    valid_indices = gpu_data["valid_indices"]   # (n_seqs,) int64 on GPU
    seq_len = gpu_data["seq_len"]               # integer
    features = gpu_data["features"]             # (N, n_features) on GPU
    n_seqs = valid_indices.shape[0]
    arange = torch.arange(seq_len, device=device)  # (seq_len,) — reused each batch

    perm = torch.randperm(n_seqs, device=device)
    running_total = running_dir = 0.0
    running_long_mag = running_short_mag = 0.0
    running_long_ttp = running_short_ttp = 0.0
    running_long_rev = running_short_rev = 0.0
    n_batches = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        idx = perm[start:end]

        starts = valid_indices[idx]                            # (B,)
        row_idx = starts.unsqueeze(1) + arange.unsqueeze(0)   # (B, seq_len) — ephemeral
        X = features[row_idx]                                  # (B, seq_len, n_feat)
        dir_y = gpu_data["dir_labels"][idx]                  # (B,)
        long_mag_y = gpu_data["long_mag"][idx]
        short_mag_y = gpu_data["short_mag"][idx]
        long_ttp_y = gpu_data["long_ttp"][idx]
        short_ttp_y = gpu_data["short_ttp"][idx]
        long_rev_y = gpu_data["long_rev"][idx]
        short_rev_y = gpu_data["short_rev"][idx]

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            (dir_logits, long_magnitude, short_magnitude,
             long_time_to_peak, short_time_to_peak,
             long_reversal_risk, short_reversal_risk) = model(X)
            (loss, loss_dir,
             loss_long_mag, loss_short_mag,
             loss_long_ttp, loss_short_ttp,
             loss_long_rev, loss_short_rev) = _compute_loss(
                dir_logits,
                long_magnitude, short_magnitude,
                long_time_to_peak, short_time_to_peak,
                long_reversal_risk, short_reversal_risk,
                dir_y, long_mag_y, short_mag_y, long_ttp_y, short_ttp_y,
                long_rev_y, short_rev_y,
                dir_criterion, mag_weight, ttp_weight, rev_weight, device)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        scaler.step(optimizer)
        old_scale = scaler.get_scale()
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        running_total += _item(loss)
        running_dir += _item(loss_dir)
        running_long_mag += _item(loss_long_mag)
        running_short_mag += _item(loss_short_mag)
        running_long_ttp += _item(loss_long_ttp)
        running_short_ttp += _item(loss_short_ttp)
        running_long_rev += _item(loss_long_rev)
        running_short_rev += _item(loss_short_rev)
        n_batches += 1

    n_b = max(n_batches, 1)
    return (running_total / n_b, running_dir / n_b,
            running_long_mag / n_b, running_short_mag / n_b,
            running_long_ttp / n_b, running_short_ttp / n_b,
            running_long_rev / n_b, running_short_rev / n_b)


def evaluate(model, gpu_data, batch_size, device,
             dir_criterion, mag_weight, ttp_weight, rev_weight):
    """Evaluate — all data on GPU, no DataLoader."""
    model.eval()
    valid_indices = gpu_data["valid_indices"]   # (n_seqs,) int64 on GPU
    seq_len = gpu_data["seq_len"]               # integer
    features = gpu_data["features"]             # (N, n_features) on GPU
    n_seqs = valid_indices.shape[0]
    arange = torch.arange(seq_len, device=device)  # (seq_len,) — reused each batch

    running_total = running_dir = 0.0
    running_long_mag = running_short_mag = 0.0
    running_long_ttp = running_short_ttp = 0.0
    running_long_rev = running_short_rev = 0.0
    n_batches = 0
    all_probs = []
    all_labels = []

    with torch.inference_mode():
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            idx = torch.arange(start, end, device=device)

            starts = valid_indices[idx]                            # (B,)
            row_idx = starts.unsqueeze(1) + arange.unsqueeze(0)   # (B, seq_len) — ephemeral
            X = features[row_idx]
            dir_y = gpu_data["dir_labels"][idx]
            long_mag_y = gpu_data["long_mag"][idx]
            short_mag_y = gpu_data["short_mag"][idx]
            long_ttp_y = gpu_data["long_ttp"][idx]
            short_ttp_y = gpu_data["short_ttp"][idx]
            long_rev_y = gpu_data["long_rev"][idx]
            short_rev_y = gpu_data["short_rev"][idx]

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                (dir_logits, long_magnitude, short_magnitude,
                 long_time_to_peak, short_time_to_peak,
                 long_reversal_risk, short_reversal_risk) = model(X)
                (loss, loss_dir,
                 loss_long_mag, loss_short_mag,
                 loss_long_ttp, loss_short_ttp,
                 loss_long_rev, loss_short_rev) = _compute_loss(
                    dir_logits,
                    long_magnitude, short_magnitude,
                    long_time_to_peak, short_time_to_peak,
                    long_reversal_risk, short_reversal_risk,
                    dir_y, long_mag_y, short_mag_y, long_ttp_y, short_ttp_y,
                    long_rev_y, short_rev_y,
                    dir_criterion, mag_weight, ttp_weight, rev_weight, device)

            running_total += _item(loss)
            running_dir += _item(loss_dir)
            running_long_mag += _item(loss_long_mag)
            running_short_mag += _item(loss_short_mag)
            running_long_ttp += _item(loss_long_ttp)
            running_short_ttp += _item(loss_short_ttp)
            running_long_rev += _item(loss_long_rev)
            running_short_rev += _item(loss_short_rev)
            n_batches += 1
            all_probs.append(torch.softmax(dir_logits.float(), dim=-1).cpu())
            all_labels.append(dir_y.cpu())

    n_b = max(n_batches, 1)
    probs_np = torch.cat(all_probs).numpy() if all_probs else np.array([])
    labels_np = torch.cat(all_labels).numpy() if all_labels else np.array([])
    valid_mask = labels_np >= 0
    dir_acc = (float((probs_np[valid_mask].argmax(axis=1) == labels_np[valid_mask]).mean())
               if valid_mask.any() else 0.0)

    return (running_total / n_b, running_dir / n_b,
            running_long_mag / n_b, running_short_mag / n_b,
            running_long_ttp / n_b, running_short_ttp / n_b,
            running_long_rev / n_b, running_short_rev / n_b,
            dir_acc, probs_np, labels_np)


def load_session(session_name, logs_dir, feature_cols, subsample,
                 seq_len, seq_stride,
                 per_symbol_stats, pooled_stats, btc_stats, n_target_features,
                 session_files):
    """Load one training session: CSV → numpy → normalize → TickSequenceDataset."""
    feats, labels, groups = load_file_list(
        logs_dir, session_files[session_name], feature_cols, LABEL_COLS, subsample)
    apply_quantile_transform_hybrid(
        feats, groups, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features)
    ds = TickSequenceDataset(feats, labels, seq_len, groups, seq_stride=seq_stride)
    del feats, labels, groups
    gc.collect()
    return ds


def dataset_to_gpu(dataset, device, seq_len):
    """Move a TickSequenceDataset to GPU. Returns gpu_data dict + frees CPU RAM.

    Stores only valid_indices (n_seqs,) on GPU (~0.8 MB) instead of the full
    (n_seqs, seq_len) seq_idx tensor (~2.28 GB for 95K seqs at seq_len=3000).
    train_one_step and evaluate compute the (B, seq_len) gather index on-the-fly
    per batch — ephemeral, no persistent VRAM cost.
    """
    valid_indices_gpu = torch.from_numpy(dataset.valid_indices).to(device)  # (n_seqs,)
    # Label indices: last tick of each sequence — computed from CPU tensor to index labels
    label_idx_cpu = dataset.valid_indices + seq_len - 1  # (n_seqs,) numpy int64

    # Copy to GPU one by one, free CPU tensor immediately after each copy
    features_gpu = dataset.features.to(device)
    dataset.features = None  # break numpy shared buffer reference

    dir_labels_gpu = dataset.dir_labels[label_idx_cpu].to(device)
    dataset.dir_labels = None

    long_mag_gpu = dataset.long_mag_labels[label_idx_cpu].to(device)
    dataset.long_mag_labels = None

    short_mag_gpu = dataset.short_mag_labels[label_idx_cpu].to(device)
    dataset.short_mag_labels = None

    long_ttp_gpu = dataset.long_ttp_labels[label_idx_cpu].to(device)
    dataset.long_ttp_labels = None

    short_ttp_gpu = dataset.short_ttp_labels[label_idx_cpu].to(device)
    dataset.short_ttp_labels = None

    long_rev_gpu = dataset.long_rev_labels[label_idx_cpu].to(device)
    dataset.long_rev_labels = None

    short_rev_gpu = dataset.short_rev_labels[label_idx_cpu].to(device)
    dataset.short_rev_labels = None

    raw_bps_cpu = dataset.raw_bps[label_idx_cpu].numpy()  # stays on CPU for analysis
    dataset.raw_bps = None

    # All CPU tensors broken — free the dataset shell
    del dataset
    gc.collect()

    return {
        "features": features_gpu,
        "valid_indices": valid_indices_gpu,   # (n_seqs,) int64 — ~0.8 MB vs 2.28 GB
        "seq_len": seq_len,                   # integer, used in on-the-fly idx expansion
        "dir_labels": dir_labels_gpu,
        "long_mag": long_mag_gpu,
        "short_mag": short_mag_gpu,
        "long_ttp": long_ttp_gpu,
        "short_ttp": short_ttp_gpu,
        "long_rev": long_rev_gpu,
        "short_rev": short_rev_gpu,
        "raw_bps": raw_bps_cpu,
    }


def analyze_direction_results(probs, labels, raw_bps, threshold_bps=10.0):
    """Confidence threshold analysis for LONG/SHORT signals."""
    # Filter out invalid labels (-1 = NaN rows at session boundaries)
    valid = labels >= 0
    probs, labels, raw_bps = probs[valid], labels[valid], raw_bps[valid]

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    class_names = {0: "FLAT", 1: "LONG", 2: "SHORT"}

    n_total = len(labels)
    print(f"\n  === Direction Analysis (threshold={threshold_bps:.0f} bps) ===")
    print(f"    Total: {n_total:,} sequences")
    for c, name in class_names.items():
        print(f"    {name}: {int((labels == c).sum()):,} ({(labels == c).mean()*100:.1f}%)")

    max_conf = probs.max(axis=1)
    pred_class = probs.argmax(axis=1)
    print(f"\n    {'MinConf':>8} {'Selected':>10} {'Acc%':>6} "
          f"{'LONG sel':>9} {'SHORT sel':>10} {'NetBPS':>8}")
    print(f"    {'-'*58}")

    results = []
    for t in thresholds:
        mask = max_conf >= t
        n_sel = int(mask.sum())
        if n_sel == 0:
            print(f"    {t:>8.2f} {'0':>10} {'--':>6} {'--':>9} {'--':>10} {'--':>8}")
            results.append({"min_conf": t, "selected": 0})
            continue

        acc = float((pred_class[mask] == labels[mask]).mean()) * 100
        long_mask = mask & (pred_class == 1)
        short_mask = mask & (pred_class == 2)
        n_long, n_short = int(long_mask.sum()), int(short_mask.sum())
        bps_parts = []
        if n_long > 0:
            bps_parts.append(float(raw_bps[long_mask].mean()))
        if n_short > 0:
            bps_parts.append(float(-raw_bps[short_mask].mean()))
        net_bps = float(np.mean(bps_parts)) if bps_parts else 0.0

        print(f"    {t:>8.2f} {n_sel:>10,} {acc:>6.1f} "
              f"{n_long:>9,} {n_short:>10,} {net_bps:>+8.2f}")
        results.append({
            "min_conf": t, "selected": n_sel, "accuracy_pct": round(acc, 2),
            "n_long": n_long, "n_short": n_short, "net_bps": round(net_bps, 3),
        })
    return results


# =============================================================================
# VRAM probe
# =============================================================================

def probe_vram(model, batch_size, seq_len, n_features, device):
    """Measure peak VRAM for one forward+backward pass at the given batch size."""
    if device.type != "cuda":
        return 0.0, 0.0
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    X = torch.randn(batch_size, seq_len, n_features, device=device)
    dir_y = torch.zeros(batch_size, dtype=torch.long, device=device)
    with torch.amp.autocast("cuda"):
        dir_logits, *_ = model(X)
        loss = F.cross_entropy(dir_logits, dir_y)
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    total_gb = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    model.zero_grad(set_to_none=True)
    del X, dir_y, loss
    torch.cuda.empty_cache()
    return peak_gb, total_gb
