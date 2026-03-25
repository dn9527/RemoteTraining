#!/usr/bin/env python3
"""Chunked streaming Transformer training with double-buffered batch prefetching.

Training data is partitioned into RAM-fitting chunks of N sessions each.
Each epoch streams through ALL chunks: load -> train batches -> free -> next chunk.
This fits any RAM/VRAM combo while seeing all sessions every epoch.

Train/Val/Test split:
    Train: S1-S6 (streamed in chunks of --chunk-sessions sessions)
    Val:   S7 (loaded once, stays in RAM)
    Test:  S8 (loaded per-session, freed after eval)

Memory budget (chunk_sessions=3, subsample=10):
    RAM per chunk:    ~5-7 GB (3 sessions of features)
    RAM for val:      ~2-4 GB (1 session)
    Pinned buffers:   ~2.4 GB (queue maxsize=2, batch=1024)
    Peak RAM:         ~10-14 GB -- fits 16 GB
    VRAM:             model (~6 MB) + 1 batch (~1.2 GB) -- fits 8 GB

Tradeoff vs doublebuffer:
    + Fits any RAM size (just reduce --chunk-sessions)
    - ~5-10s disk I/O per chunk boundary per epoch
    - Shuffle is within-chunk only (mitigated by shuffling chunk order each epoch)

Usage:
    python3 -u scripts/ML/train_transformer_chunked_streaming.py --device cuda --chunk-sessions 3

Output artifacts:
    models/transformer_chunked/run_YYYYMMDD_HHMMSS/model.pt
    models/transformer_chunked/run_YYYYMMDD_HHMMSS/norm.json
    models/transformer_chunked/run_YYYYMMDD_HHMMSS/train.log
    models/transformer_chunked/run_YYYYMMDD_HHMMSS/train_results.json
"""

import argparse
import gc
import json
import os
import queue as queue_mod
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

# All shared code imported from transformer -- no duplication.
from transformer import (
    # Constants
    RAW_FEATURES,
    RATIO_FEATURES,
    LABEL_COLS,
    DIRECTION_THRESHOLD_BPS,
    SESSIONS_MAP,
    _IDX_FWD,
    # Functions
    build_file_lists,
    discover_features,
    load_file_list,
    compute_quantile_stats,
    apply_quantile_transform_hybrid,
    encode_direction,
    TickSequenceDataset,
    TradingTransformer,
    _compute_loss,
    _item,
    probe_vram,
    analyze_direction_results,
    _hw,
    _TeeLogger,
)

assert len(RAW_FEATURES) == 50, f"Expected 50 RAW_FEATURES, got {len(RAW_FEATURES)}"


# =============================================================================
# Double-Buffered Batch Prefetcher
# =============================================================================

class BatchPrefetcher:
    """Double-buffered batch prefetcher. One background thread prepares pinned-memory
    batches while the GPU trains on the current batch. GPU never waits.

    Data lives in RAM as shared-memory tensors. The background thread:
    1. Shuffles valid_indices at epoch start
    2. Slices sequences from the shared features tensor
    3. Pins the batch tensors (page-locked RAM for fast DMA)
    4. Enqueues to a bounded queue (maxsize=2 = double buffer)

    Main thread dequeues and calls .to(device, non_blocking=True) for async DMA.
    PyTorch releases the GIL during tensor ops, so the thread runs truly parallel
    with GPU compute.
    """

    def __init__(self, ram_data, batch_size, seq_len, shuffle=True):
        """
        ram_data: dict with keys:
            "features":   (N, n_feat) float32 tensor in shared memory
            "valid_indices": (n_seqs,) int64 numpy array
            "dir_labels": (N,) int64 tensor in shared memory
            "long_mag", "short_mag", "long_ttp", "short_ttp",
            "long_rev", "short_rev": (N,) float32 tensors in shared memory
            "raw_bps":    numpy array (for analysis only, not sent to GPU)
        batch_size: int
        seq_len:    int
        shuffle:    bool (True for training, False for eval)
        """
        self.ram_data = ram_data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shuffle = shuffle
        self.n_seqs = len(ram_data["valid_indices"])
        self._queue = queue_mod.Queue(maxsize=2)  # double buffer
        self._stop = threading.Event()

    def _worker(self, epoch_perm):
        """Background thread: prepare batches and enqueue."""
        features = self.ram_data["features"]
        valid_indices = self.ram_data["valid_indices"]  # numpy int64
        seq_len = self.seq_len
        _arange = np.arange(seq_len)  # pre-computed once, reused every batch

        for start in range(0, self.n_seqs, self.batch_size):
            if self._stop.is_set():
                return
            end = min(start + self.batch_size, self.n_seqs)
            idx = epoch_perm[start:end]  # numpy indices into valid_indices

            # Slice sequences from RAM (GIL released during tensor indexing)
            starts = valid_indices[idx]                            # (B,) numpy int64
            row_idx = starts[:, None] + _arange[None, :]          # (B, seq_len) numpy
            row_idx_t = torch.from_numpy(row_idx)

            X = features[row_idx_t]  # (B, seq_len, n_feat) -- CPU tensor, GIL released

            # Labels at last tick of each sequence
            label_rows = starts + seq_len - 1
            dir_y = self.ram_data["dir_labels"][label_rows]
            long_mag_y = self.ram_data["long_mag"][label_rows]
            short_mag_y = self.ram_data["short_mag"][label_rows]
            long_ttp_y = self.ram_data["long_ttp"][label_rows]
            short_ttp_y = self.ram_data["short_ttp"][label_rows]
            long_rev_y = self.ram_data["long_rev"][label_rows]
            short_rev_y = self.ram_data["short_rev"][label_rows]

            # Pin memory for fast async DMA (GIL released during pin_memory())
            batch = {
                "X": X.pin_memory(),
                "dir_y": dir_y.pin_memory(),
                "long_mag_y": long_mag_y.pin_memory(),
                "short_mag_y": short_mag_y.pin_memory(),
                "long_ttp_y": long_ttp_y.pin_memory(),
                "short_ttp_y": short_ttp_y.pin_memory(),
                "long_rev_y": long_rev_y.pin_memory(),
                "short_rev_y": short_rev_y.pin_memory(),
            }

            self._queue.put(batch)  # blocks if queue full (double buffer)

        self._queue.put(None)  # sentinel: epoch done

    def epoch_batches(self):
        """Generator: yields GPU-ready batches for one epoch. Call once per epoch."""
        if self.shuffle:
            perm = np.random.permutation(self.n_seqs)
        else:
            perm = np.arange(self.n_seqs)

        self._stop.clear()
        thread = threading.Thread(target=self._worker, args=(perm,), daemon=True)
        thread.start()

        while True:
            batch = self._queue.get()
            if batch is None:
                break
            yield batch

        thread.join()


# =============================================================================
# RAM-resident data transfer
# =============================================================================

def dataset_to_ram(dataset, seq_len):
    """Prepare dataset for RAM-resident training. Moves tensors to shared memory.

    Unlike dataset_to_gpu(), this keeps all data in RAM (no VRAM allocation).
    Shared memory allows the background prefetch thread to slice tensors without
    copying -- the OS maps the same physical pages across threads.

    Returns ram_data dict. Frees the dataset shell.
    """
    valid_indices = dataset.valid_indices         # numpy int64 array (n_seqs,)
    label_idx = valid_indices + seq_len - 1       # numpy int64 (n_seqs,)

    # share_memory_() is in-place and returns self -- no copy, just remaps pages
    features = dataset.features.share_memory_()
    dir_labels = dataset.dir_labels.share_memory_()
    long_mag = dataset.long_mag_labels.share_memory_()
    short_mag = dataset.short_mag_labels.share_memory_()
    long_ttp = dataset.long_ttp_labels.share_memory_()
    short_ttp = dataset.short_ttp_labels.share_memory_()
    long_rev = dataset.long_rev_labels.share_memory_()
    short_rev = dataset.short_rev_labels.share_memory_()

    raw_bps = dataset.raw_bps[label_idx].numpy()  # numpy, stays on CPU for analysis

    del dataset
    gc.collect()

    return {
        "features": features,
        "valid_indices": valid_indices,
        "seq_len": seq_len,
        "dir_labels": dir_labels,
        "long_mag": long_mag,
        "short_mag": short_mag,
        "long_ttp": long_ttp,
        "short_ttp": short_ttp,
        "long_rev": long_rev,
        "short_rev": short_rev,
        "raw_bps": raw_bps,
    }


# =============================================================================
# Training & Evaluation (chunked versions -- same logic as doublebuffer)
# =============================================================================

def train_one_epoch_chunked(model, prefetcher, optimizer, scheduler, scaler,
                             device, dir_criterion, mag_weight, ttp_weight, rev_weight):
    """One training epoch using double-buffered batch prefetching from RAM.

    Background thread slices + pins batches from shared-memory tensors.
    Main thread dequeues and transfers to GPU with non_blocking=True for
    async DMA overlap with GPU compute.
    """
    model.train()
    running_total = running_dir = 0.0
    running_long_mag = running_short_mag = 0.0
    running_long_ttp = running_short_ttp = 0.0
    running_long_rev = running_short_rev = 0.0
    n_batches = 0

    for batch in prefetcher.epoch_batches():
        # Async transfer from pinned memory to GPU -- DMA runs in parallel with
        # any remaining CPU work from the previous iteration.
        X = batch["X"].to(device, non_blocking=True)
        dir_y = batch["dir_y"].to(device, non_blocking=True)
        long_mag_y = batch["long_mag_y"].to(device, non_blocking=True)
        short_mag_y = batch["short_mag_y"].to(device, non_blocking=True)
        long_ttp_y = batch["long_ttp_y"].to(device, non_blocking=True)
        short_ttp_y = batch["short_ttp_y"].to(device, non_blocking=True)
        long_rev_y = batch["long_rev_y"].to(device, non_blocking=True)
        short_rev_y = batch["short_rev_y"].to(device, non_blocking=True)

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


def evaluate_chunked(model, ram_data, batch_size, seq_len, device,
                     dir_criterion, mag_weight, ttp_weight, rev_weight):
    """Evaluate using double-buffered prefetching from RAM.

    Uses shuffle=False to iterate sequences in order. Collects all probs and
    labels to compute accuracy and AUC after the full pass.
    """
    model.eval()
    prefetcher = BatchPrefetcher(ram_data, batch_size, seq_len, shuffle=False)

    running_total = running_dir = 0.0
    running_long_mag = running_short_mag = 0.0
    running_long_ttp = running_short_ttp = 0.0
    running_long_rev = running_short_rev = 0.0
    n_batches = 0
    all_probs = []
    all_labels = []

    with torch.inference_mode():
        for batch in prefetcher.epoch_batches():
            X = batch["X"].to(device, non_blocking=True)
            dir_y = batch["dir_y"].to(device, non_blocking=True)
            long_mag_y = batch["long_mag_y"].to(device, non_blocking=True)
            short_mag_y = batch["short_mag_y"].to(device, non_blocking=True)
            long_ttp_y = batch["long_ttp_y"].to(device, non_blocking=True)
            short_ttp_y = batch["short_ttp_y"].to(device, non_blocking=True)
            long_rev_y = batch["long_rev_y"].to(device, non_blocking=True)
            short_rev_y = batch["short_rev_y"].to(device, non_blocking=True)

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

    # Free GPU batch buffers from the eval pass
    if device.type == "cuda":
        torch.cuda.empty_cache()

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


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Chunked streaming Transformer training with double-buffered batch prefetching")
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    parser.add_argument("--models-dir", type=Path,
                        default=Path("models/transformer_chunked"))
    parser.add_argument("--seq-len", type=int, default=3000)
    parser.add_argument("--patch-size", type=int, default=60)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of full passes through ALL combined sequences")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience in epochs")
    # Direction-only loss proven best -- aux weights default to 0
    parser.add_argument("--mag-weight", type=float, default=0.0,
                        help="Weight for magnitude MSE loss (default 0 = direction-only)")
    parser.add_argument("--ttp-weight", type=float, default=0.0,
                        help="Weight for time_to_peak MSE loss (default 0 = direction-only)")
    parser.add_argument("--rev-weight", type=float, default=0.0,
                        help="Weight for reversal_risk MSE loss (default 0 = direction-only)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing for CrossEntropyLoss (0=off, 0.05=recommended)")
    parser.add_argument("--subsample", type=int, default=10,
                        help="Row subsample rate (default 10; original script used 5)")
    parser.add_argument("--seq-stride", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=5,
                        help="Run validation every N epochs (default 5)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume from saved model.pt checkpoint")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--chunk-sessions", type=int, default=3,
                        help="Number of sessions per chunk (default 3). "
                             "Lower = less RAM. Minimum 1.")
    args = parser.parse_args()

    if args.seq_len % args.patch_size != 0:
        print(f"ERROR: seq_len ({args.seq_len}) must be divisible by "
              f"patch_size ({args.patch_size})")
        sys.exit(1)

    if args.chunk_sessions < 1:
        print(f"ERROR: --chunk-sessions must be >= 1, got {args.chunk_sessions}")
        sys.exit(1)

    return args


# =============================================================================
# Setup
# =============================================================================

def setup_run(args):
    n_patches = args.seq_len // args.patch_size

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.models_dir / f"run_{run_timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    sys.stdout = _TeeLogger(run_dir / "train.log")
    sys.stderr = sys.stdout
    print(f"Run directory: {run_dir.resolve()}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.set_num_threads(os.cpu_count())
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    return device, run_dir, n_patches


# =============================================================================
# Normalization
# =============================================================================

def compute_normalization(args, train_files, feature_cols, run_dir):
    print(f"\n{'='*80}")
    print("QUANTILE NORMALIZATION (hybrid: per-symbol absolute + pooled ratio)")
    print(f"{'='*80}")
    t0 = time.time()

    q_subsample = max(args.subsample, 50)

    print(f"  Sampling ALL training files ({len(train_files)} files, subsample={q_subsample})...")
    q_feats, q_labels, q_groups = load_file_list(
        args.logs_dir, train_files, feature_cols, LABEL_COLS, q_subsample)

    dir_labels_q = encode_direction(q_labels[:, _IDX_FWD])
    class_counts = np.zeros(3, dtype=np.int64)
    for c in range(3):
        class_counts[c] = int((dir_labels_q == c).sum())
    del dir_labels_q

    n_total = class_counts.sum()
    cw = (n_total / (3.0 * np.maximum(class_counts.astype(np.float32), 1))).tolist()
    print(f"  FLAT={class_counts[0]:,} LONG={class_counts[1]:,} SHORT={class_counts[2]:,}")
    print(f"  Class weights: {cw[0]:.3f} / {cw[1]:.3f} / {cw[2]:.3f}")

    per_symbol_samples = {}
    offset = 0
    for _, symbol, n_rows in q_groups:
        per_symbol_samples.setdefault(symbol, []).append(
            q_feats[offset:offset + n_rows])
        offset += n_rows

    per_symbol_stats = {}
    all_for_pooled = []
    for symbol, arrays in per_symbol_samples.items():
        combined = np.concatenate(arrays)
        per_symbol_stats[symbol] = compute_quantile_stats(combined)
        all_for_pooled.append(combined)
        del combined
    pooled_stats = compute_quantile_stats(np.concatenate(all_for_pooled))
    pooled_stats["class_weights"] = cw
    del all_for_pooled, per_symbol_samples, q_feats, q_labels, q_groups
    gc.collect()

    btc_stats = per_symbol_stats.get("BTC", pooled_stats)

    n_features = len(feature_cols)
    n_target_features = sum(1 for c in feature_cols if not c.startswith("btc_"))

    norm_data = {
        "feature_names": feature_cols,
        "normalization": "quantile_hybrid",
        "seq_len": args.seq_len,
        "patch_size": args.patch_size,
        "n_features": n_features,
        "n_target_features": n_target_features,
        "direction_threshold_bps": DIRECTION_THRESHOLD_BPS,
        "ratio_features": sorted(RATIO_FEATURES),
        "pooled_boundaries": pooled_stats["boundaries"].tolist(),
        "pooled_uniform": pooled_stats["uniform"].tolist(),
        "per_symbol_boundaries": {
            sym: stats["boundaries"].tolist()
            for sym, stats in per_symbol_stats.items()
        },
    }
    norm_path = run_dir / "norm.json"
    with open(norm_path, "w") as f:
        json.dump(norm_data, f, indent=2)
    del norm_data
    print(f"  Saved norm.json -> {norm_path} ({time.time()-t0:.1f}s)  [{_hw()}]")

    return per_symbol_stats, pooled_stats, btc_stats, cw, norm_path


# =============================================================================
# Chunked data loading helpers
# =============================================================================

def partition_files_by_session(train_files, chunk_sessions):
    """Group train files by session, then partition into chunks of N sessions.

    Returns list of lists: [[files_for_chunk_0], [files_for_chunk_1], ...]
    Each chunk contains all files for chunk_sessions consecutive sessions.
    """
    by_session = OrderedDict()
    for session, symbol in train_files:
        by_session.setdefault(session, []).append((session, symbol))

    session_groups = list(by_session.values())
    chunks = []
    for i in range(0, len(session_groups), chunk_sessions):
        chunk_files = []
        for group in session_groups[i:i + chunk_sessions]:
            chunk_files.extend(group)
        chunks.append(chunk_files)
    return chunks


def load_chunk_to_ram(args, chunk_files, feature_cols,
                      per_symbol_stats, pooled_stats, btc_stats,
                      n_target_features, chunk_idx, n_chunks):
    """Load one chunk of sessions, normalize, build dataset, move to shared RAM.

    Same pattern as load_training_data_to_ram() but for a subset of sessions.
    Caller is responsible for del chunk_ram + gc.collect() after training.

    Returns (ram_data, n_sequences).
    """
    print(f"\n  --- Loading chunk {chunk_idx+1}/{n_chunks} ({len(chunk_files)} files) ---")
    t0 = time.time()

    feats, labels, groups = load_file_list(
        args.logs_dir, chunk_files, feature_cols, LABEL_COLS, args.subsample)

    apply_quantile_transform_hybrid(
        feats, groups, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features)

    dataset = TickSequenceDataset(
        feats, labels, args.seq_len, groups, seq_stride=args.seq_stride)
    n_seqs = len(dataset)
    del feats, labels, groups
    gc.collect()

    ram_data = dataset_to_ram(dataset, args.seq_len)
    # dataset freed inside dataset_to_ram
    feat_shape = ram_data["features"].shape
    ram_mb = feat_shape[0] * feat_shape[1] * 4 / 1e6
    print(f"    {n_seqs:,} sequences, features: {feat_shape} ({ram_mb:.0f} MB)  "
          f"({time.time()-t0:.1f}s)  [{_hw()}]")

    return ram_data, n_seqs


# =============================================================================
# Validation data loading
# =============================================================================

def load_validation_data(args, val_files, feature_cols,
                         per_symbol_stats, pooled_stats, btc_stats,
                         n_target_features):
    """Load validation data into RAM as shared-memory tensors.

    Returns val_ram_data dict via dataset_to_ram(). Val data stays in RAM for
    all epochs -- no per-epoch GPU transfer needed beyond individual batches.
    """
    val_ram_data = None
    if val_files:
        print(f"\n  Loading validation set into RAM...  [{_hw()}]")
        val_feats, val_labels, val_groups = load_file_list(
            args.logs_dir, val_files, feature_cols, LABEL_COLS, args.subsample)
        apply_quantile_transform_hybrid(
            val_feats, val_groups, feature_cols,
            per_symbol_stats, pooled_stats, btc_stats, n_target_features)
        val_dataset = TickSequenceDataset(
            val_feats, val_labels, args.seq_len, val_groups,
            seq_stride=args.seq_stride)
        n_val_seqs = len(val_dataset)
        del val_feats, val_labels, val_groups
        gc.collect()
        val_ram_data = dataset_to_ram(val_dataset, args.seq_len)
        # val_dataset freed inside dataset_to_ram
        print(f"  Val set in shared RAM: {n_val_seqs:,} sequences  [{_hw()}]")

    return val_ram_data


# =============================================================================
# Model
# =============================================================================

def build_model(args, n_features, n_patches, cw, estimated_seqs, device):
    """Build model, optimizer, scheduler, scaler.

    Uses estimated_seqs for T_max in CosineAnnealingLR. Since we early stop before
    training completes, T_max being an overestimate is acceptable -- the LR simply
    does not decay all the way to eta_min. We do not rebuild the scheduler after
    epoch 1 to avoid last_epoch accounting complexity.

    estimated_seqs = total_train_files * 500 (heuristic at sub=10, stride=100).

    VRAM probe measures model + one batch only (data lives in RAM, not VRAM).
    """
    print(f"\n{'='*80}")
    print("BUILDING MODEL")
    print(f"{'='*80}")
    model = TradingTransformer(
        n_features=n_features,
        seq_len=args.seq_len,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  TradingTransformer: {n_params:,} params ({n_trainable:,} trainable)")
    print(f"  n_patches={n_patches}, patch_dim={n_features * args.patch_size}, "
          f"n_features={n_features}")

    # VRAM probe: model + 1 batch (data is in RAM, not VRAM)
    if device.type == "cuda":
        peak_gb, total_gb = probe_vram(
            model, args.batch_size, args.seq_len, n_features, device)
        print(f"  VRAM probe (batch={args.batch_size}): "
              f"{peak_gb:.2f}GB peak / {total_gb:.1f}GB total")
        print(f"  NOTE: Data stays in RAM -- VRAM holds model + 1 batch only")
        if peak_gb > total_gb * 0.90:
            print(f"  WARNING: VRAM probe ({peak_gb:.2f}GB) > 90% of total "
                  f"({total_gb:.1f}GB). Consider --batch-size or --d-model.")
        torch.cuda.reset_peak_memory_stats(device)

    if args.resume is not None:
        print(f"\n  Resuming from {args.resume}...")
        ckpt = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded checkpoint (config: {ckpt.get('config', {})})")

    class_weights_t = torch.tensor(cw, dtype=torch.float32, device=device)
    dir_criterion = nn.CrossEntropyLoss(
        weight=class_weights_t, ignore_index=-1,
        label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)

    # T_max is estimated: total_train_files * 500 seqs / batch_size * epochs.
    # Overestimate is fine -- CosineAnnealing with T_max too large just means
    # LR does not fully decay to eta_min before early stopping triggers.
    batches_per_epoch_est = max(1, (estimated_seqs + args.batch_size - 1) // args.batch_size)
    total_steps_est = batches_per_epoch_est * args.epochs
    print(f"\n  Estimated sequences: {estimated_seqs:,} "
          f"(heuristic: ~500 seqs/file at sub={args.subsample})")
    print(f"  Estimated batches/epoch: {batches_per_epoch_est:,}")
    print(f"  T_max (estimated total optimizer steps): {total_steps_est:,}")
    print(f"  Note: T_max is an estimate. CosineAnnealing with T_max too large is safe.")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps_est, eta_min=1e-7)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"  Optimizer: AdamW, LR={args.lr}, weight_decay={args.weight_decay}")
    print(f"  Mixed precision: autocast + GradScaler")
    print(f"  Scheduler: CosineAnnealing, T_max={total_steps_est:,} steps (estimated)")
    print(f"  Early stopping: patience={args.patience} epochs")

    return model, optimizer, scheduler, scaler, dir_criterion


# =============================================================================
# Chunked training loop
# =============================================================================

def train_loop_chunked(model, train_chunks, val_ram_data, args,
                       feature_cols, per_symbol_stats, pooled_stats, btc_stats,
                       n_target_features,
                       optimizer, scheduler, scaler, dir_criterion, device, run_dir):
    """Training loop with chunked streaming.

    Each epoch:
    1. Shuffle chunk order (inter-chunk diversity)
    2. For each chunk: load -> RAM -> prefetch batches -> train -> free
    3. Validate on full val set every --val-every epochs
    4. Check early stopping

    Chunk RAM is allocated and freed within each epoch iteration.
    Val RAM stays resident for all epochs.
    """
    n_chunks = len(train_chunks)
    n_features = len(feature_cols)
    seq_len = args.seq_len

    print(f"\n{'='*80}")
    print("TRAINING (chunked streaming, double-buffered prefetching)")
    print(f"  {n_chunks} chunks x ~{args.chunk_sessions} sessions per chunk")
    print(f"{'='*80}")
    header = (f"  {'Ep':>4} {'TrLoss':>8} {'DirL':>7} "
              f"{'VlLoss':>8} {'VlAcc%':>7} "
              f"{'LR':>10} {'Time':>6} {'Note':>12}")
    print(header)
    print(f"  {'-'*70}")

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    total_sequences_seen = 0
    t_train = time.time()

    vl_total = float("nan")
    vl_acc = float("nan")

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()

        # Shuffle chunk order each epoch for inter-chunk diversity.
        # Within-chunk shuffle is handled by BatchPrefetcher (shuffle=True).
        epoch_chunk_order = list(range(n_chunks))
        np.random.shuffle(epoch_chunk_order)

        # Accumulate losses across all chunks this epoch (weighted by batch count)
        epoch_total_loss = 0.0
        epoch_dir_loss = 0.0
        epoch_n_batches = 0

        for ci in epoch_chunk_order:
            chunk_files = train_chunks[ci]

            # Load this chunk into shared RAM
            chunk_ram, chunk_n_seqs = load_chunk_to_ram(
                args, chunk_files, feature_cols,
                per_symbol_stats, pooled_stats, btc_stats,
                n_target_features, ci, n_chunks)

            # Accumulate actual sequence count once (epoch 1 only to avoid double-counting)
            if epoch == 1:
                total_sequences_seen += chunk_n_seqs

            # Create prefetcher and train on this chunk
            prefetcher = BatchPrefetcher(
                chunk_ram, args.batch_size, seq_len, shuffle=True)

            (tr_total, tr_dir, _, _, _, _, _, _) = train_one_epoch_chunked(
                model, prefetcher, optimizer, scheduler, scaler,
                device, dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)

            # Accumulate losses weighted by number of batches in this chunk
            chunk_n_batches = max(1, (chunk_n_seqs + args.batch_size - 1) // args.batch_size)
            epoch_total_loss += tr_total * chunk_n_batches
            epoch_dir_loss += tr_dir * chunk_n_batches
            epoch_n_batches += chunk_n_batches

            # Free chunk RAM before loading next chunk
            del chunk_ram, prefetcher
            gc.collect()

        # Average losses across all chunks
        tr_total = epoch_total_loss / max(epoch_n_batches, 1)
        tr_dir = epoch_dir_loss / max(epoch_n_batches, 1)

        hw_status = _hw()
        if device.type == "cuda":
            peak_vram = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            hw_status += f" | peakVRAM: {peak_vram:.1f}GB"

        # Validation: data stays in RAM -- evaluate_chunked streams batches
        # from shared RAM to GPU on demand. No persistent VRAM allocation.
        is_val_epoch = (epoch % args.val_every == 0) or (epoch == 1)
        if is_val_epoch:
            if val_ram_data is None:
                vl_total, vl_acc = float("nan"), float("nan")
            else:
                (vl_total, _, _, _, _, _, _, _, vl_acc, _, _) = evaluate_chunked(
                    model, val_ram_data, args.batch_size, seq_len, device,
                    dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)
                # evaluate_chunked calls torch.cuda.empty_cache() internally

        note = ""
        if is_val_epoch and vl_acc > best_val_acc:
            best_val_acc, best_epoch = vl_acc, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            note = "*** best"
            ckpt_data = {
                "model_state_dict": best_state,
                "config": {
                    "n_features": n_features,
                    "seq_len": args.seq_len,
                    "patch_size": args.patch_size,
                    "d_model": args.d_model,
                    "n_heads": args.n_heads,
                    "n_layers": args.n_layers,
                    "d_ff": args.d_ff,
                    "dropout": args.dropout,
                },
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
            }
            torch.save(ckpt_data, str(run_dir / "model.pt"))
        elif is_val_epoch:
            patience_counter += 1
            note = f"pat {patience_counter}/{args.patience}"

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t_ep
        print(f"  {epoch:>4} {tr_total:>8.4f} {tr_dir:>7.4f} "
              f"{vl_total:>8.4f} {vl_acc*100:>7.2f} "
              f"{lr_now:>10.2e} {elapsed:>5.1f}s "
              f"{note:>12}  [{hw_status}]")

        if is_val_epoch and patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    train_time = time.time() - t_train
    print(f"\n  Training complete: {train_time:.1f}s ({train_time/60:.1f}min)")
    print(f"  Best epoch: {best_epoch}, Val accuracy: {best_val_acc*100:.2f}%")

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_acc, best_epoch, train_time, best_state, total_sequences_seen


# =============================================================================
# Test evaluation
# =============================================================================

def evaluate_test_sessions(model, test_files, args, feature_cols,
                            per_symbol_stats, pooled_stats, btc_stats,
                            n_target_features, dir_criterion, device):
    print(f"\n{'='*80}")
    print("TEST EVALUATION")
    print(f"{'='*80}")

    test_by_session = {}
    for session, symbol in test_files:
        session_dir = SESSIONS_MAP.get(session)
        if session_dir is None:
            continue
        if (args.logs_dir / session_dir / f"research_{symbol}.csv.gz").exists():
            test_by_session.setdefault(session, []).append((session, symbol))

    all_test_results = {}
    te_acc = float("nan")
    auc_results = {}
    threshold_results = []
    n_test_sequences = 0

    for test_session in sorted(test_by_session.keys()):
        test_session_files = test_by_session[test_session]
        print(f"\n  --- Test on {test_session} ({len(test_session_files)} symbols) ---")

        test_feats, test_labels, test_groups = load_file_list(
            args.logs_dir, test_session_files, feature_cols, LABEL_COLS, args.subsample)
        apply_quantile_transform_hybrid(
            test_feats, test_groups, feature_cols,
            per_symbol_stats, pooled_stats, btc_stats, n_target_features)
        test_dataset = TickSequenceDataset(
            test_feats, test_labels, args.seq_len, test_groups,
            seq_stride=args.seq_stride)
        test_raw_bps = test_dataset.get_sequence_raw_bps()
        del test_feats, test_labels, test_groups
        gc.collect()

        test_ram = dataset_to_ram(test_dataset, args.seq_len)
        # test_dataset freed inside dataset_to_ram

        (s_total, s_dir,
         s_long_mag, s_short_mag,
         s_long_ttp, s_short_ttp,
         s_long_rev, s_short_rev,
         s_acc, s_probs, s_labels_np) = evaluate_chunked(
            model, test_ram, args.batch_size, args.seq_len, device,
            dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)

        del test_ram
        gc.collect()

        n_seqs = len(s_labels_np)
        print(f"  Test accuracy: {s_acc*100:.2f}%")
        print(f"  Test loss:     {s_total:.4f} (dir={s_dir:.4f})")
        print(f"  Sequences:     {n_seqs:,}")

        s_threshold = analyze_direction_results(s_probs, s_labels_np, test_raw_bps)

        s_auc = {}
        for c, name in {0: "FLAT", 1: "LONG", 2: "SHORT"}.items():
            try:
                valid = s_labels_np >= 0
                s_auc[name] = round(float(
                    roc_auc_score(
                        (s_labels_np[valid] == c).astype(int),
                        s_probs[valid, c])), 6)
            except ValueError:
                s_auc[name] = None
        print(f"  Per-class AUC: {s_auc}")

        all_test_results[test_session] = {
            "accuracy": round(s_acc, 6),
            "loss": round(s_total, 4),
            "auc": s_auc,
            "confidence_analysis": s_threshold,
            "n_sequences": n_seqs,
        }

        te_acc = s_acc
        auc_results = s_auc
        threshold_results = s_threshold
        n_test_sequences = n_seqs

    if not test_by_session:
        print("  WARNING: No test files found. Skipping.")

    return all_test_results, te_acc, auc_results, threshold_results, n_test_sequences


# =============================================================================
# Save results
# =============================================================================

def save_results(run_dir, norm_path, best_epoch, best_val_acc, te_acc,
                 auc_results, threshold_results, all_test_results, train_time,
                 n_train_sequences, n_test_sequences, args, n_features,
                 best_state, n_chunks):
    print(f"\n{'='*80}")
    print("SAVING")
    print(f"{'='*80}")
    if best_state is not None:
        print(f"  model.pt saved  -> {run_dir / 'model.pt'} (best epoch = {best_epoch})")
    else:
        print(f"  WARNING: no model.pt saved (validation never improved)")
    print(f"  norm.json saved -> {norm_path}")
    print(f"  Run directory:     {run_dir.resolve()}")

    results = {
        "best_epoch": best_epoch,
        "best_val_acc": (round(best_val_acc, 6)
                         if not np.isnan(best_val_acc) else None),
        "test_acc": (round(te_acc, 6) if not np.isnan(te_acc) else None),
        "per_class_auc": auc_results,
        "confidence_analysis": threshold_results,
        "test_per_session": all_test_results,
        "train_time_s": round(train_time, 1),
        "n_sequences_train": n_train_sequences,
        "n_sequences_test": n_test_sequences,
        "config": {
            "n_features": n_features,
            "seq_len": args.seq_len,
            "patch_size": args.patch_size,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "subsample": args.subsample,
            "seq_stride": args.seq_stride,
            "mag_weight": args.mag_weight,
            "ttp_weight": args.ttp_weight,
            "rev_weight": args.rev_weight,
            "chunk_sessions": args.chunk_sessions,
            "n_chunks": n_chunks,
        },
    }
    results_path = run_dir / "train_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved train_results.json -> {results_path}")

    val_str = (f"{best_val_acc*100:.2f}%" if not np.isnan(best_val_acc) else "n/a")
    print(f"\n{'='*80}")
    test_parts = [f"{s}: {r['accuracy']*100:.2f}% AUC={r['auc']}"
                  for s, r in sorted(all_test_results.items())]
    print(f"DONE -- Val: {val_str}, {', '.join(test_parts) or 'no test'}, "
          f"Time: {train_time/60:.1f}min")
    print(f"{'='*80}")


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    device, run_dir, n_patches = setup_run(args)

    train_files, val_files, test_files = build_file_lists(args.logs_dir)

    if not train_files:
        print("ERROR: No training files found. Check --logs-dir and sessions.json.")
        sys.exit(1)

    _disc_session, _disc_symbol = train_files[0]
    feature_cols = discover_features(
        args.logs_dir, SESSIONS_MAP[_disc_session], _disc_symbol)
    n_features = len(feature_cols)
    n_target_features = sum(1 for c in feature_cols if not c.startswith("btc_"))

    # Partition training files into RAM-fitting chunks
    train_chunks = partition_files_by_session(train_files, args.chunk_sessions)
    n_chunks = len(train_chunks)
    total_train_files = sum(len(c) for c in train_chunks)
    sessions_per_chunk = [sorted(set(s for s, _ in c)) for c in train_chunks]

    # Estimate total sequences for scheduler T_max.
    # ~500 seqs per file at sub=10, stride=100 is a conservative heuristic.
    # Overestimate is safe: CosineAnnealing with T_max too large simply does not
    # decay fully to eta_min -- early stopping fires before that anyway.
    estimated_seqs = total_train_files * 500

    print("=" * 80)
    print("CHUNKED STREAMING TradingTransformer Training")
    print(f"  {n_chunks} chunks x ~{args.chunk_sessions} sessions per chunk")
    print("=" * 80)
    for i, (chunk, sessions) in enumerate(zip(train_chunks, sessions_per_chunk)):
        print(f"    Chunk {i}: sessions={sessions} ({len(chunk)} files)")
    for k, v in [
        ("Device", device),
        ("Training mode", f"CHUNKED STREAMING -- {n_chunks} chunks, "
                          f"{args.chunk_sessions} sessions/chunk"),
        ("Train files", f"{total_train_files} files total"),
        ("Val session", "S7 (loaded once, stays in RAM)"),
        ("Test session", "S8 (loaded per-session, freed after eval)"),
        ("Features", f"{n_features} ({n_target_features} target + "
                     f"{n_features - n_target_features} btc)"),
        ("Seq len", args.seq_len),
        ("d_model", args.d_model),
        ("n_heads", args.n_heads),
        ("n_layers", args.n_layers),
        ("d_ff", args.d_ff),
        ("Batch size", args.batch_size),
        ("LR", args.lr),
        ("Epochs", args.epochs),
        ("Patience", args.patience),
        ("Subsample", args.subsample),
        ("Seq stride", args.seq_stride),
        ("Mag / TTP / Rev weights",
         f"{args.mag_weight} / {args.ttp_weight} / {args.rev_weight}"),
        ("Estimated seqs (T_max heuristic)", estimated_seqs),
    ]:
        print(f"  {k + ':':40s} {v}")
    print(f"  [{_hw()}]")

    # ================================================================
    # 1. QUANTILE STATS (streams through ALL train files once)
    # ================================================================

    per_symbol_stats, pooled_stats, btc_stats, cw, norm_path = compute_normalization(
        args, train_files, feature_cols, run_dir)

    # ================================================================
    # 2. PRELOAD VALIDATION SET INTO SHARED RAM (stays for all epochs)
    # ================================================================

    val_ram_data = load_validation_data(
        args, val_files, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features)

    # ================================================================
    # 3. BUILD MODEL
    # ================================================================

    model, optimizer, scheduler, scaler, dir_criterion = build_model(
        args, n_features, n_patches, cw, estimated_seqs, device)

    # ================================================================
    # 4. CHUNKED TRAINING LOOP
    # ================================================================

    best_val_acc, best_epoch, train_time, best_state, actual_n_train_seqs = train_loop_chunked(
        model, train_chunks, val_ram_data, args,
        feature_cols, per_symbol_stats, pooled_stats, btc_stats,
        n_target_features,
        optimizer, scheduler, scaler, dir_criterion, device, run_dir)

    # Free val RAM after training completes
    del val_ram_data
    gc.collect()

    # ================================================================
    # 5. TEST EVALUATION
    # ================================================================

    all_test_results, te_acc, auc_results, threshold_results, n_test_sequences = \
        evaluate_test_sessions(
            model, test_files, args, feature_cols,
            per_symbol_stats, pooled_stats, btc_stats, n_target_features,
            dir_criterion, device)

    # ================================================================
    # 6. SAVE RESULTS
    # ================================================================

    save_results(
        run_dir, norm_path, best_epoch, best_val_acc, te_acc,
        auc_results, threshold_results, all_test_results, train_time,
        actual_n_train_seqs, n_test_sequences, args, n_features, best_state, n_chunks)


if __name__ == "__main__":
    main()
