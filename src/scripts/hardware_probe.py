#!/usr/bin/env python3
"""
Probe script: measure RAM and VRAM for loading all S1-S5 combined at subsample=12,
batch=2048, seq_len=3000, seq_stride=100, patch_size=60, n_features=96.

Measurements printed at every stage:
  - RAM after decompression (all files loaded into numpy arrays in RAM)
  - RAM after assembly (contiguous feature + label arrays)
  - RAM after Dataset construction (CPU tensors)
  - VRAM after dataset_to_gpu transfer
  - Peak VRAM after forward+backward pass at batch=2048
  - Final RAM after cleanup

IMPORTANT: This script imports directly from transformer.py using sys.path
so all helper functions (load_file_list, discover_features, TickSequenceDataset,
dataset_to_gpu, TradingTransformer, probe_vram) are reused exactly as they appear
in the shared library module.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Add training script directory to path so we can import from train_transformer
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path("/home/mason/Desktop/Trading/perps_binance")
SCRIPTS_ML = PROJECT_ROOT / "scripts" / "ML"
sys.path.insert(0, str(SCRIPTS_ML))
sys.path.insert(0, str(PROJECT_ROOT))

# Change cwd so relative paths in train_transformer (e.g. config/sessions.json) resolve
os.chdir(str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Import from training script
# ---------------------------------------------------------------------------
from transformer import (  # noqa: E402
    LABEL_COLS,
    SESSIONS_MAP,
    TRAIN_SESSIONS,
    TradingTransformer,
    TickSequenceDataset,
    build_file_lists,
    dataset_to_gpu,
    discover_features,
    load_file_list,
    probe_vram,
    _hw,
)

# ---------------------------------------------------------------------------
# RAM measurement helper
# ---------------------------------------------------------------------------

def ram_gb() -> float:
    """Current RSS in GB via /proc/self/status (portable on Linux)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1_048_576
    except Exception:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        pass
    return -1.0


def vram_allocated_gb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.memory_allocated(device) / 1024 ** 3


def peak_vram_gb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3


def total_vram_gb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.get_device_properties(device).total_memory / 1024 ** 3


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SUBSAMPLE = 5
SEQ_LEN = 3000
SEQ_STRIDE = 100
PATCH_SIZE = 60
BATCH_SIZE = 2048
# Model hyperparams matching train_transformer.py defaults
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
D_FF = 512
DROPOUT = 0.1

LOGS_DIR = PROJECT_ROOT / "logs"

assert SEQ_LEN % PATCH_SIZE == 0, "seq_len must be divisible by patch_size"


# ---------------------------------------------------------------------------
# Main probe
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("PROBE: Combined S1-S5 RAM + VRAM measurement")
    print("=" * 72)
    print(f"  subsample={SUBSAMPLE}, seq_len={SEQ_LEN}, seq_stride={SEQ_STRIDE}")
    print(f"  patch_size={PATCH_SIZE}, batch_size={BATCH_SIZE}")
    print(f"  device={device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(device)}")
        print(f"  VRAM total: {total_vram_gb(device):.2f} GB")
    print(f"  [{_hw()}]")

    # -----------------------------------------------------------------------
    # Step 1: Discover files and features
    # -----------------------------------------------------------------------
    print(f"\n[STEP 1] Discover files and features")
    train_files, val_files, test_files = build_file_lists(LOGS_DIR)

    # All train files across S1-S6 in one flat list (override TRAIN_SESSIONS for probe)
    probe_sessions = ["S1", "S2", "S3", "S4", "S5"]
    all_train_files = []
    all_files = train_files + val_files  # S6 is normally val, include it for this probe
    for session in probe_sessions:
        session_files = [(s, sym) for s, sym in all_files if s == session]
        all_train_files.extend(session_files)
    print(f"  Total train files (S1-S6): {len(all_train_files)}")

    # Discover features from first file (identical schema across sessions)
    _disc_session, _disc_symbol = train_files[0]
    feature_cols = discover_features(
        LOGS_DIR, SESSIONS_MAP[_disc_session], _disc_symbol)
    n_features = len(feature_cols)
    n_target_features = sum(1 for c in feature_cols if not c.startswith("btc_"))
    n_btc_features = n_features - n_target_features
    print(f"  Features: {n_features} ({n_target_features} target + {n_btc_features} btc)")
    print(f"  [{_hw()}]")
    print(f"  RAM before load: {ram_gb():.2f} GB")

    # -----------------------------------------------------------------------
    # Step 2: Load all 5 sessions combined into RAM
    # -----------------------------------------------------------------------
    print(f"\n[STEP 2] Load ALL S1-S5 files ({len(all_train_files)} files, "
          f"subsample={SUBSAMPLE})")
    t0 = time.time()
    features, labels, groups = load_file_list(
        LOGS_DIR, all_train_files, feature_cols, LABEL_COLS, SUBSAMPLE)
    t_load = time.time() - t0
    total_rows = features.shape[0]
    ram_after_load = ram_gb()
    feat_bytes = features.nbytes
    lbl_bytes = labels.nbytes
    print(f"\n  Load time: {t_load:.1f}s")
    print(f"  Total rows loaded: {total_rows:,}")
    print(f"  Features array: {features.shape} -> {feat_bytes / 1e9:.3f} GB")
    print(f"  Labels array:   {labels.shape} -> {lbl_bytes / 1e9:.3f} GB")
    print(f"  RAM after load (assembly): {ram_after_load:.2f} GB  [{_hw()}]")

    # -----------------------------------------------------------------------
    # Step 3: Build TickSequenceDataset (numpy -> CPU tensors)
    # -----------------------------------------------------------------------
    print(f"\n[STEP 3] Build TickSequenceDataset (seq_len={SEQ_LEN}, "
          f"stride={SEQ_STRIDE})")
    t0 = time.time()
    dataset = TickSequenceDataset(
        features, labels, SEQ_LEN, groups, seq_stride=SEQ_STRIDE)
    t_ds = time.time() - t0
    del features, labels, groups
    gc.collect()
    n_seqs = len(dataset)
    ram_after_ds = ram_gb()
    # Compute CPU tensor memory breakdown
    # features: (total_rows, n_features) float32
    # dir_labels: (total_rows,) int64
    # 6 regression label tensors: (total_rows,) float32 each
    # valid_indices: (n_seqs,) int64
    feat_tensor_gb = dataset.features.numel() * 4 / 1e9
    dir_lbl_gb = dataset.dir_labels.numel() * 8 / 1e9  # int64 = 8 bytes
    reg_lbl_gb = (dataset.long_mag_labels.numel() * 4 / 1e9) * 6
    vi_gb = dataset.valid_indices.nbytes / 1e9
    print(f"  Dataset build time: {t_ds:.1f}s")
    print(f"  Sequences: {n_seqs:,}")
    print(f"  CPU tensor breakdown:")
    print(f"    features: {feat_tensor_gb:.3f} GB")
    print(f"    dir_labels (int64): {dir_lbl_gb:.3f} GB")
    print(f"    6x regression labels: {reg_lbl_gb:.3f} GB")
    print(f"    valid_indices: {vi_gb:.3f} GB")
    print(f"  RAM after Dataset: {ram_after_ds:.2f} GB  [{_hw()}]")

    # -----------------------------------------------------------------------
    # Step 4: Transfer to GPU
    # -----------------------------------------------------------------------
    print(f"\n[STEP 4] Transfer dataset to GPU")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    gpu_data = dataset_to_gpu(dataset, device, SEQ_LEN)
    t_gpu = time.time() - t0
    del dataset
    gc.collect()
    ram_after_gpu = ram_gb()
    vram_after_gpu = vram_allocated_gb(device)
    peak_after_gpu = peak_vram_gb(device)

    # Compute expected VRAM for gpu_data tensors
    # features_gpu: (total_rows, n_features) float32
    # valid_indices: (n_seqs,) int64 — replaces old seq_idx (saves ~2.28 GB)
    # dir_labels: (n_seqs,) int64
    # 6 regression labels: (n_seqs,) float32 each
    feat_gpu_gb = gpu_data["features"].numel() * 4 / 1e9
    vi_gb = gpu_data["valid_indices"].numel() * 8 / 1e9  # int64, tiny
    dir_lbl_gpu_gb = gpu_data["dir_labels"].numel() * 8 / 1e9
    reg_lbl_gpu_gb = (gpu_data["long_mag"].numel() * 4 / 1e9) * 6
    print(f"  Transfer time: {t_gpu:.1f}s")
    print(f"  VRAM breakdown (expected):")
    print(f"    features_gpu ({gpu_data['features'].shape}): {feat_gpu_gb:.3f} GB")
    print(f"    valid_indices ({gpu_data['valid_indices'].shape}): {vi_gb:.6f} GB  (was ~2.28 GB as seq_idx)")
    print(f"    dir_labels: {dir_lbl_gpu_gb:.3f} GB")
    print(f"    6x reg labels: {reg_lbl_gpu_gb:.3f} GB")
    print(f"    Total expected: {feat_gpu_gb + vi_gb + dir_lbl_gpu_gb + reg_lbl_gpu_gb:.3f} GB")
    print(f"  VRAM allocated after transfer: {vram_after_gpu:.3f} GB")
    print(f"  Peak VRAM so far: {peak_after_gpu:.3f} GB")
    print(f"  RAM after GPU transfer: {ram_after_gpu:.2f} GB  [{_hw()}]")

    # -----------------------------------------------------------------------
    # Step 5: Build model and run probe_vram at batch=2048
    # -----------------------------------------------------------------------
    print(f"\n[STEP 5] Build model + forward+backward probe (batch={BATCH_SIZE})")
    model = TradingTransformer(
        n_features=n_features,
        seq_len=SEQ_LEN,
        patch_size=PATCH_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    vram_with_model = vram_allocated_gb(device)
    model_vram_gb = vram_with_model - vram_after_gpu
    print(f"  VRAM after model load: {vram_with_model:.3f} GB "
          f"(model weights: {model_vram_gb:.3f} GB)")

    # Reset peak stats to measure only the forward+backward pass
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Use probe_vram which runs forward+backward with autocast at given batch size
    peak_fwd_bwd_gb, total_vram = probe_vram(
        model, BATCH_SIZE, SEQ_LEN, n_features, device)

    ram_final = ram_gb()
    vram_final = vram_allocated_gb(device)

    print(f"\n  Peak VRAM (forward+backward at batch={BATCH_SIZE}): "
          f"{peak_fwd_bwd_gb:.3f} GB  (total GPU: {total_vram:.2f} GB)")
    print(f"  VRAM after cleanup: {vram_final:.3f} GB")
    print(f"  RAM after cleanup: {ram_final:.2f} GB")
    print(f"  [{_hw()}]")

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------
    print(f"\n[CLEANUP]")
    for key in list(gpu_data.keys()):
        t = gpu_data[key]
        if isinstance(t, torch.Tensor):
            del t
    del gpu_data, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ram_cleaned = ram_gb()
    vram_cleaned = vram_allocated_gb(device)
    print(f"  RAM after full cleanup: {ram_cleaned:.2f} GB")
    print(f"  VRAM after full cleanup: {vram_cleaned:.3f} GB")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*72}")
    print("SUMMARY")
    print(f"{'='*72}")
    print(f"  Sessions:           S1-S5 combined ({len(all_train_files)} files)")
    print(f"  Features:           {n_features} ({n_target_features} target + {n_btc_features} btc)")
    print(f"  Total rows:         {total_rows:,}")
    print(f"  Sequences:          {n_seqs:,}")
    print(f"  Subsample:          {SUBSAMPLE}")
    print(f"  seq_len:            {SEQ_LEN}")
    print(f"  seq_stride:         {SEQ_STRIDE}")
    print()
    print(f"  RAM after load:     {ram_after_load:.2f} GB")
    print(f"  RAM after Dataset:  {ram_after_ds:.2f} GB")
    print(f"  RAM after GPU xfer: {ram_after_gpu:.2f} GB")
    print(f"  RAM final:          {ram_final:.2f} GB")
    print()
    print(f"  VRAM (data only):   {vram_after_gpu:.3f} GB")
    print(f"  VRAM (+model):      {vram_with_model:.3f} GB")
    print(f"  VRAM peak (fwd+bwd, batch={BATCH_SIZE}): {peak_fwd_bwd_gb:.3f} GB")
    print(f"  VRAM total available: {total_vram:.2f} GB")
    headroom = total_vram - peak_fwd_bwd_gb
    print(f"  Headroom:           {headroom:.2f} GB")
    if headroom < 2.0:
        print(f"  WARNING: headroom < 2 GB -- reduce batch_size or d_model")
    else:
        print(f"  OK: >= 2 GB headroom at batch={BATCH_SIZE}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
