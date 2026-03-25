#!/usr/bin/env python3
"""Combined-session Transformer training (no session rotation).

ALL sessions training data is loaded into a single flat dataset, transferred to VRAM
once, and kept resident for all epochs.  There is no session rotation, no prefetch
thread, and no VRAM drop between epochs.  This is the simplest possible training
loop: one pass through all shuffled sequences per epoch.

Architecture / Labels / Normalization: identical to train_transformer.py.

Train/Val/Test split:
    Train: S1-S5 combined  (171 files, subsample=10 default)
    Val:   S6 (loaded on-demand each epoch, freed after eval)
    Test:  S7 (loaded once at the end, freed after eval)

VRAM budget (measured):
    Combined S1-S5 @ subsample=10: 95,430 sequences
    Peak at batch=2048: 11.4 GB  (4.1 GB headroom on 15.9 GB)

RAM budget (measured):
    Peak during load: 20.3 GB  (10.4 GB headroom on 30.7 GB)

Usage:
    python3 -u scripts/ML/train_transformer_combined.py --device cuda

Output artifacts:
    models/transformer_combined/run_YYYYMMDD_HHMMSS/model.pt
    models/transformer_combined/run_YYYYMMDD_HHMMSS/norm.json
    models/transformer_combined/run_YYYYMMDD_HHMMSS/train.log
    models/transformer_combined/run_YYYYMMDD_HHMMSS/train_results.json
"""

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

# All shared code imported from transformer — no duplication.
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
    dataset_to_gpu,
    TradingTransformer,
    train_one_step,
    evaluate,
    probe_vram,
    analyze_direction_results,
    _hw,
    _TeeLogger,
)

assert len(RAW_FEATURES) == 50, f"Expected 50 RAW_FEATURES, got {len(RAW_FEATURES)}"


def dataset_to_gpu_nondestructive(dataset, device, seq_len):
    """Copy a TickSequenceDataset to GPU WITHOUT destroying the CPU tensors.

    Same as dataset_to_gpu but keeps the dataset intact in RAM so it can be
    reused across multiple val evaluations.

    Stores only valid_indices (n_seqs,) on GPU (~0.8 MB) instead of the full
    (n_seqs, seq_len) seq_idx tensor (~2.28 GB for 95K seqs at seq_len=3000).
    train_one_step and evaluate compute the (B, seq_len) gather index on-the-fly
    per batch — ephemeral, no persistent VRAM cost.
    """
    valid_indices_gpu = torch.from_numpy(dataset.valid_indices).to(device)  # (n_seqs,)
    label_idx_cpu = dataset.valid_indices + seq_len - 1                     # (n_seqs,) numpy

    return {
        "features": dataset.features.to(device),
        "valid_indices": valid_indices_gpu,   # (n_seqs,) int64 — ~0.8 MB vs 2.28 GB
        "seq_len": seq_len,                   # integer, used in on-the-fly idx expansion
        "dir_labels": dataset.dir_labels[label_idx_cpu].to(device),
        "long_mag": dataset.long_mag_labels[label_idx_cpu].to(device),
        "short_mag": dataset.short_mag_labels[label_idx_cpu].to(device),
        "long_ttp": dataset.long_ttp_labels[label_idx_cpu].to(device),
        "short_ttp": dataset.short_ttp_labels[label_idx_cpu].to(device),
        "long_rev": dataset.long_rev_labels[label_idx_cpu].to(device),
        "short_rev": dataset.short_rev_labels[label_idx_cpu].to(device),
        "raw_bps": dataset.raw_bps[label_idx_cpu].numpy(),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combined-session Transformer training (no session rotation)")
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    parser.add_argument("--models-dir", type=Path,
                        default=Path("models/transformer_combined"))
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
    # Direction-only loss proven best — aux weights default to 0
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
    args = parser.parse_args()

    # ── Validate ──
    if args.seq_len % args.patch_size != 0:
        print(f"ERROR: seq_len ({args.seq_len}) must be divisible by "
              f"patch_size ({args.patch_size})")
        sys.exit(1)

    return args


def setup_run(args):
    n_patches = args.seq_len // args.patch_size

    # ── Setup: timestamped run directory ──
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


def compute_normalization(args, train_files, feature_cols, run_dir):
    print(f"\n{'='*80}")
    print("QUANTILE NORMALIZATION (hybrid: per-symbol absolute + pooled ratio)")
    print(f"{'='*80}")
    t0 = time.time()

    # Use a heavily subsampled rate for quantile fitting to stay within RAM budget.
    # At q_subsample=50 the full S1-S5 fits comfortably in RAM for stat fitting.
    q_subsample = max(args.subsample, 50)

    print(f"  Sampling ALL S1-S5 ({len(train_files)} files, subsample={q_subsample})...")
    q_feats, q_labels, q_groups = load_file_list(
        args.logs_dir, train_files, feature_cols, LABEL_COLS, q_subsample)

    # Class distribution for weighted loss
    dir_labels_q = encode_direction(q_labels[:, _IDX_FWD])
    class_counts = np.zeros(3, dtype=np.int64)
    for c in range(3):
        class_counts[c] = int((dir_labels_q == c).sum())
    del dir_labels_q

    n_total = class_counts.sum()
    cw = (n_total / (3.0 * np.maximum(class_counts.astype(np.float32), 1))).tolist()
    print(f"  FLAT={class_counts[0]:,} LONG={class_counts[1]:,} SHORT={class_counts[2]:,}")
    print(f"  Class weights: {cw[0]:.3f} / {cw[1]:.3f} / {cw[2]:.3f}")

    # Per-symbol stats: collect each symbol's rows from the combined groups array.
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


def load_and_transfer_training_data(args, train_files, feature_cols,
                                    per_symbol_stats, pooled_stats, btc_stats,
                                    n_target_features, device):
    print(f"\n{'='*80}")
    print("LOADING ALL TRAINING DATA (S1-S5 combined, single pass)")
    print(f"{'='*80}")
    t_load = time.time()

    train_feats, train_labels, train_groups = load_file_list(
        args.logs_dir, train_files, feature_cols, LABEL_COLS, args.subsample)

    print(f"  Applying hybrid quantile normalization...  [{_hw()}]")
    apply_quantile_transform_hybrid(
        train_feats, train_groups, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features)

    print(f"  Building TickSequenceDataset...  [{_hw()}]")
    train_dataset = TickSequenceDataset(
        train_feats, train_labels, args.seq_len, train_groups,
        seq_stride=args.seq_stride)
    n_train_sequences = len(train_dataset)
    del train_feats, train_labels, train_groups
    gc.collect()
    print(f"  {n_train_sequences:,} sequences  [{_hw()}]")

    print(f"\n{'='*80}")
    print("TRANSFERRING TRAINING DATA TO VRAM (permanent for all epochs)")
    print(f"{'='*80}")

    train_gpu = dataset_to_gpu(train_dataset, device, args.seq_len)
    # train_dataset is freed inside dataset_to_gpu
    vram_after_data = None
    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_after_data = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM after data transfer: {vram_after_data:.2f} GB  [{_hw()}]")
    print(f"  Load + transfer complete: {time.time()-t_load:.1f}s")

    return train_gpu, n_train_sequences, vram_after_data


def load_validation_data(args, val_files, feature_cols,
                         per_symbol_stats, pooled_stats, btc_stats,
                         n_target_features):
    # After training data goes to VRAM, RAM is ~8 GB. S6 val data fits
    # comfortably in the remaining ~22 GB. Load once, normalize once,
    # keep the CPU dataset in RAM. Only the GPU transfer happens per val epoch.
    val_dataset_cached = None
    if val_files:
        print(f"\n  Loading validation set (S6) into RAM...  [{_hw()}]")
        val_feats, val_labels, val_groups = load_file_list(
            args.logs_dir, val_files, feature_cols, LABEL_COLS, args.subsample)
        apply_quantile_transform_hybrid(
            val_feats, val_groups, feature_cols,
            per_symbol_stats, pooled_stats, btc_stats, n_target_features)
        val_dataset_cached = TickSequenceDataset(
            val_feats, val_labels, args.seq_len, val_groups,
            seq_stride=args.seq_stride)
        n_val_seqs = len(val_dataset_cached)
        del val_feats, val_labels, val_groups
        gc.collect()
        print(f"  Val set cached in RAM: {n_val_seqs:,} sequences  [{_hw()}]")

    return val_dataset_cached


def build_model(args, n_features, n_patches, cw, n_train_sequences, device,
                vram_after_data=None):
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

    # VRAM probe before committing to batch size
    if device.type == "cuda":
        peak_gb, total_gb = probe_vram(
            model, args.batch_size, args.seq_len, n_features, device)
        print(f"  VRAM probe (batch={args.batch_size}): "
              f"{peak_gb:.2f}GB peak / {total_gb:.1f}GB total "
              f"(data already at {vram_after_data:.2f}GB)")
        combined_gb = vram_after_data + peak_gb
        if combined_gb > total_gb * 0.90:
            print(f"  WARNING: estimated combined VRAM ({combined_gb:.2f}GB) > 90% of "
                  f"total ({total_gb:.1f}GB). Consider --batch-size or --d-model.")
        torch.cuda.reset_peak_memory_stats(device)

    # Resume from checkpoint
    if args.resume is not None:
        print(f"\n  Resuming from {args.resume}...")
        ckpt = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded checkpoint (config: {ckpt.get('config', {})})")

    # Class-weighted CrossEntropyLoss
    class_weights_t = torch.tensor(cw, dtype=torch.float32, device=device)
    dir_criterion = nn.CrossEntropyLoss(
        weight=class_weights_t, ignore_index=-1,
        label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)

    # T_max: total optimizer steps across all epochs.
    # 1 epoch = ceil(n_train_sequences / batch_size) batches.
    batches_per_epoch = max(1, (n_train_sequences + args.batch_size - 1) // args.batch_size)
    total_steps = batches_per_epoch * args.epochs
    print(f"\n  Sequences: {n_train_sequences:,}")
    print(f"  Batches per epoch: {batches_per_epoch:,}")
    print(f"  T_max (total optimizer steps): {total_steps:,}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-7)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"  Optimizer: AdamW, LR={args.lr}, weight_decay={args.weight_decay}")
    print(f"  Mixed precision: autocast + GradScaler")
    print(f"  Scheduler: CosineAnnealing, T_max={total_steps:,} optimizer steps")
    print(f"  Early stopping: patience={args.patience} epochs")

    return model, optimizer, scheduler, scaler, dir_criterion


def train_loop(model, train_gpu, val_dataset_cached, args, optimizer, scheduler,
               scaler, dir_criterion, device, run_dir):
    n_features = train_gpu["features"].shape[1]

    print(f"\n{'='*80}")
    print("TRAINING (combined, no rotation — data stays on VRAM)")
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
    t_train = time.time()

    vl_total = float("nan")
    vl_acc = float("nan")

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()

        # One full pass through all shuffled training sequences.
        # train_one_step shuffles internally via torch.randperm on GPU.
        (tr_total, tr_dir, _, _, _, _, _, _) = train_one_step(
            model, train_gpu, args.batch_size, optimizer, scheduler, scaler,
            device, dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)

        hw_status = _hw()
        if device.type == "cuda":
            peak_vram = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            hw_status += f" | peakVRAM: {peak_vram:.1f}GB"

        # Validation: transfer cached val dataset to VRAM, evaluate, free VRAM.
        # Val data stays in RAM (loaded once before training). Only GPU transfer per eval.
        is_val_epoch = (epoch % args.val_every == 0) or (epoch == 1)
        if is_val_epoch:
            if val_dataset_cached is None:
                vl_total, vl_acc = float("nan"), float("nan")
            else:
                val_gpu = dataset_to_gpu_nondestructive(val_dataset_cached, device, args.seq_len)

                vl_total, _, _, _, _, _, _, _, vl_acc, _, _ = evaluate(
                    model, val_gpu, args.batch_size, device,
                    dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)
                del val_gpu
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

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

    # Restore best weights; free persistent training VRAM
    if best_state is not None:
        model.load_state_dict(best_state)
    del train_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_acc, best_epoch, train_time, best_state


def evaluate_test_sessions(model, test_files, args, feature_cols,
                           per_symbol_stats, pooled_stats, btc_stats,
                           n_target_features, dir_criterion, device):
    print(f"\n{'='*80}")
    print("TEST EVALUATION")
    print(f"{'='*80}")

    # Group test files by session for separate evaluation
    test_by_session = {}
    for session, symbol in test_files:
        session_dir = SESSIONS_MAP.get(session)
        if session_dir is None:
            continue
        if (args.logs_dir / session_dir / f"research_{symbol}.csv.gz").exists():
            test_by_session.setdefault(session, []).append((session, symbol))

    # Evaluate each test session separately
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

        test_gpu = dataset_to_gpu(test_dataset, device, args.seq_len)

        (s_total, s_dir,
         s_long_mag, s_short_mag,
         s_long_ttp, s_short_ttp,
         s_long_rev, s_short_rev,
         s_acc, s_probs, s_labels_np) = evaluate(
            model, test_gpu, args.batch_size, device,
            dir_criterion, args.mag_weight, args.ttp_weight, args.rev_weight)

        del test_gpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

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

        # Keep last test session as the primary result for backward compat
        te_acc = s_acc
        auc_results = s_auc
        threshold_results = s_threshold
        n_test_sequences = n_seqs

    if not test_by_session:
        print("  WARNING: No test files found. Skipping.")

    return all_test_results, te_acc, auc_results, threshold_results, n_test_sequences


def save_results(run_dir, norm_path, best_epoch, best_val_acc, te_acc,
                 auc_results, threshold_results, all_test_results, train_time,
                 n_train_sequences, n_test_sequences, args, n_features, best_state):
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


def main():
    args = parse_args()
    device, run_dir, n_patches = setup_run(args)

    # Build file lists using the same discovery logic as the original script.
    # train_files: all (session, symbol) pairs from S1-S5 (171 files)
    train_files, val_files, test_files = build_file_lists(args.logs_dir)

    if not train_files:
        print("ERROR: No training files found. Check --logs-dir and sessions.json.")
        sys.exit(1)

    # Discover feature columns from the first available training file.
    _disc_session, _disc_symbol = train_files[0]
    feature_cols = discover_features(
        args.logs_dir, SESSIONS_MAP[_disc_session], _disc_symbol)
    n_features = len(feature_cols)
    n_target_features = sum(1 for c in feature_cols if not c.startswith("btc_"))

    print("=" * 80)
    print("COMBINED-SESSION TradingTransformer Training (no session rotation)")
    print(f"  {n_patches} patches x {args.patch_size} ticks per patch")
    print("=" * 80)
    for k, v in [
        ("Device", device),
        ("Training mode", "COMBINED — all S1-S5 in VRAM, no rotation"),
        ("Train files", f"{len(train_files)} files (S1-S5 combined)"),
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
    ]:
        print(f"  {k + ':':30s} {v}")
    print(f"  [{_hw()}]")

    # ================================================================
    # 1. QUANTILE STATS (single pass over combined training data)
    # ================================================================

    per_symbol_stats, pooled_stats, btc_stats, cw, norm_path = compute_normalization(
        args, train_files, feature_cols, run_dir)

    # ================================================================
    # 2. LOAD ALL TRAINING DATA (single load_file_list call)
    # 3. TRANSFER COMBINED DATA TO VRAM (stays there for all epochs)
    # ================================================================

    train_gpu, n_train_sequences, vram_after_data = load_and_transfer_training_data(
        args, train_files, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features, device)

    # ================================================================
    # 3b. PRELOAD VALIDATION SET INTO RAM (stays in RAM for all epochs)
    # ================================================================

    val_dataset_cached = load_validation_data(
        args, val_files, feature_cols,
        per_symbol_stats, pooled_stats, btc_stats, n_target_features)

    # ================================================================
    # 4. BUILD MODEL
    # ================================================================

    model, optimizer, scheduler, scaler, dir_criterion = build_model(
        args, n_features, n_patches, cw, n_train_sequences, device,
        vram_after_data=vram_after_data)

    # ================================================================
    # 5. TRAINING LOOP (standard epoch, no session rotation)
    # ================================================================

    best_val_acc, best_epoch, train_time, best_state = train_loop(
        model, train_gpu, val_dataset_cached, args,
        optimizer, scheduler, scaler, dir_criterion, device, run_dir)

    # ================================================================
    # 6. TEST EVALUATION
    # ================================================================

    all_test_results, te_acc, auc_results, threshold_results, n_test_sequences = \
        evaluate_test_sessions(
            model, test_files, args, feature_cols,
            per_symbol_stats, pooled_stats, btc_stats, n_target_features,
            dir_criterion, device)

    # ================================================================
    # 7. SAVE RESULTS
    # ================================================================

    save_results(
        run_dir, norm_path, best_epoch, best_val_acc, te_acc,
        auc_results, threshold_results, all_test_results, train_time,
        n_train_sequences, n_test_sequences, args, n_features, best_state)


if __name__ == "__main__":
    main()
