#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ood_generalization.py
=====================
Quantile-gapped out-of-distribution (OOD) generalization evaluation for FACNN.

Tests bidirectional extrapolation across physical design dimensions with an
explicit quantile gap between training and test regimes (default: train <= P30,
test >= P70, 40% gap):
  - Volume      (dominant airgun volume, in^3)
  - Depth       (deployment depth, m)
  - Array Scale (maximum pairwise gun spacing, m)
  - Pressure    (firing pressure, psi)
  - Random ID   (80/20 random reference split)

Usage:
  python ood_generalization.py
  python ood_generalization.py --dims volume,depth
  python ood_generalization.py --quick
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from facnn_model import (
    DEFAULT_BETA,
    DEFAULT_DATA_DIR,
    FS,
    REPO_DIR,
    TARGET_WAVE_POINTS,
    FACNN,
    FACNNLoss,
    evaluate_predictions,
    get_device,
    get_device_info,
    load_dataset,
    train_model,
)

warnings.filterwarnings("ignore")

DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "outputs", "ood_generalization")


# ============================================================================
# Feature Extraction & Quantile-Gapped OOD Splitting
# ============================================================================
def compute_array_descriptors(X: np.ndarray) -> dict:
    """Extract scalar physical descriptors from 20-D array input vectors."""
    n = len(X)
    xs = X[:, [0, 5, 10, 15]]
    ys = X[:, [1, 6, 11, 16]]
    zs = X[:, [2, 7, 12, 17]]
    volumes = X[:, [3, 8, 13, 18]]
    pressures = X[:, [4, 9, 14, 19]]

    best_idx = np.argmax(volumes * pressures, axis=1)
    positions = np.stack([xs, ys, zs], axis=-1)
    max_dist = np.zeros(n, dtype=np.float32)
    triu = np.triu_indices(4, k=1)
    for i in range(n):
        diffs = positions[i][:, None, :] - positions[i][None, :, :]
        dists = np.sqrt((diffs ** 2).sum(axis=-1))
        max_dist[i] = dists[triu].max()

    return {
        "volume": volumes[np.arange(n), best_idx],
        "pressure": pressures[np.arange(n), best_idx],
        "depth": zs.mean(axis=1),
        "array_scale": max_dist,
    }


def make_gapped_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_values: np.ndarray,
    direction: str,
    train_pct: float = 30.0,
    test_pct: float = 30.0,
    seed: int = 42,
):
    """Create a quantile-gapped OOD split plus an internal ID test subset."""
    lo = np.percentile(feature_values, train_pct)
    hi = np.percentile(feature_values, 100.0 - test_pct)
    full_std = float(np.std(feature_values)) + 1e-8

    if direction == "low_to_high":
        train_mask = feature_values <= lo
        test_mask = feature_values >= hi
        shift_sigma = (np.mean(feature_values[test_mask]) - np.mean(feature_values[train_mask])) / full_std
    else:
        train_mask = feature_values >= hi
        test_mask = feature_values <= lo
        shift_sigma = (np.mean(feature_values[train_mask]) - np.mean(feature_values[test_mask])) / full_std

    X_tr_pool, y_tr_pool = X[train_mask], y[train_mask]
    X_ood, y_ood = X[test_mask], y[test_mask]
    X_tr, X_id, y_tr, y_id = train_test_split(X_tr_pool, y_tr_pool, test_size=0.2, random_state=seed)

    stats = {
        "n_train_pool": int(train_mask.sum()),
        "n_gap": int(len(X) - train_mask.sum() - test_mask.sum()),
        "n_ood": int(test_mask.sum()),
        "train_mean": float(np.mean(feature_values[train_mask])),
        "train_std": float(np.std(feature_values[train_mask])),
        "ood_mean": float(np.mean(feature_values[test_mask])),
        "ood_std": float(np.std(feature_values[test_mask])),
        "shift_sigma": round(float(shift_sigma), 2),
    }
    return (X_tr, y_tr, X_id, y_id, X_ood, y_ood), stats


# ============================================================================
# CLI & OOD Evaluation Runner
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate FACNN under quantile-gapped OOD shifts.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--dims", type=str, default="volume,depth,array_scale,pressure",
                   help="Comma-separated OOD dimensions: volume,depth,array_scale,pressure")
    p.add_argument("--train-pct", type=float, default=30.0)
    p.add_argument("--test-pct", type=float, default=30.0)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=4.69e-3)
    p.add_argument("--weight-decay", type=float, default=1.63e-4)
    p.add_argument("--dropout", type=float, default=0.0046)
    p.add_argument("--beta", type=float, default=DEFAULT_BETA)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="Fast smoke test (10 epochs, volume only)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs = 10
        args.dims = "volume"

    dims = [d.strip().lower() for d in args.dims.split(",") if d.strip()]
    device = get_device()
    print(f"Device: {get_device_info(device)}")
    X, y = load_dataset(args.data_dir)
    descriptors = compute_array_descriptors(X)
    print(
        f"OOD config: single-stage, epochs={args.epochs}, lr={args.lr:.2e}, "
        f"bs={args.batch_size}, wd={args.weight_decay:.2e}, dropout={args.dropout}, beta={args.beta}"
    )

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    # 1. Random In-Distribution Reference Split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    model = FACNN(input_size=X.shape[1], wave_size=TARGET_WAVE_POINTS, dropout_rate=args.dropout)
    criterion = FACNNLoss(mode="logfft", wave_size=TARGET_WAVE_POINTS, beta=args.beta)
    id_metrics, _, _, _ = train_model(
        model, criterion, X_tr, y_tr, X_te, y_te, device=device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, seed=args.seed,
        save_dir=os.path.join(args.out_dir, "random_id"),
    )
    rows.append({
        "experiment": "random_id",
        "dimension": "random",
        "direction": "id",
        "n_train": len(X_tr),
        "n_gap": 0,
        "n_eval": len(X_te),
        "shift_sigma": 0.0,
        **id_metrics,
    })
    print(
        f"[random_id             ] R2={id_metrics['R2']:.4f} | NRMSE={id_metrics['NRMSE']:.4f} | "
        f"HF_Rel={id_metrics['HF_RelErr']:.4f}"
    )

    # 2. Bidirectional Quantile-Gapped OOD Splits
    for dim in dims:
        if dim not in descriptors:
            raise ValueError(f"Unknown OOD dimension '{dim}'. Choose from {list(descriptors.keys())}")
        for direction in ("low_to_high", "high_to_low"):
            exp_name = f"{dim}_{direction}"
            (X_tr, y_tr, X_id, y_id, X_ood, y_ood), stats = make_gapped_split(
                X, y, descriptors[dim], direction,
                train_pct=args.train_pct, test_pct=args.test_pct, seed=args.seed,
            )

            model = FACNN(input_size=X.shape[1], wave_size=TARGET_WAVE_POINTS, dropout_rate=args.dropout)
            criterion = FACNNLoss(mode="logfft", wave_size=TARGET_WAVE_POINTS, beta=args.beta)
            run_dir = os.path.join(args.out_dir, exp_name)
            ood_metrics, _, scaler_X, scaler_y = train_model(
                model, criterion, X_tr, y_tr, X_ood, y_ood, device=device,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                weight_decay=args.weight_decay, seed=args.seed, save_dir=run_dir,
            )

            # Also evaluate on internal ID test set
            model.eval()
            with torch.no_grad():
                x_id_t = torch.tensor(scaler_X.transform(X_id), dtype=torch.float32, device=device)
                y_mean_t = torch.tensor(scaler_y.mean_, dtype=torch.float32, device=device)
                y_scale_t = torch.tensor(scaler_y.scale_, dtype=torch.float32, device=device)
                id_pred = (model(x_id_t) * y_scale_t + y_mean_t).cpu().numpy()
            internal_id = evaluate_predictions(y_id, id_pred, fs=FS)

            rows.append({
                "experiment": exp_name,
                "dimension": dim,
                "direction": direction,
                "n_train": stats["n_train_pool"],
                "n_gap": stats["n_gap"],
                "n_eval": stats["n_ood"],
                "shift_sigma": stats["shift_sigma"],
                "ID_R2": internal_id["R2"],
                "ID_HF_RelErr": internal_id["HF_RelErr"],
                **ood_metrics,
            })
            print(
                f"[{exp_name:<22}] shift={stats['shift_sigma']:.1f}σ | "
                f"ID_R2={internal_id['R2']:.4f} -> OOD_R2={ood_metrics['R2']:.4f} | "
                f"OOD_NRMSE={ood_metrics['NRMSE']:.4f} | OOD_HF_Rel={ood_metrics['HF_RelErr']:.4f}"
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "ood_generalization_summary.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved OOD generalization summary to: {out_csv}")


if __name__ == "__main__":
    main()
