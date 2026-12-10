#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablation_study.py
=================
Systematic ablation experiments for FACNN:
  1. Loss function ablation:
       - Pure MSE
       - Weighted time-domain + derivative loss (no spectral term)
       - Full joint time-frequency loss (L_time + beta * L_fft)
  2. Network architecture ablation:
       - Plain residual ConvTranspose1d block vs. MultiScaleResConvBlock
       - Encoder capacity sweep: [128, 64], [256, 128], [512, 256], [1024, 512]
  3. Spectral loss weight (beta) sensitivity:
       - beta in {0.02, 0.05, 0.10, 0.25, 0.50, 1.00}

Usage:
  python ablation_study.py
  python ablation_study.py --part loss
  python ablation_study.py --part arch
  python ablation_study.py --part beta
  python ablation_study.py --quick
"""

import argparse
import os
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split

from facnn_model import (
    DEFAULT_BETA,
    DEFAULT_DATA_DIR,
    DEFAULT_ENCODER_HIDDEN,
    REPO_DIR,
    TARGET_WAVE_POINTS,
    FACNN,
    FACNNLoss,
    get_device,
    get_device_info,
    load_dataset,
    train_model,
)

warnings.filterwarnings("ignore")

DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "outputs", "ablation")


def build_ablation_configs(part: str = "all"):
    """Build list of ablation experiment configurations."""
    configs = []

    if part in ("all", "loss"):
        configs.extend([
            {
                "group": "loss",
                "config_id": "loss_pure_mse",
                "label": "Pure MSE",
                "loss_mode": "mse",
                "beta": 0.0,
                "encoder_hidden": DEFAULT_ENCODER_HIDDEN,
                "use_multiscale": True,
            },
            {
                "group": "loss",
                "config_id": "loss_time_only",
                "label": "Time-Weighted + Derivative (no FFT)",
                "loss_mode": "time_only",
                "beta": 0.0,
                "encoder_hidden": DEFAULT_ENCODER_HIDDEN,
                "use_multiscale": True,
            },
            {
                "group": "loss",
                "config_id": "facnn_full",
                "label": f"Full FACNN (Time + Log-RFFT, beta={DEFAULT_BETA})",
                "loss_mode": "logfft",
                "beta": DEFAULT_BETA,
                "encoder_hidden": DEFAULT_ENCODER_HIDDEN,
                "use_multiscale": True,
            },
        ])

    if part in ("all", "arch"):
        configs.extend([
            {
                "group": "arch",
                "config_id": "arch_plain_resconv",
                "label": "Plain ResConvBlock (no multi-scale)",
                "loss_mode": "logfft",
                "beta": DEFAULT_BETA,
                "encoder_hidden": DEFAULT_ENCODER_HIDDEN,
                "use_multiscale": False,
            },
            {
                "group": "arch",
                "config_id": "arch_encoder_128_64",
                "label": "Small Encoder [128, 64]",
                "loss_mode": "logfft",
                "beta": DEFAULT_BETA,
                "encoder_hidden": (128, 64),
                "use_multiscale": True,
            },
            {
                "group": "arch",
                "config_id": "arch_encoder_256_128",
                "label": "Medium Encoder [256, 128]",
                "loss_mode": "logfft",
                "beta": DEFAULT_BETA,
                "encoder_hidden": (256, 128),
                "use_multiscale": True,
            },
            {
                "group": "arch",
                "config_id": "arch_encoder_1024_512",
                "label": "Large Encoder [1024, 512]",
                "loss_mode": "logfft",
                "beta": DEFAULT_BETA,
                "encoder_hidden": (1024, 512),
                "use_multiscale": True,
            },
        ])

    if part in ("all", "beta"):
        for beta in (0.02, 0.05, 0.10, 0.25, 0.50, 1.00):
            if part == "all" and abs(beta - DEFAULT_BETA) < 1e-8:
                continue  # Already covered by facnn_full
            configs.append({
                "group": "beta",
                "config_id": f"beta_{beta:.2f}",
                "label": f"Spectral weight beta={beta:.2f}",
                "loss_mode": "logfft",
                "beta": beta,
                "encoder_hidden": DEFAULT_ENCODER_HIDDEN,
                "use_multiscale": True,
            })

    return configs


def parse_args():
    p = argparse.ArgumentParser(description="Run FACNN ablation experiments.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--part", type=str, default="all", choices=["all", "loss", "arch", "beta"])
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="Fast smoke test (10 epochs, loss part)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs = 10
        args.part = "loss"

    device = get_device()
    print(f"Device: {get_device_info(device)}")
    X, y = load_dataset(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset loaded: total={len(X)}, train={len(X_train)}, test={len(X_test)}")
    print(
        f"Ablation config: epochs={args.epochs}, lr={args.lr:.1e}, bs={args.batch_size}, "
        f"wd={args.weight_decay:.1e}, dropout={args.dropout}, seed={args.seed}"
    )

    configs = build_ablation_configs(args.part)
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    for cfg in configs:
        model = FACNN(
            input_size=X.shape[1],
            wave_size=TARGET_WAVE_POINTS,
            encoder_hidden=cfg["encoder_hidden"],
            dropout_rate=args.dropout,
            use_multiscale=cfg["use_multiscale"],
        )
        criterion = FACNNLoss(
            mode=cfg["loss_mode"],
            wave_size=TARGET_WAVE_POINTS,
            beta=cfg["beta"],
        )
        run_dir = os.path.join(args.out_dir, cfg["config_id"])
        metrics, _, _, _ = train_model(
            model=model,
            criterion=criterion,
            X_train_full=X_train,
            y_train_full=y_train,
            X_test=X_test,
            y_test=y_test,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            save_dir=run_dir,
        )
        row = {"group": cfg["group"], "config_id": cfg["config_id"], "label": cfg["label"], **metrics}
        rows.append(row)
        print(
            f"[{cfg['config_id']:<22}] Params={metrics['n_params']:,} | "
            f"R2={metrics['R2']:.4f} | NRMSE={metrics['NRMSE']:.4f} | "
            f"Peak={metrics['Peak_RelErr']:.4f} | HF_Rel={metrics['HF_RelErr']:.4f} | "
            f"LogFFT={metrics['LogFFT_RMSE']:.4f}"
        )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, f"ablation_{args.part}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved ablation summary to: {out_csv}")


if __name__ == "__main__":
    main()
