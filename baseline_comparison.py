#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline_comparison.py
======================
Benchmark comparison of FACNN against convolutional, recurrent, and neural
operator baselines under identical train/validation/test splits.

Evaluates the 8 model-loss configurations reported in the paper:
  Group A (Pure Time-Domain MSE):
    1. CNN (MSE)        - ParameterEncoder + single-kernel ConvTranspose1d decoder
    2. ResNet1D (MSE)   - ParameterEncoder + dilated residual 1D-CNN decoder
    3. FNO1D (MSE)      - 1D Fourier Neural Operator with coordinate conditioning
    4. DeepONet (MSE)   - Branch-Trunk Deep Operator Network
    5. LSTM (MSE)       - Stacked LSTM encoder-decoder
  Group B (Joint Time-Frequency Log-RFFT Loss):
    6. FACNN (Log-RFFT)
    7. ResNet1D (Log-RFFT)
    8. FNO1D (Log-RFFT)

Usage:
  python baseline_comparison.py
  python baseline_comparison.py --epochs 400 --seeds 42
  python baseline_comparison.py --models FACNN,ResNet1D,FNO1D
  python baseline_comparison.py --quick
"""

import argparse
import os
import warnings

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from facnn_model import (
    DEFAULT_BETA,
    DEFAULT_DATA_DIR,
    REPO_DIR,
    TARGET_WAVE_POINTS,
    FACNN,
    FACNNLoss,
    ParameterEncoder,
    get_device,
    get_device_info,
    load_dataset,
    train_model,
)

warnings.filterwarnings("ignore")

DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "outputs", "baselines")


# ============================================================================
# Baseline Model Architectures
# ============================================================================
class SimpleCNN(nn.Module):
    """Plain single-kernel ConvTranspose1d baseline sharing FACNN's encoder."""

    def __init__(self, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                 encoder_hidden=(512, 256), decoder_channels: int = 128,
                 dropout_rate: float = 0.2, num_up_blocks: int = 4):
        super().__init__()
        self.base_seq_len = wave_size // (2 ** num_up_blocks)
        self.decoder_channels = decoder_channels
        self.encoder = ParameterEncoder(input_size, encoder_hidden, dropout_rate)
        self.latent_expand = nn.Linear(self.encoder.out_dim, decoder_channels * self.base_seq_len)

        channels = [decoder_channels, 128, 64, 32, 16]
        blocks = []
        for i in range(num_up_blocks):
            blocks.extend([
                nn.ConvTranspose1d(channels[i], channels[i + 1], kernel_size=4, stride=2, padding=1),
                nn.BatchNorm1d(channels[i + 1]),
                nn.LeakyReLU(0.2),
            ])
        blocks.append(nn.Conv1d(16, 1, kernel_size=3, padding=1))
        self.decoder = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.encoder(x)
        feat = self.latent_expand(z).view(b, self.decoder_channels, self.base_seq_len)
        return self.decoder(feat).squeeze(1)


class DilatedResBlock1D(nn.Module):
    """Pre-activation dilated 1D residual block."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.block = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNet1D(nn.Module):
    """1D dilated residual network decoder with multi-stage linear upsampling."""

    def __init__(self, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                 encoder_hidden=(512, 256), base_channels: int = 96, dropout_rate: float = 0.15):
        super().__init__()
        self.base_seq_len = wave_size // 16
        self.base_channels = base_channels

        self.encoder = ParameterEncoder(input_size, encoder_hidden, dropout_rate)
        self.latent_expand = nn.Linear(self.encoder.out_dim, base_channels * self.base_seq_len)

        self.up_stages = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2),
            DilatedResBlock1D(base_channels, kernel_size=5, dilation=1, dropout=dropout_rate),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2),
            DilatedResBlock1D(base_channels, kernel_size=5, dilation=2, dropout=dropout_rate),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels // 2, kernel_size=5, padding=2),
            DilatedResBlock1D(base_channels // 2, kernel_size=5, dilation=4, dropout=dropout_rate),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels // 2, base_channels // 2, kernel_size=5, padding=2),
            DilatedResBlock1D(base_channels // 2, kernel_size=5, dilation=8, dropout=dropout_rate),
            nn.BatchNorm1d(base_channels // 2),
            nn.GELU(),
            nn.Conv1d(base_channels // 2, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.encoder(x)
        feat = self.latent_expand(z).view(b, self.base_channels, self.base_seq_len)
        return self.up_stages(feat).squeeze(1)


class SpectralConv1d(nn.Module):
    """1D Fourier spectral convolution layer."""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weights_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, x_ft.size(-1))
        w = torch.complex(self.weights_real[:, :, :m], self.weights_imag[:, :, :m])
        out_ft = torch.zeros(b, self.out_channels, x_ft.size(-1), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], w)
        return torch.fft.irfft(out_ft, n=n, dim=-1)


class FNO1D(nn.Module):
    """1D Fourier Neural Operator mapping 20-D parameters + time grid to waveform."""

    def __init__(self, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                 width: int = 64, modes: int = 256, n_layers: int = 4, dropout_rate: float = 0.1):
        super().__init__()
        self.wave_size = wave_size
        self.param_encoder = ParameterEncoder(input_size, (256, width), dropout_rate)
        self.lift = nn.Conv1d(width + 1, width, kernel_size=1)
        self.spec_convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.w_convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, 1, kernel_size=1),
        )
        self.register_buffer("t_grid", torch.linspace(0.0, 1.0, wave_size).view(1, 1, wave_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.param_encoder(x).unsqueeze(-1).expand(-1, -1, self.wave_size)
        t = self.t_grid.expand(b, -1, -1)
        h = self.lift(torch.cat([z, t], dim=1))
        for spec, wconv, norm in zip(self.spec_convs, self.w_convs, self.norms):
            h = F.gelu(norm(spec(h) + wconv(h)))
        return self.proj(h).squeeze(1)


class DeepONet(nn.Module):
    """Branch-Trunk Deep Operator Network."""

    def __init__(self, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                 branch_hidden=(512, 256), trunk_hidden=(256, 256, 256),
                 latent_dim: int = 256, dropout_rate: float = 0.2):
        super().__init__()
        b_layers = []
        in_d = input_size
        for h in branch_hidden:
            b_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout_rate)])
            in_d = h
        b_layers.append(nn.Linear(in_d, latent_dim))
        self.branch = nn.Sequential(*b_layers)

        t_layers = []
        in_d = 1
        for h in trunk_hidden:
            t_layers.extend([nn.Linear(in_d, h), nn.GELU()])
            in_d = h
        t_layers.append(nn.Linear(in_d, latent_dim))
        self.trunk = nn.Sequential(*t_layers)

        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("t_coords", torch.linspace(0.0, 1.0, wave_size).unsqueeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(self.branch(x), self.trunk(self.t_coords).T) + self.bias


class LSTMWaveformPredictor(nn.Module):
    """Stacked LSTM encoder-decoder baseline."""

    def __init__(self, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                 latent_dim: int = 256, hidden_size: int = 256, num_layers: int = 3,
                 dropout_rate: float = 0.3):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.encoder = ParameterEncoder(input_size, (256, latent_dim), dropout_rate)
        self.h0_proj = nn.Linear(latent_dim, hidden_size * num_layers)
        self.c0_proj = nn.Linear(latent_dim, hidden_size * num_layers)
        self.pos_embed = nn.Parameter(torch.randn(1, wave_size, 1) * 0.02)
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.encoder(x)
        h0 = self.h0_proj(z).view(self.num_layers, b, self.hidden_size)
        c0 = self.c0_proj(z).view(self.num_layers, b, self.hidden_size)
        out, _ = self.lstm(self.pos_embed.expand(b, -1, -1), (h0, c0))
        return self.output_proj(out).squeeze(-1)


def build_model(model_name: str, input_size: int = 20, wave_size: int = TARGET_WAVE_POINTS,
                dropout: float = 0.2) -> nn.Module:
    name = model_name.lower()
    if name == "facnn":
        return FACNN(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    if name in ("cnn", "simplecnn"):
        return SimpleCNN(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    if name in ("resnet1d", "resnet"):
        return ResNet1D(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    if name in ("fno", "fno1d"):
        return FNO1D(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    if name == "deeponet":
        return DeepONet(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    if name == "lstm":
        return LSTMWaveformPredictor(input_size=input_size, wave_size=wave_size, dropout_rate=dropout)
    raise ValueError(f"Unknown model name: {model_name}")


# Default 8 configurations matching the paper benchmark
BENCHMARK_SUITE = [
    # Group A: Pure MSE
    ("CNN", "mse"),
    ("ResNet1D", "mse"),
    ("FNO1D", "mse"),
    ("DeepONet", "mse"),
    ("LSTM", "mse"),
    # Group B: Joint Time-Frequency (Log-RFFT)
    ("FACNN", "logfft"),
    ("ResNet1D", "logfft"),
    ("FNO1D", "logfft"),
]


# ============================================================================
# CLI & Benchmark Runner
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Run baseline model comparison benchmark.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=DEFAULT_BETA)
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated filter of model names (e.g. FACNN,CNN,ResNet1D)",
    )
    p.add_argument("--quick", action="store_true", help="Fast smoke test (10 epochs, CNN+FACNN)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs = 10
        args.seeds = "42"
        if not args.models:
            args.models = "CNN,FACNN"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    model_filter = {m.strip().lower() for m in args.models.split(",") if m.strip()}

    suite = [
        (m, loss_mode)
        for m, loss_mode in BENCHMARK_SUITE
        if not model_filter or m.lower() in model_filter
    ]

    device = get_device()
    print(f"Device: {get_device_info(device)}")
    X, y = load_dataset(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset loaded: total={len(X)}, train={len(X_train)}, test={len(X_test)}")

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for model_name, loss_mode in suite:
        for seed in seeds:
            model = build_model(model_name, input_size=X.shape[1], dropout=args.dropout)
            criterion = FACNNLoss(mode=loss_mode, wave_size=TARGET_WAVE_POINTS, beta=args.beta)
            run_dir = os.path.join(args.out_dir, f"{model_name}_{loss_mode}_seed{seed}")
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
                seed=seed,
                save_dir=run_dir,
            )
            metrics["model"] = model_name
            metrics["loss_mode"] = loss_mode
            metrics["seed"] = seed
            rows.append(metrics)
            print(
                f"[{model_name:<8} | {loss_mode:<6} | seed={seed}] "
                f"Params={metrics['n_params']:,} | R2={metrics['R2']:.5f} | "
                f"NRMSE={metrics['NRMSE']:.5f} | HF_Rel={metrics['HF_RelErr']:.4f} | "
                f"LogFFT={metrics['LogFFT_RMSE']:.4f} | Inf={metrics['inf_ms_single']:.2f}ms"
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, "baseline_comparison.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved benchmark summary to: {out_csv}")


if __name__ == "__main__":
    main()
