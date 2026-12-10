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
  python baseline_comparison.py --targets FNO1D:mse,FNO1D:logfft,ResNet1D:logfft --tune --epochs 400 --seeds 42
  python baseline_comparison.py --quick
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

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
    set_seed,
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
# Validation-Only Optuna Hyperparameter Optimization
# ============================================================================
def run_optuna_hpo(
    model_name: str,
    loss_mode: str,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    seed: int,
    args,
    device: torch.device,
    run_dir: str,
):
    """Equal-budget Optuna HPO strictly on the internal 85/15 train/val split.

    The 20% held-out test set is NEVER touched during HPO.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError as exc:
        raise ImportError(
            "Optuna is required for --tune. Install it via `pip install optuna`."
        ) from exc

    os.makedirs(run_dir, exist_ok=True)
    n_trials = args.resnet_hpo_trials if model_name.lower() in ("resnet1d", "resnet") else args.hpo_trials
    hpo_epochs = args.resnet_hpo_epochs if model_name.lower() in ("resnet1d", "resnet") else args.hpo_epochs

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=seed
    )
    scaler_X = StandardScaler().fit(X_tr)
    scaler_y = StandardScaler().fit(y_tr)

    X_tr_t = torch.tensor(scaler_X.transform(X_tr), dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(scaler_y.transform(y_tr), dtype=torch.float32, device=device)
    X_val_t = torch.tensor(scaler_X.transform(X_val), dtype=torch.float32, device=device)
    y_val_t = torch.tensor(scaler_y.transform(y_val), dtype=torch.float32, device=device)
    y_mean_t = torch.tensor(scaler_y.mean_, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(scaler_y.scale_, dtype=torch.float32, device=device)

    print(
        f"\n[HPO {model_name}_{loss_mode}_seed{seed}] "
        f"{n_trials} trials x up to {hpo_epochs} epochs (validation split only)..."
    )
    t_hpo_start = time.perf_counter()

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

        set_seed(seed + trial.number)
        model = build_model(model_name, input_size=X_tr.shape[1], dropout=dropout).to(device)
        criterion = FACNNLoss(mode=loss_mode, wave_size=TARGET_WAVE_POINTS, beta=args.beta).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=12)
        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator(device="cpu").manual_seed(seed + trial.number),
        )

        best_val = float("inf")
        no_improve = 0
        try:
            for ep in range(1, hpo_epochs + 1):
                model.train()
                criterion.train()
                for bx, by in loader:
                    optimizer.zero_grad()
                    pred_phys = model(bx) * y_scale_t + y_mean_t
                    true_phys = by * y_scale_t + y_mean_t
                    loss, _ = criterion(pred_phys, true_phys)
                    if not torch.isfinite(loss):
                        raise optuna.TrialPruned()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                model.eval()
                criterion.eval()
                with torch.no_grad():
                    val_pred_phys = model(X_val_t) * y_scale_t + y_mean_t
                    val_true_phys = y_val_t * y_scale_t + y_mean_t
                    val_loss_t, _ = criterion(val_pred_phys, val_true_phys)
                    val_loss = float(val_loss_t.item())

                if not np.isfinite(val_loss):
                    raise optuna.TrialPruned()

                scheduler.step(val_loss)
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    no_improve = 0
                else:
                    no_improve += 1

                trial.report(best_val, ep)
                if trial.should_prune():
                    raise optuna.TrialPruned()
                if no_improve >= 25:
                    break
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                raise optuna.TrialPruned()
            raise
        finally:
            del model, optimizer, criterion
            if device.type == "cuda":
                torch.cuda.empty_cache()

        return best_val

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=min(5, max(2, n_trials // 3)),
        n_warmup_steps=min(10, max(3, hpo_epochs // 5)),
        interval_steps=5,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.enqueue_trial({
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "batch_size": args.batch_size if args.batch_size in (64, 128, 256) else 128,
    })

    trials_csv_path = os.path.join(run_dir, "hpo_trials.csv")

    def _trial_progress_callback(st, tr):
        elapsed = time.perf_counter() - t_hpo_start
        state_name = tr.state.name
        val_str = f"{tr.value:.5f}" if tr.value is not None else "pruned"
        try:
            best_str = f"{st.best_value:.5f}"
        except ValueError:
            best_str = "N/A"
        print(
            f"  [HPO {model_name}_{loss_mode} | Trial {tr.number + 1:>2d}/{n_trials}] "
            f"state={state_name:<8} | val={val_str} | best={best_str} | elapsed={elapsed:.1f}s",
            flush=True,
        )
        st.trials_dataframe().to_csv(trials_csv_path, index=False)

    study.optimize(
        objective,
        n_trials=n_trials,
        callbacks=[_trial_progress_callback],
        show_progress_bar=False,
    )

    hpo_time_s = time.perf_counter() - t_hpo_start
    best_params = dict(study.best_params)
    hpo_summary = {
        "model": model_name,
        "loss_mode": loss_mode,
        "seed": seed,
        "n_trials": n_trials,
        "hpo_epochs": hpo_epochs,
        "n_complete": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
        "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "best_val_loss": float(study.best_value),
        "hpo_time_s": round(hpo_time_s, 2),
        "best_params": best_params,
    }
    with open(os.path.join(run_dir, "hpo_best_params.json"), "w", encoding="utf-8") as f:
        json.dump(hpo_summary, f, indent=2)
    study.trials_dataframe().to_csv(trials_csv_path, index=False)

    print(
        f"[HPO DONE {model_name}_{loss_mode}] best_val={study.best_value:.5f} | "
        f"lr={best_params['lr']:.4e}, bs={best_params['batch_size']}, "
        f"wd={best_params['weight_decay']:.4e}, dropout={best_params['dropout']:.4f} | "
        f"time={hpo_time_s:.1f}s ({hpo_summary['n_complete']} complete, {hpo_summary['n_pruned']} pruned)"
    )
    return best_params, hpo_summary


# ============================================================================
# CLI & Benchmark Runner
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Run baseline model comparison benchmark.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--beta", type=float, default=DEFAULT_BETA)
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated filter of model names (e.g. FACNN,CNN,ResNet1D)",
    )
    p.add_argument(
        "--targets",
        type=str,
        default="",
        help="Optional comma-separated model:loss pairs (e.g. FNO1D:mse,FNO1D:logfft,ResNet1D:logfft)",
    )
    p.add_argument(
        "--tune",
        action="store_true",
        help="Run equal-budget Optuna HPO strictly on the 15%% internal validation split before final training",
    )
    p.add_argument("--hpo-trials", type=int, default=30, help="Optuna HPO trials per configuration (default: 30)")
    p.add_argument("--hpo-epochs", type=int, default=150, help="Max epochs per Optuna trial (default: 150)")
    p.add_argument(
        "--resnet-hpo-trials",
        type=int,
        default=30,
        help="Optuna HPO trials for ResNet1D (default: 30; lower e.g. to 15 on slower GPUs)",
    )
    p.add_argument(
        "--resnet-hpo-epochs",
        type=int,
        default=150,
        help="Max epochs per Optuna trial for ResNet1D (default: 150; lower e.g. to 80 on slower GPUs)",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip (model, loss, seed) runs whose metrics.json already exists in out-dir",
    )
    p.add_argument("--quick", action="store_true", help="Fast smoke test (10 epochs, CNN+FACNN)")
    return p.parse_args()


def _save_summary_csv(rows: list, out_csv: str, merge_existing: bool):
    df = pd.DataFrame(rows)
    if merge_existing and os.path.exists(out_csv):
        df_prev = pd.read_csv(out_csv)
        df = pd.concat([df_prev, df], ignore_index=True)
        df = df.drop_duplicates(subset=["model", "loss_mode", "seed"], keep="last").reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    args = parse_args()
    if args.quick:
        args.epochs = 10
        args.seeds = "42"
        args.hpo_trials = 2
        args.hpo_epochs = 5
        args.resnet_hpo_trials = 2
        args.resnet_hpo_epochs = 5
        if not args.models and not args.targets:
            args.models = "CNN,FACNN"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.targets:
        suite = []
        for item in args.targets.split(","):
            item = item.strip()
            if not item:
                continue
            m_name, l_mode = item.split(":", 1)
            suite.append((m_name.strip(), l_mode.strip()))
    else:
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
    out_csv = os.path.join(args.out_dir, "baseline_comparison.csv")
    merge_existing = bool(args.targets or args.models or args.skip_existing)
    rows = []
    hpo_records = []
    for model_name, loss_mode in suite:
        for seed in seeds:
            run_dir = os.path.join(args.out_dir, f"{model_name}_{loss_mode}_seed{seed}")
            metrics_json_path = os.path.join(run_dir, "metrics.json")
            if args.skip_existing and os.path.exists(metrics_json_path):
                with open(metrics_json_path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                rows.append(metrics)
                print(
                    f"[SKIP {model_name:<8} | {loss_mode:<6} | seed={seed}] "
                    f"R2={metrics['R2']:.5f} | NRMSE={metrics['NRMSE']:.5f} | "
                    f"HF_Rel={metrics['HF_RelErr']:.4f} (cached)"
                )
                continue

            eff_lr = args.lr
            eff_wd = args.weight_decay
            eff_dropout = args.dropout
            eff_bs = args.batch_size
            if args.tune:
                best_params, hpo_summary = run_optuna_hpo(
                    model_name, loss_mode, X_train, y_train, seed, args, device, run_dir
                )
                eff_lr = best_params["lr"]
                eff_wd = best_params["weight_decay"]
                eff_dropout = best_params["dropout"]
                eff_bs = int(best_params["batch_size"])
                hpo_records.append(hpo_summary)

            model = build_model(model_name, input_size=X.shape[1], dropout=eff_dropout)
            criterion = FACNNLoss(mode=loss_mode, wave_size=TARGET_WAVE_POINTS, beta=args.beta)
            metrics, _, _, _ = train_model(
                model=model,
                criterion=criterion,
                X_train_full=X_train,
                y_train_full=y_train,
                X_test=X_test,
                y_test=y_test,
                device=device,
                epochs=args.epochs,
                batch_size=eff_bs,
                lr=eff_lr,
                weight_decay=eff_wd,
                seed=seed,
                save_dir=run_dir,
            )
            metrics["model"] = model_name
            metrics["loss_mode"] = loss_mode
            metrics["seed"] = seed
            metrics["lr"] = float(eff_lr)
            metrics["batch_size"] = int(eff_bs)
            metrics["weight_decay"] = float(eff_wd)
            metrics["dropout"] = float(eff_dropout)
            metrics["tuned"] = bool(args.tune)
            with open(metrics_json_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            rows.append(metrics)
            _save_summary_csv(rows, out_csv, merge_existing=merge_existing)
            print(
                f"[{model_name:<8} | {loss_mode:<6} | seed={seed}] "
                f"Params={metrics['n_params']:,} | R2={metrics['R2']:.5f} | "
                f"NRMSE={metrics['NRMSE']:.5f} | HF_Rel={metrics['HF_RelErr']:.4f} | "
                f"LogFFT={metrics['LogFFT_RMSE']:.4f} | Inf={metrics['inf_ms_single']:.2f}ms"
            )

    if hpo_records:
        hpo_path = os.path.join(args.out_dir, "hpo_summary.json")
        with open(hpo_path, "w", encoding="utf-8") as f:
            json.dump(hpo_records, f, indent=2)
        print(f"Saved HPO summary to: {hpo_path}")

    _save_summary_csv(rows, out_csv, merge_existing=merge_existing)
    print(f"\nSaved benchmark summary to: {out_csv}")


if __name__ == "__main__":
    main()
