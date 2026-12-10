#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
facnn_model.py
==============
Frequency-Aware Convolutional Neural Network (FACNN) for high-fidelity
airgun array pressure signature prediction.

Provides:
  - Dataset loading and preprocessing utilities
  - FACNN architecture (ParameterEncoder + MultiScaleResConvBlock decoder)
  - Joint time-frequency loss (weighted time-domain + derivative + Log-RFFT)
  - Standardized time-domain and multi-band frequency-domain evaluation metrics
  - Unified training, checkpointing, and inference latency profiling
  - CLI entry point for multi-seed training and evaluation of FACNN

Usage:
  python facnn_model.py
  python facnn_model.py --epochs 400 --seeds 42,123,456
  python facnn_model.py --quick
"""

import argparse
import os
import platform
import random
import time
import warnings

import joblib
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

warnings.filterwarnings("ignore")

# ============================================================================
# Global Constants
# ============================================================================
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(REPO_DIR, "data")
DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "outputs", "facnn")

TARGET_WAVE_POINTS = 1200
FS = 2000.0
NYQUIST = FS / 2.0

LF_BAND = (1.0, 80.0)
MF_BAND = (80.0, 250.0)
HF_UPPER_BAND = (250.0, 1000.0)
HF_BAND = (80.0, 1000.0)

DEFAULT_ENCODER_HIDDEN = (512, 256)
DEFAULT_DECODER_CHANNELS = 128
DEFAULT_BETA = 0.25


# ============================================================================
# Reproducibility & Device Utilities
# ============================================================================
def set_seed(seed: int = 42):
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the best available compute device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_info(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return f"Apple MPS ({platform.processor() or 'Apple Silicon'})"
    return f"CPU ({platform.processor() or platform.machine()})"


def count_params(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Dataset Loading
# ============================================================================
def load_dataset(data_dir: str = DEFAULT_DATA_DIR):
    """Load the four-airgun array dataset (20-D inputs and 1200-pt waveforms).

    Input features per sample (20-D): 4 guns x [x, y, z, volume, pressure].
    Output waveform per sample (1200-D): far-field pressure signature at 2000 Hz.
    """
    in_path = os.path.join(data_dir, "airgun_array_inputs.xlsx")
    out_path = os.path.join(data_dir, "airgun_array_waveforms.xlsx")
    if not os.path.exists(in_path) or not os.path.exists(out_path):
        raise FileNotFoundError(
            f"Dataset files not found in '{data_dir}'. Expected "
            f"'airgun_array_inputs.xlsx' and 'airgun_array_waveforms.xlsx'."
        )

    in_df = pd.read_excel(in_path, header=0)
    out_df = pd.read_excel(out_path, header=0)

    def _extract_features(row):
        feats = []
        for idx in (2, 10, 18, 26):
            feats.extend(row.iloc[idx:idx + 5].values)
        return pd.Series(feats)

    X = in_df.apply(_extract_features, axis=1).values.astype(np.float32)
    y = out_df.iloc[:, 8:8 + TARGET_WAVE_POINTS].values.astype(np.float32)
    return X, y


# ============================================================================
# FACNN Architecture
# ============================================================================
class ParameterEncoder(nn.Module):
    """MLP encoder mapping 20-D airgun array parameters to a latent vector."""

    def __init__(self, input_size: int = 20, hidden_sizes=DEFAULT_ENCODER_HIDDEN,
                 dropout_rate: float = 0.2):
        super().__init__()
        layers = []
        in_dim = input_size
        for h_dim in hidden_sizes:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
            ])
            in_dim = h_dim
        self.net = nn.Sequential(*layers)
        self.out_dim = hidden_sizes[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleResConvBlock(nn.Module):
    """Multi-scale transposed convolution block (kernels 3, 7, 15) with linear skip."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        ch1 = out_ch // 3
        ch2 = out_ch // 3
        ch3 = out_ch - ch1 - ch2

        self.path1 = nn.Sequential(
            nn.ConvTranspose1d(in_ch, ch1, kernel_size=3, stride=stride, padding=1, output_padding=1),
            nn.BatchNorm1d(ch1),
        )
        self.path2 = nn.Sequential(
            nn.ConvTranspose1d(in_ch, ch2, kernel_size=7, stride=stride, padding=3, output_padding=1),
            nn.BatchNorm1d(ch2),
        )
        self.path3 = nn.Sequential(
            nn.ConvTranspose1d(in_ch, ch3, kernel_size=15, stride=stride, padding=7, output_padding=1),
            nn.BatchNorm1d(ch3),
        )
        self.fusion = nn.Conv1d(out_ch, out_ch, kernel_size=1)
        self.act = nn.LeakyReLU(0.2)
        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=stride, mode="linear", align_corners=False),
            nn.Conv1d(in_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi = torch.cat([self.path1(x), self.path2(x), self.path3(x)], dim=1)
        return self.act(self.fusion(multi) + self.skip(x))


class PlainResConvBlock(nn.Module):
    """Single-kernel residual transposed convolution block (used in architecture ablation)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.2)
        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=stride, mode="linear", align_corners=False),
            nn.Conv1d(in_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.upsample(x)) + self.skip(x))


class FACNN(nn.Module):
    """Frequency-Aware Convolutional Neural Network.

    Architecture:
        ParameterEncoder (MLP) -> Linear expansion -> Multi-scale 1D-CNN Decoder -> waveform
    """

    def __init__(
        self,
        input_size: int = 20,
        wave_size: int = TARGET_WAVE_POINTS,
        encoder_hidden=DEFAULT_ENCODER_HIDDEN,
        decoder_channels: int = DEFAULT_DECODER_CHANNELS,
        dropout_rate: float = 0.2,
        num_up_blocks: int = 4,
        use_multiscale: bool = True,
    ):
        super().__init__()
        if wave_size % (2 ** num_up_blocks) != 0:
            raise ValueError(f"wave_size ({wave_size}) must be divisible by 2^{num_up_blocks}")
        self.wave_size = wave_size
        self.decoder_channels = decoder_channels
        self.base_seq_len = wave_size // (2 ** num_up_blocks)

        self.encoder = ParameterEncoder(input_size, encoder_hidden, dropout_rate)
        self.latent_expand = nn.Linear(self.encoder.out_dim, decoder_channels * self.base_seq_len)

        block_cls = MultiScaleResConvBlock if use_multiscale else PlainResConvBlock
        channel_schedule = [decoder_channels] + [
            max(16, decoder_channels // (2 ** i)) for i in range(num_up_blocks)
        ]
        blocks = [
            block_cls(channel_schedule[i], channel_schedule[i + 1], stride=2)
            for i in range(num_up_blocks)
        ]
        blocks.append(nn.Conv1d(channel_schedule[-1], 1, kernel_size=3, padding=1))
        self.decoder = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.encoder(x)
        feat = self.latent_expand(z).view(b, self.decoder_channels, self.base_seq_len)
        return self.decoder(feat).squeeze(1)


# ============================================================================
# Joint Time-Frequency Loss Function
# ============================================================================
class FACNNLoss(nn.Module):
    """Joint time-frequency loss for airgun pressure signature prediction.

    Modes:
      - 'logfft'    : L_time + beta * L_fft (default FACNN objective)
      - 'time_only' : L_time only (temporally weighted MSE + derivative smoothness)
      - 'mse'       : Pure unweighted time-domain MSE
    """

    def __init__(
        self,
        mode: str = "logfft",
        wave_size: int = TARGET_WAVE_POINTS,
        beta: float = DEFAULT_BETA,
        deriv_weight: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.mode = mode.lower()
        self.beta = beta
        self.deriv_weight = deriv_weight
        self.eps = eps

        t = torch.arange(wave_size, dtype=torch.float32)
        early_w = 2.0 * torch.exp(-t / (wave_size * 0.04))
        bubble_w = 1.5 * torch.exp(-((t - 300.0) ** 2) / (2.0 * 133.0 ** 2))
        self.register_buffer("time_weights", 1.0 + early_w + bubble_w)

    def forward(self, pred_phys: torch.Tensor, true_phys: torch.Tensor):
        if self.mode == "mse":
            loss = F.mse_loss(pred_phys, true_phys)
            return loss, {"total": loss.item(), "L_time": loss.item(), "L_fft": 0.0}

        diff = pred_phys - true_phys
        mse_w = (diff.pow(2) * self.time_weights).mean()
        d_diff = (pred_phys[:, 1:] - pred_phys[:, :-1]) - (true_phys[:, 1:] - true_phys[:, :-1])
        l_time = mse_w + self.deriv_weight * d_diff.pow(2).mean()

        if self.mode == "time_only" or self.beta == 0.0:
            return l_time, {"total": l_time.item(), "L_time": l_time.item(), "L_fft": 0.0}

        mag_p = torch.abs(torch.fft.rfft(pred_phys, dim=1))
        mag_t = torch.abs(torch.fft.rfft(true_phys, dim=1))
        l_fft = F.mse_loss(torch.log(mag_p + self.eps), torch.log(mag_t + self.eps))

        total = l_time + self.beta * l_fft
        return total, {"total": total.item(), "L_time": l_time.item(), "L_fft": l_fft.item()}


# ============================================================================
# Standardized Evaluation Metrics
# ============================================================================
def compute_band_metrics(true_wave: np.ndarray, pred_wave: np.ndarray, band, fs: float = FS):
    """Compute relative spectral error, log-RMSE, and energy ratio over a frequency band."""
    eps = 1e-8
    fft_t = np.abs(np.fft.rfft(true_wave))
    fft_p = np.abs(np.fft.rfft(pred_wave))
    freqs = np.fft.rfftfreq(len(true_wave), d=1.0 / fs)
    mask = (freqs >= band[0]) & (freqs < band[1])
    if mask.sum() == 0:
        return {"rel_err": 0.0, "log_rmse": 0.0, "energy_ratio": 1.0}
    rel_err = float(np.mean(np.abs(fft_t[mask] - fft_p[mask]) / (fft_t[mask] + eps)))
    log_rmse = float(np.sqrt(np.mean((np.log(fft_t[mask] + eps) - np.log(fft_p[mask] + eps)) ** 2)))
    e_ratio = float(np.sum(fft_p[mask] ** 2) / (np.sum(fft_t[mask] ** 2) + eps))
    return {"rel_err": rel_err, "log_rmse": log_rmse, "energy_ratio": e_ratio}


def evaluate_predictions(true_waves: np.ndarray, pred_waves: np.ndarray, fs: float = FS) -> dict:
    """Evaluate [N, 1200] physical-space waveforms across all time and frequency metrics."""
    n = true_waves.shape[0]
    eps = 1e-8
    r2s, nrmses, peak_errs, peak_pos_errs, bubble_errs, bubble_pos_errs = [], [], [], [], [], []
    energy_mis, log_fft_rmses = [], []
    lf_rels, mf_rels, hf_up_rels, hf_rels, hf_logs, hf_eratios, band_decors = [], [], [], [], [], [], []

    edges = np.logspace(np.log10(1.0), np.log10(fs / 2.0), 33)
    freqs = np.fft.rfftfreq(true_waves.shape[1], d=1.0 / fs)

    for i in range(n):
        tp, pp = true_waves[i], pred_waves[i]
        ss_res = np.sum((tp - pp) ** 2)
        ss_tot = np.sum((tp - np.mean(tp)) ** 2) + eps
        r2s.append(1.0 - ss_res / ss_tot)
        nrmses.append(np.sqrt(np.mean((tp - pp) ** 2)) / (np.max(tp) - np.min(tp) + eps))

        # Shock peak window: [5, 60) -> 2.5-30 ms
        tp_pk = np.max(np.abs(tp[5:60]))
        pp_pk = np.max(np.abs(pp[5:60]))
        peak_errs.append(abs(pp_pk - tp_pk) / (tp_pk + eps))
        peak_pos_errs.append(abs(int(np.argmax(np.abs(pp[5:60]))) - int(np.argmax(np.abs(tp[5:60])))) * 0.5)

        # Bubble pulse window: [200, 700) -> 100-350 ms
        tp_b = np.max(np.abs(tp[200:700]))
        pp_b = np.max(np.abs(pp[200:700]))
        bubble_errs.append(abs(pp_b - tp_b) / (tp_b + eps))
        bubble_pos_errs.append(abs(int(np.argmax(np.abs(pp[200:700]))) - int(np.argmax(np.abs(tp[200:700])))) * 0.5)

        e_t, e_p = np.sum(tp ** 2), np.sum(pp ** 2)
        energy_mis.append(abs(e_p - e_t) / (e_t + eps))

        fft_t = np.abs(np.fft.rfft(tp))
        fft_p = np.abs(np.fft.rfft(pp))
        log_fft_rmses.append(np.sqrt(np.mean((np.log(fft_t + eps) - np.log(fft_p + eps)) ** 2)))

        lf = compute_band_metrics(tp, pp, LF_BAND, fs)
        mf = compute_band_metrics(tp, pp, MF_BAND, fs)
        hf_up = compute_band_metrics(tp, pp, HF_UPPER_BAND, fs)
        hf = compute_band_metrics(tp, pp, HF_BAND, fs)
        lf_rels.append(lf["rel_err"])
        mf_rels.append(mf["rel_err"])
        hf_up_rels.append(hf_up["rel_err"])
        hf_rels.append(hf["rel_err"])
        hf_logs.append(hf["log_rmse"])
        hf_eratios.append(hf["energy_ratio"])

        tb, pb = [], []
        for b in range(32):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            tb.append(fft_t[m].sum())
            pb.append(fft_p[m].sum())
        corr = np.corrcoef(tb, pb)[0, 1] if np.std(tb) > 0 and np.std(pb) > 0 else 0.0
        band_decors.append(1.0 - max(0.0, float(corr)))

    return {
        "R2": float(np.mean(r2s)),
        "NRMSE": float(np.mean(nrmses)),
        "Peak_RelErr": float(np.mean(peak_errs)),
        "Peak_PosErr_ms": float(np.mean(peak_pos_errs)),
        "Bubble_RelErr": float(np.mean(bubble_errs)),
        "Bubble_PosErr_ms": float(np.mean(bubble_pos_errs)),
        "Energy_Mis": float(np.mean(energy_mis)),
        "LogFFT_RMSE": float(np.mean(log_fft_rmses)),
        "LF_RelErr": float(np.mean(lf_rels)),
        "MF_RelErr": float(np.mean(mf_rels)),
        "HF_Upper_RelErr": float(np.mean(hf_up_rels)),
        "HF_RelErr": float(np.mean(hf_rels)),
        "HF_LogRMSE": float(np.mean(hf_logs)),
        "HF_EnergyRatio": float(np.mean(hf_eratios)),
        "Band_Decor": float(np.mean(band_decors)),
    }


# ============================================================================
# Unified Training & Profiling Utilities
# ============================================================================
def measure_inference_latency(model: nn.Module, x_sample: torch.Tensor,
                              x_batch: torch.Tensor, device: torch.device):
    """Measure single-sample latency (ms) and batch throughput (waveforms/s)."""
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(x_sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single_ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        for _ in range(5):
            _ = model(x_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(20):
            _ = model(x_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_s = (time.perf_counter() - t1) / 20.0
        throughput = x_batch.size(0) / max(batch_s, 1e-9)
    return single_ms, throughput


def train_model(
    model: nn.Module,
    criterion: nn.Module,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    epochs: int = 400,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    seed: int = 42,
    save_dir: str = None,
    val_ratio: float = 0.15,
):
    """Train a waveform surrogate model with internal validation and evaluate on test set."""
    set_seed(seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_ratio, random_state=seed
    )

    scaler_X = StandardScaler().fit(X_tr)
    scaler_y = StandardScaler().fit(y_tr)

    X_tr_t = torch.tensor(scaler_X.transform(X_tr), dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(scaler_y.transform(y_tr), dtype=torch.float32, device=device)
    X_val_t = torch.tensor(scaler_X.transform(X_val), dtype=torch.float32, device=device)
    y_val_t = torch.tensor(scaler_y.transform(y_val), dtype=torch.float32, device=device)
    X_te_t = torch.tensor(scaler_X.transform(X_test), dtype=torch.float32, device=device)

    y_mean_t = torch.tensor(scaler_y.mean_, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(scaler_y.scale_, dtype=torch.float32, device=device)

    model = model.to(device)
    criterion = criterion.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred_phys = model(bx) * y_scale_t + y_mean_t
            true_phys = by * y_scale_t + y_mean_t
            loss, _ = criterion(pred_phys, true_phys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred_phys = model(X_val_t) * y_scale_t + y_mean_t
            val_true_phys = y_val_t * y_scale_t + y_mean_t
            val_loss_t, _ = criterion(val_pred_phys, val_true_phys)
            val_loss = float(val_loss_t.item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred_phys = (model(X_te_t) * y_scale_t + y_mean_t).cpu().numpy()

    metrics = evaluate_predictions(y_test, test_pred_phys, fs=FS)
    inf_ms, throughput = measure_inference_latency(model, X_te_t[:1], X_te_t, device)
    metrics.update({
        "n_params": count_params(model),
        "best_epoch": best_epoch,
        "train_time_s": round(train_time_s, 2),
        "inf_ms_single": round(inf_ms, 3),
        "throughput_wave_per_s": round(throughput, 1),
    })

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(best_state, os.path.join(save_dir, "best_model.pth"))
        joblib.dump(scaler_X, os.path.join(save_dir, "scaler_X.pkl"))
        joblib.dump(scaler_y, os.path.join(save_dir, "scaler_y.pkl"))

    return metrics, test_pred_phys, scaler_X, scaler_y


# ============================================================================
# Main Entry Point: Multi-Seed FACNN Training & Evaluation
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate FACNN across random seeds.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=4.69e-3)
    p.add_argument("--weight-decay", type=float, default=1.63e-4)
    p.add_argument("--dropout", type=float, default=0.0046)
    p.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Log-RFFT spectral loss weight")
    p.add_argument("--seeds", type=str, default="42,123,456")
    p.add_argument("--quick", action="store_true", help="Fast smoke test (15 epochs, seed 42)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs = 15
        args.seeds = "42"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    device = get_device()
    print(f"Device: {get_device_info(device)}")
    X, y = load_dataset(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset loaded: total={len(X)}, train={len(X_train)}, test={len(X_test)}")

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for seed in seeds:
        model = FACNN(input_size=X.shape[1], wave_size=TARGET_WAVE_POINTS, dropout_rate=args.dropout)
        criterion = FACNNLoss(mode="logfft", wave_size=TARGET_WAVE_POINTS, beta=args.beta)
        run_dir = os.path.join(args.out_dir, f"seed_{seed}")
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
        metrics["seed"] = seed
        rows.append(metrics)
        print(
            f"[FACNN seed={seed}] R2={metrics['R2']:.4f} | NRMSE={metrics['NRMSE']:.4f} | "
            f"Peak={metrics['Peak_RelErr']:.4f} | Bub={metrics['Bubble_RelErr']:.4f} | "
            f"HF_Rel={metrics['HF_RelErr']:.4f} | HF_Log={metrics['HF_LogRMSE']:.4f} | "
            f"Train={metrics['train_time_s']:.1f}s | Inf={metrics['inf_ms_single']:.2f}ms"
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "facnn_metrics.csv"), index=False)

    if len(rows) > 1:
        summary_cols = ["R2", "NRMSE", "Peak_RelErr", "Bubble_RelErr", "HF_RelErr", "HF_LogRMSE", "LogFFT_RMSE"]
        print("\n=== Multi-Seed Summary (mean +/- std) ===")
        for col in summary_cols:
            print(f"  {col:<15}: {df[col].mean():.4f} +/- {df[col].std(ddof=0):.4f}")
    print(f"\nSaved checkpoints and metrics to: {args.out_dir}")


if __name__ == "__main__":
    main()
