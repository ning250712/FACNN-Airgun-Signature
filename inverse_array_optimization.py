#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
inverse_array_optimization.py
=============================
Surrogate-assisted discrete-step inverse airgun array design using a trained
FACNN checkpoint.

Optimizes a four-airgun square array subject to engineering bounds, discrete
parameter steps, and fixed total volume (sum(V_i) = V_tot):
  1. Initial_Random : Random feasible discrete-step starting array
  2. FACNN_Grad     : Differentiable straight-through Adam optimization
                      followed by greedy discrete neighborhood polish
  3. FACNN_PSO      : Derivative-free Particle Swarm Optimization over the
                      identical discrete feasible space

Exports optimized designs to CSV and Excel (32-column schema compatible with
the bubble-dynamics forward solver for closed-loop verification).

Usage:
  # First train FACNN (creates outputs/facnn/seed_42/best_model.pth):
  python facnn_model.py --seeds 42

  # Then run inverse array optimization:
  python inverse_array_optimization.py
  python inverse_array_optimization.py --checkpoint-dir outputs/facnn/seed_42 --grad-steps 250 --pso-iters 80
"""

import argparse
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from facnn_model import (
    FS,
    REPO_DIR,
    TARGET_WAVE_POINTS,
    FACNN,
    get_device,
    get_device_info,
)

warnings.filterwarnings("ignore")

DEFAULT_CKPT_DIR = os.path.join(REPO_DIR, "outputs", "facnn", "seed_42")
DEFAULT_OUT_DIR = os.path.join(REPO_DIR, "outputs", "inverse_design")

DEFAULT_BOUNDS = {
    "v_min": 2000.0,
    "v_max": 6000.0,
    "v_tot": 20000.0,
    "p_min": 600.0,
    "p_max": 1200.0,
    "z_min": 5.0,
    "z_max": 12.0,
    "L_min": 4.0,
    "L_max": 8.0,
}

DEFAULT_STEPS = {
    "v_step": 20.0,
    "p_step": 20.0,
    "z_step": 0.2,
    "L_step": 0.2,
}


# ============================================================================
# Feasible Parameterization & Discrete Engineering Quantization
# ============================================================================
def project_volumes_box_simplex(v_raw: torch.Tensor, v_min=2000.0, v_max=6000.0, v_tot=20000.0):
    """Differentiable projection onto {v in [v_min, v_max]^4 : sum(v) = v_tot}."""
    with torch.no_grad():
        lo = (v_raw.min(dim=-1, keepdim=True).values - v_max) - 100.0
        hi = (v_raw.max(dim=-1, keepdim=True).values - v_min) + 100.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            s = torch.clamp(v_raw - mid, min=v_min, max=v_max).sum(dim=-1, keepdim=True)
            lo = torch.where(s > v_tot, mid, lo)
            hi = torch.where(s <= v_tot, mid, hi)
        lam = 0.5 * (lo + hi)
    return torch.clamp(v_raw - lam, min=v_min, max=v_max)


def build_20d_array_tensor(v: torch.Tensor, p: torch.Tensor, z: torch.Tensor, L: torch.Tensor):
    """Assemble [B, 20] square-array tensor matching the dataset column order."""
    zeros = torch.zeros_like(L)
    return torch.stack([
        zeros, zeros, z, v[:, 0], p[:, 0],
        L,     zeros, z, v[:, 1], p[:, 1],
        L,     L,     z, v[:, 2], p[:, 2],
        zeros, L,     z, v[:, 3], p[:, 3],
    ], dim=-1)


def _quantize_1d_step(val, lo: float, hi: float, step: float):
    if step <= 0.0:
        return np.clip(val, lo, hi)
    q = lo + np.round((val - lo) / step) * step
    return np.round(np.clip(q, lo, hi), 4)


def quantize_single_np(v_np, p_np, z_val, L_val, bounds: dict, steps: dict):
    """Quantize one 4-gun design onto discrete steps while preserving sum(V_i) == v_tot."""
    v_step = steps["v_step"]
    if v_step > 0.0:
        v_q = bounds["v_min"] + np.round((v_np - bounds["v_min"]) / v_step) * v_step
        v_q = np.clip(v_q, bounds["v_min"], bounds["v_max"])
        diff = int(round((bounds["v_tot"] - v_q.sum()) / v_step))
        while diff != 0:
            delta = v_step if diff > 0 else -v_step
            cands = [i for i in range(4) if bounds["v_min"] - 1e-6 <= v_q[i] + delta <= bounds["v_max"] + 1e-6]
            if not cands:
                break
            best_i = max(cands, key=lambda i: (v_np[i] - v_q[i]) * np.sign(delta))
            v_q[best_i] += delta
            diff = int(round((bounds["v_tot"] - v_q.sum()) / v_step))
        v_q = np.round(v_q, 4).astype(np.float32)
    else:
        v_q = np.clip(v_np, bounds["v_min"], bounds["v_max"]).astype(np.float32)

    p_q = _quantize_1d_step(p_np, bounds["p_min"], bounds["p_max"], steps["p_step"]).astype(np.float32)
    z_q = float(_quantize_1d_step(z_val, bounds["z_min"], bounds["z_max"], steps["z_step"]))
    L_q = float(_quantize_1d_step(L_val, bounds["L_min"], bounds["L_max"], steps["L_step"]))
    return v_q, p_q, z_q, L_q


def quantize_batch_np(v_mat, p_mat, z_vec, L_vec, bounds: dict, steps: dict):
    bsz = v_mat.shape[0]
    vq_list = np.empty_like(v_mat, dtype=np.float32)
    pq_list = np.empty_like(p_mat, dtype=np.float32)
    zq_list = np.empty(bsz, dtype=np.float32)
    Lq_list = np.empty(bsz, dtype=np.float32)
    for i in range(bsz):
        vq, pq, zq, Lq = quantize_single_np(v_mat[i], p_mat[i], float(z_vec[i]), float(L_vec[i]), bounds, steps)
        vq_list[i], pq_list[i], zq_list[i], Lq_list[i] = vq, pq, zq, Lq
    return vq_list, pq_list, zq_list, Lq_list


def sample_random_initial_array(bounds: dict, steps: dict, seed: int, device: torch.device) -> dict:
    rng = np.random.RandomState(seed)
    v_raw = rng.uniform(bounds["v_min"], bounds["v_max"], size=(1, 4)).astype(np.float32)
    v_proj = project_volumes_box_simplex(
        torch.tensor(v_raw, device=device), bounds["v_min"], bounds["v_max"], bounds["v_tot"]
    )[0].cpu().numpy()
    p_init = rng.uniform(bounds["p_min"], bounds["p_max"], size=4).astype(np.float32)
    z_init = float(rng.uniform(bounds["z_min"], bounds["z_max"]))
    L_init = float(rng.uniform(bounds["L_min"], bounds["L_max"]))
    v_q, p_q, z_q, L_q = quantize_single_np(v_proj, p_init, z_init, L_init, bounds, steps)
    return {"v": v_q, "p": p_q, "z": z_q, "L": L_q}


def _bounded_logit(val, lo: float, hi: float):
    if hi <= lo + 1e-8:
        return np.zeros_like(val, dtype=np.float32)
    u = np.clip((np.asarray(val, dtype=np.float32) - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
    return np.log(u / (1.0 - u)).astype(np.float32)


# ============================================================================
# Seismic Source Design Objective & Exact Engineering Metrics
# ============================================================================
def compute_design_objective(wave: torch.Tensor, fs: float = FS, passband=(10.0, 250.0), hf_limit: float = 250.0):
    """Differentiable multi-objective array design loss (minimize):
      - Maximize Peak-to-Bubble Ratio (PBR) via smooth LogSumExp
      - Minimize passband (10-250 Hz) log-spectrum variance (flat broadband spectrum)
      - Penalize excess high-frequency (>250 Hz) energy fraction
    """
    eps = 1e-6
    shock_peak = torch.logsumexp(12.0 * torch.abs(wave[:, 5:60]), dim=1) / 12.0
    bubble_peak = torch.logsumexp(12.0 * torch.abs(wave[:, 200:700]), dim=1) / 12.0
    pbr = shock_peak / (bubble_peak + eps)

    mag = torch.abs(torch.fft.rfft(wave, dim=1))
    freqs = torch.fft.rfftfreq(wave.size(1), d=1.0 / fs).to(wave.device)

    pb_mask = (freqs >= passband[0]) & (freqs <= passband[1])
    pb_var = torch.var(torch.log(mag[:, pb_mask] + eps), dim=1)

    hf_mask = freqs > hf_limit
    hf_frac = torch.sum(mag[:, hf_mask].pow(2), dim=1) / (torch.sum(mag.pow(2), dim=1) + eps)

    return -pbr + 0.5 * pb_var + 10.0 * hf_frac


def evaluate_design_metrics(wave_np: np.ndarray, fs: float = FS) -> dict:
    """Compute exact (non-smoothed) engineering metrics for a predicted waveform."""
    shock_pk = float(np.max(np.abs(wave_np[5:60])))
    bubble_pk = float(np.max(np.abs(wave_np[200:700])))
    pbr = shock_pk / (bubble_pk + 1e-8)
    pk2pk = float(np.max(wave_np) - np.min(wave_np))

    mag = np.abs(np.fft.rfft(wave_np))
    freqs = np.fft.rfftfreq(len(wave_np), d=1.0 / fs)
    pb_mask = (freqs >= 10.0) & (freqs <= 250.0)
    pb_var = float(np.var(np.log(mag[pb_mask] + 1e-8)))
    hf_frac = float(np.sum(mag[freqs > 250.0] ** 2) / (np.sum(mag ** 2) + 1e-8))
    return {
        "Shock_Peak_barm": shock_pk,
        "Bubble_Peak_barm": bubble_pk,
        "PBR": pbr,
        "Peak_to_Peak_barm": pk2pk,
        "Passband_LogVar_10_250Hz": pb_var,
        "HF_Energy_Frac_gt250Hz": hf_frac,
    }


# ============================================================================
# Surrogate Wrapper & Optimizers
# ============================================================================
class FACNNSurrogate:
    """Frozen FACNN surrogate wrapper operating directly in physical units."""

    def __init__(self, checkpoint_dir: str, device: torch.device):
        ckpt_path = os.path.join(checkpoint_dir, "best_model.pth")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"FACNN checkpoint not found at '{ckpt_path}'. "
                f"Run 'python facnn_model.py --seeds 42' first."
            )
        self.device = device
        self.model = FACNN(input_size=20, wave_size=TARGET_WAVE_POINTS).to(device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        scaler_X = joblib.load(os.path.join(checkpoint_dir, "scaler_X.pkl"))
        scaler_y = joblib.load(os.path.join(checkpoint_dir, "scaler_y.pkl"))
        self.x_mean = torch.tensor(scaler_X.mean_, dtype=torch.float32, device=device)
        self.x_scale = torch.tensor(scaler_X.scale_, dtype=torch.float32, device=device)
        self.y_mean = torch.tensor(scaler_y.mean_, dtype=torch.float32, device=device)
        self.y_scale = torch.tensor(scaler_y.scale_, dtype=torch.float32, device=device)

    def predict(self, x_raw: torch.Tensor) -> torch.Tensor:
        x_norm = (x_raw - self.x_mean) / self.x_scale
        return self.model(x_norm) * self.y_scale + self.y_mean


def _eval_discrete_batch(surrogate: FACNNSurrogate, cand_list: list):
    dev = surrogate.device
    with torch.no_grad():
        v_t = torch.tensor(np.stack([c[0] for c in cand_list]), dtype=torch.float32, device=dev)
        p_t = torch.tensor(np.stack([c[1] for c in cand_list]), dtype=torch.float32, device=dev)
        z_t = torch.tensor([c[2] for c in cand_list], dtype=torch.float32, device=dev)
        L_t = torch.tensor([c[3] for c in cand_list], dtype=torch.float32, device=dev)
        x_t = build_20d_array_tensor(v_t, p_t, z_t, L_t)
        waves = surrogate.predict(x_t)
        losses = compute_design_objective(waves)
    return losses.cpu().numpy(), waves.cpu().numpy()


def polish_discrete_neighborhood(surrogate: FACNNSurrogate, v_init, p_init, z_init, L_init,
                                 bounds: dict, steps: dict, max_rounds: int = 10):
    """Greedy coordinate polish over +/-1 discrete step moves."""
    v_cur, p_cur, z_cur, L_cur = quantize_single_np(v_init, p_init, z_init, L_init, bounds, steps)
    losses, waves = _eval_discrete_batch(surrogate, [(v_cur, p_cur, z_cur, L_cur)])
    best_loss, best_wave = float(losses[0]), waves[0]
    v_step, p_step, z_step, L_step = steps["v_step"], steps["p_step"], steps["z_step"], steps["L_step"]

    for _ in range(max_rounds):
        cands = []
        if v_step > 0.0:
            for i in range(4):
                for j in range(4):
                    if i != j and v_cur[i] + v_step <= bounds["v_max"] + 1e-6 and v_cur[j] - v_step >= bounds["v_min"] - 1e-6:
                        vn = v_cur.copy()
                        vn[i] = round(vn[i] + v_step, 4)
                        vn[j] = round(vn[j] - v_step, 4)
                        cands.append((vn, p_cur.copy(), z_cur, L_cur))
        if p_step > 0.0:
            for i in range(4):
                for sgn in (-1.0, 1.0):
                    pv = round(p_cur[i] + sgn * p_step, 4)
                    if bounds["p_min"] - 1e-6 <= pv <= bounds["p_max"] + 1e-6:
                        pn = p_cur.copy()
                        pn[i] = np.clip(pv, bounds["p_min"], bounds["p_max"])
                        cands.append((v_cur.copy(), pn, z_cur, L_cur))
        if z_step > 0.0:
            for sgn in (-1.0, 1.0):
                zn = round(z_cur + sgn * z_step, 4)
                if bounds["z_min"] - 1e-6 <= zn <= bounds["z_max"] + 1e-6:
                    cands.append((v_cur.copy(), p_cur.copy(), float(np.clip(zn, bounds["z_min"], bounds["z_max"])), L_cur))
        if L_step > 0.0:
            for sgn in (-1.0, 1.0):
                Ln = round(L_cur + sgn * L_step, 4)
                if bounds["L_min"] - 1e-6 <= Ln <= bounds["L_max"] + 1e-6:
                    cands.append((v_cur.copy(), p_cur.copy(), z_cur, float(np.clip(Ln, bounds["L_min"], bounds["L_max"]))))

        if not cands:
            break
        c_losses, c_waves = _eval_discrete_batch(surrogate, cands)
        idx = int(np.argmin(c_losses))
        if float(c_losses[idx]) < best_loss - 1e-6:
            best_loss, best_wave = float(c_losses[idx]), c_waves[idx]
            v_cur, p_cur, z_cur, L_cur = cands[idx]
        else:
            break

    return best_loss, v_cur, p_cur, z_cur, L_cur, best_wave


def run_gradient_inverse_design(surrogate: FACNNSurrogate, bounds: dict, steps: dict,
                                init_array: dict, n_steps: int = 250, lr: float = 0.05, seed: int = 42):
    """Differentiable Straight-Through Estimator (STE) Adam + discrete polish."""
    torch.manual_seed(seed)
    dev = surrogate.device
    t0 = time.perf_counter()

    v_raw = torch.nn.Parameter(torch.tensor(init_array["v"][None, :], dtype=torch.float32, device=dev))
    p_logit = torch.nn.Parameter(torch.tensor(
        _bounded_logit(init_array["p"], bounds["p_min"], bounds["p_max"])[None, :], dtype=torch.float32, device=dev
    ))
    z_logit = torch.nn.Parameter(torch.tensor(
        [float(_bounded_logit(init_array["z"], bounds["z_min"], bounds["z_max"]))], dtype=torch.float32, device=dev
    ))
    L_logit = torch.nn.Parameter(torch.tensor(
        [float(_bounded_logit(init_array["L"], bounds["L_min"], bounds["L_max"]))], dtype=torch.float32, device=dev
    ))

    opt = torch.optim.Adam([
        {"params": [v_raw], "lr": lr * 400.0},
        {"params": [p_logit, z_logit, L_logit], "lr": lr},
    ])
    p_span = bounds["p_max"] - bounds["p_min"]
    z_span = bounds["z_max"] - bounds["z_min"]
    L_span = bounds["L_max"] - bounds["L_min"]

    best_loss = float("inf")
    best_tuple = None

    for _ in range(n_steps):
        opt.zero_grad()
        v_cont = project_volumes_box_simplex(v_raw, bounds["v_min"], bounds["v_max"], bounds["v_tot"])
        p_cont = bounds["p_min"] + p_span * torch.sigmoid(p_logit)
        z_cont = bounds["z_min"] + z_span * torch.sigmoid(z_logit)
        L_cont = bounds["L_min"] + L_span * torch.sigmoid(L_logit)

        with torch.no_grad():
            vq_np, pq_np, zq_np, Lq_np = quantize_batch_np(
                v_cont.detach().cpu().numpy(),
                p_cont.detach().cpu().numpy(),
                z_cont.detach().cpu().numpy(),
                L_cont.detach().cpu().numpy(),
                bounds, steps,
            )
            v_disc = torch.tensor(vq_np, dtype=torch.float32, device=dev)
            p_disc = torch.tensor(pq_np, dtype=torch.float32, device=dev)
            z_disc = torch.tensor(zq_np, dtype=torch.float32, device=dev)
            L_disc = torch.tensor(Lq_np, dtype=torch.float32, device=dev)

        # Straight-through estimator: discrete forward, continuous gradient backward
        v = v_cont + (v_disc - v_cont).detach()
        p = p_cont + (p_disc - p_cont).detach()
        z = z_cont + (z_disc - z_cont).detach()
        L = L_cont + (L_disc - L_cont).detach()

        wave = surrogate.predict(build_20d_array_tensor(v, p, z, L))
        loss_vec = compute_design_objective(wave)
        cur_loss = float(loss_vec[0].item())
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_tuple = (vq_np[0].copy(), pq_np[0].copy(), float(zq_np[0]), float(Lq_np[0]))
        loss_vec.mean().backward()
        opt.step()

    best_loss, v_f, p_f, z_f, L_f, w_f = polish_discrete_neighborhood(
        surrogate, *best_tuple, bounds=bounds, steps=steps
    )
    elapsed = time.perf_counter() - t0
    return {
        "label": "FACNN_Grad",
        "time_s": elapsed,
        "best_loss": best_loss,
        "v": v_f, "p": p_f, "z": z_f, "L": L_f,
        "wave": w_f,
        "metrics": evaluate_design_metrics(w_f),
    }


def run_pso_inverse_design(surrogate: FACNNSurrogate, bounds: dict, steps: dict,
                           init_array: dict, n_particles: int = 40, n_iters: int = 80, seed: int = 42):
    """Derivative-free Particle Swarm Optimization over the discrete feasible space."""
    rng = np.random.RandomState(seed)
    dev = surrogate.device
    t0 = time.perf_counter()

    lb = np.array([bounds["v_min"]] * 4 + [bounds["p_min"]] * 4 + [bounds["z_min"], bounds["L_min"]], dtype=np.float32)
    ub = np.array([bounds["v_max"]] * 4 + [bounds["p_max"]] * 4 + [bounds["z_max"], bounds["L_max"]], dtype=np.float32)
    pos = rng.uniform(lb, ub, size=(n_particles, 10)).astype(np.float32)
    pos[0, :4] = init_array["v"]
    pos[0, 4:8] = init_array["p"]
    pos[0, 8] = init_array["z"]
    pos[0, 9] = init_array["L"]
    vel = np.zeros_like(pos)

    def _eval(p_mat):
        with torch.no_grad():
            tp = torch.tensor(p_mat, dtype=torch.float32, device=dev)
            vc = project_volumes_box_simplex(tp[:, :4], bounds["v_min"], bounds["v_max"], bounds["v_tot"])
            pc = torch.clamp(tp[:, 4:8], bounds["p_min"], bounds["p_max"])
            zc = torch.clamp(tp[:, 8], bounds["z_min"], bounds["z_max"])
            Lc = torch.clamp(tp[:, 9], bounds["L_min"], bounds["L_max"])
            vq, pq, zq, Lq = quantize_batch_np(
                vc.cpu().numpy(), pc.cpu().numpy(), zc.cpu().numpy(), Lc.cpu().numpy(), bounds, steps
            )
            x = build_20d_array_tensor(
                torch.tensor(vq, dtype=torch.float32, device=dev),
                torch.tensor(pq, dtype=torch.float32, device=dev),
                torch.tensor(zq, dtype=torch.float32, device=dev),
                torch.tensor(Lq, dtype=torch.float32, device=dev),
            )
            waves = surrogate.predict(x)
            losses = compute_design_objective(waves)
        return losses.cpu().numpy(), vq, pq, zq, Lq, waves.cpu().numpy()

    scores, _, _, _, _, _ = _eval(pos)
    pbest_pos, pbest_scores = pos.copy(), scores.copy()
    gbest_idx = int(np.argmin(pbest_scores))
    gbest_pos, gbest_score = pbest_pos[gbest_idx].copy(), float(pbest_scores[gbest_idx])

    for _ in range(n_iters):
        r1 = rng.rand(n_particles, 10).astype(np.float32)
        r2 = rng.rand(n_particles, 10).astype(np.float32)
        vel = 0.7 * vel + 1.4 * r1 * (pbest_pos - pos) + 1.4 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, lb, ub)
        scores, _, _, _, _, _ = _eval(pos)
        imp = scores < pbest_scores
        pbest_pos[imp] = pos[imp]
        pbest_scores[imp] = scores[imp]
        cur = int(np.argmin(pbest_scores))
        if float(pbest_scores[cur]) < gbest_score:
            gbest_score = float(pbest_scores[cur])
            gbest_pos = pbest_pos[cur].copy()

    _, vf, pf, zf, Lf, wf = _eval(gbest_pos[None, :])
    elapsed = time.perf_counter() - t0
    return {
        "label": "FACNN_PSO",
        "time_s": elapsed,
        "best_loss": gbest_score,
        "v": vf[0], "p": pf[0], "z": float(zf[0]), "L": float(Lf[0]),
        "wave": wf[0],
        "metrics": evaluate_design_metrics(wf[0]),
    }


def export_solver_inputs(records: list, out_dir: str):
    """Export optimized array designs in the 32-column physical-solver input format."""
    rows = []
    for idx, rec in enumerate(records, start=1):
        v, p, z, L = rec["v"], rec["p"], rec["z"], rec["L"]
        rows.append([
            idx, rec["label"],
            0.0, 0.0, z, float(v[0]), float(p[0]), 0.0, 0.0, 0.0,
            L,   0.0, z, float(v[1]), float(p[1]), 0.0, 0.0, 0.0,
            L,   L,   z, float(v[2]), float(p[2]), 0.0, 0.0, 0.0,
            0.0, L,   z, float(v[3]), float(p[3]), 0.0,
        ])
    cols = ["ID", "Design"]
    for g in range(1, 5):
        cols.extend([f"G{g}_x", f"G{g}_y", f"G{g}_z", f"G{g}_V", f"G{g}_P", f"G{g}_pad1", f"G{g}_pad2", f"G{g}_pad3"])
    cols = cols[:32]
    df = pd.DataFrame(rows, columns=cols)
    df.to_excel(os.path.join(out_dir, "optimized_designs_for_solver.xlsx"), index=False)


# ============================================================================
# CLI Entry Point
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Surrogate-assisted inverse airgun array optimization.")
    p.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CKPT_DIR,
                   help="Directory containing best_model.pth, scaler_X.pkl, and scaler_y.pkl")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-seed", type=int, default=42)
    p.add_argument("--grad-steps", type=int, default=250)
    p.add_argument("--pso-iters", type=int, default=80)
    p.add_argument("--v-min", type=float, default=DEFAULT_BOUNDS["v_min"])
    p.add_argument("--v-max", type=float, default=DEFAULT_BOUNDS["v_max"])
    p.add_argument("--v-tot", type=float, default=DEFAULT_BOUNDS["v_tot"])
    p.add_argument("--p-min", type=float, default=DEFAULT_BOUNDS["p_min"])
    p.add_argument("--p-max", type=float, default=DEFAULT_BOUNDS["p_max"])
    p.add_argument("--z-min", type=float, default=DEFAULT_BOUNDS["z_min"])
    p.add_argument("--z-max", type=float, default=DEFAULT_BOUNDS["z_max"])
    p.add_argument("--l-min", type=float, default=DEFAULT_BOUNDS["L_min"])
    p.add_argument("--l-max", type=float, default=DEFAULT_BOUNDS["L_max"])
    p.add_argument("--v-step", type=float, default=DEFAULT_STEPS["v_step"])
    p.add_argument("--p-step", type=float, default=DEFAULT_STEPS["p_step"])
    p.add_argument("--z-step", type=float, default=DEFAULT_STEPS["z_step"])
    p.add_argument("--l-step", type=float, default=DEFAULT_STEPS["L_step"])
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    print(f"Device: {get_device_info(device)}")

    bounds = {
        "v_min": args.v_min, "v_max": args.v_max, "v_tot": args.v_tot,
        "p_min": args.p_min, "p_max": args.p_max,
        "z_min": args.z_min, "z_max": args.z_max,
        "L_min": args.l_min, "L_max": args.l_max,
    }
    steps = {
        "v_step": args.v_step, "p_step": args.p_step,
        "z_step": args.z_step, "L_step": args.l_step,
    }

    surrogate = FACNNSurrogate(args.checkpoint_dir, device)
    init_array = sample_random_initial_array(bounds, steps, seed=args.init_seed, device=device)

    init_losses, init_waves = _eval_discrete_batch(
        surrogate, [(init_array["v"], init_array["p"], init_array["z"], init_array["L"])]
    )
    res_init = {
        "label": "Initial_Random",
        "time_s": 0.0,
        "best_loss": float(init_losses[0]),
        "v": init_array["v"], "p": init_array["p"], "z": init_array["z"], "L": init_array["L"],
        "wave": init_waves[0],
        "metrics": evaluate_design_metrics(init_waves[0]),
    }

    res_grad = run_gradient_inverse_design(
        surrogate, bounds, steps, init_array=init_array, n_steps=args.grad_steps, seed=args.seed
    )
    res_pso = run_pso_inverse_design(
        surrogate, bounds, steps, init_array=init_array, n_iters=args.pso_iters, seed=args.seed
    )

    results = [res_init, res_grad, res_pso]
    summary_rows = []
    for r in results:
        summary_rows.append({
            "Design": r["label"],
            "Opt_Time_s": round(r["time_s"], 3),
            "Best_Obj": round(r["best_loss"], 4),
            "V_in3": [round(float(x), 1) for x in r["v"]],
            "P_psi": [round(float(x), 1) for x in r["p"]],
            "Depth_m": round(float(r["z"]), 2),
            "Spacing_m": round(float(r["L"]), 2),
            **{k: round(v, 4) for k, v in r["metrics"].items()},
        })

    df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(args.out_dir, "inverse_optimization_summary.csv")
    df.to_csv(out_csv, index=False)
    export_solver_inputs(results, args.out_dir)

    print("\n=== Surrogate-Assisted Inverse Array Design Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved optimization summary and solver inputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
