"""
5-Trajectory Unseen Ensemble Evaluation for 3D FNO Taylor-Green Vortex (Re = 1600).

Stages:
  1. Generate resumable 5-trajectory 64^3 test dataset (data/test_data_64_ensemble5.h5)
     by preserving data/test_data_64.h5[0] as Trajectory 0 and simulating 4 new unseen
     phase-shifted trajectories at 256^3 -> 64^3 using the double-precision CuPy RK4 solver.
  2. Evaluate Filtered DNS (256^3 -> 64^3), Native 64^3 Solver, 3D FNO (M=24 MSE),
     3D FNO (M=16 MSE), and 3D FNO (M=24 MSE + Div Loss, lambda_div=1e-2) across all 5
     trajectories, with an automated Trajectory 0 sanity check against prior benchmarks.
  3. Generate 3 publication-quality 300 DPI ensemble figures (mean +/- 1 std shaded bands).
  4. Export ensemble5_summary.json, ensemble5_summary.md, and logs/ensemble5_eval.log.
"""

import gc
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cupy as cp
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fno_model import FNO3d

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
})

SEED = 202605
N_TEST = 5
N_SIM = 256
N_SAVE = 64
T_END = 10.0
DT = 0.01
SNAPSHOT_DT = 0.1
NU = 0.000625
MIN_REL_L2_SEPARATION = 0.30


class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str):
        print(msg, flush=True)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")
            f.flush()


def free_cupy_pools():
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    gc.collect()


def free_torch_cuda(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def spectral_truncate_cupy(u_high, N_low, N_sim):
    """Exact spectral truncation matching scripts/1_generate_data.py and 5_baseline_and_benchmarks.py."""
    if u_high.shape[1] == N_low:
        return u_high.astype(cp.float32)

    u_hat_high = cp.fft.fftn(u_high.astype(cp.complex64), axes=(1, 2, 3))
    u_hat_low = cp.zeros((3, N_low, N_low, N_low), dtype=cp.complex64)

    half = N_low // 2
    u_hat_low[:, :half, :half, :half] = u_hat_high[:, :half, :half, :half]
    u_hat_low[:, -half:, :half, :half] = u_hat_high[:, -half:, :half, :half]
    u_hat_low[:, :half, -half:, :half] = u_hat_high[:, :half, -half:, :half]
    u_hat_low[:, -half:, -half:, :half] = u_hat_high[:, -half:, -half:, :half]
    u_hat_low[:, :half, :half, -half:] = u_hat_high[:, :half, :half, -half:]
    u_hat_low[:, -half:, :half, -half:] = u_hat_high[:, -half:, :half, -half:]
    u_hat_low[:, :half, -half:, -half:] = u_hat_high[:, :half, -half:, -half:]
    u_hat_low[:, -half:, -half:, -half:] = u_hat_high[:, -half:, -half:, -half:]

    u_low = cp.real(cp.fft.ifftn(u_hat_low, axes=(1, 2, 3)))
    return (u_low * (N_low / N_sim) ** 3).astype(cp.float32)


def run_pseudospectral_rk4_single(
    N_sim,
    N_save=None,
    u0_init=None,
    phase=(0.0, 0.0, 0.0),
    T=T_END,
    dt=DT,
    snapshot_dt=SNAPSHOT_DT,
    nu=NU,
):
    """
    Executes a single pseudo-spectral RK4 trajectory at grid resolution N_sim^3
    in float64/complex128 and returns (snapshots_float32, elapsed_sec, peak_vram_mib).
    """
    if N_save is None:
        N_save = N_sim

    timesteps = int(round(T / snapshot_dt)) + 1
    snap_interval = int(round(snapshot_dt / dt))

    free_cupy_pools()
    mempool = cp.get_default_memory_pool()

    x = cp.linspace(0, 2 * math.pi, N_sim, endpoint=False, dtype=cp.float64)
    X = cp.meshgrid(x, x, x, indexing="ij")

    kx = cp.fft.fftfreq(N_sim, 1.0 / N_sim).astype(cp.float64)
    ky = kx
    kz = cp.fft.rfftfreq(N_sim, 1.0 / N_sim).astype(cp.float64)
    K = cp.array(cp.meshgrid(kx, ky, kz, indexing="ij"))

    K2 = cp.sum(K * K, axis=0)
    K2_safe = cp.where(K2 == 0, 1.0, K2)
    K_over_K2 = K / K2_safe

    kmax_dealias = 2.0 / 3.0 * (N_sim / 2 + 1)
    dealias = (
        (cp.abs(K[0]) < kmax_dealias)
        & (cp.abs(K[1]) < kmax_dealias)
        & (cp.abs(K[2]) < kmax_dealias)
    )

    U = cp.empty((3, N_sim, N_sim, N_sim), dtype=cp.float64)
    if u0_init is not None:
        U[:] = cp.asarray(u0_init.transpose(3, 0, 1, 2), dtype=cp.float64)
    else:
        px, py, pz = phase
        U[0] = cp.sin(X[0] + px) * cp.cos(X[1] + py) * cp.cos(X[2] + pz)
        U[1] = -cp.cos(X[0] + px) * cp.sin(X[1] + py) * cp.cos(X[2] + pz)
        U[2] = 0.0

    U_hat = cp.empty((3, N_sim, N_sim, N_sim // 2 + 1), dtype=cp.complex128)
    for i in range(3):
        U_hat[i] = cp.fft.rfftn(U[i], axes=(0, 1, 2))

    U_hat0 = cp.empty_like(U_hat)
    U_hat1 = cp.empty_like(U_hat)
    dU = cp.empty_like(U_hat)
    curl = cp.empty_like(U)
    P_hat = cp.empty((N_sim, N_sim, N_sim // 2 + 1), dtype=cp.complex128)

    snapshots = np.empty((timesteps, N_save, N_save, N_save, 3), dtype=np.float32)
    snapshots[0] = cp.asnumpy(spectral_truncate_cupy(U, N_save, N_sim)).transpose(1, 2, 3, 0)

    b_rk = [0.5, 0.5, 1.0, 0.0]
    a_rk = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0]

    t = 0.0
    tstep = 0
    snap_idx = 1

    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()

    while t < T - 1e-5:
        t += dt
        tstep += 1
        U_hat0[:] = U_hat
        U_hat1[:] = U_hat

        for rk in range(4):
            if rk > 0:
                for i in range(3):
                    U[i] = cp.fft.irfftn(U_hat[i], axes=(0, 1, 2))

            curl[0] = cp.fft.irfftn(1j * (K[1] * U_hat[2] - K[2] * U_hat[1]), axes=(0, 1, 2))
            curl[1] = cp.fft.irfftn(1j * (K[2] * U_hat[0] - K[0] * U_hat[2]), axes=(0, 1, 2))
            curl[2] = cp.fft.irfftn(1j * (K[0] * U_hat[1] - K[1] * U_hat[0]), axes=(0, 1, 2))

            dU[0] = cp.fft.rfftn(U[1] * curl[2] - U[2] * curl[1], axes=(0, 1, 2))
            dU[1] = cp.fft.rfftn(U[2] * curl[0] - U[0] * curl[2], axes=(0, 1, 2))
            dU[2] = cp.fft.rfftn(U[0] * curl[1] - U[1] * curl[0], axes=(0, 1, 2))

            dU *= dealias
            P_hat[:] = cp.sum(dU * K_over_K2, axis=0)
            dU -= P_hat * K
            dU -= nu * K2 * U_hat

            if rk < 3:
                U_hat[:] = U_hat0 + b_rk[rk] * dt * dU
            U_hat1 += a_rk[rk] * dt * dU

        U_hat[:] = U_hat1
        for i in range(3):
            U[i] = cp.fft.irfftn(U_hat[i], axes=(0, 1, 2))

        if (tstep % snap_interval == 0) and snap_idx < timesteps:
            snapshots[snap_idx] = cp.asnumpy(spectral_truncate_cupy(U, N_save, N_sim)).transpose(
                1, 2, 3, 0
            )
            snap_idx += 1

    cp.cuda.Device().synchronize()
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mib = mempool.total_bytes() / (1024**2)

    del U, U_hat, U_hat0, U_hat1, dU, curl, P_hat, x, X, K, K2, K2_safe, K_over_K2, dealias
    free_cupy_pools()

    return snapshots, elapsed_sec, peak_vram_mib


def build_tgv_initial_64(phase, N=N_SAVE):
    px, py, pz = phase
    x = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False, dtype=np.float64)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u0 = np.zeros((N, N, N, 3), dtype=np.float32)
    u0[..., 0] = (np.sin(X + px) * np.cos(Y + py) * np.cos(Z + pz)).astype(np.float32)
    u0[..., 1] = (-np.cos(X + px) * np.sin(Y + py) * np.cos(Z + pz)).astype(np.float32)
    return u0


def recover_phase_from_u0(u0_64):
    """Recovers exact (px, py, pz) in [0, 2*pi)^3 from a TGV initial frame at 64^3."""
    N = u0_64.shape[0]
    x = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False, dtype=np.float64)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    ix = np.unravel_index(np.argmax(np.abs(u0_64[..., 0])), u0_64[..., 0].shape)

    fx = u0_64[:, ix[1], ix[2], 0].astype(np.float64)
    fy = u0_64[ix[0], :, ix[2], 0].astype(np.float64)
    fz = u0_64[ix[0], ix[1], :, 0].astype(np.float64)

    def fit_trig(arr, is_sin):
        c = np.mean(arr * np.cos(x)) * 2.0
        s = np.mean(arr * np.sin(x)) * 2.0
        return (math.atan2(c, s) if is_sin else math.atan2(-s, c)) % (2.0 * math.pi)

    px0 = fit_trig(fx, is_sin=True)
    py0 = fit_trig(fy, is_sin=False)
    pz0 = fit_trig(fz, is_sin=False)

    best_err = float("inf")
    best_p = None
    for sx in (0.0, math.pi):
        for sy in (0.0, math.pi):
            for sz in (0.0, math.pi):
                px = (px0 + sx) % (2.0 * math.pi)
                py = (py0 + sy) % (2.0 * math.pi)
                pz = (pz0 + sz) % (2.0 * math.pi)
                ux = np.sin(X + px) * np.cos(Y + py) * np.cos(Z + pz)
                uy = -np.cos(X + px) * np.sin(Y + py) * np.cos(Z + pz)
                err = max(
                    float(np.max(np.abs(ux - u0_64[..., 0]))),
                    float(np.max(np.abs(uy - u0_64[..., 1]))),
                )
                if err < best_err:
                    best_err = err
                    best_p = (px, py, pz)

    if best_err > 1e-4:
        raise RuntimeError(f"Failed to recover TGV phase from test_data_64.h5 (max err={best_err:.3e})")
    return best_p, best_err


def compute_out_of_sample_separation(test_u0_list, train_u0_list):
    """Computes t=0 relative L2 distances vs train set and pairwise within test set."""
    per_test = []
    min_vs_train_all = float("inf")
    for idx, u0 in enumerate(test_u0_list):
        dists_train = [
            float(np.linalg.norm(u0 - tr) / np.linalg.norm(tr))
            for tr in train_u0_list
        ]
        dists_test = [
            float(np.linalg.norm(u0 - test_u0_list[j]) / np.linalg.norm(test_u0_list[j]))
            for j in range(len(test_u0_list))
            if j != idx
        ]
        min_tr = min(dists_train)
        min_te = min(dists_test) if dists_test else float("inf")
        min_vs_train_all = min(min_vs_train_all, min_tr)
        per_test.append({
            "traj_idx": idx,
            "min_rel_l2_vs_train": round(min_tr, 6),
            "max_rel_l2_vs_train": round(max(dists_train), 6),
            "min_rel_l2_vs_other_test": round(min_te, 6),
            "dists_vs_train": [round(d, 6) for d in dists_train],
        })

    pairwise_test = []
    for i in range(len(test_u0_list)):
        for j in range(i + 1, len(test_u0_list)):
            d = float(np.linalg.norm(test_u0_list[i] - test_u0_list[j]) / np.linalg.norm(test_u0_list[j]))
            pairwise_test.append(d)

    return {
        "threshold": MIN_REL_L2_SEPARATION,
        "min_rel_l2_vs_train_overall": round(min_vs_train_all, 6),
        "min_pairwise_test_rel_l2": round(min(pairwise_test), 6),
        "per_trajectory": per_test,
    }


def stage1_generate_ensemble(train_h5: Path, test0_h5: Path, ens_h5: Path, logger: Logger):
    logger.log("=" * 72)
    logger.log("STAGE 1: Generating 5-Trajectory Unseen Test Dataset")
    logger.log("=" * 72)

    with h5py.File(train_h5, "r") as f_tr:
        n_train = f_tr["velocity"].shape[0]
        train_u0 = [f_tr["velocity"][s, 0].copy() for s in range(n_train)]
    logger.log(f"Loaded {n_train} training initial frames (t=0) from {train_h5}")

    with h5py.File(test0_h5, "r") as f_t0:
        traj0 = f_t0["velocity"][0].copy()  # (101, 64, 64, 64, 3)

    phase0, rec_err = recover_phase_from_u0(traj0[0])
    logger.log(
        f"Recovered Trajectory 0 phase shift: ({phase0[0]:.6f}, {phase0[1]:.6f}, {phase0[2]:.6f}) "
        f"[max abs err={rec_err:.3e}]"
    )

    if ens_h5.exists():
        logger.log(f"Found existing {ens_h5}; inspecting attributes for resumption...")
        with h5py.File(ens_h5, "r+") as f_ens:
            phase_shifts = np.array(f_ens.attrs["phase_shifts"], dtype=np.float64)
            completed_flags = np.array(f_ens.attrs["completed_flags"], dtype=bool)
            dns_wall_time_s = np.array(
                f_ens.attrs.get("dns_wall_time_s", np.full(N_TEST, np.nan)), dtype=np.float64
            )
            dns_peak_vram_mib = np.array(
                f_ens.attrs.get("dns_peak_vram_mib", np.full(N_TEST, np.nan)), dtype=np.float64
            )
            if not completed_flags[0]:
                f_ens["velocity"][0] = traj0
                completed_flags[0] = True
                f_ens.attrs["completed_flags"] = completed_flags
                f_ens.flush()
                logger.log("Copied Trajectory 0 from data/test_data_64.h5 into index 0.")
        test_u0_list = [traj0[0]] + [build_tgv_initial_64(tuple(phase_shifts[i])) for i in range(1, N_TEST)]
    else:
        rng = np.random.default_rng(SEED)
        phase_shifts = np.zeros((N_TEST, 3), dtype=np.float64)
        phase_shifts[0] = phase0
        test_u0_list = [traj0[0]]

        for i in range(1, N_TEST):
            attempts = 0
            while True:
                attempts += 1
                cand_phase = rng.uniform(0.0, 2.0 * math.pi, size=3)
                cand_u0 = build_tgv_initial_64(tuple(cand_phase))
                min_tr = min(float(np.linalg.norm(cand_u0 - tr) / np.linalg.norm(tr)) for tr in train_u0)
                min_te = min(float(np.linalg.norm(cand_u0 - prev) / np.linalg.norm(prev)) for prev in test_u0_list)
                if min(min_tr, min_te) >= MIN_REL_L2_SEPARATION:
                    phase_shifts[i] = cand_phase
                    test_u0_list.append(cand_u0)
                    logger.log(
                        f"Sampled Trajectory {i} phase=({cand_phase[0]:.5f}, {cand_phase[1]:.5f}, {cand_phase[2]:.5f}) "
                        f"after {attempts} attempt(s) | min_rel_l2_train={min_tr:.4f}, min_rel_l2_test={min_te:.4f}"
                    )
                    break
                logger.log(
                    f"Resampling Trajectory {i} (attempt {attempts}): min sep {min(min_tr, min_te):.4f} < {MIN_REL_L2_SEPARATION}"
                )

        completed_flags = np.array([True, False, False, False, False], dtype=bool)
        dns_wall_time_s = np.full(N_TEST, np.nan, dtype=np.float64)
        dns_peak_vram_mib = np.full(N_TEST, np.nan, dtype=np.float64)

        ens_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(ens_h5, "w") as f_ens:
            ds = f_ens.create_dataset(
                "velocity",
                shape=(N_TEST, 101, N_SAVE, N_SAVE, N_SAVE, 3),
                dtype="float32",
                chunks=(1, 1, N_SAVE, N_SAVE, N_SAVE, 3),
                compression="lzf",
            )
            ds[0] = traj0
            f_ens.attrs["phase_shifts"] = phase_shifts
            f_ens.attrs["seed"] = int(SEED)
            f_ens.attrs["completed_flags"] = completed_flags
            f_ens.attrs["dns_wall_time_s"] = dns_wall_time_s
            f_ens.attrs["dns_peak_vram_mib"] = dns_peak_vram_mib
            f_ens.flush()
        logger.log(f"Initialized {ens_h5} with Trajectory 0 from {test0_h5}.")

    del traj0
    gc.collect()

    sep_report = compute_out_of_sample_separation(test_u0_list, train_u0)
    logger.log(
        f"Out-of-sample check: overall min rel L2 vs train = {sep_report['min_rel_l2_vs_train_overall']:.4f}, "
        f"min pairwise test rel L2 = {sep_report['min_pairwise_test_rel_l2']:.4f}"
    )
    for row in sep_report["per_trajectory"]:
        logger.log(
            f"  Traj {row['traj_idx']}: min_vs_train={row['min_rel_l2_vs_train']:.4f}, "
            f"max_vs_train={row['max_rel_l2_vs_train']:.4f}, "
            f"min_vs_test={row['min_rel_l2_vs_other_test']:.4f}"
        )

    # Simulate any incomplete trajectories 1..4
    for i in range(1, N_TEST):
        if completed_flags[i]:
            logger.log(f"Trajectory {i} already completed in {ens_h5}; skipping 256^3 DNS generation.")
            continue

        px, py, pz = phase_shifts[i]
        logger.log(
            f"Generating Trajectory {i}/{N_TEST - 1} (256^3 -> 64^3 RK4) with phase=({px:.5f}, {py:.5f}, {pz:.5f})..."
        )
        snaps, elapsed_s, peak_mib = run_pseudospectral_rk4_single(
            N_sim=N_SIM,
            N_save=N_SAVE,
            phase=(float(px), float(py), float(pz)),
        )
        if not np.all(np.isfinite(snaps)):
            raise RuntimeError(f"Non-finite values encountered while generating Trajectory {i}")

        with h5py.File(ens_h5, "r+") as f_ens:
            f_ens["velocity"][i] = snaps
            completed_flags[i] = True
            dns_wall_time_s[i] = elapsed_s
            dns_peak_vram_mib[i] = peak_mib
            f_ens.attrs["completed_flags"] = completed_flags
            f_ens.attrs["dns_wall_time_s"] = dns_wall_time_s
            f_ens.attrs["dns_peak_vram_mib"] = dns_peak_vram_mib
            f_ens.flush()

        logger.log(
            f"  Saved Trajectory {i} -> {ens_h5} | wall_time={elapsed_s:.2f} s | peak_cupy_vram={peak_mib:.1f} MiB"
        )
        del snaps
        free_cupy_pools()

    free_cupy_pools()
    return sep_report, dns_wall_time_s, dns_peak_vram_mib


def run_fno_rollout(weights_path: Path, u0_64: np.ndarray, num_steps: int, device, modes: int, width: int):
    free_torch_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = FNO3d(modes=modes, width=width).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    pred_traj = np.empty((num_steps + 1, *u0_64.shape), dtype=np.float32)
    pred_traj[0] = u0_64

    with torch.no_grad():
        u_curr = torch.tensor(u0_64, dtype=torch.float32, device=device).unsqueeze(0)
        # Warmup pass to exclude one-time cuFFT plan initialization
        _ = model(u_curr)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for step in range(1, num_steps + 1):
            u_curr = u_curr + model(u_curr)
            pred_traj[step] = u_curr.squeeze(0).cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        rollout_sec = time.perf_counter() - t0

    peak_vram_mib = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    del model, u_curr
    free_torch_cuda(device)
    return pred_traj, rollout_sec, peak_vram_mib


def compute_physics_and_div_metrics(pred_traj: np.ndarray, ref_traj: np.ndarray, device):
    """
    Computes per-timestep KE, Enstrophy, and RMS divergence (matching scripts 5, 7, 8)
    plus scalar error metrics against ref_traj.
    """
    assert np.all(np.isfinite(pred_traj)), "Non-finite values in predicted trajectory!"
    assert np.all(np.isfinite(ref_traj)), "Non-finite values in reference trajectory!"

    N = pred_traj.shape[1]
    k_1d = torch.fft.fftfreq(N, d=1.0 / N, device=device)
    kz_1d = torch.fft.rfftfreq(N, d=1.0 / N, device=device)
    kx, ky, kz = torch.meshgrid(k_1d, k_1d, kz_1d, indexing="ij")

    ke_p, enst_p, div_p = [], [], []
    ke_r, enst_r, div_r = [], [], []

    with torch.no_grad():
        for step in range(pred_traj.shape[0]):
            up_grid = torch.tensor(pred_traj[step], dtype=torch.float32, device=device).unsqueeze(0)
            ur_grid = torch.tensor(ref_traj[step], dtype=torch.float32, device=device).unsqueeze(0)

            up = up_grid.permute(0, 4, 1, 2, 3)
            ur = ur_grid.permute(0, 4, 1, 2, 3)

            ke_p.append(0.5 * torch.mean(torch.sum(up * up, dim=1)).item())
            ke_r.append(0.5 * torch.mean(torch.sum(ur * ur, dim=1)).item())

            up_hat = torch.fft.rfftn(up, dim=(2, 3, 4))
            ur_hat = torch.fft.rfftn(ur, dim=(2, 3, 4))

            cx_p = torch.fft.irfftn(1j * (ky * up_hat[:, 2] - kz * up_hat[:, 1]), s=(N, N, N))
            cy_p = torch.fft.irfftn(1j * (kz * up_hat[:, 0] - kx * up_hat[:, 2]), s=(N, N, N))
            cz_p = torch.fft.irfftn(1j * (kx * up_hat[:, 1] - ky * up_hat[:, 0]), s=(N, N, N))
            enst_p.append((0.5 * torch.mean(cx_p**2 + cy_p**2 + cz_p**2)).item())

            cx_r = torch.fft.irfftn(1j * (ky * ur_hat[:, 2] - kz * ur_hat[:, 1]), s=(N, N, N))
            cy_r = torch.fft.irfftn(1j * (kz * ur_hat[:, 0] - kx * ur_hat[:, 2]), s=(N, N, N))
            cz_r = torch.fft.irfftn(1j * (kx * ur_hat[:, 1] - ky * ur_hat[:, 0]), s=(N, N, N))
            enst_r.append((0.5 * torch.mean(cx_r**2 + cy_r**2 + cz_r**2)).item())

            div_hat_p = 1j * (kx * up_hat[:, 0] + ky * up_hat[:, 1] + kz * up_hat[:, 2])
            div_u_p = torch.fft.irfftn(div_hat_p, s=(N, N, N), dim=(1, 2, 3))
            div_p.append(torch.sqrt(torch.mean(div_u_p**2)).item())

            div_hat_r = 1j * (kx * ur_hat[:, 0] + ky * ur_hat[:, 1] + kz * ur_hat[:, 2])
            div_u_r = torch.fft.irfftn(div_hat_r, s=(N, N, N), dim=(1, 2, 3))
            div_r.append(torch.sqrt(torch.mean(div_u_r**2)).item())

    ke_p, ke_r = np.array(ke_p, dtype=np.float64), np.array(ke_r, dtype=np.float64)
    enst_p, enst_r = np.array(enst_p, dtype=np.float64), np.array(enst_r, dtype=np.float64)
    div_p, div_r = np.array(div_p, dtype=np.float64), np.array(div_r, dtype=np.float64)

    metrics = {
        "u_rel_l2_pct": round(float(np.linalg.norm(pred_traj - ref_traj) / np.linalg.norm(ref_traj)) * 100.0, 3),
        "ke_rel_l2_pct": round(float(np.linalg.norm(ke_p - ke_r) / np.linalg.norm(ke_r)) * 100.0, 3),
        "enst_rel_l2_pct": round(float(np.linalg.norm(enst_p - enst_r) / np.linalg.norm(enst_r)) * 100.0, 3),
        "ke_final_err_pct": round(float(abs(ke_p[-1] - ke_r[-1]) / abs(ke_r[-1])) * 100.0, 3),
        "enst_peak_err_pct": round(float(abs(enst_p.max() - enst_r.max()) / abs(enst_r.max())) * 100.0, 3),
        "mean_div_rms": float(np.mean(div_p)),
        "final_div_rms": float(div_p[-1]),
    }
    return ke_p, enst_p, div_p, ke_r, enst_r, div_r, metrics


def run_traj0_sanity_check(traj0_metrics: dict, logger: Logger):
    """Verifies Trajectory 0 reproduces previously reported single-trajectory metrics."""
    expected = {
        "fno_m24_mse": {
            "u_rel_l2_pct": (4.716, 0.02),
            "ke_rel_l2_pct": (0.089, 0.01),
            "enst_rel_l2_pct": (1.623, 0.02),
            "ke_final_err_pct": (0.106, 0.01),
            "enst_peak_err_pct": (2.369, 0.02),
            "mean_div_rms": (0.118823, 1e-3),
            "final_div_rms": (0.318696, 1e-3),
        },
        "fno_m16_mse": {
            "u_rel_l2_pct": (8.828, 0.02),
            "ke_rel_l2_pct": (0.581, 0.01),
            "enst_rel_l2_pct": (1.956, 0.02),
            "ke_final_err_pct": (3.345, 0.02),
            "enst_peak_err_pct": (2.559, 0.02),
        },
        "fno_m24_div": {
            "u_rel_l2_pct": (3.685, 0.02),
            "ke_rel_l2_pct": (0.376, 0.01),
            "enst_rel_l2_pct": (1.494, 0.02),
            "enst_peak_err_pct": (1.738, 0.02),
            "mean_div_rms": (0.075010, 1e-3),
            "final_div_rms": (0.197134, 1e-3),
        },
        "native_64": {
            "u_rel_l2_pct": (33.528, 0.05),
            "ke_rel_l2_pct": (1.013, 0.02),
            "enst_rel_l2_pct": (43.942, 0.05),
            "ke_final_err_pct": (4.734, 0.05),
            "enst_peak_err_pct": (45.384, 0.05),
        },
        "filtered_dns": {
            "mean_div_rms": (0.03841, 1e-3),
            "final_div_rms": (0.1029, 1e-3),
        },
    }

    logger.log("-" * 72)
    logger.log("TRAJECTORY 0 SANITY CHECK vs. PRIOR BENCHMARKS")
    logger.log("-" * 72)
    all_passed = True
    checks = []
    for cfg_key, metric_map in expected.items():
        observed_cfg = traj0_metrics[cfg_key]
        for metric_name, (exp_val, tol) in metric_map.items():
            obs_val = observed_cfg[metric_name]
            diff = abs(obs_val - exp_val)
            passed = diff <= tol
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False
            checks.append({
                "config": cfg_key,
                "metric": metric_name,
                "expected": exp_val,
                "observed": obs_val,
                "tol": tol,
                "status": status,
            })
            logger.log(
                f"  [{status}] {cfg_key:14s} | {metric_name:18s}: "
                f"observed={obs_val:.6g}, expected={exp_val:.6g} (|diff|={diff:.3g} <= {tol})"
            )

    overall = "PASS" if all_passed else "FAIL"
    logger.log(f"Trajectory 0 Sanity Check Overall: {overall}")
    if not all_passed:
        raise RuntimeError("Trajectory 0 sanity check FAILED! Aborting before remaining ensemble reporting.")
    return {"overall": overall, "checks": checks}


def aggregate_metric_list(values):
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.array(clean, dtype=np.float64)
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": std_val,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def fmt_pm(stat_dict, fmt=".3f", sci=False):
    if stat_dict["mean"] is None:
        return "N/A"
    m, s = stat_dict["mean"], stat_dict["std"]
    if sci:
        return f"{m:.3e} ± {s:.3e}"
    return f"{m:{fmt}} ± {s:{fmt}}"


def plot_ensemble_figures(fig_dir: Path, times: np.ndarray, series: dict, logger: Logger):
    fig_dir.mkdir(parents=True, exist_ok=True)

    def plot_band(ax, mean, std, style, label, color=None, lw=2.0, linestyle=None, clip_min=None):
        plot_mean = np.maximum(mean, clip_min) if clip_min is not None else mean
        lower = np.maximum(mean - std, clip_min) if clip_min is not None else (mean - std)
        upper = mean + std
        kwargs = {"lw": lw, "label": label}
        if color is not None:
            kwargs["color"] = color
        if linestyle is not None:
            kwargs["linestyle"] = linestyle
        if style:
            line = ax.plot(times, plot_mean, style, **kwargs)[0]
        else:
            line = ax.plot(times, plot_mean, **kwargs)[0]
        ax.fill_between(times, lower, upper, color=line.get_color(), alpha=0.2)

    # 1. fig4_ensemble5_native64_vs_fno_fdns.png
    fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, qty_key, title, ylabel in [
        (ax1, "ke", "Kinetic Energy Decay vs. Time", r"Kinetic Energy $E_k(t)$"),
        (ax2, "enst", "Enstrophy Evolution vs. Time", r"Enstrophy $\mathcal{E}(t)$"),
    ]:
        plot_band(
            ax,
            series["filtered_dns"][f"{qty_key}_mean"],
            series["filtered_dns"][f"{qty_key}_std"],
            "k-",
            r"Filtered DNS ($256^3 \rightarrow 64^3$)",
            lw=2.0,
        )
        plot_band(
            ax,
            series["fno_m24_mse"][f"{qty_key}_mean"],
            series["fno_m24_mse"][f"{qty_key}_std"],
            "r--",
            r"3D FNO Surrogate ($64^3$, $M = 24$)",
            lw=2.0,
        )
        plot_band(
            ax,
            series["native_64"][f"{qty_key}_mean"],
            series["native_64"][f"{qty_key}_std"],
            None,
            r"Native Solver ($64^3$)",
            color="tab:blue",
            linestyle="-.",
            lw=1.8,
        )
        ax.set_title(title)
        ax.set_xlabel("Dimensionless Time $t$")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig4_path = fig_dir / "fig4_ensemble5_native64_vs_fno_fdns.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close(fig4)
    logger.log(f"Saved -> {fig4_path}")

    # 2. fig7_ensemble5_ablation_modes16_vs_24.png
    fig7, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, qty_key, title, ylabel in [
        (ax1, "ke", "Spectral Bandwidth Ablation: Kinetic Energy", r"Kinetic Energy $E_k(t)$"),
        (ax2, "enst", "Spectral Bandwidth Ablation: Enstrophy", r"Enstrophy $\mathcal{E}(t)$"),
    ]:
        plot_band(
            ax,
            series["filtered_dns"][f"{qty_key}_mean"],
            series["filtered_dns"][f"{qty_key}_std"],
            "k-",
            r"Filtered DNS ($256^3 \rightarrow 64^3$)",
            lw=2.0,
        )
        plot_band(
            ax,
            series["fno_m24_mse"][f"{qty_key}_mean"],
            series["fno_m24_mse"][f"{qty_key}_std"],
            "r--",
            r"3D FNO ($M = 24$, $64^3$)",
            lw=2.0,
        )
        plot_band(
            ax,
            series["fno_m16_mse"][f"{qty_key}_mean"],
            series["fno_m16_mse"][f"{qty_key}_std"],
            None,
            r"3D FNO ($M = 16$, $64^3$)",
            color="tab:blue",
            linestyle="-.",
            lw=1.8,
        )
        ax.set_title(title)
        ax.set_xlabel("Dimensionless Time $t$")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig7_path = fig_dir / "fig7_ensemble5_ablation_modes16_vs_24.png"
    plt.savefig(fig7_path, dpi=300)
    plt.close(fig7)
    logger.log(f"Saved -> {fig7_path}")

    # 3. fig8_ensemble5_ablation_div_loss.png
    fig8, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    plot_band(
        ax1,
        series["filtered_dns"]["enst_mean"],
        series["filtered_dns"]["enst_std"],
        "k-",
        r"Filtered DNS ($256^3 \rightarrow 64^3$)",
        lw=2.0,
    )
    plot_band(
        ax1,
        series["fno_m24_mse"]["enst_mean"],
        series["fno_m24_mse"]["enst_std"],
        "r--",
        r"3D FNO MSE-Only ($\lambda_{\mathrm{div}} = 0$)",
        lw=2.0,
    )
    plot_band(
        ax1,
        series["fno_m24_div"]["enst_mean"],
        series["fno_m24_div"]["enst_std"],
        None,
        r"3D FNO + Div Loss ($\lambda_{\mathrm{div}} = 10^{-2}$)",
        color="tab:blue",
        linestyle="-.",
        lw=1.8,
    )
    ax1.set_title("Enstrophy Evolution: MSE vs. Divergence-Regularized")
    ax1.set_xlabel("Dimensionless Time $t$")
    ax1.set_ylabel(r"Enstrophy $\mathcal{E}(t)$")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_yscale("log")
    plot_band(
        ax2,
        series["fno_m24_mse"]["div_mean"],
        series["fno_m24_mse"]["div_std"],
        "r--",
        r"MSE-Only ($\lambda_{\mathrm{div}} = 0$)",
        lw=2.0,
        clip_min=1e-12,
    )
    plot_band(
        ax2,
        series["fno_m24_div"]["div_mean"],
        series["fno_m24_div"]["div_std"],
        None,
        r"+ Div Loss ($\lambda_{\mathrm{div}} = 10^{-2}$)",
        color="tab:blue",
        linestyle="-.",
        lw=1.8,
        clip_min=1e-12,
    )
    plot_band(
        ax2,
        series["filtered_dns"]["div_mean"],
        series["filtered_dns"]["div_std"],
        "k:",
        r"Filtered DNS Reference",
        lw=1.5,
        clip_min=1e-12,
    )
    ax2.set_title(r"Divergence Residual $\|\nabla \cdot \mathbf{u}\|_{\mathrm{rms}}$ vs. Time")
    ax2.set_xlabel("Dimensionless Time $t$")
    ax2.set_ylabel(r"RMS Divergence $\|\nabla \cdot \mathbf{u}\|_{\mathrm{rms}}$")
    ax2.legend()
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig8_path = fig_dir / "fig8_ensemble5_ablation_div_loss.png"
    plt.savefig(fig8_path, dpi=300)
    plt.close(fig8)
    logger.log(f"Saved -> {fig8_path}")


def build_markdown_report(summary: dict, per_traj: dict, sep_report: dict, sanity: dict) -> str:
    lines = [
        "# 5-Trajectory Unseen Test Ensemble Evaluation ($N_{\\mathrm{test}} = 5$, $Re = 1600$)",
        "",
        f"- **Seed**: `{SEED}` (Trajectory 0 preserved from `data/test_data_64.h5`; Trajectories 1–4 newly simulated at $256^3 \\rightarrow 64^3$)",
        f"- **Out-of-Sample Separation ($t=0$)**: min rel. $L_2$ vs. training set = `{sep_report['min_rel_l2_vs_train_overall']:.4f}`, min pairwise test rel. $L_2$ = `{sep_report['min_pairwise_test_rel_l2']:.4f}`",
        f"- **Trajectory 0 Sanity Check**: **{sanity['overall']}**",
        "- **Aggregation**: Sample mean $\\pm$ sample standard deviation (`ddof=1`) across $N_{\\mathrm{test}} = 5$ (Filtered DNS $256^3$ timing aggregated over $N=4$ newly generated trajectories).",
        "",
        "## Table 1: Baseline & Runtime Comparison ($N_{\\mathrm{test}} = 5$, Mean $\\pm$ Std)",
        "",
        "| Case | Wall Time (s) | ms / Snapshot | Speedup vs. $256^3$ DNS | Peak VRAM (MiB) | Rel. $L_2$ $\\mathbf{u}$ (%) | Rel. $L_2$ $E_k$ (%) | Rel. $L_2$ $\\mathcal{E}$ (%) | $E_k(T)$ Err (%) | $\\mathcal{E}_{\\max}$ Err (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    dns_mean_time = summary["filtered_dns"]["wall_time_s"]["mean"]
    for key, label in [
        ("filtered_dns", "Filtered DNS ($256^3 \\rightarrow 64^3$)"),
        ("fno_m24_mse", "3D FNO Surrogate ($64^3$, $M=24$)"),
        ("native_64", "Native Solver ($64^3$)"),
    ]:
        s = summary[key]
        speedup = dns_mean_time / s["wall_time_s"]["mean"] if key != "filtered_dns" else 1.0
        lines.append(
            f"| {label} | {fmt_pm(s['wall_time_s'], '.3f')} | {fmt_pm(s['ms_per_snap'], '.2f')} | "
            f"{speedup:.1f}x | {fmt_pm(s['peak_vram_mib'], '.1f')} | "
            f"{fmt_pm(s['u_rel_l2_pct'])} | {fmt_pm(s['ke_rel_l2_pct'])} | {fmt_pm(s['enst_rel_l2_pct'])} | "
            f"{fmt_pm(s['ke_final_err_pct'])} | {fmt_pm(s['enst_peak_err_pct'])} |"
        )

    lines.extend([
        "",
        "## Table 2: Spectral Bandwidth Ablation ($M = 16$ vs. $M = 24$, $N_{\\mathrm{test}} = 5$, Mean $\\pm$ Std)",
        "",
        "| Configuration | Rel. $L_2$ $\\mathbf{u}$ (%) | Rel. $L_2$ $E_k$ (%) | Rel. $L_2$ $\\mathcal{E}$ (%) | $E_k(T)$ Err (%) | $\\mathcal{E}_{\\max}$ Err (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in [
        ("fno_m16_mse", "modes=16, width=20 (50% Nyquist)"),
        ("fno_m24_mse", "modes=24, width=20 (75% Nyquist)"),
    ]:
        s = summary[key]
        lines.append(
            f"| {label} | {fmt_pm(s['u_rel_l2_pct'])} | {fmt_pm(s['ke_rel_l2_pct'])} | "
            f"{fmt_pm(s['enst_rel_l2_pct'])} | {fmt_pm(s['ke_final_err_pct'])} | {fmt_pm(s['enst_peak_err_pct'])} |"
        )

    lines.extend([
        "",
        "## Table 3: Spectral Divergence Loss Ablation ($\\lambda_{\\mathrm{div}} = 0$ vs. $10^{-2}$, $N_{\\mathrm{test}} = 5$, Mean $\\pm$ Std)",
        "",
        "| Configuration | Rel. $L_2$ $\\mathbf{u}$ (%) | Rel. $L_2$ $E_k$ (%) | Rel. $L_2$ $\\mathcal{E}$ (%) | $\\mathcal{E}_{\\max}$ Err (%) | Mean $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ | Final $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ | Excess Mean $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ | Excess Final $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in [
        ("filtered_dns", "Filtered DNS Reference ($256^3 \\rightarrow 64^3$)"),
        ("fno_m24_mse", "MSE Only ($\\lambda_{\\mathrm{div}} = 0$)"),
        ("fno_m24_div", "MSE + Div Loss ($\\lambda_{\\mathrm{div}} = 10^{-2}$)"),
    ]:
        s = summary[key]
        lines.append(
            f"| {label} | {fmt_pm(s['u_rel_l2_pct'])} | {fmt_pm(s['ke_rel_l2_pct'])} | "
            f"{fmt_pm(s['enst_rel_l2_pct'])} | {fmt_pm(s['enst_peak_err_pct'])} | "
            f"{fmt_pm(s['mean_div_rms'], sci=True)} | {fmt_pm(s['final_div_rms'], sci=True)} | "
            f"{fmt_pm(s['excess_mean_div_rms'], sci=True)} | {fmt_pm(s['excess_final_div_rms'], sci=True)} |"
        )

    lines.extend([
        "",
        "## Per-Trajectory Breakdown ($i = 0 \\dots 4$)",
        "",
        "| Traj | Configuration | Rel. $L_2$ $\\mathbf{u}$ (%) | Rel. $L_2$ $E_k$ (%) | Rel. $L_2$ $\\mathcal{E}$ (%) | $E_k(T)$ Err (%) | $\\mathcal{E}_{\\max}$ Err (%) | Mean $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ | Final $\\|\\nabla \\cdot \\mathbf{u}\\|_{\\mathrm{rms}}$ | Wall Time (s) | Peak VRAM (MiB) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    cfg_labels = [
        ("filtered_dns", "Filtered DNS (256^3->64^3)"),
        ("native_64", "Native Solver (64^3)"),
        ("fno_m24_mse", "3D FNO (M=24, MSE)"),
        ("fno_m16_mse", "3D FNO (M=16, MSE)"),
        ("fno_m24_div", "3D FNO (M=24, Div 1e-2)"),
    ]
    for i in range(N_TEST):
        for key, label in cfg_labels:
            r = per_traj[key][i]
            wt = f"{r['wall_time_s']:.3f}" if r["wall_time_s"] is not None else "N/A (copied)"
            pv = f"{r['peak_vram_mib']:.1f}" if r["peak_vram_mib"] is not None else "N/A"
            lines.append(
                f"| {i} | {label} | {r['u_rel_l2_pct']:.3f} | {r['ke_rel_l2_pct']:.3f} | "
                f"{r['enst_rel_l2_pct']:.3f} | {r['ke_final_err_pct']:.3f} | {r['enst_peak_err_pct']:.3f} | "
                f"{r['mean_div_rms']:.3e} | {r['final_div_rms']:.3e} | {wt} | {pv} |"
            )

    return "\n".join(lines) + "\n"


def main():
    train_h5 = PROJECT_ROOT / "data" / "train_data.h5"
    test0_h5 = PROJECT_ROOT / "data" / "test_data_64.h5"
    ens_h5 = PROJECT_ROOT / "data" / "test_data_64_ensemble5.h5"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    bench_dir = PROJECT_ROOT / "results" / "benchmarks"
    log_path = PROJECT_ROOT / "logs" / "ensemble5_eval.log"

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    weights_map = {
        "fno_m24_mse": (ckpt_dir / "fno3d_weights_latest.pth", 24, 20),
        "fno_m16_mse": (ckpt_dir / "fno3d_weights_modes16.pth", 16, 20),
        "fno_m24_div": (ckpt_dir / "fno3d_weights_div1e-2.pth", 24, 20),
    }
    for k, (wpath, _, _) in weights_map.items():
        if not wpath.exists():
            raise FileNotFoundError(f"Missing weights for {k}: {wpath}")

    bench_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(log_path)
    logger.log(f"\n=== Ensemble-5 Evaluation Started ({datetime.now(timezone.utc).isoformat()}) ===")

    # -------------------------------------------------------------------------
    # STAGE 1: Generate / Resume 5-Trajectory 64^3 Ensemble Dataset
    # -------------------------------------------------------------------------
    sep_report, dns_wall_time_s, dns_peak_vram_mib = stage1_generate_ensemble(
        train_h5=train_h5, test0_h5=test0_h5, ens_h5=ens_h5, logger=logger
    )

    # -------------------------------------------------------------------------
    # STAGE 2A: Run Native 64^3 CuPy Solver for all 5 trajectories BEFORE PyTorch
    # -------------------------------------------------------------------------
    logger.log("=" * 72)
    logger.log("STAGE 2: Unified 5-Trajectory Evaluation")
    logger.log("=" * 72)

    tmp_fd, tmp_nat64_path = tempfile.mkstemp(prefix="nat64_ens5_", suffix=".h5")
    os.close(tmp_fd)
    nat64_times = []
    nat64_vrams = []

    try:
        logger.log("Running Native Coarse Pseudo-Spectral Solver (64^3) in CuPy across all 5 trajectories...")
        with h5py.File(ens_h5, "r") as f_ens, h5py.File(tmp_nat64_path, "w") as f_nat:
            ds_nat = f_nat.create_dataset(
                "velocity",
                shape=(N_TEST, 101, N_SAVE, N_SAVE, N_SAVE, 3),
                dtype="float32",
                chunks=(1, 1, N_SAVE, N_SAVE, N_SAVE, 3),
            )
            for i in range(N_TEST):
                u0_i = f_ens["velocity"][i, 0].copy()
                nat_traj, elapsed_s, peak_mib = run_pseudospectral_rk4_single(
                    N_sim=N_SAVE,
                    N_save=N_SAVE,
                    u0_init=u0_i,
                )
                if not np.all(np.isfinite(nat_traj)):
                    raise RuntimeError(f"Non-finite values in Native 64^3 Trajectory {i}")
                ds_nat[i] = nat_traj
                nat64_times.append(elapsed_s)
                nat64_vrams.append(peak_mib)
                logger.log(
                    f"  Native 64^3 Traj {i}: wall_time={elapsed_s:.3f} s ({elapsed_s * 10:.2f} ms/snap) | "
                    f"peak_cupy_vram={peak_mib:.1f} MiB"
                )
                del nat_traj, u0_i
                free_cupy_pools()

        # Fully release CuPy GPU memory before initializing PyTorch on CUDA
        free_cupy_pools()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.log(f"CuPy pools freed. Running PyTorch inference & spectral metrics on device={device}...")

        configs = ["filtered_dns", "native_64", "fno_m24_mse", "fno_m16_mse", "fno_m24_div"]
        per_traj = {k: [None] * N_TEST for k in configs}
        series_store = {
            k: {
                "ke": np.zeros((N_TEST, 101), dtype=np.float64),
                "enst": np.zeros((N_TEST, 101), dtype=np.float64),
                "div": np.zeros((N_TEST, 101), dtype=np.float64),
            }
            for k in configs
        }

        def evaluate_single_trajectory(i: int):
            with h5py.File(ens_h5, "r") as f_ens:
                fdns_traj = f_ens["velocity"][i].copy()
            num_steps = fdns_traj.shape[0] - 1

            # 1. Filtered DNS Reference (self-comparison + div floor)
            ke_fdns, enst_fdns, div_fdns, _, _, _, m_fdns = compute_physics_and_div_metrics(
                fdns_traj, fdns_traj, device
            )
            wt_dns = None if math.isnan(dns_wall_time_s[i]) else round(float(dns_wall_time_s[i]), 3)
            ms_dns = None if wt_dns is None else round((wt_dns / num_steps) * 1000.0, 2)
            pv_dns = None if math.isnan(dns_peak_vram_mib[i]) else round(float(dns_peak_vram_mib[i]), 1)
            per_traj["filtered_dns"][i] = {
                **m_fdns,
                "excess_mean_div_rms": 0.0,
                "excess_final_div_rms": 0.0,
                "wall_time_s": wt_dns,
                "ms_per_snap": ms_dns,
                "peak_vram_mib": pv_dns,
            }
            series_store["filtered_dns"]["ke"][i] = ke_fdns
            series_store["filtered_dns"]["enst"][i] = enst_fdns
            series_store["filtered_dns"]["div"][i] = div_fdns

            # 2. Native 64^3 Solver
            with h5py.File(tmp_nat64_path, "r") as f_nat:
                nat_traj = f_nat["velocity"][i].copy()
            ke_n, enst_n, div_n, _, _, _, m_nat = compute_physics_and_div_metrics(
                nat_traj, fdns_traj, device
            )
            per_traj["native_64"][i] = {
                **m_nat,
                "excess_mean_div_rms": float(m_nat["mean_div_rms"] - m_fdns["mean_div_rms"]),
                "excess_final_div_rms": float(m_nat["final_div_rms"] - m_fdns["final_div_rms"]),
                "wall_time_s": round(float(nat64_times[i]), 3),
                "ms_per_snap": round((float(nat64_times[i]) / num_steps) * 1000.0, 2),
                "peak_vram_mib": round(float(nat64_vrams[i]), 1),
            }
            series_store["native_64"]["ke"][i] = ke_n
            series_store["native_64"]["enst"][i] = enst_n
            series_store["native_64"]["div"][i] = div_n
            del nat_traj
            gc.collect()

            # 3-5. All 3 FNO Models
            u0_64 = fdns_traj[0]
            for cfg_key, (wpath, modes, width) in weights_map.items():
                pred_traj, r_sec, p_mib = run_fno_rollout(
                    wpath, u0_64, num_steps=num_steps, device=device, modes=modes, width=width
                )
                ke_p, enst_p, div_p, _, _, _, m_fno = compute_physics_and_div_metrics(
                    pred_traj, fdns_traj, device
                )
                per_traj[cfg_key][i] = {
                    **m_fno,
                    "excess_mean_div_rms": float(m_fno["mean_div_rms"] - m_fdns["mean_div_rms"]),
                    "excess_final_div_rms": float(m_fno["final_div_rms"] - m_fdns["final_div_rms"]),
                    "wall_time_s": round(float(r_sec), 3),
                    "ms_per_snap": round((float(r_sec) / num_steps) * 1000.0, 2),
                    "peak_vram_mib": round(float(p_mib), 1),
                }
                series_store[cfg_key]["ke"][i] = ke_p
                series_store[cfg_key]["enst"][i] = enst_p
                series_store[cfg_key]["div"][i] = div_p
                logger.log(
                    f"  Traj {i} | {cfg_key:12s}: u_L2={m_fno['u_rel_l2_pct']:.3f}%, "
                    f"KE_L2={m_fno['ke_rel_l2_pct']:.3f}%, Enst_L2={m_fno['enst_rel_l2_pct']:.3f}%, "
                    f"div_mean={m_fno['mean_div_rms']:.3e}, t={r_sec:.3f}s, vram={p_mib:.1f} MiB"
                )
                del pred_traj
                free_torch_cuda(device)

            del fdns_traj
            gc.collect()

        # Evaluate Trajectory 0 first and verify sanity check before continuing
        logger.log("Evaluating Trajectory 0 first for sanity check...")
        evaluate_single_trajectory(0)
        traj0_snapshot = {k: per_traj[k][0] for k in configs}
        sanity = run_traj0_sanity_check(traj0_snapshot, logger)

        # Evaluate remaining trajectories 1..4
        for i in range(1, N_TEST):
            logger.log(f"Evaluating Trajectory {i}/{N_TEST - 1}...")
            evaluate_single_trajectory(i)

    finally:
        if os.path.exists(tmp_nat64_path):
            os.remove(tmp_nat64_path)

    # Aggregate statistics across N_test = 5 (ddof=1)
    metric_keys = [
        "u_rel_l2_pct",
        "ke_rel_l2_pct",
        "enst_rel_l2_pct",
        "ke_final_err_pct",
        "enst_peak_err_pct",
        "mean_div_rms",
        "final_div_rms",
        "excess_mean_div_rms",
        "excess_final_div_rms",
        "wall_time_s",
        "ms_per_snap",
        "peak_vram_mib",
    ]
    summary = {}
    series_stats = {}
    for k in configs:
        summary[k] = {
            m: aggregate_metric_list([per_traj[k][i][m] for i in range(N_TEST)])
            for m in metric_keys
        }
        series_stats[k] = {}
        for qty in ("ke", "enst", "div"):
            arr = series_store[k][qty]
            series_stats[k][f"{qty}_mean"] = np.mean(arr, axis=0)
            series_stats[k][f"{qty}_std"] = np.std(arr, axis=0, ddof=1)

    # -------------------------------------------------------------------------
    # STAGE 3: Publication-Quality Ensemble Figures (300 DPI)
    # -------------------------------------------------------------------------
    logger.log("=" * 72)
    logger.log("STAGE 3: Generating Ensemble Figures (300 DPI)")
    logger.log("=" * 72)
    times = np.linspace(0.0, T_END, 101)
    plot_ensemble_figures(fig_dir=fig_dir, times=times, series=series_stats, logger=logger)

    # -------------------------------------------------------------------------
    # STAGE 4: Export JSON, Markdown, and Log Summary
    # -------------------------------------------------------------------------
    logger.log("=" * 72)
    logger.log("STAGE 4: Exporting Ensemble Artifacts & Summary Report")
    logger.log("=" * 72)

    json_out = {
        "metadata": {
            "n_test": N_TEST,
            "seed": SEED,
            "ddof": 1,
            "dataset": str(ens_h5.relative_to(PROJECT_ROOT)),
            "checkpoints": {k: str(v[0].relative_to(PROJECT_ROOT)) for k, v in weights_map.items()},
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "out_of_sample_separation": sep_report,
        "sanity_check_traj0": sanity,
        "summary": summary,
        "per_trajectory": per_traj,
    }

    json_path = bench_dir / "ensemble5_summary.json"
    md_path = bench_dir / "ensemble5_summary.md"

    with open(json_path, "w") as jf:
        json.dump(json_out, jf, indent=2)
    logger.log(f"Saved JSON     -> {json_path}")

    md_text = build_markdown_report(summary=summary, per_traj=per_traj, sep_report=sep_report, sanity=sanity)
    with open(md_path, "w") as mf:
        mf.write(md_text)
    logger.log(f"Saved Markdown -> {md_path}")

    logger.log("\n" + md_text)


if __name__ == "__main__":
    main()
