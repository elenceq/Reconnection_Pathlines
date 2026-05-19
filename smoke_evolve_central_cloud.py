#!/usr/bin/env python3
"""
smoke_evolve_central_cloud.py

MHD_Pathlines project.

Purpose
-------
Evolve the selected central disturbance cloud through the saved 448^3,
65-snapshot JHTDB MHD cube.

Input cloud:
    outputs/cloud_selection_smoketest/central_cloud_lambda1_both.npz

Evolution:
    z+ disturbance cloud: dX/dt = Z- = u - B
    z- disturbance cloud: dX/dt = Z+ = u + B

The fields u and B are in physical units on a 1024^3 periodic box of length 2*pi.
The saved cube coordinates are local grid coordinates on a 448^3 subvolume.
Therefore velocities are converted to grid-coordinate velocities by dividing by

    DX_PHYS = 2*pi/1024.

No periodic wrapping is applied inside the finite 448^3 cube.

Outputs
-------
outputs/cloud_evolution_smoketest/central_cloud_evolution.npz
outputs/cloud_evolution_smoketest/cloud_evolution_summary.csv
logs/smoke_evolve_central_cloud.log
plots/cloud_lperp_lparallel_time_linear.pdf
plots/cloud_delta_lperp2_time_loglog.pdf
plots/cloud_sparallel_vs_delta_lperp_loglog.pdf
plots/cloud_valid_fraction_time_linear.pdf
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)
U_DIR = DATA_ROOT / "raw_u_cubes"
B_DIR = DATA_ROOT / "raw_b_cubes"

CLOUD_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cloud_selection_smoketest"
    / "central_cloud_lambda1_both.npz"
)

OUT_DIR = PROJECT_ROOT / "outputs" / "cloud_evolution_smoketest"
PLOT_DIR = PROJECT_ROOT / "plots"
LOG_DIR = PROJECT_ROOT / "logs"

N_GRID_FULL = 1024
L_BOX_PHYS = 2.0 * math.pi
DX_PHYS = L_BOX_PHYS / N_GRID_FULL

# JHTDB mhd1024 time spacing used in the previous 448^3 path-line work:
# t index stride 16 corresponds to physical time 0.04.
JHTDB_DT_PER_INDEX = 0.0025

CUBE_SIZE = 448
N_SUBSTEPS_PER_SNAPSHOT = 4

# Local coarse magnetic direction for decomposing pair separations.
# This is a direction vector only, not a field line.
B_LOCAL_HALF_WIDTH = 16

FAMILIES = {
    "zplus_cloud": {
        "advecting_field": "zminus",
        "description": "z+ disturbance cloud evolved by Z- = u - B",
    },
    "zminus_cloud": {
        "advecting_field": "zplus",
        "description": "z- disturbance cloud evolved by Z+ = u + B",
    },
}


def list_time_indices() -> List[int]:
    patt_u = re.compile(r"^u_t(\d{4})\.npy$")
    patt_b = re.compile(r"^b_t(\d{4})\.npy$")

    u_times = []
    for f in sorted(U_DIR.glob("u_t*.npy")):
        m = patt_u.match(f.name)
        if m:
            u_times.append(int(m.group(1)))

    b_times = []
    for f in sorted(B_DIR.glob("b_t*.npy")):
        m = patt_b.match(f.name)
        if m:
            b_times.append(int(m.group(1)))

    if u_times != b_times:
        raise RuntimeError("u and b time lists do not match.")

    if len(u_times) < 2:
        raise RuntimeError("Need at least two snapshots.")

    return u_times


def u_file(tidx: int) -> Path:
    return U_DIR / f"u_t{tidx:04d}.npy"


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{tidx:04d}.npy"


def load_cloud() -> np.ndarray:
    if not CLOUD_FILE.exists():
        raise FileNotFoundError(f"Missing cloud file: {CLOUD_FILE}")

    data = np.load(CLOUD_FILE)
    pts = np.asarray(data["selected_coords"], dtype=np.float64)

    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"selected_coords has wrong shape: {pts.shape}")

    return pts


def inside_domain(pos: np.ndarray) -> np.ndarray:
    return np.all((pos >= 0.0) & (pos <= float(CUBE_SIZE - 1)), axis=1)


def interp_vec(arr: np.ndarray, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trilinear interpolation of vector field arr at local grid coordinates pos.

    arr shape: (448, 448, 448, 3)
    pos shape: (N, 3)

    Returns:
        values shape (N, 3)
        valid mask shape (N,)
    """
    n = pos.shape[0]
    vals = np.full((n, 3), np.nan, dtype=np.float64)

    valid = inside_domain(pos)
    if not np.any(valid):
        return vals, valid

    p = pos[valid]
    p_clip = np.clip(p, 0.0, float(CUBE_SIZE - 1))

    # Need x0+1 <= 447. If p is exactly 447, use x0=446 and frac=1.
    base = np.floor(np.minimum(p_clip, float(CUBE_SIZE - 2) + 0.999999999)).astype(np.int64)
    base = np.clip(base, 0, CUBE_SIZE - 2)
    frac = p_clip - base.astype(np.float64)

    x0 = base[:, 0]
    y0 = base[:, 1]
    z0 = base[:, 2]
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    fx = frac[:, 0:1]
    fy = frac[:, 1:2]
    fz = frac[:, 2:3]

    c000 = np.asarray(arr[x0, y0, z0, :], dtype=np.float64)
    c100 = np.asarray(arr[x1, y0, z0, :], dtype=np.float64)
    c010 = np.asarray(arr[x0, y1, z0, :], dtype=np.float64)
    c110 = np.asarray(arr[x1, y1, z0, :], dtype=np.float64)
    c001 = np.asarray(arr[x0, y0, z1, :], dtype=np.float64)
    c101 = np.asarray(arr[x1, y0, z1, :], dtype=np.float64)
    c011 = np.asarray(arr[x0, y1, z1, :], dtype=np.float64)
    c111 = np.asarray(arr[x1, y1, z1, :], dtype=np.float64)

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy

    c = c0 * (1.0 - fz) + c1 * fz

    vals[valid] = c
    return vals, valid


def velocity_grid(
    u0: np.ndarray,
    b0: np.ndarray,
    u1: np.ndarray,
    b1: np.ndarray,
    pos: np.ndarray,
    theta: float,
    family: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Grid-coordinate velocity for one disturbance family.

    family = "zplus_cloud":
        dX/dt = Z- = u - B
    family = "zminus_cloud":
        dX/dt = Z+ = u + B
    """
    u0v, v0a = interp_vec(u0, pos)
    b0v, v0b = interp_vec(b0, pos)
    u1v, v1a = interp_vec(u1, pos)
    b1v, v1b = interp_vec(b1, pos)

    valid = v0a & v0b & v1a & v1b

    u = (1.0 - theta) * u0v + theta * u1v
    b = (1.0 - theta) * b0v + theta * b1v

    if family == "zplus_cloud":
        vel_phys = u - b
    elif family == "zminus_cloud":
        vel_phys = u + b
    else:
        raise ValueError(f"Unknown family: {family}")

    vel_grid = vel_phys / DX_PHYS
    vel_grid[~valid] = np.nan

    return vel_grid, valid


def rk4_step(
    pos: np.ndarray,
    valid: np.ndarray,
    h: float,
    theta0: float,
    dtheta: float,
    u0: np.ndarray,
    b0: np.ndarray,
    u1: np.ndarray,
    b1: np.ndarray,
    family: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """One RK4 step for all currently valid markers."""
    new_pos = pos.copy()
    new_valid = valid.copy()

    idx = np.where(valid)[0]
    if idx.size == 0:
        return new_pos, new_valid

    x = pos[idx]

    k1, ok1 = velocity_grid(u0, b0, u1, b1, x, theta0, family)
    x2 = x + 0.5 * h * k1

    k2, ok2 = velocity_grid(u0, b0, u1, b1, x2, theta0 + 0.5 * dtheta, family)
    x3 = x + 0.5 * h * k2

    k3, ok3 = velocity_grid(u0, b0, u1, b1, x3, theta0 + 0.5 * dtheta, family)
    x4 = x + h * k3

    k4, ok4 = velocity_grid(u0, b0, u1, b1, x4, theta0 + dtheta, family)

    ok = ok1 & ok2 & ok3 & ok4

    updated = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    ok = ok & inside_domain(updated)

    new_pos[idx[ok]] = updated[ok]
    new_pos[idx[~ok]] = np.nan
    new_valid[idx[~ok]] = False

    return new_pos, new_valid


def local_b_mean(b_arr: np.ndarray, center: np.ndarray) -> Tuple[np.ndarray, float]:
    """Mean B vector in a small box around center."""
    if not np.all(np.isfinite(center)):
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64), float("nan")

    c = np.rint(center).astype(np.int64)
    lo = np.maximum(c - B_LOCAL_HALF_WIDTH, 0)
    hi = np.minimum(c + B_LOCAL_HALF_WIDTH + 1, CUBE_SIZE)

    if np.any(hi <= lo):
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64), float("nan")

    block = np.asarray(
        b_arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :],
        dtype=np.float64,
    )
    bvec = np.mean(block.reshape(-1, 3), axis=0)
    bnorm = float(np.linalg.norm(bvec))
    return bvec, bnorm


def cloud_metrics(
    pos: np.ndarray,
    valid: np.ndarray,
    b_arr: np.ndarray,
) -> Dict[str, object]:
    """Compute center, local direction, pairwise perpendicular/parallel cloud sizes."""
    n_total = pos.shape[0]
    n_valid = int(np.sum(valid))

    if n_valid < 2:
        return {
            "center": np.full(3, np.nan),
            "bvec": np.full(3, np.nan),
            "bhat": np.full(3, np.nan),
            "bnorm": float("nan"),
            "lperp": float("nan"),
            "lparallel": float("nan"),
            "ltotal": float("nan"),
            "valid_fraction": n_valid / n_total,
            "valid_pair_count": 0,
        }

    p = pos[valid]
    center = np.mean(p, axis=0)

    bvec, bnorm = local_b_mean(b_arr, center)
    if np.isfinite(bnorm) and bnorm > 1e-14:
        bhat = bvec / bnorm
    else:
        bhat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    diff = p[:, None, :] - p[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    dpar = np.tensordot(diff, bhat, axes=([2], [0]))
    dpar2 = dpar * dpar
    dperp2 = np.maximum(d2 - dpar2, 0.0)

    iu = np.triu_indices(n_valid, k=1)

    lperp = float(np.sqrt(np.mean(dperp2[iu])))
    lparallel = float(np.sqrt(np.mean(dpar2[iu])))
    ltotal = float(np.sqrt(np.mean(d2[iu])))

    return {
        "center": center,
        "bvec": bvec,
        "bhat": bhat,
        "bnorm": bnorm,
        "lperp": lperp,
        "lparallel": lparallel,
        "ltotal": ltotal,
        "valid_fraction": n_valid / n_total,
        "valid_pair_count": int(len(iu[0])),
    }


def loglog_fit(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if np.sum(mask) < 3:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"), "n": int(np.sum(mask))}

    lx = np.log(x[mask])
    ly = np.log(y[mask])

    coeff = np.polyfit(lx, ly, 1)
    pred = coeff[0] * lx + coeff[1]

    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "slope": float(coeff[0]),
        "intercept": float(coeff[1]),
        "r2": r2,
        "n": int(np.sum(mask)),
    }


def add_power_guide(ax, x: np.ndarray, y: np.ndarray, exponent: float, label: str) -> None:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if np.sum(mask) < 3:
        return

    xx = x[mask]
    yy = y[mask]

    # Anchor by least-squares amplitude for fixed exponent in log space.
    log_amp = np.mean(np.log(yy) - exponent * np.log(xx))
    amp = float(np.exp(log_amp))

    xg = np.array([np.min(xx), np.max(xx)])
    yg = amp * xg ** exponent
    ax.plot(xg, yg, linestyle="--", label=label)


def save_plots(results: Dict[str, Dict[str, np.ndarray]]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Linear time plot of l_perp and l_parallel.
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for family, r in results.items():
        ax.plot(r["time"], r["lperp"], marker="o", markersize=3, label=f"{family} l_perp")
        ax.plot(r["time"], r["lparallel"], marker="s", markersize=3, linestyle="--", label=f"{family} l_parallel")
    ax.set_xlabel("time")
    ax.set_ylabel("cloud size [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_lperp_lparallel_time_linear.pdf")
    plt.close(fig)

    # 2. Log-log Richardson-style plot for delta l_perp^2.
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for family, r in results.items():
        t = r["time"]
        y = r["delta_lperp2"]
        ax.loglog(t[1:], y[1:], marker="o", markersize=3, label=family)
        add_power_guide(ax, t[1:], y[1:], 3.0, f"{family} t^3 guide")
    ax.set_xlabel("time")
    ax.set_ylabel("delta l_perp^2 [grid^2]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_delta_lperp2_time_loglog.pdf")
    plt.close(fig)

    # 3. Log-log s_parallel versus delta l_perp.
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for family, r in results.items():
        x = r["delta_lperp"]
        y = r["s_center_parallel"]
        ax.loglog(x[1:], y[1:], marker="o", markersize=3, label=family)
        add_power_guide(ax, x[1:], y[1:], 2.0 / 3.0, f"{family} 2/3 guide")
    ax.set_xlabel("delta l_perp [grid]")
    ax.set_ylabel("center parallel path length [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_sparallel_vs_delta_lperp_loglog.pdf")
    plt.close(fig)

    # 4. Valid marker fraction.
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for family, r in results.items():
        ax.plot(r["time"], r["valid_fraction"], marker="o", markersize=3, label=family)
    ax.set_xlabel("time")
    ax.set_ylabel("valid marker fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_valid_fraction_time_linear.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / "smoke_evolve_central_cloud.log"
    npz_out = OUT_DIR / "central_cloud_evolution.npz"
    summary_csv = OUT_DIR / "cloud_evolution_summary.csv"

    time_indices = list_time_indices()
    times = np.array(
        [(t - time_indices[0]) * JHTDB_DT_PER_INDEX for t in time_indices],
        dtype=np.float64,
    )

    dt_intervals = np.diff(times)
    if not np.all(dt_intervals > 0.0):
        raise RuntimeError("Non-increasing time array.")

    initial_pos = load_cloud()
    n_markers = initial_pos.shape[0]
    n_times = len(time_indices)

    lines = []
    lines.append("MHD_Pathlines cloud evolution smoke test")
    lines.append("=" * 80)
    lines.append(f"DATA_ROOT: {DATA_ROOT}")
    lines.append(f"CLOUD_FILE: {CLOUD_FILE}")
    lines.append(f"N_MARKERS: {n_markers}")
    lines.append(f"N_TIMES: {n_times}")
    lines.append(f"FIRST/LAST TIME INDICES: {time_indices[0]} ... {time_indices[-1]}")
    lines.append(f"FIRST/LAST PHYSICAL TIMES: {times[0]:.6g} ... {times[-1]:.6g}")
    lines.append(f"DX_PHYS: {DX_PHYS:.10g}")
    lines.append(f"N_SUBSTEPS_PER_SNAPSHOT: {N_SUBSTEPS_PER_SNAPSHOT}")
    lines.append(f"B_LOCAL_HALF_WIDTH: {B_LOCAL_HALF_WIDTH}")
    lines.append("")

    print("\n".join(lines))

    results: Dict[str, Dict[str, np.ndarray]] = {}

    # Initial positions for both disturbance families.
    positions = {
        family: np.full((n_times, n_markers, 3), np.nan, dtype=np.float64)
        for family in FAMILIES
    }
    valid = {
        family: np.zeros((n_times, n_markers), dtype=bool)
        for family in FAMILIES
    }

    current_pos = {}
    current_valid = {}

    for family in FAMILIES:
        current_pos[family] = initial_pos.copy()
        current_valid[family] = np.ones(n_markers, dtype=bool)
        positions[family][0] = current_pos[family]
        valid[family][0] = current_valid[family]

    # Metrics arrays.
    metrics = {}
    for family in FAMILIES:
        metrics[family] = {
            "center": np.full((n_times, 3), np.nan),
            "bvec": np.full((n_times, 3), np.nan),
            "bhat": np.full((n_times, 3), np.nan),
            "bnorm": np.full(n_times, np.nan),
            "lperp": np.full(n_times, np.nan),
            "lparallel": np.full(n_times, np.nan),
            "ltotal": np.full(n_times, np.nan),
            "valid_fraction": np.full(n_times, np.nan),
            "valid_pair_count": np.zeros(n_times, dtype=np.int64),
            "s_center_parallel": np.zeros(n_times, dtype=np.float64),
            "s_center_total": np.zeros(n_times, dtype=np.float64),
            "s_alfven_local": np.zeros(n_times, dtype=np.float64),
        }

    # Initial metrics.
    b0 = np.load(b_file(time_indices[0]), mmap_mode="r")
    for family in FAMILIES:
        m = cloud_metrics(current_pos[family], current_valid[family], b0)
        for key in ["center", "bvec", "bhat"]:
            metrics[family][key][0] = m[key]
        for key in ["bnorm", "lperp", "lparallel", "ltotal", "valid_fraction", "valid_pair_count"]:
            metrics[family][key][0] = m[key]

    # Time evolution.
    for n in range(n_times - 1):
        tidx0 = time_indices[n]
        tidx1 = time_indices[n + 1]
        dt = times[n + 1] - times[n]

        u0 = np.load(u_file(tidx0), mmap_mode="r")
        b0 = np.load(b_file(tidx0), mmap_mode="r")
        u1 = np.load(u_file(tidx1), mmap_mode="r")
        b1 = np.load(b_file(tidx1), mmap_mode="r")

        h = dt / N_SUBSTEPS_PER_SNAPSHOT
        dtheta = 1.0 / N_SUBSTEPS_PER_SNAPSHOT

        for sub in range(N_SUBSTEPS_PER_SNAPSHOT):
            theta0 = sub / N_SUBSTEPS_PER_SNAPSHOT
            for family in FAMILIES:
                current_pos[family], current_valid[family] = rk4_step(
                    current_pos[family],
                    current_valid[family],
                    h,
                    theta0,
                    dtheta,
                    u0,
                    b0,
                    u1,
                    b1,
                    family,
                )

        for family in FAMILIES:
            positions[family][n + 1] = current_pos[family]
            valid[family][n + 1] = current_valid[family]

            m = cloud_metrics(current_pos[family], current_valid[family], b1)

            for key in ["center", "bvec", "bhat"]:
                metrics[family][key][n + 1] = m[key]
            for key in ["bnorm", "lperp", "lparallel", "ltotal", "valid_fraction", "valid_pair_count"]:
                metrics[family][key][n + 1] = m[key]

            # Center path increments.
            c_prev = metrics[family]["center"][n]
            c_now = metrics[family]["center"][n + 1]
            bhat_prev = metrics[family]["bhat"][n]

            if np.all(np.isfinite(c_prev)) and np.all(np.isfinite(c_now)):
                dc = c_now - c_prev
                metrics[family]["s_center_total"][n + 1] = (
                    metrics[family]["s_center_total"][n] + float(np.linalg.norm(dc))
                )

                if np.all(np.isfinite(bhat_prev)):
                    metrics[family]["s_center_parallel"][n + 1] = (
                        metrics[family]["s_center_parallel"][n] + abs(float(np.dot(dc, bhat_prev)))
                    )
                else:
                    metrics[family]["s_center_parallel"][n + 1] = metrics[family]["s_center_parallel"][n]
            else:
                metrics[family]["s_center_total"][n + 1] = metrics[family]["s_center_total"][n]
                metrics[family]["s_center_parallel"][n + 1] = metrics[family]["s_center_parallel"][n]

            # Local Alfvenic path-length estimate in grid units.
            bnorm0 = metrics[family]["bnorm"][n]
            bnorm1 = metrics[family]["bnorm"][n + 1]
            if np.isfinite(bnorm0) and np.isfinite(bnorm1):
                bnorm_mid = 0.5 * (bnorm0 + bnorm1)
                metrics[family]["s_alfven_local"][n + 1] = (
                    metrics[family]["s_alfven_local"][n] + bnorm_mid * dt / DX_PHYS
                )
            else:
                metrics[family]["s_alfven_local"][n + 1] = metrics[family]["s_alfven_local"][n]

        print(
            f"interval {n + 1:03d}/{n_times - 1}: "
            f"t={times[n + 1]:.4f}, "
            + ", ".join(
                f"{family} lperp={metrics[family]['lperp'][n + 1]:.3f} "
                f"valid={metrics[family]['valid_fraction'][n + 1]:.2f}"
                for family in FAMILIES
            )
        )

        # Release references before next interval.
        del u0, b0, u1, b1

    # Derived quantities and compact results.
    for family in FAMILIES:
        r = {
            "time": times.copy(),
            "time_indices": np.array(time_indices, dtype=np.int64),
            "positions": positions[family],
            "valid": valid[family],
        }

        for key, arr in metrics[family].items():
            r[key] = arr

        lperp2 = r["lperp"] ** 2
        delta_lperp2 = lperp2 - lperp2[0]
        delta_lperp2 = np.where(delta_lperp2 > 0.0, delta_lperp2, np.nan)

        r["delta_lperp2"] = delta_lperp2
        r["delta_lperp"] = np.sqrt(delta_lperp2)

        r["fit_delta_lperp2_vs_time"] = loglog_fit(times[1:], delta_lperp2[1:])
        r["fit_sparallel_vs_delta_lperp"] = loglog_fit(
            r["delta_lperp"][1:],
            r["s_center_parallel"][1:],
        )

        results[family] = r

    save_plots(results)

    # Save NPZ.
    np.savez_compressed(
        npz_out,
        time=times,
        time_indices=np.array(time_indices, dtype=np.int64),
        initial_pos=initial_pos,
        zplus_positions=results["zplus_cloud"]["positions"],
        zplus_valid=results["zplus_cloud"]["valid"],
        zminus_positions=results["zminus_cloud"]["positions"],
        zminus_valid=results["zminus_cloud"]["valid"],
        zplus_center=results["zplus_cloud"]["center"],
        zminus_center=results["zminus_cloud"]["center"],
        zplus_lperp=results["zplus_cloud"]["lperp"],
        zminus_lperp=results["zminus_cloud"]["lperp"],
        zplus_lparallel=results["zplus_cloud"]["lparallel"],
        zminus_lparallel=results["zminus_cloud"]["lparallel"],
        zplus_delta_lperp2=results["zplus_cloud"]["delta_lperp2"],
        zminus_delta_lperp2=results["zminus_cloud"]["delta_lperp2"],
        zplus_s_center_parallel=results["zplus_cloud"]["s_center_parallel"],
        zminus_s_center_parallel=results["zminus_cloud"]["s_center_parallel"],
        zplus_s_alfven_local=results["zplus_cloud"]["s_alfven_local"],
        zminus_s_alfven_local=results["zminus_cloud"]["s_alfven_local"],
        metadata=json.dumps({
            "data_root": str(DATA_ROOT),
            "cloud_file": str(CLOUD_FILE),
            "dx_phys": DX_PHYS,
            "jhtdb_dt_per_index": JHTDB_DT_PER_INDEX,
            "n_substeps_per_snapshot": N_SUBSTEPS_PER_SNAPSHOT,
            "b_local_half_width": B_LOCAL_HALF_WIDTH,
            "families": FAMILIES,
        }),
    )

    # Save CSV summary.
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "family",
                "description",
                "initial_lperp",
                "final_lperp",
                "initial_lparallel",
                "final_lparallel",
                "final_valid_fraction",
                "final_s_center_parallel",
                "final_s_center_total",
                "final_s_alfven_local",
                "slope_delta_lperp2_vs_time",
                "r2_delta_lperp2_vs_time",
                "slope_sparallel_vs_delta_lperp",
                "r2_sparallel_vs_delta_lperp",
            ],
        )
        writer.writeheader()

        for family, r in results.items():
            writer.writerow({
                "family": family,
                "description": FAMILIES[family]["description"],
                "initial_lperp": r["lperp"][0],
                "final_lperp": r["lperp"][-1],
                "initial_lparallel": r["lparallel"][0],
                "final_lparallel": r["lparallel"][-1],
                "final_valid_fraction": r["valid_fraction"][-1],
                "final_s_center_parallel": r["s_center_parallel"][-1],
                "final_s_center_total": r["s_center_total"][-1],
                "final_s_alfven_local": r["s_alfven_local"][-1],
                "slope_delta_lperp2_vs_time": r["fit_delta_lperp2_vs_time"]["slope"],
                "r2_delta_lperp2_vs_time": r["fit_delta_lperp2_vs_time"]["r2"],
                "slope_sparallel_vs_delta_lperp": r["fit_sparallel_vs_delta_lperp"]["slope"],
                "r2_sparallel_vs_delta_lperp": r["fit_sparallel_vs_delta_lperp"]["r2"],
            })

    lines.append("Evolution finished.")
    lines.append(f"Wrote NPZ: {npz_out}")
    lines.append(f"Wrote CSV: {summary_csv}")
    lines.append(f"Wrote plots to: {PLOT_DIR}")
    lines.append("")
    for family, r in results.items():
        lines.append(f"{family}:")
        lines.append(f"  initial lperp: {r['lperp'][0]:.6g}")
        lines.append(f"  final lperp:   {r['lperp'][-1]:.6g}")
        lines.append(f"  initial lpar:  {r['lparallel'][0]:.6g}")
        lines.append(f"  final lpar:    {r['lparallel'][-1]:.6g}")
        lines.append(f"  final valid:   {r['valid_fraction'][-1]:.6g}")
        lines.append(f"  final s_parallel center: {r['s_center_parallel'][-1]:.6g}")
        lines.append(f"  final s_Alfven local:    {r['s_alfven_local'][-1]:.6g}")
        lines.append(f"  slope delta_lperp2 vs time: {r['fit_delta_lperp2_vs_time']['slope']:.6g}")
        lines.append(f"  R2 delta_lperp2 vs time:    {r['fit_delta_lperp2_vs_time']['r2']:.6g}")
        lines.append(f"  slope s_parallel vs delta_lperp: {r['fit_sparallel_vs_delta_lperp']['slope']:.6g}")
        lines.append(f"  R2 s_parallel vs delta_lperp:    {r['fit_sparallel_vs_delta_lperp']['r2']:.6g}")
        lines.append("")

    log_text = "\n".join(lines)
    log_path.write_text(log_text)

    print("")
    print(log_text)
    print(f"Wrote log: {log_path}")


if __name__ == "__main__":
    main()