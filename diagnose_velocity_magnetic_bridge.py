#!/usr/bin/env python3
"""
diagnose_velocity_magnetic_bridge.py

MHD_Pathlines project.

Purpose
-------
Starting point for connecting magnetic-disturbance Richardson separation
to the observable plasma velocity field.

The script uses the existing 448^3 time-resolved JHTDB MHD cube and follows
the same initial pair ensemble under four transport fields:

    dX^u/dt  = u(X^u,t)
    dX^B/dt  = B(X^B,t)
    dX^+/dt  = z^+(X^+,t) = u(X^+,t) + B(X^+,t)
    dX^-/dt  = z^-(X^-,t) = u(X^-,t) - B(X^-,t)

with B in Alfven-speed units and all trajectories integrated in local grid
coordinates.

Diagnostics
-----------
1. Pair dispersion:
       < |X_2^F(t)-X_1^F(t)|^2 >
   for F in {u, B, z+, z-}.

2. Material-disturbance history mismatch:
       D_{uF}(t) = < |X_i^u(t)-X_i^F(t)|^2 >
   for F in {B,z+,z-}, using the same initial marker identities.

3. Velocity response on magnetic-disturbance pairs:
   For B-pathline pairs, define

       R_B = X_2^B - X_1^B,     Rhat_B = R_B/|R_B|,

       sigma_B = [B(X_2^B)-B(X_1^B)] . Rhat_B / dx,
       sigma_u = [u(X_2^B)-u(X_1^B)] . Rhat_B / dx.

   sigma_B is the instantaneous magnetic pathline separation rate in grid
   units. sigma_u is the plasma velocity strain over the same magnetic
   disturbance endpoints. Their correlation is a first bridge between
   magnetic-disturbance spreading and velocity/outflow-like response.

Outputs
-------
outputs/velocity_magnetic_bridge/<run_tag>/
    time_summary.csv
    response_samples_tXXXX.csv
    response_conditional_tXXXX.csv
    run_parameters.txt

plots/
    <run_tag>_pair_dispersion_loglog.pdf
    <run_tag>_history_mismatch_loglog.pdf
    <run_tag>_velocity_response_tXXXX.pdf

Interpretation
--------------
This is not yet a force/acceleration calculation. Pressure projection is
nonlocal, and a proper acceleration/Lorentz-force diagnostic should be added
later only after this simpler bridge is understood.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_VERSION = "velocity_magnetic_bridge_v1_2026_05_17"

PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)

U_DIR = DATA_ROOT / "raw_u_cubes"
B_DIR = DATA_ROOT / "raw_b_cubes"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "velocity_magnetic_bridge"
PLOT_DIR = PROJECT_ROOT / "plots"

CUBE_SIZE = 448
DX_PHYS = 2.0 * math.pi / 1024.0

FIELD_ORDER = ["u", "B", "zplus", "zminus"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-tag", type=str, default="VB01_r20_n5000")
    parser.add_argument("--n-pairs", type=int, default=5000)
    parser.add_argument("--r0", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20260517)

    parser.add_argument(
        "--margin",
        type=float,
        default=96.0,
        help="Initial pair centers are sampled inside [margin, cube-margin].",
    )

    parser.add_argument(
        "--substeps-per-snapshot",
        type=int,
        default=2,
        help="RK2 substeps between stored JHTDB snapshots.",
    )

    parser.add_argument(
        "--max-snapshots",
        type=int,
        default=65,
        help="Maximum number of stored snapshots to use.",
    )

    parser.add_argument(
        "--response-time",
        type=float,
        default=0.96,
        help="Stored time closest to this value is used for response scatter plots.",
    )

    parser.add_argument(
        "--conditional-bins",
        type=int,
        default=20,
        help="Quantile bins in sigma_B for conditional velocity-response plot.",
    )

    return parser.parse_args()


def parse_time_index(path: Path, prefix: str) -> int:
    m = re.search(rf"{prefix}_t(\d+)\.npy$", path.name)
    if m is None:
        raise ValueError(f"Cannot parse time index from {path}")
    return int(m.group(1))


def discover_common_times(max_snapshots: int) -> List[int]:
    if not U_DIR.exists():
        raise FileNotFoundError(f"Missing U_DIR: {U_DIR}")
    if not B_DIR.exists():
        raise FileNotFoundError(f"Missing B_DIR: {B_DIR}")

    u_files = sorted(U_DIR.glob("u_t*.npy"))
    b_files = sorted(B_DIR.glob("b_t*.npy"))

    u_times = {parse_time_index(p, "u") for p in u_files}
    b_times = {parse_time_index(p, "b") for p in b_files}

    common = sorted(u_times & b_times)

    if not common:
        raise RuntimeError(
            f"No common u/b times found in\n  {U_DIR}\n  {B_DIR}"
        )

    return common[:max_snapshots]


def physical_time(tidx: int, tidx0: int) -> float:
    # Stored JHTDB indices 1,17,33,... correspond to dt=0.04.
    # Therefore one index step corresponds to 0.04/16 = 1/400.
    return (float(tidx) - float(tidx0)) / 400.0


def u_file(tidx: int) -> Path:
    return U_DIR / f"u_t{int(tidx):04d}.npy"


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{int(tidx):04d}.npy"


def load_snapshot(tidx: int) -> Tuple[np.ndarray, np.ndarray]:
    uf = u_file(tidx)
    bf = b_file(tidx)

    if not uf.exists():
        raise FileNotFoundError(f"Missing u snapshot: {uf}")
    if not bf.exists():
        raise FileNotFoundError(f"Missing b snapshot: {bf}")

    u = np.load(uf, mmap_mode="r")
    b = np.load(bf, mmap_mode="r")

    if u.shape != b.shape:
        raise ValueError(f"Shape mismatch: {uf} {u.shape}, {bf} {b.shape}")

    if u.shape[-1] != 3:
        raise ValueError(f"Expected vector field with last dimension 3, got {u.shape}")

    return u, b


def random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    x = rng.normal(size=(n, 3))
    nrm = np.linalg.norm(x, axis=1)
    nrm[nrm == 0.0] = 1.0
    return x / nrm[:, None]


def make_initial_pairs(
    n_pairs: int,
    r0: float,
    margin: float,
    rng: np.random.Generator,
) -> np.ndarray:
    lo = margin
    hi = CUBE_SIZE - margin

    if hi <= lo:
        raise ValueError("Bad margin: no interior sampling region.")

    centers = rng.uniform(lo, hi, size=(n_pairs, 3))
    dirs = random_unit_vectors(rng, n_pairs)

    x1 = centers - 0.5 * r0 * dirs
    x2 = centers + 0.5 * r0 * dirs

    positions = np.empty((2 * n_pairs, 3), dtype=np.float64)
    positions[0::2] = x1
    positions[1::2] = x2

    return positions


def finite_positions(pos: np.ndarray) -> np.ndarray:
    return (
        np.all(np.isfinite(pos), axis=1)
        & (pos[:, 0] >= 0.0)
        & (pos[:, 1] >= 0.0)
        & (pos[:, 2] >= 0.0)
        & (pos[:, 0] < CUBE_SIZE - 1.001)
        & (pos[:, 1] < CUBE_SIZE - 1.001)
        & (pos[:, 2] < CUBE_SIZE - 1.001)
    )


def interp_vec(field: np.ndarray, pos: np.ndarray) -> np.ndarray:
    out = np.full((pos.shape[0], 3), np.nan, dtype=np.float64)

    good = finite_positions(pos)
    if not np.any(good):
        return out

    p = pos[good]
    i0 = np.floor(p).astype(np.int64)
    f = p - i0

    x0 = i0[:, 0]
    y0 = i0[:, 1]
    z0 = i0[:, 2]

    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    fx = f[:, 0][:, None]
    fy = f[:, 1][:, None]
    fz = f[:, 2][:, None]

    c000 = np.asarray(field[x0, y0, z0, :], dtype=np.float64)
    c100 = np.asarray(field[x1, y0, z0, :], dtype=np.float64)
    c010 = np.asarray(field[x0, y1, z0, :], dtype=np.float64)
    c110 = np.asarray(field[x1, y1, z0, :], dtype=np.float64)
    c001 = np.asarray(field[x0, y0, z1, :], dtype=np.float64)
    c101 = np.asarray(field[x1, y0, z1, :], dtype=np.float64)
    c011 = np.asarray(field[x0, y1, z1, :], dtype=np.float64)
    c111 = np.asarray(field[x1, y1, z1, :], dtype=np.float64)

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy

    val = c0 * (1.0 - fz) + c1 * fz

    out[good] = val
    return out


def rhs_transport(
    kind: str,
    pos: np.ndarray,
    alpha: float,
    u0: np.ndarray,
    b0: np.ndarray,
    u1: np.ndarray,
    b1: np.ndarray,
) -> np.ndarray:
    u_a = None
    b_a = None

    if kind in ["u", "zplus", "zminus"]:
        u_start = interp_vec(u0, pos)
        u_end = interp_vec(u1, pos)
        u_a = (1.0 - alpha) * u_start + alpha * u_end

    if kind in ["B", "zplus", "zminus"]:
        b_start = interp_vec(b0, pos)
        b_end = interp_vec(b1, pos)
        b_a = (1.0 - alpha) * b_start + alpha * b_end

    if kind == "u":
        vel = u_a
    elif kind == "B":
        vel = b_a
    elif kind == "zplus":
        vel = u_a + b_a
    elif kind == "zminus":
        vel = u_a - b_a
    else:
        raise ValueError(f"Unknown transport kind: {kind}")

    # Convert physical velocity units to local grid-coordinate velocity.
    return vel / DX_PHYS


def rk2_step(
    pos: np.ndarray,
    kind: str,
    alpha0: float,
    dalpha: float,
    dt: float,
    u0: np.ndarray,
    b0: np.ndarray,
    u1: np.ndarray,
    b1: np.ndarray,
) -> np.ndarray:
    k1 = rhs_transport(kind, pos, alpha0, u0, b0, u1, b1)
    mid = pos + 0.5 * dt * k1

    k2 = rhs_transport(kind, mid, alpha0 + 0.5 * dalpha, u0, b0, u1, b1)
    new = pos + dt * k2

    bad = ~finite_positions(new)
    new[bad] = np.nan

    return new


def pair_r2_stats(pos: np.ndarray) -> Tuple[float, float, float, int]:
    pairs = pos.reshape(-1, 2, 3)
    x1 = pairs[:, 0, :]
    x2 = pairs[:, 1, :]

    good = np.all(np.isfinite(x1), axis=1) & np.all(np.isfinite(x2), axis=1)
    if not np.any(good):
        return np.nan, np.nan, 0.0, 0

    r = x2[good] - x1[good]
    r2 = np.sum(r * r, axis=1)

    mean = float(np.mean(r2))
    sem = float(np.std(r2, ddof=1) / math.sqrt(len(r2))) if len(r2) > 1 else np.nan
    frac = float(np.mean(good))

    return mean, sem, frac, int(len(r2))


def mismatch_stats(pos_u: np.ndarray, pos_f: np.ndarray) -> Tuple[float, float, float, int]:
    good = np.all(np.isfinite(pos_u), axis=1) & np.all(np.isfinite(pos_f), axis=1)

    if not np.any(good):
        return np.nan, np.nan, 0.0, 0

    d = pos_f[good] - pos_u[good]
    d2 = np.sum(d * d, axis=1)

    mean = float(np.mean(d2))
    sem = float(np.std(d2, ddof=1) / math.sqrt(len(d2))) if len(d2) > 1 else np.nan
    frac = float(np.mean(good))

    return mean, sem, frac, int(len(d2))


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(good) < 4:
        return np.nan

    xx = x[good]
    yy = y[good]

    if np.std(xx) <= 0.0 or np.std(yy) <= 0.0:
        return np.nan

    return float(np.corrcoef(xx, yy)[0, 1])


def bridge_response_samples(
    pos_B: np.ndarray,
    u_arr: np.ndarray,
    b_arr: np.ndarray,
) -> Dict[str, np.ndarray]:
    pairs = pos_B.reshape(-1, 2, 3)
    x1 = pairs[:, 0, :]
    x2 = pairs[:, 1, :]

    good_pair = np.all(np.isfinite(x1), axis=1) & np.all(np.isfinite(x2), axis=1)

    out = {
        "rB": np.array([], dtype=float),
        "sigma_B": np.array([], dtype=float),
        "sigma_u": np.array([], dtype=float),
    }

    if not np.any(good_pair):
        return out

    x1g = x1[good_pair]
    x2g = x2[good_pair]

    R = x2g - x1g
    r = np.linalg.norm(R, axis=1)

    good_r = np.isfinite(r) & (r > 1e-12)
    if not np.any(good_r):
        return out

    x1g = x1g[good_r]
    x2g = x2g[good_r]
    R = R[good_r]
    r = r[good_r]

    rhat = R / r[:, None]

    u1 = interp_vec(u_arr, x1g)
    u2 = interp_vec(u_arr, x2g)
    b1 = interp_vec(b_arr, x1g)
    b2 = interp_vec(b_arr, x2g)

    du = (u2 - u1) / DX_PHYS
    db = (b2 - b1) / DX_PHYS

    sigma_u = np.sum(du * rhat, axis=1)
    sigma_B = np.sum(db * rhat, axis=1)

    good = np.isfinite(sigma_u) & np.isfinite(sigma_B) & np.isfinite(r)

    out = {
        "rB": r[good],
        "sigma_B": sigma_B[good],
        "sigma_u": sigma_u[good],
    }

    return out


def bridge_summary(samples: Dict[str, np.ndarray]) -> Dict[str, float]:
    sigma_B = samples["sigma_B"]
    sigma_u = samples["sigma_u"]
    rB = samples["rB"]

    n = len(sigma_B)
    if n == 0:
        return {
            "bridge_n": 0,
            "bridge_mean_rB": np.nan,
            "bridge_mean_sigma_B": np.nan,
            "bridge_mean_sigma_u": np.nan,
            "bridge_corr_sigmaB_sigmau": np.nan,
            "bridge_frac_same_sign": np.nan,
            "bridge_mean_sigmau_sigmaB_pos": np.nan,
            "bridge_mean_sigmau_sigmaB_top25": np.nan,
        }

    same_sign = np.mean((sigma_B * sigma_u) > 0.0)

    pos = sigma_B > 0.0
    top = sigma_B >= np.nanquantile(sigma_B, 0.75)

    return {
        "bridge_n": int(n),
        "bridge_mean_rB": float(np.nanmean(rB)),
        "bridge_mean_sigma_B": float(np.nanmean(sigma_B)),
        "bridge_mean_sigma_u": float(np.nanmean(sigma_u)),
        "bridge_corr_sigmaB_sigmau": safe_corr(sigma_B, sigma_u),
        "bridge_frac_same_sign": float(same_sign),
        "bridge_mean_sigmau_sigmaB_pos": float(np.nanmean(sigma_u[pos])) if np.any(pos) else np.nan,
        "bridge_mean_sigmau_sigmaB_top25": float(np.nanmean(sigma_u[top])) if np.any(top) else np.nan,
    }


def diagnose_time(
    t: float,
    slot: int,
    positions: Dict[str, np.ndarray],
    u_arr: np.ndarray,
    b_arr: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    row: Dict[str, float] = {
        "slot": int(slot),
        "time": float(t),
    }

    for kind in FIELD_ORDER:
        mean, sem, frac, n = pair_r2_stats(positions[kind])
        row[f"r2_{kind}_mean"] = mean
        row[f"r2_{kind}_sem"] = sem
        row[f"r2_{kind}_valid_fraction"] = frac
        row[f"r2_{kind}_n"] = n

    for kind in ["B", "zplus", "zminus"]:
        mean, sem, frac, n = mismatch_stats(positions["u"], positions[kind])
        row[f"D_u_{kind}_mean"] = mean
        row[f"D_u_{kind}_sem"] = sem
        row[f"D_u_{kind}_valid_fraction"] = frac
        row[f"D_u_{kind}_n"] = n

    response = bridge_response_samples(positions["B"], u_arr, b_arr)
    row.update(bridge_summary(response))

    return row, response


def write_csv_rows(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_response_samples(path: Path, samples: Dict[str, np.ndarray]) -> None:
    rB = samples["rB"]
    sigma_B = samples["sigma_B"]
    sigma_u = samples["sigma_u"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rB", "sigma_B", "sigma_u"])
        writer.writeheader()
        for a, b, c in zip(rB, sigma_B, sigma_u):
            writer.writerow({"rB": float(a), "sigma_B": float(b), "sigma_u": float(c)})


def conditional_response(
    samples: Dict[str, np.ndarray],
    n_bins: int,
) -> List[Dict[str, float]]:
    sigma_B = samples["sigma_B"]
    sigma_u = samples["sigma_u"]

    good = np.isfinite(sigma_B) & np.isfinite(sigma_u)
    x = sigma_B[good]
    y = sigma_u[good]

    if len(x) < max(20, n_bins):
        return []

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(x, qs)
    edges = np.unique(edges)

    rows: List[Dict[str, float]] = []

    if len(edges) < 3:
        return rows

    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]

        if i == len(edges) - 2:
            m = (x >= lo) & (x <= hi)
        else:
            m = (x >= lo) & (x < hi)

        if np.count_nonzero(m) < 3:
            continue

        yy = y[m]
        xx = x[m]

        rows.append(
            {
                "bin": int(i),
                "sigma_B_lo": float(lo),
                "sigma_B_hi": float(hi),
                "sigma_B_center": float(np.mean(xx)),
                "sigma_u_mean": float(np.mean(yy)),
                "sigma_u_sem": float(np.std(yy, ddof=1) / math.sqrt(len(yy))) if len(yy) > 1 else np.nan,
                "count": int(len(yy)),
            }
        )

    return rows


def write_conditional_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    fieldnames = [
        "bin",
        "sigma_B_lo",
        "sigma_B_hi",
        "sigma_B_center",
        "sigma_u_mean",
        "sigma_u_sem",
        "count",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_pair_dispersion(summary_rows: List[Dict[str, float]], out_path: Path) -> None:
    t = np.array([r["time"] for r in summary_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))

    labels = {
        "u": r"$u$",
        "B": r"$B$",
        "zplus": r"$z^+$",
        "zminus": r"$z^-$",
    }

    for kind in FIELD_ORDER:
        y = np.array([r[f"r2_{kind}_mean"] for r in summary_rows], dtype=float)
        e = np.array([r[f"r2_{kind}_sem"] for r in summary_rows], dtype=float)

        m = np.isfinite(t) & np.isfinite(y) & (t > 0.0) & (y > 0.0)
        if not np.any(m):
            continue

        ax.plot(t[m], y[m], marker="o", markersize=2.2, linewidth=1.0, label=labels[kind])
        ax.errorbar(t[m], y[m], yerr=e[m], fmt="none", ecolor="black", elinewidth=0.5, capsize=1.2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\langle r^2(t)\rangle$")
    ax.legend(fontsize=8, frameon=True)
    ax.tick_params(axis="both", which="major", direction="in", length=3)
    ax.tick_params(axis="both", which="minor", direction="in", length=2)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)


def plot_history_mismatch(summary_rows: List[Dict[str, float]], out_path: Path) -> None:
    t = np.array([r["time"] for r in summary_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))

    labels = {
        "B": r"$D_{uB}$",
        "zplus": r"$D_{u+}$",
        "zminus": r"$D_{u-}$",
    }

    for kind in ["B", "zplus", "zminus"]:
        y = np.array([r[f"D_u_{kind}_mean"] for r in summary_rows], dtype=float)
        e = np.array([r[f"D_u_{kind}_sem"] for r in summary_rows], dtype=float)

        m = np.isfinite(t) & np.isfinite(y) & (t > 0.0) & (y > 0.0)
        if not np.any(m):
            continue

        ax.plot(t[m], y[m], marker="o", markersize=2.2, linewidth=1.0, label=labels[kind])
        ax.errorbar(t[m], y[m], yerr=e[m], fmt="none", ecolor="black", elinewidth=0.5, capsize=1.2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\langle |X^F(t)-X^u(t)|^2\rangle$")
    ax.legend(fontsize=8, frameon=True)
    ax.tick_params(axis="both", which="major", direction="in", length=3)
    ax.tick_params(axis="both", which="minor", direction="in", length=2)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)


def plot_velocity_response(
    samples: Dict[str, np.ndarray],
    cond_rows: List[Dict[str, float]],
    out_path: Path,
) -> None:
    sigma_B = samples["sigma_B"]
    sigma_u = samples["sigma_u"]

    good = np.isfinite(sigma_B) & np.isfinite(sigma_u)
    x = sigma_B[good]
    y = sigma_u[good]

    fig = plt.figure(figsize=(9.5, 3.8))
    ax0 = fig.add_axes([0.085, 0.16, 0.38, 0.78])
    ax1 = fig.add_axes([0.595, 0.16, 0.36, 0.78])

    if len(x) > 0:
        hb = ax0.hexbin(x, y, gridsize=60, mincnt=1, bins="log")
        cb = fig.colorbar(hb, ax=ax0, fraction=0.046, pad=0.04)
        cb.set_label("counts")
        ax0.axhline(0.0, linestyle="--", linewidth=0.8)
        ax0.axvline(0.0, linestyle="--", linewidth=0.8)

    ax0.set_xlabel(r"$\delta B\cdot\hat R_B/\Delta x$")
    ax0.set_ylabel(r"$\delta u\cdot\hat R_B/\Delta x$")

    if cond_rows:
        xc = np.array([r["sigma_B_center"] for r in cond_rows], dtype=float)
        ym = np.array([r["sigma_u_mean"] for r in cond_rows], dtype=float)
        ye = np.array([r["sigma_u_sem"] for r in cond_rows], dtype=float)

        ax1.plot(xc, ym, marker="o", markersize=3.0, linewidth=1.0)
        ax1.errorbar(xc, ym, yerr=ye, fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        ax1.axhline(0.0, linestyle="--", linewidth=0.8)

    ax1.set_xlabel(r"$\delta B\cdot\hat R_B/\Delta x$")
    ax1.set_ylabel(r"$\langle \delta u\cdot\hat R_B/\Delta x\rangle$")

    for ax in [ax0, ax1]:
        ax.tick_params(axis="both", which="major", direction="in", length=3)
        ax.tick_params(axis="both", which="minor", direction="in", length=2)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)


def write_parameters(path: Path, args: argparse.Namespace, times: List[int], response_slot: int) -> None:
    with open(path, "w") as f:
        f.write(f"SCRIPT_VERSION: {SCRIPT_VERSION}\n")
        f.write(f"DATA_ROOT: {DATA_ROOT}\n")
        f.write(f"U_DIR: {U_DIR}\n")
        f.write(f"B_DIR: {B_DIR}\n")
        f.write(f"run_tag: {args.run_tag}\n")
        f.write(f"n_pairs: {args.n_pairs}\n")
        f.write(f"r0: {args.r0}\n")
        f.write(f"seed: {args.seed}\n")
        f.write(f"margin: {args.margin}\n")
        f.write(f"substeps_per_snapshot: {args.substeps_per_snapshot}\n")
        f.write(f"max_snapshots: {args.max_snapshots}\n")
        f.write(f"response_time_requested: {args.response_time}\n")
        f.write(f"response_slot: {response_slot}\n")
        f.write(f"time_indices: {','.join(str(x) for x in times)}\n")
        f.write(f"dx_phys: {DX_PHYS}\n")


def main() -> None:
    args = parse_args()

    if args.substeps_per_snapshot < 1:
        raise ValueError("--substeps-per-snapshot must be >= 1")

    rng = np.random.default_rng(args.seed)

    times_idx = discover_common_times(args.max_snapshots)
    tidx0 = times_idx[0]
    times_phys = np.array([physical_time(t, tidx0) for t in times_idx], dtype=float)

    response_slot = int(np.argmin(np.abs(times_phys - args.response_time)))
    response_time_actual = float(times_phys[response_slot])

    out_dir = OUTPUT_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    write_parameters(out_dir / "run_parameters.txt", args, times_idx, response_slot)

    initial_positions = make_initial_pairs(
        n_pairs=args.n_pairs,
        r0=args.r0,
        margin=args.margin,
        rng=rng,
    )

    positions: Dict[str, np.ndarray] = {
        kind: initial_positions.copy() for kind in FIELD_ORDER
    }

    summary_rows: List[Dict[str, float]] = []
    response_selected: Dict[str, np.ndarray] = {
        "rB": np.array([], dtype=float),
        "sigma_B": np.array([], dtype=float),
        "sigma_u": np.array([], dtype=float),
    }

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Using {len(times_idx)} snapshots from {times_idx[0]} to {times_idx[-1]}")
    print(f"response slot={response_slot}, response time={response_time_actual:.6f}")
    print(f"n_pairs={args.n_pairs}, markers={2 * args.n_pairs}")

    # Diagnose initial state.
    u_now, b_now = load_snapshot(times_idx[0])
    row, response = diagnose_time(
        t=float(times_phys[0]),
        slot=0,
        positions=positions,
        u_arr=u_now,
        b_arr=b_now,
    )
    summary_rows.append(row)

    if response_slot == 0:
        response_selected = response

    # Main integration loop.
    for k in range(len(times_idx) - 1):
        tidx_a = times_idx[k]
        tidx_b = times_idx[k + 1]

        t_a = float(times_phys[k])
        t_b = float(times_phys[k + 1])
        dt_total = t_b - t_a

        u0, b0 = load_snapshot(tidx_a)
        u1, b1 = load_snapshot(tidx_b)

        n_sub = args.substeps_per_snapshot
        dt = dt_total / n_sub
        dalpha = 1.0 / n_sub

        for s in range(n_sub):
            alpha0 = s / n_sub

            for kind in FIELD_ORDER:
                positions[kind] = rk2_step(
                    pos=positions[kind],
                    kind=kind,
                    alpha0=alpha0,
                    dalpha=dalpha,
                    dt=dt,
                    u0=u0,
                    b0=b0,
                    u1=u1,
                    b1=b1,
                )

        # Diagnose at stored time k+1 using exact stored fields u1,b1.
        row, response = diagnose_time(
            t=t_b,
            slot=k + 1,
            positions=positions,
            u_arr=u1,
            b_arr=b1,
        )
        summary_rows.append(row)

        if k + 1 == response_slot:
            response_selected = response

        if (k + 1) % 4 == 0 or (k + 1) == len(times_idx) - 1:
            print(
                f"slot {k+1:03d}/{len(times_idx)-1:03d}, "
                f"t={t_b:.3f}, "
                f"r2_B={row['r2_B_mean']:.3g}, "
                f"D_u_B={row['D_u_B_mean']:.3g}, "
                f"corr={row['bridge_corr_sigmaB_sigmau']:.3g}, "
                f"bridge_n={row['bridge_n']}"
            )

    # Write summary.
    summary_csv = out_dir / "time_summary.csv"
    write_csv_rows(summary_csv, summary_rows)

    response_tag = f"t{response_slot:03d}"
    response_csv = out_dir / f"response_samples_{response_tag}.csv"
    conditional_csv = out_dir / f"response_conditional_{response_tag}.csv"

    save_response_samples(response_csv, response_selected)
    cond_rows = conditional_response(response_selected, args.conditional_bins)
    write_conditional_csv(conditional_csv, cond_rows)

    # Plots.
    pair_plot = PLOT_DIR / f"{args.run_tag}_pair_dispersion_loglog.pdf"
    mismatch_plot = PLOT_DIR / f"{args.run_tag}_history_mismatch_loglog.pdf"
    response_plot = PLOT_DIR / f"{args.run_tag}_velocity_response_{response_tag}.pdf"

    plot_pair_dispersion(summary_rows, pair_plot)
    plot_history_mismatch(summary_rows, mismatch_plot)
    plot_velocity_response(response_selected, cond_rows, response_plot)

    print("\nDone.")
    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {response_csv}")
    print(f"Wrote: {conditional_csv}")
    print(f"Wrote: {pair_plot}")
    print(f"Wrote: {mismatch_plot}")
    print(f"Wrote: {response_plot}")


if __name__ == "__main__":
    main()