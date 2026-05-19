#!/usr/bin/env python3
"""
smoke_pairlocal_correlation_lengths.py

MHD_Pathlines project.

Pathline-sampled correlation-length diagnostic.

Uses existing disturbance-cloud trajectories from:

    outputs/cloud_ensemble_checks/spatial_r20_c32_m128/cloud_ensemble_evolution.npz

No pathlines are rerun.

At one stored time, choose valid marker pairs from the evolved cloud ensemble.
For each pair midpoint M_ij(t), compute the local coarse-grained magnetic
direction b_L(M_ij,t). Then measure centered Elsasser increments along b_L
and along two perpendicular directions.

This gives pathline-sampled structure functions:

    S2_parallel(r)
    S2_perp(r)

Then invert:

    S2_parallel(l_parallel) = S2_perp(l_perp)

to estimate l_parallel(l_perp).

Current intended run:
    l_perp = 16,18,...,60
    l_parallel search = 16,18,...,192
    n_pairs = 30000

The matched-length plot includes:
    - measured l_parallel(l_perp)
    - diagonal l_parallel = l_perp
    - fixed-exponent l_perp^(2/3) reference fitted only in amplitude

The 2/3 curve is a reference guide, not an exponent claim.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
RUN_ID = "spatial_r20_c32_m128"

ENSEMBLE_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cloud_ensemble_checks"
    / RUN_ID
    / "cloud_ensemble_evolution.npz"
)

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)
U_DIR = DATA_ROOT / "raw_u_cubes"
B_DIR = DATA_ROOT / "raw_b_cubes"

OUT_DIR = PROJECT_ROOT / "outputs" / "pairlocal_correlation_smoketest"
PLOT_DIR = PROJECT_ROOT / "plots"
LOG_DIR = PROJECT_ROOT / "logs"

CUBE_SIZE = 448
B_LOCAL_HALF_WIDTH = 16

DEFAULT_N_PAIRS = 30000
DEFAULT_TIME_SLOT = 24
DEFAULT_SEED = 20260515

# Full separations in grid units. Centered increments use M +/- 0.5*r*direction.
# Meaning-focused range:
#   l_perp = 16,18,...,60
#   l_parallel search = 16,18,...,192
PERP_SEPS = np.arange(16.0, 60.0 + 1e-9, 2.0)
PAR_SEPS = np.arange(16.0, 192.0 + 1e-9, 2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["zplus", "zminus"], default="zplus")
    parser.add_argument("--time-slot", type=int, default=DEFAULT_TIME_SLOT)
    parser.add_argument("--n-pairs", type=int, default=DEFAULT_N_PAIRS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--run-tag", type=str, default=None)
    return parser.parse_args()


def u_file(tidx: int) -> Path:
    return U_DIR / f"u_t{int(tidx):04d}.npy"


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{int(tidx):04d}.npy"


def family_symbol(family: str) -> str:
    if family == "zplus":
        return "+"
    if family == "zminus":
        return "-"
    raise ValueError(f"unknown family={family}")


def inside_domain(pos: np.ndarray) -> np.ndarray:
    return np.all((pos >= 0.0) & (pos <= float(CUBE_SIZE - 1)), axis=1)


def interp_vec(arr: np.ndarray, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = pos.shape[0]
    vals = np.full((n, 3), np.nan, dtype=np.float64)

    valid = inside_domain(pos)
    if not np.any(valid):
        return vals, valid

    p = np.clip(pos[valid], 0.0, float(CUBE_SIZE - 1))

    base = np.floor(np.minimum(p, float(CUBE_SIZE - 2) + 0.999999999)).astype(np.int64)
    base = np.clip(base, 0, CUBE_SIZE - 2)
    frac = p - base.astype(np.float64)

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


def interp_z(
    u_arr: np.ndarray,
    b_arr: np.ndarray,
    pos: np.ndarray,
    family: str,
) -> Tuple[np.ndarray, np.ndarray]:
    u, ok_u = interp_vec(u_arr, pos)
    b, ok_b = interp_vec(b_arr, pos)
    ok = ok_u & ok_b

    if family == "zplus":
        z = u + b
    elif family == "zminus":
        z = u - b
    else:
        raise ValueError(f"unknown family={family}")

    z[~ok] = np.nan
    return z, ok


def local_mean_vector(arr: np.ndarray, center: np.ndarray, half_width: int) -> np.ndarray:
    if not np.all(np.isfinite(center)):
        return np.full(3, np.nan, dtype=np.float64)

    c = np.rint(center).astype(np.int64)
    lo = np.maximum(c - half_width, 0)
    hi = np.minimum(c + half_width + 1, CUBE_SIZE)

    if np.any(hi <= lo):
        return np.full(3, np.nan, dtype=np.float64)

    block = np.asarray(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=np.float64)
    return np.mean(block.reshape(-1, 3), axis=0)


def make_perp_basis(bhat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    bhat = np.asarray(bhat, dtype=np.float64)
    n = float(np.linalg.norm(bhat))
    if not np.isfinite(n) or n <= 1e-14:
        raise ValueError("bad bhat")

    e3 = bhat / n

    trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(trial, e3))) > 0.85:
        trial = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    e1 = np.cross(e3, trial)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    e2 = e2 / np.linalg.norm(e2)

    return e1, e2


def centered_increment_s2(
    u_arr: np.ndarray,
    b_arr: np.ndarray,
    centers: np.ndarray,
    directions: np.ndarray,
    sep: float,
    family: str,
) -> Tuple[float, float, int]:
    p_plus = centers + 0.5 * sep * directions
    p_minus = centers - 0.5 * sep * directions

    z_plus, ok_plus = interp_z(u_arr, b_arr, p_plus, family)
    z_minus, ok_minus = interp_z(u_arr, b_arr, p_minus, family)

    ok = ok_plus & ok_minus
    if not np.any(ok):
        return float("nan"), float("nan"), 0

    dz = z_plus[ok] - z_minus[ok]
    vals = np.sum(dz * dz, axis=1)
    vals = vals[np.isfinite(vals)]

    n = int(vals.size)
    if n == 0:
        return float("nan"), float("nan"), 0

    mean = float(np.mean(vals))
    sem = float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return mean, sem, n


def choose_marker_pairs(
    data: np.lib.npyio.NpzFile,
    family: str,
    time_slot: int,
    n_pairs: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)

    initial_points = np.asarray(data["initial_points"], dtype=np.float64)
    n_clouds, n_markers, _ = initial_points.shape

    positions = np.asarray(data[f"{family}_positions"], dtype=np.float64)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)

    n_times = positions.shape[0]
    if time_slot < 0 or time_slot >= n_times:
        raise ValueError(f"time_slot must be in [0,{n_times - 1}], got {time_slot}")

    positions = positions.reshape(n_times, n_clouds, n_markers, 3)
    valid = valid.reshape(n_times, n_clouds, n_markers)

    valid_ids_by_cloud = []
    weights = []

    for c in range(n_clouds):
        ids = np.where(valid[time_slot, c])[0]
        valid_ids_by_cloud.append(ids)
        if ids.size >= 2:
            weights.append(ids.size * (ids.size - 1) / 2.0)
        else:
            weights.append(0.0)

    weights = np.asarray(weights, dtype=np.float64)
    if np.sum(weights) <= 0.0:
        raise RuntimeError("No valid clouds with at least two markers.")

    weights = weights / np.sum(weights)

    chosen_pairs = set()
    centers = []
    pair_sep = []
    cloud_ids = []

    max_attempts = max(10000, 50 * n_pairs)
    attempts = 0

    while len(centers) < n_pairs and attempts < max_attempts:
        attempts += 1

        c = int(rng.choice(np.arange(n_clouds), p=weights))
        ids = valid_ids_by_cloud[c]
        if ids.size < 2:
            continue

        i, j = rng.choice(ids, size=2, replace=False)
        i = int(i)
        j = int(j)
        if i > j:
            i, j = j, i

        key = (c, i, j)
        if key in chosen_pairs:
            continue

        chosen_pairs.add(key)

        xi = positions[time_slot, c, i]
        xj = positions[time_slot, c, j]

        centers.append(0.5 * (xi + xj))
        pair_sep.append(float(np.linalg.norm(xi - xj)))
        cloud_ids.append(c)

    if len(centers) < n_pairs:
        print(f"WARNING: requested {n_pairs} unique pairs but only found {len(centers)}.")

    return (
        np.asarray(centers, dtype=np.float64),
        np.asarray(pair_sep, dtype=np.float64),
        np.asarray(cloud_ids, dtype=np.int64),
    )


def invert_lparallel(par_sep: np.ndarray, s2_par: np.ndarray, target: float) -> float:
    x = np.asarray(par_sep, dtype=np.float64)
    y = np.asarray(s2_par, dtype=np.float64)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    x = x[mask]
    y = y[mask]

    if x.size < 3 or not np.isfinite(target) or target <= 0.0:
        return float("nan")

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # Monotone envelope avoids tiny noisy reversals during inversion.
    y_env = np.maximum.accumulate(y)

    if target < y_env[0] or target > y_env[-1]:
        return float("nan")

    lx = np.log(x)
    ly = np.log(y_env)
    lt = math.log(target)

    unique_ly, unique_idx = np.unique(ly, return_index=True)
    if unique_ly.size < 2:
        return float("nan")

    lx_unique = lx[unique_idx]
    return float(np.exp(np.interp(lt, unique_ly, lx_unique)))


def safe_yerr(y: np.ndarray, yerr: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    yerr = np.asarray(yerr, dtype=np.float64)

    out = yerr.copy()
    out[~np.isfinite(out)] = 0.0
    out = np.maximum(out, 0.0)

    # Keep log-axis lower bounds positive.
    positive = np.isfinite(y) & (y > 0.0)
    out[positive] = np.minimum(out[positive], 0.8 * y[positive])
    out[~positive] = 0.0

    return out


def save_s2_plot(run_tag: str, family: str, rows: List[Dict[str, object]]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    sep = np.array([r["sep"] for r in rows], dtype=float)

    s2par = np.array([r["S2_parallel"] for r in rows], dtype=float)
    s2par_sem = np.array([r["S2_parallel_sem"] for r in rows], dtype=float)

    s2perp = np.array([r["S2_perp"] for r in rows], dtype=float)
    s2perp_sem = np.array([r["S2_perp_sem"] for r in rows], dtype=float)

    plus_or_minus = family_symbol(family)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))

    line_par, = ax.plot(
        sep,
        s2par,
        marker="o",
        markersize=2.6,
        linewidth=1.1,
        label=r"parallel",
    )
    ax.errorbar(
        sep,
        s2par,
        yerr=safe_yerr(s2par, s2par_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.7,
        capsize=1.8,
        capthick=0.7,
        label="_nolegend_",
    )

    line_perp, = ax.plot(
        sep,
        s2perp,
        marker="s",
        markersize=2.6,
        linewidth=1.1,
        label=r"perpendicular",
    )
    ax.errorbar(
        sep,
        s2perp,
        yerr=safe_yerr(s2perp, s2perp_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.7,
        capsize=1.8,
        capthick=0.7,
        label="_nolegend_",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(
        rf"$S_2^{{{plus_or_minus}}}(r)=\langle|\delta z^{{{plus_or_minus}}}|^2\rangle$"
    )

    ax.legend(handles=[line_par, line_perp], fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_tag}_{family}_S2_parallel_perp_loglog.pdf")
    plt.close(fig)


def save_length_plot(run_tag: str, family: str, rows: List[Dict[str, object]]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    lperp = np.array([r["lperp"] for r in rows], dtype=float)
    lpar = np.array([r["lparallel_match"] for r in rows], dtype=float)

    mask = np.isfinite(lperp) & np.isfinite(lpar) & (lperp > 0.0) & (lpar > 0.0)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))

    line_data, = ax.plot(
        lperp[mask],
        lpar[mask],
        marker="o",
        markersize=3.0,
        linewidth=1.2,
        label=r"matched lengths",
    )

    legend_handles = [line_data]

    if np.any(mask):
        xmin = float(np.nanmin(lperp[mask]))
        xmax = float(np.nanmax(lperp[mask]))
        xx = np.array([xmin, xmax])

        line_diag, = ax.plot(
            xx,
            xx,
            linestyle=":",
            linewidth=1.0,
            label=r"$\ell_\parallel=\ell_\perp$",
        )
        legend_handles.append(line_diag)

        # Fixed-exponent reference: fit only the amplitude of l_perp^(2/3).
        amp = float(
            np.exp(
                np.mean(
                    np.log(lpar[mask]) - (2.0 / 3.0) * np.log(lperp[mask])
                )
            )
        )
        line_ref, = ax.plot(
            xx,
            amp * xx ** (2.0 / 3.0),
            linestyle="--",
            linewidth=1.0,
            label=r"$\ell_\perp^{2/3}$",
        )
        legend_handles.append(line_ref)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\ell_\perp$")
    ax.set_ylabel(r"$\ell_\parallel$")

    ax.legend(handles=legend_handles, fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_tag}_{family}_matched_lengths_loglog.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.run_tag is None:
        run_tag = f"paircorr_meaning_{args.family}_t{args.time_slot:03d}_n{args.n_pairs}"
    else:
        run_tag = args.run_tag

    if not ENSEMBLE_FILE.exists():
        raise FileNotFoundError(f"Missing ensemble file: {ENSEMBLE_FILE}")

    data = np.load(ENSEMBLE_FILE, allow_pickle=False)
    time = np.asarray(data["time"], dtype=np.float64)
    time_indices = np.asarray(data["time_indices"], dtype=np.int64)

    tidx = int(time_indices[args.time_slot])
    tphys = float(time[args.time_slot])

    u_arr = np.load(u_file(tidx), mmap_mode="r")
    b_arr = np.load(b_file(tidx), mmap_mode="r")

    centers, pair_sep, cloud_ids = choose_marker_pairs(
        data=data,
        family=args.family,
        time_slot=args.time_slot,
        n_pairs=args.n_pairs,
        seed=args.seed,
    )

    bhats = []
    centers_good = []
    pair_sep_good = []
    cloud_ids_good = []

    for m, sep, cid in zip(centers, pair_sep, cloud_ids):
        bL = local_mean_vector(b_arr, m, B_LOCAL_HALF_WIDTH)
        bnorm = float(np.linalg.norm(bL))
        if np.isfinite(bnorm) and bnorm > 1e-14:
            bhats.append(bL / bnorm)
            centers_good.append(m)
            pair_sep_good.append(sep)
            cloud_ids_good.append(cid)

    centers = np.asarray(centers_good, dtype=np.float64)
    bhats = np.asarray(bhats, dtype=np.float64)
    pair_sep = np.asarray(pair_sep_good, dtype=np.float64)
    cloud_ids = np.asarray(cloud_ids_good, dtype=np.int64)

    n_good = centers.shape[0]
    if n_good < 5:
        raise RuntimeError(f"Too few good pair midpoints: {n_good}")

    e1 = np.full_like(bhats, np.nan)
    e2 = np.full_like(bhats, np.nan)
    for k in range(n_good):
        e1[k], e2[k] = make_perp_basis(bhats[k])

    rows = []
    s2_par_by_sep = []

    all_seps = sorted(set(PERP_SEPS.tolist() + PAR_SEPS.tolist()))

    for sep in all_seps:
        sep = float(sep)

        par_mean, par_sem, par_n = centered_increment_s2(
            u_arr,
            b_arr,
            centers,
            bhats,
            sep,
            args.family,
        )

        centers_perp = np.vstack([centers, centers])
        dirs_perp = np.vstack([e1, e2])

        perp_mean, perp_sem, perp_n = centered_increment_s2(
            u_arr,
            b_arr,
            centers_perp,
            dirs_perp,
            sep,
            args.family,
        )

        rows.append({
            "sep": sep,
            "S2_parallel": par_mean,
            "S2_parallel_sem": par_sem,
            "N_parallel": par_n,
            "S2_perp": perp_mean,
            "S2_perp_sem": perp_sem,
            "N_perp": perp_n,
        })

        s2_par_by_sep.append(par_mean)

    par_sep = np.array(all_seps, dtype=float)
    s2_par = np.array(s2_par_by_sep, dtype=float)

    s2_perp_lookup = {float(r["sep"]): float(r["S2_perp"]) for r in rows}

    length_rows = []
    for lperp in PERP_SEPS:
        target = s2_perp_lookup.get(float(lperp), float("nan"))
        lpar = invert_lparallel(par_sep, s2_par, target)
        length_rows.append({
            "lperp": float(lperp),
            "target_S2_perp": target,
            "lparallel_match": lpar,
            "anisotropy_ratio": lpar / float(lperp) if np.isfinite(lpar) else float("nan"),
        })

    s2_csv = OUT_DIR / f"{run_tag}_{args.family}_S2.csv"
    with open(s2_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sep",
                "S2_parallel",
                "S2_parallel_sem",
                "N_parallel",
                "S2_perp",
                "S2_perp_sem",
                "N_perp",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    length_csv = OUT_DIR / f"{run_tag}_{args.family}_matched_lengths.csv"
    with open(length_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lperp",
                "target_S2_perp",
                "lparallel_match",
                "anisotropy_ratio",
            ],
        )
        writer.writeheader()
        for row in length_rows:
            writer.writerow(row)

    save_s2_plot(run_tag, args.family, rows)
    save_length_plot(run_tag, args.family, length_rows)

    log_text = "\n".join([
        "Pair-local pathline-sampled correlation diagnostic",
        "=" * 80,
        f"run_tag: {run_tag}",
        f"family: {args.family}",
        f"time_slot: {args.time_slot}",
        f"physical_time: {tphys}",
        f"jhtdb_time_index: {tidx}",
        f"requested_pairs: {args.n_pairs}",
        f"usable_pair_midpoints: {n_good}",
        f"lperp_values: {PERP_SEPS[0]:.0f},{PERP_SEPS[1]:.0f},...,{PERP_SEPS[-1]:.0f}",
        f"parallel_search_values: {PAR_SEPS[0]:.0f},{PAR_SEPS[1]:.0f},...,{PAR_SEPS[-1]:.0f}",
        f"mean_existing_marker_pair_sep: {np.mean(pair_sep):.6g}",
        f"median_existing_marker_pair_sep: {np.median(pair_sep):.6g}",
        f"S2 CSV: {s2_csv}",
        f"matched-length CSV: {length_csv}",
        f"S2 plot: {PLOT_DIR / (run_tag + '_' + args.family + '_S2_parallel_perp_loglog.pdf')}",
        f"length plot: {PLOT_DIR / (run_tag + '_' + args.family + '_matched_lengths_loglog.pdf')}",
    ])

    log_file = LOG_DIR / f"{run_tag}_{args.family}.log"
    log_file.write_text(log_text)

    print(log_text)
    print("")
    print("Matched lengths:")
    for row in length_rows:
        print(
            f"  lperp={row['lperp']:6.1f}, "
            f"lparallel={row['lparallel_match']:8.3g}, "
            f"ratio={row['anisotropy_ratio']:7.3g}"
        )


if __name__ == "__main__":
    main()