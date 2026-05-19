#!/usr/bin/env python3
"""
run_cloud_ensemble_check.py

MHD_Pathlines project.

General ensemble disturbance-cloud script.

It supports two initial-cloud selection modes:

  --selection-mode metric
      Sasaki / position--Elsasser metric:
          d^2 = |dx|^2 + alpha |dZ|^2

  --selection-mode spatial
      position-only control:
          d^2 = |dx|^2

The position-only run is the key control for testing whether the
position--Elsasser metric adds information beyond ordinary spatial clouds.

Default intended control run:
    python scripts/run_cloud_ensemble_check.py \
      --selection-mode spatial \
      --run-id spatial_r20_c32_m128 \
      --n-clouds 32 \
      --n-markers 128 \
      --seed 20260515 \
      --print-every 4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "cloud_ensemble_checks"
PLOT_DIR = PROJECT_ROOT / "plots"
LOG_DIR = PROJECT_ROOT / "logs"

N_GRID_FULL = 1024
L_BOX_PHYS = 2.0 * math.pi
DX_PHYS = L_BOX_PHYS / N_GRID_FULL
JHTDB_DT_PER_INDEX = 0.0025
CUBE_SIZE = 448

DEFAULT_N_CLOUDS = 32
DEFAULT_N_MARKERS = 128
DEFAULT_SEED = 20260515

CENTER_LOW = 112
CENTER_HIGH = 336

CAND_HALF_WIDTH = 32
TARGET_RMS_PAIR = 20.0
ACCEPTABLE_RMS_PAIR_RANGE = (18.0, 24.0)

L_REF = 64.0
LAMBDA_FACTOR = 1.0
STATE_MODE = "both"

B_LOCAL_HALF_WIDTH = 16
N_SUBSTEPS_PER_SNAPSHOT = 4

TRUST_LPERP_MAX = 80.0
TRUST_VALID_MIN = 0.90

FAMILIES = ["zplus_cloud", "zminus_cloud"]

FAMILY_LABEL = {
    "zplus_cloud": r"$z^+$ cloud",
    "zminus_cloud": r"$z^-$ cloud",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-mode", choices=["metric", "spatial"], default="metric")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--n-clouds", type=int, default=DEFAULT_N_CLOUDS)
    parser.add_argument("--n-markers", type=int, default=DEFAULT_N_MARKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--print-every", type=int, default=4)
    return parser.parse_args()


def make_run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    return f"{args.selection_mode}_r20_c{args.n_clouds}_m{args.n_markers}"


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
    return U_DIR / f"u_t{int(tidx):04d}.npy"


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{int(tidx):04d}.npy"


def pair_rms(points: np.ndarray) -> float:
    n = points.shape[0]
    if n < 2:
        return float("nan")
    diff = points[:, None, :] - points[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    iu = np.triu_indices(n, k=1)
    return float(np.sqrt(np.mean(d2[iu])))


def farthest_point_sample(points: np.ndarray, n_select: int, seed_index: int = 0) -> np.ndarray:
    n = points.shape[0]
    if n_select > n:
        raise ValueError(f"n_select={n_select} > n={n}")

    selected = np.empty(n_select, dtype=np.int64)
    selected[0] = seed_index

    min_d2 = np.sum((points - points[seed_index]) ** 2, axis=1)

    for k in range(1, n_select):
        idx = int(np.argmax(min_d2))
        selected[k] = idx
        d2_new = np.sum((points - points[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    return selected


def build_state_vectors(u: np.ndarray, b: np.ndarray) -> np.ndarray:
    zp = u + b
    zm = u - b

    if STATE_MODE == "zplus":
        state = zp
    elif STATE_MODE == "zminus":
        state = zm
    elif STATE_MODE == "both":
        state = np.concatenate([zp, zm], axis=-1)
    else:
        raise ValueError(f"Unknown STATE_MODE: {STATE_MODE}")

    return state.reshape(-1, state.shape[-1])


def compute_zref(u: np.ndarray, b: np.ndarray) -> float:
    zp = (u + b).reshape(-1, 3)
    zm = (u - b).reshape(-1, 3)

    if STATE_MODE == "zplus":
        return float(np.sqrt(np.mean(np.sum(zp * zp, axis=1))))
    if STATE_MODE == "zminus":
        return float(np.sqrt(np.mean(np.sum(zm * zm, axis=1))))
    if STATE_MODE == "both":
        return float(np.sqrt(np.mean(np.sum(zp * zp, axis=1) + np.sum(zm * zm, axis=1))))

    raise ValueError(STATE_MODE)


def load_block(u_mm: np.ndarray, b_mm: np.ndarray, center: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = center - CAND_HALF_WIDTH
    hi = center + CAND_HALF_WIDTH + 1

    if np.any(lo < 0) or np.any(hi > CUBE_SIZE):
        raise ValueError(f"Invalid block bounds for center={center}: lo={lo}, hi={hi}")

    u = np.asarray(u_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=np.float64)
    b = np.asarray(b_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=np.float64)

    axes = [np.arange(lo[d], hi[d], dtype=np.float64) for d in range(3)]
    xx, yy, zz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    return u, b, coords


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


def select_one_cloud(
    cloud_id: int,
    center: np.ndarray,
    u0_mm: np.ndarray,
    b0_mm: np.ndarray,
    n_markers: int,
    selection_mode: str,
) -> Dict[str, object]:
    u, b, coords = load_block(u0_mm, b0_mm, center)

    center_float = center.astype(np.float64)
    dx = coords - center_float[None, :]
    dx2 = np.sum(dx * dx, axis=1)

    zref = float("nan")
    alpha = 0.0
    mean_dz_value = float("nan")

    if selection_mode == "metric":
        state = build_state_vectors(u, b)
        zref = compute_zref(u, b)

        center_mask = np.all(coords == center_float[None, :], axis=1)
        if not np.any(center_mask):
            raise RuntimeError(f"Center point not found for cloud {cloud_id}.")

        center_flat_index = int(np.where(center_mask)[0][0])
        state0 = state[center_flat_index].copy()

        dz = state - state0[None, :]
        dz2 = np.sum(dz * dz, axis=1)

        alpha = (LAMBDA_FACTOR * L_REF / zref) ** 2
        ds2 = dx2 + alpha * dz2

    elif selection_mode == "spatial":
        state = build_state_vectors(u, b)
        center_mask = np.all(coords == center_float[None, :], axis=1)
        if not np.any(center_mask):
            raise RuntimeError(f"Center point not found for cloud {cloud_id}.")
        center_flat_index = int(np.where(center_mask)[0][0])
        state0 = state[center_flat_index].copy()
        dz = state - state0[None, :]
        dz2 = np.sum(dz * dz, axis=1)

        ds2 = dx2.copy()
        alpha = 0.0
        zref = compute_zref(u, b)

    else:
        raise ValueError(f"Unknown selection_mode={selection_mode}")

    order = np.argsort(ds2)

    k_values = [
        n_markers, 192, 256, 384, 512, 768, 1024, 1536, 2048,
        3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152,
    ]
    k_values = sorted(set([k for k in k_values if k >= n_markers and k <= len(order)]))

    trials = []
    for k in k_values:
        candidate_idx = order[:k]
        candidate_points = coords[candidate_idx]

        selected_local = farthest_point_sample(candidate_points, n_markers, seed_index=0)
        selected_idx = candidate_idx[selected_local]
        selected_points = coords[selected_idx]

        rms = pair_rms(selected_points)
        radial = np.sqrt(np.sum((selected_points - center_float[None, :]) ** 2, axis=1))
        selected_mean_dz = float(np.mean(np.sqrt(dz2[selected_idx])))

        trials.append({
            "k": int(k),
            "selected_idx": selected_idx,
            "selected_points": selected_points,
            "rms_pair": float(rms),
            "mean_radius": float(np.mean(radial)),
            "max_radius": float(np.max(radial)),
            "mean_dz": selected_mean_dz,
            "score": float(abs(rms - TARGET_RMS_PAIR)),
        })

    acceptable = [
        tr for tr in trials
        if ACCEPTABLE_RMS_PAIR_RANGE[0] <= tr["rms_pair"] <= ACCEPTABLE_RMS_PAIR_RANGE[1]
    ]
    if acceptable:
        best = min(acceptable, key=lambda tr: tr["score"])
    else:
        best = min(trials, key=lambda tr: tr["score"])

    selected_points = np.asarray(best["selected_points"], dtype=np.float64)
    cloud_center = np.mean(selected_points, axis=0)
    mean_dz_value = float(best["mean_dz"])

    bvec0 = local_mean_vector(b0_mm, cloud_center, B_LOCAL_HALF_WIDTH)
    bnorm0 = float(np.linalg.norm(bvec0))
    if not np.isfinite(bnorm0) or bnorm0 <= 1e-14:
        raise RuntimeError(f"Bad initial B direction for cloud {cloud_id}.")

    bhat0 = bvec0 / bnorm0

    return {
        "cloud_id": cloud_id,
        "seed_center": center.astype(np.float64),
        "initial_center": cloud_center,
        "points": selected_points,
        "bhat0": bhat0,
        "bvec0": bvec0,
        "zref": float(zref),
        "alpha": float(alpha),
        "selected_k": int(best["k"]),
        "rms_pair": float(best["rms_pair"]),
        "mean_radius": float(best["mean_radius"]),
        "max_radius": float(best["max_radius"]),
        "mean_dz": mean_dz_value,
    }


def select_clouds(n_clouds: int, n_markers: int, seed: int, selection_mode: str) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)

    u0_mm = np.load(u_file(1), mmap_mode="r")
    b0_mm = np.load(b_file(1), mmap_mode="r")

    points = np.full((n_clouds, n_markers, 3), np.nan, dtype=np.float64)
    seed_centers = np.full((n_clouds, 3), np.nan, dtype=np.float64)
    initial_centers = np.full((n_clouds, 3), np.nan, dtype=np.float64)
    bhat0 = np.full((n_clouds, 3), np.nan, dtype=np.float64)
    bvec0 = np.full((n_clouds, 3), np.nan, dtype=np.float64)

    zref = np.full(n_clouds, np.nan, dtype=np.float64)
    alpha = np.full(n_clouds, np.nan, dtype=np.float64)
    selected_k = np.zeros(n_clouds, dtype=np.int64)
    rms_pair = np.full(n_clouds, np.nan, dtype=np.float64)
    mean_radius = np.full(n_clouds, np.nan, dtype=np.float64)
    max_radius = np.full(n_clouds, np.nan, dtype=np.float64)
    mean_dz = np.full(n_clouds, np.nan, dtype=np.float64)

    for c in range(n_clouds):
        center = rng.randint(CENTER_LOW, CENTER_HIGH + 1, size=3).astype(np.int64)
        info = select_one_cloud(c, center, u0_mm, b0_mm, n_markers, selection_mode)

        points[c] = info["points"]
        seed_centers[c] = info["seed_center"]
        initial_centers[c] = info["initial_center"]
        bhat0[c] = info["bhat0"]
        bvec0[c] = info["bvec0"]
        zref[c] = info["zref"]
        alpha[c] = info["alpha"]
        selected_k[c] = info["selected_k"]
        rms_pair[c] = info["rms_pair"]
        mean_radius[c] = info["mean_radius"]
        max_radius[c] = info["max_radius"]
        mean_dz[c] = info["mean_dz"]

        print(
            f"selected cloud {c+1:03d}/{n_clouds}: "
            f"mode={selection_mode}, center={center.tolist()}, "
            f"rms_pair={rms_pair[c]:.3f}, K={selected_k[c]}, mean_dz={mean_dz[c]:.4g}"
        )

    return {
        "points": points,
        "seed_centers": seed_centers,
        "initial_centers": initial_centers,
        "bhat0": bhat0,
        "bvec0": bvec0,
        "zref": zref,
        "alpha": alpha,
        "selected_k": selected_k,
        "rms_pair": rms_pair,
        "mean_radius": mean_radius,
        "max_radius": max_radius,
        "mean_dz": mean_dz,
    }


def inside_domain(pos: np.ndarray) -> np.ndarray:
    return np.all((pos >= 0.0) & (pos <= float(CUBE_SIZE - 1)), axis=1)


def interp_vec(arr: np.ndarray, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = pos.shape[0]
    vals = np.full((n, 3), np.nan, dtype=np.float64)

    valid = inside_domain(pos)
    if not np.any(valid):
        return vals, valid

    p = pos[valid]
    p_clip = np.clip(p, 0.0, float(CUBE_SIZE - 1))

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
    u0v, ok_u0 = interp_vec(u0, pos)
    b0v, ok_b0 = interp_vec(b0, pos)
    u1v, ok_u1 = interp_vec(u1, pos)
    b1v, ok_b1 = interp_vec(b1, pos)

    valid = ok_u0 & ok_b0 & ok_u1 & ok_b1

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


def compute_center(pos_cloud: np.ndarray, valid_cloud: np.ndarray) -> np.ndarray:
    if int(np.sum(valid_cloud)) == 0:
        return np.full(3, np.nan, dtype=np.float64)
    return np.mean(pos_cloud[valid_cloud], axis=0)


def pair_sizes_fixed(
    pos_cloud: np.ndarray,
    valid_cloud: np.ndarray,
    bhat0: np.ndarray,
) -> Tuple[float, float, float, int]:
    n_valid = int(np.sum(valid_cloud))
    if n_valid < 2:
        return float("nan"), float("nan"), float("nan"), 0

    p = pos_cloud[valid_cloud]
    diff = p[:, None, :] - p[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    dpar = np.tensordot(diff, bhat0, axes=([2], [0]))
    dpar2 = dpar * dpar
    dperp2 = np.maximum(d2 - dpar2, 0.0)

    iu = np.triu_indices(n_valid, k=1)

    lperp = float(np.sqrt(np.mean(dperp2[iu])))
    lpar = float(np.sqrt(np.mean(dpar2[iu])))
    ltot = float(np.sqrt(np.mean(d2[iu])))

    return lperp, lpar, ltot, int(len(iu[0]))


def compute_metrics_all_clouds(
    pos_flat: np.ndarray,
    valid_flat: np.ndarray,
    bhat0: np.ndarray,
    n_clouds: int,
    n_markers: int,
) -> Dict[str, np.ndarray]:
    pos = pos_flat.reshape(n_clouds, n_markers, 3)
    valid = valid_flat.reshape(n_clouds, n_markers)

    center = np.full((n_clouds, 3), np.nan, dtype=np.float64)
    lperp = np.full(n_clouds, np.nan, dtype=np.float64)
    lparallel = np.full(n_clouds, np.nan, dtype=np.float64)
    ltotal = np.full(n_clouds, np.nan, dtype=np.float64)
    valid_fraction = np.full(n_clouds, np.nan, dtype=np.float64)
    valid_pair_count = np.zeros(n_clouds, dtype=np.int64)

    for c in range(n_clouds):
        center[c] = compute_center(pos[c], valid[c])
        valid_fraction[c] = float(np.mean(valid[c]))

        lp, lpa, lt, npair = pair_sizes_fixed(pos[c], valid[c], bhat0[c])
        lperp[c] = lp
        lparallel[c] = lpa
        ltotal[c] = lt
        valid_pair_count[c] = npair

    return {
        "center": center,
        "lperp": lperp,
        "lparallel": lparallel,
        "ltotal": ltotal,
        "valid_fraction": valid_fraction,
        "valid_pair_count": valid_pair_count,
    }


def loglog_fit(x: np.ndarray, y: np.ndarray, mask_extra: Optional[np.ndarray] = None) -> Dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if mask_extra is not None:
        mask = mask & mask_extra

    if int(np.sum(mask)) < 3:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"), "n": int(np.sum(mask))}

    lx = np.log(x[mask])
    ly = np.log(y[mask])

    coeff = np.polyfit(lx, ly, 1)
    pred = coeff[0] * lx + coeff[1]

    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    return {"slope": float(coeff[0]), "intercept": float(coeff[1]), "r2": r2, "n": int(np.sum(mask))}


def mean_sem(a: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(a, axis=axis)
    n = np.sum(np.isfinite(a), axis=axis)
    std = np.nanstd(a, axis=axis, ddof=1)
    sem = std / np.sqrt(np.maximum(n, 1))
    sem = np.where(n > 1, sem, np.nan)
    return mean, sem


def add_fixed_power_guide(ax, x: np.ndarray, y: np.ndarray, exponent: float, label: str) -> None:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(np.sum(mask)) < 3:
        return

    log_amp = np.mean(np.log(y[mask]) - exponent * np.log(x[mask]))
    amp = float(np.exp(log_amp))

    xg = np.array([np.nanmin(x[mask]), np.nanmax(x[mask])])
    yg = amp * xg ** exponent
    ax.plot(xg, yg, linestyle="--", label=label)


def plot_ensemble(time: np.ndarray, results: Dict[str, Dict[str, np.ndarray]], run_id: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        r = results[family]
        lp_mean, lp_sem = mean_sem(r["lperp"], axis=1)
        la_mean, la_sem = mean_sem(r["lparallel"], axis=1)

        ax.errorbar(
            time, lp_mean, yerr=lp_sem, marker="o", markersize=2.5,
            linewidth=1.0, capsize=2, ecolor="black",
            label=f"{FAMILY_LABEL[family]} $\\ell_\\perp$",
        )
        ax.errorbar(
            time, la_mean, yerr=la_sem, marker="s", markersize=2.5,
            linewidth=1.0, linestyle="--", capsize=2, ecolor="black",
            label=f"{FAMILY_LABEL[family]} $\\ell_\\parallel$",
        )
    ax.set_xlabel("time")
    ax.set_ylabel("cloud size [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_lperp_lparallel_time_linear.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        r = results[family]
        y_mean, y_sem = mean_sem(r["delta_lperp2"], axis=1)
        ax.errorbar(
            time[1:], y_mean[1:], yerr=y_sem[1:], marker="o",
            markersize=2.5, linewidth=1.0, capsize=2,
            ecolor="black", label=FAMILY_LABEL[family],
        )
        add_fixed_power_guide(ax, time[1:], y_mean[1:], 3.0, f"{FAMILY_LABEL[family]} $t^3$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time")
    ax.set_ylabel(r"mean $\Delta \ell_\perp^2$ [grid$^2$]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_delta_lperp2_time_loglog.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        r = results[family]
        x_mean, x_sem = mean_sem(r["delta_lperp"], axis=1)
        y_mean, y_sem = mean_sem(r["sA"], axis=1)
        ax.errorbar(
            x_mean[1:], y_mean[1:], xerr=x_sem[1:], yerr=y_sem[1:],
            marker="o", markersize=2.5, linewidth=1.0,
            capsize=2, ecolor="black", label=FAMILY_LABEL[family],
        )
        add_fixed_power_guide(ax, x_mean[1:], y_mean[1:], 2.0 / 3.0, f"{FAMILY_LABEL[family]} $2/3$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mean $\Delta \ell_\perp$ [grid]")
    ax.set_ylabel("mean local Alfven travel distance [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_sA_vs_delta_lperp_loglog.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        r = results[family]
        x_mean, x_sem = mean_sem(r["delta_lperp"], axis=1)
        y_mean, y_sem = mean_sem(r["s_rel_parallel_local"], axis=1)
        ax.errorbar(
            x_mean[1:], y_mean[1:], xerr=x_sem[1:], yerr=y_sem[1:],
            marker="o", markersize=2.5, linewidth=1.0,
            capsize=2, ecolor="black", label=FAMILY_LABEL[family],
        )
        add_fixed_power_guide(ax, x_mean[1:], y_mean[1:], 2.0 / 3.0, f"{FAMILY_LABEL[family]} $2/3$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mean $\Delta \ell_\perp$ [grid]")
    ax.set_ylabel("mean plasma-frame parallel center path [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_srel_vs_delta_lperp_loglog.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        r = results[family]
        vf_mean, vf_sem = mean_sem(r["valid_fraction"], axis=1)
        ax.errorbar(
            time, vf_mean, yerr=vf_sem, marker="o",
            markersize=2.5, linewidth=1.0, capsize=2,
            ecolor="black", label=FAMILY_LABEL[family],
        )
    ax.set_xlabel("time")
    ax.set_ylabel("valid marker fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_valid_fraction_time_linear.pdf")
    plt.close(fig)


def save_csvs(
    out_dir: Path,
    cloud_info: Dict[str, np.ndarray],
    slope_rows: List[Dict[str, object]],
    selection_mode: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    selection_csv = out_dir / "cloud_selection_ensemble.csv"
    with open(selection_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cloud_id", "selection_mode",
                "seed_x", "seed_y", "seed_z",
                "initial_center_x", "initial_center_y", "initial_center_z",
                "rms_pair", "mean_radius", "max_radius", "mean_dz",
                "zref", "alpha", "selected_k",
                "bhat0_x", "bhat0_y", "bhat0_z",
            ],
        )
        writer.writeheader()
        n_clouds = cloud_info["points"].shape[0]
        for c in range(n_clouds):
            writer.writerow({
                "cloud_id": c,
                "selection_mode": selection_mode,
                "seed_x": cloud_info["seed_centers"][c, 0],
                "seed_y": cloud_info["seed_centers"][c, 1],
                "seed_z": cloud_info["seed_centers"][c, 2],
                "initial_center_x": cloud_info["initial_centers"][c, 0],
                "initial_center_y": cloud_info["initial_centers"][c, 1],
                "initial_center_z": cloud_info["initial_centers"][c, 2],
                "rms_pair": cloud_info["rms_pair"][c],
                "mean_radius": cloud_info["mean_radius"][c],
                "max_radius": cloud_info["max_radius"][c],
                "mean_dz": cloud_info["mean_dz"][c],
                "zref": cloud_info["zref"][c],
                "alpha": cloud_info["alpha"][c],
                "selected_k": cloud_info["selected_k"][c],
                "bhat0_x": cloud_info["bhat0"][c, 0],
                "bhat0_y": cloud_info["bhat0"][c, 1],
                "bhat0_z": cloud_info["bhat0"][c, 2],
            })

    slopes_csv = out_dir / "cloud_ensemble_slopes.csv"
    with open(slopes_csv, "w", newline="") as f:
        fieldnames = [
            "cloud_id", "selection_mode", "family",
            "trusted_points",
            "final_valid_fraction",
            "initial_lperp", "final_lperp",
            "initial_lparallel", "final_lparallel",
            "final_sA", "final_srel",
            "slope_delta_lperp2_time", "r2_delta_lperp2_time",
            "slope_sA_delta_lperp", "r2_sA_delta_lperp",
            "slope_srel_delta_lperp", "r2_srel_delta_lperp",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in slope_rows:
            out = dict(row)
            out["selection_mode"] = selection_mode
            writer.writerow(out)

    ensemble_csv = out_dir / "cloud_ensemble_summary.csv"
    with open(ensemble_csv, "w", newline="") as f:
        fieldnames = ["selection_mode", "family", "quantity", "mean", "sem", "n"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for family in FAMILIES:
            rows = [r for r in slope_rows if r["family"] == family]
            for quantity in [
                "slope_delta_lperp2_time",
                "slope_sA_delta_lperp",
                "slope_srel_delta_lperp",
                "final_valid_fraction",
                "final_lperp",
                "final_lparallel",
                "final_sA",
                "final_srel",
            ]:
                vals = np.array([float(r[quantity]) for r in rows], dtype=np.float64)
                vals = vals[np.isfinite(vals)]

                if vals.size == 0:
                    mean = float("nan")
                    sem = float("nan")
                    n = 0
                elif vals.size == 1:
                    mean = float(vals[0])
                    sem = float("nan")
                    n = 1
                else:
                    mean = float(np.mean(vals))
                    sem = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
                    n = int(vals.size)

                writer.writerow({
                    "selection_mode": selection_mode,
                    "family": family,
                    "quantity": quantity,
                    "mean": mean,
                    "sem": sem,
                    "n": n,
                })


def main() -> None:
    args = parse_args()
    run_id = make_run_id(args)

    out_dir = OUTPUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / f"{run_id}.log"
    npz_path = out_dir / "cloud_ensemble_evolution.npz"

    time_indices = list_time_indices()
    time = np.array([(t - time_indices[0]) * JHTDB_DT_PER_INDEX for t in time_indices], dtype=np.float64)
    n_times = len(time_indices)

    header_lines = []
    header_lines.append("MHD_Pathlines ensemble cloud check")
    header_lines.append("=" * 80)
    header_lines.append(f"RUN_ID: {run_id}")
    header_lines.append(f"SELECTION_MODE: {args.selection_mode}")
    header_lines.append(f"DATA_ROOT: {DATA_ROOT}")
    header_lines.append(f"N_CLOUDS: {args.n_clouds}")
    header_lines.append(f"N_MARKERS_PER_CLOUD: {args.n_markers}")
    header_lines.append(f"SEED: {args.seed}")
    header_lines.append(f"N_TIMES: {n_times}")
    header_lines.append(f"FIRST/LAST TIME INDEX: {time_indices[0]} ... {time_indices[-1]}")
    header_lines.append(f"FIRST/LAST PHYSICAL TIME: {time[0]:.6g} ... {time[-1]:.6g}")
    header_lines.append(f"TARGET_RMS_PAIR: {TARGET_RMS_PAIR}")
    header_lines.append(f"TRUST_LPERP_MAX: {TRUST_LPERP_MAX}")
    header_lines.append(f"TRUST_VALID_MIN: {TRUST_VALID_MIN}")
    print("\n".join(header_lines))

    cloud_info = select_clouds(args.n_clouds, args.n_markers, args.seed, args.selection_mode)

    n_total = args.n_clouds * args.n_markers

    positions = {
        family: np.full((n_times, n_total, 3), np.nan, dtype=np.float64)
        for family in FAMILIES
    }
    valid = {
        family: np.zeros((n_times, n_total), dtype=bool)
        for family in FAMILIES
    }

    initial_flat = cloud_info["points"].reshape(n_total, 3)

    current_pos = {}
    current_valid = {}
    for family in FAMILIES:
        current_pos[family] = initial_flat.copy()
        current_valid[family] = np.ones(n_total, dtype=bool)
        positions[family][0] = current_pos[family]
        valid[family][0] = current_valid[family]

    results = {}
    for family in FAMILIES:
        results[family] = {
            "center": np.full((n_times, args.n_clouds, 3), np.nan, dtype=np.float64),
            "lperp": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "lparallel": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "ltotal": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "valid_fraction": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "valid_pair_count": np.zeros((n_times, args.n_clouds), dtype=np.int64),
            "sA": np.zeros((n_times, args.n_clouds), dtype=np.float64),
            "s_rel_parallel_local": np.zeros((n_times, args.n_clouds), dtype=np.float64),
            "delta_lperp2": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "delta_lperp": np.full((n_times, args.n_clouds), np.nan, dtype=np.float64),
            "trusted": np.zeros((n_times, args.n_clouds), dtype=bool),
        }

    for family in FAMILIES:
        m = compute_metrics_all_clouds(
            current_pos[family],
            current_valid[family],
            cloud_info["bhat0"],
            args.n_clouds,
            args.n_markers,
        )
        for key in ["center", "lperp", "lparallel", "ltotal", "valid_fraction", "valid_pair_count"]:
            results[family][key][0] = m[key]

    for n in range(n_times - 1):
        tidx0 = time_indices[n]
        tidx1 = time_indices[n + 1]
        dt = float(time[n + 1] - time[n])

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

            m = compute_metrics_all_clouds(
                current_pos[family],
                current_valid[family],
                cloud_info["bhat0"],
                args.n_clouds,
                args.n_markers,
            )
            for key in ["center", "lperp", "lparallel", "ltotal", "valid_fraction", "valid_pair_count"]:
                results[family][key][n + 1] = m[key]

            for c in range(args.n_clouds):
                c_prev = results[family]["center"][n, c]
                c_now = results[family]["center"][n + 1, c]

                if not (np.all(np.isfinite(c_prev)) and np.all(np.isfinite(c_now))):
                    results[family]["sA"][n + 1, c] = results[family]["sA"][n, c]
                    results[family]["s_rel_parallel_local"][n + 1, c] = results[family]["s_rel_parallel_local"][n, c]
                    continue

                bL0 = local_mean_vector(b0, c_prev, B_LOCAL_HALF_WIDTH)
                bL1 = local_mean_vector(b1, c_now, B_LOCAL_HALF_WIDTH)
                uL0 = local_mean_vector(u0, c_prev, B_LOCAL_HALF_WIDTH)

                bnorm0 = float(np.linalg.norm(bL0))
                bnorm1 = float(np.linalg.norm(bL1))

                if np.isfinite(bnorm0) and np.isfinite(bnorm1):
                    results[family]["sA"][n + 1, c] = (
                        results[family]["sA"][n, c] + 0.5 * (bnorm0 + bnorm1) * dt / DX_PHYS
                    )
                else:
                    results[family]["sA"][n + 1, c] = results[family]["sA"][n, c]

                if np.isfinite(bnorm0) and bnorm0 > 1e-14:
                    bhat_local = bL0 / bnorm0
                else:
                    bhat_local = cloud_info["bhat0"][c]

                dc = c_now - c_prev
                dc_rel = dc - uL0 * dt / DX_PHYS

                results[family]["s_rel_parallel_local"][n + 1, c] = (
                    results[family]["s_rel_parallel_local"][n, c]
                    + abs(float(np.dot(dc_rel, bhat_local)))
                )

        if (n + 1) % args.print_every == 0 or (n + 1) == n_times - 1:
            msg_parts = [f"interval {n+1:03d}/{n_times-1}, t={time[n+1]:.3f}"]
            for family in FAMILIES:
                lp_mean = np.nanmean(results[family]["lperp"][n + 1])
                vf_mean = np.nanmean(results[family]["valid_fraction"][n + 1])
                msg_parts.append(f"{family}: mean_lperp={lp_mean:.3f}, mean_valid={vf_mean:.3f}")
            print(" | ".join(msg_parts))

        del u0, b0, u1, b1

    slope_rows: List[Dict[str, object]] = []

    for family in FAMILIES:
        lperp = results[family]["lperp"]
        delta_lperp2 = lperp ** 2 - lperp[0:1, :] ** 2
        delta_lperp2 = np.where(delta_lperp2 > 0.0, delta_lperp2, np.nan)
        delta_lperp = np.sqrt(delta_lperp2)

        trusted = (
            np.isfinite(delta_lperp)
            & (delta_lperp > 0.0)
            & np.isfinite(lperp)
            & (lperp <= TRUST_LPERP_MAX)
            & (results[family]["valid_fraction"] >= TRUST_VALID_MIN)
        )

        results[family]["delta_lperp2"] = delta_lperp2
        results[family]["delta_lperp"] = delta_lperp
        results[family]["trusted"] = trusted

        for c in range(args.n_clouds):
            fit_d = loglog_fit(time[1:], delta_lperp2[1:, c], trusted[1:, c])
            fit_sA = loglog_fit(delta_lperp[1:, c], results[family]["sA"][1:, c], trusted[1:, c])
            fit_sr = loglog_fit(delta_lperp[1:, c], results[family]["s_rel_parallel_local"][1:, c], trusted[1:, c])

            slope_rows.append({
                "cloud_id": c,
                "family": family,
                "trusted_points": int(np.sum(trusted[:, c])),
                "final_valid_fraction": float(results[family]["valid_fraction"][-1, c]),
                "initial_lperp": float(results[family]["lperp"][0, c]),
                "final_lperp": float(results[family]["lperp"][-1, c]),
                "initial_lparallel": float(results[family]["lparallel"][0, c]),
                "final_lparallel": float(results[family]["lparallel"][-1, c]),
                "final_sA": float(results[family]["sA"][-1, c]),
                "final_srel": float(results[family]["s_rel_parallel_local"][-1, c]),
                "slope_delta_lperp2_time": fit_d["slope"],
                "r2_delta_lperp2_time": fit_d["r2"],
                "slope_sA_delta_lperp": fit_sA["slope"],
                "r2_sA_delta_lperp": fit_sA["r2"],
                "slope_srel_delta_lperp": fit_sr["slope"],
                "r2_srel_delta_lperp": fit_sr["r2"],
            })

    plot_ensemble(time, results, run_id)
    save_csvs(out_dir, cloud_info, slope_rows, args.selection_mode)

    np.savez_compressed(
        npz_path,
        time=time,
        time_indices=np.array(time_indices, dtype=np.int64),
        initial_points=cloud_info["points"],
        seed_centers=cloud_info["seed_centers"],
        initial_centers=cloud_info["initial_centers"],
        bhat0=cloud_info["bhat0"],
        zplus_positions=positions["zplus_cloud"],
        zminus_positions=positions["zminus_cloud"],
        zplus_valid=valid["zplus_cloud"],
        zminus_valid=valid["zminus_cloud"],
        zplus_lperp=results["zplus_cloud"]["lperp"],
        zminus_lperp=results["zminus_cloud"]["lperp"],
        zplus_lparallel=results["zplus_cloud"]["lparallel"],
        zminus_lparallel=results["zminus_cloud"]["lparallel"],
        zplus_delta_lperp2=results["zplus_cloud"]["delta_lperp2"],
        zminus_delta_lperp2=results["zminus_cloud"]["delta_lperp2"],
        zplus_sA=results["zplus_cloud"]["sA"],
        zminus_sA=results["zminus_cloud"]["sA"],
        zplus_srel=results["zplus_cloud"]["s_rel_parallel_local"],
        zminus_srel=results["zminus_cloud"]["s_rel_parallel_local"],
        metadata=json.dumps({
            "run_id": run_id,
            "selection_mode": args.selection_mode,
            "n_clouds": args.n_clouds,
            "n_markers": args.n_markers,
            "seed": args.seed,
            "data_root": str(DATA_ROOT),
            "dx_phys": DX_PHYS,
            "jhtdb_dt_per_index": JHTDB_DT_PER_INDEX,
            "n_substeps_per_snapshot": N_SUBSTEPS_PER_SNAPSHOT,
            "candidate_half_width": CAND_HALF_WIDTH,
            "target_rms_pair": TARGET_RMS_PAIR,
            "lambda_factor": LAMBDA_FACTOR,
            "l_ref": L_REF,
            "state_mode": STATE_MODE,
            "trust_lperp_max": TRUST_LPERP_MAX,
            "trust_valid_min": TRUST_VALID_MIN,
        }),
    )

    summary_lines = []
    summary_lines.extend(header_lines)
    summary_lines.append("")
    summary_lines.append("Finished ensemble cloud check.")
    summary_lines.append(f"Wrote NPZ: {npz_path}")
    summary_lines.append(f"Wrote CSVs to: {out_dir}")
    summary_lines.append(f"Wrote plots to: {PLOT_DIR}")
    summary_lines.append("")
    for family in FAMILIES:
        rows = [r for r in slope_rows if r["family"] == family]
        for q in ["slope_delta_lperp2_time", "slope_sA_delta_lperp", "slope_srel_delta_lperp"]:
            vals = np.array([float(r[q]) for r in rows], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size > 1:
                summary_lines.append(
                    f"{family} {q}: mean={np.mean(vals):.6g}, "
                    f"SEM={np.std(vals, ddof=1)/np.sqrt(vals.size):.6g}, n={vals.size}"
                )
            elif vals.size == 1:
                summary_lines.append(f"{family} {q}: mean={vals[0]:.6g}, SEM=nan, n=1")
            else:
                summary_lines.append(f"{family} {q}: no finite fits")
        summary_lines.append("")

    log_text = "\n".join(summary_lines)
    log_path.write_text(log_text)
    print("")
    print(log_text)
    print(f"Wrote log: {log_path}")


if __name__ == "__main__":
    main()