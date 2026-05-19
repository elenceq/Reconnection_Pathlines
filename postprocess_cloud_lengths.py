#!/usr/bin/env python3
"""
postprocess_cloud_lengths.py

MHD_Pathlines project.

Purpose
-------
Post-process the already-computed central cloud trajectories from

    outputs/cloud_evolution_smoketest/central_cloud_evolution.npz

without rerunning path-line integration.

This script addresses the first-pass caveat: the instantaneous internal
"parallel cloud size" can be fragile because a large distorted cloud is being
projected on a rotating local B direction.

Cleaner diagnostic:
    1. Use the initial local B direction only as a fixed direction vector.
    2. Recompute the transverse cloud spread relative to that fixed direction.
    3. Compare that transverse spread with:
        a) local Alfven travel distance s_A(t),
        b) plasma-frame parallel center displacement s_rel_parallel(t).

Outputs
-------
outputs/cloud_evolution_smoketest/cloud_lengths_reprocessed.csv
logs/postprocess_cloud_lengths.log

plots/cloud_fixed_lperp_time_linear.pdf
plots/cloud_fixed_delta_lperp2_time_loglog.pdf
plots/cloud_sA_vs_fixed_delta_lperp_loglog.pdf
plots/cloud_srel_vs_fixed_delta_lperp_loglog.pdf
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

EVOLUTION_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cloud_evolution_smoketest"
    / "central_cloud_evolution.npz"
)

OUT_DIR = PROJECT_ROOT / "outputs" / "cloud_evolution_smoketest"
PLOT_DIR = PROJECT_ROOT / "plots"
LOG_DIR = PROJECT_ROOT / "logs"

SUMMARY_CSV = OUT_DIR / "cloud_lengths_reprocessed.csv"
LOG_FILE = LOG_DIR / "postprocess_cloud_lengths.log"

N_GRID_FULL = 1024
L_BOX_PHYS = 2.0 * math.pi
DX_PHYS = L_BOX_PHYS / N_GRID_FULL

CUBE_SIZE = 448
B_LOCAL_HALF_WIDTH = 16

# We keep all points in the plots, but compute "trusted" guide fits only while
# the cloud is still a moderately local object.
TRUST_LPERP_MAX = 80.0
TRUST_VALID_MIN = 0.90

FAMILIES = ["zplus_cloud", "zminus_cloud"]

FAMILY_LABEL = {
    "zplus_cloud": "z+ cloud",
    "zminus_cloud": "z- cloud",
}


def u_file(tidx: int) -> Path:
    return U_DIR / f"u_t{int(tidx):04d}.npy"


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{int(tidx):04d}.npy"


def local_mean_vector(arr: np.ndarray, center: np.ndarray, half_width: int) -> np.ndarray:
    """Mean vector in a small cube around a local-grid coordinate."""
    if not np.all(np.isfinite(center)):
        return np.full(3, np.nan, dtype=np.float64)

    c = np.rint(center).astype(np.int64)
    lo = np.maximum(c - half_width, 0)
    hi = np.minimum(c + half_width + 1, CUBE_SIZE)

    if np.any(hi <= lo):
        return np.full(3, np.nan, dtype=np.float64)

    block = np.asarray(
        arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :],
        dtype=np.float64,
    )
    return np.mean(block.reshape(-1, 3), axis=0)


def compute_center(pos: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if np.sum(valid) == 0:
        return np.full(3, np.nan, dtype=np.float64)
    return np.mean(pos[valid], axis=0)


def pair_cloud_sizes_fixed_direction(
    pos: np.ndarray,
    valid: np.ndarray,
    bhat0: np.ndarray,
) -> Tuple[float, float, float, int]:
    """
    Pairwise cloud size using fixed initial direction bhat0.

    Returns:
        lperp_fixed, lparallel_fixed, ltotal, n_pairs
    """
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return float("nan"), float("nan"), float("nan"), 0

    p = pos[valid]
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


def loglog_fit(x: np.ndarray, y: np.ndarray, mask_extra: np.ndarray | None = None) -> Dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if mask_extra is not None:
        mask = mask & mask_extra

    if int(np.sum(mask)) < 3:
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "r2": float("nan"),
            "n": int(np.sum(mask)),
        }

    lx = np.log(x[mask])
    ly = np.log(y[mask])

    coeff = np.polyfit(lx, ly, 1)
    pred = coeff[0] * lx + coeff[1]

    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    return {
        "slope": float(coeff[0]),
        "intercept": float(coeff[1]),
        "r2": r2,
        "n": int(np.sum(mask)),
    }


def add_fixed_power_guide(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    exponent: float,
    label: str,
    mask_extra: np.ndarray | None = None,
) -> None:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if mask_extra is not None:
        mask = mask & mask_extra

    if int(np.sum(mask)) < 3:
        return

    xx = x[mask]
    yy = y[mask]

    log_amp = np.mean(np.log(yy) - exponent * np.log(xx))
    amp = float(np.exp(log_amp))

    xg = np.array([np.min(xx), np.max(xx)])
    yg = amp * xg ** exponent

    ax.plot(xg, yg, linestyle="--", label=label)


def load_evolution() -> Dict[str, np.ndarray]:
    if not EVOLUTION_FILE.exists():
        raise FileNotFoundError(f"Missing evolution file: {EVOLUTION_FILE}")

    data = np.load(EVOLUTION_FILE, allow_pickle=False)

    out: Dict[str, np.ndarray] = {
        "time": np.asarray(data["time"], dtype=np.float64),
        "time_indices": np.asarray(data["time_indices"], dtype=np.int64),
        "zplus_positions": np.asarray(data["zplus_positions"], dtype=np.float64),
        "zminus_positions": np.asarray(data["zminus_positions"], dtype=np.float64),
        "zplus_valid": np.asarray(data["zplus_valid"], dtype=bool),
        "zminus_valid": np.asarray(data["zminus_valid"], dtype=bool),
        "zplus_s_alfven_local": np.asarray(data["zplus_s_alfven_local"], dtype=np.float64),
        "zminus_s_alfven_local": np.asarray(data["zminus_s_alfven_local"], dtype=np.float64),
    }

    return out


def get_positions_and_valid(data: Dict[str, np.ndarray], family: str) -> Tuple[np.ndarray, np.ndarray]:
    if family == "zplus_cloud":
        return data["zplus_positions"], data["zplus_valid"]
    if family == "zminus_cloud":
        return data["zminus_positions"], data["zminus_valid"]
    raise ValueError(f"Unknown family: {family}")


def get_saved_sA(data: Dict[str, np.ndarray], family: str) -> np.ndarray:
    if family == "zplus_cloud":
        return data["zplus_s_alfven_local"]
    if family == "zminus_cloud":
        return data["zminus_s_alfven_local"]
    raise ValueError(f"Unknown family: {family}")


def reprocess_family(
    data: Dict[str, np.ndarray],
    family: str,
    bhat0: np.ndarray,
) -> Dict[str, np.ndarray | Dict[str, float]]:
    time = data["time"]
    time_indices = data["time_indices"]
    pos, valid = get_positions_and_valid(data, family)

    n_times = len(time)

    center = np.full((n_times, 3), np.nan, dtype=np.float64)
    lperp_fixed = np.full(n_times, np.nan, dtype=np.float64)
    lparallel_fixed = np.full(n_times, np.nan, dtype=np.float64)
    ltotal = np.full(n_times, np.nan, dtype=np.float64)
    valid_fraction = np.full(n_times, np.nan, dtype=np.float64)
    valid_pair_count = np.zeros(n_times, dtype=np.int64)

    # First pass: centers and fixed-direction pair sizes.
    for k in range(n_times):
        center[k] = compute_center(pos[k], valid[k])
        valid_fraction[k] = float(np.mean(valid[k]))

        lp, lpa, lt, npair = pair_cloud_sizes_fixed_direction(pos[k], valid[k], bhat0)
        lperp_fixed[k] = lp
        lparallel_fixed[k] = lpa
        ltotal[k] = lt
        valid_pair_count[k] = npair

    # Second pass: plasma-frame center displacement.
    s_rel_parallel_local = np.zeros(n_times, dtype=np.float64)
    s_rel_parallel_fixed = np.zeros(n_times, dtype=np.float64)
    s_center_parallel_fixed = np.zeros(n_times, dtype=np.float64)

    for k in range(n_times - 1):
        if not (np.all(np.isfinite(center[k])) and np.all(np.isfinite(center[k + 1]))):
            s_rel_parallel_local[k + 1] = s_rel_parallel_local[k]
            s_rel_parallel_fixed[k + 1] = s_rel_parallel_fixed[k]
            s_center_parallel_fixed[k + 1] = s_center_parallel_fixed[k]
            continue

        dt = float(time[k + 1] - time[k])
        dc = center[k + 1] - center[k]

        u_arr = np.load(u_file(int(time_indices[k])), mmap_mode="r")
        b_arr = np.load(b_file(int(time_indices[k])), mmap_mode="r")

        uL = local_mean_vector(u_arr, center[k], B_LOCAL_HALF_WIDTH)
        bL = local_mean_vector(b_arr, center[k], B_LOCAL_HALF_WIDTH)
        bnorm = float(np.linalg.norm(bL))

        if np.isfinite(bnorm) and bnorm > 1e-14:
            bhat_local = bL / bnorm
        else:
            bhat_local = bhat0

        # Convert plasma velocity to grid-coordinate displacement over dt.
        u_disp_grid = uL * dt / DX_PHYS
        dc_rel = dc - u_disp_grid

        s_center_parallel_fixed[k + 1] = (
            s_center_parallel_fixed[k] + abs(float(np.dot(dc, bhat0)))
        )
        s_rel_parallel_fixed[k + 1] = (
            s_rel_parallel_fixed[k] + abs(float(np.dot(dc_rel, bhat0)))
        )
        s_rel_parallel_local[k + 1] = (
            s_rel_parallel_local[k] + abs(float(np.dot(dc_rel, bhat_local)))
        )

    sA = get_saved_sA(data, family)

    delta_lperp2 = lperp_fixed ** 2 - lperp_fixed[0] ** 2
    delta_lperp2 = np.where(delta_lperp2 > 0.0, delta_lperp2, np.nan)
    delta_lperp = np.sqrt(delta_lperp2)

    trusted = (
        np.isfinite(lperp_fixed)
        & (lperp_fixed <= TRUST_LPERP_MAX)
        & (valid_fraction >= TRUST_VALID_MIN)
        & np.isfinite(delta_lperp)
        & (delta_lperp > 0.0)
    )

    fit_delta_vs_time_all = loglog_fit(time[1:], delta_lperp2[1:])
    fit_delta_vs_time_trusted = loglog_fit(time[1:], delta_lperp2[1:], trusted[1:])

    fit_sA_vs_delta_all = loglog_fit(delta_lperp[1:], sA[1:])
    fit_sA_vs_delta_trusted = loglog_fit(delta_lperp[1:], sA[1:], trusted[1:])

    fit_srel_vs_delta_all = loglog_fit(delta_lperp[1:], s_rel_parallel_local[1:])
    fit_srel_vs_delta_trusted = loglog_fit(
        delta_lperp[1:],
        s_rel_parallel_local[1:],
        trusted[1:],
    )

    return {
        "time": time,
        "center": center,
        "lperp_fixed": lperp_fixed,
        "lparallel_fixed": lparallel_fixed,
        "ltotal": ltotal,
        "valid_fraction": valid_fraction,
        "valid_pair_count": valid_pair_count,
        "sA": sA,
        "s_rel_parallel_local": s_rel_parallel_local,
        "s_rel_parallel_fixed": s_rel_parallel_fixed,
        "s_center_parallel_fixed": s_center_parallel_fixed,
        "delta_lperp2": delta_lperp2,
        "delta_lperp": delta_lperp,
        "trusted": trusted,
        "fit_delta_vs_time_all": fit_delta_vs_time_all,
        "fit_delta_vs_time_trusted": fit_delta_vs_time_trusted,
        "fit_sA_vs_delta_all": fit_sA_vs_delta_all,
        "fit_sA_vs_delta_trusted": fit_sA_vs_delta_trusted,
        "fit_srel_vs_delta_all": fit_srel_vs_delta_all,
        "fit_srel_vs_delta_trusted": fit_srel_vs_delta_trusted,
    }


def save_plots(results: Dict[str, Dict[str, np.ndarray | Dict[str, float]]]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Linear axes: fixed-direction cloud sizes vs time.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family, r in results.items():
        time = r["time"]
        ax.plot(time, r["lperp_fixed"], marker="o", markersize=3, label=f"{FAMILY_LABEL[family]} fixed l_perp")
        ax.plot(time, r["lparallel_fixed"], marker="s", markersize=3, linestyle="--", label=f"{FAMILY_LABEL[family]} fixed l_parallel")
    ax.set_xlabel("time")
    ax.set_ylabel("cloud size [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_fixed_lperp_time_linear.pdf")
    plt.close(fig)

    # 2. Log-log axes: delta fixed l_perp^2 vs time.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family, r in results.items():
        time = r["time"]
        y = r["delta_lperp2"]
        trusted = r["trusted"]
        ax.loglog(time[1:], y[1:], marker="o", markersize=3, label=FAMILY_LABEL[family])
        add_fixed_power_guide(
            ax,
            time[1:],
            y[1:],
            3.0,
            f"{FAMILY_LABEL[family]} t^3 guide",
            trusted[1:],
        )
    ax.set_xlabel("time")
    ax.set_ylabel("delta fixed l_perp^2 [grid^2]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_fixed_delta_lperp2_time_loglog.pdf")
    plt.close(fig)

    # 3. Log-log axes: local Alfven travel distance vs fixed transverse spread.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family, r in results.items():
        x = r["delta_lperp"]
        y = r["sA"]
        trusted = r["trusted"]
        ax.loglog(x[1:], y[1:], marker="o", markersize=3, label=FAMILY_LABEL[family])
        add_fixed_power_guide(
            ax,
            x[1:],
            y[1:],
            2.0 / 3.0,
            f"{FAMILY_LABEL[family]} 2/3 guide",
            trusted[1:],
        )
    ax.set_xlabel("delta fixed l_perp [grid]")
    ax.set_ylabel("local Alfven travel distance [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_sA_vs_fixed_delta_lperp_loglog.pdf")
    plt.close(fig)

    # 4. Log-log axes: plasma-frame parallel center displacement vs fixed transverse spread.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family, r in results.items():
        x = r["delta_lperp"]
        y = r["s_rel_parallel_local"]
        trusted = r["trusted"]
        ax.loglog(x[1:], y[1:], marker="o", markersize=3, label=FAMILY_LABEL[family])
        add_fixed_power_guide(
            ax,
            x[1:],
            y[1:],
            2.0 / 3.0,
            f"{FAMILY_LABEL[family]} 2/3 guide",
            trusted[1:],
        )
    ax.set_xlabel("delta fixed l_perp [grid]")
    ax.set_ylabel("plasma-frame parallel center path [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cloud_srel_vs_fixed_delta_lperp_loglog.pdf")
    plt.close(fig)


def save_summary(results: Dict[str, Dict[str, np.ndarray | Dict[str, float]]], bhat0: np.ndarray) -> None:
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "family",
                "initial_lperp_fixed",
                "final_lperp_fixed",
                "initial_lparallel_fixed",
                "final_lparallel_fixed",
                "final_valid_fraction",
                "final_sA",
                "final_s_rel_parallel_local",
                "trusted_points",
                "slope_delta_lperp2_time_all",
                "r2_delta_lperp2_time_all",
                "slope_delta_lperp2_time_trusted",
                "r2_delta_lperp2_time_trusted",
                "slope_sA_delta_lperp_all",
                "r2_sA_delta_lperp_all",
                "slope_sA_delta_lperp_trusted",
                "r2_sA_delta_lperp_trusted",
                "slope_srel_delta_lperp_all",
                "r2_srel_delta_lperp_all",
                "slope_srel_delta_lperp_trusted",
                "r2_srel_delta_lperp_trusted",
                "bhat0_x",
                "bhat0_y",
                "bhat0_z",
            ],
        )
        writer.writeheader()

        for family, r in results.items():
            writer.writerow({
                "family": family,
                "initial_lperp_fixed": r["lperp_fixed"][0],
                "final_lperp_fixed": r["lperp_fixed"][-1],
                "initial_lparallel_fixed": r["lparallel_fixed"][0],
                "final_lparallel_fixed": r["lparallel_fixed"][-1],
                "final_valid_fraction": r["valid_fraction"][-1],
                "final_sA": r["sA"][-1],
                "final_s_rel_parallel_local": r["s_rel_parallel_local"][-1],
                "trusted_points": int(np.sum(r["trusted"])),
                "slope_delta_lperp2_time_all": r["fit_delta_vs_time_all"]["slope"],
                "r2_delta_lperp2_time_all": r["fit_delta_vs_time_all"]["r2"],
                "slope_delta_lperp2_time_trusted": r["fit_delta_vs_time_trusted"]["slope"],
                "r2_delta_lperp2_time_trusted": r["fit_delta_vs_time_trusted"]["r2"],
                "slope_sA_delta_lperp_all": r["fit_sA_vs_delta_all"]["slope"],
                "r2_sA_delta_lperp_all": r["fit_sA_vs_delta_all"]["r2"],
                "slope_sA_delta_lperp_trusted": r["fit_sA_vs_delta_trusted"]["slope"],
                "r2_sA_delta_lperp_trusted": r["fit_sA_vs_delta_trusted"]["r2"],
                "slope_srel_delta_lperp_all": r["fit_srel_vs_delta_all"]["slope"],
                "r2_srel_delta_lperp_all": r["fit_srel_vs_delta_all"]["r2"],
                "slope_srel_delta_lperp_trusted": r["fit_srel_vs_delta_trusted"]["slope"],
                "r2_srel_delta_lperp_trusted": r["fit_srel_vs_delta_trusted"]["r2"],
                "bhat0_x": bhat0[0],
                "bhat0_y": bhat0[1],
                "bhat0_z": bhat0[2],
            })


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    data = load_evolution()
    time_indices = data["time_indices"]

    # Use the initial cloud center and initial local B direction as fixed reference.
    zplus_pos, zplus_valid = get_positions_and_valid(data, "zplus_cloud")
    center0 = compute_center(zplus_pos[0], zplus_valid[0])

    b0_arr = np.load(b_file(int(time_indices[0])), mmap_mode="r")
    b0_vec = local_mean_vector(b0_arr, center0, B_LOCAL_HALF_WIDTH)
    b0_norm = float(np.linalg.norm(b0_vec))
    if not np.isfinite(b0_norm) or b0_norm <= 1e-14:
        raise RuntimeError("Initial local B direction is invalid.")

    bhat0 = b0_vec / b0_norm

    results = {}
    for family in FAMILIES:
        results[family] = reprocess_family(data, family, bhat0)

    save_plots(results)
    save_summary(results, bhat0)

    lines = []
    lines.append("MHD_Pathlines cloud-length post-processing")
    lines.append("=" * 80)
    lines.append(f"EVOLUTION_FILE: {EVOLUTION_FILE}")
    lines.append(f"DATA_ROOT: {DATA_ROOT}")
    lines.append(f"B_LOCAL_HALF_WIDTH: {B_LOCAL_HALF_WIDTH}")
    lines.append(f"TRUST_LPERP_MAX: {TRUST_LPERP_MAX}")
    lines.append(f"TRUST_VALID_MIN: {TRUST_VALID_MIN}")
    lines.append(f"initial_center: {center0.tolist()}")
    lines.append(f"initial_bvec: {b0_vec.tolist()}")
    lines.append(f"initial_bhat: {bhat0.tolist()}")
    lines.append("")
    for family, r in results.items():
        lines.append(f"{family}:")
        lines.append(f"  initial fixed lperp: {r['lperp_fixed'][0]:.6g}")
        lines.append(f"  final fixed lperp:   {r['lperp_fixed'][-1]:.6g}")
        lines.append(f"  initial fixed lpar:  {r['lparallel_fixed'][0]:.6g}")
        lines.append(f"  final fixed lpar:    {r['lparallel_fixed'][-1]:.6g}")
        lines.append(f"  final valid fraction: {r['valid_fraction'][-1]:.6g}")
        lines.append(f"  final sA: {r['sA'][-1]:.6g}")
        lines.append(f"  final s_rel_parallel_local: {r['s_rel_parallel_local'][-1]:.6g}")
        lines.append(f"  trusted points: {int(np.sum(r['trusted']))}")
        lines.append(f"  trusted slope delta lperp^2 vs time: {r['fit_delta_vs_time_trusted']['slope']:.6g}")
        lines.append(f"  trusted R2 delta lperp^2 vs time:    {r['fit_delta_vs_time_trusted']['r2']:.6g}")
        lines.append(f"  trusted slope sA vs delta lperp: {r['fit_sA_vs_delta_trusted']['slope']:.6g}")
        lines.append(f"  trusted R2 sA vs delta lperp:    {r['fit_sA_vs_delta_trusted']['r2']:.6g}")
        lines.append(f"  trusted slope srel vs delta lperp: {r['fit_srel_vs_delta_trusted']['slope']:.6g}")
        lines.append(f"  trusted R2 srel vs delta lperp:    {r['fit_srel_vs_delta_trusted']['r2']:.6g}")
        lines.append("")

    lines.append(f"Wrote CSV: {SUMMARY_CSV}")
    lines.append(f"Wrote plots to: {PLOT_DIR}")
    lines.append("")

    text = "\n".join(lines)
    LOG_FILE.write_text(text)
    print(text)


if __name__ == "__main__":
    main()