#!/usr/bin/env python3
"""
Clean replot-only script for the MHD_Pathlines pathline eddy-meaning figure.

This script does not recompute correlations. It reads existing CSV files:

outputs/pathline_eddy_meaning/<run_tag>_<family>_S2.csv
outputs/pathline_eddy_meaning/<run_tag>_<family>_matched_lengths.csv

and combines them with one representative disturbance-cloud history from:

outputs/cloud_ensemble_checks/spatial_r20_c32_m128/cloud_ensemble_evolution.npz

Figure fixes:
- no panel-letter labels;
- strong non-yellow colors for the 3D cloud;
- larger 3D panel;
- 3D vertical label r_perp,2 moved to the left of the 3D panel;
- middle-panel ylabel shortened to S_2^+(r) or S_2^-(r);
- no numerical recomputation.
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


SCRIPT_VERSION = "REplot_only_clean_layout_2026_05_16_v2"

PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
RUN_ID = "spatial_r20_c32_m128"

ENSEMBLE_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cloud_ensemble_checks"
    / RUN_ID
    / "cloud_ensemble_evolution.npz"
)

OUT_DIR = PROJECT_ROOT / "outputs" / "pathline_eddy_meaning"
PLOT_DIR = PROJECT_ROOT / "plots"

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)
B_DIR = DATA_ROOT / "raw_b_cubes"

CUBE_SIZE = 448
DX_PHYS = 2.0 * math.pi / 1024.0
B_LOCAL_HALF_WIDTH = 16

# Strong colors only: no yellow, no light-green sequence.
CLOUD_COLORS = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#17becf",  # cyan
    "#8c564b",  # brown
    "#e377c2",  # magenta/pink
    "#4d4d4d",  # dark gray
    "#003f5c",  # dark blue
    "#7a0177",  # dark magenta
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["zplus", "zminus"], default="zplus")
    parser.add_argument("--run-tag", type=str, default="patheddy_zplus_all_tstride4_n30000")
    parser.add_argument("--viz-cloud-id", type=str, default="auto")
    parser.add_argument("--viz-time-stride", type=int, default=8)
    return parser.parse_args()


def family_symbol(family: str) -> str:
    if family == "zplus":
        return "+"
    if family == "zminus":
        return "-"
    raise ValueError(f"Unknown family: {family}")


def b_file(tidx: int) -> Path:
    return B_DIR / f"b_t{int(tidx):04d}.npy"


def load_csv_rows(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")

    rows: List[Dict[str, float]] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: Dict[str, float] = {}
            for key, value in raw.items():
                try:
                    row[key] = float(value)
                except Exception:
                    row[key] = float("nan")
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No rows in CSV: {path}")

    return rows


def local_mean_vector(arr: np.ndarray, center: np.ndarray, half_width: int) -> np.ndarray:
    if not np.all(np.isfinite(center)):
        return np.full(3, np.nan)

    c = np.rint(center).astype(int)
    lo = np.maximum(c - half_width, 0)
    hi = np.minimum(c + half_width + 1, CUBE_SIZE)

    if np.any(hi <= lo):
        return np.full(3, np.nan)

    block = np.asarray(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=float)
    return np.mean(block.reshape(-1, 3), axis=0)


def make_basis_from_bhat(bhat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    norm = float(np.linalg.norm(bhat))
    if not np.isfinite(norm) or norm <= 1e-14:
        raise ValueError("Bad local magnetic direction.")

    e3 = bhat / norm

    trial = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(trial, e3))) > 0.85:
        trial = np.array([1.0, 0.0, 0.0])

    e1 = np.cross(e3, trial)
    e1 = e1 / np.linalg.norm(e1)

    e2 = np.cross(e3, e1)
    e2 = e2 / np.linalg.norm(e2)

    return e1, e2, e3


def choose_viz_cloud_id(data: np.lib.npyio.NpzFile, family: str, cloud_id_arg: str) -> int:
    if cloud_id_arg != "auto":
        return int(cloud_id_arg)

    initial_points = np.asarray(data["initial_points"], dtype=float)
    n_clouds, n_markers, _ = initial_points.shape

    lperp = np.asarray(data[f"{family}_lperp"], dtype=float)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)

    n_times = lperp.shape[0]
    valid = valid.reshape(n_times, n_clouds, n_markers)

    final_valid_fraction = np.mean(valid[-1], axis=1)
    good = np.isfinite(lperp[-1]) & (final_valid_fraction > 0.95)

    if not np.any(good):
        good = np.isfinite(lperp[-1])

    ids = np.where(good)[0]
    vals = lperp[-1, good]
    median_value = np.nanmedian(vals)

    return int(ids[int(np.argmin(np.abs(vals - median_value)))])


def compute_cloud_history_coordinates(
    data: np.lib.npyio.NpzFile,
    family: str,
    cloud_id: int,
    viz_time_stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    initial_points = np.asarray(data["initial_points"], dtype=float)
    n_clouds, n_markers, _ = initial_points.shape

    positions = np.asarray(data[f"{family}_positions"], dtype=float)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)

    time = np.asarray(data["time"], dtype=float)
    time_indices = np.asarray(data["time_indices"], dtype=int)

    n_times = positions.shape[0]
    positions = positions.reshape(n_times, n_clouds, n_markers, 3)
    valid = valid.reshape(n_times, n_clouds, n_markers)

    viz_slots = np.arange(0, n_times, max(int(viz_time_stride), 1), dtype=int)
    if (n_times - 1) not in viz_slots:
        viz_slots = np.append(viz_slots, n_times - 1)

    centers = np.full((viz_slots.size, 3), np.nan, dtype=float)
    bmag = np.full(viz_slots.size, np.nan, dtype=float)

    for k, slot in enumerate(viz_slots):
        ids = np.where(valid[slot, cloud_id])[0]
        if ids.size == 0:
            continue

        pts = positions[slot, cloud_id, ids, :]
        centers[k] = np.mean(pts, axis=0)

        tidx = int(time_indices[slot])
        b_arr = np.load(b_file(tidx), mmap_mode="r")
        bL = local_mean_vector(b_arr, centers[k], B_LOCAL_HALF_WIDTH)
        bmag[k] = float(np.linalg.norm(bL))

    good = np.where(np.isfinite(bmag) & np.all(np.isfinite(centers), axis=1))[0]
    if good.size == 0:
        raise RuntimeError("Could not compute local magnetic direction for visualization.")

    first_slot = int(viz_slots[good[0]])
    b0 = np.load(b_file(int(time_indices[first_slot])), mmap_mode="r")
    bL0 = local_mean_vector(b0, centers[good[0]], B_LOCAL_HALF_WIDTH)
    e1, e2, e3 = make_basis_from_bhat(bL0)
    basis = np.column_stack([e1, e2, e3])

    sA = np.zeros(viz_slots.size, dtype=float)
    for k in range(1, viz_slots.size):
        dt = float(time[viz_slots[k]] - time[viz_slots[k - 1]])

        if np.isfinite(bmag[k]) and np.isfinite(bmag[k - 1]):
            speed_grid = 0.5 * (bmag[k] + bmag[k - 1]) / DX_PHYS
        else:
            speed_grid = 0.0

        sA[k] = sA[k - 1] + speed_grid * dt

    return sA, basis, positions[:, cloud_id, :, :], valid[:, cloud_id, :]


def safe_yerr(y: np.ndarray, yerr: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    yerr = np.asarray(yerr, dtype=float)

    out = yerr.copy()
    out[~np.isfinite(out)] = 0.0
    out = np.maximum(out, 0.0)

    positive = np.isfinite(y) & (y > 0.0)
    out[positive] = np.minimum(out[positive], 0.8 * y[positive])
    out[~positive] = 0.0

    return out


def make_figure(
    run_tag: str,
    family: str,
    data: np.lib.npyio.NpzFile,
    s2_rows: List[Dict[str, float]],
    length_rows: List[Dict[str, float]],
    cloud_id: int,
    viz_time_stride: int,
) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    sA, basis, cloud_positions, cloud_valid = compute_cloud_history_coordinates(
        data=data,
        family=family,
        cloud_id=cloud_id,
        viz_time_stride=viz_time_stride,
    )

    plus_minus = family_symbol(family)

    fig = plt.figure(figsize=(13.0, 3.8))
    gs = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[1.35, 1.0, 1.0],
        left=0.075,
        right=0.995,
        bottom=0.18,
        top=0.97,
        wspace=0.35,
    )

    # r_perp,2 belongs to the 3D panel, but placing it as figure text avoids
    # collision with the middle-panel S2 label.
    fig.text(
        0.018,
        0.53,
        r"$r_{\perp,2}$",
        rotation=90,
        va="center",
        ha="center",
        fontsize=10,
    )

    # Left panel: 3D path-history visualization.
    ax0 = fig.add_subplot(gs[0, 0], projection="3d")

    n_times = cloud_positions.shape[0]
    viz_slots = np.arange(0, n_times, max(int(viz_time_stride), 1), dtype=int)
    if (n_times - 1) not in viz_slots:
        viz_slots = np.append(viz_slots, n_times - 1)

    for idx, slot in enumerate(viz_slots):
        ids = np.where(cloud_valid[slot])[0]
        if ids.size == 0:
            continue

        pts = cloud_positions[slot, ids, :]
        center = np.mean(pts, axis=0)
        q = (pts - center[None, :]) @ basis

        x = np.full(q.shape[0], sA[idx])

        ax0.scatter(
            x,
            q[:, 0],
            q[:, 1],
            s=9,
            alpha=0.78,
            color=CLOUD_COLORS[idx % len(CLOUD_COLORS)],
            edgecolors="none",
            depthshade=False,
        )

    ax0.set_xlabel(r"$s_A$", labelpad=3)
    ax0.set_ylabel(r"$r_{\perp,1}$", labelpad=3)
    ax0.set_zlabel("")
    ax0.set_box_aspect((1.35, 1.0, 1.0))
    ax0.view_init(elev=22, azim=-55)
    ax0.grid(True, linewidth=0.35, alpha=0.35)
    ax0.tick_params(axis="both", which="major", labelsize=7, pad=1)

    # Middle panel: S2 curves.
    sep = np.array([row["sep"] for row in s2_rows], dtype=float)
    s2_par = np.array([row["S2_parallel"] for row in s2_rows], dtype=float)
    s2_par_sem = np.array([row["S2_parallel_sem"] for row in s2_rows], dtype=float)
    s2_perp = np.array([row["S2_perp"] for row in s2_rows], dtype=float)
    s2_perp_sem = np.array([row["S2_perp_sem"] for row in s2_rows], dtype=float)

    ax1 = fig.add_subplot(gs[0, 1])

    line_par, = ax1.plot(
        sep,
        s2_par,
        marker="o",
        markersize=2.2,
        linewidth=1.0,
        label=r"parallel",
    )
    ax1.errorbar(
        sep,
        s2_par,
        yerr=safe_yerr(s2_par, s2_par_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.6,
        capsize=1.5,
        capthick=0.6,
        label="_nolegend_",
    )

    line_perp, = ax1.plot(
        sep,
        s2_perp,
        marker="s",
        markersize=2.2,
        linewidth=1.0,
        label=r"perpendicular",
    )
    ax1.errorbar(
        sep,
        s2_perp,
        yerr=safe_yerr(s2_perp, s2_perp_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.6,
        capsize=1.5,
        capthick=0.6,
        label="_nolegend_",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$r$")
    ax1.set_ylabel(rf"$S_2^{{{plus_minus}}}(r)$", labelpad=3)
    ax1.legend(handles=[line_par, line_perp], fontsize=8, frameon=True)

    # Right panel: matched lengths.
    lperp = np.array([row["lperp"] for row in length_rows], dtype=float)
    lpar = np.array([row["lparallel_match"] for row in length_rows], dtype=float)

    mask = np.isfinite(lperp) & np.isfinite(lpar) & (lperp > 0.0) & (lpar > 0.0)

    ax2 = fig.add_subplot(gs[0, 2])

    ax2.plot(
        lperp[mask],
        lpar[mask],
        marker="o",
        markersize=2.6,
        linewidth=1.1,
        label="_nolegend_",
    )

    legend_handles = []

    if np.any(mask):
        xmin = float(np.min(lperp[mask]))
        xmax = float(np.max(lperp[mask]))
        xx = np.array([xmin, xmax])

        diag, = ax2.plot(
            xx,
            xx,
            linestyle="--",
            linewidth=1.0,
            label=r"$\ell_\parallel=\ell_\perp$",
        )
        legend_handles.append(diag)

        amp = float(
            np.exp(
                np.mean(
                    np.log(lpar[mask]) - (2.0 / 3.0) * np.log(lperp[mask])
                )
            )
        )

        guide, = ax2.plot(
            xx,
            amp * xx ** (2.0 / 3.0),
            linestyle=":",
            linewidth=1.2,
            label=r"$\ell_\perp^{2/3}$",
        )
        legend_handles.append(guide)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$\ell_\perp$")
    ax2.set_ylabel(r"$\ell_\parallel$")

    if legend_handles:
        ax2.legend(handles=legend_handles, fontsize=8, frameon=True)

    out_path = PLOT_DIR / f"{run_tag}_{family}_pathline_eddy_meaning.pdf"

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)

    return out_path


def main() -> None:
    args = parse_args()

    if args.family == "zminus" and args.run_tag == "patheddy_zplus_all_tstride4_n30000":
        args.run_tag = "patheddy_zminus_all_tstride4_n30000"

    s2_csv = OUT_DIR / f"{args.run_tag}_{args.family}_S2.csv"
    length_csv = OUT_DIR / f"{args.run_tag}_{args.family}_matched_lengths.csv"

    if not ENSEMBLE_FILE.exists():
        raise FileNotFoundError(f"Missing ensemble file: {ENSEMBLE_FILE}")

    data = np.load(ENSEMBLE_FILE, allow_pickle=False)
    s2_rows = load_csv_rows(s2_csv)
    length_rows = load_csv_rows(length_csv)

    cloud_id = choose_viz_cloud_id(data, args.family, args.viz_cloud_id)

    out_path = make_figure(
        run_tag=args.run_tag,
        family=args.family,
        data=data,
        s2_rows=s2_rows,
        length_rows=length_rows,
        cloud_id=cloud_id,
        viz_time_stride=args.viz_time_stride,
    )

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Read S2 CSV:     {s2_csv}")
    print(f"Read length CSV: {length_csv}")
    print(f"cloud_id:        {cloud_id}")
    print(f"Wrote:           {out_path}")


if __name__ == "__main__":
    main()