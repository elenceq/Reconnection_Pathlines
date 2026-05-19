#!/usr/bin/env python3
"""
plot_intro_pathline_eddy_meaning.py

MHD_Pathlines project.

Paper-quality replot for Fig. 1 path-line/correlation-length visualization.

This script combines:
  (1) a 3D visualization of one representative evolved disturbance cloud;
  (2) the previous trusted pair-local correlation diagnostic:
        paircorr_meaning_zplus_t024_n30000
        paircorr_meaning_zminus_t024_n30000

It does NOT recompute S2 or matched lengths.

Inputs:
  outputs/cloud_ensemble_checks/spatial_r20_c32_m128/cloud_ensemble_evolution.npz
  outputs/pairlocal_correlation_smoketest/paircorr_meaning_*_S2.csv
  outputs/pairlocal_correlation_smoketest/paircorr_meaning_*_matched_lengths.csv

Outputs:
  plots/paircorr_meaning_zplus_t024_n30000_zplus_pathline_eddy_meaning.pdf
  plots/paircorr_meaning_zminus_t024_n30000_zminus_pathline_eddy_meaning.pdf

Requested changes in this version:
  - keep all axis labels/layout otherwise unchanged;
  - keep r_{perp,2} as the vertical label close to the 3D panel;
  - enlarge the 3D cube itself by factor 1.2 using set_box_aspect(..., zoom=1.2);
  - change cloud marker color progression from early red to late green.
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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


SCRIPT_VERSION = "intro_pathline_eddy_meaning_pairlocal_layout_v4_cubezoom_redgreen"

PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
PLOT_DIR = PROJECT_ROOT / "plots"

PAIRCORR_DIR = PROJECT_ROOT / "outputs" / "pairlocal_correlation_smoketest"

ENSEMBLE_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cloud_ensemble_checks"
    / "spatial_r20_c32_m128"
    / "cloud_ensemble_evolution.npz"
)

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)
B_DIR = DATA_ROOT / "raw_b_cubes"

CUBE_SIZE = 448
DX_PHYS = 2.0 * math.pi / 1024.0
B_LOCAL_HALF_WIDTH = 16

RUN_TAGS = {
    "zplus": "paircorr_meaning_zplus_t024_n30000",
    "zminus": "paircorr_meaning_zminus_t024_n30000",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--family",
        choices=["zplus", "zminus", "both"],
        default="both",
    )
    parser.add_argument(
        "--viz-cloud-id",
        type=str,
        default="auto",
        help="'auto' or an integer cloud id for the 3D visualization.",
    )
    parser.add_argument(
        "--viz-time-stride",
        type=int,
        default=8,
        help="Stored-time stride for 3D cloud cross-sections.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Only affects rasterized elements if backend needs it; PDF remains vector.",
    )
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
        raise FileNotFoundError(
            f"Missing CSV: {path}\n"
            f"Check available files with:\n"
            f"    ls -lh {PAIRCORR_DIR} | grep paircorr_meaning"
        )

    rows: List[Dict[str, float]] = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: Dict[str, float] = {}
            for key, val in raw.items():
                try:
                    row[key] = float(val)
                except Exception:
                    row[key] = float("nan")
            rows.append(row)

    if not rows:
        raise RuntimeError(f"CSV has no rows: {path}")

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
    nrm = float(np.linalg.norm(bhat))
    if not np.isfinite(nrm) or nrm <= 1e-14:
        raise ValueError("Bad local magnetic direction.")

    e3 = bhat / nrm

    trial = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(trial, e3))) > 0.85:
        trial = np.array([1.0, 0.0, 0.0], dtype=float)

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
    med = np.nanmedian(vals)

    return int(ids[int(np.argmin(np.abs(vals - med)))])


def compute_cloud_history(
    data: np.lib.npyio.NpzFile,
    family: str,
    cloud_id: int,
    viz_time_stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(data[f"{family}_positions"], dtype=float)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)

    time = np.asarray(data["time"], dtype=float)
    time_indices = np.asarray(data["time_indices"], dtype=int)
    initial_points = np.asarray(data["initial_points"], dtype=float)

    n_clouds, n_markers, _ = initial_points.shape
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
        barr = np.load(b_file(tidx), mmap_mode="r")
        bL = local_mean_vector(barr, centers[k], B_LOCAL_HALF_WIDTH)
        bmag[k] = float(np.linalg.norm(bL))

    good = np.where(np.isfinite(bmag) & np.all(np.isfinite(centers), axis=1))[0]
    if good.size == 0:
        raise RuntimeError("Could not compute local field for cloud visualization.")

    first_slot = int(viz_slots[good[0]])
    barr0 = np.load(b_file(int(time_indices[first_slot])), mmap_mode="r")
    bL0 = local_mean_vector(barr0, centers[good[0]], B_LOCAL_HALF_WIDTH)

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

    return sA, basis, positions[:, cloud_id, :, :], valid[:, cloud_id, :], viz_slots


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


def make_red_to_green_cmap() -> LinearSegmentedColormap:
    colors = [
        "#8b0000",  # dark red, earliest
        "#c9251e",
        "#e85c2a",
        "#c9a227",
        "#7cab3d",
        "#2f8f45",
        "#006d2c",  # green, latest
    ]
    return LinearSegmentedColormap.from_list("red_to_green_evolution", colors)


def axis_common(ax) -> None:
    ax.tick_params(axis="both", which="major", labelsize=8, direction="in", length=3)
    ax.tick_params(axis="both", which="minor", direction="in", length=2)


def set_3d_box_with_zoom(ax, aspect: Tuple[float, float, float], zoom: float) -> None:
    try:
        ax.set_box_aspect(aspect, zoom=zoom)
    except TypeError:
        # Older matplotlib fallback: keep previous aspect if zoom keyword
        # is unavailable.  This preserves the figure rather than failing.
        ax.set_box_aspect(aspect)


def plot_family(
    family: str,
    cloud_id_arg: str,
    viz_time_stride: int,
    dpi: int,
) -> Path:
    run_tag = RUN_TAGS[family]
    plus_minus = family_symbol(family)

    s2_csv = PAIRCORR_DIR / f"{run_tag}_{family}_S2.csv"
    length_csv = PAIRCORR_DIR / f"{run_tag}_{family}_matched_lengths.csv"

    data = np.load(ENSEMBLE_FILE, allow_pickle=False)
    s2_rows = load_csv_rows(s2_csv)
    length_rows = load_csv_rows(length_csv)

    cloud_id = choose_viz_cloud_id(data, family, cloud_id_arg)

    sA, basis, cloud_positions, cloud_valid, viz_slots = compute_cloud_history(
        data=data,
        family=family,
        cloud_id=cloud_id,
        viz_time_stride=viz_time_stride,
    )

    cmap = make_red_to_green_cmap()

    fig = plt.figure(figsize=(13.1, 3.75))

    ax0 = fig.add_axes([0.030, 0.145, 0.345, 0.815], projection="3d")
    ax1 = fig.add_axes([0.390, 0.145, 0.275, 0.815])
    ax2 = fig.add_axes([0.720, 0.145, 0.260, 0.815])

    # ------------------------------------------------------------------
    # Left: 3D path-history cloud
    # ------------------------------------------------------------------
    n_viz = len(viz_slots)

    for idx, slot in enumerate(viz_slots):
        ids = np.where(cloud_valid[slot])[0]
        if ids.size == 0:
            continue

        pts = cloud_positions[slot, ids, :]
        center = np.mean(pts, axis=0)
        q = (pts - center[None, :]) @ basis

        x = np.full(q.shape[0], sA[idx])
        color = cmap(idx / max(n_viz - 1, 1))

        ax0.scatter(
            x,
            q[:, 0],
            q[:, 1],
            s=10,
            alpha=0.86,
            color=color,
            edgecolors="none",
            depthshade=False,
            rasterized=True,
        )

    ax0.set_xlabel(r"$s_A$", labelpad=2)
    ax0.set_ylabel(r"$r_{\perp,1}$", labelpad=2)
    ax0.set_zlabel("")
    set_3d_box_with_zoom(ax0, (1.40, 1.0, 1.0), 1.20)
    ax0.set_proj_type("ortho")
    ax0.view_init(elev=22, azim=-55)
    ax0.grid(True, linewidth=0.35, alpha=0.35)
    ax0.tick_params(axis="both", which="major", labelsize=7, pad=1)

    ax0.text2D(
        -0.040,
        0.515,
        r"$r_{\perp,2}$",
        transform=ax0.transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=10,
    )

    # ------------------------------------------------------------------
    # Middle: S2 curves
    # ------------------------------------------------------------------
    sep = np.array([row["sep"] for row in s2_rows], dtype=float)
    s2_par = np.array([row["S2_parallel"] for row in s2_rows], dtype=float)
    s2_par_sem = np.array([row["S2_parallel_sem"] for row in s2_rows], dtype=float)
    s2_perp = np.array([row["S2_perp"] for row in s2_rows], dtype=float)
    s2_perp_sem = np.array([row["S2_perp_sem"] for row in s2_rows], dtype=float)

    line_par, = ax1.plot(
        sep,
        s2_par,
        marker="o",
        markersize=2.4,
        linewidth=1.05,
        label="parallel",
    )
    ax1.errorbar(
        sep,
        s2_par,
        yerr=safe_yerr(s2_par, s2_par_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.6,
        capsize=1.4,
        capthick=0.6,
        label="_nolegend_",
    )

    line_perp, = ax1.plot(
        sep,
        s2_perp,
        marker="s",
        markersize=2.4,
        linewidth=1.05,
        label="perpendicular",
    )
    ax1.errorbar(
        sep,
        s2_perp,
        yerr=safe_yerr(s2_perp, s2_perp_sem),
        fmt="none",
        ecolor="black",
        elinewidth=0.6,
        capsize=1.4,
        capthick=0.6,
        label="_nolegend_",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$r$")
    ax1.set_ylabel(rf"$S_2^{{{plus_minus}}}(r)$", labelpad=0)
    ax1.yaxis.set_label_coords(-0.045, 0.5)
    ax1.legend(handles=[line_par, line_perp], fontsize=8, frameon=True)
    axis_common(ax1)

    # ------------------------------------------------------------------
    # Right: matched lengths
    # ------------------------------------------------------------------
    lperp = np.array([row["lperp"] for row in length_rows], dtype=float)
    lpar = np.array([row["lparallel_match"] for row in length_rows], dtype=float)
    mask = np.isfinite(lperp) & np.isfinite(lpar) & (lperp > 0.0) & (lpar > 0.0)

    ax2.plot(
        lperp[mask],
        lpar[mask],
        marker="o",
        markersize=2.8,
        linewidth=1.10,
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
            linewidth=1.25,
            label=r"$\ell_\perp^{2/3}$",
        )
        legend_handles.append(guide)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$\ell_\perp$")
    ax2.set_ylabel(r"$\ell_\parallel$", labelpad=0)
    ax2.yaxis.set_label_coords(-0.045, 0.55)

    if legend_handles:
        ax2.legend(handles=legend_handles, fontsize=8, frameon=True)

    axis_common(ax2)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / f"{run_tag}_{family}_pathline_eddy_meaning.pdf"

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

    print(f"family={family}")
    print(f"cloud_id={cloud_id}")
    print(f"S2 CSV={s2_csv}")
    print(f"length CSV={length_csv}")
    print(f"wrote={out_path}")

    return out_path


def main() -> None:
    args = parse_args()

    if not ENSEMBLE_FILE.exists():
        raise FileNotFoundError(f"Missing ensemble file: {ENSEMBLE_FILE}")

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")

    families = ["zplus", "zminus"] if args.family == "both" else [args.family]

    for family in families:
        plot_family(
            family=family,
            cloud_id_arg=args.viz_cloud_id,
            viz_time_stride=args.viz_time_stride,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()