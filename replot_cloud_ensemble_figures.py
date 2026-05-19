#!/usr/bin/env python3
"""
replot_cloud_ensemble_figures.py

MHD_Pathlines project.

Purpose
-------
Regenerate paper-clean ensemble plots from an existing cloud ensemble run
without rerunning trajectories.

This script reads:
    outputs/cloud_ensemble_checks/<run_id>/cloud_ensemble_evolution.npz

and overwrites:
    plots/<run_id>_ensemble_lperp_lparallel_time_linear.pdf
    plots/<run_id>_ensemble_delta_lperp2_time_loglog.pdf
    plots/<run_id>_ensemble_sA_vs_delta_lperp_loglog.pdf
    plots/<run_id>_ensemble_srel_vs_delta_lperp_loglog.pdf
    plots/<run_id>_ensemble_valid_fraction_time_linear.pdf

Plotting convention:
    - Mean curves use all time points.
    - SEM error bars are sparse, black, capped, and not included in legends.
    - Parametric log-log plots use vertical SEM only; no x-error bars.
    - No plot titles; captions carry titles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "cloud_ensemble_checks"
PLOT_DIR = PROJECT_ROOT / "plots"

DEFAULT_RUN_ID = "spatial_r20_c32_m128"
SPARSE_EVERY = 4

FAMILIES = ["zplus_cloud", "zminus_cloud"]

FAMILY_LABEL = {
    "zplus_cloud": r"$z^+$ cloud",
    "zminus_cloud": r"$z^-$ cloud",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, default=DEFAULT_RUN_ID)
    parser.add_argument("--sparse-every", type=int, default=SPARSE_EVERY)
    return parser.parse_args()


def load_metadata(data: np.lib.npyio.NpzFile) -> Dict[str, object]:
    if "metadata" not in data.files:
        return {}

    raw = data["metadata"]
    try:
        if raw.shape == ():
            return json.loads(str(raw.item()))
        return json.loads(str(raw.flat[0]))
    except Exception:
        return {}


def mean_sem(a: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(a, axis=axis)
    n = np.sum(np.isfinite(a), axis=axis)
    std = np.nanstd(a, axis=axis, ddof=1)
    sem = std / np.sqrt(np.maximum(n, 1))
    sem = np.where(n > 1, sem, np.nan)
    return mean, sem, n


def sparse_indices(n: int, every: int, start: int = 0) -> np.ndarray:
    every = max(int(every), 1)
    idx = np.arange(start, n, every, dtype=int)
    if n > 0 and (n - 1) not in idx:
        idx = np.append(idx, n - 1)
    return idx


def finite_positive_sparse_indices(x: np.ndarray, y: np.ndarray, every: int) -> np.ndarray:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    all_idx = np.where(mask)[0]
    if all_idx.size == 0:
        return all_idx

    chosen = all_idx[::max(int(every), 1)]
    if all_idx[-1] not in chosen:
        chosen = np.append(chosen, all_idx[-1])
    return chosen.astype(int)


def safe_linear_yerr(mean: np.ndarray, sem: np.ndarray) -> np.ndarray:
    yerr = np.asarray(sem, dtype=np.float64).copy()
    yerr[~np.isfinite(yerr)] = 0.0
    yerr = np.maximum(yerr, 0.0)
    return yerr


def safe_log_yerr(mean: np.ndarray, sem: np.ndarray) -> np.ndarray:
    """
    Asymmetric positive y-error for log axes.

    Lower error is clipped so mean - lower stays positive.
    Upper error is the SEM.
    """
    mean = np.asarray(mean, dtype=np.float64)
    sem = np.asarray(sem, dtype=np.float64)

    upper = sem.copy()
    upper[~np.isfinite(upper)] = 0.0
    upper = np.maximum(upper, 0.0)

    lower = sem.copy()
    lower[~np.isfinite(lower)] = 0.0
    lower = np.maximum(lower, 0.0)

    positive = np.isfinite(mean) & (mean > 0.0)
    lower[positive] = np.minimum(lower[positive], 0.8 * mean[positive])
    lower[~positive] = 0.0

    return np.vstack([lower, upper])


def add_power_guide(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    exponent: float,
    label: str,
    qlo: float = 0.25,
    qhi: float = 0.75,
) -> None:
    """
    Add a reference power-law guide anchored by the middle range of the plotted data.
    """
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(np.sum(mask)) < 3:
        return

    xx = x[mask]
    yy = y[mask]

    xlo = np.quantile(xx, qlo)
    xhi = np.quantile(xx, qhi)
    anchor = mask & (x >= xlo) & (x <= xhi)

    if int(np.sum(anchor)) < 3:
        anchor = mask

    log_amp = np.mean(np.log(y[anchor]) - exponent * np.log(x[anchor]))
    amp = float(np.exp(log_amp))

    xg = np.array([np.nanmin(xx), np.nanmax(xx)])
    yg = amp * xg ** exponent

    ax.plot(xg, yg, linestyle="--", linewidth=1.0, label=label)


def plot_with_sparse_errorbars(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    label: str,
    marker: str,
    linestyle: str = "-",
    sparse_every: int = SPARSE_EVERY,
    log_axis: bool = False,
) -> None:
    """
    Draw curve plus sparse black SEM bars, with only the curve in the legend.
    """
    ax.plot(
        x,
        y,
        marker=marker,
        markersize=3.0,
        linewidth=1.2,
        linestyle=linestyle,
        label=label,
    )

    if log_axis:
        idx = finite_positive_sparse_indices(x, y, sparse_every)
        if idx.size == 0:
            return
        yerr_use = safe_log_yerr(y, yerr)[:, idx]
    else:
        idx = sparse_indices(len(x), sparse_every, start=0)
        yerr_use = safe_linear_yerr(y, yerr)[idx]

    ax.errorbar(
        x[idx],
        y[idx],
        yerr=yerr_use,
        fmt="none",
        ecolor="black",
        elinewidth=0.8,
        capsize=2.0,
        capthick=0.8,
        label="_nolegend_",
    )


def load_run(run_id: str) -> Dict[str, object]:
    npz_path = OUTPUT_ROOT / run_id / "cloud_ensemble_evolution.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing ensemble NPZ: {npz_path}")

    data = np.load(npz_path, allow_pickle=False)
    metadata = load_metadata(data)

    initial_points = np.asarray(data["initial_points"], dtype=np.float64)
    n_clouds = int(initial_points.shape[0])
    n_markers = int(initial_points.shape[1])

    time = np.asarray(data["time"], dtype=np.float64)

    out: Dict[str, object] = {
        "time": time,
        "metadata": metadata,
        "n_clouds": n_clouds,
        "n_markers": n_markers,
    }

    for family in FAMILIES:
        prefix = "zplus" if family == "zplus_cloud" else "zminus"

        out[f"{family}_lperp"] = np.asarray(data[f"{prefix}_lperp"], dtype=np.float64)
        out[f"{family}_lparallel"] = np.asarray(data[f"{prefix}_lparallel"], dtype=np.float64)
        out[f"{family}_delta_lperp2"] = np.asarray(data[f"{prefix}_delta_lperp2"], dtype=np.float64)
        out[f"{family}_delta_lperp"] = np.sqrt(out[f"{family}_delta_lperp2"])
        out[f"{family}_sA"] = np.asarray(data[f"{prefix}_sA"], dtype=np.float64)
        out[f"{family}_srel"] = np.asarray(data[f"{prefix}_srel"], dtype=np.float64)

        valid = np.asarray(data[f"{prefix}_valid"], dtype=bool)
        valid = valid.reshape(len(time), n_clouds, n_markers)
        out[f"{family}_valid_fraction"] = np.mean(valid, axis=2)

    return out


def save_plots(run: Dict[str, object], run_id: str, sparse_every: int) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    time = run["time"]

    # 1. Linear cloud sizes vs time.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        lp = run[f"{family}_lperp"]
        la = run[f"{family}_lparallel"]

        lp_mean, lp_sem, _ = mean_sem(lp, axis=1)
        la_mean, la_sem, _ = mean_sem(la, axis=1)

        plot_with_sparse_errorbars(
            ax, time, lp_mean, lp_sem,
            label=f"{FAMILY_LABEL[family]} $\\ell_\\perp$",
            marker="o",
            linestyle="-",
            sparse_every=sparse_every,
            log_axis=False,
        )
        plot_with_sparse_errorbars(
            ax, time, la_mean, la_sem,
            label=f"{FAMILY_LABEL[family]} $\\ell_\\parallel$",
            marker="s",
            linestyle="--",
            sparse_every=sparse_every,
            log_axis=False,
        )

    ax.set_xlabel("time")
    ax.set_ylabel("cloud size [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_lperp_lparallel_time_linear.pdf")
    plt.close(fig)

    # 2. Log-log delta lperp^2 vs time.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        y = run[f"{family}_delta_lperp2"]
        y_mean, y_sem, _ = mean_sem(y, axis=1)

        plot_with_sparse_errorbars(
            ax, time[1:], y_mean[1:], y_sem[1:],
            label=FAMILY_LABEL[family],
            marker="o",
            linestyle="-",
            sparse_every=sparse_every,
            log_axis=True,
        )
        add_power_guide(
            ax,
            time[1:],
            y_mean[1:],
            3.0,
            f"{FAMILY_LABEL[family]} $t^3$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time")
    ax.set_ylabel(r"mean $\Delta \ell_\perp^2$ [grid$^2$]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_delta_lperp2_time_loglog.pdf")
    plt.close(fig)

    # 3. sA vs delta lperp: vertical SEM only, no xerr.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        x = run[f"{family}_delta_lperp"]
        y = run[f"{family}_sA"]

        x_mean, _, _ = mean_sem(x, axis=1)
        y_mean, y_sem, _ = mean_sem(y, axis=1)

        plot_with_sparse_errorbars(
            ax, x_mean[1:], y_mean[1:], y_sem[1:],
            label=FAMILY_LABEL[family],
            marker="o",
            linestyle="-",
            sparse_every=sparse_every,
            log_axis=True,
        )
        add_power_guide(
            ax,
            x_mean[1:],
            y_mean[1:],
            2.0 / 3.0,
            f"{FAMILY_LABEL[family]} $2/3$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mean $\Delta \ell_\perp$ [grid]")
    ax.set_ylabel("mean local Alfven travel distance [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_sA_vs_delta_lperp_loglog.pdf")
    plt.close(fig)

    # 4. srel vs delta lperp: vertical SEM only, no xerr.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        x = run[f"{family}_delta_lperp"]
        y = run[f"{family}_srel"]

        x_mean, _, _ = mean_sem(x, axis=1)
        y_mean, y_sem, _ = mean_sem(y, axis=1)

        plot_with_sparse_errorbars(
            ax, x_mean[1:], y_mean[1:], y_sem[1:],
            label=FAMILY_LABEL[family],
            marker="o",
            linestyle="-",
            sparse_every=sparse_every,
            log_axis=True,
        )
        add_power_guide(
            ax,
            x_mean[1:],
            y_mean[1:],
            2.0 / 3.0,
            f"{FAMILY_LABEL[family]} $2/3$",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mean $\Delta \ell_\perp$ [grid]")
    ax.set_ylabel("mean plasma-frame parallel center path [grid]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_srel_vs_delta_lperp_loglog.pdf")
    plt.close(fig)

    # 5. Valid marker fraction.
    fig, ax = plt.subplots(figsize=(5.7, 4.2))
    for family in FAMILIES:
        vf = run[f"{family}_valid_fraction"]
        vf_mean, vf_sem, _ = mean_sem(vf, axis=1)

        plot_with_sparse_errorbars(
            ax, time, vf_mean, vf_sem,
            label=FAMILY_LABEL[family],
            marker="o",
            linestyle="-",
            sparse_every=sparse_every,
            log_axis=False,
        )

    ax.set_xlabel("time")
    ax.set_ylabel("valid marker fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{run_id}_ensemble_valid_fraction_time_linear.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    run = load_run(args.run_id)
    save_plots(run, args.run_id, args.sparse_every)

    print(f"Replotted run: {args.run_id}")
    print(f"n_clouds={run['n_clouds']}, n_markers={run['n_markers']}")
    print("Overwrote:")
    for name in [
        f"{args.run_id}_ensemble_lperp_lparallel_time_linear.pdf",
        f"{args.run_id}_ensemble_delta_lperp2_time_loglog.pdf",
        f"{args.run_id}_ensemble_sA_vs_delta_lperp_loglog.pdf",
        f"{args.run_id}_ensemble_srel_vs_delta_lperp_loglog.pdf",
        f"{args.run_id}_ensemble_valid_fraction_time_linear.pdf",
    ]:
        print(f"  {PLOT_DIR / name}")


if __name__ == "__main__":
    main()