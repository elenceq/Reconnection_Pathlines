#!/usr/bin/env python3
"""
replot_velocity_magnetic_dispersion_t3.py

Replot-only script for the velocity / magnetic-disturbance comparison.

Reads:
    outputs/velocity_magnetic_dispersion_only/<run_tag>/time_summary.csv

Writes:
    plots/<run_tag>_pair_dispersion_loglog.pdf
    plots/<run_tag>_history_separation_loglog.pdf
    plots/<run_tag>_pair_dispersion_linear.pdf
    plots/<run_tag>_history_separation_linear.pdf

Adds a late-time fixed-exponent Ct^3 guide to every curve, with only C fitted.
By default the fit uses points with t >= 2.0.  For visibility, the plotted
guide is extended beyond the fit interval by a multiplicative factor.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_VERSION = "replot_velocity_magnetic_dispersion_t3_v2_2026_05_17"

PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "velocity_magnetic_dispersion_only"
PLOT_DIR = PROJECT_ROOT / "plots"


PAIR_CURVES = [
    ("r2_uu", r"$r_{uu}$"),
    ("r2_BB", r"$r_{BB}$"),
    ("r2_zpzp", r"$r_{z^+z^+}$"),
    ("r2_zmzm", r"$r_{z^-z^-}$"),
]

HISTORY_CURVES = [
    ("r2_uB", r"$r_{uB}$"),
    ("r2_uzp", r"$r_{uz^+}$"),
    ("r2_uzm", r"$r_{uz^-}$"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-tag",
        type=str,
        default="VB02_r20_n20000",
    )

    parser.add_argument(
        "--t3-fit-start",
        type=float,
        default=2.0,
        help="Fit Ct^3 guides using points with t >= this value.",
    )

    parser.add_argument(
        "--t3-min-points",
        type=int,
        default=3,
        help="Minimum number of late-time points needed for a Ct^3 guide.",
    )

    parser.add_argument(
        "--guide-extend-factor",
        type=float,
        default=1.5,
        help="Extend the plotted t^3 guide to this factor times the fit-end time.",
    )

    return parser.parse_args()


def read_summary_csv(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing time_summary.csv: {path}")

    rows: List[Dict[str, float]] = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: Dict[str, float] = {}
            for key, val in raw.items():
                try:
                    row[key] = float(val)
                except Exception:
                    row[key] = np.nan
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No rows found in {path}")

    return rows


def get_column(rows: List[Dict[str, float]], name: str) -> np.ndarray:
    if name not in rows[0]:
        available = ", ".join(rows[0].keys())
        raise KeyError(f"Column '{name}' not found. Available columns:\n{available}")
    return np.array([r[name] for r in rows], dtype=float)


def safe_yerr(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=float)
    out = e.copy()
    out[~np.isfinite(out)] = 0.0
    out = np.maximum(out, 0.0)
    return out


def fit_late_t3_guide(
    t: np.ndarray,
    y: np.ndarray,
    fit_start: float,
    min_points: int,
    extend_factor: float,
) -> Tuple[np.ndarray | None, np.ndarray | None]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(t)
        & np.isfinite(y)
        & (t > 0.0)
        & (y > 0.0)
        & (t >= fit_start)
    )

    if np.count_nonzero(mask) < min_points:
        return None, None

    tf = t[mask]
    yf = y[mask]

    basis = tf ** 3
    denom = float(np.sum(basis * basis))
    if not np.isfinite(denom) or denom <= 0.0:
        return None, None

    C = float(np.sum(yf * basis) / denom)
    if not np.isfinite(C) or C <= 0.0:
        return None, None

    tmin = float(np.min(tf))
    tmax_fit = float(np.max(tf))
    tmax_plot = max(tmax_fit * float(extend_factor), tmax_fit)

    tt = np.linspace(tmin, tmax_plot, 200)
    yy = C * tt ** 3

    return tt, yy


def axis_common(ax) -> None:
    ax.tick_params(axis="both", which="major", direction="in", length=3, labelsize=8)
    ax.tick_params(axis="both", which="minor", direction="in", length=2)


def plot_curves(
    rows: List[Dict[str, float]],
    curves: List[Tuple[str, str]],
    ylabel: str,
    out_path: Path,
    loglog: bool,
    fit_start: float,
    min_points: int,
    extend_factor: float,
) -> None:
    t = get_column(rows, "time")

    fig, ax = plt.subplots(figsize=(5.3, 3.8))

    guide_label_used = False

    for prefix, label in curves:
        y = get_column(rows, f"{prefix}_mean")

        sem_name = f"{prefix}_sem"
        if sem_name in rows[0]:
            e = get_column(rows, sem_name)
        else:
            e = np.zeros_like(y)

        if loglog:
            mask = np.isfinite(t) & np.isfinite(y) & (t > 0.0) & (y > 0.0)
        else:
            mask = np.isfinite(t) & np.isfinite(y)

        if not np.any(mask):
            continue

        line, = ax.plot(
            t[mask],
            y[mask],
            marker="o",
            markersize=2.0,
            linewidth=1.0,
            label=label,
        )

        ax.errorbar(
            t[mask],
            y[mask],
            yerr=safe_yerr(e[mask]),
            fmt="none",
            ecolor="black",
            elinewidth=0.45,
            capsize=1.1,
            capthick=0.45,
            label="_nolegend_",
        )

        tt, yy = fit_late_t3_guide(
            t=t,
            y=y,
            fit_start=fit_start,
            min_points=min_points,
            extend_factor=extend_factor,
        )

        if tt is not None and yy is not None:
            guide_label = r"$\sim t^3$" if not guide_label_used else "_nolegend_"
            ax.plot(
                tt,
                yy,
                linestyle=":",
                linewidth=1.0,
                color=line.get_color(),
                label=guide_label,
            )
            guide_label_used = True

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=True)
    axis_common(ax)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)

    print(f"Wrote: {out_path}")


def main() -> None:
    args = parse_args()

    run_dir = OUTPUT_ROOT / args.run_tag
    summary_csv = run_dir / "time_summary.csv"

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Reading: {summary_csv}")

    rows = read_summary_csv(summary_csv)

    plot_curves(
        rows=rows,
        curves=PAIR_CURVES,
        ylabel=r"$\langle r_{AA}^2(t)\rangle$",
        out_path=PLOT_DIR / f"{args.run_tag}_pair_dispersion_loglog.pdf",
        loglog=True,
        fit_start=args.t3_fit_start,
        min_points=args.t3_min_points,
        extend_factor=args.guide_extend_factor,
    )

    plot_curves(
        rows=rows,
        curves=HISTORY_CURVES,
        ylabel=r"$\langle r_{uA}^2(t)\rangle$",
        out_path=PLOT_DIR / f"{args.run_tag}_history_separation_loglog.pdf",
        loglog=True,
        fit_start=args.t3_fit_start,
        min_points=args.t3_min_points,
        extend_factor=args.guide_extend_factor,
    )

    plot_curves(
        rows=rows,
        curves=PAIR_CURVES,
        ylabel=r"$\langle r_{AA}^2(t)\rangle$",
        out_path=PLOT_DIR / f"{args.run_tag}_pair_dispersion_linear.pdf",
        loglog=False,
        fit_start=args.t3_fit_start,
        min_points=args.t3_min_points,
        extend_factor=args.guide_extend_factor,
    )

    plot_curves(
        rows=rows,
        curves=HISTORY_CURVES,
        ylabel=r"$\langle r_{uA}^2(t)\rangle$",
        out_path=PLOT_DIR / f"{args.run_tag}_history_separation_linear.pdf",
        loglog=False,
        fit_start=args.t3_fit_start,
        min_points=args.t3_min_points,
        extend_factor=args.guide_extend_factor,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()