#!/usr/bin/env python3
"""
diagnose_velocity_magnetic_dispersion_only.py

MHD_Pathlines project.

Purpose
-------
Compare material-fluid trajectories, magnetic-disturbance path-lines, and
Elsasser-disturbance path-lines using the same initial marker/pair ensemble.

No sigma/velocity-response scatter is computed here.

Transport fields
----------------
The same initial pair ensemble is evolved under

    dX^u/dt  = u(X^u,t)
    dX^B/dt  = B(X^B,t)
    dX^+/dt  = z^+(X^+,t) = u(X^+,t) + B(X^+,t)
    dX^-/dt  = z^-(X^-,t) = u(X^-,t) - B(X^-,t)

with B in Alfven-speed units and trajectories integrated in local grid
coordinates.

Notation
--------
For a marker i evolved by transport field A,

    X_i^A(t),    A in {u, B, z+, z-}.

Same-field pair separation:

    r_{AA,ij}(t) = |X_i^A(t) - X_j^A(t)|,

with plotted ensemble means

    <r_{uu}^2>, <r_{BB}^2>, <r_{z+z+}^2>, <r_{z-z-}^2>.

Cross-history separation for the same initial marker identity:

    r_{AB,i}(t) = |X_i^A(t) - X_i^B(t)|.

The material/disturbance history-mismatch plot shows

    <r_{uB}^2>, <r_{uz+}^2>, <r_{uz-}^2>.

Outputs
-------
outputs/velocity_magnetic_dispersion_only/<run_tag>/
    time_summary.csv
    run_parameters.txt

plots/
    <run_tag>_pair_dispersion_loglog.pdf
    <run_tag>_history_separation_loglog.pdf
    <run_tag>_pair_dispersion_linear.pdf
    <run_tag>_history_separation_linear.pdf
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


SCRIPT_VERSION = "velocity_magnetic_dispersion_only_rAB_notation_v2_2026_05_17"

PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)

U_DIR = DATA_ROOT / "raw_u_cubes"
B_DIR = DATA_ROOT / "raw_b_cubes"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "velocity_magnetic_dispersion_only"
PLOT_DIR = PROJECT_ROOT / "plots"

CUBE_SIZE = 448
DX_PHYS = 2.0 * math.pi / 1024.0

FIELD_ORDER = ["u", "B", "zplus", "zminus"]

PAIR_COLUMN = {
    "u": "r2_uu",
    "B": "r2_BB",
    "zplus": "r2_zpzp",
    "zminus": "r2_zmzm",
}

PAIR_LABEL = {
    "u": r"$r_{uu}$",
    "B": r"$r_{BB}$",
    "zplus": r"$r_{z^+z^+}$",
    "zminus": r"$r_{z^-z^-}$",
}

HISTORY_COLUMN = {
    "B": "r2_uB",
    "zplus": "r2_uzp",
    "zminus": "r2_uzm",
}

HISTORY_LABEL = {
    "B": r"$r_{uB}$",
    "zplus": r"$r_{uz^+}$",
    "zminus": r"$r_{uz^-}$",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-tag", type=str, default="VB02_r20_n20000")
    parser.add_argument("--n-pairs", type=int, default=20000)
    parser.add_argument("--r0", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20260517)

    parser.add_argument(
        "--margin",
        type=float,
        default=120.0,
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
        "--progress-every",
        type=int,
        default=4,
        help="Print progress every this many stored snapshots.",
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
            f"No common u/b snapshots found in\n  {U_DIR}\n  {B_DIR}"
        )

    return common[:max_snapshots]


def physical_time(tidx: int, tidx0: int) -> float:
    # Stored indices 1,17,33,... correspond to dt=0.04.
    # One JHTDB index step corresponds to 0.04/16 = 1/400.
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

    if len(u.shape) != 4 or u.shape[-1] != 3:
        raise ValueError(f"Expected vector field shape (nx,ny,nz,3), got {u.shape}")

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
        raise ValueError(
            f"Bad margin={margin}; no interior region remains for cube size {CUBE_SIZE}."
        )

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


def cross_history_r2_stats(pos_a: np.ndarray, pos_b: np.ndarray) -> Tuple[float, float, float, int]:
    good = np.all(np.isfinite(pos_a), axis=1) & np.all(np.isfinite(pos_b), axis=1)

    if not np.any(good):
        return np.nan, np.nan, 0.0, 0

    r = pos_b[good] - pos_a[good]
    r2 = np.sum(r * r, axis=1)

    mean = float(np.mean(r2))
    sem = float(np.std(r2, ddof=1) / math.sqrt(len(r2))) if len(r2) > 1 else np.nan
    frac = float(np.mean(good))

    return mean, sem, frac, int(len(r2))


def diagnose_time(
    t: float,
    slot: int,
    positions: Dict[str, np.ndarray],
) -> Dict[str, float]:
    row: Dict[str, float] = {
        "slot": int(slot),
        "time": float(t),
    }

    for kind in FIELD_ORDER:
        prefix = PAIR_COLUMN[kind]
        mean, sem, frac, n = pair_r2_stats(positions[kind])
        row[f"{prefix}_mean"] = mean
        row[f"{prefix}_sem"] = sem
        row[f"{prefix}_valid_fraction"] = frac
        row[f"{prefix}_n"] = n

    for kind in ["B", "zplus", "zminus"]:
        prefix = HISTORY_COLUMN[kind]
        mean, sem, frac, n = cross_history_r2_stats(positions["u"], positions[kind])
        row[f"{prefix}_mean"] = mean
        row[f"{prefix}_sem"] = sem
        row[f"{prefix}_valid_fraction"] = frac
        row[f"{prefix}_n"] = n

    return row


def write_csv_rows(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def axis_common(ax) -> None:
    ax.tick_params(axis="both", which="major", direction="in", length=3, labelsize=8)
    ax.tick_params(axis="both", which="minor", direction="in", length=2)


def safe_yerr(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=float)
    out = e.copy()
    out[~np.isfinite(out)] = 0.0
    out = np.maximum(out, 0.0)
    return out


def plot_pair_dispersion(
    summary_rows: List[Dict[str, float]],
    out_path: Path,
    loglog: bool,
) -> None:
    t = np.array([r["time"] for r in summary_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.3, 3.8))

    for kind in FIELD_ORDER:
        prefix = PAIR_COLUMN[kind]
        y = np.array([r[f"{prefix}_mean"] for r in summary_rows], dtype=float)
        e = np.array([r[f"{prefix}_sem"] for r in summary_rows], dtype=float)

        if loglog:
            m = np.isfinite(t) & np.isfinite(y) & (t > 0.0) & (y > 0.0)
        else:
            m = np.isfinite(t) & np.isfinite(y)

        if not np.any(m):
            continue

        ax.plot(
            t[m],
            y[m],
            marker="o",
            markersize=2.0,
            linewidth=1.0,
            label=PAIR_LABEL[kind],
        )
        ax.errorbar(
            t[m],
            y[m],
            yerr=safe_yerr(e[m]),
            fmt="none",
            ecolor="black",
            elinewidth=0.45,
            capsize=1.1,
            capthick=0.45,
            label="_nolegend_",
        )

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\langle r_{AA}^2(t)\rangle$")
    ax.legend(fontsize=8, frameon=True)
    axis_common(ax)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)


def plot_history_separation(
    summary_rows: List[Dict[str, float]],
    out_path: Path,
    loglog: bool,
) -> None:
    t = np.array([r["time"] for r in summary_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(5.3, 3.8))

    for kind in ["B", "zplus", "zminus"]:
        prefix = HISTORY_COLUMN[kind]
        y = np.array([r[f"{prefix}_mean"] for r in summary_rows], dtype=float)
        e = np.array([r[f"{prefix}_sem"] for r in summary_rows], dtype=float)

        if loglog:
            m = np.isfinite(t) & np.isfinite(y) & (t > 0.0) & (y > 0.0)
        else:
            m = np.isfinite(t) & np.isfinite(y)

        if not np.any(m):
            continue

        ax.plot(
            t[m],
            y[m],
            marker="o",
            markersize=2.0,
            linewidth=1.0,
            label=HISTORY_LABEL[kind],
        )
        ax.errorbar(
            t[m],
            y[m],
            yerr=safe_yerr(e[m]),
            fmt="none",
            ecolor="black",
            elinewidth=0.45,
            capsize=1.1,
            capthick=0.45,
            label="_nolegend_",
        )

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\langle r_{uA}^2(t)\rangle$")
    ax.legend(fontsize=8, frameon=True)
    axis_common(ax)

    if out_path.exists():
        out_path.unlink()

    fig.savefig(out_path)
    plt.close(fig)


def write_parameters(path: Path, args: argparse.Namespace, times_idx: List[int]) -> None:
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
        f.write(f"progress_every: {args.progress_every}\n")
        f.write(f"dx_phys: {DX_PHYS}\n")
        f.write(f"time_indices: {','.join(str(x) for x in times_idx)}\n")
        f.write("\nNotation:\n")
        f.write("  X_i^A(t): marker i evolved by transport field A.\n")
        f.write("  r_AA: separation of two initially nearby markers evolved by the same field A.\n")
        f.write("  r_uA: separation between the u-history and A-history of the same marker.\n")
        f.write("  A in {u, B, zplus, zminus}; zplus=u+B, zminus=u-B.\n")


def main() -> None:
    args = parse_args()

    if args.substeps_per_snapshot < 1:
        raise ValueError("--substeps-per-snapshot must be >= 1")

    rng = np.random.default_rng(args.seed)

    times_idx = discover_common_times(args.max_snapshots)
    tidx0 = times_idx[0]
    times_phys = np.array([physical_time(t, tidx0) for t in times_idx], dtype=float)

    out_dir = OUTPUT_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    write_parameters(out_dir / "run_parameters.txt", args, times_idx)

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

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}", flush=True)
    print(f"Using {len(times_idx)} snapshots from {times_idx[0]} to {times_idx[-1]}", flush=True)
    print(f"n_pairs={args.n_pairs}, markers={2 * args.n_pairs}", flush=True)
    print(f"r0={args.r0}, margin={args.margin}", flush=True)

    row0 = diagnose_time(
        t=float(times_phys[0]),
        slot=0,
        positions=positions,
    )
    summary_rows.append(row0)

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

        row = diagnose_time(
            t=t_b,
            slot=k + 1,
            positions=positions,
        )
        summary_rows.append(row)

        if (k + 1) % args.progress_every == 0 or (k + 1) == len(times_idx) - 1:
            print(
                f"slot {k+1:03d}/{len(times_idx)-1:03d}, "
                f"t={t_b:.3f}, "
                f"<r_uu^2>={row['r2_uu_mean']:.4g}, "
                f"<r_BB^2>={row['r2_BB_mean']:.4g}, "
                f"<r_z+z+^2>={row['r2_zpzp_mean']:.4g}, "
                f"<r_z-z-^2>={row['r2_zmzm_mean']:.4g}, "
                f"<r_uB^2>={row['r2_uB_mean']:.4g}, "
                f"valid_u={row['r2_uu_valid_fraction']:.3f}, "
                f"valid_B={row['r2_BB_valid_fraction']:.3f}",
                flush=True,
            )

    summary_csv = out_dir / "time_summary.csv"
    write_csv_rows(summary_csv, summary_rows)

    pair_log = PLOT_DIR / f"{args.run_tag}_pair_dispersion_loglog.pdf"
    history_log = PLOT_DIR / f"{args.run_tag}_history_separation_loglog.pdf"
    pair_lin = PLOT_DIR / f"{args.run_tag}_pair_dispersion_linear.pdf"
    history_lin = PLOT_DIR / f"{args.run_tag}_history_separation_linear.pdf"

    plot_pair_dispersion(summary_rows, pair_log, loglog=True)
    plot_history_separation(summary_rows, history_log, loglog=True)
    plot_pair_dispersion(summary_rows, pair_lin, loglog=False)
    plot_history_separation(summary_rows, history_lin, loglog=False)

    print("\nDone.", flush=True)
    print(f"Wrote: {summary_csv}", flush=True)
    print(f"Wrote: {pair_log}", flush=True)
    print(f"Wrote: {history_log}", flush=True)
    print(f"Wrote: {pair_lin}", flush=True)
    print(f"Wrote: {history_lin}", flush=True)


if __name__ == "__main__":
    main()