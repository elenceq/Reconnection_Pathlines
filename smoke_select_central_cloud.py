#!/usr/bin/env python3
"""
smoke_select_central_cloud.py

MHD_Pathlines project.

Purpose
-------
Select one central initial disturbance cloud in the 448^3 MHD cube using a
Sasaki-type position--Elsasser metric,

    d_S^2 = |dx|^2 + alpha |dZ|^2,

with

    alpha = (lambda * L_ref / Z_ref)^2,

and make simple visual diagnostics.

This smoke test does NOT yet integrate path-lines. It only checks whether we can
select a coherent cloud whose real-space rms pair separation is near the
beginning of the resolved inertial range (~18--24 grid cells), and then plots
the chosen cloud in 3D with local Elsasser arrows.

Outputs
-------
outputs/cloud_selection_smoketest/central_cloud_lambda1_both.npz
outputs/cloud_selection_smoketest/cloud_selection_summary.csv
logs/smoke_select_central_cloud.log
plots/cloud_selection_lambda1_both_xy.pdf
plots/cloud_selection_lambda1_both_xz.pdf
plots/cloud_selection_lambda1_both_yz.pdf
plots/cloud_selection_lambda1_both_3d_zplus.pdf
plots/cloud_selection_lambda1_both_3d_zminus.pdf
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")

DATA_ROOT = Path(
    "/home/idies/workspace/Storage/elenceq/mhd_work/"
    "jhtdb_mhd1024/elsasser_448_long_richardson_v1"
)
U_DIR = DATA_ROOT / "raw_u_cubes"
B_DIR = DATA_ROOT / "raw_b_cubes"
U_FILE = U_DIR / "u_t0001.npy"
B_FILE = B_DIR / "b_t0001.npy"

OUT_DIR = PROJECT_ROOT / "outputs" / "cloud_selection_smoketest"
PLOT_DIR = PROJECT_ROOT / "plots"
LOG_DIR = PROJECT_ROOT / "logs"

CENTER = np.array([224, 224, 224], dtype=np.int64)
CAND_HALF_WIDTH = 32

TARGET_RMS_PAIR = 20.0
ACCEPTABLE_RMS_PAIR_RANGE = (18.0, 24.0)
N_MARKERS = 64

L_REF = 64.0
LAMBDA_VALUES = [0.5, 1.0, 2.0]
STATE_MODE = "both"   # "both", "zplus", "zminus"

ARROW_LENGTH = 4.0


def list_time_indices() -> List[int]:
    patt = re.compile(r"^[ub]_t(\d{4})\.npy$")
    u_times = []
    for f in sorted(U_DIR.glob("u_t*.npy")):
        m = patt.match(f.name)
        if m:
            u_times.append(int(m.group(1)))

    b_times = []
    for f in sorted(B_DIR.glob("b_t*.npy")):
        m = patt.match(f.name)
        if m:
            b_times.append(int(m.group(1)))

    if u_times != b_times:
        raise RuntimeError("u and b time lists do not match.")

    return u_times


def load_central_block() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = CENTER - CAND_HALF_WIDTH
    hi = CENTER + CAND_HALF_WIDTH + 1

    if np.any(lo < 0) or np.any(hi > 448):
        raise ValueError(f"Invalid block bounds: lo={lo}, hi={hi}")

    u_mm = np.load(U_FILE, mmap_mode="r")
    b_mm = np.load(B_FILE, mmap_mode="r")

    u = np.asarray(u_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=np.float64)
    b = np.asarray(b_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :], dtype=np.float64)

    axes = [np.arange(lo[d], hi[d], dtype=np.float64) for d in range(3)]
    xx, yy, zz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    return u, b, coords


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


def build_state_vectors(u: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    zp = u + b
    zm = u - b

    if mode == "zplus":
        state = zp
    elif mode == "zminus":
        state = zm
    elif mode == "both":
        state = np.concatenate([zp, zm], axis=-1)
    else:
        raise ValueError(f"Unknown STATE_MODE: {mode}")

    return state.reshape(-1, state.shape[-1])


def compute_zref(u: np.ndarray, b: np.ndarray) -> Dict[str, object]:
    """
    Use RMS Elsasser amplitude for normalization.

    This is more stable than the previous large-scale-mean normalization, which
    can become artificially small due to cancellation and make alpha too large.
    """
    zp = (u + b).reshape(-1, 3)
    zm = (u - b).reshape(-1, 3)

    uL = np.mean(u.reshape(-1, 3), axis=0)
    bL = np.mean(b.reshape(-1, 3), axis=0)
    zpL = uL + bL
    zmL = uL - bL

    zref_rms_both = np.sqrt(np.mean(np.sum(zp * zp, axis=1) + np.sum(zm * zm, axis=1)))
    zref_rms_zplus = np.sqrt(np.mean(np.sum(zp * zp, axis=1)))
    zref_rms_zminus = np.sqrt(np.mean(np.sum(zm * zm, axis=1)))

    if STATE_MODE == "both":
        zref = zref_rms_both
    elif STATE_MODE == "zplus":
        zref = zref_rms_zplus
    elif STATE_MODE == "zminus":
        zref = zref_rms_zminus
    else:
        raise ValueError(STATE_MODE)

    return {
        "zref": float(zref),
        "zref_rms_both": float(zref_rms_both),
        "zref_rms_zplus": float(zref_rms_zplus),
        "zref_rms_zminus": float(zref_rms_zminus),
        "uL": uL.tolist(),
        "bL": bL.tolist(),
        "zpL": zpL.tolist(),
        "zmL": zmL.tolist(),
    }


def select_cloud_for_lambda(
    coords: np.ndarray,
    state: np.ndarray,
    lambda_factor: float,
    zref: float,
) -> Dict[str, object]:
    center = CENTER.astype(np.float64)
    center_mask = np.all(coords == center[None, :], axis=1)
    if not np.any(center_mask):
        raise RuntimeError("Center point not found in loaded coordinate block.")

    center_flat_index = int(np.where(center_mask)[0][0])
    state0 = state[center_flat_index].copy()

    dx = coords - center[None, :]
    dz = state - state0[None, :]

    dx2 = np.sum(dx * dx, axis=1)
    dz2 = np.sum(dz * dz, axis=1)

    alpha = (lambda_factor * L_REF / zref) ** 2
    ds2 = dx2 + alpha * dz2

    order = np.argsort(ds2)

    k_values = [
        N_MARKERS, 96, 128, 192, 256, 384, 512, 768,
        1024, 1536, 2048, 3072, 4096, 6144, 8192,
        12288, 16384, 24576, 32768, 49152,
    ]
    k_values = [k for k in k_values if k <= len(order)]

    trials = []

    for k in k_values:
        candidate_idx = order[:k]
        candidate_points = coords[candidate_idx]

        selected_local = farthest_point_sample(candidate_points, N_MARKERS, seed_index=0)
        selected_idx = candidate_idx[selected_local]
        selected_points = coords[selected_idx]

        rms = pair_rms(selected_points)
        radial = np.sqrt(np.sum((selected_points - center[None, :]) ** 2, axis=1))
        selected_dz2 = dz2[selected_idx]
        selected_dx2 = dx2[selected_idx]
        selected_ds2 = ds2[selected_idx]

        trials.append({
            "k": int(k),
            "selected_idx": selected_idx,
            "rms_pair": float(rms),
            "mean_radius": float(np.mean(radial)),
            "max_radius": float(np.max(radial)),
            "mean_dx": float(np.mean(np.sqrt(selected_dx2))),
            "mean_dz": float(np.mean(np.sqrt(selected_dz2))),
            "mean_ds": float(np.mean(np.sqrt(selected_ds2))),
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

    selected_idx = best["selected_idx"]
    selected_points = coords[selected_idx]

    return {
        "lambda_factor": float(lambda_factor),
        "alpha": float(alpha),
        "selected_k": int(best["k"]),
        "rms_pair": float(best["rms_pair"]),
        "mean_radius": float(best["mean_radius"]),
        "max_radius": float(best["max_radius"]),
        "mean_dx": float(best["mean_dx"]),
        "mean_dz": float(best["mean_dz"]),
        "mean_ds": float(best["mean_ds"]),
        "selected_flat_indices_in_block": selected_idx.astype(np.int64),
        "selected_coords": selected_points.astype(np.float64),
        "trial_table": [{kk: vv for kk, vv in tr.items() if kk != "selected_idx"} for tr in trials],
    }


def plot_cloud_projections(coords: np.ndarray, selected: np.ndarray, suffix: str) -> None:
    center = CENTER.astype(np.float64)
    projections = [
        ("xy", 0, 1, "x", "y"),
        ("xz", 0, 2, "x", "z"),
        ("yz", 1, 2, "y", "z"),
    ]

    for name, a, b, xlabel, ylabel in projections:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.scatter(coords[:, a], coords[:, b], s=1, alpha=0.04, rasterized=True)
        ax.scatter(selected[:, a], selected[:, b], s=14)
        ax.scatter([center[a]], [center[b]], s=40, marker="x")
        ax.set_xlabel(f"{xlabel} [grid]")
        ax.set_ylabel(f"{ylabel} [grid]")
        ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()
        out = PLOT_DIR / f"cloud_selection_{suffix}_{name}.pdf"
        fig.savefig(out)
        plt.close(fig)


def normalize_vectors(vecs: np.ndarray, length: float) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1)
    out = np.zeros_like(vecs)
    mask = norms > 1e-14
    out[mask] = vecs[mask] / norms[mask, None] * length
    return out


def plot_cloud_3d(points: np.ndarray, vecs: np.ndarray, title: str, outfile: Path) -> None:
    fig = plt.figure(figsize=(7.0, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=24)

    ax.quiver(
        points[:, 0], points[:, 1], points[:, 2],
        vecs[:, 0], vecs[:, 1], vecs[:, 2],
        length=1.0,
        normalize=False,
        arrow_length_ratio=0.25,
        linewidths=0.8,
    )

    ax.scatter([CENTER[0]], [CENTER[1]], [CENTER[2]], s=50, marker="x")

    ax.set_xlabel("x [grid]")
    ax.set_ylabel("y [grid]")
    ax.set_zlabel("z [grid]")
    ax.set_title(title)
    ax.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / "smoke_select_central_cloud.log"
    summary_csv = OUT_DIR / "cloud_selection_summary.csv"

    time_indices = list_time_indices()

    lines = []
    lines.append("MHD_Pathlines central cloud selection smoke test")
    lines.append("=" * 80)
    lines.append(f"DATA_ROOT: {DATA_ROOT}")
    lines.append(f"U_FILE: {U_FILE}")
    lines.append(f"B_FILE: {B_FILE}")
    lines.append(f"TIME SNAPSHOTS: {len(time_indices)}")
    lines.append(f"FIRST/LAST TIMES: {time_indices[0]} ... {time_indices[-1]}")
    lines.append(f"CENTER: {CENTER.tolist()}")
    lines.append(f"CAND_HALF_WIDTH: {CAND_HALF_WIDTH}")
    lines.append(f"N_MARKERS: {N_MARKERS}")
    lines.append(f"TARGET_RMS_PAIR: {TARGET_RMS_PAIR}")
    lines.append(f"ACCEPTABLE_RMS_PAIR_RANGE: {ACCEPTABLE_RMS_PAIR_RANGE}")
    lines.append(f"L_REF: {L_REF}")
    lines.append(f"STATE_MODE: {STATE_MODE}")
    lines.append("")

    print("\n".join(lines))

    u, b, coords = load_central_block()
    state = build_state_vectors(u, b, STATE_MODE)
    zref_info = compute_zref(u, b)
    zref = zref_info["zref"]

    lines.append(f"Loaded central block u shape: {u.shape}")
    lines.append(f"Loaded central block b shape: {b.shape}")
    lines.append(f"Flattened candidate points: {coords.shape[0]}")
    lines.append(f"zref used (RMS-based): {zref:.8g}")
    lines.append(f"zref_rms_both:   {zref_info['zref_rms_both']:.8g}")
    lines.append(f"zref_rms_zplus:  {zref_info['zref_rms_zplus']:.8g}")
    lines.append(f"zref_rms_zminus: {zref_info['zref_rms_zminus']:.8g}")
    lines.append(f"uL:  {zref_info['uL']}")
    lines.append(f"bL:  {zref_info['bL']}")
    lines.append(f"zpL: {zref_info['zpL']}")
    lines.append(f"zmL: {zref_info['zmL']}")
    lines.append("")

    results = []
    for lam in LAMBDA_VALUES:
        res = select_cloud_for_lambda(coords, state, lam, zref)
        results.append(res)
        lines.append(
            f"lambda={lam}: alpha={res['alpha']:.8g}, "
            f"K={res['selected_k']}, rms_pair={res['rms_pair']:.4f}, "
            f"mean_radius={res['mean_radius']:.4f}, max_radius={res['max_radius']:.4f}, "
            f"mean_dz={res['mean_dz']:.4g}"
        )

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lambda_factor", "alpha", "selected_k", "rms_pair",
                "mean_radius", "max_radius", "mean_dx", "mean_dz", "mean_ds",
                "state_mode", "zref", "l_ref", "n_markers",
            ],
        )
        writer.writeheader()
        for res in results:
            writer.writerow({
                "lambda_factor": res["lambda_factor"],
                "alpha": res["alpha"],
                "selected_k": res["selected_k"],
                "rms_pair": res["rms_pair"],
                "mean_radius": res["mean_radius"],
                "max_radius": res["max_radius"],
                "mean_dx": res["mean_dx"],
                "mean_dz": res["mean_dz"],
                "mean_ds": res["mean_ds"],
                "state_mode": STATE_MODE,
                "zref": zref,
                "l_ref": L_REF,
                "n_markers": N_MARKERS,
            })

    lam1 = min(results, key=lambda r: abs(float(r["lambda_factor"]) - 1.0))
    selected_idx = lam1["selected_flat_indices_in_block"]
    selected_coords = lam1["selected_coords"]

    # Build local z+/z- on selected points for plotting.
    zp_all = (u + b).reshape(-1, 3)
    zm_all = (u - b).reshape(-1, 3)
    zp_sel = zp_all[selected_idx]
    zm_sel = zm_all[selected_idx]

    zp_plot = normalize_vectors(zp_sel, ARROW_LENGTH)
    zm_plot = normalize_vectors(zm_sel, ARROW_LENGTH)

    npz_path = OUT_DIR / "central_cloud_lambda1_both.npz"
    np.savez_compressed(
        npz_path,
        selected_coords=selected_coords,
        selected_flat_indices_in_block=selected_idx,
        center=CENTER.astype(np.float64),
        lambda_factor=float(lam1["lambda_factor"]),
        alpha=float(lam1["alpha"]),
        selected_k=int(lam1["selected_k"]),
        rms_pair=float(lam1["rms_pair"]),
        mean_radius=float(lam1["mean_radius"]),
        max_radius=float(lam1["max_radius"]),
        state_mode=STATE_MODE,
        zref=float(zref),
        l_ref=float(L_REF),
        n_markers=int(N_MARKERS),
        candidate_half_width=int(CAND_HALF_WIDTH),
        u_file=str(U_FILE),
        b_file=str(B_FILE),
        time_indices=np.array(time_indices, dtype=np.int64),
    )

    plot_cloud_projections(coords, selected_coords, "lambda1_both")

    plot_cloud_3d(
        selected_coords,
        zp_plot,
        "Selected cloud with local z+ directions",
        PLOT_DIR / "cloud_selection_lambda1_both_3d_zplus.pdf",
    )
    plot_cloud_3d(
        selected_coords,
        zm_plot,
        "Selected cloud with local z- directions",
        PLOT_DIR / "cloud_selection_lambda1_both_3d_zminus.pdf",
    )

    lines.append("")
    lines.append(f"Wrote summary CSV: {summary_csv}")
    lines.append(f"Wrote selected cloud: {npz_path}")
    lines.append(f"Wrote plots to: {PLOT_DIR}")
    lines.append("")

    log_text = "\n".join(lines)
    log_path.write_text(log_text)

    print("")
    print(log_text)
    print(f"Wrote log: {log_path}")


if __name__ == "__main__":
    main()