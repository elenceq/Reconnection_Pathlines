#!/usr/bin/env python3
"""
plot_intro_cloud_initial_final.py

MHD_Pathlines project.

Make a paper-quality two-panel figure:

    (a) initial disturbance cloud
    (b) final disturbance cloud

Corrected physical convention
-----------------------------
The magnetic-field arrows are cloud-averaged fields, not center fields.

For each cloud time:
    B_cloud(t) = average over disturbance markers of coarse-grained B(X_i(t), t).

The plotting basis is fixed once, using the initial cloud-averaged field.
Therefore the final cloud-averaged field can appear slanted in the same
coordinates. This avoids the previous artifact where each panel was rotated
so its own local field was vertical by construction.

Features
--------
- initial and final clouds shown in one common centered/rotated basis;
- faint covariance ellipsoid in each panel;
- red arrow = initial cloud-averaged magnetic field;
- green arrow = final cloud-averaged magnetic field;
- arrows are drawn as line + cone for sharp tips;
- x,y,z axes and numeric ticks are shown;
- final-panel length guides are defined using the final cloud-averaged field,
  not the ellipsoid axis.

Important physics
-----------------
The cloud is evolved by the cross-Elsasser field:
    z+ cloud: dX/dt = Z- = u - B
    z- cloud: dX/dt = Z+ = u + B

The colored arrows are magnetic-field reference directions sampled by the
cloud. They are not guide fields and not the advection field.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/MHD_Pathlines")
DATA_ROOT = Path("/home/idies/workspace/Storage/elenceq/mhd_work/jhtdb_mhd1024/elsasser_448_long_richardson_v1")
RUN_ID = "spatial_r20_c32_m128"

NPZ_PATH = PROJECT_ROOT / "outputs" / "cloud_ensemble_checks" / RUN_ID / "cloud_ensemble_evolution.npz"
B_DIR = DATA_ROOT / "raw_b_cubes"
PLOT_DIR = PROJECT_ROOT / "plots"

DEFAULT_FAMILY = "zplus"
VALID_THRESHOLD = 0.95
B_LOCAL_HALF_WIDTH = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["zplus", "zminus"], default=DEFAULT_FAMILY)
    parser.add_argument("--cloud-id", type=str, default="auto", help="'auto' or an integer cloud id")
    parser.add_argument("--out", type=str, default="intro_mhd_cloud_initial_final_3d_zplus.pdf")
    return parser.parse_args()


def sorted_npy_files(folder: Path) -> list[Path]:
    files = sorted(folder.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder}")
    return files


def local_box_mean_B(B: np.ndarray, center_xyz: np.ndarray, half_width: int) -> np.ndarray:
    nx, ny, nz, nc = B.shape
    if nc != 3:
        raise ValueError(f"Expected B shape (...,3), got {B.shape}")

    c = np.rint(center_xyz).astype(int)
    c = np.clip(c, 0, np.array([nx - 1, ny - 1, nz - 1]))

    x0 = max(c[0] - half_width, 0)
    x1 = min(c[0] + half_width + 1, nx)
    y0 = max(c[1] - half_width, 0)
    y1 = min(c[1] + half_width + 1, ny)
    z0 = max(c[2] - half_width, 0)
    z1 = min(c[2] + half_width + 1, nz)

    block = np.asarray(B[x0:x1, y0:y1, z0:z1, :], dtype=float)
    return np.mean(block.reshape(-1, 3), axis=0)


def cloud_averaged_B(bfile: Path, points_xyz: np.ndarray, half_width: int) -> np.ndarray:
    """
    Average coarse-grained B over all disturbance marker positions.

    This is the representative magnetic field sampled by the cloud, not
    the magnetic field at the cloud center.
    """
    B = np.load(bfile, mmap_mode="r")

    vals = []
    for p in points_xyz:
        if np.all(np.isfinite(p)):
            vals.append(local_box_mean_B(B, p, half_width))

    if len(vals) == 0:
        return np.array([np.nan, np.nan, np.nan], dtype=float)

    vals = np.asarray(vals, dtype=float)
    return np.nanmean(vals, axis=0)


def unit_vector(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if np.isfinite(n) and n > 0.0:
        return v / n
    if fallback is None:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return unit_vector(fallback)


def make_basis_from_bhat(bhat: np.ndarray) -> np.ndarray:
    """
    Return columns [e1, e2, e3], with e3 = bhat.

    This common plotting basis is fixed by the initial cloud-averaged field.
    """
    e3 = unit_vector(bhat)

    trial = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(trial, e3))) > 0.85:
        trial = np.array([1.0, 0.0, 0.0])

    e1 = np.cross(e3, trial)
    e1 = unit_vector(e1, fallback=np.array([1.0, 0.0, 0.0]))
    e2 = np.cross(e3, e1)
    e2 = unit_vector(e2, fallback=np.array([0.0, 1.0, 0.0]))

    return np.column_stack([e1, e2, e3])


def transform_to_basis(points: np.ndarray, center: np.ndarray, basis: np.ndarray) -> np.ndarray:
    q = points - center[None, :]
    return q @ basis


def vector_to_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return np.asarray(vec, dtype=float) @ basis


def robust_extent(points: np.ndarray, q: float = 0.98) -> float:
    p = points[np.all(np.isfinite(points), axis=1)]
    if p.size == 0:
        return np.nan
    r = np.linalg.norm(p, axis=1)
    return float(np.quantile(r, q))


def choose_cloud_id(data: np.lib.npyio.NpzFile, family: str, cloud_id_arg: str) -> int:
    if cloud_id_arg != "auto":
        return int(cloud_id_arg)

    lperp = np.asarray(data[f"{family}_lperp"], dtype=float)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)
    positions = np.asarray(data[f"{family}_positions"], dtype=float)
    initial_points = np.asarray(data["initial_points"], dtype=float)

    n_times, n_clouds = lperp.shape
    n_markers = initial_points.shape[1]

    valid = valid.reshape(n_times, n_clouds, n_markers)
    positions = positions.reshape(n_times, n_clouds, n_markers, 3)

    final_vf = np.mean(valid[-1], axis=1)
    good = np.isfinite(lperp[-1]) & (final_vf >= VALID_THRESHOLD)
    if not np.any(good):
        good = np.isfinite(lperp[-1])

    median_lperp = float(np.nanmedian(lperp[-1, good]))
    scores = np.full(n_clouds, np.inf, dtype=float)

    for c in np.where(good)[0]:
        p0 = initial_points[c]
        pf = positions[-1, c, valid[-1, c]]
        if pf.shape[0] < 10:
            continue

        c0 = np.nanmean(p0, axis=0)
        cf = np.nanmean(pf, axis=0)

        q0 = p0 - c0[None, :]
        qf = pf - cf[None, :]

        ext98 = robust_extent(qf, 0.98)
        ext100 = robust_extent(qf, 1.00)
        if not np.isfinite(ext98) or not np.isfinite(ext100) or ext98 <= 0.0:
            continue

        size_score = abs(float(lperp[-1, c]) - median_lperp) / max(median_lperp, 1.0)
        outlier_score = max(ext100 / ext98 - 1.0, 0.0)

        initial_ext = robust_extent(q0, 0.98)
        growth = ext98 / max(initial_ext, 1.0)
        growth_penalty = 0.0 if growth > 3.0 else (3.0 - growth) / 3.0

        scores[c] = size_score + 0.5 * outlier_score + 0.5 * growth_penalty

    return int(np.nanargmin(scores))


def covariance_ellipsoid(points: np.ndarray, q_frac: float = 0.85) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(points, dtype=float)
    C = np.cov(X.T)

    evals, evecs = np.linalg.eigh(C)
    evals = np.maximum(evals, 1e-12)

    Y = X @ evecs
    d2 = np.sum((Y ** 2) / evals[None, :], axis=1)
    scale = float(np.sqrt(np.quantile(d2, q_frac)))
    semi_axes = scale * np.sqrt(evals)

    return evecs, semi_axes


def plot_ellipsoid_wireframe(
    ax,
    center: np.ndarray,
    evecs: np.ndarray,
    semi_axes: np.ndarray,
    color: str = "0.5",
    alpha: float = 0.18,
    lw: float = 0.6,
) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 18)
    uu, vv = np.meshgrid(u, v)

    xs = semi_axes[0] * np.cos(uu) * np.sin(vv)
    ys = semi_axes[1] * np.sin(uu) * np.sin(vv)
    zs = semi_axes[2] * np.cos(vv)

    sph = np.stack([xs, ys, zs], axis=-1)
    shp = sph.shape
    pts = sph.reshape(-1, 3) @ evecs.T + center[None, :]
    X = pts[:, 0].reshape(shp[:2])
    Y = pts[:, 1].reshape(shp[:2])
    Z = pts[:, 2].reshape(shp[:2])

    ax.plot_wireframe(X, Y, Z, rstride=1, cstride=2, color=color, linewidth=lw, alpha=alpha)


def field_based_lengths(points: np.ndarray, bhat_plot: np.ndarray) -> Tuple[float, float]:
    """
    Field-based RMS lengths in the displayed common basis.

    l_parallel^2 = <(q dot bhat)^2>
    l_perp^2     = <|q - (q dot bhat)bhat|^2>
    """
    b = unit_vector(bhat_plot)
    qpar = points @ b
    qperp = points - qpar[:, None] * b[None, :]

    lpar = float(np.sqrt(np.mean(qpar**2)))
    lperp = float(np.sqrt(np.mean(np.sum(qperp**2, axis=1))))

    return lperp, lpar


def common_limit(*arrays: np.ndarray) -> float:
    pts = np.vstack(arrays)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.size == 0:
        return 1.0
    absvals = np.abs(pts.reshape(-1))
    lim = float(np.quantile(absvals, 0.995))
    return max(1.20 * lim, 20.0)


def set_limits(ax, lim: float) -> None:
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))


def set_ticks(ax, lim: float) -> None:
    tick_max = int(10 * np.ceil((0.72 * lim) / 10.0))
    tick_max = max(tick_max, 10)
    ticks = np.linspace(-tick_max, tick_max, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)


def clean_3d_axes(ax) -> None:
    ax.set_xlabel(r"$x$", fontsize=9, labelpad=-2)
    ax.set_ylabel(r"$y$", fontsize=9, labelpad=-2)
    ax.set_zlabel(r"$z$", fontsize=9, labelpad=-1)

    ax.tick_params(axis="x", labelsize=7, pad=-1)
    ax.tick_params(axis="y", labelsize=7, pad=-1)
    ax.tick_params(axis="z", labelsize=7, pad=-1)

    ax.grid(True, linewidth=0.28, alpha=0.22)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
            axis.pane.set_edgecolor((0.82, 0.82, 0.82, 1.0))
        except Exception:
            pass


def perpendicular_basis_to_vector(bhat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    b = unit_vector(bhat)
    trial = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(trial, b))) > 0.85:
        trial = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(b, trial)
    e1 = unit_vector(e1, fallback=np.array([1.0, 0.0, 0.0]))
    e2 = np.cross(b, e1)
    e2 = unit_vector(e2, fallback=np.array([0.0, 1.0, 0.0]))
    return e1, e2


def add_arrow_cone(ax, direction: np.ndarray, lim: float, color: str) -> None:
    """
    Draw a sharp 3D arrow from the origin along an arbitrary direction
    using a shaft line plus a cone.
    """
    d = unit_vector(direction)

    shaft_start = -0.18 * lim * d
    shaft_end = 0.42 * lim * d
    tip = 0.70 * lim * d

    ax.plot(
        [shaft_start[0], shaft_end[0]],
        [shaft_start[1], shaft_end[1]],
        [shaft_start[2], shaft_end[2]],
        color=color,
        linewidth=2.7,
        solid_capstyle="round",
        zorder=10,
    )

    e1, e2 = perpendicular_basis_to_vector(d)

    theta = np.linspace(0.0, 2.0 * np.pi, 40)
    s = np.linspace(0.0, 1.0, 14)
    tt, ss = np.meshgrid(theta, s)

    cone_radius = 0.060 * lim
    base = shaft_end
    axis_vec = tip - base

    rr = cone_radius * (1.0 - ss)
    pts = (
        base[None, None, :]
        + ss[:, :, None] * axis_vec[None, None, :]
        + rr[:, :, None] * np.cos(tt)[:, :, None] * e1[None, None, :]
        + rr[:, :, None] * np.sin(tt)[:, :, None] * e2[None, None, :]
    )

    ax.plot_surface(
        pts[:, :, 0],
        pts[:, :, 1],
        pts[:, :, 2],
        color=color,
        linewidth=0.0,
        antialiased=True,
        shade=True,
        alpha=1.0,
        zorder=11,
    )


def add_length_guides_final_panel(ax, points: np.ndarray, bhat_plot: np.ndarray) -> None:
    b = unit_vector(bhat_plot)
    eperp, _ = perpendicular_basis_to_vector(b)

    lperp, lpar = field_based_lengths(points, b)

    p1 = -lpar * b
    p2 = lpar * b
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        [p1[2], p2[2]],
        color="black",
        linewidth=1.7,
        alpha=0.9,
    )
    pt = 1.10 * lpar * b
    ax.text(
        pt[0], pt[1], pt[2],
        r"$\ell_{\parallel}$",
        fontsize=9,
        ha="center",
        va="bottom",
        color="black",
    )

    q1 = -lperp * eperp
    q2 = lperp * eperp
    ax.plot(
        [q1[0], q2[0]],
        [q1[1], q2[1]],
        [q1[2], q2[2]],
        color="black",
        linewidth=1.7,
        alpha=0.9,
    )
    qt = 1.08 * lperp * eperp
    ax.text(
        qt[0], qt[1], qt[2],
        r"$\ell_{\perp}$",
        fontsize=9,
        ha="left",
        va="center",
        color="black",
    )


def plot_panel(
    ax,
    pts: np.ndarray,
    lim: float,
    panel_label: str,
    point_color: str,
    arrow_color: str,
    b_arrow: np.ndarray,
    draw_guides: bool = False,
) -> None:
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        s=14,
        alpha=0.88,
        color=point_color,
        edgecolors="none",
        depthshade=True,
    )

    evecs, semi_axes = covariance_ellipsoid(pts, q_frac=0.85)
    plot_ellipsoid_wireframe(ax, np.zeros(3), evecs, semi_axes, color="0.45", alpha=0.20, lw=0.7)

    add_arrow_cone(ax, b_arrow, lim, color=arrow_color)

    if draw_guides:
        add_length_guides_final_panel(ax, pts, b_arrow)

    ax.text2D(
        0.04,
        0.94,
        panel_label,
        transform=ax.transAxes,
        fontsize=10,
    )

    set_limits(ax, lim)
    set_ticks(ax, lim)
    clean_3d_axes(ax)
    ax.view_init(elev=22, azim=-48)


def main() -> None:
    args = parse_args()

    if not NPZ_PATH.exists():
        raise FileNotFoundError(f"Missing ensemble file: {NPZ_PATH}")
    if not B_DIR.exists():
        raise FileNotFoundError(f"Missing B directory: {B_DIR}")

    data = np.load(NPZ_PATH, allow_pickle=False)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    family = args.family
    cloud_id = choose_cloud_id(data, family, args.cloud_id)

    initial_points = np.asarray(data["initial_points"], dtype=float)
    positions = np.asarray(data[f"{family}_positions"], dtype=float)
    valid = np.asarray(data[f"{family}_valid"], dtype=bool)

    n_times = positions.shape[0]
    n_clouds = initial_points.shape[0]
    n_markers = initial_points.shape[1]

    positions = positions.reshape(n_times, n_clouds, n_markers, 3)
    valid = valid.reshape(n_times, n_clouds, n_markers)

    p0 = initial_points[cloud_id]
    pf_all = positions[-1, cloud_id]
    vf = valid[-1, cloud_id]
    pf = pf_all[vf]

    c0 = np.nanmean(p0, axis=0)
    cf = np.nanmean(pf, axis=0)

    bfiles = sorted_npy_files(B_DIR)

    b0_cloud = cloud_averaged_B(bfiles[0], p0, B_LOCAL_HALF_WIDTH)
    bf_cloud = cloud_averaged_B(bfiles[-1], pf, B_LOCAL_HALF_WIDTH)

    # Common basis fixed by the initial cloud-averaged field.
    basis = make_basis_from_bhat(b0_cloud)

    q0 = transform_to_basis(p0, c0, basis)
    qf = transform_to_basis(pf, cf, basis)

    b0_plot = unit_vector(vector_to_basis(b0_cloud, basis))
    bf_plot = unit_vector(vector_to_basis(bf_cloud, basis))

    lim = common_limit(q0, qf)

    fig = plt.figure(figsize=(7.6, 4.1))

    ax0 = fig.add_subplot(121, projection="3d")
    plot_panel(
        ax0,
        q0,
        lim,
        "(a)",
        point_color="0.25",
        arrow_color="crimson",
        b_arrow=b0_plot,
        draw_guides=False,
    )

    ax1 = fig.add_subplot(122, projection="3d")
    plot_panel(
        ax1,
        qf,
        lim,
        "(b)",
        point_color="tab:blue",
        arrow_color="forestgreen",
        b_arrow=bf_plot,
        draw_guides=True,
    )

    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.08, top=0.97, wspace=0.02)

    out_path = PLOT_DIR / args.out
    fig.savefig(out_path)
    plt.close(fig)

    print(f"Wrote: {out_path}")
    print(f"family={family}, cloud_id={cloud_id}, final_valid_fraction={np.mean(vf):.4f}")
    print("Initial arrow: cloud-averaged magnetic field over initial markers (red).")
    print("Final arrow: cloud-averaged magnetic field over final valid markers (green).")
    print("Common plotting basis fixed by initial cloud-averaged magnetic field.")
    print("Final guide segments use final cloud-averaged field direction.")
    print("The cloud itself is evolved by the cross-Elsasser field, not by the arrows.")


if __name__ == "__main__":
    main()