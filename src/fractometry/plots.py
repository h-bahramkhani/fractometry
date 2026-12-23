# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""
fractometry.plots - figure builders shared by the GUI and the PDF report.
Every function takes a matplotlib Figure (no pyplot needed, so it also works headless).
"""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter
from mpl_toolkits.mplot3d import Axes3D

from . import core as fc

_REGISTER_3D = Axes3D  # importing Axes3D registers the '3d' projection


HEIGHT_CMAP = "viridis"  # one perceptually uniform, colour-blind safe map for every height display


def _point_colors(ori, idx, color_mode):
    if color_mode == "Photo colour" and ori.colors is not None:
        return np.asarray(ori.colors)[idx] / 255.0
    z = ori.L[idx, 2]
    lo, hi = np.percentile(ori.L[:, 2], [1, 99])
    return colormaps[HEIGHT_CMAP](np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1))


def _height_colorbar(fig, ax, lo_mm, hi_mm):
    m = ScalarMappable(norm=Normalize(vmin=lo_mm, vmax=hi_mm), cmap=HEIGHT_CMAP)
    m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("Relief height (mm)", fontsize=9)
    cb.ax.tick_params(labelsize=8)


DETAIL_CELLS = {
    "Low": 110,
    "Medium": 190,
    "High": 280,
}  # grid cells along the longest side of the surface


def _surface_grid(ori, max_cells=190):
    """Regular height grid (display resolution) of the fracture in its profile frame. Returns u, v, Z (mm), rgb, dx."""
    Lmm = ori.L * 10.0
    lo, hi = np.percentile(Lmm[:, :2], [0.5, 99.5], axis=0)
    dx = max(float((hi - lo).max()) / max_cells, 0.2)
    u, v, Z, rgb = fc.grid_surface(Lmm, dx, 0.0, ori.colors)
    ok = np.isfinite(Z)
    if ok.sum() > 100:  # very light display-only smoothing (analysis uses the raw grid)
        w = gaussian_filter(ok.astype(float), 0.6)
        Zs = gaussian_filter(np.where(ok, Z, 0.0), 0.6) / np.maximum(w, 1e-9)
        Z = np.where(ok, Zs, np.nan)
    return u, v, Z, rgb, dx


def plot_3d(
    fig,
    ori,
    leveled=False,
    mode="Surface",
    color_mode="Height",
    vexag=2.0,
    detail="Medium",
    max_pts=30000,
    light_pts=2500,
    seed=0,
):
    """3D view. mode: 'Surface' (shaded height grid, photo or height colours) or 'Point Cloud'.
    Returns {"ax", "full": [artists], "light": [artists], "aspect"}; the 'light' artists are a cheap stand-in the GUI
    shows while the user rotates or zooms."""
    fig.clear()
    ax = fig.add_subplot(111, projection="3d")
    full, light = [], []
    aspect = (1.0, 1.0, 1.0)

    if mode == "Surface" and len(ori.L) > 200:
        u, v, Z, rgb, dx = _surface_grid(ori, DETAIL_CELLS.get(detail, 190))
        U, V = np.meshgrid(u / 10.0, v / 10.0)  # cm
        valid = np.isfinite(Z)
        Zc = np.where(valid, Z, np.nanmean(Z)) / 10.0  # cm
        if leveled:
            XW, YW, ZW = U, V, Zc
        else:  # back into the (X, Y, up) reference frame
            Mw = np.stack([ori.X, ori.Y, ori.up], axis=1)
            a, b, nv = ori.u_rot @ Mw, ori.v_rot @ Mw, ori.n @ Mw
            XW = U * a[0] + V * b[0] + Zc * nv[0]
            YW = U * a[1] + V * b[1] + Zc * nv[1]
            ZW = U * a[2] + V * b[2] + Zc * nv[2]
        if color_mode == "Photo colour" and rgb is not None:
            base = np.nan_to_num(rgb, nan=0.6)
        else:
            lo, hi = np.nanpercentile(Z, [1, 99])
            base = colormaps[HEIGHT_CMAP](
                np.clip((np.where(valid, Z, lo) - lo) / max(hi - lo, 1e-9), 0, 1)
            )[..., :3]
        shaded = LightSource(azdeg=315, altdeg=45).shade_rgb(
            base,
            np.where(valid, Z, np.nanmean(Z)),
            fraction=0.7,
            blend_mode="soft",
            vert_exag=1.5,
            dx=dx,
            dy=dx,
        )
        fcol = np.dstack(
            [np.clip(shaded[..., :3], 0, 1), valid.astype(float)]
        )  # holes become transparent
        light_stride = max(1, int(round(max(Z.shape) / 70.0)))  # coarse stand-in while rotating
        for stride, bucket in ((1, full), (light_stride, light)):
            bucket.append(
                ax.plot_surface(
                    XW,
                    YW,
                    ZW,
                    facecolors=fcol,
                    rstride=stride,
                    cstride=stride,
                    linewidth=0,
                    antialiased=False,
                    shade=False,
                )
            )
        pts_x, pts_y, pts_z = XW[valid], YW[valid], ZW[valid]
        lo3, hi3 = np.percentile(np.c_[pts_x, pts_y, pts_z], [0.5, 99.5], axis=0)
        mid, rng3 = (lo3 + hi3) / 2, np.maximum(hi3 - lo3, 1e-3)
        ax.set_xlim(mid[0] - rng3[0] / 2, mid[0] + rng3[0] / 2)
        ax.set_ylim(mid[1] - rng3[1] / 2, mid[1] + rng3[1] / 2)
        ax.set_zlim(mid[2] - rng3[2] / 2, mid[2] + rng3[2] / 2)
        zr = rng3[2] * (vexag if leveled else 1.0)
        aspect = (
            float(rng3[0]),
            float(rng3[1]),
            float(min(zr, max(rng3[0], rng3[1]) * 0.7)) if leveled else float(zr),
        )
        ax.set_box_aspect(aspect)
        if color_mode != "Photo colour" or rgb is None:
            _height_colorbar(fig, ax, float(lo), float(hi))
    else:
        rng = np.random.default_rng(seed)
        P = ori.L if leveled else ori.world()
        n = len(P)
        idx = rng.choice(n, min(max_pts, n), replace=False)
        full.append(
            ax.scatter(
                P[idx, 0],
                P[idx, 1],
                P[idx, 2],
                c=_point_colors(ori, idx, color_mode),
                s=2,
                depthshade=False,
                linewidths=0,
            )
        )
        idx = rng.choice(n, min(light_pts, n), replace=False)
        light.append(
            ax.scatter(
                P[idx, 0],
                P[idx, 1],
                P[idx, 2],
                c=_point_colors(ori, idx, color_mode),
                s=4,
                depthshade=False,
                linewidths=0,
            )
        )
        if color_mode != "Photo colour" or ori.colors is None:
            zlo, zhi = np.percentile(ori.L[:, 2] * 10.0, [1, 99])
            _height_colorbar(fig, ax, float(zlo), float(zhi))
        lo3, hi3 = np.percentile(P, [1, 99], axis=0)
        mid, r = (lo3 + hi3) / 2, max((hi3 - lo3).max() / 2, 1e-3)
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        ax.set_zlim(mid[2] - r, mid[2] + r)

    if leveled:
        lab = ("u: shear direction (cm)", "v: perpendicular (cm)", "height (cm)")
    elif ori.referenced:
        lab = ("X: ruler axis (cm)", "Y (cm)", "Up (cm)")
    else:
        lab = ("X (cm)", "Y (cm)", "toward camera (cm)")
    ax.set_xlabel(lab[0])
    ax.set_ylabel(lab[1])
    ax.set_zlabel(lab[2])
    ax.zaxis.set_major_locator(
        MaxNLocator(4)
    )  # a thin, leveled relief would otherwise get crowded z labels
    note = f", relief x{vexag:g}" if (leveled and mode == "Surface") else ""
    ax.set_title(
        f"Fracture surface ({'leveled' if leveled else 'reference frame'}{note}) | "
        f"{'dip' if ori.referenced else 'tilt'} {ori.dip_deg:.1f} deg",
        fontsize=10,
    )
    return {"ax": ax, "full": full, "light": light, "aspect": aspect}


def plot_profiles(fig, ana):
    fig.clear()
    allp = ana.shear_profiles + ana.perp_profiles
    step = 1.3 * max([np.ptp(p.z) for p in allp] + [0.5]) if allp else 1.0
    for k, (profs, title) in enumerate(
        (
            (ana.shear_profiles, "Sections along the shear direction (u)"),
            (ana.perp_profiles, "Sections perpendicular to shear (v)"),
        )
    ):
        ax = fig.add_subplot(2, 1, k + 1)
        for i, p in enumerate(profs):
            ax.plot(
                p.x - p.x[0],
                p.z + i * step,
                lw=0.9,
                label=f"S{p.index} @ {p.offset_mm:.0f} mm | JRC "
                + (">20" if p.JRC_YV_raw > 20.0 else f"{int(np.floor(p.JRC_YV + 0.5))}"),
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Distance (mm)")
        ax.set_ylabel("Height + offset (mm)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.4, ls="--")
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()


def plot_jrc(fig, ana):
    fig.clear()
    ax = fig.add_subplot(111)
    rows = ana.profile_table
    if not rows:
        return
    x = np.arange(len(rows))
    series = [
        ("JRC_TC", "JRC_TC_raw", "Tse & Cruden", "#4c78a8"),
        ("JRC_YV", "JRC_YV_raw", "Yu & Vayssade", "#f58518"),
    ]
    if any(np.isfinite(r["JRC_TG"]) for r in rows):
        series.append(("JRC_TG", "JRC_TG_raw", "Tatone & Grasselli", "#54a24b"))
    w = 0.8 / len(series)
    for k, (key, rawkey, label, color) in enumerate(series):
        offs = (k - (len(series) - 1) / 2) * w
        vals = [r[key] if np.isfinite(r[key]) else 0.0 for r in rows]
        bars = ax.bar(x + offs, vals, w, label=label, color=color)
        for bar, r in zip(bars, rows):
            if r[rawkey] > 20.0:  # saturated: beyond the range of the correlation
                bar.set_hatch("///")
                bar.set_edgecolor("white")
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    20.2,
                    ">20",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    for d, col in (("Shear", "#1f3b73"), ("Perp", "#a04000")):
        sm = ana.summary.get(d)
        idx = [i for i, r in enumerate(rows) if r["direction"] == d]
        if sm and idx:
            ax.hlines(
                sm["JRC_YV"],
                min(idx) - 0.5,
                max(idx) + 0.5,
                colors=col,
                linestyles="--",
                lw=1.5,
                label=f"{d} mean (Y&V) = "
                + (">20" if sm["JRC_YV_raw"] > 20.0 else f"{int(np.floor(sm['JRC_YV'] + 0.5))}"),
            )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r['direction'][0]}{r['index']}{'*' if r['short'] else ''}" for r in rows]
    )
    ax.set_ylabel("JRC")
    ax.set_ylim(0, 21.5)
    ax.set_title(
        "JRC per profile (D = dip, S = strike; * = shorter than window; hatched = beyond JRC 20)",
        fontsize=10,
    )
    ax.grid(axis="y", alpha=0.4)
    handles, labels = ax.get_legend_handles_labels()
    if any(r[k] > 20.0 for r in rows for k in ("JRC_TC_raw", "JRC_YV_raw", "JRC_TG_raw")):
        handles.append(Patch(facecolor="white", edgecolor="#555555", hatch="///"))
        labels.append("hatched: beyond the JRC scale (>20), bar capped at 20")
    ax.legend(
        handles,
        labels,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
        frameon=False,
    )  # below the axes, so that no bar is covered
    fig.tight_layout()


def plot_stats(fig, ana, opts=None):
    """Height / angle histograms (bin width or count and y-axis from opts), CDF and box plot."""
    fig.clear()
    s = ana.summary
    if not s["Shear"] or not s["Perp"]:
        return
    o = {**fc.HIST_DEFAULTS, **(opts or {})}
    tabs = fc.histogram_tables(ana, o)
    ax = fig.subplots(2, 2)
    c = {"Shear": "royalblue", "Perp": "darkorange"}
    ylab = {"Density": "Density", "Percent": "Frequency (%)", "Count": "Count"}.get(
        o["y"], "Density"
    )
    for (name, ttl), axx in (
        (("Height (mm)", "Asperity height"), ax[0, 0]),
        (("Angle (deg)", "Local asperity angle"), ax[0, 1]),
    ):
        tb = tabs[name]
        e = tb["edges"]
        wd = np.diff(e)
        for d in c:
            axx.bar(
                e[:-1],
                fc.hist_y(tb["counts"][d], tb["n"][d], wd, o["y"]),
                width=wd,
                align="edge",
                alpha=0.6,
                color=c[d],
                label=d,
            )
        axx.set_title(
            f"{ttl} ({name.split('(')[1][:-1]}): {len(wd)} bins of {wd.mean():.3g}", fontsize=9
        )
        axx.set_ylabel(ylab)
    for k in c:
        a_ = np.sort(np.abs(s[k]["angles"]))
        ax[1, 0].plot(a_, np.linspace(0, 100, len(a_)), color=c[k], lw=2, label=k)
    ax[1, 0].set_title("CDF of |angle|", fontsize=10)
    ax[1, 0].set_xlabel("|i| (deg)")
    ax[1, 0].set_ylabel("%")
    ax[1, 1].boxplot([np.abs(s["Shear"]["angles"]), np.abs(s["Perp"]["angles"])], patch_artist=True)
    ax[1, 1].set_xticklabels(["Shear", "Perp"])
    ax[1, 1].set_title("|angle| anisotropy", fontsize=10)
    for a_ in ax.ravel():
        a_.grid(alpha=0.4)
    for a_ in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a_.legend(fontsize=8)
    fig.tight_layout()


def plot_stats_table(fig, ana):
    """A page with the statistics table of both directions (used by the PDF report)."""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    rows = []
    for label, a, b, dec in fc.stats_table(ana):
        rows.append([label] + ["-" if v is None else f"{float(v):.{dec}f}" for v in (a, b)])
    tb = ax.table(
        cellText=rows,
        colLabels=["Parameter", "Along shear", "Perpendicular   "],
        loc="upper center",
        cellLoc="center",
        colWidths=[0.45, 0.25, 0.25],
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.35)
    ax.set_title("Statistics of the profiles", fontsize=10)


def _profile_lines(ax, ana):
    for p in ana.shear_profiles:
        ax.plot([p.x[0], p.x[-1]], [p.offset_mm] * 2, "k--", lw=0.7)
    for p in ana.perp_profiles:
        ax.plot([p.offset_mm] * 2, [p.x[0], p.x[-1]], "k:", lw=0.7)


def plot_map(fig, ana):
    fig.clear()
    ax = fig.add_subplot(1, 2, 1)
    dx = ana.params.dx_mm
    ext = [ana.u[0] - dx / 2, ana.u[-1] + dx / 2, ana.v[0] - dx / 2, ana.v[-1] + dx / 2]
    ok = np.isfinite(ana.Z)
    zf = np.where(ok, ana.Z, np.nanmean(ana.Z))
    lo, hi = np.nanpercentile(ana.Z, [1, 99])
    cmap = colormaps["viridis"]
    rgb = LightSource(azdeg=315, altdeg=45).shade(
        zf, cmap=cmap, vert_exag=1.5, dx=dx, dy=dx, blend_mode="soft", vmin=lo, vmax=hi
    )
    rgb[~ok] = 1.0
    ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
    m = ScalarMappable(norm=Normalize(vmin=lo, vmax=hi), cmap=cmap)  # colour bar only
    _profile_lines(ax, ana)
    ax.set_aspect("equal")
    ax.set_xlabel("u: shear direction (mm)")
    ax.set_ylabel("v: perpendicular (mm)")
    ax.set_title("Height map (mm)", fontsize=10)
    fig.colorbar(m, ax=ax, shrink=0.7)
    pa = fig.add_subplot(1, 2, 2, projection="polar")
    th = np.radians(np.r_[ana.rose_phi, ana.rose_phi + 180])
    z = np.r_[ana.rose_z2, ana.rose_z2]
    pa.plot(np.r_[th, th[:1]], np.r_[z, z[:1]], "o-")
    pa.set_title("Z2 by direction (0 = shear direction)", fontsize=10)
    fig.tight_layout()


def plot_ortho(fig, ana):
    """True-colour orthophoto in the FIXED (down-dip / strike) frame with the profile lines and the shear arrow.
    Turning the shear offset rotates the lines and the arrow over the unchanged picture."""
    fig.clear()
    ax = fig.add_subplot(111)
    base = ana.ortho_base is not None
    img = ana.ortho_base if base else ana.ortho
    if img is None:
        ax.text(0.5, 0.5, "No colour data", ha="center")
        return
    u, v = (ana.base_u, ana.base_v) if base else (ana.u, ana.v)
    dx = float(u[1] - u[0])
    ax.imshow(
        np.nan_to_num(img, nan=1.0),
        origin="lower",
        interpolation="bilinear",
        extent=[u[0] - dx / 2, u[-1] + dx / 2, v[0] - dx / 2, v[-1] + dx / 2],
    )
    th = np.radians(ana.theta_deg) if base else 0.0
    c, s_ = np.cos(th), np.sin(th)
    to_base = lambda uu, vv: (
        c * uu - s_ * vv,
        s_ * uu + c * vv,
    )  # analysis frame -> displayed frame  # noqa: E731
    for p in ana.shear_profiles:
        (x0, y0), (x1, y1) = to_base(p.x[0], p.offset_mm), to_base(p.x[-1], p.offset_mm)
        ax.plot([x0, x1], [y0, y1], color="#00e5ff", lw=1)
        ax.text(x0, y0, f"S{p.index}", color="#00e5ff", fontsize=7, va="bottom")
    for p in ana.perp_profiles:
        (x0, y0), (x1, y1) = to_base(p.offset_mm, p.x[0]), to_base(p.offset_mm, p.x[-1])
        ax.plot([x0, x1], [y0, y1], color="#ffea00", lw=1)
        ax.text(x0, y0, f"P{p.index}", color="#ffea00", fontsize=7, ha="left")
    cx, cy = (u[0] + u[-1]) / 2, (v[0] + v[-1]) / 2
    ln = 0.38 * min(u[-1] - u[0], v[-1] - v[0])
    ax.annotate(
        "",
        xy=(cx + ln * c, cy + ln * s_),
        xytext=(cx - ln * c, cy - ln * s_),
        arrowprops=dict(arrowstyle="-|>", color="#ff1744", lw=2.5),
    )
    ax.text(
        cx + ln * c, cy + ln * s_, " shear direction", color="#ff1744", fontsize=8, weight="bold"
    )
    ax.set_aspect("equal")
    ax.set_xlabel("down-dip direction (mm)" if base else "u: shear direction (mm)")
    ax.set_ylabel("strike direction (mm)" if base else "v: perpendicular (mm)")
    ax.set_title(
        f"Orthophoto (true colour) | shear direction {np.degrees(th):+.1f} deg from down-dip "
        "(S = along shear, P = perpendicular)",
        fontsize=9,
    )
    fig.tight_layout()
