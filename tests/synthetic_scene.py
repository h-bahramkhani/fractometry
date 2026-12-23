# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Synthetic photo pair with known answers, used by the tests (and by the GUI smoke test).

A rough tilted plane (known relief, dip 40 deg, dip direction 60 deg from the ruler axis) lies over a
horizontal textured table. Two pinhole-camera views are rendered; the pipeline must recover scale, true dip /
dip direction, the shear direction and the roughness statistics.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from fractometry import core as fc

W, H = 1800, 1200
F35 = 26.0
F_PX = F35 * np.hypot(W, H) / fc.DIAG_35MM
K = np.array([[F_PX, 0, W / 2], [0, F_PX, H / 2], [0, 0, 1.0]])
DIP, AZ = 40.0, 60.0  # truth
RQ_MM = 0.7  # target relief
RES = 0.01  # cm per relief-grid cell (0.1 mm)
HALF = 7.0  # cm half-size of the relief grid


def unit(v):
    return v / np.linalg.norm(v)


def look_at(C, T):
    z = unit(T - C)
    x = unit(np.cross(z, [0, 0, 1.0]))
    y = np.cross(z, x)
    return np.stack([x, y, z])  # world -> camera rotation (rows)


def make_relief(rng):
    n = int(2 * HALF / RES)
    coarse = gaussian_filter(rng.standard_normal((n, n)), 25)
    fine = gaussian_filter(rng.standard_normal((n, n)), 6)
    h = coarse / coarse.std() + 0.35 * fine / fine.std()
    h = (h - h.mean()) / h.std() * (RQ_MM / 10.0)  # cm
    tex = gaussian_filter(rng.standard_normal((n, n)), 3)
    tex = (tex - tex.min()) / np.ptp(tex)
    return h, tex


def render(C, T, relief, tex, table_tex, plane):
    R = look_at(C, T)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    d_c = np.stack([(uu - W / 2) / F_PX, (vv - H / 2) / F_PX, np.ones_like(uu, float)], -1)
    d = d_c @ R  # camera -> world (R rows are camera axes)
    P0, e1, e2, n = plane
    # table z = 0
    t_tab = -C[2] / d[..., 2]
    Pt = C + t_tab[..., None] * d
    img = 255 * map_coordinates(
        table_tex, [(Pt[..., 1] + 40) / 0.05, (Pt[..., 0] + 40) / 0.05], order=1, mode="nearest"
    )
    tmin = t_tab.copy()
    # relief plane (fixed-point iteration)
    hgt = np.zeros_like(t_tab)
    for _ in range(10):
        t = ((P0 + hgt[..., None] * n - C) @ n) / (d @ n)
        P = C + t[..., None] * d
        x = (P - P0) @ e1
        y = (P - P0) @ e2
        gi = (y + HALF) / RES
        gj = (x + HALF) / RES
        hgt = map_coordinates(relief, [gi, gj], order=1, mode="nearest")
    inside = (np.abs(x) < HALF - 0.2) & (np.abs(y) < HALF - 0.2) & (t < tmin) & (t > 0)
    tv = map_coordinates(tex, [gi, gj], order=1, mode="nearest")
    img = np.where(inside, 40 + 190 * tv, img)
    img = img + np.random.default_rng(5).normal(0, 1.5, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), inside


def project(C, T, X):
    R = look_at(C, T)
    pc = (np.atleast_2d(X) - C) @ R.T
    uv = (pc[:, :2] / pc[:, 2:3]) * F_PX + [W / 2, H / 2]
    return uv


def build_scene(variant_arg="both", roi_half=(5.0, 5.0), roi_rot=0.0):
    """Render the two synthetic photos and return everything needed to run the pipeline (also used by the GUI smoke test)."""
    rng = np.random.default_rng(1)
    relief, tex = make_relief(rng)
    table_tex = gaussian_filter(rng.standard_normal((1600, 1600)), 1.2)
    table_tex = (table_tex - table_tex.min()) / np.ptp(table_tex)

    a, d = np.radians(DIP), np.array([np.cos(np.radians(AZ)), -np.sin(np.radians(AZ)), 0.0])
    n = np.sin(a) * d + np.array([0, 0, np.cos(a)])
    e1 = np.cos(a) * d + np.array([0, 0, -np.sin(a)])  # down-dip
    e2 = np.cross(n, e1)
    P0 = np.array([0, 0, 5.0])
    plane = (P0, e1, e2, n)

    T = np.array([0, 0, 4.0])
    C1 = np.array([0, -25.0, 27.0])
    th = np.radians(12)
    if variant_arg.startswith("vertical"):
        # camera moves UP/DOWN in the frame: orbit about the camera-1 x axis (vertical stereo)
        ax = look_at(C1, T)[0]
        K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rz = np.eye(3) + np.sin(th) * K_ + (1 - np.cos(th)) * (K_ @ K_)
    else:
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    C2 = T + Rz @ (C1 - T)
    img1, ins1 = render(C1, T, relief, tex, table_tex, plane)
    img2, _ = render(C2, T, relief, tex, table_tex, plane)

    # masks in image 1
    rr = np.radians(
        roi_rot
    )  # ROI = rectangle (half sizes in cm) rotated CCW from down-dip (e1) towards strike (e2)
    pts_plane = np.array(
        [
            [
                sx * roi_half[0] * np.cos(rr) - sy * roi_half[1] * np.sin(rr),
                sx * roi_half[0] * np.sin(rr) + sy * roi_half[1] * np.cos(rr),
            ]
            for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
    )
    corners = P0 + pts_plane[:, :1] * e1 + pts_plane[:, 1:] * e2
    fr_pts = project(C1, T, corners)
    tab = np.array([[-14, -14, 0], [14, -14, 0], [14, -8, 0], [-14, -8, 0]], float)
    ref_pts = project(C1, T, tab)
    A, B = np.array([-12.0, -12.5, 0]), np.array([12.0, -12.5, 0])
    L_CM = 24.0
    r1 = project(C1, T, np.array([A, B]))
    r2 = project(C2, T, np.array([A, B]))
    r1 += rng.normal(0, 0.3, r1.shape)
    r2 += rng.normal(0, 0.3, r2.shape)
    print("ruler px img1:", r1.round(0).tolist())

    variant = variant_arg.replace("vertical", "both")  # both | none | shift (| vertical)
    if variant == "none":
        r2 = None
    elif variant == "shift":  # wrong ticks in image 2
        r2 = project(C2, T, np.array([A + [3.0, 0, 0], B + [3.0, 0, 0]]))
    return dict(
        img1=img1, img2=img2, fr_pts=fr_pts, ref_pts=ref_pts, r1=r1, r2=r2, L_CM=L_CM, relief=relief
    )


def truth_analysis(S, params=None):
    """Roughness analysis of the exact relief (no photogrammetry) for comparison with the reconstruction."""
    g = np.arange(-5, 5, RES)
    GX, GY = np.meshgrid(g, g)
    hz = map_coordinates(S["relief"], [(GY + HALF) / RES, (GX + HALF) / RES], order=1)
    return fc.analyze(
        np.c_[GX.ravel(), GY.ravel(), hz.ravel()],
        params or fc.AnalysisParams(dx_mm=0.5, n_sections=5),
    )
