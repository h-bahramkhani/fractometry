# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Draws the Fractometry icon: a broken rock core whose fracture surface is coloured by relief height,
seen by two cameras (cone-shaped views from above). Transparent background.

    python tools/make_icon.py --style smooth --out icon_smooth.png
    python tools/make_icon.py --style bands  --out icon_bands.png
"""

import argparse
import math

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFilter

S = 2048  # working canvas (4x oversampling of the 512 px icon)
OUT = 512


def relief(x, y, seed=11):
    """Smooth random relief on the unit disc (a sum of plane waves of decreasing amplitude)."""
    rng = np.random.default_rng(seed)
    h = np.zeros_like(x)
    for k in range(14):
        lam = rng.uniform(0.55, 1.5) * (1.0 - 0.025 * k)
        ang = rng.uniform(0, 2 * np.pi)
        ph = rng.uniform(0, 2 * np.pi)
        a = 0.050 / (1.0 + 0.35 * k)
        h += a * np.sin(2 * np.pi * (x * np.cos(ang) + y * np.sin(ang)) / lam + ph)
    return h


def make(style="smooth", az=55.0, el=30.0, tilt=26.0, rays=True):
    a, e, th = math.radians(az), math.radians(el), math.radians(tilt)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    scale = 560.0
    cx, cy = S * 0.50, S * 0.58

    def face_z(x, y):
        return math.tan(th) * x + relief(x, y)

    def proj(x, y, z):
        x1, y1 = ca * x - sa * y, sa * x + ca * y
        up = z * ce + y1 * se
        depth = y1 * ce - z * se
        return cx + scale * x1, cy - scale * up, depth

    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    cmap = colormaps["viridis"]
    z_bot = -0.95
    polys = []  # (depth, [(px, py)...], rgb)

    # fracture face: polar mesh over the unit disc
    nr, nph = 40, 120
    rs = np.linspace(0, 1, nr + 1)
    phs = np.linspace(0, 2 * np.pi, nph + 1)
    R, P = np.meshgrid(rs, phs, indexing="ij")
    X, Y = R * np.cos(P), R * np.sin(P)
    Z = math.tan(th) * X + relief(X, Y)
    Hh = relief(X, Y)
    lo, hi = np.percentile(Hh, [3, 97])
    d = 1e-3
    fx = (math.tan(th) * d + relief(X + d, Y) - relief(X - d, Y)) / (2 * d)
    fy = (relief(X, Y + d) - relief(X, Y - d)) / (2 * d)
    N = np.stack([-fx, -fy, np.ones_like(fx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    lam = np.clip(N @ light, 0, 1)
    for i in range(nr):
        for j in range(nph):
            idx = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            pts = [proj(X[p], Y[p], Z[p]) for p in idx]
            hv = float(np.mean([Hh[p] for p in idx]))
            t = float(np.clip((hv - lo) / (hi - lo), 0, 1))
            if style == "bands":
                t = (math.floor(t * 6 - 1e-9) + 0.5) / 6.0
                shade = 0.88 + 0.12 * float(np.mean([lam[p] for p in idx]))
            else:
                shade = 0.55 + 0.55 * float(np.mean([lam[p] for p in idx]))
            rgb = tuple(int(np.clip(255 * c * shade, 0, 255)) for c in cmap(t)[:3])
            polys.append((np.mean([p[2] for p in pts]), [(p[0], p[1]) for p in pts], rgb))

    # side wall of the core
    nw = 160
    for j in range(nw):
        p0, p1 = 2 * np.pi * j / nw, 2 * np.pi * (j + 1) / nw
        x0, y0, x1, y1 = math.cos(p0), math.sin(p0), math.cos(p1), math.sin(p1)
        pts = [
            proj(x0, y0, face_z(x0, y0)),
            proj(x1, y1, face_z(x1, y1)),
            proj(x1, y1, z_bot),
            proj(x0, y0, z_bot),
        ]
        nm = np.array([math.cos((p0 + p1) / 2), math.sin((p0 + p1) / 2), 0.0])
        sh = 0.50 + 0.50 * max(0.0, float(nm @ light)) / max(1e-6, float(np.linalg.norm(light[:2])))
        sh = float(np.clip(sh, 0.38, 1.0))
        base = (150, 166, 182) if style == "smooth" else (140, 158, 176)
        rgb = tuple(int(c * (0.55 + 0.6 * sh)) for c in base)
        polys.append(
            (np.mean([p[2] for p in pts]) + 0.2, [(p[0], p[1]) for p in pts], np.clip(rgb, 0, 255))
        )

    polys.sort(key=lambda t: -t[0])
    core = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(core)
    for _d, pts, rgb in polys:
        col = tuple(int(c) for c in rgb) + (255,)
        dr.polygon(pts, fill=col, outline=col)

    # outline (stroke) behind the core so it reads on light and dark backgrounds
    alpha = core.split()[3]
    k = 25 if style == "bands" else 19
    grown = alpha.filter(ImageFilter.MaxFilter(k))
    stroke = Image.new("RGBA", (S, S), (28, 42, 60, 255))
    stroke.putalpha(grown)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    img = Image.alpha_composite(img, stroke)
    img = Image.alpha_composite(img, core)

    if not rays:
        return img.resize((OUT, OUT), Image.LANCZOS)
    # two cameras with cone-shaped views onto the face
    foot_c = proj(0.0, 0.0, face_z(0.0, 0.0))
    ray = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ray)
    amber, amber_d = (255, 190, 40), (214, 126, 0)
    for sgn in (-1, 1):
        apex = (S * 0.5 + sgn * S * 0.30, S * 0.105)
        # footprint of the cone on the face: an ellipse offset towards the camera side
        fc = (foot_c[0] + sgn * 215, foot_c[1] - 25)
        rx, ry = 175, 105
        ang = np.linspace(0, 2 * np.pi, 90)
        foot = [(fc[0] + rx * math.cos(t), fc[1] + ry * math.sin(t)) for t in ang]

        # tangent points of the cone: the two extreme foot points seen from the apex
        def side(pt):
            return (pt[0] - apex[0]) * (fc[1] - apex[1]) - (pt[1] - apex[1]) * (fc[0] - apex[0])

        s_vals = [side(p) for p in foot]
        left, right = foot[int(np.argmin(s_vals))], foot[int(np.argmax(s_vals))]
        arc = [p for p in foot if p[1] >= (left[1] + right[1]) / 2 - 1]
        arc.sort(
            key=lambda p: p[0], reverse=left[0] > right[0]
        )  # from the left tangent point to the right one
        cone = [apex, left] + arc + [right]
        rd.polygon(cone, fill=amber + (120,))
        rd.line([apex, left], fill=amber_d + (255,), width=12)
        rd.line([apex, right], fill=amber_d + (255,), width=12)
        rd.line(foot + [foot[0]], fill=amber_d + (255,), width=11)
    img = Image.alpha_composite(img, ray)
    dr = ImageDraw.Draw(img)
    for sgn in (-1, 1):  # camera lenses
        ax, ay = S * 0.5 + sgn * S * 0.30, S * 0.105
        dr.ellipse([ax - 84, ay - 84, ax + 84, ay + 84], fill=(28, 42, 60, 255))
        dr.ellipse([ax - 56, ay - 56, ax + 56, ay + 56], fill=amber + (255,))
        dr.ellipse([ax - 26, ay - 26, ax + 26, ay + 26], fill=(28, 42, 60, 255))
    return img.resize((OUT, OUT), Image.LANCZOS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--style", choices=["smooth", "bands"], default="smooth"
    )  # smooth = the icon in use
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    make(a.style).save(a.out)
