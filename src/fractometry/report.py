# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""
fractometry.report - PDF report and the master specimen table.
"""

from __future__ import annotations

import csv
import datetime as _dt
import os
import textwrap
import warnings
from typing import Optional

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import __version__
from . import core as fc
from . import plots as fp
from .branding import APP_SHORT, AUTHOR, EMAIL

A4_PORTRAIT = (8.27, 11.69)
A4_LANDSCAPE = (11.69, 8.27)
FOOTER = f"{APP_SHORT} {__version__}  |  {AUTHOR}  |  {EMAIL}"


def _footer(fig):
    fig.text(0.5, 0.018, FOOTER, fontsize=6.5, color="#64748b", ha="center", va="bottom")


def _text_pages(pdf, title, text, lines_per_page=66, width=104):
    lines = []
    for ln in text.splitlines():
        lines += textwrap.wrap(ln, width, subsequent_indent="      ", replace_whitespace=False) or [
            ""
        ]
    start = 0
    while start < len(lines):
        end = min(start + lines_per_page, len(lines))
        while end < len(lines) and end - start > 8 and lines[end - 1].lstrip().startswith("["):
            end -= 1  # do not leave a section heading alone at the bottom of a page
        fig = Figure(figsize=A4_PORTRAIT)
        fig.text(0.09, 0.945, title, fontsize=11, weight="bold", va="top")
        fig.add_artist(Line2D([0.09, 0.91], [0.922, 0.922], color="#cbd5df", lw=0.8))
        fig.text(
            0.09,
            0.908,
            "\n".join(lines[start:end]),
            family="monospace",
            fontsize=7.8,
            va="top",
            linespacing=1.25,
        )
        _footer(fig)
        pdf.savefig(fig)
        start = end


def _fit_margins(fig):
    """Keep every figure page inside A4 margins, with room for the title above and the footer below."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout(rect=(0.04, 0.055, 0.96, 0.925))
    except Exception:
        fig.subplots_adjust(left=0.08, right=0.92, bottom=0.10, top=0.89)


def _figure_page(pdf, title, builder):
    fig = Figure(figsize=A4_LANDSCAPE)
    builder(fig)
    _fit_margins(fig)
    fig.text(0.5, 0.968, title, fontsize=10, ha="center", va="top")
    _footer(fig)
    pdf.savefig(fig)


def export_pdf(
    path: str,
    specimen: str,
    res: Optional[fc.ReconResult],
    ori: fc.Orientation,
    ana: fc.Analysis,
    leveled_3d: bool = True,
    color_mode: str = "Height",  # kept for compatibility: the PDF always shows the height-coloured point cloud
    hist_opts: Optional[dict] = None,
):
    """Write a multi-page A4 PDF: text summary (+JRC per profile) followed by the figures."""
    name = specimen.strip() or "unnamed specimen"
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = f"Specimen: {name}   |   {stamp}"
    with PdfPages(path) as pdf:
        _text_pages(pdf, head, fc.format_report(res, ori, ana))
        _figure_page(
            pdf,
            f"{head}  -  3D point cloud (coloured by relief height)",
            lambda f: fp.plot_3d(f, ori, leveled_3d, "Point Cloud", "Height"),
        )
        _figure_page(pdf, f"{head}  -  orthophoto", lambda f: fp.plot_ortho(f, ana))
        _figure_page(pdf, f"{head}  -  profiles", lambda f: fp.plot_profiles(f, ana))
        _figure_page(pdf, f"{head}  -  JRC per profile", lambda f: fp.plot_jrc(f, ana))
        _figure_page(pdf, f"{head}  -  statistics", lambda f: fp.plot_stats(f, ana, hist_opts))
        _figure_page(pdf, f"{head}  -  statistics table", lambda f: fp.plot_stats_table(f, ana))
        _figure_page(pdf, f"{head}  -  height map & anisotropy", lambda f: fp.plot_map(f, ana))
        info = pdf.infodict()
        info["Title"] = f"Fracture roughness report - {name}"
        info["Creator"] = f"{APP_SHORT} {__version__}"
        info["Producer"] = f"{APP_SHORT} {__version__} ({AUTHOR})"


MASTER_FIELDS = [
    "Specimen",
    "Date",
    "Referenced",
    "Dip_deg",
    "DipDir_deg",
    "ShearAxisAzimuth_deg",
    "ShearOffset_deg",
    "OutlineAxisRatio",
    "TriAngle_deg",
    "DepthNoise_mm",
    "dx_mm",
    "Window_mm",
    "Shear_n",
    "Shear_Ra_mm",
    "Shear_Rq_mm",
    "Shear_Rt_mean_mm",
    "Shear_MeanAbsAngle_deg",
    "Shear_Z2",
    "Shear_JRC_TC",
    "Shear_JRC_YV",
    "Perp_n",
    "Perp_Ra_mm",
    "Perp_Rq_mm",
    "Perp_Rt_mean_mm",
    "Perp_MeanAbsAngle_deg",
    "Perp_Z2",
    "Perp_JRC_TC",
    "Perp_JRC_YV",
    "Shear_JRC_TC_unclipped",
    "Shear_JRC_YV_unclipped",
    "Shear_NoiseSigma_mm",
    "Shear_NoiseShare",
    "Shear_Z2_noise_corrected",
    "Perp_JRC_TC_unclipped",
    "Perp_JRC_YV_unclipped",
    "Perp_NoiseSigma_mm",
    "Perp_NoiseShare",
    "Perp_Z2_noise_corrected",
    "Shear_JRC_TG",
    "Shear_JRC_TG_unclipped",
    "Perp_JRC_TG",
    "Perp_JRC_TG_unclipped",
    "Surf_Sa_mm",
    "Surf_Sq_mm",
    "Surf_Rs",
]


def _upgrade_master_header(csv_path: str) -> None:
    """A master table written by an older version gets the new columns (empty for its old rows)."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        old = list(rd.fieldnames or [])
        rows = list(rd)
    if old == MASTER_FIELDS or not set(old) <= set(MASTER_FIELDS):
        return  # current, or a file with other columns that we do not touch
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def append_master_row(
    csv_path: str,
    specimen: str,
    res: Optional[fc.ReconResult],
    ori: fc.Orientation,
    ana: fc.Analysis,
):
    """Append one specimen to a shared CSV (header written when the file is new/empty)."""
    row = {
        "Specimen": specimen.strip() or "unnamed",
        "Date": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Referenced": ori.referenced,
        "Dip_deg": round(ori.dip_deg, 2),
        "DipDir_deg": round(ori.dip_dir_deg, 2),
        "ShearAxisAzimuth_deg": round(ori.shear_azimuth_deg, 1),
        "ShearOffset_deg": round(ori.shear_offset_deg, 1),
        "OutlineAxisRatio": round(ori.aspect, 2),
        "TriAngle_deg": round(res.triang_angle_deg, 1) if res else "",
        "DepthNoise_mm": round(res.sigma_z_mm, 2) if res else "",
        "dx_mm": ana.params.dx_mm,
        "Window_mm": ana.params.profile_len_mm,
    }
    for d in ("Shear", "Perp"):
        s = ana.summary.get(d)
        if not s:
            continue
        row.update(
            {
                f"{d}_n": s["n_profiles"],
                f"{d}_Ra_mm": round(s["Ra"], 3),
                f"{d}_Rq_mm": round(s["Rq"], 3),
                f"{d}_Rt_mean_mm": round(s["Rt_mean"], 3),
                f"{d}_MeanAbsAngle_deg": round(s["ang_mean_abs"], 2),
                f"{d}_Z2": round(s["Z2"], 4),
                f"{d}_JRC_TC": round(s["JRC_TC"], 2),
                f"{d}_JRC_YV": round(s["JRC_YV"], 2),
                f"{d}_JRC_TC_unclipped": round(s["JRC_TC_raw"], 2),
                f"{d}_JRC_YV_unclipped": round(s["JRC_YV_raw"], 2),
                f"{d}_NoiseSigma_mm": round(s["noise_sigma_mm"], 3),
                f"{d}_NoiseShare": round(s["noise_share"], 3),
                f"{d}_Z2_noise_corrected": round(s["Z2_corr"], 4),
                f"{d}_JRC_TG": round(s["JRC_TG"], 2),
                f"{d}_JRC_TG_unclipped": round(s["JRC_TG_raw"], 2),
            }
        )
    if ana.surface:
        row.update(
            {
                "Surf_Sa_mm": round(ana.surface["Sa"], 3),
                "Surf_Sq_mm": round(ana.surface["Sq"], 3),
                "Surf_Rs": round(ana.surface["Rs"], 4),
            }
        )
    _upgrade_master_header(csv_path)
    new = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
    with open(
        csv_path, "w" if new else "a", newline="", encoding="utf-8-sig" if new else "utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=MASTER_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
