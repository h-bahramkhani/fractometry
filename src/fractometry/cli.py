# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Command line: roughness analysis of a fracture point cloud (no GUI, no photos).

Example:  fractometry-cli cloud.xyz --unit mm --dx 0.5 --sections 5 --csv result.csv
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from . import camera as cm
from .userfiles import migrate_legacy_files
from . import core as fc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Roughness analysis of a fracture point cloud (ASCII XYZ/CSV/PLY)."
    )
    ap.add_argument(
        "cloud", help="point cloud file: ASCII .xyz/.txt/.csv or ASCII .ply (x y z per point)"
    )
    ap.add_argument(
        "--unit",
        default="mm",
        choices=["mm", "cm", "m"],
        help="unit of the coordinates (default mm)",
    )
    ap.add_argument(
        "--dx", type=float, default=0.5, help="sampling interval of profiles in mm (default 0.5)"
    )
    ap.add_argument("--sections", type=int, default=5, help="profiles per direction (default 5)")
    ap.add_argument(
        "--window", type=float, default=100.0, help="profile window length in mm (default 100)"
    )
    ap.add_argument(
        "--csv", default=None, help="write the summary and all profiles to this CSV file"
    )
    a = ap.parse_args(argv)
    ori = fc.orient_points(fc.load_point_cloud(a.cloud, a.unit))
    params = fc.AnalysisParams(dx_mm=a.dx, n_sections=a.sections, profile_len_mm=a.window)
    ana = fc.analyze_orientation(ori, params)
    print(fc.format_report(None, ori, ana))
    if a.csv:
        fc.export_csv(a.csv, ori, ana)
    return 0


def calibrate_main(argv: Optional[Sequence[str]] = None) -> int:
    """Calibrate a camera from photographs of a checkerboard and store the result."""
    ap = argparse.ArgumentParser(
        prog="fractometry-calibrate",
        description="Camera calibration from checkerboard photographs (focal length, principal point, "
        "lens distortion). Take 15-25 photos of a FLAT board with the same lens settings used for the "
        "specimens, tilting the board in different directions.",
    )
    ap.add_argument("images", nargs="+", help="checkerboard photographs")
    ap.add_argument(
        "--pattern",
        default="9x6",
        help="number of INNER corners as COLSxROWS (default 9x6, i.e. a board of 10x7 squares)",
    )
    ap.add_argument("--square", type=float, default=25.0, help="printed square size in mm")
    ap.add_argument("--out", default=None, help="also write the camera file (JSON) to this path")
    ap.add_argument(
        "--no-profile",
        action="store_true",
        help="do not store the result for automatic use with this camera model",
    )
    a = ap.parse_args(argv)
    migrate_legacy_files()
    try:
        cols, rows = (int(v) for v in a.pattern.lower().split("x"))
        rep = cm.calibrate_checkerboard(a.images, (cols, rows), a.square, progress=print)
    except (ValueError, cm.CameraError) as e:
        print(f"error: {e}")
        return 2
    print(rep.text())
    if a.out:
        rep.model.save(a.out)
        print(f"camera file written: {a.out}")
    if not a.no_profile and rep.model.label:
        print(f"stored for automatic use: {cm.save_profile(rep.model)}")
    elif not a.no_profile:
        print(
            "camera make/model not in EXIF: not stored automatically; load the --out file in the GUI."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
