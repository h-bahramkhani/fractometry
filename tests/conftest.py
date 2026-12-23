# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures. Synthetic photo pairs are expensive, so each one is built and reconstructed once per session."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent))

import pytest  # noqa: E402

import synthetic_scene as ts  # noqa: E402
from fractometry import core as fc  # noqa: E402


def angdiff(a, b, period=360.0):
    """Smallest absolute difference between two angles on a circle of the given period."""
    return abs((a - b + period / 2) % period - period / 2)


def run_pipeline(S, ruler2=True, reference_mask=None, use_reference=True, matching="auto"):
    """Reconstruct and orient a synthetic scene; returns (result, orientation, fracture mask)."""
    H, W = S["img1"].shape[:2]
    fracture = fc.polygon_mask((H, W), S["fr_pts"])
    ref = reference_mask
    if ref is None and use_reference:
        ref = fc.polygon_mask((H, W), S["ref_pts"])
    res = fc.reconstruct(
        S["img1"],
        S["img2"],
        fracture,
        S["r1"],
        S["r2"] if ruler2 else None,
        S["L_CM"],
        ts.F35,
        ref,
        matching=matching,
    )
    return res, fc.orient(res), fracture


def _scene(*args, **kwargs):
    S = ts.build_scene(*args, **kwargs)
    res, ori, fracture = run_pipeline(S)
    return SimpleNamespace(S=S, res=res, ori=ori, fracture=fracture)


@pytest.fixture(scope="session")
def scene_both():
    """Camera moved sideways, square ROI."""
    return _scene("both")


@pytest.fixture(scope="session")
def scene_vertical():
    """Camera moved up/down in the frame (vertical stereo geometry)."""
    return _scene("vertical")


@pytest.fixture(scope="session")
def scene_shear():
    """Elongated ROI (10 x 5 cm) whose long axis is rotated 25 deg from the down-dip direction."""
    return _scene("both", roi_half=(5.0, 2.5), roi_rot=25.0)
