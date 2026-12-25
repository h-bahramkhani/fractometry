# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests on rendered synthetic photo pairs with known geometry and roughness."""

import numpy as np
import pytest

import synthetic_scene as ts
from conftest import angdiff, run_pipeline
from fractometry import core as fc
from fractometry import report as frep

pytestmark = pytest.mark.slow


def _extent(ori):
    """Extent (cm) of the reconstructed surface along its two in-plane axes (robust 1-99 % range)."""
    return [float(np.ptp(np.percentile(ori.L0[:, i], [1, 99]))) for i in (0, 1)]


def test_horizontal_camera_motion(scene_both):
    ori = scene_both.ori
    assert ori.referenced
    assert abs(ori.dip_deg - ts.DIP) < 1.0
    assert angdiff(ori.dip_dir_deg, ts.AZ) < 2.0
    assert ori.ruler_tilt_deg < 0.5
    assert all(abs(e - 10.0) < 0.4 for e in _extent(ori))  # metric scale: the ROI is 10 x 10 cm


def test_vertical_camera_motion(scene_vertical):
    ori = scene_vertical.ori
    assert abs(ori.dip_deg - ts.DIP) < 1.5
    assert angdiff(ori.dip_dir_deg, ts.AZ) < 2.0
    assert all(abs(e - 10.0) < 0.4 for e in _extent(ori))


def test_ruler_marked_on_image_1_only(scene_both):
    res, ori, _ = run_pipeline(scene_both.S, ruler2=False)
    assert abs(ori.dip_deg - ts.DIP) < 1.0
    assert all(abs(e - 10.0) < 0.4 for e in _extent(ori))


def test_wrong_ticks_on_image_2_do_not_spoil_the_scale():
    """Image-2 marks are only a cross-check when a reference plane exists; the scale comes from image 1."""
    S = ts.build_scene("shift")
    res, ori, _ = run_pipeline(S)
    assert abs(ori.dip_deg - ts.DIP) < 1.0
    assert all(abs(e - 10.0) < 0.4 for e in _extent(ori))


def test_unusable_reference_plane_falls_back_to_triangulation(scene_both, monkeypatch):
    edge_on = (np.array([0.0, 0.0, 40.0]), np.array([0.0, -1.0, 0.0]), 0.9, 0.005)
    monkeypatch.setattr(fc, "fit_plane_ransac", lambda *a, **k: edge_on)
    res, ori, _ = run_pipeline(scene_both.S)
    assert not ori.referenced  # dip is then relative to the camera, and the user is told so
    assert any("REFERENCE PLANE UNUSABLE" in w for w in res.warnings)
    assert all(abs(e - 10.0) < 0.6 for e in _extent(ori))


def test_reference_roi_contaminated_by_the_raised_sample(scene_both):
    """Part of the sample (raised above the table) inside the reference ROI must not tilt the horizontal plane."""
    S, fracture = scene_both.S, scene_both.fracture
    H, W = S["img1"].shape[:2]
    ref = fc.polygon_mask((H, W), S["ref_pts"])
    ys, xs = np.nonzero(fracture)
    take = np.argsort(ys)[: int(0.25 * np.count_nonzero(ref) / 0.75)]  # 25 % of the ROI area
    ref[ys[take], xs[take]] = 255
    res, ori, _ = run_pipeline(S, reference_mask=ref)
    assert abs(ori.dip_deg - ts.DIP) < 2.0


def test_shear_direction_default_and_manual_offset(scene_shear):
    ori = scene_shear.ori
    assert ori.shear_base_deg == pytest.approx(25.0, abs=3.0)  # long axis of the 10 x 5 cm outline
    assert 1.6 < ori.aspect < 2.4
    # azimuth of that axis in the reference frame, from the geometry that rendered the scene
    a, r = np.radians(ts.DIP), np.radians(25.0)
    d = np.array([np.cos(np.radians(ts.AZ)), -np.sin(np.radians(ts.AZ)), 0.0])
    n = np.sin(a) * d + np.array([0, 0, np.cos(a)])
    e1 = np.cos(a) * d + np.array([0, 0, -np.sin(a)])
    v = np.cos(r) * e1 + np.sin(r) * np.cross(n, e1)
    assert angdiff(ori.shear_azimuth_deg, np.degrees(-np.arctan2(v[1], v[0])) % 180, 180) < 3.0
    # the outline's long axis is the profile axis; a +10 deg offset turns the frame by exactly -10 deg
    assert fc._long_axis(ori.L)[0] == pytest.approx(0.0, abs=0.5)
    rotated = fc.set_shear_offset(ori, 10.0)
    assert fc._long_axis(rotated.L)[0] == pytest.approx(-10.0, abs=0.6)
    assert rotated.shear_offset_deg == 10.0


@pytest.fixture(scope="module")
def strict_result(scene_both):
    return run_pipeline(scene_both.S, matching="strict")


def test_auto_matching_picks_the_accurate_setting_on_good_photos(scene_both):
    assert scene_both.res.matching_used == "strict"
    assert not any("smooths the relief" in w for w in scene_both.res.warnings)


def test_roughness_statistics_match_the_known_relief(scene_both, strict_result):
    """Accuracy of Rq and Z2 against the exact relief (0.7 mm Rq, correlation length of a few mm)."""
    res, ori, _ = strict_result
    params = fc.AnalysisParams(dx_mm=0.5, n_sections=5)
    ana = fc.analyze_orientation(ori, params, res.sigma_z_mm)
    truth = ts.truth_analysis(scene_both.S, params)
    for direction in ("Shear", "Perp"):
        got, ref = ana.summary[direction], truth.summary[direction]
        info = f"{direction}: got Rq {got['Rq']:.3f} Z2 {got['Z2']:.3f}, truth {ref['Rq']:.3f} {ref['Z2']:.3f}; {res.quality_line()}"
        assert got["Rq"] == pytest.approx(ref["Rq"], rel=0.12), info
        assert got["Z2"] == pytest.approx(ref["Z2"], rel=0.12), info
        # the excess of Z2 over the truth is the depth noise, which the noise check estimates
        assert got["Z2_corr"] == pytest.approx(ref["Z2"], rel=0.12), info


def test_smoother_matching_presets_bias_the_roughness_low(scene_both, strict_result):
    """Documents (and guards) the smoothing bias that the report warns about."""
    params = fc.AnalysisParams(dx_mm=0.5, n_sections=5)
    z2 = {}
    for name, (res, ori, _) in (
        ("strict", strict_result),
        ("permissive", run_pipeline(scene_both.S, matching="permissive")),
    ):
        z2[name] = fc.analyze_orientation(ori, params).summary["Shear"]["Z2"]
        if name == "permissive":
            assert any("smooths the relief" in w for w in res.warnings)
    assert z2["permissive"] < 0.9 * z2["strict"]


def test_all_outputs_are_written(scene_both, tmp_path):
    ori, res = scene_both.ori, scene_both.res
    ana = fc.analyze_orientation(ori, fc.AnalysisParams(), res.sigma_z_mm)
    fc.export_csv(str(tmp_path / "data.csv"), ori, ana)
    fc.export_stats_csv(str(tmp_path / "stats.csv"), ana, dict(h_mode="Width", h_val=0.1))
    frep.export_pdf(str(tmp_path / "report.pdf"), "synthetic", res, ori, ana)
    for _ in range(2):
        frep.append_master_row(str(tmp_path / "master.csv"), "synthetic", res, ori, ana)
    assert "JRC PER PROFILE" in (tmp_path / "data.csv").read_text(encoding="utf-8-sig")
    assert "HISTOGRAM Height" in (tmp_path / "stats.csv").read_text(encoding="utf-8-sig")
    pdf = (tmp_path / "report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") >= 8
    rows = (tmp_path / "master.csv").read_text(encoding="utf-8-sig").strip().splitlines()
    assert len(rows) == 3 and rows[0].startswith("Specimen")
