# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Fast unit tests of the numerical engine (no photographs needed)."""

import numpy as np
import pytest

from fractometry import core as fc


# ---------------------------------------------------------------- JRC correlations
def test_jrc_correlations_match_published_formulas():
    z2 = 0.2
    tc, yv, key = fc.jrc_from_z2(z2, 0.5)
    assert tc == pytest.approx(32.2 + 32.47 * np.log10(z2))  # Tse & Cruden (1979)
    assert yv == pytest.approx(61.79 * z2 - 3.47)  # Yu & Vayssade (1991), 0.5 mm
    assert key == 0.5
    assert fc.jrc_from_z2(z2, 0.25)[1] == pytest.approx(60.32 * z2 - 4.51)
    assert fc.jrc_from_z2(z2, 1.0)[1] == pytest.approx(64.22 * z2 - 2.31)


def test_jrc_is_clipped_to_the_barton_range():
    assert fc.jrc_from_z2(1e-9, 0.5)[0] == 0.0 and fc.jrc_from_z2(1e-9, 0.5)[1] == 0.0
    assert fc.jrc_from_z2(10.0, 0.5)[0] == 20.0 and fc.jrc_from_z2(10.0, 0.5)[1] == 20.0


# ---------------------------------------------------------------- geometry helpers
def test_long_axis_of_a_rotated_rectangle():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-5, 5, 40000), rng.uniform(-2.5, 2.5, 40000)  # 10 x 5 cm
    th = np.radians(25)
    pts = np.c_[a * np.cos(th) - b * np.sin(th), a * np.sin(th) + b * np.cos(th), np.zeros(a.size)]
    angle, ratio = fc._long_axis(pts)
    assert angle == pytest.approx(25.0, abs=0.5)
    assert ratio == pytest.approx(2.0, abs=0.05)


def test_ransac_plane_ignores_a_second_layer_of_points():
    """40 % of the points lie on a parallel plane 3 cm above (e.g. an object on the table)."""
    rng = np.random.default_rng(1)
    n = 60000
    x, y = rng.uniform(-10, 10, n), rng.uniform(-10, 10, n)
    z = 40 + 0.3 * x + 0.1 * y + rng.normal(0, 0.05, n)
    z[rng.random(n) < 0.4] += 3.0
    c, normal, inlier_fraction, scatter = fc.fit_plane_ransac(np.c_[x, y, z])
    true_n = np.array([-0.3, -0.1, 1.0]) / np.linalg.norm([0.3, 0.1, 1.0])
    assert np.degrees(np.arccos(abs(normal @ true_n))) < 0.5
    assert 0.5 < inlier_fraction < 0.7
    assert scatter < 0.005


# ---------------------------------------------------------------- gridding and histograms
def test_grid_surface_fills_isolated_holes_and_keeps_colours():
    rng = np.random.default_rng(2)
    u, v = rng.uniform(0, 20, 60000), rng.uniform(0, 10, 60000)
    # punch three isolated one-cell holes (0.5 mm cells) into the cloud
    for hu, hv in ((5.0, 4.0), (10.0, 6.0), (15.0, 3.0)):
        keep = ~((u >= hu) & (u < hu + 0.5) & (v >= hv) & (v < hv + 0.5))
        u, v = u[keep], v[keep]
    pts = np.c_[u, v, 0.01 * u]
    colours = np.tile(np.array([[200, 100, 50]], np.uint8), (len(u), 1))
    uu, vv, Z, rgb = fc.grid_surface(pts, 0.5, 0.0, colours)
    inner = (
        slice(2, -2),
        slice(2, -2),
    )  # the outermost cells lie on the border of the data and may be empty
    assert np.isfinite(Z[inner]).all()  # the isolated holes were filled from their neighbours
    assert np.isfinite(rgb[inner]).all()
    assert np.nanmean(rgb[..., 0]) == pytest.approx(200 / 255, abs=1e-6)
    assert Z[inner][np.isfinite(Z[inner])].size == Z[inner].size


def test_hist_edges_modes():
    data = [np.linspace(0.03, 1.07, 500)]
    assert len(fc.hist_edges(data, "Auto", 0, 30)) == 31
    width = fc.hist_edges(data, "Width", 0.1)
    assert np.allclose(np.diff(width), 0.1) and width[0] <= 0.03 and width[-1] >= 1.07
    assert len(fc.hist_edges(data, "Count", 12)) == 13
    assert len(fc.hist_edges(data, "Width", 1e-12)) == 31  # absurd width falls back to Auto


def test_histogram_counts_add_up_to_the_sample_size():
    ana = _sinusoid_analysis(0.5, 10.0)
    for table in fc.histogram_tables(
        ana, dict(h_mode="Width", h_val=0.05, a_mode="Count", a_val=25)
    ).values():
        for d, counts in table["counts"].items():
            assert counts.sum() == table["n"][d]


# ---------------------------------------------------------------- analytic validation of Z2, Ra, Rq
def _sinusoid_points(amplitude_mm, wavelength_mm):
    """z = A sin(2 pi u / lambda) on a 100 x 40 mm patch, camera-frame coordinates in cm (plane at z = 40 cm)."""
    u = np.arange(-50.0, 50.0, 0.1)
    v = np.arange(-20.0, 20.0, 0.1)
    U, V = np.meshgrid(u, v)
    z = amplitude_mm * np.sin(2 * np.pi * U / wavelength_mm)
    return np.c_[U.ravel() / 10, V.ravel() / 10, 40.0 + z.ravel() / 10]


def _sinusoid_analysis(amplitude_mm, wavelength_mm, dx_mm=0.5):
    ori = fc.orient_points(_sinusoid_points(amplitude_mm, wavelength_mm))
    return fc.analyze_orientation(ori, fc.AnalysisParams(dx_mm=dx_mm, n_sections=5))


def test_sinusoid_roughness_matches_theory():
    """For z = A sin(2 pi u / L) sampled every dx: Z2^2 = A^2 (1 - cos(2 pi dx / L)) / dx^2, Rq = A/sqrt(2),
    Ra = 2A/pi. Profiles across the ridges (perpendicular direction) are flat."""
    A, lam, dx = 0.5, 10.0, 0.5
    ana = _sinusoid_analysis(A, lam, dx)
    s = ana.summary["Shear"]
    z2_theory = A * np.sqrt(1 - np.cos(2 * np.pi * dx / lam)) / dx
    assert s["Z2"] == pytest.approx(z2_theory, rel=0.03)
    assert s["Rq"] == pytest.approx(A / np.sqrt(2), rel=0.03)
    assert s["Ra"] == pytest.approx(2 * A / np.pi, rel=0.03)
    assert ana.summary["Perp"]["Z2"] < 0.02


def test_profile_table_and_report_are_consistent():
    ana = _sinusoid_analysis(0.5, 10.0)
    assert {r["direction"] for r in ana.profile_table} == {"Shear", "Perp"}
    mean_tc = np.mean([r["JRC_TC"] for r in ana.profile_table if r["direction"] == "Shear"])
    assert ana.summary["Shear"]["JRC_TC"] == pytest.approx(
        mean_tc
    )  # mean of the per-profile values
    ori = fc.orient_points(_sinusoid_points(0.5, 10.0))
    text = fc.format_report(None, ori, ana)
    for heading in (
        "[Orientation]",
        "[JRC per profile]",
        "[JRC SUMMARY",
        "PROFILES ALONG THE SHEAR DIRECTION",
    ):
        assert heading in text


def test_analysis_refuses_a_surface_with_too_little_data():
    rng = np.random.default_rng(3)
    pts = np.c_[
        rng.uniform(0, 100, 400), rng.uniform(0, 100, 400), rng.normal(0, 0.1, 400)
    ]  # mm-scale sparse cloud
    ori = fc.orient_points(np.c_[pts[:, :2] / 10, 40 + pts[:, 2] / 10])
    with pytest.raises(ValueError, match="height grid"):
        fc.analyze_orientation(ori, fc.AnalysisParams(dx_mm=0.25))


def test_jrc_beyond_the_correlation_range_is_flagged_not_hidden():
    from fractometry import core as fc_mod

    # Z2 = 0.74 gives T&C ~28 and Y&V ~42 at 0.5 mm: both far above the 0-20 Barton scale
    tc, yv, _ = fc_mod.jrc_from_z2(0.74, 0.5)
    rtc, ryv = fc_mod.jrc_raw_from_z2(0.74, 0.5)
    assert (tc, yv) == (20.0, 20.0)
    assert rtc == pytest.approx(28.0, abs=0.2) and ryv == pytest.approx(42.3, abs=0.3)
    assert fc_mod.fmt_jrc(tc, rtc, 0.0).startswith(">20")
    assert fc_mod.fmt_jrc(14.2, 14.2, 1.1) == "14 +/- 1"
    # moderate roughness is unchanged
    assert fc_mod.jrc_raw_from_z2(0.2, 0.5)[0] == pytest.approx(fc_mod.jrc_from_z2(0.2, 0.5)[0])


def _fbm_profile(n, dx, hurst, rq_mm, rng):
    f = np.fft.rfftfreq(n, dx)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-(2 * hurst + 1) / 2)
    z = np.fft.irfft(amp * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f))), n)
    z -= np.polyval(np.polyfit(np.arange(n), z, 1), np.arange(n))
    return z * rq_mm / z.std()


def test_noise_estimator_follows_the_added_noise():
    from fractometry import core as fc_mod

    rng = np.random.default_rng(1)
    clean = _fbm_profile(400, 0.5, 0.7, 1.5, rng)
    for sigma in (0.2, 0.35):
        noisy = clean + rng.normal(0, sigma, clean.size)
        est = fc_mod.estimate_noise_sigma(noisy, 0.5)
        assert 0.8 * sigma < est < 1.3 * sigma
    # a clean self-affine profile is never reported as noise-dominated (the estimate is an upper bound)
    est0 = fc_mod.estimate_noise_sigma(clean, 0.5)
    z2 = float(np.sqrt(np.mean((np.diff(clean) / 0.5) ** 2)))
    assert (np.sqrt(2) * est0 / 0.5) ** 2 / z2**2 < fc_mod.NOISE_DOMINANT


def _noisy_surface(sigma_mm, seed=0):
    rng = np.random.default_rng(seed)
    g = np.arange(-6, 6.0001, 0.02)  # cm, 0.2 mm grid
    X, Y = np.meshgrid(g, g)
    z = np.sin(2 * np.pi * X / 1.7 + 0.4) * np.cos(2 * np.pi * Y / 2.3)
    z = (z + 0.5 * np.sin(2 * np.pi * (X + Y) / 0.9)) / 10.0 + rng.normal(
        0, sigma_mm / 10.0, X.shape
    )
    return np.c_[X.ravel(), Y.ravel(), z.ravel()]


def test_noise_check_flags_noise_and_recovers_the_clean_roughness():
    from fractometry import core as fc_mod

    params = fc_mod.AnalysisParams(dx_mm=0.5, n_sections=5)
    clean = fc_mod.analyze(_noisy_surface(0.0), params, sigma_z_mm=0.3)
    noisy = fc_mod.analyze(_noisy_surface(0.35), params, sigma_z_mm=0.3)
    c, n = clean.summary["Shear"], noisy.summary["Shear"]
    assert fc_mod.noise_class(c["noise_share"]) == "negligible"
    assert n["Z2"] > 1.3 * c["Z2"]  # the noise inflates Z2 ...
    assert n["noise_share"] >= 0.4 and n["JRC_TC_raw"] > c["JRC_TC_raw"] + 3
    assert n["Z2_corr"] == pytest.approx(
        c["Z2"], rel=0.15
    )  # ... and the corrected value is close to the clean one
    assert n["JRC_TC_corr_raw"] == pytest.approx(c["JRC_TC_raw"], abs=2.0)
    assert fc_mod._jrc_bracket(n["JRC_TC_corr_raw"], n["JRC_TC_raw"]).endswith(">20")


def test_old_master_table_gets_the_new_columns(tmp_path):
    import csv

    from fractometry import report as rep_mod

    path = tmp_path / "master.csv"
    old = rep_mod.MASTER_FIELDS[:20]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerow({k: "x" for k in old})
    rep_mod._upgrade_master_header(str(path))
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        assert rd.fieldnames == rep_mod.MASTER_FIELDS
    assert len(rows) == 1 and rows[0][old[0]] == "x" and rows[0]["Shear_NoiseShare"] == ""


def test_tatone_grasselli_relations_and_sampling_interval_validity():
    from fractometry import core as fc_mod

    z2 = 0.3
    assert fc_mod.jrc_tatone_raw(z2, 0.5) == pytest.approx(51.85 * z2**0.60 - 10.37)
    assert fc_mod.jrc_tatone_raw(z2, 1.0) == pytest.approx(55.03 * z2**0.74 - 6.10)
    assert fc_mod.jrc_tatone_raw(z2, 0.55) == pytest.approx(51.85 * z2**0.60 - 10.37)  # within 15 %
    assert np.isnan(
        fc_mod.jrc_tatone_raw(z2, 0.65)
    )  # not a tabulated interval: not evaluated, never guessed
    assert np.isnan(fc_mod.jrc_tatone_raw(z2, 0.25))
    # Yu & Vayssade coefficients as published
    assert fc_mod.jrc_raw_from_z2(0.3, 0.25)[1] == pytest.approx(60.32 * 0.3 - 4.51)
    assert fc_mod.jrc_raw_from_z2(0.3, 1.0)[1] == pytest.approx(64.22 * 0.3 - 2.31)


def test_jrc_is_reported_as_an_integer_with_sd_and_flags_missing_values():
    from fractometry import core as fc_mod

    assert fc_mod.fmt_jrc(14.6, 14.6, 0.2) == "15 +/- 1"  # SD never below the scale resolution of 1
    assert fc_mod.fmt_jrc(10.4, 10.4, 2.6) == "10 +/- 3"
    assert fc_mod.fmt_jrc(7.5, 7.5) == "8"
    assert fc_mod.fmt_jrc(float("nan"), float("nan"), 1.0).startswith("n/a")
    assert fc_mod._jrc_cell(float("nan"), float("nan")) == "n/a"
    assert fc_mod._jrc_cell(20.0, 31.0) == ">20"


def test_areal_parameters_on_known_surfaces():
    from fractometry import core as fc_mod

    g = np.arange(0, 60.0, 0.5)
    X, Y = np.meshgrid(g, g)
    plane = fc_mod.surface_parameters(
        0.3 * X + 0 * Y, 0.5
    )  # tilted plane: Rs = sqrt(1 + m^2) exactly
    assert plane["Rs"] == pytest.approx(np.sqrt(1 + 0.3**2), rel=1e-9)
    flat = fc_mod.surface_parameters(np.zeros_like(X), 0.5)
    assert flat["Rs"] == pytest.approx(1.0) and flat["Sa"] == 0.0 and flat["Sq"] == 0.0
    amp, lam = 0.8, 10.0
    wave = fc_mod.surface_parameters(amp * np.sin(2 * np.pi * X / lam), 0.5)  # whole periods
    assert wave["Sq"] == pytest.approx(amp / np.sqrt(2), rel=0.01)
    assert wave["Sa"] == pytest.approx(2 * amp / np.pi, rel=0.01)
    assert wave["Rs"] > 1.0 and wave["Sdr_pct"] == pytest.approx(100 * (wave["Rs"] - 1))
    holes = np.full_like(X, np.nan)
    holes[10:50, 10:50] = 0.0
    assert fc_mod.surface_parameters(holes, 0.5)["n_cells"] == 39 * 39  # only complete cells count


def test_full_analysis_reports_tatone_grasselli_and_surface_parameters():
    from fractometry import core as fc_mod

    ana = fc_mod.analyze(_noisy_surface(0.0), fc_mod.AnalysisParams(dx_mm=0.5, n_sections=5), 0.3)
    s = ana.summary["Shear"]
    assert (
        np.isfinite(s["JRC_TG"])
        and np.isfinite(s["JRC_TG_raw"])
        and np.isfinite(s["JRC_TG_corr_raw"])
    )
    assert ana.surface["Sq"] > 0 and ana.surface["Rs"] > 1
    assert not any("Sampling interval" in w for w in ana.warnings)
    odd = fc_mod.analyze(_noisy_surface(0.0), fc_mod.AnalysisParams(dx_mm=0.65, n_sections=5), 0.3)
    assert np.isnan(odd.summary["Shear"]["JRC_TG"])
    assert any("Sampling interval 0.65 mm" in w for w in odd.warnings)
    fine = fc_mod.analyze(_noisy_surface(0.0), fc_mod.AnalysisParams(dx_mm=1.0, n_sections=5), 0.3)
    assert np.isfinite(fine.summary["Shear"]["JRC_TG"])
    assert any("Tse & Cruden relation corresponds to about 0.5 mm" in w for w in fine.warnings)
