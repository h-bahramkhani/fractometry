# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Camera model: EXIF choice, calibration with a synthetic checkerboard, lens-distortion removal."""

import cv2
import numpy as np
import pytest

from fractometry import camera as cm
from fractometry import core as fc

W, H = 1600, 1200
K_TRUE = np.array([[1500.0, 0, 810.0], [0, 1500.0, 590.0], [0, 0, 1.0]])
DIST_TRUE = np.array([-0.08, 0.03, 0.0005, -0.0004, 0.0])
PATTERN, SQ_MM = (9, 6), 25.0


def _board(sq=60):
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    m = sq
    img = np.full((rows * sq + 2 * m, cols * sq + 2 * m), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[m + r * sq : m + (r + 1) * sq, m + c * sq : m + (c + 1) * sq] = 0
    return img, sq, m


def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _distort(ideal, K, dist):
    """Image as a lens with ``dist`` would record it: for each recorded pixel look up the ideal pixel."""
    h, w = ideal.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = np.stack([gx, gy], -1).reshape(-1, 1, 2)
    src = cv2.undistortPoints(pts, K, dist, P=K).reshape(h, w, 2)
    return cv2.remap(ideal, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderValue=255)


def _view(rng, dist):
    board, sq, m = _board()
    a = np.radians(rng.uniform(-35, 35, 2))
    R = _rot(a[0], a[1], np.radians(rng.uniform(-15, 15)))
    centre = np.array([(PATTERN[0] + 1) * SQ_MM / 2, (PATTERN[1] + 1) * SQ_MM / 2, 0.0])
    t = np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(330, 420)]) - R @ centre
    S = np.array([[SQ_MM / sq, 0, -m * SQ_MM / sq], [0, SQ_MM / sq, -m * SQ_MM / sq], [0, 0, 1.0]])
    Hm = K_TRUE @ np.c_[R[:, 0], R[:, 1], t] @ S
    ideal = cv2.warpPerspective(board, Hm, (W, H), borderValue=200)
    img = _distort(ideal, K_TRUE, dist)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    d = tmp_path_factory.mktemp("board")
    rng = np.random.default_rng(3)
    files = []
    for i in range(14):
        p = d / f"b{i:02d}.png"
        assert cv2.imwrite(str(p), _view(rng, DIST_TRUE))
        files.append(str(p))
    return cm.calibrate_checkerboard(files, PATTERN, SQ_MM)


def test_checkerboard_calibration_recovers_the_known_camera(calibration):
    m = calibration.model
    assert calibration.n_used == 14
    assert m.fx == pytest.approx(K_TRUE[0, 0], rel=0.01)
    assert m.fy == pytest.approx(K_TRUE[1, 1], rel=0.01)
    assert m.cx == pytest.approx(K_TRUE[0, 2], abs=6)
    assert m.cy == pytest.approx(K_TRUE[1, 2], abs=6)
    assert m.dist[0] == pytest.approx(DIST_TRUE[0], abs=0.02)
    assert calibration.rms_px < 0.5
    assert m.f_unc_pct is not None and m.f_unc_pct < 1.0
    assert "reprojection" in calibration.text().lower()


def test_undistortion_removes_the_synthetic_lens_distortion(calibration):
    rng = np.random.default_rng(11)
    distorted = _view(rng, DIST_TRUE)
    rng = np.random.default_rng(11)
    ideal = _view(rng, np.zeros(5))
    mask = np.full(distorted.shape[:2], 255, np.uint8)
    pt = np.array([[100.0, 80.0], [1500.0, 1100.0]])
    u1, _u2, (um,), (up,) = cm.undistort_inputs(
        calibration.model, distorted, distorted, (mask,), (pt,)
    )
    inner = (slice(150, -150), slice(150, -150))
    err_after = np.abs(u1[inner].astype(float) - ideal[inner]).mean()
    err_before = np.abs(distorted[inner].astype(float) - ideal[inner]).mean()
    assert err_after < 0.5 * err_before
    assert um.shape == mask.shape
    # the corner marks move inwards for barrel distortion (k1 < 0 => the recorded image is squeezed)
    assert np.linalg.norm(up - pt, axis=1).min() > 1.0


def test_reconstruct_accepts_camera_model_equal_to_plain_f35():
    m = cm.CameraModel.from_f35(26.0, W, H)
    assert m.f35_mm == pytest.approx(26.0)
    assert m.fx == pytest.approx(26.0 * np.hypot(W, H) / fc.DIAG_35MM)
    s = m.scaled(W // 2, H // 2)
    assert s.f35_mm == pytest.approx(26.0, rel=1e-6)
    assert s.fx == pytest.approx(m.fx / 2)
    with pytest.raises(cm.CameraError):
        m.scaled(H, W)


def test_resolve_camera_sources_and_consistency_warnings(tmp_path):
    ex = cm.ExifInfo("samsung", "SM-C5000", 4.0, 28.0, 4608, 3456)
    ch = cm.resolve_camera((2400, 1800), ex, ex, profile_dir=tmp_path)
    assert ch.model.source == "exif" and ch.model.f35_mm == pytest.approx(28.0)
    assert ch.model.f_unc_pct == pytest.approx(100 * 0.2887 / 28, rel=0.01)
    assert not ch.warnings

    other = cm.ExifInfo("samsung", "SM-C5000", 4.0, 30.0, 4608, 3456)
    assert any(
        "differ" in w
        for w in cm.resolve_camera((2400, 1800), ex, other, profile_dir=tmp_path).warnings
    )

    none = cm.resolve_camera((2400, 1800), cm.ExifInfo(), None, profile_dir=tmp_path)
    assert none.model.source == "default" and none.warnings

    manual = cm.resolve_camera((2400, 1800), ex, ex, "manual", 35.0, profile_dir=tmp_path)
    assert manual.model.source == "manual" and manual.model.f35_mm == pytest.approx(35.0)

    wide = cm.resolve_camera(
        (2400, 1350), cm.ExifInfo("a", "b", 4.0, 28.0, 4608, 2592), profile_dir=tmp_path
    )
    assert any("wide" in w for w in wide.warnings)


def test_saved_calibration_is_found_automatically(calibration, tmp_path):
    model = calibration.model
    model.label = "samsung SM-C5000"
    model.width, model.height = 4608, 3456  # pretend this was a full-resolution calibration
    path = cm.save_profile(model, tmp_path)
    assert path.is_file()
    ex = cm.ExifInfo("samsung", "SM-C5000", 4.0, 28.0, 4608, 3456)
    ch = cm.resolve_camera((2400, 1800), ex, ex, profile_dir=tmp_path)
    assert ch.model.source == "calibration"
    assert ch.model.width == 2400
    assert ch.model.fx == pytest.approx(model.fx * 2400 / 4608, rel=1e-6)
    # a different image size must not pick up that calibration
    ex2 = cm.ExifInfo("samsung", "SM-C5000", 4.0, 28.0, 4608, 2592)
    assert cm.resolve_camera((2400, 1350), ex2, ex2, profile_dir=tmp_path).model.source == "exif"
    # file round trip
    again = cm.CameraModel.load(path)
    assert again.fx == pytest.approx(model.fx) and again.dist == pytest.approx(model.dist)


@pytest.mark.slow
def test_calibrated_camera_removes_lens_error_from_the_reconstruction():
    """Distorted synthetic photographs: the calibrated model restores the dip and the epipolar fit."""
    import sys

    sys.path.insert(0, "tests")
    import synthetic_scene as ts

    S = ts.build_scene("both")
    h, w = S["img1"].shape[:2]
    cam = cm.CameraModel.from_f35(ts.F35, w, h, "calibration")
    cam.dist = [-0.10, 0.02, 0.0, 0.0, 0.0]
    K, dist = cam.K(), cam.dist_array()

    def d_pts(p):
        xn = (np.linalg.inv(K) @ np.c_[np.asarray(p, float), np.ones(len(p))].T).T
        out, _ = cv2.projectPoints(xn.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        return out.reshape(-1, 2)

    def d_img(img):
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        src = cv2.undistortPoints(np.stack([gx, gy], -1).reshape(-1, 1, 2), K, dist, P=K).reshape(
            h, w, 2
        )
        return cv2.remap(
            img, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    fc_mod = fc
    params = fc_mod.AnalysisParams(dx_mm=0.5, n_sections=5)

    def run(i1, i2, fr, rf, r1, r2, **kw):
        res = fc_mod.reconstruct(i1, i2, fr, r1, r2, S["L_CM"], ts.F35, rf, matching="strict", **kw)
        ori = fc_mod.orient(res)
        s = fc_mod.analyze_orientation(ori, params, res.sigma_z_mm).summary["Shear"]
        return res, ori.dip_deg, s["Rq"]

    ref_res, dip0, rq0 = run(
        S["img1"], S["img2"], fc_mod.polygon_mask((h, w), S["fr_pts"]),
        fc_mod.polygon_mask((h, w), S["ref_pts"]), S["r1"], S["r2"],
    )  # fmt: skip
    args = (
        d_img(S["img1"]), d_img(S["img2"]), fc_mod.polygon_mask((h, w), d_pts(S["fr_pts"])),
        fc_mod.polygon_mask((h, w), d_pts(S["ref_pts"])), d_pts(S["r1"]), d_pts(S["r2"]),
    )  # fmt: skip
    _bad, dip_bad, rq_bad = run(*args)
    good, dip_good, rq_good = run(*args, camera=cam)
    assert good.camera_source == "calibration" and good.lens_corrected
    assert good.median_epi_err_px < 0.5 * _bad.median_epi_err_px  # the epipolar geometry fits again
    assert abs(dip_bad - dip0) > 1.0  # uncorrected distortion tilts the reconstructed surface ...
    assert abs(dip_good - dip0) < 0.4  # ... and the calibrated camera removes that tilt
    assert (
        abs(rq_good / rq0 - 1) < 0.06
    )  # the roughness itself is hardly affected once the pose is refined
    assert abs(good.f35_mm - ts.F35) < 1e-6 and ref_res.camera_source == ""


def test_calibration_command_line_and_unreadable_files(calibration, tmp_path, capsys):
    from fractometry import cli

    assert cli.calibrate_main(["/no/such/photo.jpg"]) == 2
    assert "error" in capsys.readouterr().out.lower()

    out = tmp_path / "camera.json"
    files = calibration.used_files + [str(tmp_path / "missing.png")]
    assert (
        cli.calibrate_main(files + ["--pattern", "9x6", "--square", "25", "--out", str(out)]) == 0
    )
    text = capsys.readouterr().out
    assert "Rejected missing.png" in text and "Reprojection RMS" in text
    loaded = cm.CameraModel.load(out)
    assert (
        loaded.fx == pytest.approx(calibration.model.fx, rel=1e-6)
        and loaded.source == "calibration"
    )


def test_settings_and_calibrations_saved_under_the_old_name_are_copied_once(tmp_path):
    from fractometry import userfiles as uf

    old_cfg, old_dir = tmp_path / "old.json", tmp_path / "old_cams"
    old_cfg.write_text('{"focal_mode": "manual"}')
    old_dir.mkdir()
    (old_dir / "cam.json").write_text("{}")
    new_cfg, new_dir = tmp_path / "new.json", tmp_path / "new_cams"

    done = uf.migrate_legacy_files(new_cfg, new_dir, old_cfg, old_dir)
    assert (
        len(done) == 2
        and new_cfg.read_text() == old_cfg.read_text()
        and (new_dir / "cam.json").is_file()
    )
    assert old_cfg.is_file() and old_dir.is_dir()  # the old files stay

    new_cfg.write_text('{"focal_mode": "auto"}')  # a later change must not be overwritten
    assert uf.migrate_legacy_files(new_cfg, new_dir, old_cfg, old_dir) == []
    assert new_cfg.read_text() == '{"focal_mode": "auto"}'


def test_image_format_check_ignores_resolution_and_exif_rotation(tmp_path):
    a = cm.ExifInfo(
        "samsung", "SM-C5000", 4.0, 28.0, 4608, 3456, 6
    )  # stored landscape, shown portrait
    b = cm.ExifInfo("samsung", "SM-C5000", 4.0, 28.0, 3456, 4608, 1)  # stored portrait
    c = cm.ExifInfo(
        "samsung", "SM-C5000", 4.0, 28.0, 3000, 4000, 1
    )  # same 3:4 format, fewer pixels
    d = cm.ExifInfo(
        "samsung", "SM-C5000", 4.0, 28.0, 4608, 2592, 1
    )  # 16:9: another picture mode or a crop
    e = cm.ExifInfo("samsung", "SM-C5000", 4.0, 28.0, 4608, 3456, 1)  # landscape, shown landscape
    assert a.shown_size == (3456, 4608)
    assert not cm.resolve_camera((1800, 2400), a, b, profile_dir=tmp_path).warnings
    same_format = cm.resolve_camera((1800, 2400), b, c, profile_dir=tmp_path)
    assert not same_format.warnings and any("resolutions differ" in n for n in same_format.notes)
    assert any(
        "different formats" in w
        for w in cm.resolve_camera((1800, 2400), b, d, profile_dir=tmp_path).warnings
    )
    assert any(
        "different formats" in w
        for w in cm.resolve_camera((1800, 2400), b, e, profile_dir=tmp_path).warnings
    )
