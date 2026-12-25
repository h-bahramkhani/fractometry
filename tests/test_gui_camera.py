# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Focal-length source handling in the Qt window (fast, no reconstruction)."""

import json

import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")
from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from fractometry import camera as cm  # noqa: E402
from fractometry import gui  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def env(qapp, monkeypatch, tmp_path):
    paths = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (paths.pop(0) if paths else "", "")),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (paths.pop(0) if paths else "", "")),
    )
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(
            QMessageBox, kind, staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
        )
    monkeypatch.setattr(gui, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(cm, "PROFILE_DIR", tmp_path / "cameras")
    return paths


def _photo(path, f35=28, make="samsung", model="SM-C5000", size=(1200, 900)):
    rng = np.random.default_rng(1)
    im = Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype("uint8"))
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = make, model
    if f35:
        ex.get_ifd(0x8769)[0xA405] = f35
    im.save(path, exif=ex, quality=90)
    return str(path)


def test_exif_is_written_and_read_back(tmp_path):
    info = cm.read_exif(_photo(tmp_path / "a.jpg"))
    assert (info.make, info.model, info.f35_mm) == ("samsung", "SM-C5000", 28.0)
    assert info.label == "samsung SM-C5000"
    assert (info.width, info.height) == (1200, 900)


def test_focal_source_modes(env, tmp_path):
    w = gui.MainWindow()
    assert w.focal_mode.currentData() == "auto" and w.camera is None
    env += [_photo(tmp_path / "i1.jpg"), _photo(tmp_path / "i2.jpg")]
    w.load_image(1)
    assert w.camera.source == "exif" and w.camera.f35_mm == pytest.approx(28.0)
    assert w.focal.value() == pytest.approx(28.0) and not w.focal.isEnabled()
    assert "EXIF" in w.focal_note.text()
    w.load_image(2)
    assert "⚠" not in w.focal_note.text()

    # the second photograph was taken with another focal length: warn
    env.append(_photo(tmp_path / "i3.jpg", f35=33))
    w.load_image(2)
    assert "⚠" in w.focal_note.text() and w.cam_warnings

    # manual
    w.focal_mode.setCurrentIndex(w.focal_mode.findData("manual"))
    assert w.focal.isEnabled()
    w.focal.setValue(35.0)
    assert w.camera.source == "manual" and w.camera.f35_mm == pytest.approx(35.0)

    # calibration file
    model = cm.CameraModel.from_f35(30.0, 1200, 900, "calibration", "samsung SM-C5000")
    model.dist = [-0.05, 0.01, 0.0, 0.0, 0.0]
    model.rms_px = 0.31
    f = tmp_path / "cam.json"
    model.save(f)
    env.append(str(f))
    w.load_camera_file_clicked()
    assert w.focal_mode.currentData() == "calibration"
    assert w.camera.source == "calibration" and w.camera.has_distortion()
    assert w.focal.value() == pytest.approx(30.0)
    assert "0.31" in w.focal_note.text()

    # a calibration for another image size is refused with an explanation, never applied silently
    wrong = cm.CameraModel.from_f35(30.0, 1200, 675, "calibration")
    w.cam_file_model = wrong
    w._update_camera()
    assert w.camera is None and "aspect ratio" in w.focal_note.text()


def test_missing_exif_keeps_the_value_editable(env, tmp_path):
    w = gui.MainWindow()
    env.append(_photo(tmp_path / "n.jpg", f35=None, make="", model=""))
    w.load_image(1)
    assert w.camera.source == "default" and w.focal.isEnabled() and "⚠" in w.focal_note.text()
    w.focal.setValue(31.0)
    assert w.camera.source == "manual" and w.camera.f35_mm == pytest.approx(31.0)


def test_session_keeps_the_focal_source(env, tmp_path):
    w = gui.MainWindow()
    env += [_photo(tmp_path / "i1.jpg"), _photo(tmp_path / "i2.jpg")]
    w.load_image(1)
    w.load_image(2)
    w.focal_mode.setCurrentIndex(w.focal_mode.findData("manual"))
    w.focal.setValue(33.0)
    env.append(str(tmp_path / "s.json"))
    w.save_session()
    w2 = gui.MainWindow()
    env.append(str(tmp_path / "s.json"))
    w2.open_session()
    assert w2.focal_mode.currentData() == "manual"
    assert w2.camera.f35_mm == pytest.approx(33.0)


def test_defaults_and_old_settings(env, tmp_path):
    assert gui.MainWindow().color_mode.currentText() == "Height"
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"color": "Photo colour"}))  # written by v0.1
    assert gui.MainWindow().color_mode.currentText() == "Height"
    w = gui.MainWindow()
    w.color_mode.setCurrentText("Photo colour")
    w.save_config()
    assert gui.MainWindow().color_mode.currentText() == "Photo colour"  # a choice made now is kept


def test_style_arrows_and_icons_are_packaged():
    css = gui.build_style()
    assert "@UP@" not in css and "@DOWN@" not in css
    for name in ("arrow_up.png", "arrow_down.png", "icon.png", "icon.ico"):
        assert (gui.RES_DIR / name).is_file(), name


def _wait(app, cond, timeout=300):
    import time

    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.05)
    assert cond(), "timed out"


def test_session_with_moved_images_is_found_next_to_the_session_file(env, tmp_path):
    import shutil
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "examples" / "synthetic_pair"
    for n in (src / "pair_1.jpg", src / "pair_2.jpg"):
        shutil.copy(n, tmp_path / n.name)
    d = json.loads((src / "session.json").read_text())
    d["image1"], d["image2"] = r"C:\Users\someone\old folder\pair_1.jpg", "/old/computer/pair_2.jpg"
    (tmp_path / "s.json").write_text(json.dumps(d))
    w = gui.MainWindow()
    env.append(str(tmp_path / "s.json"))
    w.open_session()
    assert w.img1 is not None and w.img2 is not None
    assert w.view1.closed["fracture"] and w.view1.ruler is not None and w.camera is not None


@pytest.mark.slow
def test_bundled_example_reproduces_the_documented_numbers(env, qapp):
    from pathlib import Path

    w = gui.MainWindow()
    env.append(
        str(Path(__file__).resolve().parents[1] / "examples" / "synthetic_pair" / "session.json")
    )
    w.open_session()
    w.reconstruct()
    _wait(qapp, lambda: w.ori is not None and w.worker_thread is None)
    w.analyze()
    _wait(qapp, lambda: w.ana is not None and w.worker_thread is None)
    s = w.ana.summary["Shear"]
    info = f"dip {w.ori.dip_deg:.2f} Rq {s['Rq']:.3f} Z2 {s['Z2']:.3f}; {w.recon.quality_line()}"
    assert w.ori.dip_deg == pytest.approx(40.0, abs=0.8), info
    assert s["Rq"] == pytest.approx(0.57, abs=0.06), info
    assert s["Z2"] == pytest.approx(0.30, abs=0.04), info
    assert round(s["JRC_TG"]) == pytest.approx(15, abs=2), info
    assert w.ana.surface["Rs"] == pytest.approx(1.09, abs=0.02), info


@pytest.mark.slow
def test_granite_example_reproduces_the_documented_picture(env, qapp):
    from pathlib import Path

    w = gui.MainWindow()
    env.append(
        str(Path(__file__).resolve().parents[1] / "examples" / "granite_gr3" / "session.json")
    )
    w.open_session()
    assert (
        w.camera.source == "exif" and w.camera.f35_mm == pytest.approx(28.0) and not w.cam_warnings
    )
    w.reconstruct()
    _wait(qapp, lambda: w.ori is not None and w.worker_thread is None)
    w.analyze()
    _wait(qapp, lambda: w.ana is not None and w.worker_thread is None)
    info = f"dip {w.ori.dip_deg:.2f} dipdir {w.ori.dip_dir_deg:.1f}; {w.recon.quality_line()}"
    assert w.ori.dip_deg == pytest.approx(
        13.0, abs=3.0
    ), info  # short baseline: the dip is only known to ~2 deg
    assert w.recon.triang_angle_deg == pytest.approx(3.6, abs=0.7), info
    s = w.ana.summary["Shear"]
    assert 0.35 < s["Z2"] < 0.8 and s["JRC_sat_frac"] >= 0.5 and s["noise_share"] < 0.5
    assert any("beyond the range of the JRC correlations" in x for x in w.ana.warnings)
