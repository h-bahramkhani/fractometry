# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test of the Qt interface without a display (QT_QPA_PLATFORM=offscreen).

Drives the real window with real Qt mouse events on a synthetic photo pair: annotation tools, zoom, the worker
thread, reconstruction, analysis, shear-direction tuning, statistics controls, every export and the session file.
"""

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QPoint, QPointF, Qt, QThread  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import synthetic_scene as ts  # noqa: E402
from fractometry import gui  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def env(qapp, monkeypatch, tmp_path):
    """Replaces modal dialogs by recorders and queues the file names the 'user' picks."""
    e = SimpleNamespace(popups=[], paths=[], asked=0, tmp=tmp_path, app=qapp)

    def record(kind):
        def fn(*args, **kwargs):
            e.popups.append((kind, str(args[2])[:100]))
            return QMessageBox.StandardButton.Ok

        return staticmethod(fn)

    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, record(kind))
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
    )

    def pick(*args, **kwargs):
        e.asked += 1
        return (e.paths.pop(0) if e.paths else "", "")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(pick))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(pick))
    monkeypatch.setattr(gui, "CONFIG_PATH", tmp_path / "config.json")
    return e


def spin(app, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        time.sleep(0.02)


def wait(app, condition, timeout=300):
    t0 = time.time()
    while not condition() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.05)
    assert condition(), "timed out"


def test_full_workflow(env):
    app, tmp = env.app, env.tmp
    w = gui.MainWindow()
    w.show()
    idle = lambda: w.worker_thread is None  # noqa: E731

    S = ts.build_scene("both", roi_half=(5.0, 2.5), roi_rot=25.0)
    cv2.imwrite(str(tmp / "i1.png"), S["img1"])
    cv2.imwrite(str(tmp / "i2.png"), S["img2"])
    env.paths += [str(tmp / "i1.png"), str(tmp / "i2.png")]
    w.load_image(1)
    w.load_image(2)
    assert w.img1 is not None and w.img2 is not None

    # ---- annotation tools with real mouse events
    v = w.view1
    v.resize(900, 700)
    app.processEvents()
    p = QPointF(300, 250)
    before = v.image_point(p)
    v._zoom_at(1.15, p)
    v._zoom_at(1.15, p)
    v._zoom_at(1 / 1.15, p)
    after = v.image_point(p)
    assert (
        np.hypot(before[0] - after[0], before[1] - after[1]) < 0.5
    )  # zoom is anchored at the cursor
    v.fit()
    v.set_mode("fracture")
    for xy in [(300, 250), (500, 250), (500, 400), (300, 400)]:
        QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(*xy))
    QTest.mouseDClick(
        v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(300, 400)
    )
    assert len(v.polys["fracture"]) == 4 and v.closed["fracture"]
    v.clear_active()
    v.set_mode("ruler")
    QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(300, 300))
    QTest.mouseMove(v, QPoint(450, 310))
    QTest.mouseRelease(
        v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(450, 310)
    )
    assert v.ruler is not None and len(v.ruler) == 2

    # ---- the scene itself
    v.ruler, v.polys["fracture"], v.closed["fracture"] = None, [], False
    v.set_mode("fracture")
    w.view1.polys["fracture"] = [tuple(map(float, q)) for q in S["fr_pts"]]
    w.view1.closed["fracture"] = True
    w.view1.polys["reference"] = [tuple(map(float, q)) for q in S["ref_pts"]]
    w.view1.closed["reference"] = True
    w.view1.ruler = [tuple(map(float, q)) for q in S["r1"]]
    w.view2.ruler = [tuple(map(float, q)) for q in S["r2"]]
    w.focal.setValue(ts.F35)
    w.ruler_len.setValue(S["L_CM"])
    w.specimen.setText("QT TEST")
    w.update_mark_status()

    # ---- reconstruction runs in a worker thread, but its completion must run in the GUI thread
    threads = []
    original = w._orientation_text
    w._orientation_text = lambda: (
        threads.append(QThread.currentThread() == app.thread()),
        original(),
    )[1]
    w.reconstruct()
    wait(app, lambda: w.ori is not None and idle())
    assert abs(w.ori.dip_deg - ts.DIP) < 1.5 and threads and all(threads)

    # ---- analysis, shear-direction tuning, statistics controls
    w.analyze()
    wait(app, lambda: w.ana is not None and idle())
    spin(app, 0.3)
    assert w.stats_table.rowCount() == len(gui.fc.STAT_ROWS) and w.profile_table.rowCount() >= 10
    base = w.ori.shear_base_deg
    w.shear_offset.setValue(
        10.0
    )  # typing a value re-analyses automatically and keeps all results visible
    spin(app, 0.9)
    wait(app, idle)
    spin(app, 0.3)
    assert w.ana is not None and w.ana.theta_deg == pytest.approx(base + 10.0)
    assert len(w.plot_panels["ortho"].figure.axes) == 1
    w.shear_offset.setValue(0.0)
    spin(app, 0.9)
    wait(app, idle)
    w.hmode.setCurrentText("Width")
    w.hval.setValue(0.1)
    spin(app, 0.8)
    w.table_kind.setCurrentText("Height histogram")
    spin(app, 0.8)
    assert w.stats_table.rowCount() > 10

    # ---- exports and the master table (asks for its file only once)
    names = ["r.pdf", "r.txt", "r.csv", "r.stats.csv", "r.xyz", "r.png"]
    env.paths += [str(tmp / n) for n in names]
    w.export_pdf()
    w.export_txt()
    w.export_csv()
    w.export_stats_csv()
    w.export_xyz()
    w.tabs.setCurrentIndex(2)
    w.export_png()
    for n in names:
        assert (tmp / n).stat().st_size > 100, n
    env.asked = 0
    env.paths += [str(tmp / "master.csv")] * 2
    w.add_master()
    w.add_master()
    assert env.asked == 1
    assert len((tmp / "master.csv").read_text(encoding="utf-8-sig").strip().splitlines()) == 3

    # ---- session round trip
    env.paths[:] = [str(tmp / "s.json")]
    w.save_session()
    w.view1.polys["fracture"], w.view1.ruler = [], None
    w.specimen.setText("x")
    env.paths[:] = [str(tmp / "s.json")]
    w.open_session()
    spin(app, 0.3)
    assert len(w.view1.polys["fracture"]) == 4 and w.view1.ruler is not None
    assert w.specimen.text() == "QT TEST"
    assert not [p for p in env.popups if p[0] == "critical"], env.popups
    w.close()
