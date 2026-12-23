# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Builds the example data set (examples/synthetic_pair) and the README screenshots from the synthetic test scene.

    QT_QPA_PLATFORM=offscreen python tools/make_readme_figures.py

Everything is synthetic: no real specimen data are used.
"""

import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import synthetic_scene as ts  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from fractometry import gui  # noqa: E402

OUT_IMG = ROOT / "docs" / "images" / "synthetic"
OUT_EX = ROOT / "examples" / "synthetic_pair"


def main():
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_EX.mkdir(parents=True, exist_ok=True)
    S = ts.build_scene("both", roi_half=(5.0, 2.5), roi_rot=25.0)
    for n in (1, 2):
        cv2.imwrite(str(OUT_EX / f"pair_{n}.jpg"), S[f"img{n}"], [cv2.IMWRITE_JPEG_QUALITY, 90])
    fr = [[float(a), float(b)] for a, b in S["fr_pts"]]
    ref = [[float(a), float(b)] for a, b in S["ref_pts"]]
    session = {
        "version": 2,
        "specimen": "Synthetic example",
        "image1": "pair_1.jpg",
        "image2": "pair_2.jpg",
        "f35": ts.F35,
        "focal_mode": "manual",
        "camera_file": None,
        "ruler_len": S["L_CM"],
        "fracture": fr,
        "reference": ref,
        "fracture_closed": True,
        "reference_closed": True,
        "ruler1": [[float(a), float(b)] for a, b in S["r1"]],
        "ruler2": [[float(a), float(b)] for a, b in S["r2"]],
        "sections": 5,
        "dx": 0.5,
        "window": 100.0,
        "smooth": 0.0,
        "matching": "auto",
        "shear_offset": 0.0,
        "max_dim": "2400",
    }
    (OUT_EX / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(gui.build_style())
    paths = []
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (paths.pop(0), ""))
    w = gui.MainWindow()
    w.resize(1500, 950)
    w.show()
    paths += [str(OUT_EX / "session.json")]
    w.open_session()
    app.processEvents()

    def pump(cond, timeout=300):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            app.processEvents()
            time.sleep(0.05)

    def shot(name, tab):
        w.tabs.setCurrentIndex(tab)
        for _ in range(10):
            app.processEvents()
            time.sleep(0.05)
        im = w.grab().toImage()
        im.save(str(OUT_IMG / name))

    shot("gui_1_images.png", 0)
    w.reconstruct()
    pump(lambda: w.ori is not None and w.worker_thread is None)
    w.color_mode.setCurrentText("Height")
    w.analyze()
    pump(lambda: w.ana is not None and w.worker_thread is None)
    shot("gui_2_surface.png", 1)
    shot("gui_3_jrc.png", 3)
    shot("gui_4_orthophoto.png", 6)
    s = w.ana.summary
    print("dip %.1f dip_dir %.1f" % (w.ori.dip_deg, w.ori.dip_dir_deg))
    for d in ("Shear", "Perp"):
        print(
            d,
            {
                k: round(float(s[d][k]), 3)
                for k in ("Ra", "Rq", "Z2", "JRC_TC", "JRC_YV", "JRC_TG", "noise_share")
            },
        )
    print({k: round(float(v), 4) for k, v in w.ana.surface.items()})
    w.close()


if __name__ == "__main__":
    main()
