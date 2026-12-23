# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""PySide6 interface for Fractometry.

Workflow: load two photos, mark the fracture ROI, an optional horizontal reference ROI and two ruler
ticks, reconstruct, analyse. All numerical work is done by ``core`` (no GUI code in it); this module only
collects inputs, runs the calculations in a worker thread and displays the results.
"""

from __future__ import annotations
import json
import os
import re
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QObject, QThread, Signal, QPointF, QRectF, QTimer
from PySide6.QtGui import (
    QAction,
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
    QIcon,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QFileDialog,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QTabWidget,
    QSplitter,
    QScrollArea,
    QProgressBar,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QHeaderView,
    QDialog,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from . import __version__
from . import core as fc
from . import plots as fp
from . import report as frep
from .branding import APP_NAME, APP_TAGLINE, AUTHOR, COPYRIGHT_YEAR, EMAIL, LINKEDIN
from .userfiles import CONFIG_PATH, migrate_legacy_files
from .camera import (
    CameraError,
    CameraModel,
    calibrate_checkerboard,
    read_exif,
    resolve_camera,
    save_profile,
)

RES_DIR = Path(__file__).parent / "resources"
UI_VERSION = 2  # bump when a default changes that old saved settings would otherwise override
FOCAL_MODES = [
    ("Auto", "auto"),
    ("EXIF only", "exif"),
    ("Manual", "manual"),
    ("Calibration file", "calibration"),
]
WARN_STYLE = "color:#b45309;font-size:8pt"
NOTE_STYLE = "color:#64748b;font-size:8pt"
TAB_KEYS = ["images", "3d", "prof", "jrc", "stat", "map", "ortho"]
TAB_TITLES = [
    "1. Images",
    "2. 3D surface",
    "3. Profiles",
    "4. JRC per profile",
    "5. Statistics",
    "6. Height map & anisotropy",
    "7. Orthophoto",
]

STYLE = """
QMainWindow, QWidget { background:#f3f5f8; color:#17212f; font-family:'Segoe UI'; font-size:9pt; }
QGroupBox { background:#fff; border:1px solid #d9e1eb; border-radius:8px; margin-top:12px; padding:10px 8px 8px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; color:#24435f; }
QPushButton { background:#e8edf4; border:1px solid #cbd5e1; border-radius:5px; padding:6px 9px; }
QPushButton:hover { background:#dce8f5; } QPushButton#primary { background:#1769aa; color:white; border:0; font-weight:600; }
QPushButton:disabled { color:#929ba6; background:#edf0f3; }
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QTableWidget { background:white; border:1px solid #cbd5df; border-radius:4px; padding:4px; }
QTabWidget::pane { border:1px solid #d7dfe8; background:white; border-radius:6px; }
QTabBar::tab { background:#e8edf3; padding:8px 12px; margin-right:2px; border-top-left-radius:5px; border-top-right-radius:5px; }
QTabBar::tab:selected { background:white; color:#1769aa; font-weight:600; }
QProgressBar { border:1px solid #cbd5df; border-radius:4px; background:white; text-align:center; height:12px; }
QProgressBar::chunk { background:#2782bd; border-radius:3px; }
QToolBar { spacing:5px; border:0; background:#e9eef4; padding:4px; }
QSpinBox, QDoubleSpinBox { padding-right:22px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:18px; border-left:1px solid #cbd5df; border-bottom:1px solid #cbd5df; border-right:1px solid #cbd5df; border-top:1px solid #cbd5df; border-top-right-radius:4px; background:#eef2f7; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:18px; border-left:1px solid #cbd5df; border-right:1px solid #cbd5df; border-bottom:1px solid #cbd5df; border-bottom-right-radius:4px; background:#eef2f7; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background:#dce8f5; }
QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed, QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed { background:#c5d8ee; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url(@UP@); width:10px; height:10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url(@DOWN@); width:10px; height:10px; }
QComboBox { padding-right:24px; }
QComboBox::drop-down { subcontrol-origin:padding; subcontrol-position:center right; width:20px; border-left:1px solid #cbd5df; border-top-right-radius:4px; border-bottom-right-radius:4px; background:#eef2f7; }
QComboBox::down-arrow { image:url(@DOWN@); width:10px; height:10px; }
"""


def build_style() -> str:
    """Application stylesheet with the arrow images resolved to the installed resource files."""
    return STYLE.replace("@UP@", (RES_DIR / "arrow_up.png").as_posix()).replace(
        "@DOWN@", (RES_DIR / "arrow_down.png").as_posix()
    )


class ImageAnnotator(QWidget):
    """High-quality image canvas with cursor-centred zoom, pan, polygon and ruler tools."""

    changed = Signal()
    entered = Signal()
    COLORS = {"fracture": "#ff496c", "reference": "#35b8ff"}

    def __init__(self, title: str, allow_rois=True):
        super().__init__()
        self.allow_rois = allow_rois
        self.image = None
        self.pix = None
        self.mode = "fracture"
        self.polys = {"fracture": [], "reference": []}
        self.closed = {"fracture": False, "reference": False}
        self.ruler = []
        self.zoom = 1.0
        self.offset = QPointF(0, 0)
        self._pan = None
        self._ruler_drag = False
        self.setMinimumSize(320, 260)
        self.setMouseTracking(True)
        self.setToolTip(title)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_image(self, image):
        self.image = image.copy() if image is not None else None
        self.pix = None
        if self.image is not None:
            h, w = self.image.shape[:2]
            if self.image.ndim == 2:
                q = QImage(self.image.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
            else:
                rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
                q = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self.pix = QPixmap.fromImage(q)
        self.polys = {"fracture": [], "reference": []}
        self.closed = {"fracture": False, "reference": False}
        self.ruler = []
        self.fit()

    def clear_image(self):
        self.image = None
        self.pix = None
        self.polys = {"fracture": [], "reference": []}
        self.closed = {"fracture": False, "reference": False}
        self.ruler = []
        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.setCursor(
            Qt.CursorShape.CrossCursor
            if mode in ("fracture", "reference", "ruler")
            else Qt.CursorShape.ArrowCursor
        )

    def _base_scale(self):
        if self.pix is None:
            return 1.0
        return (
            min(
                max(1, self.width() - 8) / self.pix.width(),
                max(1, self.height() - 8) / self.pix.height(),
            )
            * 0.95
        )

    def _scale(self):
        return self._base_scale() * self.zoom

    def _origin(self):
        if self.pix is None:
            return QPointF(0, 0)
        s = self._scale()
        return (
            QPointF(
                (self.width() - self.pix.width() * s) / 2,
                (self.height() - self.pix.height() * s) / 2,
            )
            + self.offset
        )

    def image_point(self, pos):
        if self.pix is None:
            return None
        o = self._origin()
        s = self._scale()
        x = (pos.x() - o.x()) / s
        y = (pos.y() - o.y()) / s
        if 0 <= x < self.pix.width() and 0 <= y < self.pix.height():
            return (float(x), float(y))
        return None

    def fit(self):
        self.zoom = 1.0
        self.offset = QPointF(0, 0)
        self.update()

    def _zoom_at(self, f, pos):
        if self.pix is None:
            return
        old = self._scale()
        o = self._origin()
        ix = (pos.x() - o.x()) / old
        iy = (pos.y() - o.y()) / old
        self.zoom = float(np.clip(self.zoom * f, 0.05, 20))
        new = self._scale()
        base_x = (self.width() - self.pix.width() * new) / 2
        base_y = (self.height() - self.pix.height() * new) / 2
        self.offset = QPointF(pos.x() - ix * new - base_x, pos.y() - iy * new - base_y)
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update()

    def enterEvent(self, e):
        self.entered.emit()
        super().enterEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#18212b"))
        if self.pix is None:
            p.setPen(QColor("#aeb9c6"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Load an image to begin")
            return
        s = self._scale()
        o = self._origin()
        target = QRectF(o.x(), o.y(), self.pix.width() * s, self.pix.height() * s)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawPixmap(target, self.pix, QRectF(self.pix.rect()))
        p.save()
        p.translate(o)
        p.scale(s, s)
        for key, pts in self.polys.items():
            if not pts:
                continue
            col = QColor(self.COLORS[key])
            p.setPen(QPen(col, 2.0 / s))
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 38))
            poly = QPolygonF([QPointF(*pt) for pt in pts])
            if self.closed[key] and len(pts) > 2:
                p.drawPolygon(poly)
            elif len(pts) > 1:
                p.drawPolyline(poly)
            for pt in pts:
                p.drawEllipse(QPointF(*pt), 3.2 / s, 3.2 / s)
        if self.ruler:
            p.setPen(QPen(QColor("#ffe45c"), 2.2 / s))
            for pt in self.ruler:
                p.drawEllipse(QPointF(*pt), 4 / s, 4 / s)
            if len(self.ruler) == 2:
                p.drawLine(QPointF(*self.ruler[0]), QPointF(*self.ruler[1]))
        p.restore()

    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        pt = self.image_point(e.position())
        if pt is None:
            return
        if self.mode == "ruler":
            self._ruler_drag = True
            self.ruler = [pt, pt]
        elif self.allow_rois:
            if self.closed[self.mode]:
                self.polys[self.mode] = []
                self.closed[self.mode] = False
            self.polys[self.mode].append(pt)
            self.changed.emit()
        self.update()

    def mouseMoveEvent(self, e):
        if self._pan is not None:
            d = e.position() - self._pan
            self.offset += d
            self._pan = e.position()
            self.update()
            return
        if self._ruler_drag and self.ruler:
            pt = self.image_point(e.position())
            if pt is not None:
                self.ruler[1] = pt
                self.update()

    def mouseReleaseEvent(self, e):
        if e.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = None
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if self.mode in ("fracture", "reference", "ruler")
                else Qt.CursorShape.ArrowCursor
            )
            return
        if e.button() == Qt.MouseButton.LeftButton and self._ruler_drag:
            self._ruler_drag = False
            if (
                len(self.ruler) == 2
                and np.hypot(
                    self.ruler[1][0] - self.ruler[0][0], self.ruler[1][1] - self.ruler[0][1]
                )
                < 3
            ):
                self.ruler = []
            self.changed.emit()
            self.update()

    def mouseDoubleClickEvent(self, e):
        self.close_active()

    def wheelEvent(self, e):
        self._zoom_at(1.15 if e.angleDelta().y() > 0 else 1 / 1.15, e.position())

    def undo(self):
        if self.mode == "ruler":
            self.ruler = []
        elif self.polys[self.mode]:
            self.polys[self.mode].pop()
            self.closed[self.mode] = False
        self.changed.emit()
        self.update()

    def close_active(self):
        if self.mode in self.polys and self.allow_rois and len(self.polys[self.mode]) >= 3:
            self.closed[self.mode] = True
            self.changed.emit()
            self.update()

    def cancel_active(self):
        if self.mode in self.polys and not self.closed[self.mode]:
            self.polys[self.mode] = []
            self.changed.emit()
            self.update()
        elif self.mode == "ruler":
            self.ruler = []
            self.changed.emit()
            self.update()

    def clear_active(self):
        if self.mode == "ruler":
            self.ruler = []
        elif self.mode in self.polys:
            self.polys[self.mode] = []
            self.closed[self.mode] = False
        self.changed.emit()
        self.update()

    def polygon_mask(self, key):
        if self.image is None or len(self.polys[key]) < 3:
            return None
        return fc.polygon_mask(self.image.shape[:2], self.polys[key])


class PlotPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.figure = Figure(figsize=(8, 6), dpi=110, tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(450, 350)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.addWidget(self.canvas)

    def draw(self, fn, *args, **kwargs):
        self.figure.clear()
        result = fn(self.figure, *args, **kwargs)
        self.canvas.draw_idle()
        return result


class Worker(QObject):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(lambda s: self.progress.emit(str(s))))
        except Exception:
            self.failed.emit(traceback.format_exc())


class CalibrationDialog(QDialog):
    """Checkerboard calibration: choose photographs, board geometry, run, inspect the report, accept."""

    def __init__(self, parent, start_dir):
        super().__init__(parent)
        self.setWindowTitle("Camera calibration (checkerboard)")
        self.resize(680, 560)
        self.start_dir = start_dir
        self.files = []
        self.model = None
        self.saved_path = None
        lay = QVBoxLayout(self)
        intro = QLabel(
            "Photograph a FLAT printed checkerboard 15-25 times with the lens settings used for the specimens "
            "(same zoom and focus distance, no digital zoom), tilting the board in different directions and "
            "filling much of the frame. Enter the number of INNER corners (a board of 10 x 7 squares has 9 x 6) "
            "and the printed size of one square."
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.cols = QSpinBox()
        self.cols.setRange(3, 40)
        self.cols.setValue(9)
        self.rows = QSpinBox()
        self.rows.setRange(3, 40)
        self.rows.setValue(6)
        self.square = QDoubleSpinBox()
        self.square.setRange(0.5, 500)
        self.square.setDecimals(2)
        self.square.setValue(25.0)
        self.square.setSuffix(" mm")
        form.addRow("Inner corners, columns", self.cols)
        form.addRow("Inner corners, rows", self.rows)
        form.addRow("Square size", self.square)
        lay.addLayout(form)
        row = QHBoxLayout()
        self.pick_btn = QPushButton("Choose photographs…")
        self.pick_btn.clicked.connect(self.pick)
        self.count_label = QLabel("No photographs selected.")
        row.addWidget(self.pick_btn)
        row.addWidget(self.count_label, 1)
        lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        self.run_btn = QPushButton("Calibrate")
        self.run_btn.setObjectName("primary")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run)
        self.save_btn = QPushButton("Save camera file…")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_file)
        self.use_btn = QPushButton("Use this calibration")
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self.accept)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        for b in (self.run_btn, self.save_btn, self.use_btn, cancel):
            buttons.addWidget(b)
        lay.addLayout(buttons)

    def pick(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Checkerboard photographs",
            self.start_dir,
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)",
        )
        if paths:
            self.files = paths
            self.count_label.setText(f"{len(paths)} photographs selected.")
            self.run_btn.setEnabled(True)

    def run(self):
        self.model = None
        self.use_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.log.clear()

        def progress(msg):
            self.log.appendPlainText(msg)
            QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            rep = calibrate_checkerboard(
                self.files, (self.cols.value(), self.rows.value()), self.square.value(), progress
            )
        except CameraError as e:
            self.log.appendPlainText(f"\nFailed: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.log.appendPlainText("\n" + rep.text())
        self.model = rep.model
        self.use_btn.setEnabled(True)
        self.save_btn.setEnabled(True)

    def save_file(self):
        if self.model is None:
            return
        name = (self.model.label or "camera").replace(" ", "_") + "_calibration.json"
        p, _ = QFileDialog.getSaveFileName(
            self, "Save camera file", str(Path(self.start_dir) / name), "Camera file (*.json)"
        )
        if p:
            try:
                self.model.save(p)
                self.saved_path = p
                self.log.appendPlainText(f"Saved: {p}")
            except OSError as e:
                QMessageBox.critical(self, "Save camera file", str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{__version__} - {APP_TAGLINE}")
        self.resize(1660, 1000)
        self.setMinimumSize(1200, 760)
        self.cfg = self.load_config()
        self.img1 = self.img2 = None
        self.path1 = self.path2 = None
        self.exif1 = self.exif2 = None
        self.camera = None  # CameraModel used for the next reconstruction
        self.cam_warnings = []
        self.cam_file_model = None
        self.cam_file_path = None
        self.setWindowIcon(QIcon(str(RES_DIR / "icon.png")))
        cf = self.cfg.get("camera_file")
        if cf and Path(cf).is_file():
            try:
                self.cam_file_model, self.cam_file_path = CameraModel.load(cf), cf
            except CameraError:
                pass
        self.recon = self.ori = self.ana = None
        self._shear_timer = QTimer(self)
        self._shear_timer.setSingleShot(True)
        self._shear_timer.timeout.connect(self.apply_shear_offset)
        self._finish_cb = None
        self.worker_thread = None
        self.worker = None
        self.leveled = False
        self.art3d = None
        self.zoom3d = 1.0
        self._drag3d = False
        self._active_view = None
        self._mpl_cids = []
        self._last_dir = self.cfg.get("last_dir", "")
        self._build_ui()
        self._build_actions()
        self._connect_shortcuts()
        self.statusBar().showMessage("Ready — load two photographs of the same fracture surface.")

    def load_config(self):
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        if cfg.get("ui_version", 0) < UI_VERSION:
            cfg.pop("color", None)  # the 3D colour default changed to Height (relief)
            cfg["ui_version"] = UI_VERSION
        return cfg

    def save_config(self):
        self.cfg.update(
            ruler_len=self.ruler_len.value(),
            f35=(
                self.focal.value()
                if self.focal_mode.currentData() == "manual"
                else self.cfg.get("f35", 26)
            ),
            focal_mode=self.focal_mode.currentData(),
            camera_file=self.cam_file_path,
            dx=self.dx.value(),
            sections=self.sections.value(),
            window=self.window_mm.value(),
            smooth=self.smooth.value(),
            matching=self.matching.currentText(),
            max_dim=self.maxdim.currentText(),
            view=self.view_mode.currentText(),
            color=self.color_mode.currentText(),
            vexag=self.vexag.currentText(),
            detail=self.detail.currentText(),
            shear_offset=self.shear_offset.value(),
            h_mode=self.hmode.currentText(),
            h_val=self.hval.value(),
            a_mode=self.amode.currentText(),
            a_val=self.aval.value(),
            hist_y=self.hist_y.currentText(),
            table_kind=self.table_kind.currentText(),
        )
        try:
            CONFIG_PATH.write_text(json.dumps(self.cfg, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _tip(self, w, t):
        w.setToolTip(t)
        w.setStatusTip(t)
        return w

    def _spin(self, lo, hi, val, dec=2, step=None, suffix=""):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(dec)
        w.setValue(float(val))
        w.setSuffix(suffix)
        if step:
            w.setSingleStep(step)
        return w

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(6, 6, 6, 6)
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(
            430
        )  # the parameter panel needs about 410 px without a horizontal scroll bar
        scroll.setMaximumWidth(470)
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setSpacing(8)
        scroll.setWidget(panel)
        split.addWidget(scroll)
        title = QLabel("FRACTURE ANALYSIS")
        title.setStyleSheet("font-size:16pt;font-weight:700;color:#173b5e;padding:4px")
        v.addWidget(title)
        # Specimen / image loading
        g = QGroupBox("1 · Specimen and input images")
        f = QFormLayout(g)
        self.specimen = QLineEdit()
        self.specimen.setPlaceholderText("Specimen ID / name")
        self._tip(
            self.specimen, "Used in the PDF report, output file names and master specimen table."
        )
        f.addRow("Specimen", self.specimen)
        row = QHBoxLayout()
        self.load1 = QPushButton("Load Image 1")
        self.load2 = QPushButton("Load Image 2")
        self.load1.clicked.connect(lambda: self.load_image(1))
        self.load2.clicked.connect(lambda: self.load_image(2))
        row.addWidget(self.load1)
        row.addWidget(self.load2)
        f.addRow(row)
        self.focal_mode = QComboBox()
        for label, key in FOCAL_MODES:
            self.focal_mode.addItem(label, key)
        mode0 = self.cfg.get("focal_mode", "auto")
        if mode0 == "calibration" and self.cam_file_model is None:
            mode0 = "auto"
        self.focal_mode.setCurrentIndex(max(self.focal_mode.findData(mode0), 0))
        self._tip(
            self.focal_mode,
            "Where the camera intrinsics come from. Auto uses a saved checkerboard calibration for this camera "
            "when one exists, otherwise the EXIF 35 mm-equivalent focal length. A checkerboard calibration "
            "also corrects lens distortion and is the most accurate choice.",
        )
        f.addRow("Focal source", self.focal_mode)
        self.focal = self._spin(1, 300, self.cfg.get("f35", 26), 1, 0.5, " mm")
        self._tip(
            self.focal,
            "35 mm-equivalent focal length. Editable in Manual mode; otherwise it shows the value in use.",
        )
        f.addRow("Focal length", self.focal)
        crow = QHBoxLayout()
        self.calib_btn = QPushButton("Calibrate…")
        self.calib_load_btn = QPushButton("Load file…")
        self._tip(
            self.calib_btn,
            "Calibrate from 15-25 photographs of a flat checkerboard (focal length, principal point, lens distortion).",
        )
        self.calib_btn.clicked.connect(self.open_calibration)
        self.calib_load_btn.clicked.connect(self.load_camera_file_clicked)
        crow.addWidget(self.calib_btn)
        crow.addWidget(self.calib_load_btn)
        f.addRow(crow)
        self.focal_note = QLabel("The focal length source is applied when Image 1 is loaded.")
        self.focal_note.setWordWrap(True)
        self.focal_note.setStyleSheet(NOTE_STYLE)
        f.addRow(self.focal_note)
        self.focal_mode.currentIndexChanged.connect(self._on_focal_mode)
        self.focal.valueChanged.connect(self._on_focal_value)
        self.maxdim = QComboBox()
        self.maxdim.addItems(["2400", "3200", "4000"])
        self.maxdim.setCurrentText(str(self.cfg.get("max_dim", "2400")))
        self._tip(
            self.maxdim,
            "Maximum long-side working resolution. Larger values preserve finer 3D detail but require more memory and processing time. Change before loading/reloading images.",
        )
        f.addRow("Working resolution (px)", self.maxdim)
        self.ruler_len = self._spin(0.1, 100000, self.cfg.get("ruler_len", 15), 2, 0.5, " cm")
        self._tip(self.ruler_len, "Real distance between the two ruler ticks marked on Image 1.")
        f.addRow("Ruler tick distance", self.ruler_len)
        sr = QHBoxLayout()
        self.save_session_btn = QPushButton("Save session")
        self.open_session_btn = QPushButton("Open session")
        self.save_session_btn.clicked.connect(self.save_session)
        self.open_session_btn.clicked.connect(self.open_session)
        sr.addWidget(self.save_session_btn)
        sr.addWidget(self.open_session_btn)
        f.addRow(sr)
        v.addWidget(g)
        # Annotation tools
        g = QGroupBox("2 · Mark on the images")
        q = QVBoxLayout(g)
        self.tool = QComboBox()
        self.tool.addItem("Fracture ROI  [F]", "fracture")
        self.tool.addItem("Horizontal reference ROI  [H]", "reference")
        self.tool.addItem("Ruler line: drag tick to tick  [L]", "ruler")
        self.tool.currentIndexChanged.connect(self.change_tool)
        q.addWidget(self.tool)
        ar = QHBoxLayout()
        for label, fn, tip in [
            ("Undo", self.undo_active, "Undo the last vertex / remove ruler. Backspace or Ctrl+Z."),
            (
                "Close polygon",
                self.close_active,
                "Close the active polygon. Enter or double-click.",
            ),
            ("Cancel", self.cancel_active, "Cancel the polygon currently being drawn. Escape."),
            ("Clear layer", self.clear_active, "Remove the active annotation layer. Delete."),
            ("Fit", self.fit_images, "Fit both images in their view. Home."),
        ]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            self._tip(b, tip)
            ar.addWidget(b)
        q.addLayout(ar)
        self.mark_label = QLabel(
            "Image 1: mark fracture boundary, optional horizontal reference area and ruler."
        )
        self.mark_label.setWordWrap(True)
        q.addWidget(self.mark_label)
        v.addWidget(g)
        # Reconstruction settings
        g = QGroupBox("3 · 3D reconstruction")
        f = QFormLayout(g)
        self.matching = QComboBox()
        self.matching.addItems(["auto", "strict", "normal", "permissive"])
        self.matching.setCurrentText(self.cfg.get("matching", "auto"))
        self._tip(
            self.matching,
            "Auto (recommended) tries the most accurate setting first and only falls back to smoother ones when too little of the surface matches. Smoother settings (normal, permissive) bias the roughness low.",
        )
        f.addRow("Dense matching", self.matching)
        self.reconstruct_btn = QPushButton("Reconstruct 3D & orientation  ·  Ctrl+R")
        self.reconstruct_btn.setObjectName("primary")
        self.reconstruct_btn.clicked.connect(self.reconstruct)
        self._tip(
            self.reconstruct_btn, "Build the 3D model and calculate the fracture-plane orientation."
        )
        f.addRow(self.reconstruct_btn)
        self.level_btn = QPushButton("Level fracture surface")
        self.level_btn.setEnabled(False)
        self.level_btn.clicked.connect(self.toggle_level)
        self._tip(
            self.level_btn,
            "Switch between the original reference frame and a levelled fracture-plane frame.",
        )
        f.addRow(self.level_btn)
        self.orientation_label = QLabel("Dip: — | Dip direction: —")
        self.orientation_label.setWordWrap(True)
        self.orientation_label.setStyleSheet(
            "background:#eef3f8;border:1px solid #d8e0e8;padding:6px;border-radius:4px"
        )
        f.addRow(self.orientation_label)
        # Analysis settings
        g2 = QGroupBox("4 · Roughness analysis")
        fa = QFormLayout(g2)
        self.sections = QSpinBox()
        self.sections.setRange(2, 30)
        self.sections.setValue(int(self.cfg.get("sections", 5)))
        self._tip(self.sections, "Number of profiles extracted in each direction.")
        fa.addRow("Sections / direction", self.sections)
        self.dx = self._spin(0.05, 5, self.cfg.get("dx", 0.5), 2, 0.05, " mm")
        self._tip(
            self.dx,
            "Grid/profile sampling interval. JRC correlations are calibrated at selected intervals such as 0.25, 0.5 or 1.0 mm.",
        )
        fa.addRow("Sampling interval", self.dx)
        self.window_mm = self._spin(20, 1000, self.cfg.get("window", 100), 1, 5, " mm")
        self._tip(
            self.window_mm,
            "Profile length used for Z2/JRC. Barton reference profiles are commonly 100 mm.",
        )
        fa.addRow("Profile window", self.window_mm)
        self.smooth = self._spin(0, 10, self.cfg.get("smooth", 0), 2, 0.1, " mm")
        self._tip(
            self.smooth,
            "Gaussian smoothing sigma. Zero disables smoothing; smoothing can suppress measurement noise and real roughness.",
        )
        fa.addRow("Smoothing sigma", self.smooth)
        self.analyze_btn = QPushButton("Extract profiles & analyze  ·  Ctrl+Enter")
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setObjectName("primary")
        self.analyze_btn.clicked.connect(self.analyze)
        self._tip(
            self.analyze_btn,
            "Grid the surface, extract directional profiles and calculate roughness metrics and JRC.",
        )
        fa.addRow(self.analyze_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        fa.addRow(self.progress)
        v.addWidget(g)
        v.addWidget(g2)
        # Export
        g = QGroupBox("5 · Export and reporting")
        q = QVBoxLayout(g)
        for label, fn, tip in [
            (
                "Report .PDF",
                self.export_pdf,
                "PDF report with analysis results and charts. Ctrl+P.",
            ),
            ("Report .TXT", self.export_txt, "Save the text report."),
            ("Data .CSV", self.export_csv, "Export summary, per-profile JRC and profile points."),
            (
                "Statistics .CSV",
                self.export_stats_csv,
                "Export summary statistics and both histogram frequency tables using current bin settings.",
            ),
            (
                "Cloud .XYZ",
                self.export_xyz,
                "Export point cloud in the fracture coordinate frame with RGB when available.",
            ),
            (
                "Current chart .PNG",
                self.export_png,
                "Save the chart in the currently selected plot tab.",
            ),
            (
                "Add to master table",
                self.add_master,
                "Append this specimen to a cumulative master CSV. Ctrl+T.",
            ),
        ]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            self._tip(b, tip)
            q.addWidget(b)
        v.addWidget(g)
        v.addStretch(1)
        # Main tabs
        self.tabs = QTabWidget()
        split.addWidget(self.tabs)
        split.setSizes([440, 1200])
        images = QWidget()
        il = QHBoxLayout(images)
        il.setContentsMargins(4, 4, 4, 4)
        c1 = QGroupBox("Image 1 · ROIs and ruler")
        l1 = QVBoxLayout(c1)
        self.view1 = ImageAnnotator("Image 1: fracture/reference ROIs and ruler", True)
        l1.addWidget(self.view1)
        c2 = QGroupBox("Image 2 · optional ruler check")
        l2 = QVBoxLayout(c2)
        self.view2 = ImageAnnotator("Image 2: optional matching ruler marks", False)
        l2.addWidget(self.view2)
        il.addWidget(c1)
        il.addWidget(c2)
        self.tabs.addTab(images, TAB_TITLES[0])
        self.view1.changed.connect(self.update_mark_status)
        self.view2.changed.connect(self.update_mark_status)
        self.view1.entered.connect(lambda: setattr(self, "_active_view", self.view1))
        self.view2.entered.connect(lambda: setattr(self, "_active_view", self.view2))
        self.plot_panels = {}
        # 3D toolbar
        w3 = QWidget()
        lay3 = QVBoxLayout(w3)
        bar = QHBoxLayout()
        lay3.addLayout(bar)
        self.view_mode = QComboBox()
        self.view_mode.addItems(["Surface", "Point Cloud"])
        self.view_mode.setCurrentText(self.cfg.get("view", "Surface"))
        self._tip(
            self.view_mode, "Choose a shaded continuous surface or a point-cloud representation."
        )
        bar.addWidget(QLabel("Display:"))
        bar.addWidget(self.view_mode)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["Height", "Photo colour"])
        self.color_mode.setCurrentText(self.cfg.get("color", "Height"))
        self._tip(
            self.color_mode,
            "Height uses an elevation colour ramp; Photo colour uses reconstructed RGB where available.",
        )
        bar.addWidget(QLabel("Colour:"))
        bar.addWidget(self.color_mode)
        self.vexag = QComboBox()
        self.vexag.addItems(["1", "2", "4", "8"])
        self.vexag.setCurrentText(str(self.cfg.get("vexag", "2")))
        self._tip(self.vexag, "Vertical relief exaggeration in the levelled Surface view.")
        bar.addWidget(QLabel("Relief ×"))
        bar.addWidget(self.vexag)
        self.detail = QComboBox()
        self.detail.addItems(["Low", "Medium", "High"])
        self.detail.setCurrentText(self.cfg.get("detail", "Medium"))
        self._tip(self.detail, "Display mesh resolution. High is sharper but slower to render.")
        bar.addWidget(QLabel("Detail:"))
        bar.addWidget(self.detail)
        self.reset3d_btn = QPushButton("Reset 3D view")
        self.reset3d_btn.clicked.connect(self.reset_3d)
        self._tip(self.reset3d_btn, "Restore default camera orientation and zoom. Home.")
        bar.addWidget(self.reset3d_btn)
        bar.addStretch(1)
        hint = QLabel("Left-drag: rotate  ·  wheel: zoom  ·  right-drag: Matplotlib 3D pan")
        hint.setStyleSheet("color:#64748b")
        bar.addWidget(hint)
        p3 = PlotPanel()
        self.plot_panels["3d"] = p3
        lay3.addWidget(p3)
        self.tabs.addTab(w3, TAB_TITLES[1])
        for key, name in [("prof", TAB_TITLES[2]), ("jrc", TAB_TITLES[3])]:
            pp = PlotPanel()
            self.plot_panels[key] = pp
            self.tabs.addTab(pp, name)
        # Statistics tab includes all original histogram controls and table.
        statw = QWidget()
        sv = QVBoxLayout(statw)
        sb1 = QHBoxLayout()
        sv.addLayout(sb1)
        self.hmode = QComboBox()
        self.hmode.addItems(["Auto", "Width", "Count"])
        self.hmode.setCurrentText(self.cfg.get("h_mode", "Auto"))
        self.hval = self._spin(0, 100000, self.cfg.get("h_val", 0), 3, 0.1)
        self.amode = QComboBox()
        self.amode.addItems(["Auto", "Width", "Count"])
        self.amode.setCurrentText(self.cfg.get("a_mode", "Auto"))
        self.aval = self._spin(0, 100000, self.cfg.get("a_val", 0), 3, 0.1)
        for label, combo, spin, tip in [
            (
                "Height bins (mm):",
                self.hmode,
                self.hval,
                "Auto uses a fixed automatic bin count; Width sets bin width in mm; Count sets the number of bins.",
            ),
            (
                "Angle bins (deg):",
                self.amode,
                self.aval,
                "Auto uses automatic bins; Width sets bin width in degrees; Count sets number of bins.",
            ),
        ]:
            sb1.addWidget(QLabel(label))
            sb1.addWidget(combo)
            sb1.addWidget(spin)
            self._tip(combo, tip)
            self._tip(
                spin,
                "Bin width when mode is Width, or number of bins when mode is Count. Zero/empty behaves as Auto.",
            )
        sb2 = QHBoxLayout()
        sv.addLayout(sb2)
        self.hist_y = QComboBox()
        self.hist_y.addItems(["Density", "Percent", "Count"])
        self.hist_y.setCurrentText(self.cfg.get("hist_y", "Density"))
        self._tip(
            self.hist_y,
            "Density and Percent make the two directions comparable despite different sample counts.",
        )
        self.table_kind = QComboBox()
        self.table_kind.addItems(["Statistics", "Height histogram", "Angle histogram"])
        self.table_kind.setCurrentText(self.cfg.get("table_kind", "Statistics"))
        self._tip(self.table_kind, "Select the table shown beneath the charts.")
        sb2.addWidget(QLabel("Y axis:"))
        sb2.addWidget(self.hist_y)
        sb2.addSpacing(15)
        sb2.addWidget(QLabel("Table:"))
        sb2.addWidget(self.table_kind)
        self.stats_export_btn = QPushButton("Export statistics .CSV")
        self.stats_export_btn.clicked.connect(self.export_stats_csv)
        sb2.addWidget(self.stats_export_btn)
        sb2.addStretch(1)
        self.plot_panels["stat"] = PlotPanel()
        sv.addWidget(self.plot_panels["stat"], 3)
        self.stats_table = QTableWidget(0, 3)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.stats_table.setMaximumHeight(220)
        sv.addWidget(self.stats_table, 1)
        self.tabs.addTab(statw, TAB_TITLES[4])
        for key, name in [("map", TAB_TITLES[5])]:
            pp = PlotPanel()
            self.plot_panels[key] = pp
            self.tabs.addTab(pp, name)
        # Orthophoto rotation control
        ortho = QWidget()
        ov = QVBoxLayout(ortho)
        obar = QHBoxLayout()
        ov.addLayout(obar)
        self.shear_offset = self._spin(-90, 90, self.cfg.get("shear_offset", 0), 1, 0.5, "°")
        self._tip(
            self.shear_offset,
            "Rotate the shear/profile direction relative to the long axis. Positive is counter-clockwise on the orthophoto.",
        )
        obar.addWidget(QLabel("Shear-direction rotation from down-dip / long axis:"))
        obar.addWidget(self.shear_offset)
        self.apply_shear_btn = QPushButton("Apply rotation")
        self.apply_shear_btn.clicked.connect(self.apply_shear_offset)
        self._tip(
            self.apply_shear_btn,
            "Rotate the profile grid and shear arrow without changing the underlying orthophoto.",
        )
        obar.addWidget(self.apply_shear_btn)
        obar.addStretch(1)
        self.plot_panels["ortho"] = PlotPanel()
        ov.addWidget(self.plot_panels["ortho"])
        self.tabs.addTab(ortho, TAB_TITLES[6])
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Reconstruction and analysis report will appear here.")
        self.tabs.addTab(self.report, "Report")
        self.profile_table = QTableWidget(0, 8)
        self.profile_table.setHorizontalHeaderLabels(
            [
                "Direction",
                "Profile",
                "Offset (mm)",
                "Length (mm)",
                "Z2",
                "JRC T&C",
                "JRC Y&V",
                "JRC T&G",
            ]
        )
        self.profile_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.profile_table.setAlternatingRowColors(True)
        self.tabs.addTab(self.profile_table, "Profile data")
        for w in (self.hmode, self.hval, self.amode, self.aval, self.hist_y, self.table_kind):
            if hasattr(w, "currentIndexChanged"):
                w.currentIndexChanged.connect(self.schedule_stats_refresh)
            if hasattr(w, "valueChanged"):
                w.valueChanged.connect(self.schedule_stats_refresh)
        for w in (self.view_mode, self.color_mode, self.vexag, self.detail):
            w.currentIndexChanged.connect(self.refresh_3d)
        self.shear_offset.valueChanged.connect(self._shear_value_changed)

    def _build_actions(self):
        menu = self.menuBar()
        fm = menu.addMenu("File")
        entries = [
            ("Load Image 1", "Ctrl+1", lambda: self.load_image(1)),
            ("Load Image 2", "Ctrl+2", lambda: self.load_image(2)),
            ("Open session…", "Ctrl+O", self.open_session),
            ("Save session…", "Ctrl+S", self.save_session),
            ("Export PDF…", "Ctrl+P", self.export_pdf),
            ("Export text…", None, self.export_txt),
            ("Export data CSV…", None, self.export_csv),
            ("Export statistics CSV…", None, self.export_stats_csv),
            ("Export point cloud…", None, self.export_xyz),
            ("Add to master table", "Ctrl+T", self.add_master),
        ]
        for label, shortcut, fn in entries:
            a = QAction(label, self)
            a.triggered.connect(fn)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
                a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            fm.addAction(a)
            self.addAction(a)
        fm.addSeparator()
        quit_a = QAction("Exit", self)
        quit_a.triggered.connect(self.close)
        fm.addAction(quit_a)
        run = menu.addMenu("Run")
        for label, shortcut, fn in [
            ("Reconstruct 3D", "Ctrl+R", self.reconstruct),
            ("Extract profiles & analyze", "Ctrl+Return", self.analyze),
        ]:
            a = QAction(label, self)
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            a.triggered.connect(fn)
            run.addAction(a)
            self.addAction(a)
        helpm = menu.addMenu("Help")
        a = QAction("Keyboard shortcuts  ·  F1", self)
        a.setShortcut(QKeySequence("F1"))
        a.triggered.connect(self.show_help)
        helpm.addAction(a)
        self.addAction(a)
        a = QAction("About…", self)
        a.triggered.connect(self.show_about)
        helpm.addAction(a)
        tb = QToolBar("Quick access")
        tb.setMovable(False)
        self.addToolBar(tb)
        for label, fn in [
            ("Image 1", lambda: self.load_image(1)),
            ("Image 2", lambda: self.load_image(2)),
            ("Reconstruct", self.reconstruct),
            ("Analyze", self.analyze),
            ("Save session", self.save_session),
        ]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            tb.addWidget(b)

    def _connect_shortcuts(self):
        shortcuts = {
            "F": lambda: self._plain_shortcut(lambda: self.pick_mode("fracture")),
            "H": lambda: self._plain_shortcut(lambda: self.pick_mode("reference")),
            "L": lambda: self._plain_shortcut(lambda: self.pick_mode("ruler")),
            "Return": lambda: self._plain_shortcut(self.close_active),
            "Backspace": lambda: self._plain_shortcut(self.undo_active),
            "Delete": lambda: self._plain_shortcut(self.clear_active),
            "Escape": lambda: self._plain_shortcut(self.cancel_active),
            "Home": self.home,
            "Ctrl+Z": lambda: self._plain_shortcut(self.undo_active),
            "Alt+1": lambda: self.tabs.setCurrentIndex(0),
            "Alt+2": lambda: self.tabs.setCurrentIndex(1),
            "Alt+3": lambda: self.tabs.setCurrentIndex(2),
            "Alt+4": lambda: self.tabs.setCurrentIndex(3),
            "Alt+5": lambda: self.tabs.setCurrentIndex(4),
            "Alt+6": lambda: self.tabs.setCurrentIndex(5),
            "Alt+7": lambda: self.tabs.setCurrentIndex(6),
        }
        for seq, fn in shortcuts.items():
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(fn)

    def _plain_shortcut(self, fn):
        from PySide6.QtWidgets import (
            QLineEdit,
            QComboBox,
            QAbstractSpinBox,
            QPlainTextEdit,
            QTextEdit,
        )

        if isinstance(
            QApplication.focusWidget(),
            (QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit),
        ):
            return
        fn()

    def _safe_name(self):
        return re.sub(r"[^\w\-. ]+", "_", self.specimen.text().strip()) or "specimen"

    def _last_dir_update(self, path):
        if path:
            self._last_dir = str(Path(path).resolve().parent)
            self.cfg["last_dir"] = self._last_dir

    # ---- camera / focal length ------------------------------------------------
    def _on_focal_mode(self, *_):
        if self.focal_mode.currentData() == "calibration" and self.cam_file_model is None:
            if not self._load_camera_file():
                self.focal_mode.blockSignals(True)
                self.focal_mode.setCurrentIndex(self.focal_mode.findData("auto"))
                self.focal_mode.blockSignals(False)
        self._update_camera()

    def _on_focal_value(self, *_):
        """Typing a focal length means Manual, whatever source was selected (programmatic changes are blocked)."""
        if self.focal_mode.currentData() != "manual":
            self.focal_mode.blockSignals(True)
            self.focal_mode.setCurrentIndex(self.focal_mode.findData("manual"))
            self.focal_mode.blockSignals(False)
        self._update_camera()

    def _update_camera(self, *_):
        mode = self.focal_mode.currentData()
        self.focal.setEnabled(mode == "manual")
        self.cam_warnings = []
        if self.img1 is None:
            self.camera = None
            self.focal_note.setStyleSheet(NOTE_STYLE)
            self.focal_note.setText("The focal length source is applied when Image 1 is loaded.")
            return
        h, w = self.img1.shape[:2]
        try:
            ch = resolve_camera(
                (w, h), self.exif1, self.exif2, mode, self.focal.value(), self.cam_file_model
            )
        except CameraError as e:
            self.camera = None
            self.focal_note.setStyleSheet(WARN_STYLE)
            self.focal_note.setText(f"⚠ {e}")
            return
        self.camera = ch.model
        self.cam_warnings = list(ch.warnings)
        # editable whenever the value in use is a typed/assumed one (no EXIF value to show)
        self.focal.setEnabled(mode == "manual" or ch.model.source in ("manual", "default"))
        if mode != "manual":
            self.focal.blockSignals(True)
            self.focal.setValue(round(ch.model.f35_mm, 1))
            self.focal.blockSignals(False)
        lines = [ch.model.summary()] + ch.notes + [f"⚠ {x}" for x in ch.warnings]
        self.focal_note.setStyleSheet(WARN_STYLE if ch.warnings else NOTE_STYLE)
        self.focal_note.setText("\n".join(lines))

    def _load_camera_file(self) -> bool:
        p, _ = QFileDialog.getOpenFileName(
            self, "Open camera file", self._last_dir, "Camera file (*.json)"
        )
        if not p:
            return False
        try:
            self.cam_file_model = CameraModel.load(p)
        except CameraError as e:
            QMessageBox.critical(self, "Camera file", str(e))
            return False
        self.cam_file_path = p
        self._last_dir_update(p)
        return True

    def load_camera_file_clicked(self):
        if self._load_camera_file():
            self.focal_mode.blockSignals(True)
            self.focal_mode.setCurrentIndex(self.focal_mode.findData("calibration"))
            self.focal_mode.blockSignals(False)
            self._update_camera()

    def open_calibration(self):
        dlg = CalibrationDialog(self, self._last_dir)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.model is None:
            return
        self.cam_file_model = dlg.model
        self.cam_file_path = dlg.saved_path
        if dlg.model.label:
            try:
                save_profile(dlg.model)  # lets Auto mode find it for photographs of this camera
            except OSError:
                pass
        self.focal_mode.blockSignals(True)
        self.focal_mode.setCurrentIndex(self.focal_mode.findData("calibration"))
        self.focal_mode.blockSignals(False)
        self._update_camera()

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About")
        box.setIconPixmap(
            QPixmap(str(RES_DIR / "icon.png")).scaled(
                72,
                72,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            f"<h3>{APP_NAME}</h3>{APP_TAGLINE}<br>Version {__version__}<br>"
            "Two-photo photogrammetry and roughness analysis (JRC, Z2, profiles, statistics) of rock fracture surfaces."
            f"<p>&copy; {COPYRIGHT_YEAR} {AUTHOR}<br>"
            f'<a href="mailto:{EMAIL}">{EMAIL}</a><br>'
            f'<a href="{LINKEDIN}">LinkedIn</a></p>'
        )
        box.exec()

    def load_image(self, n):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", self._last_dir, "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        try:
            im = fc.load_image(path, int(self.maxdim.currentText()))
            if n == 2 and self.img1 is not None and im.shape[:2] != self.img1.shape[:2]:
                raise ValueError(
                    "Image 2 must have the same working dimensions as Image 1. Use the same camera orientation and image resolution."
                )
            self._last_dir_update(path)
            if n == 1:
                self.img1 = im
                self.path1 = path
                self.view1.set_image(im)
                self.exif1 = read_exif(path)
                if self.img2 is not None and self.img2.shape[:2] != im.shape[:2]:
                    self.img2 = None
                    self.path2 = None
                    self.exif2 = None
                    self.view2.clear_image()
            else:
                self.img2 = im
                self.path2 = path
                self.exif2 = read_exif(path)
                self.view2.set_image(im)
            self._update_camera()
            self.tabs.setCurrentIndex(0)
            self.update_mark_status()
            self.statusBar().showMessage(
                f"Loaded Image {n}: {Path(path).name} ({im.shape[1]} × {im.shape[0]} px)"
            )
        except Exception as e:
            QMessageBox.critical(self, "Load image", str(e))

    def change_tool(self):
        mode = self.tool.currentData()
        self.view1.set_mode(mode)
        self.view2.set_mode("ruler" if mode == "ruler" else "fracture")

    def pick_mode(self, m):
        self.tool.setCurrentIndex({"fracture": 0, "reference": 1, "ruler": 2}[m])
        self.tabs.setCurrentIndex(0)

    def update_mark_status(self):
        f = len(self.view1.polys["fracture"])
        r = len(self.view1.polys["reference"])
        l = len(self.view1.ruler)
        self.mark_label.setText(
            f"Fracture ROI: {'OK' if f>=3 else '—'} ({f} vertices)  |  Reference ROI: {'OK' if r>=3 else '—'} ({r} vertices)  |  Ruler Image 1: {'OK' if l==2 else '—'} ({l}/2 points)  |  Image 2 ruler: {len(self.view2.ruler)}/2"
        )

    def undo_active(self):
        v = self._active_view or (self.view1 if self.tabs.currentIndex() == 0 else self.view1)
        v.undo()

    def close_active(self):
        v = self._active_view or self.view1
        v.close_active()

    def cancel_active(self):
        v = self._active_view or self.view1
        v.cancel_active()

    def clear_active(self):
        v = self._active_view or self.view1
        v.clear_active()

    def fit_images(self):
        self.view1.fit()
        self.view2.fit()

    def home(self):
        self.reset_3d() if self.tabs.currentIndex() == 1 else self.fit_images()

    def validate_inputs(self):
        if self.img1 is None or self.img2 is None:
            raise ValueError("Load both images first.")
        if self.img1.shape[:2] != self.img2.shape[:2]:
            raise ValueError("Images must have identical working dimensions.")
        fm = self.view1.polygon_mask("fracture")
        if fm is None:
            raise ValueError(
                "Draw and close the fracture ROI on Image 1 (at least three vertices)."
            )
        if len(self.view1.ruler) != 2:
            raise ValueError(
                "Use the Ruler tool to drag from the first to the second tick on Image 1."
            )
        rm = self.view1.polygon_mask("reference")
        if rm is None and len(self.view2.ruler) != 2:
            raise ValueError(
                "Without a horizontal reference ROI, mark the matching ruler ticks on both images to estimate camera tilt."
            )
        return fm, rm

    def run_worker(self, fn, finished):
        self.progress.show()
        self.reconstruct_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.worker_thread = QThread(self)
        self.worker = Worker(fn)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.statusBar().showMessage)
        self._finish_cb = finished
        self.worker.done.connect(self._on_worker_done)
        self.worker.failed.connect(self.worker_failed)
        self.worker.done.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.finished.connect(self.worker_cleanup)
        self.worker_thread.start()

    def _on_worker_done(self, res):
        """Runs in the GUI thread (bound method of a QObject living there => queued connection)."""
        cb, self._finish_cb = getattr(self, "_finish_cb", None), None
        if cb:
            cb(res)

    def worker_cleanup(self):
        self.progress.hide()
        self.reconstruct_btn.setEnabled(True)
        self.analyze_btn.setEnabled(self.ori is not None)
        self.worker = None
        self.worker_thread = None

    def worker_failed(self, err):
        self.statusBar().showMessage("Operation failed")
        QMessageBox.critical(self, "Processing error", err)

    def reconstruct(self):
        try:
            fm, rm = self.validate_inputs()
        except Exception as e:
            QMessageBox.warning(self, "Input required", str(e))
            return
        if (
            rm is None
            and QMessageBox.question(
                self,
                "No horizontal reference",
                "The result will be camera-relative tilt, not geological true dip. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        im1 = self.img1.copy()
        im2 = self.img2.copy()
        r1 = np.asarray(self.view1.ruler, float)
        r2 = np.asarray(self.view2.ruler, float) if len(self.view2.ruler) == 2 else None
        ruler_len = self.ruler_len.value()
        if self.camera is None:
            QMessageBox.warning(
                self,
                "Camera",
                "No usable camera model. See the note under Focal length (check the calibration file or the images).",
            )
            return
        cam = self.camera
        f35 = cam.f35_mm
        cam_warnings = list(self.cam_warnings)
        matching = self.matching.currentText()
        debug = os.path.join(str(Path.home()), "fracture_debug")

        def task(log):
            res = fc.reconstruct(
                im1,
                im2,
                fm,
                r1,
                r2,
                ruler_len,
                f35_mm=f35,
                reference_mask=rm,
                matching=matching,
                debug_dir=debug,
                progress=log,
                camera=cam,
            )
            res.warnings = cam_warnings + list(res.warnings)
            return res

        def done(res):
            self.recon = res
            self.ori = fc.orient(res)
            self.ana = None
            self.leveled = False
            self.level_btn.setText("Level fracture surface")
            self.level_btn.setEnabled(True)
            off = float(self.shear_offset.value())
            if off:
                self.ori = fc.set_shear_offset(self.ori, off)
            self.orientation_label.setText(self._orientation_text())
            self.report.setPlainText(self._reconstruction_report())
            self.refresh_3d()
            self.tabs.setCurrentIndex(1)
            self.statusBar().showMessage("3D reconstruction complete")
            if res.warnings:
                QMessageBox.warning(self, "Reconstruction warnings", "\n\n".join(res.warnings))

        self.run_worker(task, done)

    def _reconstruction_report(self):
        o = self.ori
        r = self.recon
        return (
            "=== FRACTURE SURFACE RECONSTRUCTION REPORT ===\n\n"
            f"Specimen: {self.specimen.text()}\nPoints used: {len(o.P)}\n"
            f"Dip / tilt: {o.dip_deg:.2f} deg\nDip direction: {o.dip_dir_deg:.2f} deg\n"
            f"Plane-fit RMS: {o.plane_rms_mm:.3f} mm\nDepth noise: {r.sigma_z_mm:.3f} mm\n"
            f"Matches / inliers: {r.n_matches} / {r.n_inliers}\n"
            f"Triangulation angle: {r.triang_angle_deg:.2f} deg\n\n" + "\n".join(r.warnings)
        )

    def _orientation_text(self):
        if self.ori is None:
            return "Dip: — | Dip direction: —"
        o = self.ori
        r = self.recon
        if o.referenced:
            t = f"True dip: {o.dip_deg:.1f}° | Dip direction: {o.dip_dir_deg:.1f}° from ruler axis\nRuler tilt check: {o.ruler_tilt_deg:.1f}° (should be near 0)"
        else:
            t = f"Tilt vs camera: {o.dip_deg:.1f}° (not a geological dip)"
        return (
            t
            + f"\nShear azimuth: {o.shear_azimuth_deg:.0f}° | Outline axis ratio: {o.aspect:.2f} | Offset: {o.shear_offset_deg:+g}°\nTriangulation angle: {r.triang_angle_deg:.1f}° | Epipolar error: {r.median_epi_err_px:.2f} px | Depth noise: {r.sigma_z_mm:.2f} mm"
        )

    def toggle_level(self):
        if self.ori is None:
            return
        self.leveled = not self.leveled
        self.level_btn.setText(
            "Restore original orientation" if self.leveled else "Level fracture surface"
        )
        self.refresh_3d()

    def refresh_3d(self):
        if self.ori is None:
            return
        try:
            self.art3d = self.plot_panels["3d"].draw(
                fp.plot_3d,
                self.ori,
                self.leveled,
                self.view_mode.currentText(),
                self.color_mode.currentText(),
                float(self.vexag.currentText()),
                self.detail.currentText(),
            )
            self.zoom3d = 1.0
            canvas = self.plot_panels["3d"].canvas
            for cid in self._mpl_cids:
                try:
                    canvas.mpl_disconnect(cid)
                except Exception:
                    pass
            self._mpl_cids = [
                canvas.mpl_connect("button_press_event", self._on_3d_press),
                canvas.mpl_connect("button_release_event", self._on_3d_release),
                canvas.mpl_connect("scroll_event", self._on_3d_scroll),
            ]
        except Exception as e:
            QMessageBox.warning(self, "3D display", str(e))

    def _set_3d_light(self, light):
        if not self.art3d:
            return
        for a in self.art3d.get("full", []):
            a.set_visible(not light)
        for a in self.art3d.get("light", []):
            a.set_visible(light)

    def _on_3d_press(self, e):
        if self.art3d and e.inaxes is self.art3d.get("ax") and e.button in (1, 3):
            self._drag3d = True
            self._set_3d_light(True)

    def _on_3d_release(self, e):
        if self._drag3d:
            self._drag3d = False
            self._set_3d_light(False)
            self.plot_panels["3d"].canvas.draw_idle()

    def _on_3d_scroll(self, e):
        if not self.art3d or e.inaxes is not self.art3d.get("ax"):
            return
        self.zoom3d = float(
            np.clip(self.zoom3d * (1.12 if e.button == "up" else 1 / 1.12), 0.3, 10)
        )
        self.art3d["ax"].set_box_aspect(self.art3d["aspect"], zoom=self.zoom3d)
        self._set_3d_light(True)
        self.plot_panels["3d"].canvas.draw_idle()
        QTimer.singleShot(
            280, lambda: self._set_3d_light(False) or self.plot_panels["3d"].canvas.draw_idle()
        )

    def reset_3d(self):
        if not self.art3d:
            return
        ax = self.art3d["ax"]
        self.zoom3d = 1.0
        ax.view_init(elev=30, azim=-60)
        ax.set_box_aspect(self.art3d["aspect"], zoom=1)
        self.plot_panels["3d"].canvas.draw_idle()

    def apply_shear_offset(self):
        if self.ori is None:
            QMessageBox.information(self, "Shear direction", "Reconstruct the surface first.")
            return
        if abs(self.shear_offset.value() - self.ori.shear_offset_deg) < 1e-9:
            return
        if self.worker_thread is not None:  # a calculation is running: try again shortly
            self._shear_timer.start(400)
            return
        self.ori = fc.set_shear_offset(self.ori, self.shear_offset.value())
        self.orientation_label.setText(self._orientation_text())
        self.refresh_3d()
        if self.ana is not None:
            self.analyze(select_tab=False)  # results and orthophoto stay visible until replaced
        else:
            self.statusBar().showMessage("Shear direction updated.")

    def _shear_value_changed(self, *_):
        if self.ori is not None:
            self._shear_timer.start(500)  # debounce: apply after the value stops changing

    def analyze(self, *_, select_tab=True):
        if self.ori is None:
            QMessageBox.information(self, "Analysis", "Reconstruct the 3D surface first.")
            return
        params = fc.AnalysisParams(
            dx_mm=self.dx.value(),
            n_sections=self.sections.value(),
            profile_len_mm=self.window_mm.value(),
            smooth_sigma_mm=self.smooth.value(),
        )
        ori = self.ori
        noise = self.recon.sigma_z_mm if self.recon else None

        def task(log):
            log("Extracting profiles and calculating roughness metrics…")
            return fc.analyze_orientation(ori, params, noise)

        def done(ana):
            self.ana = ana
            self.report.setPlainText(fc.format_report(self.recon, self.ori, ana))
            self.refresh_analysis_plots()
            self.populate_profile_table()
            (self.tabs.setCurrentIndex(2) if select_tab else None)
            self.statusBar().showMessage("Roughness analysis complete")

        self.run_worker(task, done)

    def refresh_analysis_plots(self):
        if self.ana is None:
            return
        self.plot_panels["prof"].draw(fp.plot_profiles, self.ana)
        self.plot_panels["jrc"].draw(fp.plot_jrc, self.ana)
        self.refresh_stats()
        self.plot_panels["map"].draw(fp.plot_map, self.ana)
        self.refresh_ortho()

    def refresh_ortho(self):
        if self.ana is not None:
            self.plot_panels["ortho"].draw(fp.plot_ortho, self.ana)

    def _hist_opts(self):
        return {
            "h_mode": self.hmode.currentText(),
            "h_val": self.hval.value(),
            "a_mode": self.amode.currentText(),
            "a_val": self.aval.value(),
            "y": self.hist_y.currentText(),
        }

    def schedule_stats_refresh(self, *_):
        QTimer.singleShot(180, self.refresh_stats)

    def refresh_stats(self):
        if self.ana is None:
            return
        self.plot_panels["stat"].draw(fp.plot_stats, self.ana, self._hist_opts())
        self.fill_stats_table()

    def fill_stats_table(self):
        if self.ana is None:
            return
        kind = self.table_kind.currentText()
        if kind == "Statistics":
            rows = fc.stats_table(self.ana)
            self.stats_table.setColumnCount(3)
            self.stats_table.setHorizontalHeaderLabels(
                ["Parameter", "Along shear", "Perpendicular"]
            )
            self.stats_table.setRowCount(len(rows))
            for i, (label, a, b, dec) in enumerate(rows):
                vals = [
                    label,
                    "-" if a is None else f"{float(a):.{dec}f}",
                    "-" if b is None else f"{float(b):.{dec}f}",
                ]
                for j, x in enumerate(vals):
                    self.stats_table.setItem(i, j, QTableWidgetItem(str(x)))
        else:
            tb = fc.histogram_tables(self.ana, self._hist_opts()).get(
                "Height (mm)" if kind.startswith("Height") else "Angle (deg)"
            )
            self.stats_table.setColumnCount(6)
            self.stats_table.setHorizontalHeaderLabels(
                ["Bin from", "Bin to", "Shear count", "Shear %", "Perp. count", "Perp. %"]
            )
            self.stats_table.setRowCount(max(0, len(tb["edges"]) - 1))
            for i in range(self.stats_table.rowCount()):
                vals = [f"{tb['edges'][i]:.4g}", f"{tb['edges'][i+1]:.4g}"]
                for d in ("Shear", "Perp"):
                    cnt = tb["counts"].get(d)
                    n = max(tb["n"].get(d, 0), 1)
                    vals += [
                        "-" if cnt is None else str(int(cnt[i])),
                        "-" if cnt is None else f"{100*cnt[i]/n:.2f}",
                    ]
                for j, x in enumerate(vals):
                    self.stats_table.setItem(i, j, QTableWidgetItem(x))

    def populate_profile_table(self):
        rows = self.ana.profile_table if self.ana else []
        self.profile_table.setRowCount(len(rows) + 2)
        for i, row in enumerate(rows):
            vals = [
                row["direction"],
                row["index"],
                row["offset_mm"],
                row["length_mm"],
                row["Z2"],
                fc._jrc_cell(row["JRC_TC"], row["JRC_TC_raw"]),
                fc._jrc_cell(row["JRC_YV"], row["JRC_YV_raw"]),
                fc._jrc_cell(row["JRC_TG"], row["JRC_TG_raw"]),
            ]
            for j, x in enumerate(vals):
                self.profile_table.setItem(
                    i,
                    j,
                    QTableWidgetItem(f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)),
                )
        for k, d in enumerate(("Shear", "Perp"), start=len(rows)):
            s = self.ana.summary.get(d)
            if s:
                vals = [
                    f"MEAN {d}",
                    f"n={s['n_profiles']}",
                    "",
                    "",
                    f"{s['Z2']:.3f}",
                    fc.fmt_jrc(s["JRC_TC"], s["JRC_TC_raw"], s["JRC_TC_std"]),
                    fc.fmt_jrc(s["JRC_YV"], s["JRC_YV_raw"], s["JRC_YV_std"]),
                    fc.fmt_jrc(s["JRC_TG"], s["JRC_TG_raw"], s["JRC_TG_std"]),
                ]
                for j, x in enumerate(vals):
                    self.profile_table.setItem(k, j, QTableWidgetItem(str(x)))

    def require_analysis(self):
        if self.ana is None:
            QMessageBox.information(
                self, "No results", "Run reconstruction and roughness analysis first."
            )
            return False
        return True

    def _save_dialog(self, title, filename, filter_):
        p, _ = QFileDialog.getSaveFileName(
            self, title, str(Path(self._last_dir or ".") / filename), filter_
        )
        if p:
            self._last_dir_update(p)
        return p

    def export_pdf(self):
        if not self.require_analysis():
            return
        p = self._save_dialog(
            "Export PDF", f"{self._safe_name()}_roughness_report.pdf", "PDF (*.pdf)"
        )
        if p:
            try:
                frep.export_pdf(p, self.specimen.text(), self.recon, self.ori, self.ana)
                self.statusBar().showMessage(f"PDF saved: {p}")
            except Exception as e:
                QMessageBox.critical(self, "PDF export", str(e))

    def export_txt(self):
        if self.recon is None:
            QMessageBox.information(self, "Export", "Reconstruct the surface first.")
            return
        p = self._save_dialog(
            "Export text report", f"{self._safe_name()}_report.txt", "Text (*.txt)"
        )
        if p:
            Path(p).write_text(
                (
                    fc.format_report(self.recon, self.ori, self.ana)
                    if self.ana is not None
                    else self._reconstruction_report()
                ),
                encoding="utf-8",
            )
            self.statusBar().showMessage(f"Text report saved: {p}")

    def export_csv(self):
        if not self.require_analysis():
            return
        p = self._save_dialog("Export CSV", f"{self._safe_name()}_roughness.csv", "CSV (*.csv)")
        if p:
            try:
                fc.export_csv(p, self.ori, self.ana)
                self.statusBar().showMessage(f"CSV saved: {p}")
            except Exception as e:
                QMessageBox.critical(self, "CSV export", str(e))

    def export_stats_csv(self):
        if not self.require_analysis():
            return
        p = self._save_dialog(
            "Export statistics CSV", f"{self._safe_name()}_statistics.csv", "CSV (*.csv)"
        )
        if not p:
            return
        try:
            fc.export_stats_csv(p, self.ana, self._hist_opts())
            self.statusBar().showMessage(f"Statistics CSV saved: {p}")
        except Exception as e:
            QMessageBox.critical(self, "Statistics export", str(e))

    def export_xyz(self):
        if self.ori is None:
            QMessageBox.information(self, "Export", "Reconstruct the surface first.")
            return
        p = self._save_dialog(
            "Export point cloud", f"{self._safe_name()}_fracture.xyz", "XYZ (*.xyz)"
        )
        if p:
            if self.ori.colors is not None:
                np.savetxt(
                    p,
                    np.column_stack([self.ori.L, self.ori.colors]),
                    fmt="%.4f %.4f %.4f %d %d %d",
                    header="u_cm v_cm w_cm R G B",
                )
            else:
                np.savetxt(p, self.ori.L, fmt="%.4f", header="u_cm v_cm w_cm")
            self.statusBar().showMessage(f"Point cloud saved: {p}")

    def export_png(self):
        idx = self.tabs.currentIndex()
        key = {1: "3d", 2: "prof", 3: "jrc", 4: "stat", 5: "map", 6: "ortho"}.get(idx)
        if not key:
            QMessageBox.information(self, "Export chart", "Select a chart tab first.")
            return
        p = self._save_dialog("Save chart", f"{key}.png", "PNG (*.png)")
        if p:
            self.plot_panels[key].figure.savefig(p, dpi=300, bbox_inches="tight")
            self.statusBar().showMessage(f"Chart saved: {p}")

    def add_master(self):
        if not self.require_analysis():
            return
        p = self.cfg.get("table_path")
        if not p or not Path(p).parent.exists():
            p = self._save_dialog(
                "Master specimen table (choose or create the CSV)",
                "fracture_specimens.csv",
                "CSV (*.csv)",
            )
            if not p:
                return
            self.cfg["table_path"] = p
        try:
            frep.append_master_row(p, self.specimen.text(), self.recon, self.ori, self.ana)
            self.statusBar().showMessage(f"Specimen added to {Path(p).name}")
        except PermissionError:
            QMessageBox.critical(
                self, "Master table", "Cannot write the table: close it in Excel first."
            )
        except Exception as e:
            QMessageBox.critical(self, "Master table", str(e))

    def save_session(self):
        if self.img1 is None and self.img2 is None:
            QMessageBox.information(self, "Session", "Load at least one image before saving.")
            return
        p = self._save_dialog(
            "Save session", f"{self._safe_name()}_session.json", "Session (*.json)"
        )
        if not p:
            return
        data = {
            "version": 2,
            "specimen": self.specimen.text(),
            "image1": self.path1,
            "image2": self.path2,
            "f35": self.focal.value(),
            "focal_mode": self.focal_mode.currentData(),
            "camera_file": self.cam_file_path,
            "ruler_len": self.ruler_len.value(),
            "fracture": self.view1.polys["fracture"],
            "reference": self.view1.polys["reference"],
            "fracture_closed": self.view1.closed["fracture"],
            "reference_closed": self.view1.closed["reference"],
            "ruler1": self.view1.ruler,
            "ruler2": self.view2.ruler,
            "sections": self.sections.value(),
            "dx": self.dx.value(),
            "window": self.window_mm.value(),
            "smooth": self.smooth.value(),
            "matching": self.matching.currentText(),
            "shear_offset": self.shear_offset.value(),
            "max_dim": self.maxdim.currentText(),
        }
        try:
            Path(p).write_text(json.dumps(data, indent=2), encoding="utf-8")
            self.statusBar().showMessage(f"Session saved: {p}")
        except Exception as e:
            QMessageBox.critical(self, "Save session", str(e))

    def open_session(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open session", self._last_dir, "Session (*.json)")
        if not p:
            return
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
            self.specimen.setText(d.get("specimen", ""))
            self.maxdim.setCurrentText(str(d.get("max_dim", "2400")))
            for key, widget in [
                ("f35", self.focal),
                ("ruler_len", self.ruler_len),
                ("sections", self.sections),
                ("dx", self.dx),
                ("window", self.window_mm),
                ("smooth", self.smooth),
                ("shear_offset", self.shear_offset),
            ]:
                if key in d:
                    widget.setValue(float(d[key]))
            if d.get("matching"):
                self.matching.setCurrentText(d["matching"])
            cfp = d.get("camera_file")
            if cfp and Path(cfp).is_file():
                try:
                    self.cam_file_model, self.cam_file_path = CameraModel.load(cfp), cfp
                except CameraError:
                    pass
            mode = d.get("focal_mode", "auto")
            if mode == "calibration" and self.cam_file_model is None:
                mode = "auto"
                QMessageBox.warning(
                    self, "Session", "The camera file of this session was not found; Auto is used."
                )
            self.focal_mode.blockSignals(True)
            self.focal_mode.setCurrentIndex(max(self.focal_mode.findData(mode), 0))
            self.focal_mode.blockSignals(False)
            for n, key, view in ((1, "image1", self.view1), (2, "image2", self.view2)):
                path = d.get(key)
                if path and not Path(path).is_file():
                    # a session moved to another computer/folder: look next to the session file
                    alt = Path(p).parent / re.split(r"[\\/]", path)[-1]
                    path = str(alt) if alt.is_file() else path
                if path and Path(path).is_file():
                    im = fc.load_image(path, int(self.maxdim.currentText()))
                    if n == 1:
                        self.img1 = im
                        self.path1 = path
                        self.exif1 = read_exif(path)
                    else:
                        self.img2 = im
                        self.path2 = path
                        self.exif2 = read_exif(path)
                    view.set_image(im)
                elif path:
                    QMessageBox.warning(
                        self, "Session", f"Image not found:\n{path}\nPlease load it manually."
                    )
            legacy_layers = d.get("layers1", {})
            for k in ("fracture", "reference"):
                layer = legacy_layers.get(k, {})
                pts = d.get(k, layer.get("pts", []))
                self.view1.polys[k] = [tuple(x) for x in pts]
                self.view1.closed[k] = bool(
                    d.get(k + "_closed", layer.get("closed", len(self.view1.polys[k]) >= 3))
                )
            self.view1.ruler = [tuple(x) for x in (d.get("ruler1") or [])]
            self.view2.ruler = [tuple(x) for x in (d.get("ruler2") or [])]
            self.view1.update()
            self.view2.update()
            self._update_camera()
            self.update_mark_status()
            self._last_dir_update(p)
            self.statusBar().showMessage(f"Session opened: {Path(p).name}")
        except Exception as e:
            QMessageBox.critical(self, "Open session", str(e))

    def show_help(self):
        QMessageBox.information(
            self,
            "Keyboard shortcuts",
            "WORKFLOW\n1. Load two photos of the same fracture surface.\n2. Select Fracture ROI and mark the boundary on Image 1; press Enter or double-click to close.\n3. Optionally mark a horizontal reference ROI. Without it, mark matching ruler ticks in both images to obtain camera-relative tilt.\n4. Select Ruler and drag from the first to second ruler tick on Image 1.\n5. Reconstruct 3D, set display options, then run roughness analysis.\n\nKEYBOARD SHORTCUTS\nF / H / L: select Fracture / Horizontal reference / Ruler tool\nEnter or double-click: close polygon\nBackspace or Ctrl+Z: undo last point\nEscape: cancel active polygon or ruler\nDelete: clear active layer\nHome: fit images (or reset 3D view on 3D tab)\nCtrl+1 / Ctrl+2: load images\nCtrl+R: reconstruct 3D\nCtrl+Enter: analyze\nCtrl+S / Ctrl+O: save / open session\nCtrl+P: PDF report\nCtrl+T: add specimen to master table\nAlt+1 … Alt+7: switch analysis tabs\nF1: this help\n\nIMAGE NAVIGATION\nMouse wheel: zoom centred on pointer\nRight/middle drag: pan\nFit: reset both images to the view.",
        )

    def closeEvent(self, e):
        self.save_config()
        super().closeEvent(e)


def main():
    migrate_legacy_files()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(build_style())
    app.setWindowIcon(QIcon(str(RES_DIR / "icon.png")))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
