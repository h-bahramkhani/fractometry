# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""Camera model for the two-photo reconstruction.

Three sources for the intrinsics, in decreasing order of trust:

* ``calibration``: a checkerboard calibration (focal length, principal point, lens distortion) with a measured
  reprojection error. Stored as JSON and matched automatically to the photographs by camera make/model and size.
* ``exif``: the 35 mm-equivalent focal length from the photograph (integer-rounded by the camera, no distortion).
* ``manual``: a value typed by the user.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DIAG_35MM = 43.2666  # diagonal of a 36 x 24 mm frame
DEFAULT_F35 = 26.0
from .userfiles import PROFILE_DIR  # noqa: E402

SOURCE_LABELS = {
    "exif": "EXIF",
    "manual": "manual entry",
    "calibration": "checkerboard calibration",
    "default": "assumed default",
}


class CameraError(Exception):
    """Camera model cannot be built or applied."""


# ----------------------------------------------------------------------------
# EXIF
# ----------------------------------------------------------------------------
@dataclass
class ExifInfo:
    make: str = ""
    model: str = ""
    f_mm: Optional[float] = None  # real focal length
    f35_mm: Optional[float] = None  # 35 mm-equivalent focal length
    width: Optional[int] = None  # stored pixel size (before EXIF rotation)
    height: Optional[int] = None
    orientation: int = 1  # EXIF orientation tag (5-8: the picture is shown rotated by 90 degrees)

    @property
    def shown_size(self) -> Optional[Tuple[int, int]]:
        """(width, height) as the picture is displayed, i.e. after the EXIF rotation."""
        if not self.width or not self.height:
            return None
        return (
            (self.height, self.width)
            if self.orientation in (5, 6, 7, 8)
            else (self.width, self.height)
        )

    @property
    def label(self) -> str:
        parts = [p for p in (self.make.strip(), self.model.strip()) if p]
        if len(parts) == 2 and parts[1].lower().startswith(parts[0].lower()):
            parts = parts[1:]
        return " ".join(parts)


def read_exif(path: str) -> ExifInfo:
    """Camera make/model, focal lengths and stored size of a photograph (missing tags are left empty)."""
    info = ExifInfo()
    try:
        from PIL import Image

        with Image.open(path) as im:
            info.width, info.height = im.size
            ex = im.getexif()
            info.orientation = int(ex.get(0x0112, 1) or 1)
            info.make = str(ex.get(0x010F, "") or "").strip("\x00 ")
            info.model = str(ex.get(0x0110, "") or "").strip("\x00 ")
            ifd = ex.get_ifd(0x8769)
            v = ifd.get(0x920A)
            info.f_mm = float(v) if v else None
            v = ifd.get(0xA405)
            info.f35_mm = float(v) if v else None
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------------
# Camera model
# ----------------------------------------------------------------------------
@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: List[float] = field(default_factory=lambda: [0.0] * 5)  # k1, k2, p1, p2, k3
    source: str = "manual"
    label: str = ""  # camera make/model the model belongs to
    rms_px: Optional[float] = None  # calibration reprojection error
    f_unc_pct: Optional[float] = None  # 1-sigma focal-length uncertainty, percent (when known)
    n_images: int = 0

    # -- derived quantities -------------------------------------------------
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def dist_array(self) -> np.ndarray:
        return np.asarray(self.dist, float)

    def has_distortion(self) -> bool:
        return bool(np.any(np.abs(self.dist_array()) > 1e-9))

    @property
    def f_px(self) -> float:
        return 0.5 * (self.fx + self.fy)

    @property
    def f35_mm(self) -> float:
        return self.f_px * DIAG_35MM / float(np.hypot(self.width, self.height))

    # -- construction -------------------------------------------------------
    @classmethod
    def from_f35(
        cls,
        f35_mm: float,
        width: int,
        height: int,
        source: str = "manual",
        label: str = "",
        f_unc_pct: Optional[float] = None,
    ) -> "CameraModel":
        f = float(f35_mm) * float(np.hypot(width, height)) / DIAG_35MM
        return cls(
            f,
            f,
            width / 2.0,
            height / 2.0,
            int(width),
            int(height),
            source=source,
            label=label,
            f_unc_pct=f_unc_pct,
        )

    def scaled(self, width: int, height: int) -> "CameraModel":
        """The same camera for a resized image (same aspect ratio)."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        if abs(sx - sy) / max(sx, sy) > 0.01:
            raise CameraError(
                f"The camera model is for {self.width} x {self.height} px images; these images are "
                f"{width} x {height} px (different aspect ratio or orientation). Use photographs with "
                "the same format and orientation as the calibration."
            )
        s = 0.5 * (sx + sy)
        out = CameraModel(**{**asdict(self), "dist": list(self.dist)})
        out.fx, out.fy = self.fx * s, self.fy * s
        out.cx, out.cy = (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5
        out.width, out.height = int(width), int(height)
        return out

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["format"] = "fractometry-camera"
        d["version"] = 1
        d["f35_mm_equivalent"] = round(self.f35_mm, 3)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        keys = cls.__dataclass_fields__.keys()
        try:
            return cls(**{k: d[k] for k in keys if k in d})
        except TypeError as e:
            raise CameraError(f"Not a valid camera file: {e}") from e

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CameraModel":
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise CameraError(f"Cannot read camera file: {e}") from e

    def summary(self) -> str:
        s = f"{self.f35_mm:.1f} mm (35 mm equiv.), {SOURCE_LABELS.get(self.source, self.source)}"
        if self.f_unc_pct is not None:
            s += f", ±{self.f_unc_pct:.1f}%"
        if self.rms_px is not None:
            s += f", reprojection RMS {self.rms_px:.2f} px"
        return s


# ----------------------------------------------------------------------------
# Undistortion of the reconstruction inputs
# ----------------------------------------------------------------------------
def undistort_inputs(cam: CameraModel, img1, img2, masks=(), points=()):
    """Remove lens distortion from two images, their ROI masks and marked points.

    The images keep their size and the camera matrix (``cam.K()``), so everything downstream works with a
    distortion-free pinhole model. Masks are warped with nearest-neighbour sampling; ``None`` is passed through.
    Points are given as arrays of (x, y) pixel positions in the distorted images or ``None``.
    """
    K, dist = cam.K(), cam.dist_array()
    h, w = img1.shape[:2]
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    u1 = cv2.remap(img1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    u2 = cv2.remap(img2, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    um = [
        (
            None
            if m is None
            else cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        )
        for m in masks
    ]
    up = []
    for p in points:
        if p is None:
            up.append(None)
        else:
            q = np.asarray(p, np.float64).reshape(-1, 1, 2)
            up.append(cv2.undistortPoints(q, K, dist, P=K).reshape(-1, 2))
    return u1, u2, um, up


# ----------------------------------------------------------------------------
# Checkerboard calibration
# ----------------------------------------------------------------------------
@dataclass
class CalibrationReport:
    model: CameraModel
    n_used: int
    n_total: int
    rms_px: float
    per_view_px: List[float]
    used_files: List[str]
    rejected: List[Tuple[str, str]]
    warnings: List[str]

    def text(self) -> str:
        m = self.model
        lines = [
            f"Camera: {m.label or 'unknown'}   image size {m.width} x {m.height} px",
            f"Views used: {self.n_used} of {self.n_total}",
            f"Focal length: fx = {m.fx:.1f} px, fy = {m.fy:.1f} px  ->  {m.f35_mm:.2f} mm (35 mm equivalent)"
            + (f"  (±{m.f_unc_pct:.2f}%)" if m.f_unc_pct is not None else ""),
            f"Principal point: ({m.cx:.1f}, {m.cy:.1f}) px",
            "Distortion k1 k2 p1 p2 k3: " + " ".join(f"{v:+.5f}" for v in m.dist),
            f"Reprojection RMS: {self.rms_px:.3f} px (worst view {max(self.per_view_px):.2f} px)",
        ]
        for f, why in self.rejected:
            lines.append(f"Rejected {Path(f).name}: {why}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def _read_gray(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def find_board(gray: np.ndarray, pattern: Tuple[int, int]) -> Optional[np.ndarray]:
    """Inner-corner positions of a checkerboard (sub-pixel), or None."""
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
    if ok:
        return corners.reshape(-1, 1, 2).astype(np.float32)
    ok, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
    )
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate_checkerboard(
    paths: Sequence[str],
    pattern: Tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
    progress: Optional[Callable[[str], None]] = None,
) -> CalibrationReport:
    """Calibrate a camera from photographs of a flat checkerboard.

    ``pattern`` is the number of INNER corners (columns, rows); ``square_mm`` the printed square size. Use 15-25
    photographs taken with the lens settings (focus distance, zoom, mode) used for the specimens, with the board in
    different positions and tilts and filling a large part of the frame.
    """
    log = progress or (lambda m: None)
    warnings: List[str] = []
    rejected: List[Tuple[str, str]] = []
    views, files, sizes = [], [], []
    for i, p in enumerate(paths):
        log(f"Detecting board {i + 1}/{len(paths)}: {Path(p).name}")
        g = _read_gray(p)
        if g is None:
            rejected.append((p, "cannot read image"))
            continue
        c = find_board(g, pattern)
        if c is None:
            rejected.append((p, "checkerboard not found"))
            continue
        views.append(c)
        files.append(p)
        sizes.append(g.shape[::-1])  # (w, h)
    if not views:
        raise CameraError(
            "No checkerboard was found. Check that the number of INNER corners (columns x rows) is right "
            "and that the board is sharp, fully visible and evenly lit."
        )
    # all views must share one image size: keep the most common one
    uniq = {s: sizes.count(s) for s in set(sizes)}
    size = max(uniq, key=uniq.get)
    keep = [i for i, s in enumerate(sizes) if s == size]
    for i in range(len(views)):
        if i not in keep:
            rejected.append((files[i], f"image size {sizes[i]} differs from {size}"))
    views = [views[i] for i in keep]
    files = [files[i] for i in keep]
    if len(views) < 6:
        raise CameraError(
            f"Only {len(views)} usable checkerboard views; at least 6 are needed (15-25 recommended)."
        )
    if len(views) < 15:
        warnings.append(
            f"Only {len(views)} views: 15-25 views with varied tilt give a more reliable result."
        )

    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * float(square_mm)
    obj = [objp] * len(views)
    # radial k1, k2 and tangential p1, p2; k3 is poorly determined for phone-type lenses
    flags = cv2.CALIB_FIX_K3
    fix_pp = len(views) < 10
    if fix_pp:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        warnings.append("Fewer than 10 views: the principal point was fixed at the image centre.")
    log("Solving camera parameters")
    rms, K, dist, rvecs, tvecs, std_int, _std_ext, per_view = cv2.calibrateCameraExtended(
        obj, views, size, None, None, flags=flags
    )
    dist = np.asarray(dist, float).ravel()[:5]
    dist = np.pad(dist, (0, 5 - len(dist)))
    per_view = np.asarray(per_view, float).ravel().tolist()
    f_std = float(np.asarray(std_int).ravel()[0])
    unc_pct = 100.0 * f_std / float(K[0, 0])

    if rms > 0.7:
        warnings.append(
            f"Reprojection RMS {rms:.2f} px is high (usually < 0.5 px). Is the board flat, sharp and the "
            "square size correct? Remove blurred or bent views."
        )
    ratio = K[1, 1] / K[0, 0]
    if abs(ratio - 1.0) > 0.01:
        warnings.append(
            f"fy/fx = {ratio:.3f} deviates from 1: check the board or the pattern size."
        )
    if unc_pct > 1.0:
        warnings.append(
            f"Focal length uncertainty ±{unc_pct:.1f}% is large: add views with stronger tilts of the board."
        )
    ex = read_exif(files[0])
    model = CameraModel(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        width=int(size[0]),
        height=int(size[1]),
        dist=[float(v) for v in dist],
        source="calibration",
        label=ex.label,
        rms_px=float(rms),
        f_unc_pct=float(unc_pct),
        n_images=len(views),
    )
    return CalibrationReport(
        model, len(views), len(paths), float(rms), per_view, files, rejected, warnings
    )


# ----------------------------------------------------------------------------
# Profile store (calibrations found automatically for a camera)
# ----------------------------------------------------------------------------
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _profile_name(label: str, width: int, height: int) -> str:
    return f"{_slug(label) or 'camera'}_{max(width, height)}x{min(width, height)}.json"


def save_profile(model: CameraModel, directory: Optional[Path] = None) -> Path:
    directory = Path(directory or PROFILE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _profile_name(model.label, model.width, model.height)
    model.save(path)
    return path


def find_profile(
    label: str, width: int, height: int, directory: Optional[Path] = None
) -> Optional[CameraModel]:
    """Calibration saved for this camera and full-resolution image size, if any."""
    if not label or not width or not height:
        return None
    path = Path(directory or PROFILE_DIR) / _profile_name(label, width, height)
    if not path.is_file():
        return None
    try:
        m = CameraModel.load(path)
    except CameraError:
        return None
    # same image format, whether the photographs are stored landscape or portrait
    if sorted((m.width, m.height)) != sorted((width, height)):
        return None
    return m


# ----------------------------------------------------------------------------
# Choosing the intrinsics for a photograph pair
# ----------------------------------------------------------------------------
@dataclass
class CameraChoice:
    model: CameraModel
    notes: List[str]
    warnings: List[str]


def exif_rounding_unc_pct(f35: float) -> float:
    """Focal length uncertainty caused by the integer rounding of the EXIF value (uniform, 1-sigma)."""
    return 100.0 * (1.0 / np.sqrt(12.0)) / float(f35)


def resolve_camera(
    work_size: Tuple[int, int],
    exif1: Optional[ExifInfo] = None,
    exif2: Optional[ExifInfo] = None,
    mode: str = "auto",
    manual_f35: Optional[float] = None,
    calibration: Optional[CameraModel] = None,
    profile_dir: Optional[Path] = None,
) -> CameraChoice:
    """Camera model for images of ``work_size`` (w, h) and a list of consistency notes/warnings.

    mode: ``auto`` (saved calibration for this camera, else EXIF, else the default), ``exif``, ``manual`` or
    ``calibration`` (``calibration`` must be given).
    """
    w, h = work_size
    notes: List[str] = []
    warns: List[str] = []
    ex1 = exif1 or ExifInfo()

    if exif2 is not None and exif1 is not None:
        if ex1.label and exif2.label and ex1.label != exif2.label:
            warns.append(
                f"The two images come from different cameras ({ex1.label} / {exif2.label})."
            )
        if ex1.f35_mm and exif2.f35_mm and abs(ex1.f35_mm - exif2.f35_mm) > 0.5:
            warns.append(
                f"The EXIF focal lengths differ ({ex1.f35_mm:.0f} / {exif2.f35_mm:.0f} mm): the phone may have "
                "switched lens or zoom between the shots. Use photographs taken with identical settings."
            )
        s1, s2 = ex1.shown_size, exif2.shown_size
        if s1 and s2:
            a1, a2 = max(s1) / min(s1), max(s2) / min(s2)
            portrait1, portrait2 = s1[1] > s1[0], s2[1] > s2[0]
            if abs(a1 / a2 - 1.0) > 0.01 or portrait1 != portrait2:
                warns.append(
                    f"The two images have different formats ({s1[0]}x{s1[1]} and {s2[0]}x{s2[1]}): one may be "
                    "cropped or taken in another picture mode, which changes the camera geometry. Use the "
                    "original, unedited photographs taken with the same settings."
                )
            elif s1 != s2:
                notes.append(
                    f"The stored resolutions differ ({s1[0]}x{s1[1]} and {s2[0]}x{s2[1]}) but the format is the "
                    "same; both are resized to the same working size."
                )

    model: Optional[CameraModel] = None
    if mode == "calibration":
        if calibration is None:
            raise CameraError("No calibration file selected.")
        model = calibration.scaled(w, h)
        notes.append(f"Camera calibration: {calibration.label or 'file'}.")
    elif mode == "auto" and ex1.label and ex1.width:
        prof = find_profile(ex1.label, ex1.width, ex1.height, profile_dir)
        if prof is not None:
            try:
                model = prof.scaled(w, h)
                notes.append(f"Saved calibration for {ex1.label} was found and is used.")
            except CameraError:
                model = None
                warns.append(
                    "A saved calibration exists for this camera but the photographs have a different "
                    "orientation (landscape/portrait) than the calibration images: it was not used."
                )
    if model is None and mode == "manual":
        f35 = float(manual_f35 or DEFAULT_F35)
        model = CameraModel.from_f35(f35, w, h, "manual", ex1.label)
    if model is None:
        if ex1.f35_mm:
            model = CameraModel.from_f35(
                ex1.f35_mm, w, h, "exif", ex1.label, exif_rounding_unc_pct(ex1.f35_mm)
            )
            notes.append(
                f"Focal length read from EXIF: {ex1.f35_mm:.0f} mm (35 mm equivalent, rounded by the camera; "
                "lens distortion and focus breathing are not corrected)."
            )
        else:
            model = CameraModel.from_f35(DEFAULT_F35, w, h, "default", ex1.label)
            warns.append(
                f"No focal length in EXIF: {DEFAULT_F35:.0f} mm is assumed. Type the correct value "
                "(Manual) or use a camera calibration."
            )
    if model.source == "exif" and max(w, h) / max(1, min(w, h)) >= 1.6:
        warns.append(
            "The image format is wide (16:9-like). For phone photographs the EXIF 35 mm equivalent may refer "
            "to the full 4:3 frame; check the focal length (or calibrate) before trusting the roughness."
        )
    return CameraChoice(model, notes, warns)
