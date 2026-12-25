# Copyright 2026 Habib Ollah Bahramkhani
# SPDX-License-Identifier: Apache-2.0
"""
fractometry.core
===========================
GUI-independent engine for

  1. two-photo stereo reconstruction of a rock-joint (fracture) surface,
  2. metric scaling from a ruler lying on a horizontal surface,
  3. true dip / dip direction from a horizontal reference plane,
  4. roughness analysis (profiles along the shear direction and perpendicular to it, Ra/Rq/Rt, Z2, JRC,
     apparent-dip statistics, Grasselli-type 3D metric, anisotropy rose).

Conventions
-----------
* Camera frame: x right, y down, z forward (OpenCV). Camera 1 is the origin.
* Reconstruction units: centimetres (after ruler scaling).
* Analysis units: millimetres.
* Local fracture frame: u = shear direction (in-plane; default = long axis of the fracture outline, adjustable),
  v = perpendicular to it (in-plane), w = plane normal.
* Azimuths are clockwise, seen from above, measured from the ruler axis
  (ruler start tick -> end tick = 0 deg).
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional

import cv2
import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from scipy.optimize import curve_fit

from .camera import (  # noqa: E402  (camera model: intrinsics, lens distortion, EXIF)
    DEFAULT_F35,
    DIAG_35MM,
    CameraError,
    CameraModel,
    read_exif,
    undistort_inputs,
)

# Dense-matching presets: (blockSize, uniquenessRatio, speckleWindowSize, speckleRange, disp12MaxDiff)
MATCHING_PRESETS = {
    "strict": (5, 8, 100, 2, 1),  # clean, textured surfaces: least noise
    "normal": (7, 5, 60, 2, 2),
    "permissive": (9, 0, 0, 2, -1),  # textureless / glossy surfaces: more coverage, more noise
}


def _sgbm_disparity(
    rect1, rect2, min_disp: int, num_disp: int, preset: str, vertical: bool
) -> np.ndarray:
    """Semi-global block matching with one of the MATCHING_PRESETS; returns the disparity in pixels."""
    bs, uniq, spw, spr, d12 = MATCHING_PRESETS[preset]
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,  # 1 channel (grayscale)
        disp12MaxDiff=d12,
        uniquenessRatio=uniq,
        speckleWindowSize=spw,
        speckleRange=spr,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    if vertical:  # SGBM searches along rows: transpose so that the epipolar lines are rows
        disp = sgbm.compute(np.ascontiguousarray(rect1.T), np.ascontiguousarray(rect2.T))
        return np.ascontiguousarray(disp.astype(np.float32).T / 16.0)
    return sgbm.compute(rect1, rect2).astype(np.float32) / 16.0


def _imwrite(path: str, img: np.ndarray):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)


class ReconstructionError(RuntimeError):
    """Raised with a user-readable message when a processing step fails."""


# ----------------------------------------------------------------------------
# JRC correlations
# ----------------------------------------------------------------------------
# Z2 -> JRC correlations (coefficients as tabulated in the literature, checked against two independent summaries):
#   Tse & Cruden (1979): JRC = 32.2 + 32.47 log10(Z2); the profiles were enlarged 2.5x and read every 1.27 mm, i.e. an
#       effective sampling interval of about 0.5 mm.
#   Yu & Vayssade (1991): JRC = a Z2 + b with a sampling-interval dependent (a, b): 0.25, 0.5 and 1.0 mm.
#   Tatone & Grasselli (2010): JRC = a Z2^b + c at 0.5 mm and at 1.0 mm.
_YU_VAYSSADE = {0.25: (60.32, -4.51), 0.5: (61.79, -3.47), 1.0: (64.22, -2.31)}
_TATONE_GRASSELLI = {0.5: (51.85, 0.60, -10.37), 1.0: (55.03, 0.74, -6.10)}
JRC_DX_TOL = (
    0.15  # a sampling interval within 15 % of a tabulated one is accepted for that correlation
)


def _key_within(keys, dx_mm: float, tol: float = JRC_DX_TOL):
    k = min(keys, key=lambda c: abs(c - dx_mm))
    return k if abs(k - dx_mm) <= tol * k else None


def jrc_tatone_raw(z2: float, dx_mm: float) -> float:
    """Tatone & Grasselli (2010) JRC from Z2, unclipped; NaN when the sampling interval is not 0.5 or 1.0 mm."""
    k = _key_within(_TATONE_GRASSELLI, dx_mm)
    if k is None:
        return float("nan")
    a, b, c = _TATONE_GRASSELLI[k]
    return float(a * max(z2, 0.0) ** b + c)


def jrc_from_z2(z2: float, dx_mm: float):
    """Return (JRC_TseCruden, JRC_YuVayssade, nearest_dx_used)."""
    tc = 32.2 + 32.47 * np.log10(max(z2, 1e-6))
    key = min(_YU_VAYSSADE, key=lambda k: abs(k - dx_mm))
    a, b = _YU_VAYSSADE[key]
    return float(np.clip(tc, 0, 20)), float(np.clip(a * z2 + b, 0, 20)), key


JRC_MAX = 20.0  # the Barton scale; the Z2 correlations were fitted on JRC 0-20 profiles


def jrc_raw_from_z2(z2: float, dx_mm: float):
    """Unclipped (JRC_TseCruden, JRC_YuVayssade): values above 20 are outside the range of the correlations."""
    tc = 32.2 + 32.47 * np.log10(max(z2, 1e-6))
    key = min(_YU_VAYSSADE, key=lambda k: abs(k - dx_mm))
    a, b = _YU_VAYSSADE[key]
    return float(tc), float(a * z2 + b)


NOISE_DOMINANT = 0.7  # share of Z2^2 above which fine-scale content is treated as measurement noise
NOISE_POSSIBLE = 0.3


def estimate_noise_sigma(z: np.ndarray, dx_mm: float) -> float:
    """Fine-scale (sample-to-sample) height scatter of a detrended profile, in mm.

    Robust (MAD) scatter of the second differences, which are 6 * sigma^2 in variance for white noise and small for a
    smooth surface. Real roughness at the sampling scale cannot be told from noise, so this is an UPPER BOUND of the
    measurement noise (and of its share of Z2).
    """
    z = np.asarray(z, float)
    if z.size < 10:
        return float("nan")
    d2 = z[2:] - 2.0 * z[1:-1] + z[:-2]
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))


def noise_class(share: float) -> str:
    if not np.isfinite(share):
        return "unknown"
    return (
        "dominant"
        if share >= NOISE_DOMINANT
        else "possible" if share >= NOISE_POSSIBLE else "negligible"
    )


def _jrc_bracket(lo: float, hi: float) -> str:
    """'lo to hi' for the JRC with and without the noise part of Z2 (values above 20 shown as >20)."""
    if lo > JRC_MAX:
        return ">20"
    lo = max(lo, 0.0)
    return f"{lo:.0f} to " + (">20" if hi > JRC_MAX else f"{max(hi, 0.0):.0f}")


def _round_int(x: float) -> int:
    return int(np.floor(x + 0.5))


def _jrc_cell(clipped: float, raw: float) -> str:
    if not np.isfinite(clipped):
        return "n/a"
    return ">20" if np.isfinite(raw) and raw > JRC_MAX else f"{_round_int(clipped)}"


def fmt_jrc(clipped: float, raw: float, std: Optional[float] = None) -> str:
    """JRC for a report line: an integer (JRC is read on a 0-20 scale), '+/- SD' of the profiles (at least 1, the
    resolution of the scale) or '>20' when the correlation is saturated."""
    if not np.isfinite(clipped):
        return "n/a (needs 0.5 or 1.0 mm sampling)"
    if np.isfinite(raw) and raw > JRC_MAX:
        return f">20 (unclipped {raw:.0f})"
    return f"{_round_int(clipped)}" + (f" +/- {max(1, _round_int(std))}" if std is not None else "")


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def read_f35(path: str) -> Optional[float]:
    """35 mm-equivalent focal length from EXIF, or None."""
    return read_exif(path).f35_mm


def load_image(path: str, max_dim: int = 2400) -> np.ndarray:
    """Read an image (unicode-safe paths), apply EXIF orientation, optional downscale."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ReconstructionError(f"Cannot read image: {path}")
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / max(h, w)
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def polygon_mask(shape, pts) -> Optional[np.ndarray]:
    if pts is None or len(pts) < 3:
        return None
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, float)).astype(np.int32)], 255)
    return m


# ----------------------------------------------------------------------------
# Result containers
# ----------------------------------------------------------------------------
@dataclass
class ReconResult:
    pts_fracture: np.ndarray  # (N,3) cm, camera-1 frame
    pts_reference: Optional[np.ndarray]  # (M,3) cm or None
    ruler_vec: np.ndarray  # (3,) cm, ruler start->end
    scale_cm_per_unit: float
    f_px: float
    f35_mm: float
    n_matches: int
    n_inliers: int
    median_epi_err_px: float
    triang_angle_deg: float
    baseline_cm: float
    depth_cm: float
    sigma_z_mm: float
    warnings: List[str] = field(default_factory=list)
    colors_fracture: Optional[np.ndarray] = None  # (N,3) uint8 RGB from image 1
    matching_used: str = ""  # dense-matching preset that produced the model
    camera_source: str = ""  # exif | manual | calibration | default
    camera_label: str = ""  # camera make/model when known
    f_unc_pct: Optional[float] = None  # focal-length uncertainty (percent) when known
    lens_corrected: bool = False  # lens distortion removed with a calibration

    def quality_line(self) -> str:
        """One line with the reconstruction quality numbers (for logs and test failures)."""
        return (
            f"matching={self.matching_used} matches/inliers={self.n_matches}/{self.n_inliers} "
            f"epipolar={self.median_epi_err_px:.3f}px triangulation={self.triang_angle_deg:.2f}deg "
            f"depth_noise={self.sigma_z_mm:.3f}mm f35={self.f35_mm:.2f}"
        )


@dataclass
class Orientation:
    referenced: bool
    dip_deg: float
    dip_dir_deg: float
    ruler_tilt_deg: float
    plane_rms_mm: float
    centroid: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray
    up: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    P: np.ndarray  # kept points, camera frame (cm)
    L: np.ndarray  # kept points, local frame (cm): u, v, w
    colors: Optional[np.ndarray] = None  # (N,3) uint8 RGB of kept points
    L0: Optional[np.ndarray] = (
        None  # kept points in the UNROTATED local frame (u down-dip, v strike), cm
    )
    shear_base_deg: float = (
        0.0  # angle (CCW from down-dip u) of the long axis of the fracture outline
    )
    shear_offset_deg: float = 0.0  # user fine-tuning added to shear_base_deg
    aspect: float = (
        1.0  # long/short axis ratio of the outline (reliability of the default direction)
    )
    u_rot: Optional[np.ndarray] = (
        None  # 3D unit vector of the shear direction (in the fracture plane)
    )
    v_rot: Optional[np.ndarray] = None  # 3D unit vector perpendicular to it (in the fracture plane)
    shear_azimuth_deg: float = (
        0.0  # azimuth of the shear axis (mod 180) clockwise from the reference X axis
    )

    def world(self) -> np.ndarray:
        """Points in the (X, Y, up) frame (cm), centred on the fracture."""
        return (self.P - self.centroid) @ np.stack([self.X, self.Y, self.up], axis=1)


@dataclass
class AnalysisParams:
    dx_mm: float = 0.5  # sampling interval of profiles / grid
    n_sections: int = 5  # profiles per direction
    profile_len_mm: float = 100.0  # window length for Z2/JRC (Barton: 100 mm)
    smooth_sigma_mm: float = 0.0  # optional Gaussian smoothing of the height grid
    min_profile_mm: float = 20.0


@dataclass
class Profile:
    direction: str
    index: int
    offset_mm: float
    x: np.ndarray
    z: np.ndarray  # detrended full-line heights (mm)
    windows: List[dict]
    length_mm: float = 0.0
    Z2: float = float("nan")
    JRC_TC: float = float("nan")
    JRC_YV: float = float("nan")
    JRC_TC_raw: float = float("nan")  # not clipped to 0-20
    JRC_YV_raw: float = float("nan")
    JRC_TG: float = float(
        "nan"
    )  # Tatone & Grasselli (NaN when the sampling interval is not 0.5 / 1.0 mm)
    JRC_TG_raw: float = float("nan")


@dataclass
class Analysis:
    params: AnalysisParams
    u: np.ndarray
    v: np.ndarray
    Z: np.ndarray  # (ny, nx) heights in mm, NaN outside data
    shear_profiles: List[Profile]
    perp_profiles: List[Profile]
    summary: dict  # {"Shear": {...}, "Perp": {...}}
    grasselli: dict  # direction label -> dict or None
    rose_phi: np.ndarray
    rose_z2: np.ndarray
    rose_jrc: np.ndarray
    coverage: float
    warnings: List[str] = field(default_factory=list)
    surface: dict = field(default_factory=dict)  # areal parameters: Sa, Sq, Rs, Sdr, area
    ortho: Optional[np.ndarray] = None  # (ny,nx,3) true-colour image on the grid, NaN = no data
    profile_table: List[dict] = field(default_factory=list)
    ortho_base: Optional[np.ndarray] = (
        None  # true-colour image in the UNROTATED frame (fixed orthophoto view)
    )
    base_u: Optional[np.ndarray] = None
    base_v: Optional[np.ndarray] = None
    theta_deg: float = 0.0  # rotation between the unrotated frame and the analysis frame


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def _robust_sigma(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9)


def fit_plane(
    pts: np.ndarray, k: float = 3.0, n_iter: int = 5, max_fit: int = 100000, seed: int = 0
):
    """Robust (iteratively trimmed) least-squares plane. Returns (centroid, normal facing the camera)."""
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), max_fit, replace=False)] if len(pts) > max_fit else pts
    sel = np.ones(len(sub), bool)
    c = sub.mean(0)
    n = np.array([0.0, 0.0, 1.0])
    for _ in range(n_iter):
        c = sub[sel].mean(0)
        _, _, vt = np.linalg.svd(sub[sel] - c, full_matrices=False)
        n = vt[2]
        r = (sub - c) @ n
        sig = _robust_sigma(r[sel])
        new = np.abs(r - np.median(r[sel])) < k * sig
        if new.sum() < 10:
            break
        sel = new
    if np.dot(n, -c) < 0:  # camera sits at the origin
        n = -n
    return c, n


def _outlier_mask(P: np.ndarray, k: float = 8.0) -> np.ndarray:
    """Boolean mask that drops far-away stereo outliers (3D distance from the median centre, robust threshold)."""
    if len(P) < 100:
        return np.ones(len(P), bool)
    d = np.linalg.norm(P - np.median(P, axis=0), axis=1)
    return d < np.median(d) + k * _robust_sigma(d)


def fit_plane_ransac(
    pts: np.ndarray,
    rel_thresh: float = 0.01,
    n_iter: int = 400,
    max_fit: int = 30000,
    seed: int = 0,
):
    """Dominant plane of a point set that may contain a lot of garbage (bad matches, objects, shadows).
    rel_thresh is the inlier distance as a fraction of the median depth (scale free).
    Returns (centroid, normal facing the camera, inlier_fraction, robust_scatter_rel)."""
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), max_fit, replace=False)] if len(pts) > max_fit else pts
    depth = max(abs(float(np.median(sub[:, 2]))), 1e-9)
    thr = rel_thresh * depth
    best_n, best_c, best_cnt = None, None, -1
    for _ in range(n_iter):
        i = rng.choice(len(sub), 3, replace=False)
        a, b, c3 = sub[i]
        nrm = np.cross(b - a, c3 - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        cnt = int(np.sum(np.abs((sub - a) @ nrm) < thr))
        if cnt > best_cnt:
            best_cnt, best_n, best_c = cnt, nrm, a
    if best_n is None:
        raise ReconstructionError("Cannot fit a plane to the reference points.")
    inl = np.abs((sub - best_c) @ best_n) < 2 * thr  # refine on a slightly wider band
    for _ in range(3):
        c = sub[inl].mean(0)
        _, _, vt = np.linalg.svd(sub[inl] - c, full_matrices=False)
        n = vt[2]
        inl = np.abs((sub - c) @ n) < 2 * thr
    c = sub[inl].mean(0)
    scatter = _robust_sigma(((sub - c) @ n)[inl]) / depth
    if np.dot(n, -c) < 0:
        n = -n
    return c, n, float(inl.mean()), float(scatter)


POSE_RANSAC_THRESHOLD_PX = 1.0  # inlier threshold of the essential-matrix RANSAC
POSE_REFINE = True  # refine the relative pose on all inliers (see _refine_pose)


def _skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _sampson_px(x1, x2, E, f):
    """Signed Sampson residuals in pixels for normalised homogeneous points."""
    Ex1 = x1 @ E.T
    Etx2 = x2 @ E
    num = np.sum(x2 * Ex1, axis=1)
    den = np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)
    return f * num / np.maximum(den, 1e-12)


def _refine_pose(p1, p2, K, R, t, inlier, scale_px: float = 0.4):
    """Maximum-likelihood refinement of the relative pose, independent of RANSAC's choice of sample.

    RANSAC returns the essential matrix of the best minimal sample, so two runs (or two platforms) can return poses
    that fit equally many matches but differ slightly; with a small baseline the orientation of the reconstructed
    surface is very sensitive to that. Starting from the RANSAC pose, the rotation (3 parameters) and the translation
    direction (2 parameters) are fitted to ALL matches with a robust (soft-L1) Sampson error, and the inlier set is
    re-selected from the fitted model (3 MAD) a few times, so the result no longer depends on the RANSAC threshold or
    sample. Returns (R, t, E, inlier mask over all matches, improved).
    """
    from scipy.optimize import least_squares

    Kinv = np.linalg.inv(K)
    x1 = (Kinv @ np.c_[p1, np.ones(len(p1))].T).T
    x2 = (Kinv @ np.c_[p2, np.ones(len(p2))].T).T
    f = float(K[0, 0])
    R0 = np.asarray(R, float)
    t0 = np.asarray(t, float).ravel()
    t0 = t0 / np.linalg.norm(t0)
    keep = (R0, t0.reshape(3, 1), _skew(t0) @ R0, np.asarray(inlier, bool), False)

    def fit(Rc, tc, mask):
        u = np.cross(tc, [1.0, 0.0, 0.0])
        if np.linalg.norm(u) < 1e-3:
            u = np.cross(tc, [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(tc, u)

        def pose(par):
            Rm = cv2.Rodrigues(par[:3].reshape(3, 1))[0] @ Rc
            tm = tc + par[3] * u + par[4] * v
            return Rm, tm / np.linalg.norm(tm)

        def res(par):
            Rm, tm = pose(par)
            return _sampson_px(x1[mask], x2[mask], _skew(tm) @ Rm, f)

        sol = least_squares(
            res, np.zeros(5), loss="soft_l1", f_scale=scale_px, x_scale=1e-2, max_nfev=200
        )
        if not np.all(np.isfinite(sol.x)):
            return None
        return pose(sol.x)

    Rc, tc, mask = R0, t0, np.asarray(inlier, bool)
    try:
        for _ in range(3):
            out = fit(Rc, tc, mask)
            if out is None:
                return keep
            Rc, tc = out
            r = _sampson_px(x1, x2, _skew(tc) @ Rc, f)
            sigma = 1.4826 * float(np.median(np.abs(r[mask])))
            mask = np.abs(r) < float(np.clip(3.0 * sigma, 0.4, 1.5))
            if mask.sum() < 30:
                return keep
    except Exception:
        return keep
    return Rc, tc.reshape(3, 1), _skew(tc) @ Rc, mask, True


def triangulate(K, R, t, p1, p2) -> np.ndarray:
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])
    a = np.asarray(p1, np.float64).reshape(-1, 2).T
    b = np.asarray(p2, np.float64).reshape(-1, 2).T
    X = cv2.triangulatePoints(P1, P2, a, b)
    return (X[:3] / X[3]).T


def _sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]
    x2 = np.c_[p2, np.ones(len(p2))]
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def _match_features(g1, g2):
    sift = cv2.SIFT_create(nfeatures=12000)
    kp1, d1 = sift.detectAndCompute(g1, None)
    kp2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(kp1) < 30 or len(kp2) < 30:
        raise ReconstructionError("Too few image features. Check focus, exposure and texture.")
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(d1, d2, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    back = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}  # mutual check
    good = [m for m in good if back.get(m.trainIdx) == m.queryIdx]
    if len(good) < 40:
        raise ReconstructionError(
            f"Only {len(good)} reliable matches between the images (need >= 40)."
        )
    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return p1, p2


# ----------------------------------------------------------------------------
# Reconstruction
# ----------------------------------------------------------------------------
def reconstruct(
    img1,
    img2,
    fracture_mask,
    ruler1,
    ruler2,
    ruler_len_cm,
    f35_mm: Optional[float] = None,
    reference_mask=None,
    matching: str = "auto",
    debug_dir: Optional[str] = None,
    max_points: int = 600_000,
    sigma_d_px: float = 0.25,
    progress: Optional[Callable[[str], None]] = None,
    camera: Optional[CameraModel] = None,
) -> ReconResult:
    """
    camera         : intrinsics (and lens distortion) of the photographs; overrides ``f35_mm`` when given.
    img1, img2     : BGR images of identical size.
    fracture_mask  : uint8 mask (img1) of the fracture surface.
    reference_mask : uint8 mask (img1) of a horizontal surface (e.g. table) or None.
    ruler1         : ((x,y),(x,y)) start/end tick in img1.
    ruler2         : same two ticks in img2 (optional if a reference ROI is given: then only a cross-check).
    """
    log = progress or (lambda m: None)
    warnings: List[str] = []

    if img1.shape[:2] != img2.shape[:2]:
        raise ReconstructionError(
            "Both images must have the same size (same camera & orientation)."
        )
    if fracture_mask is None:
        raise ReconstructionError("Draw the fracture ROI on image 1.")
    if ruler1 is None:
        raise ReconstructionError("Mark the ruler (two ticks) on Image 1.")
    if ruler_len_cm <= 0:
        raise ReconstructionError("Ruler length must be > 0.")

    h, w = img1.shape[:2]
    cam_source, cam_label, f_unc, lens_corrected = "", "", None, False
    if camera is not None:
        try:
            cam = camera.scaled(w, h)
        except CameraError as e:
            raise ReconstructionError(str(e)) from e
        if cam.has_distortion():
            log("Removing lens distortion...")
            img1, img2, (fracture_mask, reference_mask), (ruler1, ruler2) = undistort_inputs(
                cam, img1, img2, (fracture_mask, reference_mask), (ruler1, ruler2)
            )
            lens_corrected = True
        K = cam.K()
        f_px = cam.f_px
        f35_mm = cam.f35_mm
        cam_source, cam_label, f_unc = cam.source, cam.label, cam.f_unc_pct
    else:
        if f35_mm is None:
            f35_mm = DEFAULT_F35
            warnings.append(
                f"No focal length known: assumed {DEFAULT_F35:.0f} mm (35 mm equiv.). "
                "Metric accuracy and relief will be affected; enter the real value."
            )
        f_px = f35_mm * np.hypot(w, h) / DIAG_35MM
        K = np.array([[f_px, 0, w / 2.0], [0, f_px, h / 2.0], [0, 0, 1.0]])
    dist = np.zeros(5)  # images are distortion-free from here on

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # ---- relative pose from the WHOLE image (table + sample => non-planar scene)
    log("Matching features (SIFT)...")
    p1, p2 = _match_features(g1, g2)
    E, inl = cv2.findEssentialMat(
        p1, p2, K, method=cv2.RANSAC, prob=0.9999, threshold=POSE_RANSAC_THRESHOLD_PX
    )
    if E is None:
        raise ReconstructionError("Essential-matrix estimation failed.")
    if E.shape != (3, 3):
        E = E[:3]
    n_pose, R, t, mask_pose = cv2.recoverPose(E, p1, p2, K, mask=inl.copy())
    ok = mask_pose.ravel() > 0
    if n_pose < 30:
        raise ReconstructionError(f"Relative pose is poorly constrained ({n_pose} inliers).")
    Kinv = np.linalg.inv(K)
    if POSE_REFINE:
        R, t, E, mask_ref, refined = _refine_pose(p1, p2, K, R, t, ok)
        if refined:
            log("Relative pose refined on all matches.")
            tt = t.reshape(3, 1)
            X = triangulate(K, R, tt, p1[mask_ref], p2[mask_ref])
            front = (X[:, 2] > 0) & ((R @ X.T + tt)[2] > 0)  # in front of both cameras
            ok = np.zeros(len(p1), bool)
            ok[np.flatnonzero(mask_ref)[front]] = True
    q1, q2 = p1[ok], p2[ok]
    F = Kinv.T @ E @ Kinv
    epi = float(np.median(_sampson(F, q1, q2)))
    t = t.reshape(3, 1)

    Xin = triangulate(K, R, t, q1, q2)
    C2 = (-R.T @ t).ravel()
    r1 = Xin / np.linalg.norm(Xin, axis=1, keepdims=True)
    r2 = Xin - C2
    r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
    pos = Xin[:, 2] > 0
    tri_angle = float(np.degrees(np.median(np.arccos(np.clip(np.sum(r1 * r2, 1), -1, 1))[pos])))
    if tri_angle < 3:
        warnings.append(
            f"Triangulation angle only {tri_angle:.1f} deg: depth will be noisy. Move the camera more between shots."
        )
    if tri_angle > 35:
        warnings.append(
            f"Triangulation angle {tri_angle:.1f} deg is large: dense matching may fail."
        )
    if epi > 1.0:
        warnings.append(
            f"Median epipolar error {epi:.2f} px is high (lens distortion / wrong focal length / motion)."
        )

    # ---- rectification + dense matching
    log("Rectifying and computing dense disparity (SGBM)...")
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K, dist, K, dist, (w, h), R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1
    )  # alpha=1: keep every pixel (ROIs must not be cropped away)
    m1x, m1y = cv2.initUndistortRectifyMap(K, dist, R1, P1, (w, h), cv2.CV_32FC1)
    m2x, m2y = cv2.initUndistortRectifyMap(K, dist, R2, P2, (w, h), cv2.CV_32FC1)
    rect1 = cv2.remap(g1, m1x, m1y, cv2.INTER_LINEAR)
    rect2 = cv2.remap(g2, m2x, m2y, cv2.INTER_LINEAR)
    rect_f = cv2.remap(fracture_mask, m1x, m1y, cv2.INTER_NEAREST)
    rect_r = (
        cv2.remap(reference_mask, m1x, m1y, cv2.INTER_NEAREST)
        if reference_mask is not None
        else None
    )

    # data-driven disparity range from matched inliers in / near the regions of interest
    ru1 = cv2.undistortPoints(q1.reshape(-1, 1, 2), K, dist, R=R1, P=P1).reshape(-1, 2)
    ru2 = cv2.undistortPoints(q2.reshape(-1, 1, 2), K, dist, R=R2, P=P2).reshape(-1, 2)
    use = np.ones(len(q1), bool)  # all inliers: the table and the sample sit at different depths
    vertical = abs(P2[1, 3]) > abs(
        P2[0, 3]
    )  # camera moved up/down in the frame -> OpenCV builds a vertical-stereo pair
    ax_ = 1 if vertical else 0
    d = ru1[use, ax_] - ru2[use, ax_]
    lo, hi = np.percentile(d, [1, 99])
    pad = max(24.0, 0.35 * (hi - lo))
    min_disp = int(np.floor(lo - pad))
    num_disp = int(np.clip(np.ceil((hi + pad - min_disp) / 16.0) * 16, 32, 1024))

    if matching != "auto" and matching not in MATCHING_PRESETS:
        raise ReconstructionError(f"Unknown dense-matching preset '{matching}'.")
    order = ("strict", "normal", "permissive") if matching == "auto" else (matching,)
    roi_area = max(int(np.count_nonzero(rect_f)), 1)
    for used_matching in order:
        disp = _sgbm_disparity(rect1, rect2, min_disp, num_disp, used_matching, vertical)
        cover = np.count_nonzero((disp > min_disp - 0.5) & (rect_f > 0)) / roi_area
        log(f"Dense matching '{used_matching}': {cover * 100:.0f}% of the fracture ROI matched.")
        if cover >= 0.5:  # good enough: do not accept a smoother (less accurate) setting
            break
    if vertical:
        log("Vertical camera shift detected: using transposed matching.")
    if used_matching != "strict":
        warnings.append(
            f"Dense matching '{used_matching}' smooths the relief: roughness (Rq, Z2, JRC) is biased low "
            "(synthetic validation: 'normal' about 6-17 % in Z2, 'permissive' about 9-27 %). Sharper photos, "
            "more texture or a larger camera shift allow the accurate 'strict' setting."
        )
    if debug_dir:
        try:  # diagnostics must never stop the reconstruction (e.g. read-only folder)
            os.makedirs(debug_dir, exist_ok=True)
            _imwrite(os.path.join(debug_dir, "rect_left.png"), rect1)
            _imwrite(os.path.join(debug_dir, "rect_right.png"), rect2)
            _imwrite(os.path.join(debug_dir, "roi_rectified.png"), rect_f)
            okd = disp > min_disp - 0.5
            dn = np.zeros_like(rect1)
            if okd.any():
                lo_, hi_ = np.percentile(disp[okd], [2, 98])
                dn = np.clip((disp - lo_) / max(hi_ - lo_, 1e-6) * 255, 0, 255).astype(np.uint8)
            dc = cv2.applyColorMap(dn, cv2.COLORMAP_JET)
            dc[~okd] = 0
            _imwrite(os.path.join(debug_dir, "disparity.png"), dc)
            log(f"Debug images saved in {debug_dir}")
        except OSError as e:
            debug_dir = None
            log(f"Debug images not saved ({e}).")
    xyz = cv2.reprojectImageTo3D(disp, Q)
    good = (
        (disp > min_disp - 0.5) & np.isfinite(xyz[..., 2]) & (xyz[..., 2] > 0)
    )  # invalid = min_disp-1

    rect_c = cv2.remap(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), m1x, m1y, cv2.INTER_LINEAR)

    def collect(rect_mask, with_color=False):
        sel = good & (rect_mask > 0)
        P = xyz[sel] @ R1  # rectified frame -> camera-1 frame (baseline units)
        return (P, rect_c[sel]) if with_color else P

    pf, cf = collect(rect_f, True)
    roi_px = int(np.count_nonzero(rect_f))
    frac = len(pf) / max(roi_px, 1)
    if frac < 0.25:
        raise ReconstructionError(
            f"Dense matching worked on only {frac * 100:.0f}% of the fracture ROI ({len(pf)} of {roi_px} px), so the 3D model "
            f"is unreliable (matches {len(p1)}, inliers {int(ok.sum())}). Typical causes: blur, glare/shiny surface, too little texture, "
            "images too different (move less / keep lighting identical), or a ROI that includes background. "
            "Try the 'permissive' dense-matching setting."
            + (f" Debug images: {debug_dir}" if debug_dir else "")
        )
    if len(pf) < 2000:
        raise ReconstructionError(
            f"Dense matching produced only {len(pf)} points in the fracture ROI "
            "(texture/lighting/ROI). No sparse fallback is used on purpose."
        )
    sel_r = (good & (rect_r > 0)) if rect_r is not None else None
    pr = collect(rect_r) if rect_r is not None else None
    pr_raw = pr
    if pr is not None and len(pr) < 500:
        warnings.append(
            "Too few points on the horizontal reference ROI: orientation will be relative to the camera."
        )
        pr = None

    keep_f = _outlier_mask(pf)
    pf, cf = pf[keep_f], cf[keep_f]
    if pr is not None:
        pr = pr[_outlier_mask(pr)]
    xi = np.clip(q1[:, 0].astype(int), 0, w - 1)
    yi = np.clip(q1[:, 1].astype(int), 0, h - 1)
    inroi = (fracture_mask[yi, xi] > 0) & (Xin[:, 2] > 0)
    if inroi.sum() >= 8:
        ratio_d = float(np.median(pf[:, 2]) / np.median(Xin[inroi, 2]))
        if not (0.7 <= ratio_d <= 1.4):
            raise ReconstructionError(
                f"Dense depth and sparse feature depth disagree (ratio {ratio_d:.2f}): the dense 3D model is wrong. "
                "Improve texture/lighting (matte, textured surfaces; no glare), use a larger camera shift (10-20 deg) "
                "and keep both photos equally sharp."
            )

    # ---- metric scale from the ruler
    ruler_len = float(ruler_len_cm)

    def _scale_from_plane():
        # Preferred: the ruler lies ON the reference plane, so one image is enough: intersect the viewing
        # rays of the two marked ticks with that plane (no tick-to-tick matching between images needed).
        cpl, npl, inl_frac, rel_noise = fit_plane_ransac(pr)
        Kinv_ = np.linalg.inv(K)
        if debug_dir and pr_raw is not None:
            try:  # colour-coded distance of every ROI point from the fitted plane
                ys, xs = np.nonzero(sel_r)
                rel = np.abs((pr_raw - cpl) @ npl) / max(abs(float(np.median(pr_raw[:, 2]))), 1e-9)
                col = cv2.applyColorMap(
                    np.clip(rel / 0.03 * 255, 0, 255).astype(np.uint8).reshape(-1, 1),
                    cv2.COLORMAP_JET,
                )
                vis = cv2.cvtColor(rect1, cv2.COLOR_GRAY2BGR)
                vis[ys, xs] = (0.35 * vis[ys, xs] + 0.65 * col.reshape(-1, 3)).astype(np.uint8)
                _imwrite(os.path.join(debug_dir, "reference_check.png"), vis)
            except OSError:
                pass
        log(
            f"Reference plane: {inl_frac * 100:.0f}% of the ROI points on one plane, scatter {rel_noise * 100:.1f}% of the distance."
        )
        if inl_frac < 0.25 or rel_noise > 0.02:
            raise ReconstructionError(
                f"The horizontal reference ROI is not a clean flat plane: only {inl_frac * 100:.0f}% of its points lie on one plane "
                f"(scatter {rel_noise * 100:.1f}% of the distance; need at least 25% and below 2%). "
                "Draw it only on flat, textured table: no sample, no ruler, no glove/clamp, no shadow/glare, and avoid glossy or "
                "plain-colour areas. "
                + (
                    f"The picture 'reference_check.png' in {debug_dir} shows which part of the ROI is bad "
                    "(blue = on the plane, red = far from it)."
                    if debug_dir
                    else ""
                )
            )

        def on_plane(px, origin, Rwc):
            dv = Rwc @ (Kinv_ @ np.array([px[0], px[1], 1.0]))
            den = float(dv @ npl)
            if abs(den) < 1e-9:
                raise ReconstructionError("Ruler ray is parallel to the reference plane.")
            tt = float((cpl - origin) @ npl) / den
            if tt <= 0:
                ang = float(np.degrees(np.arccos(np.clip(abs(npl[2]), 0, 1))))
                raise ReconstructionError(
                    f"The fitted reference plane is not the table under the ruler (ruler rays hit it behind the camera; the plane normal is "
                    f"{ang:.0f} deg from the camera axis, which is implausible for a table photographed from above). "
                    "Redraw the reference ROI on flat, textured table only, away from the sample - or the camera pose of this "
                    "photo pair is unreliable (see reference_check.png / disparity.png)."
                )
            return origin + tt * dv

        A = on_plane(ruler1[0], np.zeros(3), np.eye(3))
        B = on_plane(ruler1[1], np.zeros(3), np.eye(3))
        D = float(np.linalg.norm(A - B))
        if D < 1e-9:
            raise ReconstructionError("Ruler marks on Image 1 coincide.")
        if ruler2 is not None:
            C2_ = (-R.T @ t).ravel()
            A2 = on_plane(ruler2[0], C2_, R.T)
            B2 = on_plane(ruler2[1], C2_, R.T)
            D2 = float(np.linalg.norm(A2 - B2))
            ratio = D2 / D
            if abs(ratio - 1) > 0.05:
                warnings.append(
                    f"Ruler marks disagree between the images: length ratio Image2/Image1 = {ratio:.2f} "
                    "(should be ~1.00). Probably not the same ticks. Scale was taken from Image 1 only: "
                    "check that Image 1 marks match the length you typed."
                )
            else:
                D = 0.5 * (D + D2)
        return ruler_len / D, (B - A) * (ruler_len / D)

    plane_failure = None
    if pr is not None:
        try:
            s, ruler_vec = _scale_from_plane()
        except ReconstructionError as e_plane:
            plane_failure = str(e_plane)
            if ruler2 is None:
                raise ReconstructionError(
                    plane_failure
                    + " TIP: mark the same two ticks on Image 2 as well; the program can then "
                    "fall back to triangulation and still build the model."
                )
            pr = None
            warnings.append(
                "REFERENCE PLANE UNUSABLE, so the orientation is relative to the camera, NOT a geological dip. "
                "Reason: " + plane_failure
            )
    if pr is None:
        if ruler2 is None:
            raise ReconstructionError(
                "Without a horizontal reference ROI the ruler must be marked on BOTH images."
            )
        A, B = triangulate(K, R, t, [ruler1[0], ruler1[1]], [ruler2[0], ruler2[1]])
        D = float(np.linalg.norm(A - B))
        if D < 1e-9 or A[2] <= 0 or B[2] <= 0:
            raise ReconstructionError(
                "Ruler endpoints triangulate behind the cameras: mark the SAME ticks in the same order on both images."
            )
        s = ruler_len / D
        ruler_vec = (B - A) * s

    pf = pf * s
    if pr is not None:
        pr = pr * s
    rng = np.random.default_rng(0)
    if len(pf) > max_points:
        idx = rng.choice(len(pf), max_points, replace=False)
        pf, cf = pf[idx], cf[idx]
    if pr is not None and len(pr) > max_points:
        pr = pr[rng.choice(len(pr), max_points, replace=False)]

    depth_cm = float(np.median(pf[:, 2]))
    baseline_cm = float(s * np.linalg.norm(t))
    if not (5.0 <= depth_cm <= 300.0):
        warnings.append(
            f"SCALE LOOKS WRONG: camera-to-surface distance came out {depth_cm:.0f} cm. Check the ruler marks "
            "(same ticks) and the typed ruler length, and that the reference ROI is only the flat surface under the ruler."
        )
    sigma_z_mm = float(10.0 * depth_cm**2 * sigma_d_px / (f_px * baseline_cm))
    log("Reconstruction done.")
    return ReconResult(
        pf,
        pr,
        ruler_vec,
        float(s),
        float(f_px),
        float(f35_mm),
        int(len(p1)),
        int(ok.sum()),
        epi,
        tri_angle,
        baseline_cm,
        depth_cm,
        sigma_z_mm,
        warnings,
        colors_fracture=cf,
        matching_used=used_matching,
        camera_source=cam_source,
        camera_label=cam_label,
        f_unc_pct=f_unc,
        lens_corrected=lens_corrected,
    )


# ----------------------------------------------------------------------------
# Orientation
# ----------------------------------------------------------------------------
def orient_points(
    pf: np.ndarray,
    pref: Optional[np.ndarray] = None,
    ruler_vec: Optional[np.ndarray] = None,
    colors: Optional[np.ndarray] = None,
) -> Orientation:
    """Fit the fracture plane and express points in its local (u down-dip, v strike, w normal) frame, then rotate u to the shear direction."""
    c, n = fit_plane(pf)
    res = (pf - c) @ n
    keep = np.abs(res - np.median(res)) < 6.0 * _robust_sigma(
        res
    )  # loose: do not clip real asperities
    referenced = pref is not None and len(pref) >= 500 and ruler_vec is not None
    if referenced:
        _, up, _, _ = fit_plane_ransac(pref)
        rv = np.asarray(ruler_vec, float)
        X = rv - (rv @ up) * up
        X /= np.linalg.norm(X)
        tilt = float(np.degrees(np.arcsin(np.clip(abs(rv @ up) / np.linalg.norm(rv), 0, 1))))
    else:
        up = np.array([0.0, 0.0, -1.0])  # towards the camera
        X = np.array([1.0, 0.0, 0.0])  # image right
        tilt = float("nan")
    Y = np.cross(up, X)

    na = n if n @ up >= 0 else -n
    dip = float(np.degrees(np.arccos(np.clip(na @ up, -1, 1))))
    nh = np.array([na @ X, na @ Y])
    az = (
        float((-np.degrees(np.arctan2(nh[1], nh[0]))) % 360.0) if np.linalg.norm(nh) > 1e-6 else 0.0
    )
    u = -up + (up @ na) * na  # steepest descent direction inside the plane
    if np.linalg.norm(u) < 1e-6:
        u = X - (X @ na) * na
    u /= np.linalg.norm(u)
    v = np.cross(na, u)
    P = pf[keep]
    L0 = (P - c) @ np.stack([u, v, na], axis=1)
    base, aspect = _long_axis(L0)
    if (
        aspect < 1.15
    ):  # nearly round outline: the long axis is meaningless -> keep the down-dip direction
        base = 0.0
    ori = Orientation(
        referenced,
        dip,
        az,
        tilt,
        float(np.std(L0[:, 2]) * 10),
        c,
        u,
        v,
        na,
        up,
        X,
        Y,
        P,
        L0,
        None if colors is None else np.asarray(colors)[keep],
        L0=L0,
        shear_base_deg=base,
        aspect=aspect,
    )
    return set_shear_offset(ori, 0.0)


def _long_axis(L: np.ndarray):
    """Direction of the long axis of the fracture outline inside the fracture plane (principal axis of the points).
    Returns (angle in degrees CCW from the local u axis, in [-90, 90), axis ratio long/short)."""
    uv = L[:, :2] - L[:, :2].mean(axis=0)
    if len(uv) > 200000:
        uv = uv[np.random.default_rng(0).choice(len(uv), 200000, replace=False)]
    wv, V = np.linalg.eigh(np.cov(uv.T))
    major = V[:, 1]
    ang = float((np.degrees(np.arctan2(major[1], major[0])) + 90.0) % 180.0 - 90.0)
    return ang, float(np.sqrt(max(wv[1], 1e-18) / max(wv[0], 1e-18)))


def set_shear_offset(ori: Orientation, offset_deg: float) -> Orientation:
    """Profile frame with u along (long axis of the outline + offset). Positive offset = counter-clockwise
    (seen on the orthophoto, u to the right, v up). Cheap: only rotates the stored coordinates."""
    th = np.radians(ori.shear_base_deg + offset_deg)
    c, s = np.cos(th), np.sin(th)
    L0 = ori.L0
    L = np.column_stack([c * L0[:, 0] + s * L0[:, 1], -s * L0[:, 0] + c * L0[:, 1], L0[:, 2]])
    u_rot = c * ori.u + s * ori.v
    v_rot = -s * ori.u + c * ori.v
    az = float((-np.degrees(np.arctan2(u_rot @ ori.Y, u_rot @ ori.X))) % 180.0)
    return replace(
        ori, L=L, shear_offset_deg=float(offset_deg), u_rot=u_rot, v_rot=v_rot, shear_azimuth_deg=az
    )


def analyze_orientation(
    ori: Orientation, params: Optional["AnalysisParams"] = None, sigma_z_mm: Optional[float] = None
) -> "Analysis":
    """Analyse a fracture in its current profile frame (shear direction = long axis + offset)."""
    return analyze(
        ori.L, params, sigma_z_mm, ori.colors, ori.L0, ori.shear_base_deg + ori.shear_offset_deg
    )


def orient(res: ReconResult) -> Orientation:
    return orient_points(res.pts_fracture, res.pts_reference, res.ruler_vec, res.colors_fracture)


# ----------------------------------------------------------------------------
# Surface gridding and roughness
# ----------------------------------------------------------------------------
def _fill_small_holes(A: np.ndarray, valid: np.ndarray, iters: int = 2):
    """Fill isolated empty cells from their valid 3x3 neighbours."""
    A = np.where(valid, A, 0.0)
    valid = valid.copy()
    for _ in range(iters):
        den = uniform_filter(valid.astype(float), 3, mode="constant")
        num = uniform_filter(A * valid, 3, mode="constant")
        fill = (~valid) & (den >= 4.0 / 9.0)
        A[fill] = num[fill] / den[fill]
        valid = valid | fill
    return A, valid


def grid_surface(
    Lmm: np.ndarray, dx: float, sigma_mm: float = 0.0, colors: Optional[np.ndarray] = None
):
    """Bin points into a regular grid (cell mean), fill 1-cell holes, optional smoothing.
    Returns (u, v, Z, rgb): rgb is the true-colour ortho image on the grid (or None)."""
    u, v, z = Lmm[:, 0], Lmm[:, 1], Lmm[:, 2]
    u0, u1 = np.percentile(u, [0.2, 99.8])
    v0, v1 = np.percentile(v, [0.2, 99.8])
    nx = int(np.ceil((u1 - u0) / dx)) + 1
    ny = int(np.ceil((v1 - v0) / dx)) + 1
    if nx * ny > 8_000_000:
        raise ValueError(
            "Grid too large: the point cloud extent is implausible (bad scale?) - fix the reconstruction first."
        )
    ix = np.floor((u - u0) / dx).astype(np.int64)
    iy = np.floor((v - v0) / dx).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = iy[ok] * nx + ix[ok]
    cnt = np.bincount(flat, minlength=nx * ny).astype(float)
    sm = np.bincount(flat, weights=z[ok], minlength=nx * ny)
    m = cnt > 0
    Z = np.full(nx * ny, np.nan)
    Z[m] = sm[m] / cnt[m]
    Z = Z.reshape(ny, nx)

    Zf, valid = _fill_small_holes(Z, np.isfinite(Z))
    rgb = None
    if colors is not None:
        cols = np.asarray(colors, float)[ok] / 255.0
        chans = []
        cvalid = m.reshape(ny, nx)
        for c in range(3):
            ch = np.full(nx * ny, np.nan)
            ch[m] = np.bincount(flat, weights=cols[:, c], minlength=nx * ny)[m] / cnt[m]
            chf, vv = _fill_small_holes(ch.reshape(ny, nx), cvalid)
            chans.append(np.where(vv, chf, np.nan))
        rgb = np.stack(chans, axis=-1)
    if sigma_mm > 0:
        s = sigma_mm / dx
        den = gaussian_filter(valid.astype(float), s)
        Zf = gaussian_filter(Zf * valid, s) / np.maximum(den, 1e-9)
    Z = np.where(valid, Zf, np.nan)
    Z -= np.nanmean(Z)
    return u0 + dx * np.arange(nx), v0 + dx * np.arange(ny), Z, rgb


def _longest_run(mask: np.ndarray):
    best, start = (0, 0), None
    for i, x in enumerate(np.r_[mask, False]):
        if x and start is None:
            start = i
        elif not x and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _window_metrics(x, z, dx_mm):
    zd = z - np.polyval(np.polyfit(x, z, 1), x)
    slope = np.diff(zd) / np.diff(x)
    z2 = float(np.sqrt(np.mean(slope**2)))
    jtc, jyv, _ = jrc_from_z2(z2, dx_mm)
    rtc, ryv = jrc_raw_from_z2(z2, dx_mm)
    rtg = jrc_tatone_raw(z2, dx_mm)
    return dict(
        h=zd,
        ang=np.degrees(np.arctan(slope)),
        Z2=z2,
        JRC_TC=jtc,
        JRC_YV=jyv,
        JRC_TC_raw=rtc,
        JRC_YV_raw=ryv,
        JRC_TG=float(np.clip(rtg, 0, 20)) if np.isfinite(rtg) else rtg,
        JRC_TG_raw=rtg,
        noise_sigma=estimate_noise_sigma(zd, dx_mm),
        Ra=float(np.mean(np.abs(zd))),
        Rq=float(np.std(zd)),
        Rt=float(np.ptp(zd)),
        x0=float(x[0]),
        x1=float(x[-1]),
    )


def _make_profiles(Z, ucoord, vcoord, direction, p: AnalysisParams) -> List[Profile]:
    dx = p.dx_mm
    along_u = direction == "Shear"
    n_lines = Z.shape[0] if along_u else Z.shape[1]
    coord, off = (ucoord, vcoord) if along_u else (vcoord, ucoord)
    runs = [_longest_run(np.isfinite(Z[i, :] if along_u else Z[:, i])) for i in range(n_lines)]
    lens = np.array([b - a for a, b in runs])
    if lens.size == 0 or lens.max() * dx < p.min_profile_mm:
        return []
    thr = max(0.5 * lens.max(), p.min_profile_mm / dx)
    elig = np.flatnonzero(lens >= thr)
    pos = np.round((np.arange(p.n_sections) + 0.5) / p.n_sections * (len(elig) - 1)).astype(int)
    out = []
    for i in np.unique(elig[pos]):
        a, b = runs[i]
        z = Z[i, a:b] if along_u else Z[a:b, i]
        x = coord[a:b]
        step = max(int(round(p.profile_len_mm / dx)), 5)
        if len(x) > step:  # split into windows of standard length
            idx = [(j * step, (j + 1) * step + 1) for j in range(len(x) // step)]
        else:
            idx = [(0, len(x))]
        wins = [_window_metrics(x[s_:e_], z[s_:e_], dx) for s_, e_ in idx if e_ - s_ >= 5]
        if not wins:
            continue
        zfull = z - np.polyval(np.polyfit(x, z, 1), x)
        out.append(
            Profile(
                direction,
                len(out) + 1,
                float(off[i]),
                x,
                zfull,
                wins,
                length_mm=float(x[-1] - x[0]),
                Z2=float(np.mean([w["Z2"] for w in wins])),
                JRC_TC=float(np.mean([w["JRC_TC"] for w in wins])),
                JRC_YV=float(np.mean([w["JRC_YV"] for w in wins])),
                JRC_TC_raw=float(np.mean([w["JRC_TC_raw"] for w in wins])),
                JRC_YV_raw=float(np.mean([w["JRC_YV_raw"] for w in wins])),
                JRC_TG=float(np.mean([w["JRC_TG"] for w in wins])),
                JRC_TG_raw=float(np.mean([w["JRC_TG_raw"] for w in wins])),
            )
        )
    return out


def _summarize(profiles: List[Profile], dx):
    profs = [p for p in profiles if p.windows]
    if not profs:
        return None
    wins = [w for pr in profs for w in pr.windows]
    h = np.concatenate([w["h"] for w in wins])
    ang = np.concatenate([w["ang"] for w in wins])
    z2 = np.array([p.Z2 for p in profs])
    jtc = np.array([p.JRC_TC for p in profs])  # JRC per profile first, then mean over profiles
    jyv = np.array([p.JRC_YV for p in profs])
    rtc = np.array([p.JRC_TC_raw for p in profs])
    ryv = np.array([p.JRC_YV_raw for p in profs])
    jtg = np.array([p.JRC_TG for p in profs])
    rtg = np.array([p.JRC_TG_raw for p in profs])
    sig = np.array([w["noise_sigma"] for w in wins], float)
    sigma = float(np.sqrt(np.nanmean(sig**2))) if np.isfinite(sig).any() else float("nan")
    z2m = float(z2.mean())
    z2n = float(np.sqrt(2.0) * sigma / dx) if np.isfinite(sigma) else float("nan")
    share = (
        float(np.clip(z2n**2 / z2m**2, 0.0, 1.0)) if np.isfinite(z2n) and z2m > 0 else float("nan")
    )
    z2c = float(np.sqrt(max(z2m**2 - z2n**2, 0.0))) if np.isfinite(z2n) else float("nan")
    ctc, cyv = jrc_raw_from_z2(z2c, dx) if np.isfinite(z2c) else (float("nan"), float("nan"))
    ctg = jrc_tatone_raw(z2c, dx) if np.isfinite(z2c) else float("nan")
    return dict(
        n_profiles=len(profs),
        n_windows=len(wins),
        Ra=float(np.mean(np.abs(h))),
        Rq=float(np.std(h)),
        Rt_mean=float(np.mean([w["Rt"] for w in wins])),
        Rt_max=float(np.max([w["Rt"] for w in wins])),
        Rsk=float(stats.skew(h)),
        Rku=float(stats.kurtosis(h, fisher=False)),
        ang_mean_abs=float(np.mean(np.abs(ang))),
        ang_std=float(np.std(ang)),
        ang_p95=float(np.percentile(np.abs(ang), 95)),
        ang_max=float(np.max(np.abs(ang))),
        Z2=float(z2.mean()),
        Z2_std=float(z2.std()),
        JRC_TC=float(jtc.mean()),
        JRC_TC_std=float(jtc.std()),
        JRC_YV=float(jyv.mean()),
        JRC_YV_std=float(jyv.std()),
        JRC_TC_raw=float(rtc.mean()),
        JRC_YV_raw=float(ryv.mean()),
        JRC_TG=float(jtg.mean()),
        JRC_TG_std=float(jtg.std()),
        JRC_TG_raw=float(rtg.mean()),
        JRC_TG_corr_raw=float(ctg),
        JRC_sat_frac=float(
            np.mean((rtc > JRC_MAX) | (ryv > JRC_MAX) | (np.nan_to_num(rtg, nan=0.0) > JRC_MAX))
        ),  # profiles beyond the 0-20 range
        dx_mm=float(dx),
        noise_sigma_mm=sigma,  # upper bound of the fine-scale noise of the analysed profiles
        Z2_noise=z2n,  # Z2 that this noise alone would give
        noise_share=share,  # upper bound of the share of Z2^2 that is noise
        Z2_corr=z2c,  # Z2 without the noise part (a lower bound)
        JRC_TC_corr_raw=float(ctc),
        JRC_YV_corr_raw=float(cyv),
        heights=h,
        angles=ang,
    )


def _grasselli(Z, dx, d):
    """Cell-based version of the Grasselli apparent-dip metric theta*max/(C+1) toward direction d=(du,dv)."""
    gy, gx = np.gradient(Z, dx)
    s = gx * d[0] + gy * d[1]
    s = s[np.isfinite(s)]
    if s.size < 500:
        return None
    th = np.degrees(np.arctan(s))
    posv = th[th > 0]
    if posv.size < 100:
        return None
    thmax = float(np.percentile(posv, 99.9))  # P99.9 instead of max: noise robust
    ths = np.linspace(0, 0.98 * thmax, 40)
    A = np.array([(th >= t).mean() for t in ths])
    f = lambda t, A0, C: A0 * np.clip((thmax - t) / thmax, 0, 1) ** C
    try:
        (A0, C), _ = curve_fit(f, ths, A, p0=[max(A[0], 0.1), 1.0], bounds=([0, 0.01], [1, 50]))
    except Exception:
        return None
    return dict(theta_max=thmax, C=float(C), A0=float(A0), metric=float(thmax / (C + 1.0)))


def _directional_z2(Z, dx, phi_deg):
    ph = np.radians(phi_deg)
    ny, nx = Z.shape
    rr, cc = np.mgrid[0:ny, 0:nx].astype(float)
    valid = np.isfinite(Z).astype(float)
    Z0 = np.nan_to_num(Z) * valid
    coords = [rr + np.sin(ph), cc + np.cos(ph)]
    zs = map_coordinates(Z0, coords, order=1, mode="constant", cval=0.0)
    vs = map_coordinates(valid, coords, order=1, mode="constant", cval=0.0)
    m = (valid > 0) & (vs > 0.999)
    if m.sum() < 500:
        return float("nan")
    return float(np.sqrt(np.mean(((zs[m] - Z[m]) / dx) ** 2)))


def surface_parameters(Z: np.ndarray, dx_mm: float) -> dict:
    """Areal roughness of the leveled height grid Z (mm, NaN outside the data).

    Sa: mean absolute height; Sq: RMS height (both about the mean plane); Rs: true surface area / nominal (projected)
    area from the two triangles of every grid cell whose four corners hold data; Sdr = (Rs - 1) in percent.
    """
    z = Z[np.isfinite(Z)]
    if z.size < 25:
        return {}
    zm = z - z.mean()
    z00, z10, z01, z11 = Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]
    ok = np.isfinite(z00) & np.isfinite(z10) & np.isfinite(z01) & np.isfinite(z11)
    if not ok.any():
        return {}
    d = float(dx_mm)
    # triangle 1: (0,0) (d,0) (d,d); triangle 2: (0,0) (d,d) (0,d)  -- vertices as (x, y, z) offsets from z00
    e1 = np.stack([np.full_like(z00, d), np.zeros_like(z00), z10 - z00], -1)
    e2 = np.stack([np.full_like(z00, d), np.full_like(z00, d), z11 - z00], -1)
    e3 = np.stack([np.zeros_like(z00), np.full_like(z00, d), z01 - z00], -1)
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1) + 0.5 * np.linalg.norm(
        np.cross(e2, e3), axis=-1
    )
    n = int(ok.sum())
    true_area = float(area[ok].sum())
    nominal = n * d * d
    rs = true_area / nominal
    return dict(
        Sa=float(np.mean(np.abs(zm))),
        Sq=float(np.sqrt(np.mean(zm**2))),
        Rs=float(rs),
        Sdr_pct=float(100.0 * (rs - 1.0)),
        area_mm2=float(nominal),
        n_cells=n,
    )


def _profile_table(profiles: List[Profile], p: AnalysisParams) -> List[dict]:
    return [
        dict(
            direction=pr.direction,
            index=pr.index,
            offset_mm=pr.offset_mm,
            length_mm=pr.length_mm,
            n_windows=len(pr.windows),
            Z2=pr.Z2,
            JRC_TC=pr.JRC_TC,
            JRC_YV=pr.JRC_YV,
            JRC_TC_raw=pr.JRC_TC_raw,
            JRC_YV_raw=pr.JRC_YV_raw,
            JRC_TG=pr.JRC_TG,
            JRC_TG_raw=pr.JRC_TG_raw,
            short=bool(pr.length_mm < 0.95 * p.profile_len_mm),
        )
        for pr in profiles
    ]


def _profile_warnings(summary: dict, sigma_z_mm: Optional[float]) -> List[str]:
    out: List[str] = []
    if summary["Shear"] is None or summary["Perp"] is None:
        out.append(
            "Surface too small / fragmented for the requested profile length: some profiles missing."
        )
    for name, sm in summary.items():
        if sm and sigma_z_mm and sm["Rq"] < 2 * sigma_z_mm:
            out.append(
                f"{name}: Rq ({sm['Rq']:.2f} mm) is below 2x the estimated depth noise "
                f"({sigma_z_mm:.2f} mm): roughness is not resolved; Z2/JRC are unreliable."
            )
        if sm and name == "Shear":
            dxs = sm["dx_mm"]
            if _key_within(_YU_VAYSSADE, dxs) is None:
                out.append(
                    f"Sampling interval {dxs:g} mm: the JRC correlations are tabulated for 0.25 / 0.5 / 1.0 mm "
                    f"(Tse & Cruden about 0.5 mm; Tatone & Grasselli 0.5 and 1.0 mm). Yu & Vayssade uses the "
                    f"nearest set, Tatone & Grasselli is not evaluated: treat JRC as indicative."
                )
            elif _key_within({0.5: 0}, dxs) is None:
                out.append(
                    f"Sampling interval {dxs:g} mm: the Tse & Cruden relation corresponds to about 0.5 mm; use "
                    "Yu & Vayssade or Tatone & Grasselli at this interval."
                )
        if sm and sm.get("noise_share", 0.0) >= NOISE_DOMINANT:
            out.append(
                f"{name}: fine-scale scatter (sigma <= {sm['noise_sigma_mm']:.2f} mm at {sm['dx_mm']:.2f} mm "
                f"sampling) makes up about {100 * sm['noise_share']:.0f}% of Z2^2 and cannot be told from "
                "measurement noise: Z2 and JRC are probably overestimated. Use a longer photo baseline and sharp "
                "photographs, or a coarser sampling interval."
            )
        if sm and sm.get("JRC_sat_frac", 0.0) >= 0.5:
            out.append(
                f"{name}: Z2 = {sm['Z2']:.2f} is beyond the range of the JRC correlations (JRC 0-20): JRC is "
                "shown as >20 and carries no information; use Z2, Rq and the angle statistics. If the surface is "
                "not that rough, check the depth noise (see the warning above and the baseline/depth ratio)."
            )
    return out


def analyze(
    Lcm: np.ndarray,
    params: Optional[AnalysisParams] = None,
    sigma_z_mm: Optional[float] = None,
    colors: Optional[np.ndarray] = None,
    L0cm: Optional[np.ndarray] = None,
    theta_deg: float = 0.0,
) -> Analysis:
    p = params or AnalysisParams()
    warnings: List[str] = []
    u, v, Z, rgb = grid_surface(np.asarray(Lcm) * 10.0, p.dx_mm, p.smooth_sigma_mm, colors)
    cover = float(np.isfinite(Z).mean())
    if cover < 0.30:
        raise ValueError(
            f"Only {cover * 100:.0f}% of the height grid contains data: the reconstruction is too sparse or noisy "
            "to analyse. Fix the photos / reconstruction first (see the warnings)."
        )
    dip = _make_profiles(Z, u, v, "Shear", p)
    strike = _make_profiles(Z, u, v, "Perp", p)
    summary = {"Shear": _summarize(dip, p.dx_mm), "Perp": _summarize(strike, p.dx_mm)}
    warnings = _profile_warnings(summary, sigma_z_mm)
    dirs = {"Shear (+u)": (1, 0), "Shear (-u)": (-1, 0), "Perp (+v)": (0, 1), "Perp (-v)": (0, -1)}
    gr = {k: _grasselli(Z, p.dx_mm, d) for k, d in dirs.items()}
    phi = np.arange(0, 180, 10.0)
    z2 = np.array([_directional_z2(Z, p.dx_mm, a) for a in phi])
    jrc = np.array([jrc_from_z2(z, p.dx_mm)[1] if np.isfinite(z) else np.nan for z in z2])
    ortho_base = base_u = base_v = None
    if (
        L0cm is not None and colors is not None
    ):  # fixed (unrotated) orthophoto for the shear-angle tuning
        try:
            base_u, base_v, _bz, ortho_base = grid_surface(
                np.asarray(L0cm) * 10.0, min(p.dx_mm, 0.25), 0.0, colors
            )  # finer than the analysis grid
        except ValueError:
            ortho_base = base_u = base_v = None
    return Analysis(
        p,
        u,
        v,
        Z,
        dip,
        strike,
        summary,
        gr,
        phi,
        z2,
        jrc,
        cover,
        warnings,
        ortho=rgb,
        surface=surface_parameters(Z, p.dx_mm),
        profile_table=_profile_table(dip + strike, p),
        ortho_base=ortho_base,
        base_u=base_u,
        base_v=base_v,
        theta_deg=float(theta_deg),
    )


# ----------------------------------------------------------------------------
# Statistics tables and histograms
# ----------------------------------------------------------------------------
STAT_ROWS = [
    ("Profiles", "n_profiles", 0),
    ("Windows", "n_windows", 0),
    ("Ra (mm)", "Ra", 3),
    ("Rq (mm)", "Rq", 3),
    ("Rt mean (mm)", "Rt_mean", 3),
    ("Rt max (mm)", "Rt_max", 3),
    ("Skewness", "Rsk", 2),
    ("Kurtosis", "Rku", 2),
    ("Mean |angle| (deg)", "ang_mean_abs", 2),
    ("Std of angle (deg)", "ang_std", 2),
    ("P95 |angle| (deg)", "ang_p95", 2),
    ("Max |angle| (deg)", "ang_max", 2),
    ("Z2 (mean over profiles)", "Z2", 4),
    ("Z2 std", "Z2_std", 4),
    ("JRC Tse & Cruden", "JRC_TC", 0),
    ("JRC T&C std", "JRC_TC_std", 1),
    ("JRC Yu & Vayssade", "JRC_YV", 0),
    ("JRC Y&V std", "JRC_YV_std", 1),
    ("JRC Tatone & Grasselli", "JRC_TG", 0),
    ("JRC T&G std", "JRC_TG_std", 1),
    ("Noise sigma, upper bound (mm)", "noise_sigma_mm", 3),
    ("Noise share of Z2^2, upper bound", "noise_share", 2),
    ("Z2 without noise (lower bound)", "Z2_corr", 4),
]

HIST_DEFAULTS = dict(h_mode="Auto", h_val=0.0, a_mode="Auto", a_val=0.0, y="Density")
HIST_KINDS = {"Height (mm)": ("heights", "h", 30), "Angle (deg)": ("angles", "a", 40)}


def stats_table(ana: Analysis):
    """Rows (label, dip_value, strike_value, decimals) of the statistics of both directions."""
    rows = []
    for label, key, dec in STAT_ROWS:
        vals = [ana.summary[d][key] if ana.summary.get(d) else None for d in ("Shear", "Perp")]
        rows.append((label, vals[0], vals[1], dec))
    return rows


def hist_edges(
    arrays, mode: str = "Auto", value: float = 0.0, default_bins: int = 30
) -> np.ndarray:
    """Common bin edges for several datasets. mode: 'Auto' | 'Width' (bin width) | 'Count' (number of bins)."""
    allv = np.concatenate([np.asarray(a, float) for a in arrays])
    lo, hi = float(np.min(allv)), float(np.max(allv))
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    if mode == "Width" and value > 0:
        e0, e1 = np.floor(lo / value) * value, np.ceil(hi / value) * value
        n = int(round((e1 - e0) / value))
        if 1 <= n <= 1000:
            return e0 + value * np.arange(n + 1)
    elif mode == "Count" and 2 <= value <= 500:
        return np.linspace(lo, hi, int(value) + 1)
    return np.linspace(lo, hi, default_bins + 1)


def histogram_tables(ana: Analysis, opts: Optional[dict] = None) -> dict:
    """{'Height (mm)' | 'Angle (deg)': {'edges', 'counts': {Shear, Perp}, 'n': {Shear, Perp}}} with the chosen bins."""
    o = {**HIST_DEFAULTS, **(opts or {})}
    out = {}
    for name, (key, pre, nb) in HIST_KINDS.items():
        data = {d: ana.summary[d][key] for d in ("Shear", "Perp") if ana.summary.get(d)}
        if not data:
            continue
        edges = hist_edges(list(data.values()), o[f"{pre}_mode"], float(o[f"{pre}_val"]), nb)
        out[name] = {
            "edges": edges,
            "counts": {d: np.histogram(v, bins=edges)[0] for d, v in data.items()},
            "n": {d: len(v) for d, v in data.items()},
        }
    return out


def hist_y(counts, n, widths, kind: str = "Density") -> np.ndarray:
    counts = np.asarray(counts, float)
    if kind == "Percent":
        return counts / max(n, 1) * 100.0
    if kind == "Count":
        return counts
    return counts / (max(n, 1) * np.asarray(widths, float))


def export_stats_csv(path: str, ana: Analysis, opts: Optional[dict] = None):
    """Statistics table + the two frequency tables (with the bins currently chosen)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["STATISTICS"])
        w.writerow(["Parameter", "Along shear", "Perpendicular   "])
        for label, a, b, dec in stats_table(ana):
            w.writerow(
                [label]
                + [
                    "" if v is None else (int(v) if dec == 0 else round(float(v), dec))
                    for v in (a, b)
                ]
            )
        for name, t in histogram_tables(ana, opts).items():
            e = t["edges"]
            w.writerow([])
            w.writerow([f"HISTOGRAM {name}: bin width {np.diff(e).mean():.4g}, {len(e) - 1} bins"])
            w.writerow(
                [
                    "Bin_from",
                    "Bin_to",
                    "Bin_center",
                    "Shear_count",
                    "Shear_percent",
                    "Perp_count",
                    "Perp_percent",
                ]
            )
            for i in range(len(e) - 1):
                row = [round(e[i], 5), round(e[i + 1], 5), round((e[i] + e[i + 1]) / 2, 5)]
                for d in ("Shear", "Perp"):
                    c = t["counts"].get(d)
                    row += (
                        ["", ""]
                        if c is None
                        else [int(c[i]), round(100.0 * c[i] / max(t["n"][d], 1), 3)]
                    )
                w.writerow(row)


# ----------------------------------------------------------------------------
# Reporting / export
# ----------------------------------------------------------------------------
def _camera_note(res: ReconResult) -> str:
    """Where the focal length came from (and how well it is known), for the report."""
    if not res.camera_source:
        return ""
    names = {
        "exif": "EXIF",
        "manual": "manual",
        "calibration": "checkerboard calibration",
        "default": "assumed",
    }
    s = f"  [{names.get(res.camera_source, res.camera_source)}"
    if res.f_unc_pct is not None:
        s += f", ±{res.f_unc_pct:.1f}%"
    if res.lens_corrected:
        s += ", lens distortion corrected"
    return s + "]"


def format_report(res: Optional[ReconResult], ori: Orientation, ana: Analysis) -> str:
    p = ana.params
    L: List[str] = ["=== FRACTURE SURFACE ROUGHNESS REPORT ==="]
    if res is not None:
        L += [
            "",
            "[Reconstruction quality]",
            f"  Focal (35mm equiv.)      : {res.f35_mm:.1f} mm ({res.f_px:.0f} px)"
            + _camera_note(res),
            f"  Matches / RANSAC inliers : {res.n_matches} / {res.n_inliers}",
            f"  Median epipolar error    : {res.median_epi_err_px:.2f} px",
            f"  Triangulation angle      : {res.triang_angle_deg:.1f} deg",
            f"  Dense matching           : {res.matching_used or '-'}",
            f"  Baseline / depth         : {res.baseline_cm:.1f} cm / {res.depth_cm:.1f} cm",
            f"  Est. depth noise (1 px-level) : {res.sigma_z_mm:.2f} mm",
            f"  Points used (fracture)   : {len(ori.P)}",
        ]
        for w in res.warnings:
            L.append(f"  WARNING: {w}")
    L += ["", "[Orientation]"]
    if ori.referenced:
        L += [
            f"  True dip                 : {ori.dip_deg:.1f} deg (relative to the horizontal reference)",
            f"  Dip direction            : {ori.dip_dir_deg:.1f} deg clockwise from ruler axis",
            f"  Ruler tilt vs reference  : {ori.ruler_tilt_deg:.1f} deg (should be ~0)",
        ]
    else:
        L += [
            f"  Tilt vs camera axis      : {ori.dip_deg:.1f} deg  (NOT a geological dip: no horizontal reference)",
            f"  Direction (from image right, clockwise): {ori.dip_dir_deg:.1f} deg",
        ]
    ref_txt = "the ruler axis" if ori.referenced else "image right"
    default_txt = (
        f"long axis of the fracture outline ({ori.shear_base_deg:+.1f} deg from down-dip)"
        if ori.aspect >= 1.15
        else "down-dip direction (outline nearly round)"
    )
    L += [
        f"  Profile (shear) direction: {default_txt}, manual offset {ori.shear_offset_deg:+.1f} deg",
        f"  Shear-axis azimuth       : {ori.shear_azimuth_deg:.1f} deg (mod 180) clockwise from {ref_txt}",
        f"  Outline axis ratio       : {ori.aspect:.2f}"
        + (
            "   WARNING: nearly round outline, the long axis is undefined; "
            "set the shear direction manually"
            if ori.aspect < 1.15
            else ""
        ),
    ]
    L += [
        f"  Plane-fit RMS            : {ori.plane_rms_mm:.2f} mm",
        "",
        "[Analysis settings]",
        f"  Sampling interval        : {p.dx_mm} mm | window {p.profile_len_mm:.0f} mm | "
        f"smoothing {p.smooth_sigma_mm} mm | sections/direction {p.n_sections}",
        f"  Surface coverage of grid : {ana.coverage * 100:.0f} %",
    ]
    for name in ("Shear", "Perp"):
        s = ana.summary[name]
        L += [
            "",
            (
                "[PROFILES ALONG THE SHEAR DIRECTION]"
                if name == "Shear"
                else "[PROFILES PERPENDICULAR TO SHEAR]"
            ),
        ]
        if s is None:
            L.append("  (no valid profiles)")
            continue
        L += [
            f"  Profiles / windows       : {s['n_profiles']} / {s['n_windows']}",
            f"  Ra | Rq (mm)             : {s['Ra']:.3f} | {s['Rq']:.3f}",
            f"  Rt mean | max (mm)       : {s['Rt_mean']:.3f} | {s['Rt_max']:.3f}",
            f"  Skewness | Kurtosis      : {s['Rsk']:.2f} | {s['Rku']:.2f}",
            f"  |i| mean | P95 | max     : {s['ang_mean_abs']:.2f} | {s['ang_p95']:.2f} | {s['ang_max']:.2f} deg",
            f"  Z2                       : {s['Z2']:.4f} +/- {s['Z2_std']:.4f}",
            f"  JRC (Tse & Cruden)       : {fmt_jrc(s['JRC_TC'], s['JRC_TC_raw'], s['JRC_TC_std'])}",
            f"  JRC (Yu & Vayssade)      : {fmt_jrc(s['JRC_YV'], s['JRC_YV_raw'], s['JRC_YV_std'])}",
            f"  JRC (Tatone & Grasselli) : {fmt_jrc(s['JRC_TG'], s['JRC_TG_raw'], s['JRC_TG_std'])}",
        ]
    sf = ana.surface
    if sf:
        L += [
            "",
            "[SURFACE (AREAL) PARAMETERS]  (leveled height grid at the sampling interval; noise raises Sq and Rs)",
            f"  Sa | Sq (mm)             : {sf['Sa']:.3f} | {sf['Sq']:.3f}",
            f"  Rs (true / nominal area) : {sf['Rs']:.4f}   (Sdr = {sf['Sdr_pct']:.2f} %)",
            f"  Area analysed            : {sf['area_mm2'] / 100:.1f} cm2 ({sf['n_cells']} cells)",
        ]
    L += [
        "",
        "[NOISE CHECK]  (fine-scale scatter that cannot be told from measurement noise; upper bound)",
    ]
    for name, lab in (("Shear", "Along shear   "), ("Perp", "Perpendicular ")):
        sm = ana.summary[name]
        if sm and np.isfinite(sm["noise_share"]):
            L.append(
                f"  {lab}: sigma <= {sm['noise_sigma_mm']:.2f} mm | share of Z2^2 <= {100 * sm['noise_share']:.0f}% "
                f"({noise_class(sm['noise_share'])}) | Z2 without it >= {sm['Z2_corr']:.3f}"
            )
            L.append(
                f"                  JRC range without/with it: T&C {_jrc_bracket(sm['JRC_TC_corr_raw'], sm['JRC_TC_raw'])}"
                f" | Y&V {_jrc_bracket(sm['JRC_YV_corr_raw'], sm['JRC_YV_raw'])}"
                + (
                    f" | T&G {_jrc_bracket(sm['JRC_TG_corr_raw'], sm['JRC_TG_raw'])}"
                    if np.isfinite(sm["JRC_TG_raw"])
                    else ""
                )
            )
    L += [
        "",
        f"[JRC per profile]  (* = profile shorter than the {p.profile_len_mm:.0f} mm window: less reliable)",
        "  Dir     #  offset(mm)  length(mm)    Z2    JRC(T&C)  JRC(Y&V)  JRC(T&G)",
    ]
    for r in ana.profile_table:
        L.append(
            f"  {r['direction']:<7}{r['index']:>2}  {r['offset_mm']:>9.1f}  {r['length_mm']:>9.1f}{'*' if r['short'] else ' '}"
            f"  {r['Z2']:.3f}   {_jrc_cell(r['JRC_TC'], r['JRC_TC_raw']):>7}   {_jrc_cell(r['JRC_YV'], r['JRC_YV_raw']):>7}   {_jrc_cell(r['JRC_TG'], r['JRC_TG_raw']):>7}"
        )
    L += ["", "[JRC SUMMARY: mean over profiles]"]
    for name, lab in (("Shear", "Along shear     "), ("Perp", "Perpendicular   ")):
        sm = ana.summary[name]
        if sm:
            L.append(
                f"  {lab}: T&C {fmt_jrc(sm['JRC_TC'], sm['JRC_TC_raw'], sm['JRC_TC_std'])} | "
                f"Y&V {fmt_jrc(sm['JRC_YV'], sm['JRC_YV_raw'], sm['JRC_YV_std'])}"
                f"  (n = {sm['n_profiles']} profiles)"
            )
    L += ["", "[3D apparent-dip metric theta*max/(C+1), deg (cell-based, indicative)]"]
    for k, g in ana.grasselli.items():
        L.append(
            f"  {k:<12}: "
            + (
                "n/a"
                if g is None
                else f"{g['metric']:.2f}  (theta*max P99.9 = {g['theta_max']:.1f}, C = {g['C']:.2f})"
            )
        )
    L += ["", "[Anisotropy: Z2 by direction (0 deg = dip direction)]"]
    L.append("  " + "  ".join(f"{a:.0f}:{z:.3f}" for a, z in zip(ana.rose_phi, ana.rose_z2)))
    if ana.warnings:
        L += ["", "[Warnings]"] + [f"  - {w}" for w in ana.warnings]
    return "\n".join(L) + "\n"


def export_csv(path: str, ori: Orientation, ana: Analysis):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SUMMARY"])
        w.writerow(
            [
                "Direction",
                "Ra_mm",
                "Rq_mm",
                "Rt_mean_mm",
                "Rt_max_mm",
                "Rsk",
                "Rku",
                "MeanAbsAngle_deg",
                "P95Angle_deg",
                "MaxAngle_deg",
                "Z2",
                "JRC_TseCruden",
                "JRC_YuVayssade",
            ]
        )
        for k in ("Shear", "Perp"):
            s = ana.summary[k]
            if s:
                w.writerow(
                    [k]
                    + [
                        round(s[x], 4)
                        for x in (
                            "Ra",
                            "Rq",
                            "Rt_mean",
                            "Rt_max",
                            "Rsk",
                            "Rku",
                            "ang_mean_abs",
                            "ang_p95",
                            "ang_max",
                            "Z2",
                            "JRC_TC",
                            "JRC_YV",
                        )
                    ]
                )
        w.writerow([])
        w.writerow(
            [
                "ORIENTATION",
                "referenced",
                ori.referenced,
                "dip_deg",
                round(ori.dip_deg, 2),
                "dip_dir_deg",
                round(ori.dip_dir_deg, 2),
                "shear_axis_azimuth_deg",
                round(ori.shear_azimuth_deg, 2),
                "shear_offset_deg",
                round(ori.shear_offset_deg, 2),
                "outline_axis_ratio",
                round(ori.aspect, 2),
            ]
        )
        w.writerow([])
        w.writerow(["JRC PER PROFILE"])
        w.writerow(
            [
                "Direction",
                "Section",
                "Offset_mm",
                "Length_mm",
                "Windows",
                "Z2",
                "JRC_TseCruden",
                "JRC_YuVayssade",
                "ShorterThanWindow",
                "JRC_TseCruden_unclipped",
                "JRC_YuVayssade_unclipped",
                "JRC_TataneGrasselli",
                "JRC_TataneGrasselli_unclipped",
            ]
        )
        for r in ana.profile_table:
            w.writerow(
                [
                    r["direction"],
                    r["index"],
                    round(r["offset_mm"], 2),
                    round(r["length_mm"], 2),
                    r["n_windows"],
                    round(r["Z2"], 4),
                    round(r["JRC_TC"], 2),
                    round(r["JRC_YV"], 2),
                    r["short"],
                    round(r["JRC_TC_raw"], 2),
                    round(r["JRC_YV_raw"], 2),
                    round(r["JRC_TG"], 2),
                    round(r["JRC_TG_raw"], 2),
                ]
            )
        w.writerow([])
        w.writerow(["WINDOW METRICS"])
        w.writerow(
            [
                "Direction",
                "Section",
                "Offset_mm",
                "x0_mm",
                "x1_mm",
                "Ra",
                "Rq",
                "Rt",
                "Z2",
                "JRC_TC",
                "JRC_YV",
            ]
        )
        for pr in ana.shear_profiles + ana.perp_profiles:
            for wd in pr.windows:
                w.writerow(
                    [
                        pr.direction,
                        pr.index,
                        round(pr.offset_mm, 3),
                        round(wd["x0"], 3),
                        round(wd["x1"], 3),
                    ]
                    + [round(wd[k], 4) for k in ("Ra", "Rq", "Rt", "Z2", "JRC_TC", "JRC_YV")]
                )
        w.writerow([])
        w.writerow(["PROFILE POINTS (detrended heights)"])
        w.writerow(["Direction", "Section", "Offset_mm", "Distance_mm", "Height_mm"])
        for pr in ana.shear_profiles + ana.perp_profiles:
            for xx, zz in zip(pr.x, pr.z):
                w.writerow(
                    [
                        pr.direction,
                        pr.index,
                        round(pr.offset_mm, 3),
                        round(float(xx), 3),
                        round(float(zz), 4),
                    ]
                )


# ----------------------------------------------------------------------------
# Point-cloud input (so the roughness module works with any photogrammetry output)
# ----------------------------------------------------------------------------
def load_point_cloud(path: str, unit: str = "cm") -> np.ndarray:
    """ASCII .xyz/.txt/.csv or ASCII .ply -> (N,3) array in cm."""
    f = {"mm": 0.1, "cm": 1.0, "m": 100.0}[unit]
    if path.lower().endswith(".ply"):
        with open(path, "rb") as fh:
            head = []
            while True:
                line = fh.readline().decode("ascii", "ignore").strip()
                head.append(line)
                if line == "end_header" or not line:
                    break
            if "format ascii 1.0" not in head:
                raise ValueError(
                    "Binary PLY not supported: export ASCII PLY or XYZ (e.g. with CloudCompare)."
                )
            nv = int([h for h in head if h.startswith("element vertex")][0].split()[2])
            arr = np.loadtxt(fh, max_rows=nv, usecols=(0, 1, 2))
    else:
        with open(path, "r", errors="ignore") as fh:
            first = fh.readline()
        arr = np.loadtxt(
            path, delimiter="," if "," in first else None, usecols=(0, 1, 2), comments="#"
        )
    return np.asarray(arr, float) * f
