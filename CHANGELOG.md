# Changelog

## 0.1.0 (unreleased)
* Relative pose of the two photographs refined on all matches (robust Sampson error, inliers re-selected from the model) so that it
  no longer depends on the RANSAC sample or the platform: on the granite example the dip had differed by 9 degrees between
  Linux and Windows. On the synthetic scene Rq is now within 3 % of the truth; Z2 carries the depth noise (see the noise check).
  Test tolerances for the examples follow this.
* `.gitattributes` (LF line endings, CRLF for the Windows launcher); `black` pinned to the major version used.
* `examples/granite_gr3`: a real example (granite core after a UCS test, phone photographs, session, expected results); README
  figures regenerated from it. The two-image format check compares the displayed aspect ratio, not the raw stored size.
* README figures show a real granite specimen (screenshots and report pages) instead of synthetic renderings.
* Licence: Apache-2.0 (`LICENSE`, `NOTICE`, SPDX headers), `TRADEMARK.md` on the project name, `CONTRIBUTING.md` and
  GitHub issue templates.
* README: photo protocol (move the camera, do not just rotate it), shear-direction caveat, references, install steps, the
  synthetic-versus-real validation statement, screenshots; `examples/synthetic_pair` (images, session, expected numbers)
  and `tools/make_readme_figures.py`; a session file is found again when its images were moved next to it.
* Tatone & Grasselli (2010) Z2-JRC relations at 0.5 and 1.0 mm sampling; JRC reported as an integer +/- SD; warnings when the
  sampling interval is not one the correlations were derived for; areal parameters Sa, Sq, Rs (Sdr) in the report and
  master table; the three correlations in the JRC chart, profile table and CSV.
* Noise check: upper bound of the fine-scale noise of the profiles, its share of Z2^2, a noise-free lower bound of Z2
  and the JRC range with/without it (report, statistics table, warning when it dominates, master-table columns; master
  tables from earlier versions are extended automatically).
* JRC beyond the range of the Z2 correlations (above 20) is shown as `>20 (unclipped N)` with a warning instead of a
  clipped `20.0 +/- 0.0`; the unclipped values are in the profile CSV and the hatched bars of the JRC chart.
* README: statement on the use of generative AI in the development.
* PDF report: A4 margins on every page, titles no longer overlap the plots, long lines wrapped, no heading alone at
  the bottom of a page; the 3D page is a point cloud coloured by relief height (smaller file).
* The project is called **Fractometry** (package `fractometry`; commands `fractometry`, `fractometry-cli`,
  `fractometry-calibrate`). Settings and camera calibrations saved under the pre-release name are copied on first start.
* Camera model (`camera.py`): focal source Auto / EXIF only / Manual / Calibration file, consistency checks between
  the two images, checkerboard calibration (focal length, principal point, lens distortion, reprojection error) in the
  window and as `fractometry-calibrate`, saved calibrations found automatically per camera and image size, lens
  distortion removed from images, ROI masks and ruler marks before reconstruction, focal source and uncertainty in the
  report.
* Interface: arrows on the spin boxes and drop-downs, wider parameter panel, 3D tab opens with height colours and a
  colour bar in mm (one perceptually uniform colour map for surface and point cloud; settings saved by v0.1 no longer
  override this default), About dialog, window icon, author and contact in the PDF footer and metadata.
* Package layout (`src/fractometry`), command line, pytest suite and GitHub Actions workflow.
* Two-photo reconstruction with ruler scale (plane intersection, triangulation fallback), horizontal reference
  plane (RANSAC), horizontal and vertical camera motion, automatic selection of the dense-matching setting.
* Profiles along the shear direction (default: long axis of the outline, adjustable) and perpendicular to it;
  Ra, Rq, Rt, Z2, JRC (Tse & Cruden, Yu & Vayssade) per profile and per direction, statistics tables and histograms,
  anisotropy, orthophoto, PDF / CSV exports, master specimen table, sessions.
* Qt (PySide6) interface; completion callbacks run in the GUI thread.
