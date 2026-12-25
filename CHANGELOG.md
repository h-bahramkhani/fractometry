# Changelog

All notable changes to Fractometry will be documented in this file.

## [0.1.3] - 2026-12-25

### Added
- Two-photo reconstruction with ruler scale (plane intersection, triangulation fallback), horizontal reference plane (RANSAC), horizontal and vertical camera motion, and automatic selection of the dense-matching setting.
- Profiles along the shear direction (default: long axis of the outline, adjustable) and perpendicular to it; Ra, Rq, Rt, Z2, JRC (Tse & Cruden, Yu & Vayssade) per profile and per direction.
- Statistics tables and histograms, anisotropy, orthophoto, PDF/CSV exports, master specimen table, and sessions.
- Camera model (`camera.py`): focal source Auto/EXIF only/Manual/Calibration file, consistency checks between the two images, checkerboard calibration (focal length, principal point, lens distortion, reprojection error) in the window and as `fractometry-calibrate`.
- Saved calibrations found automatically per camera and image size; lens distortion removed from images, ROI masks and ruler marks before reconstruction; focal source and uncertainty in the report.
- Tatone & Grasselli (2010) Z2-JRC relations at 0.5 and 1.0 mm sampling; JRC reported as an integer +/- SD.
- Noise check: upper bound of the fine-scale noise of the profiles, its share of Z2^2, a noise-free lower bound of Z2 and the JRC range with/without it.
- `examples/granite_gr3`: a real example (granite core after a UCS test, phone photographs, session, expected results).
- `examples/synthetic_pair` (images, session, expected numbers) and `tools/make_readme_figures.py`.
- Package layout (`src/fractometry`), command line, pytest suite, and GitHub Actions workflow.
- Qt (PySide6) interface; completion callbacks run in the GUI thread.
- Licence: Apache-2.0 (`LICENSE`, `NOTICE`, SPDX headers), `TRADEMARK.md` on the project name, `CONTRIBUTING.md` and GitHub issue templates.
- `.gitattributes` (LF line endings, CRLF for the Windows launcher); black pinned to the major version used.

### Changed
- Relative pose of the two photographs refined on all matches (robust Sampson error, inliers re-selected from the model) so that it no longer depends on the RANSAC sample or the platform (on the granite example the dip had differed by 9 degrees between Linux and Windows).
- On the synthetic scene Rq is now within 3% of the truth; Z2 carries the depth noise.
- JRC beyond the range of the Z2 correlations (above 20) is shown as >20 (unclipped N) with a warning instead of a clipped 20.0 +/- 0.0.
- Project renamed to **Fractometry** (package `fractometry`; commands `fractometry`, `fractometry-cli`, `fractometry-calibrate`). Settings and camera calibrations saved under the pre-release name are copied on first start.
- Interface: arrows on the spin boxes and drop-downs, wider parameter panel, 3D tab opens with height colours and a colour bar in mm, About dialog, window icon, author and contact in the PDF footer and metadata.
- README figures regenerated from the real granite specimen; photo protocol, shear-direction caveat, references, install steps, validation statement, and screenshots added.
- README: statement on the use of generative AI in the development.
- PDF report: A4 margins on every page, titles no longer overlap the plots, long lines wrapped, no heading alone at the bottom of a page; the 3D page is a point cloud coloured by relief height (smaller file).

### Fixed
- The two-image format check compares the displayed aspect ratio, not the raw stored size.
- A session file is found again when its images were moved next to it.
- Master tables from earlier versions are extended automatically.
- Use absolute raw GitHub URLs for README images so they render on PyPI.
- Corrected the Zenodo DOI link in README.md (appended missing digit `0`).
- Bumped package version to 0.1.3 for PyPI release.
