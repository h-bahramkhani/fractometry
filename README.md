[![DOI](https://zenodo.org/badge/github/1508615606.svg)](https://doi.org/10.5281/zenodo.25621710)

# Fractometry

*Photogrammetric 3D reconstruction and directional roughness analysis of rock fracture surfaces from two photographs.*

Metric 3D reconstruction of a rock fracture surface from **two photographs**, and quantitative roughness analysis
along the **shear direction** and perpendicular to it: profiles, Ra / Rq / Rt, Z2, JRC (per profile and per direction),
apparent-angle statistics, anisotropy, true-colour orthophoto and PDF / CSV reports.

> **Status: early research software (v0.1).** The numerical engine is validated on synthetic photo pairs and on
> analytic surfaces (see *Validation*). Validation against laser / structured-light scans of real specimens is still
> pending, so quote JRC values from real photographs with care.

![Main window: the two photographs of a granite core with the fracture region, the horizontal reference and the ruler marked](https://raw.githubusercontent.com/h-bahramkhani/fractometry/main/docs/images/gr3_gui_images.png)
![The 3D tab: the reconstructed fracture surface as a point cloud coloured by relief height](https://raw.githubusercontent.com/h-bahramkhani/fractometry/main/docs/images/gr3_gui_surface.png)

![True-colour orthophoto with the shear direction and the profile lines](https://raw.githubusercontent.com/h-bahramkhani/fractometry/main/docs/images/gr3_report_orthophoto.png)
![Height map and the anisotropy of Z2 by direction](https://raw.githubusercontent.com/h-bahramkhani/fractometry/main/docs/images/gr3_report_heightmap.png)

*Example: the fracture surface of a granite core after a uniaxial compression test (specimen Gr-3, laboratory specimen
from the author's thesis tests), photographed with a phone camera; the data are in `examples/granite_gr3/`. The figures
illustrate the workflow and the outputs; they are not a validated measurement (see *Validation*). A small synthetic data
set for a first try is in `examples/synthetic_pair/`.*

## Install

**Requirements.** Python 3.10 or newer. Tested so far: the automated tests on Linux with Python 3.12, and the
application on Windows 10 with Python 3.14; the GitHub Actions workflow (Python 3.10 and 3.12 on Linux and Windows) is
written but has not run yet. The reconstruction of a 2400 px photograph pair took about 12 s and about 1.1 GB of memory
on a single CPU core under Linux; a GPU is not needed. A packaged executable (no Python needed) is not available yet.

**Windows, step by step.**

1. Install Python from python.org (tick "Add python.exe to PATH") and unzip the project.
2. Open a terminal (PowerShell or Command Prompt) inside the project folder, the one that contains `pyproject.toml`.
3. Install once: `py -m pip install -e ".[gui]"`
4. Start the application: `py -m fractometry` (or double-click `run_windows.bat`).
5. Optional first try: *File > Open session* and choose `examples/granite_gr3/session.json` (real photographs) or
   `examples/synthetic_pair/session.json`, then *Reconstruct* and *Analyse*; the expected numbers are in the README of
   each example folder.

```bash
pip install -e ".[gui]"        # GUI needs PySide6; the engine and the command line need only numpy/scipy/opencv/matplotlib
python -m fractometry     # or: fractometry   (Windows: py -m fractometry or run_windows.bat)
```

Command line, for a point cloud you already have (ASCII `.xyz`, `.csv`, ASCII `.ply`):

```bash
fractometry-cli cloud.xyz --unit mm --dx 0.5 --sections 5 --csv result.csv
```

## Photo protocol

* Same camera, same zoom, no cropping, keep the EXIF (the focal length is read from it; photographs sent through
  messaging apps usually lose it). Do not use digital zoom or a different lens/mode for the second photograph.
* Lay a ruler on a **horizontal** surface next to the specimen and keep a clear, textured patch of that surface in view.
* Take the two photographs from two different positions: **move the camera sideways (or up/down) by about 10 to 20 % of
  the shooting distance** (a triangulation angle of roughly 6 to 11 degrees) and point both at the fracture surface.
  Turning the camera on the spot does not create the parallax that the 3D reconstruction needs. The report shows the
  triangulation angle and the baseline/depth ratio; below about 3 to 4 degrees the depth is noisy. Keep the specimen
  fixed, and avoid blur, glare and moving shadows.

## Camera and focal length

The reconstruction needs the focal length of the camera; a wrong value tilts the surface and biases the roughness
(on one synthetic test scene, with a triangulation angle of 5.9 degrees, Rq of about 0.6 mm and 0.5 mm sampling, a 5 %
error in the focal length shifted the dip by about 1.5 degrees and lowered Z2 by about 9 % for either sign of the
error (a 10 % error: up to 18 %), roughly 2 JRC units; the dependence was not monotonic, so read this as an order of
magnitude). The application offers four sources (*Focal source*):

| Source | What it uses | Accuracy |
|---|---|---|
| Auto | a saved checkerboard calibration of this camera (make/model and image size from EXIF), otherwise EXIF | see below |
| EXIF only | 35 mm-equivalent focal length in the photograph | rounded to an integer by the camera (about 2 % at 28 mm); no lens distortion, no focus breathing |
| Manual | a value you type (typing a value switches to Manual) | as good as the value |
| Calibration file | a camera file (JSON) from a checkerboard calibration | best: focal length, principal point and lens distortion with a measured reprojection error |

Both images are compared: different cameras, different EXIF focal lengths or sizes produce a warning. For 16:9-like
photographs the EXIF 35 mm equivalent may refer to the full 4:3 frame, so the application warns about it.

**Checkerboard calibration** (`Calibrate...` in the window, or `fractometry-calibrate photos/*.jpg --pattern 9x6 --square 25`):
print a checkerboard on a rigid, flat support, take 15 to 25 photographs with the lens settings used for the
specimens (same zoom, same focus distance, no digital zoom, same orientation), tilting the board in different
directions and filling much of the frame, and give the number of INNER corners and the printed square size. The
result (reprojection RMS, focal-length uncertainty) is shown; the camera model is stored so that *Auto* finds it for
later photographs of the same camera and image size, and can be saved as a file. The focal length depends on the focus
distance of phone cameras, so calibrate at the distance you shoot specimens.

The focal length cannot be estimated from the epipolar geometry of a single photograph pair: on synthetic pairs the
epipolar error is practically independent of the assumed focal length, so the application does not offer such a "check".

## Workflow

1. Load the two photos. 2. Draw the fracture ROI and a horizontal reference ROI (the flat surface the ruler lies on)
on image 1, and mark two ruler ticks (and optionally the same ticks on image 2 as a cross-check).
3. Reconstruct. 4. Analyse. Press **F1** in the application for all shortcuts.

**Profile (shear) direction.** Profiles are cut along the shear direction and perpendicular to it. The default shear
direction is the long axis of the fracture outline, measured inside the fracture plane (for a planar fracture across a
cylinder this is the direction of sliding). If the outline is nearly round the down-dip direction is used and the
report says so. A signed offset (degrees, counter-clockwise positive) fine-tunes it on the orthophoto tab and
recomputes everything. The dip relative to the table is reported for information only.

This default is a **geometric estimate, not a measurement of the actual slip direction** (it depends on how the ROI was
drawn). If you know the direction (striations, test geometry, a marked specimen), set it with the offset; the
*Z2 by direction* plot on the *Height map / anisotropy* tab shows how strongly the result depends on that choice.

## Dense matching and accuracy

The default `auto` setting uses the most accurate stereo matching (`strict`) and falls back to smoother settings only if
too little of the surface can be matched; the report then warns that roughness is biased low.

## Validation (synthetic, reproducible with `pytest`)

| Quantity | Result |
|---|---|
| Dip / dip direction of a plane with known orientation | error below 0.5 deg |
| Metric scale from the ruler (10 x 10 cm ROI) | within 2 % |
| Z2 of the reconstructed relief, `strict` matching | -2 % to +3 % vs the exact relief |
| Z2, `normal` matching | -17 % to -6 % (smoothing bias) |
| Z2, `permissive` matching | -27 % to -9 % (smoothing bias) |
| Z2, Rq, Ra of a sinusoidal surface | within 3 % of the analytic values |

The synthetic relief has an Rq of 0.7 mm with a correlation length of a few millimetres; real fracture spectra differ.
The photograph pairs, the surfaces and the analysis code of these tests were all produced in the same AI-assisted
workflow, so they can share mistakes: they test the implementation, not the accuracy on real specimens.

**Real specimens: not validated yet.** Comparison with reference measurements (laser or structured-light scans, or
printed surfaces of known geometry) has not been done. Informal comparison with visually estimated JRC is not evidence
of accuracy: the visual estimate is itself uncertain by several JRC units, and JRC saturates at 20 (see below), which makes
any rough surface "agree". Quote JRC from photographs as an estimate that depends on the reconstruction quality.

The Z2 to JRC correlations are those of Tse and Cruden (1979), Yu and Vayssade (1991) and Tatone and Grasselli (2010)
(see *References*); they depend on the sampling interval and on the profile length (100 mm), so choose the interval
accordingly. JRC is reported as an integer with the standard deviation of the profiles.

## Limitations

* Two views only: depth noise grows with distance squared and shrinks with the camera shift; the report estimates it
  and warns when the roughness is not resolved.
* Lens distortion is only corrected when a checkerboard calibration is used; EXIF and manual focal lengths assume a
  distortion-free pinhole camera (phone cameras usually correct distortion internally; use the main lens without digital zoom).
* Fractal parameters and further 3D roughness parameters are planned, not yet included.

## Development

```bash
pip install -e ".[gui,dev]"
pytest              # unit tests (seconds) + synthetic end-to-end tests (about 2 minutes)
pytest -m "not slow"
```

The tests render synthetic photo pairs with known geometry (`tests/synthetic_scene.py`) and drive the real Qt window
offscreen. Style: `black -l 100`, `pyflakes`.

## Licence and citation

Licensed under the **Apache License 2.0** (`LICENSE`); copyright 2026 Habib Ollah Bahramkhani. You may use, modify and
redistribute the software, including commercially, as long as you keep the licence and the `NOTICE` file. Contributions
are accepted under the same licence. The project name is not part of the licence, see `TRADEMARK.md`.
See `CITATION.cff` for how to cite (a release with a DOI is planned). Bug reports and improvements are welcome:
see `CONTRIBUTING.md`.

## Reading the roughness numbers

* **JRC above 20.** The Z2 correlations (Tse & Cruden; Yu & Vayssade; Tatone & Grasselli) were fitted on JRC 0-20
  profiles. When Z2 is larger, JRC is reported as `>20 (unclipped N)` and carries no information; use Z2, Rq and the
  angle statistics. In the granite example below eight of the ten profiles are beyond the scale (hatched bars).

  ![JRC per profile of the granite example: most profiles exceed the JRC scale](docs/images/gr3_report_jrc.png)

* **Noise check.** Photogrammetric depth noise adds fine-scale scatter that raises Z2 (and therefore JRC), more strongly
  the finer the sampling interval. The report estimates an *upper bound* of this scatter from the second differences of
  the analysed profiles, the share of Z2^2 it can explain, a noise-free lower bound of Z2, and the JRC range between the
  two. Genuine roughness at the sampling scale cannot be told from noise, so a high share means "possibly noise", and a
  low share means the noise cannot be the main cause. On synthetic surfaces with known added noise the corrected Z2
  recovered the clean value within about 10 % (see `tests/test_engine_units.py`); this has not yet been checked against
  real reference measurements.
* **JRC correlations and the sampling interval.** JRC is estimated from Z2 with three published relations:
  Tse & Cruden (1979; derived at an effective sampling interval of about 0.5 mm), Yu & Vayssade (1991; 0.25, 0.5 and
  1.0 mm) and Tatone & Grasselli (2010; 0.5 and 1.0 mm). Use one of these intervals (0.5 mm is the default): at other
  intervals Tatone & Grasselli is reported as `n/a`, Yu & Vayssade falls back to the nearest set, and a warning says so.
  JRC is reported as an integer with the standard deviation of the profiles (never below 1, the resolution of the
  0-20 scale); the exported CSV tables keep the unrounded numbers.
* **Areal parameters.** From the leveled height grid at the sampling interval: Sa (mean absolute height), Sq (RMS height),
  Rs (true surface area / nominal projected area, from two triangles per grid cell; Sdr = (Rs - 1) in percent). Like Z2,
  Sq and Rs grow with measurement noise and with finer sampling, so compare them only at the same sampling interval.
* **Camera pose and a short baseline.** The relative pose of the two photographs is estimated with RANSAC and then
  refined on all matches (robust Sampson error, inliers re-selected from the fitted model), so it no longer depends on the
  RANSAC sample or the platform. With a small baseline (a few degrees) the orientation of the surface stays uncertain:
  in the granite example the dip moved by about 1.5 degrees (11 to 14 degrees) when the RANSAC threshold was varied from
  0.6 to 3 px, whereas without the refinement it moved by tens of degrees (14 to 45 degrees) and differed between
  Linux and Windows. Moving the camera by 10 to 20 % of the distance removes most of this uncertainty.
* **Reducing the noise.** The depth noise falls roughly in proportion to the baseline: move the camera about 10-20 % of
  the shooting distance between the two photographs (the report shows triangulation angle and baseline/depth), keep the
  specimen fixed and the photographs sharp, or use a coarser sampling interval (the JRC correlations exist for 0.25, 0.5
  and 1 mm).

## References

* Barton, N., Choubey, V. (1977). The shear strength of rock joints in theory and practice. *Rock Mechanics* 10, 1-54.
  doi:10.1007/BF01261801
* Tatone, B.S.A., Grasselli, G. (2010). A new 2D discontinuity roughness parameter and its correlation with JRC.
  *International Journal of Rock Mechanics and Mining Sciences* 47(8), 1391-1400. doi:10.1016/j.ijrmms.2010.06.006
* Tse, R., Cruden, D.M. (1979). Estimating joint roughness coefficients. *International Journal of Rock Mechanics and
  Mining Sciences & Geomechanics Abstracts* 16(5), 303-307. doi:10.1016/0148-9062(79)90241-9
* Yu, X., Vayssade, B. (1991). Joint profiles and their roughness parameters. *International Journal of Rock Mechanics
  and Mining Sciences & Geomechanics Abstracts* 28, 333-336.

## AI assistance

This software was developed with substantial assistance from a generative AI model (Claude, by Anthropic). The AI
wrote and refactored most of the code, the tests and the documentation, working from requirements and decisions given
by the author. The author defined the scope and the methods (taken from the cited literature), decides on the design,
runs and checks the software, and is responsible for the code and its results.

AI assistance does not replace independent scientific validation. Because the code, the synthetic test data and the
tests were all produced in the same workflow, errors may be shared between them; validation against independent
reference measurements is planned and is the main open item.

Correctness is not assumed from the way the code was written: it is checked by the automated tests (synthetic
photograph pairs with known geometry, analytic surfaces) and, as it becomes available, by validation against reference
measurements (see *Validation*). Bug reports and independent checks are very welcome.

## Author

Habib Ollah Bahramkhani, [h.bahramkhani@gmail.com](mailto:h.bahramkhani@gmail.com),
[LinkedIn](https://www.linkedin.com/in/h-bahramkhani)
