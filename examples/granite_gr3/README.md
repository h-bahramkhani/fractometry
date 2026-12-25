# Granite core Gr-3 (real photographs)

Two phone photographs of the fracture surface of a granite core after a uniaxial compression (UCS) test, from the
author's thesis laboratory tests. The core lies on a granite table next to a steel ruler; a glove and a clamp are in the
frame.

| | |
|---|---|
| Camera | Samsung SM-C5000 phone, main camera, photographs of 18 January 2022 (11:02:51 and 11:04:07) |
| Files | `gr3_1.jpg`, `gr3_2.jpg`: reduced copies (1932 x 2576 px); the EXIF block was restored with the values of the original files (make/model, focal length 4 mm, 28 mm 35 mm-equivalent, time stamp) so that the focal length is read as with the originals |
| Marks | `session.json`: the fracture region, the horizontal reference (the table), and the ruler ticks 81 and 90 on the centimetre scale (9.00 cm), placed by hand on the photographs |

1. Start the application, *File > Open session*, choose `session.json` (the photographs are looked up next to it).
2. *Reconstruct*, then *Extract profiles / analyse* (0.5 mm sampling, 100 mm window).
3. Compare with the values below. Hand-placed marks and library versions change the digits a little; expect the same
   picture, not the same digits.

| Quantity | Result of the bundled session |
|---|---|
| Focal length | 28 mm (35 mm equivalent) from EXIF, about 1 % rounding uncertainty |
| Triangulation angle, baseline/depth, depth noise at 1 px | 3.6 deg, 2.3 cm / 36.2 cm, 0.75 mm |
| Dip relative to the table, dip direction from the ruler axis | 13 deg (+-3 deg, see below), about 317 deg |
| Shear direction (long axis of the outline), Ra / Rq / Z2 | 1.12 mm / 1.37 mm / 0.51 |
| Perpendicular direction, Ra / Rq / Z2 | 1.09 mm / 1.36 mm / 0.67 |
| JRC (all three correlations) | beyond the scale (`>20`) for eight of the ten profiles |
| Areal Sa / Sq / Rs | 1.32 mm / 1.64 mm / 1.26 |
| Noise check: share of Z2^2 | at most 18 % (along) and 10 % (perpendicular): small |

**How to read this example.** The surface is very rough (Rq 1.4 to 1.6 mm, Rt about 6 mm over 100 mm), so JRC is outside
the range of the correlations and the report says so instead of printing 20. The photographs have a small baseline (3.6
degrees), so the depth is noisy: the report warns that Rq is below twice the depth noise. The dip is also only known to about
+-2 degrees (it moved between 11 and 14 degrees when the pose estimation was perturbed).
The noise check measures only fine-scale scatter; it cannot see errors that are smooth over several millimetres, which is
what a small baseline and dense matching tend to produce. For a measurement, photograph again with the camera moved
by 10 to 20 % of the distance (see the photo protocol in the main README). This example demonstrates the workflow and the
reporting; it is not a validated measurement.
