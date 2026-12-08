CAMERA CALIBRATION BOARD
========================

PRINT
-----
Open charuco_us_letter_print.html or charuco_a4_print.html in a browser.
Click Print / Save as PDF. Use the matching paper, portrait, 100% / Actual size,
no margins, and browser headers/footers OFF. Do not select Fit to page.
The SVG files are vector originals; charuco_board.png is a lossless alternative
at 508 DPI, including a 10 mm white surround. print_preview.png is only a preview.
No generated PDF is included: the browser can save the sheet as PDF without
installing additional Python libraries. Recheck physical dimensions after print.

Mount on a rigid, flat, matte backing. Avoid glossy lamination, wrinkles, stretch,
and curled paper. Keep at least 10 mm of plain white around the patterned area.
Do not add labels inside the pattern or quiet surround. Measure several square
pitches in BOTH X and Y: squares must be 30 mm, patterned area 150 x 210 mm,
and scale bar 50 mm. A mis-scaled print can give low reprojection error yet wrong
metric distances. Reprint a distorted sheet and record measurement uncertainty.

EXACT DEFINITION (board_definition.json)
---------------------------------------
OpenCV cv2.aruco.CharucoBoard, legacy_pattern=False.
5 columns x 7 rows of SQUARES (not internal corners).
Square side: 0.030 m. Marker outer BLACK square side: 0.022 m.
Dictionary: DICT_4X4_50. Marker border: 1 bit. Explicit IDs: 18 through 34.
24 internal ChArUco corners; 17 unique markers.
Do not use OpenCV's default IDs 0-16 for this board: pass the listed IDs.
The JSON includes OpenCV marker/chessboard object points and asset hashes.
These 22 mm calibration markers DO NOT change the 30 mm rack/dish tags.
Current rack IDs: 17 front (replaces retired 10), 11 back, 12 left, 13 right;
dish ID 14. ChArUco IDs 18-34 and its pattern are unaffected. Nominal printed sizes
here refer to digital originals; the recorded 94% physical batch uses the corrected
sizes in CALIBRATION_INSTRUCTIONS.txt.
The calibration dictionary need not match the rack's; we use the same for convenience.
Remove the board from the workspace after calibration/validation.

USE WITH THE STATIONARY CAPTURE/SOLVER TOOLS
------------------------------------------
See docs/physical_camera_guide.txt for capture_camera_calibration.py,
calibrate_camera.py, preview_physical_vision.py and validate_camera_pose.py.
Real camera measurements are still needed; no measured calibration is supplied.
Calibrate the actual side and wrist image streams independently; reuse the same
physical board. Keep final image size, lens, focus/zoom and processing path fixed.
Start with 25-40 sharp distinct views per camera and 8-10 independent check views.
Cover the image center, edges and corners at several useful distances. Tilt the
board about both image axes; front-facing tabletop-only views are insufficient.
Keep well-spread corners visible and avoid glare, blur and repeated similar views.
Intrinsic calibration needs no robot motion; move the board manually instead.

Intrinsics and lens distortion plus MEASURED marker size support metric ArUco
poses/distances in the camera frame. This does not establish camera-to-base,
wrist hand-eye, TCP, or hardware depth accuracy. See docs/camera_calibration_plan.txt.

REGENERATE / VERIFY
-------------------
From the repository root with the existing project environment:
  python aruco/generate_charuco_board.py
Only named files in aruco/calibration are regenerated. Existing tags, models,
simulation calibration and physical-calibration placeholders are untouched.
validation.json records pixel detection of all 17 IDs and 24 ChArUco corners in
the PNG and rasterized SVG rectangle geometry at four rotations. It verifies
digital patterns, not print scale, browser/printer output or real-camera accuracy.

REFERENCES
----------
https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html
https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html
