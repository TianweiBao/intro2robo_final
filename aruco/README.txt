ARUCO RACK TAGS
==============

Eight unique tags: IDs 10 through 17, inclusive.
Dictionary: DICT_4X4_50. Current rack IDs: 17 front, 11 back, 12 left, 13 right.
ID 14 is on the inside dish floor. Tag 17 replaces tag 10 at the SAME front-tab
center and orientation. ID 10 is retired from rack detection; 10, 15 and 16 are
unused printable spares. The asset inventory still spans 10-17; no tag was relabeled
or duplicated. Use aruco_tag_17.png for the front, not aruco_tag_10.png.
The example range 10 through 18 would contain nine tags, so this set ends at 17.

FILES
-----
calibration/: separate ChArUco board, Letter/A4 SVG/HTML print sheets, PNG,
exact board definition and print instructions. Plan: docs/camera_calibration_plan.txt
Generate/verify: python aruco/generate_charuco_board.py
Nominal calibration markers are 22 mm (IDs 18-34); nominal rack/dish markers are 30 mm.

aruco_tag_10.png ... aruco_tag_17.png: individual binary PNGs.
aruco_tags_10_to_17_print.pdf: sizing guide (page 1), printable set (page 2).
tag_manifest.json: dictionary, physical size, image size, IDs, and PNG hashes.
generate_tags.py: reproducible generator; verifies every PNG at four rotations.

PHYSICAL DIMENSIONS
-------------------
Outer BLACK marker square: 30 x 30 mm (3 x 3 cm).
White buffer / quiet zone: 5 mm on EACH side.
Complete tile including white: 40 x 40 mm (4 x 4 cm).
Internal code: 4 x 4 data cells, plus a one-cell black border = 6 x 6 modules.
Each module is 5 mm wide in the print PDF.
Each PNG is 800 x 800 px at 508 DPI: black square 600 px, margins 100 px.
There is no transparency or label text inside the PNG's white quiet zone.

PRINTING
--------
Print PDF page 2 on US Letter at Actual size / 100%.
Disable Fit, Shrink, borderless enlargement, and automatic scaling.
Check the printed 50 mm scale bar and a 30 mm black marker edge with a ruler.
Cut at the outer corner guides, preserving all white margins.
PDF labels and cut guides are outside the required quiet zones.
Use opaque matte white material, keep it flat, and avoid glare or folds.
The PDF is the preferred physical-size reference; image viewers may ignore PNG DPI.

CURRENT PHYSICAL PRINT BATCH
----------------------------
The confirmed uniform 94% batch has 28.2 mm black squares, 4.7 mm white buffers
and 37.6 mm complete tiles. This applies to replacement tag 17 when printed in
that same batch. Physical preview uses config/object_frames_physical.json.
Measure a newly printed tag 17 before using that size; nominal 100% prints are
30 mm black squares. Replacing the ID does not change the mount or rack frame.

SIMULATION / POSE ESTIMATION
---------------------------
Set OpenCV markerLength to 0.030 meters (outer black square).
The 0.040 meter dimension is the full white tile, not markerLength.
For a simulation texture, map the complete PNG to a 0.040 x 0.040 m surface.
The detected black corners are then 0.030 m apart.
Do not infer marker positions or spacing from the PDF print-sheet arrangement.
Record the measured mounted position and orientation of each ID in the rack frame.
Do not display duplicate copies of one ID in the same camera view.
Approved nominal mounts are now applied in MuJoCo from config/aruco_placements.json:
17 front upper tab (replaces retired tag 10), 11 back upper tab, 12 left outer support, 13 right outer support,
14 centered on the inside dish floor and facing upward. Rack front means rack -Y.
Tags 12/13 centers now use reported physical white-edge offsets; tag 11 stays on
the back upper tab. See docs/labware_mounting.txt for exact measurements and
tag-14 placement on the approximately 137.45 mm outside-diameter dish.
Placement reference and applied full-scene images are in placement_preview/.
The PNG/PDF generation manifest describes the asset pack, not mounted poses;
the approved configuration above defines the current body-relative poses.
Image-based rack/dish pose estimation is now available separately:
  python scripts/estimate_labware_frames.py --evaluate
  python scripts/estimate_labware_frames.py --calibration config/camera_side_balanced_sim.json --evaluate --output-dir outputs/labware_frames_balanced
Camera images show X red, Y green, Z blue; frames are never drawn from scene truth.
Rack origin is centered between the four modeled holes on the top surface, +Y back,
+Z upward. Dish origin is the inside-floor center with axes aligned to tag 14.
Fixed model-derived frames/mount transforms are in config/object_frames.json.
The pipeline uses pixels -> camera tag poses -> camera object poses -> candidate
slot/rim locations -> base coordinates through explicit camera-to-base calibration.
Two usable tags are fitted jointly; a single tag is flagged; ambiguity rejects pose.
Supplied calibration files are simulation-only. Measured mounts, intrinsics, and
camera-to-base calibration are required for hardware; missing base calibration
produces null base coordinates. Four projected slots do not identify occupied tubes
or colors. Tube association and wrist fine centering remain pending.
See README.md for executable commands, geometry regeneration, and measured errors.
Validate the intended camera view with:
  python scripts/check_aruco_side_camera.py
This saves RGB/annotated views, enlarged pixel crops, contact_sheet.png, summary.md,
results.json, and the rack-only configuration export rack_markers.json under
outputs/aruco_side_camera_check/. Default yaws are 0, 90, 180, and 270 degrees.
The detector receives pixels only; simulator visibility is separate scoring truth.
The configuration records each marker's dictionary, black-square length, center,
and rotation_matrix_parent_from_marker (columns: image right, top, outward normal).
Exit 1 means strict visibility/readability checks failed; coverage may still pass.
See the README.md side-camera test section for thresholds and the current baseline.

Camera-range experiment:
  python scripts/sweep_aruco_camera_distance.py
Default reports: outputs/aruco_camera_distance/summary.md and detection_rates.png.
Range is camera optical center to rack footprint center on the bench (3D meters).
See README.md for the balanced-view comparison, explicit distance/yaw lists, and
the distinction between full-rotation coverage and cardinal-pose-only results.

REGENERATE
----------
From the repository root, with the project Python environment active:
  python -m pip install -r aruco/requirements.txt
  python aruco/generate_tags.py

Generation replaces only the named PNG, PDF, and manifest files in this folder.
Marker dimensions and IDs are constants at the top of generate_tags.py.
If changing sizes, regenerate and update the detector's physical-size configuration.

REFERENCE
---------
OpenCV marker generation and detection:
https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html
