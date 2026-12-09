# Automated micropipette transfer with a Kinova Gen3 lite (MuJoCo)

Intro to Robotics final project. A Kinova Gen3 lite's stock two-finger gripper holds a provisional
manual micropipette/clamp assembly.
A linear actuator presses the pipette's plunger. The robot finds the tube holding the requested
liquid color, draws 1000 µL, carries it over, and dispenses it into a dish. This is a prototype for
automating repetitive pipetting such as media exchange in cell culture.

This repository holds the simulation. The stock gripper is integrated and the scripted transfer
works. **Connar's custom tool is pending:** its committed Xacro references a missing mesh and
does not yet define moving joints. See [questions for Connar](docs/pipette_questions.md).
The existing pipette geometry, stroke, grasp and D405 camera remain provisional; the proposed
D435i wrist mount is a later update after the hardware arrangement is confirmed.

![The three phases of the task](../media/task_phases.png)

The phase illustration above shows the earlier tool setup; the current stock gripper is shown below.

The central [coordinate-frame specification](docs/coordinate_frames.txt) defines all robot,
camera, rack, dish, and physical tube-opening frames and the `T_A_from_B` convention.

## Quick start

```bash
conda activate mujoco
pip install -r requirements.txt     # mujoco 3.17, numpy, imageio(+ffmpeg), pillow

python scripts/check_scene.py       # all checks + images + video into outputs/ (headless)
python scripts/check_gripper.py     # articulated gripper and independent command checks
python scripts/view_scene.py --demo # watch red, blue, then green being moved in the MuJoCo viewer
python scripts/build_scene.py       # regenerate models/scene.xml after changing the layout
python scripts/check_coordinate_frames.py # robot/camera FK + fresh RGB rack/dish frame graph
```

Run the full RGB-targeted alignment, aspiration, transfer and blowout sequence:

```powershell
python scripts/move_to_work.py --seed 40 --color blue --transfer --viewer --output-dir outputs/rgb_transfer_blue
```

For the fastest simulation playback while keeping all three windows open:

```powershell
python scripts/move_to_work.py --seed 40 --color blue --transfer --viewer --playback-speed 0 --camera-fps 3 --output-dir outputs/rgb_transfer_fast
```

`--playback-speed 0` removes intentional wall-clock pacing; the physics/control timestep
and perception captures stay unchanged. `--camera-fps 3` reduces preview overhead while
retaining full-resolution RGB for actual detection. Use `--playback-speed 1` for paced
inspection, `2` for up to twice real-time playback, or omit `--viewer` for a headless run.
The terminal prints completion time before waiting for you to close the windows. See the
[full transfer guide](#aspirate-transfer-and-blow-out-using-rgb-targets-simulation) below.

To clear generated results, run `python scripts/clear_outputs.py`. This deletes all contents of
this project's `outputs/` folder and keeps the folder itself. Preview with
`python scripts/clear_outputs.py --dry-run`. For a OneDrive-synced project, deletions also sync to OneDrive.

- `check_scene.py` renders offscreen with EGL, so it works over SSH.
- `view_scene.py` opens a window and needs a display. Over SSH, use `DISPLAY=:1` to show it on the lab
  machine's monitor.
- Options for `view_scene.py`: `--colors blue` picks the liquids, `--speed 2` plays faster, and running it
  without `--demo` just opens the scene for browsing.

### Uploaded four-slot rack

The active scene uses `models/assets/tubeholderstl.stl`: a 100 x 100 x 185 mm rack with four
20 mm holes on a 50 mm pitch. The STL's Y-up coordinates are scaled by 0.001 into meters and
rotated into the scene's Z-up frame. Geometry and tube assumptions live in `config/rack_layout.json`.
The visible mesh is separate from collision geometry: the top plate uses extruded convex triangles
from the STL so a single convex hull cannot fill the holes. Base collisions conservatively use a
box around the rounded base; the two side pillars use matching boxes.

Three logical tubes (`tube_1..3`) occupy three physical slots (`slot_1..4`). Default resets use
slots 1, 2, and 3. `randomize()` chooses three distinct slots, including their assignment to logical
tubes, independently of the color shuffle. `sim.tube_slots` and `sim.empty_slots` expose that mapping.
Slot coordinates are fixed in the rack frame, not defined by image left/right:

| Physical slot | X (mm) | Y (mm) |
|---|---:|---:|
| slot_1 | -25 | -25 |
| slot_2 | 25 | -25 |
| slot_3 | -25 | 25 |
| slot_4 | 25 | 25 |

The active tubes use [TubeRoboFinal.stl](models/assets/TubeRoboFinal.stl), interpreted in millimeters
and rotated from native +Y up into scene +Z up. Dimensions read from the uploaded mesh are:

| Tube feature | Size |
|---|---:|
| Full length | 140 mm |
| Wide top lip diameter / height | 35 mm / 5 mm |
| Shaft diameter / wall thickness | 19 mm / 1 mm |
| Opening inside diameter | 17 mm |
| Closed bottom thickness | 10 mm |

The **underside of the lip rests on the rack's 185 mm top surface**. The tube opening is at
190 mm, the outside bottom at 50 mm, and the inside floor at 60 mm above the bench. These CAD
dimensions replace the earlier provisional 122 mm tube; confirm that the STL's millimeter scale
matches the physical tube. The entire visible tube, including the lip and inner walls, is opaque
red, green, or blue and follows the existing seeded color assignments.

The original STL triangles supply the visible body and lip. Separate wall/base collision shapes
keep the bore open for insertion; a convex hull of the full tube would incorrectly seal it.
The liquid model uses the CAD's cylindrical bore, with approximate 29.5 mL capacity. Default fill
is 20 mL; randomized fill is 18–24 mL to support the existing insertion depth. These are simulation
setup assumptions, not liquid measurements or perception inputs. The legacy scripted controller
computes immersion from simulator liquid state; the RGB sensor-transfer controller retains its
adjustable 62 mm insertion and assumes adequate fill.

![Uploaded tubes with opaque RGB bodies and lips seated on the rack](../media/tube_model.png)

Wrist ring targeting uses a 30–40 mm diameter gate and the measured 5 mm rim offset. Its hollow
opening check samples inside the CAD bore, excluding the wide lip. Same-color liquid/inner walls
must show a dark bore region relative to the lip if HSV alone cannot separate them; thresholds are
adjustable in `config/color_alignment.json`. Solid colored disks still reject. Existing labeled
images and historical accuracy numbers describe the previous geometry; recapture data for this mesh.
In the default side view, the legacy HSV blob evaluator now matches 2 of 3 visible openings:
colored shafts shift blob centroids away from rims. It still refuses tube assignments for the
2x2 rack. Use the wrist ring-targeting pipeline for centroid alignment; it passed red, green, and
blue seed-0 checks at 0.62–0.74 mm lateral error, plus a 1,000 µL green transfer. These are smoke
checks, not an accuracy average over seeds. The existing shallow-dish pose failures remain open.

```bash
python scripts/build_scene.py
python scripts/view_scene.py --randomize --seed 0
python scripts/view_scene.py --demo --randomize --seed 0 --speed 2
python scripts/sim_basin_vision_demo.py --randomize --seed 0 --save outputs/new_rack_vision.png
python scripts/check_rack.py --no-tasks  # renders all four empty-slot arrangements
python scripts/check_rack.py             # additionally checks all 12 source/layout transfers
```

The old three-in-a-row vision association is deliberately disabled for this 2x2 layout. Color
segmentation and labeled-image evaluation remain available. The standalone ArUco frame pipeline
below now estimates rack/dish poses and projects model slot locations; connecting observed rims and
colors to occupied slots remains pending. The legacy side-camera mapping evaluator reports invalid
results instead of assigning logical tubes by image order. Approved ArUco tags are mounted as below.
Printable assets are in [aruco/](aruco/README.txt): eight unique `DICT_4X4_50` PNGs, IDs 10-17,
plus a labeled [PDF print sheet](aruco/aruco_tags_10_to_17_print.pdf). Each black marker is 30 mm
square with a 5 mm white quiet zone on every side (40 mm full tile). Print PDF page 2 at Actual
size / 100% and check its 50 mm ruler before mounting. Pose estimation must use the 30 mm black
square, not the full tile size. Rack IDs are **17 (front), 11 (back), 12 (left), and 13 (right)**;
14 identifies the dish. **Tag 17 replaces tag 10 at the same front-tab mount.** Tag 10 is retired
from rack detection and retained only as an unused printable asset; 15 and 16 are unused extras.
The eight-file inventory still spans IDs 10-17. Physical mounts need measurement before targeting.
Earlier saved images and vision baseline figures below predate the tag 10-to-17 replacement;
they remain historical measurements and must be rerun for the current marker set. They must not be pooled
with new captures; new simulation captures include a rack-layout identifier and physical slot IDs.
Rack previews and transfer results are saved in `outputs/rack_import_check/` by `check_rack.py`.

### Approved ArUco placements

![Approved ArUco marker placements on the rack and dish](aruco/placement_preview/all_placements.png)

The active scene uses these approved placements, including the 30 mm black squares and full 5 mm
white margins. Rack front/back are defined in the rack frame, independently of the camera view:

| ID | Mount | Facing direction |
|---|---|---|
| 17 | Front upper tab, centered 150 mm above the rack base; replaces tag 10 | Outward, rack -Y |
| 11 | Back upper tab, centered 150 mm above the rack base | Outward, rack +Y |
| 12 | Left broad support face; center 95.2 mm above rack bottom, rack Y=+0.3 mm | Outward, rack -X |
| 13 | Right broad support face; center 96.2 mm above rack bottom, rack Y=+0.5 mm | Outward, rack +X |
| 14 | Center of the inside dish floor, just above the floor surface | Upward, dish +Z |

`config/aruco_placements.json` is the source for marker IDs, sizes, parent bodies, positions, and
normals. `scene_builder.py` creates textured, visual-only marker surfaces and debug frame sites
(`aruco_17_frame`, `aruco_11_frame`, `aruco_12_frame`, `aruco_13_frame`, `aruco_14_frame`).
Markers remain attached when labware is randomized. Nominal simulation tags remain 30 mm;
the current 94% physical print batch uses 28.2 mm black squares, including tag 17.
The rack's upper tabs also have matching collision boxes; the marker decals themselves add no
collisions. The STL geometry and original PNG patterns are preserved.

Run `python scripts/build_scene.py` after editing mount settings, then
`python scripts/view_scene.py --randomize --seed 0` to inspect the full scene. Verification renders
are saved alongside the reference image as `aruco/placement_preview/applied_*.png`. Marker
visibility depends on viewpoint and occlusion; the dish-floor marker can be covered by liquid.
Tags 12/13 centers use the reported physical white-edge offsets; other mounts and all marker
rotations remain nominal. The image-based frame pipeline below uses these definitions with explicit
camera calibration; measured hardware mounts and camera calibration are still required for real use.

### Test ArUco visibility from the side camera

With the project environment active, run from the repository root:

```bash
python scripts/check_aruco_side_camera.py
# Optional: also inspect the intermediate diagonal orientations.
python scripts/check_aruco_side_camera.py --angles 0 45 90 135 180 225 270 315 --output-dir outputs/aruco_side_camera_8_angles
```

The tester keeps the normal side camera, default rack center, ready robot, and filled tubes. It
rotates the rack (and its attached tubes/tags) through 0, 90, 180, and 270 degrees without stepping
physics or editing model files. Open `outputs/aruco_side_camera_check/contact_sheet.png` and
`summary.md`, then inspect each `yaw_*_annotated.png` and the enlarged `*_pixels_x6.png` crops.
`yaw_*_rgb.png` is the original detector input; enlargements add no detection detail.

OpenCV receives RGB pixels and public print settings only. Separate simulation projections and
segmentation score which physical tags are visible, missed, clipped, or covered by geometry; they
never supply IDs/corners to the detector. Yellow GT outlines are scoring labels; D outlines are
image detections. The dot/arrow marks the decoded top-left corner and top edge. Image checks cover
upright orientation, canonical cell agreement, full white-buffer bounds, at least 4 pixels per
cell, and at least 60 grayscale levels of black/white contrast. A separate mirrored-image pass
diagnoses reflection problems and never counts toward detection coverage. Undetected tags have
unmeasured pixel quality; their approximate projected cell size is labeled as oracle-only.

`results.json` contains the complete measurements. Required coverage is at least one reliable
rack tag at every yaw; two reliable adjacent tags in more than half the views is reported as a
preference. The exit status is **0 only if every visible rack tag passes all checks and coverage
passes**; otherwise it is **1**, with reports still saved. A partially visible edge-on tag can
therefore fail the strict checks even when coverage succeeds.

The updated default 1280 x 720 run detected rack IDs **17, 12, 11, 13**, respectively, plus dish
ID 14. At least one reliable rack tag is detected at every yaw. The adjacent tag is too edge-on
to decode in each view, so strict checks fail and the two-tag preference is not met. This is a
current RGB readability result, saved in `outputs/aruco_tag17_side_check/`; it does not establish
physical-camera performance. The earlier optional eight-angle run detected two reliable adjacent rack tags at 45, 135, 225, and 315
degrees; it retains one at the four cardinal angles, so two tags are available in half the views.

`config/aruco_placements.json` now explicitly records each marker's dictionary, 30 mm black-square
length, parent-frame center, and full `rotation_matrix_parent_from_marker`. Matrix columns are
image right, image top, and outward normal. For rack IDs 17, 11, 12, 13 the parent is the rack frame; ID 14
uses the dish frame. Each test run also exports just the rack entries to `rack_markers.json` in its
report folder. These are fixed mounting definitions for pose estimation, not detected scene poses.

### Evaluate single-tag rack-pose and opening-target accuracy (simulation)

```bash
# 20 deterministic cases followed by 100 seeded cases; dish varies in random cases.
python scripts/evaluate_sim_rack_pose.py --mode both --random-scenes 100 --seed 0 --randomize-dish
# Fixed-dish deterministic baseline only.
python scripts/evaluate_sim_rack_pose.py --mode deterministic --output-dir outputs/sim_rack_pose_deterministic
```

`scripts/check_aruco_side_camera.py` remains the **marker readability** check: can rendered pixels
decode the configured tags? The new `scripts/evaluate_sim_rack_pose.py` checks **rack-pose and
tube-opening targeting accuracy** after decoding: RGB -> one tag pose -> camera-frame rack pose
-> base-frame rack pose -> four physical opening centers at rack Z=0.

The new evaluator deliberately uses exactly one readable rack tag, even if several are detected.
Selection uses pixel cell size, then contrast, then ID. Dish/extra tags never contribute. It
reuses the existing RGB detector, single-tag pose backend, fixed model transforms, and 5 mm / 2
degree accuracy scorer. It does not retry another tag after an ambiguous fit or choose using truth.

The camera stays **exactly as defined in the scene**: current height 0.45 m, optical tilt about
26.59 degrees downward from the tabletop, unchanged optics. It does not apply the earlier proposed
30-60 degree angle sweep. Robot, lighting, tube contents, and slot assignment remain fixed.
Deterministic cases cross five rack translations with 0/90/180/270 degree yaw offsets; dish is
fixed. Random cases sample rack XY +/-60 mm/yaw +/-180 degrees. `--randomize-dish` additionally
samples dish XY +/-120 mm/yaw +/-180 degrees in random cases only.

Both the rack-top and dish-floor frame origins must be within **0.9 m in 3D** of the optical
center. Sampling stays on the bench in the fixture workspace, between robot and camera in XY,
and checks conservative oriented bounding footprints with 10 mm rack-dish clearance. It does
not certify robot reachability or robot-fixture clearance. Range/overlap violations are resampled
before rendering; failed detections/estimates are never resampled. Every attempted rendered scene
gets one result. Fixed geometry and known camera calibration are the only non-pixel pose inputs;
simulator object truth is queried only after estimation and target generation complete.

Outputs in `outputs/sim_rack_pose/`:

- `summary.md` and `summary.json`: aggregate metrics, thresholds, counts, settings and sampling checks.
- `results.csv` and `results.json`: every scene/seed, placement, detected/selected rack ID, reason,
  reprojection error, rack translation/yaw/full-orientation errors, and each opening's error.
- `images/`: annotated failures and up to eight representative successes, with matching raw RGB.
- `camera_calibration.json`: the unchanged declared simulation camera calibration used for the run.

Outcomes are **correct_valid**, **safe_rejected**, or **wrong_valid**. Safe rejection means no pose
target was published; it is not a physical safety certificate. Wrong-valid poses stay marked as
estimator-valid while evaluation exposes their error. Missing metrics are `null`, not zero.
Statistics include wrong-valid results; coverage includes rejections. All position errors are
meters; angular errors are degrees. Acceptance requires all four opening errors <=0.005 m and
full rack orientation error <=2 degrees, as configured in `config/rack_pose_validation.json`.

Other options: `--mode randomized`, `--random-scenes N`, `--seed N`, `--output-dir PATH`,
`--max-distance-m 0.9`, and `--show` (Q stops early and saves partial results). Exit 1 indicates
wrong-valid estimates or no successful estimate; it does not discard the reports.

Measured seed-0 results with dish randomization: **20/20 deterministic correct-valid**; random
cases **93/100 correct-valid, 0 safe-rejected, 7 wrong-valid**. Across all 120 cases, worst opening
error was **0.007346 m** and worst rack orientation error **0.895 degrees**. The seven failures
exceeded the 5 mm position limit despite decoding successfully. This is a simulation benchmark,
not a claim about physical-camera accuracy. Existing readability scripts and public interfaces
remain unchanged.

### Measure the side camera's detection range

```bash
python scripts/sweep_aruco_camera_distance.py
```

This experiment translates the camera toward/away from the rack, keeps its original orientation
and 45-degree vertical FOV, and tests 0.30-1.20 m plus the original distance. Default sampling uses
24 rack yaws at 15-degree intervals and three trials per yaw: one exact view and two with up to
2 mm camera translation and 1 degree rack-yaw variation. The same perturbations are used at every
distance. All changes are in memory; the active scene's camera placement is preserved.

Distance means **camera optical center to rack footprint center on the bench, measured in 3D**.
The camera follows the original camera-to-rack ray, so height changes along with distance. Reports
also give horizontal range, height above the bench, distance to the rack's tag region, and world
coordinates for reproducing a placement. The default camera is about **0.731 m** from the base center.

Open `outputs/aruco_camera_distance/summary.md`, `detection_rates.png`, or `distance_summary.csv`.
The completed multi-run comparison is in `outputs/aruco_camera_distance/range_comparison.md`.
Each `range_*` folder contains raw/annotated cardinal views and a contact sheet; use
`--save-all-views` to save every nominal yaw. `results.json` records all trials and failure reasons.
The range report separates correctly decoded IDs from tags that also pass the existing size,
contrast, orientation, framing, and occlusion checks. Dish ID 14 does not count toward rack coverage.
Missed extra tags do not invalidate a sample that meets its one- or two-tag target.

For a balanced view of two faces at the four cardinal rack poses, compare a camera position
rotated 27 degrees around the rack, aimed at rack-local `(0, 0, 0.1225)` m:

```bash
python scripts/sweep_aruco_camera_distance.py --azimuth-offset-deg 27 --aim rack --angles 0 90 180 270 --trials 10 --distances 0.6 0.7 0.8 0.84 0.86 0.88 0.90 0.92 --output-dir outputs/aruco_camera_distance_diagonal
```

`--distances` and `--angles` take explicit lists. `--trials`, `--seed`, `--position-jitter-mm`,
`--yaw-jitter-deg`, and `--required-two-rate` control the experiment (default preferred rate: 95%).
The original camera distance is always included. With an azimuth offset and `--aim rack`, this
retains the original range as a comparison point, rather than reproducing the original camera pose.

The current original-angle sweep gets one reliable tag at every tested yaw/trial at 0.40-0.90 m,
but no tested distance gives two reliable tags consistently over a full rotation. The balanced-view
cardinal-only refinement gets two at all 40 samples at 0.88 m. A second seed with 100 samples per
distance gets **100% at 0.70 and 0.80 m, 97% at 0.88 m, and 92% at 0.90 m**. Those three misses
at 0.88 m still decode both IDs but fail the 4-pixels-per-cell quality threshold. The initial
refinement gets 97.5% at 0.84 m, illustrating pixel-sampling effects: passing at one distance does
not prove every closer distance passes. See `outputs/aruco_camera_distance_diagonal_validation/`.
**0.60-0.70 m is a useful starting range for the balanced cardinal view**, with margin from the
observed long-range limit. At 0.70 m, horizontal distance is 0.552 m and camera height above the
bench is 0.431 m. The full-rotation balanced-view run still has
single-tag views; perpendicular faces cannot guarantee two visible tags at every possible yaw.
In the balanced cardinal-pose comparison, raw decoding can extend farther: the independent
100-sample runs decode two at 98% at 1.00 m, 95% at 1.20 m, and 97% at 1.30 m, while all fail
the 4-pixel cell-size quality gate. A coarse 1.40 m run falls to 60%. Pixel sampling makes the
raw limit irregular; these farther distances are not recommended mounting positions.

These are maximum *sampled simulation* ranges at 1280 x 720 with 30 mm markers, not real-camera
range guarantees. Changing FOV, resolution, lighting, blur, tag size, or rack yaw changes the result.
Workspace framing and physical camera-mount/robot clearances need separate checks before adopting
a tested camera pose. The normal scene camera is not changed by this experiment.

### Estimate rack and dish frames from RGB images

The reusable frame-checked API is in `pipette_sim/transforms.py`; the project graph is in
`pipette_sim/coordinate_frames.py`. See [the central frame document](docs/coordinate_frames.txt)
for composition, axis definitions, simulation/evaluation boundaries, and calibration placeholders.
`PipetteSim.coordinate_frames()` exposes robot FK and simulation-only mounts; movable object
poses are attached separately from RGB estimates. New pose JSON `frame_transforms` entries use
explicit names such as `T_side_camera_from_rack` and `T_base_from_tube_1`, with direction labels
and provenance. Existing JSON fields and scripted behavior are preserved.

`config/rack_opening_frames.json` stores physical `tube_1`-`tube_4` opening frames at Z=0;
these map to slots 1-4, independently of the simulator's three logical liquid-container names.
They differ from legacy candidate-rim coordinates by the CAD-derived 5 mm lip-height offset.
`config/physical_calibration.json` contains the measured stationary side-camera transform.
The wrist-camera hand-eye and TCP transforms remain `null`; known simulation mounts never
silently fill those placeholders.

Start with [CALIBRATION_INSTRUCTIONS.txt](CALIBRATION_INSTRUCTIONS.txt) for the exact camera
walkthrough plus the complete physical color/HSV setup and commands. It explains how to collect
and manually label whole-tube material, fit/adjust HSV on development images, compare candidates
on held-out validation images, and run a final test before loading per-camera settings. The
ChArUco board calibrates geometry; actual RGB tubes provide the color data. No special color chart
or extra Python dependency is needed. Lock supported exposure/white-balance controls and record
unsupported controls; keep capture sessions/arrangements separate between splits.

The detailed stationary physical-camera workflow is in [physical_camera_guide.txt](docs/physical_camera_guide.txt),
with the staged scope in [camera_calibration_plan.txt](docs/camera_calibration_plan.txt).
The physical cameras are a **Logitech C920 Pro HD wrist camera** and the **computer's webcam as
the temporary side camera**. Their profiles in `config/camera_wrist_c920.json` and `config/camera_side_webcam.json`
request 1280x720; confirm the actual device mode before collecting. These profiles contain no
intrinsics or measured mounts, and do not change the existing virtual MuJoCo cameras.
This milestone stops at camera-frame RGB colors and full rack/dish poses, without motion planning
or robot commands. A printable ChArUco board is ready: open the [Letter print sheet](aruco/calibration/charuco_us_letter_print.html)
or [A4 print sheet](aruco/calibration/charuco_a4_print.html) in a browser (Print / Save as PDF).
Use 100% / Actual size, matching paper, no margins or browser headers/footers; measure the 50 mm
bar and 30 mm square pitch in both directions. The board has 5 x 7 squares, 22 mm black markers,
`DICT_4X4_50` IDs 18-34, and a 10 mm white surround. Mount it flat on a rigid matte backing.
[Board instructions](aruco/calibration/README.txt) and [exact definition](aruco/calibration/board_definition.json)
are separate from the existing 30 mm rack/dish tags. Regenerate with
`python aruco/generate_charuco_board.py`. Intrinsic calibration needs multiple varied images;
it does not establish camera-to-base, wrist hand-eye or TCP transforms.

**Current physical print batch:** the nominal 50 mm bars measure 47 mm in both axes, so the
confirmed uniform print scale is **0.94**. Use **28.2 mm ChArUco squares**, **20.68 mm ChArUco
black markers**, and **28.2 mm rack/dish black markers** for these sheets. Inputs are recorded in
`config/physical_print_measurements.json`. The physical preview/evaluator default to
`config/object_frames_physical.json`, which corrects tag lengths and corners while retaining
source marker-center mounts and the real rack/slot dimensions. Tags 12/13 centers separately use
reported edge offsets; remaining mounts and all orientations still need physical verification.
Simulation continues to use nominal 30 mm markers. New print batches require fresh measurements;
select an alternate physical file with `--geometry` when sizes differ. The combined instructions
include corrected commands and reuse of existing captures via the solver's `--measured-square-mm`.

| Executable | Purpose |
|---|---|
| `capture_camera_calibration.py` | Probe webcam/explicit stream; capture sharp ChArUco train/check images with metadata |
| `calibrate_camera.py` | Fit train images, check held-out images, export physical intrinsics only after pixel review |
| `preview_physical_vision.py` | Live or saved-image RGB colors and independent rack/dish camera-frame axes, IDs, Z and 3D range |
| `validate_camera_pose.py` | Score saved images against independent measured ranges/positions and optional expected colors |

Start with the computer-webcam source probe, then follow the capture/solve/preview sequence.
The examples assume the computer webcam is index 0; confirm the device visually. When the C920
is connected, select its actual index separately (often 1; indexes are not stable device IDs).

```bash
python scripts/capture_camera_calibration.py --profile config/camera_side_webcam.json --source 0 --probe
python scripts/capture_camera_calibration.py --profile config/camera_side_webcam.json --source 0 --measured-square-mm 28.2 --output-dir data/calibration/side_session_94pct_01
python scripts/calibrate_camera.py data/calibration/side_session_94pct_01 --output-calibration config/camera_side_physical_94pct.json --output-dir outputs/calibration_side_94pct_01
python scripts/preview_physical_vision.py --profile config/camera_side_webcam.json --calibration config/camera_side_physical_94pct.json --source 0 --output-dir data/calibration/side_preview_94pct_01
```

Use the measured printed square pitch for your print batch. C saves train views, V independent check
views, and Q exits; start with 25-40 train and 8-10 check views per camera, varying board position,
distance and tilt about both axes. Preview uses S to save raw/annotated frames plus JSON. The
solver requires varied data and <=0.5 px train/held-out RMS; that does not certify metric accuracy.
Independent range/position checks default to 5 mm, using `config/camera_pose_measurements.example.json`.
Color-region centroids remain 2D, separate from tube identity, occupancy and 3D tube targeting.
For physical HSV tuning, reuse the existing labeled-image tuner/evaluator per camera.
`webcam_basin_demo.py --profile ... --target-type tube_color_region --split development` records
camera-aware whole-tube data; the existing editor automatically switches label semantics.
`tune_vision_hsv.py --interactive` adds raw/RGB-mask previews and HSV/cleanup/area controls;
`--adjust-only --base-config ...` retains a previous candidate's manual values. Red hue wraparound
is preserved. `evaluate_vision_dataset.py --compare-config config/hsv_baseline.json` scores baseline
and candidate on identical selected images and reports per-color precision/recall/F1/IoU and false
positives, including negative scenes. Whole-tube color masks and ring-only masks are evaluated
separately; no opening-center or tube-identity labels are inferred from a color region.
Saved physical HSV candidates carry their camera/profile and known fixed-setting provenance.
Load the selected file with `preview_physical_vision.py --hsv-config ...`; its saved minimum area
is honored unless explicitly overridden. Camera/mode mismatches reject; unbound legacy baselines
remain usable for comparisons. No real physical HSV accuracy is claimed before collecting data.

To swap the side camera later, create a separate profile with a distinct `device_label`, actual
`model` and native resolution, then capture and calibrate that device to a new calibration file.
Pass its profile, source and calibration to the same commands. Existing profile/mode checks reject
the previous device's calibration; changing only `--source` cannot verify a camera's identity.
The guide covers camera selection, focus controls and replacement. A future mount change also
requires revalidating camera-to-base or hand-eye transforms when those are introduced.
Capture directories and output files must be new; real datasets live under `data/calibration/`,
outside disposable outputs. Simulation calibration, mode mismatches and known focus changes reject.
No real-camera accuracy has been measured here, and physical base/mount placeholders remain null.

```bash
# Original side camera: single-tag rack fallback, with separate truth scoring.
python scripts/estimate_labware_frames.py --evaluate
# Balanced view from the distance experiment: prefer two adjacent rack tags.
python scripts/estimate_labware_frames.py --calibration config/camera_side_balanced_sim.json --evaluate --output-dir outputs/labware_frames_balanced
# Vary labware placement/lighting while keeping the calibrated camera fixed.
python scripts/estimate_labware_frames.py --calibration config/camera_side_balanced_sim.json --randomize --episodes 12 --seed 0 --evaluate --output-dir outputs/labware_frames_randomized
```

Open `outputs/labware_frames/contact_sheet.png` or the full-resolution `yaw_*_axes.png` images;
the balanced run writes the same files to `outputs/labware_frames_balanced/`. **Axes appear only
in camera images:** X red, Y green, Z blue. They come from image estimates. No model-reference
axes or simulator poses are inserted into the overlay. Raw inputs are preserved as `*_rgb.png`.
`summary.md` and per-view JSON record accepted/rejected estimates and the complete transform chain.

| Frame | Model-defined origin | Axes |
|---|---|---|
| `rack_top` | Mean center of four circular holes fitted directly to the STL top boundary; about `(0, 0, 0.185)` m in the rack body | +Y toward the back/tag 11; +Z out of top face; +X completes right-handed axes |
| `dish_floor` | Center of modeled inside floor, `(0, 0, 0.003)` m in the dish body | X/Y aligned with tag 14; +Z out of inside floor |

`config/object_frames.json` contains these fixed definitions, each marker's object-relative
transform/corners, and four model slot positions. The rack origin does not depend on which three
slots are occupied. Dish geometry comes from the current procedural dish model; a physical dish
CAD model has not been supplied. The 0.2 mm marker-to-floor offset is the declared simulation decal
offset, not a measured physical tag thickness. Sources are hashed; rebuilding is required after
changing the rack mesh, dimensions, or marker mounts.

The estimator (`pipette_sim/labware_pose.py`) accepts only RGB pixels, fixed model definitions,
camera intrinsics/distortion, and optional calibrated `T_base_from_camera`. It does not import
MuJoCo or read world poses, segmentation, depth, occupancy, or a world-up prior. The chain is:

```text
RGB -> decoded marker corners -> tag pose candidates in camera coordinates
    -> rack_top / dish_floor pose in camera coordinates
    -> modeled slot/rim centers in camera coordinates
    -> candidate centers in robot-base coordinates using explicit camera extrinsics
```

`T_A_from_B` maps B coordinates into A; all positions are meters. Camera coordinates follow
OpenCV: +X right, +Y down, +Z forward. For a single marker,
`T_camera_from_object = T_camera_from_marker @ inverse(T_object_from_marker)`. With multiple
usable rack tags, their corners are fitted jointly, with whole-marker consistency checks.
`T_base_from_object = T_base_from_camera @ T_camera_from_object` completes the base conversion.
Per-view JSON includes marker candidates, contributing IDs, pose matrices, pixel RMSE, and slot
camera/base coordinates. The default simulation robot frame is `base_link`.

Two tags are preferred. One accepted tag produces `ok_single_tag` and a lower-constraint flag;
multiple tags produce `ok_multi_tag`. Close, distinct pose hypotheses return `ambiguous`, without
exported object/slot poses. Inconsistent tag fits, duplicates, poor cell quality, excessive pixel
error, and missing detections are reported rather than replaced by a model scene pose. Rack and dish
are independent: losing tag 14 does not suppress the rack estimate. Image roll is not used as a
world-orientation prior; the decoded marker orientation defines the transform.

`config/aruco_pose.json` sets the policy. Default pose visualization permits **3 pixels per cell**
to include the distant dish tag, and explicitly flags estimates below the visibility tester's
stricter **4-pixel** threshold. Default maximum reprojection RMSE is 1.5 pixels. Pixel agreement
does not establish metric accuracy: in the four-view runs, original-camera rack-origin errors are
about 3.6-4.1 mm, balanced two-tag errors about 0.21 mm, and single-tag dish errors about 15.0 mm
(original) / 9.5 mm (balanced). Those are synthetic measurements for these views, not targeting
guarantees. `--evaluate` computes truth errors only after the estimator returns; its 10 mm / 5 degree
reference tolerance is for visualization evaluation. Without `--evaluate`, no truth scoring is added.

**S1-S4 are candidate model locations, not confirmed occupied tubes.** Occupancy and color remain
`unknown`/`null`; an unseen slot is never declared empty. Opening centers lie in the rack top plane;
candidate rim centers use the uploaded tube's 5 mm lip height. This stage does not determine tube
seating, liquid height, aspiration depth, or color-to-slot assignment, and does not send robot motion.
The existing HSV evaluator/controller is unchanged; associating its image detections with these
projected slots and wrist-camera centering is the next integration step.

The supplied `config/camera_side_sim.json` and `config/camera_side_balanced_sim.json` contain
**simulation-only** intrinsics and known fixed camera-to-base mounting transforms. These are
explicit calibration inputs, not poses inferred from rack/dish scene placements. The balanced
configuration uses the 0.70 m viewing pose; only the demonstration's in-memory camera is moved.
For saved real images, supply measured calibration with the exact image resolution:

```bash
python scripts/estimate_labware_frames.py --image path/to/image.png --calibration path/to/measured_camera.json --geometry config/object_frames_physical.json --output-dir outputs/real_labware_frames
```

Calibration schema 1 contains `image_size_px: [width, height]`, a 3x3 `camera_matrix`, OpenCV
`distortion_coefficients`, provenance/scope, and optional 4x4 `T_base_from_camera`. Without that
last transform, camera estimates/overlays still work and every base-coordinate result is `null`.
No identity transform is assumed. A wrist camera needs its own intrinsics and a hand-eye/robot
kinematic calibration that supplies the camera-to-base transform for each exposure; the static
side-camera mount must not be reused for it.

The offline physical side-camera extrinsic workflow is documented in
[`docs/physical_transform_calibration_runbook.txt`](docs/physical_transform_calibration_runbook.txt).
It combines independently measured `T_base_from_board` references with saved ChArUco observations,
requires separate fit and held-out cases, and writes a reviewed candidate without modifying the
active physical calibration or authorizing robot motion:

```bash
python scripts/calibrate_side_extrinsic.py path/to/measurements.json --output-dir outputs/side_extrinsic_01
```

To regenerate fixed object geometry and the original simulation camera calibration:

```bash
python scripts/build_vision_geometry.py
```

To regenerate the saved balanced calibration as well:

```bash
python scripts/build_vision_geometry.py --calibration-output config/camera_side_balanced_sim.json --position 0.8100330964481186 0.011323852328071121 0.4308761165792433 --look-at 0.282543 -0.150231 0.1225
```

### Publish and validate the rack pose in robot-base coordinates

```bash
# Balanced camera: full 6DOF pose publication and the agreed accuracy check.
python scripts/validate_rack_pose.py --cameras balanced --output-dir outputs/rack_pose_balanced_validation
# Paired comparison of original and balanced views, using the same seeded scenes.
python scripts/validate_rack_pose.py
# Different seed and five trials at every yaw.
python scripts/validate_rack_pose.py --cameras balanced --seed 1 --trials 5 --output-dir outputs/rack_pose_validation_seed1
```

The workflow uses the existing RGB estimator and the explicit transform framework:

```text
T_side_camera_from_rack = T_side_camera_from_tag @ inverse(T_rack_from_tag)
T_base_from_rack = T_base_from_side_camera @ T_side_camera_from_rack
T_base_from_tube_i = T_base_from_rack @ T_rack_from_tube_i
```

`publications/*.json` records observed RGB corners, raw per-tag pose branches, fixed tag mounts,
independent single-tag rack fits, the final joint rack pose, camera-to-base calibration, and all
four opening transforms. Tag poses reconstructed from the final fit are labeled separately and
are not treated as independent evidence. Matrices are authoritative; each final pose also has
translation in meters, quaternion **xyzw**, and axis directions in its parent frame. Roll, pitch,
yaw, and height are estimated freely; the result is never flattened to a bench plane.

The approved gate is in `config/rack_pose_validation.json`: **every opening must be within 5 mm
in robot-base coordinates AND full rack rotation error must be at most 2 degrees**. Origin error
alone is insufficient. Validation scores the actual published opening positions. Rejected,
ambiguous, and unavailable poses count as non-passing, not zero-error samples.

Publishing means writing local pose data; `publication_status: published` indicates an available
base pose, while `accuracy_status` remains **not_evaluated**. Only the separate post-prediction
evaluator can assign PASS/FAIL against ground truth. Missing extrinsics produce `camera_pose_only`
with no base transform; ambiguous/lost observations produce no final rack/opening pose. These
states must not be interpreted as permission to move. No robot motion is connected.

The default comparison writes `outputs/rack_pose_validation/summary.md`, `results.csv`, and
`evaluation_results.json`, plus raw/annotated camera images and publications. It tests eight yaws,
three trials each, and both cameras. Trial 0 is nominal; other trials vary placement, lighting,
appearance, fill and occupancy, add up to 3 degrees of roll/pitch, and lift the rack 10-15 mm for
static 6DOF stress images. This is not a physical placement trajectory. Camera intrinsics and
the true virtual mount stay fixed during each camera's experiment.

Two sensitivity cases reuse each exact RGB estimate but deliberately supply a **+10 mm base-X
camera translation error** or **+1 degree camera-Y rotation error**. They reveal base-position
errors that pixel reprojection cannot detect. These expected failures do not affect CLI exit
status. **Exit 1 means at least one nominal view failed or was unavailable**; all reports remain
available. `--no-sensitivity` omits those diagnostics; `--no-images` saves numerical reports only.

Current seed-0 results: balanced **24/24 pass**, worst opening error **4.24 mm**, worst orientation
error **0.70 degrees**; original **14/24 pass**, with two inconsistent fits rejected and eight
published poses outside tolerance. Seed 1 with five trials per yaw gives balanced **40/40 pass**,
worst opening error **4.10 mm**, worst orientation error **1.02 degrees**. Both deliberate
calibration errors fail every tested view. These sampled simulation results do not certify
physical calibration or arbitrary viewpoints. Single-tag fallback remains explicitly flagged.

For an existing image, publish without inventing a truth-based accuracy result:

```bash
python scripts/validate_rack_pose.py --image path/to/image.png --calibration path/to/matching_camera.json --output-dir outputs/rack_pose_image
```

Saved-image capture time is unknown (`timestamp_s: null`); simulation exposures use a process-local
monotonic timestamp. Physical camera calibration placeholders, active model files, tube occupancy,
and color assignment are unchanged. No physical calibration, hand-eye calibration, or hover motion
is performed by this workflow.

### Move from RGB rack localization to WORK (simulation)

This first motion milestone stops at a central WORK observation pose and saves wrist RGB.
It does not yet scan, identify the requested ring, approach a tube, or aspirate.
The rack is assumed level: motion retains the RGB-estimated XYZ and yaw, removes roll/pitch,
and keeps the pipette vertical. The original full pose estimate is saved for inspection.
The side camera stays at its scene-defined position and angle.

```bash
python scripts/move_to_work.py --seed 0 --color blue --output-dir outputs/work_seed_0
python scripts/move_to_work.py --seed 0 --color blue --viewer --output-dir outputs/work_seed_0_viewer
python scripts/move_to_work.py --seed 0 --color blue --plan-only --output-dir outputs/work_seed_0_plan
```

`--viewer` opens three resizable windows: the MuJoCo scene, a live side-camera
view with RGB-detected ArUco IDs and estimated rack/dish axes, and a live wrist-camera
RGB view. The camera windows refresh at 5 FPS by default; adjust with `--camera-fps 10`.
Live side-camera annotations are for inspection and do not replan the trajectory.
After motion stops at WORK, all three views stay open at the final state without
advancing physics. Press **Q** or **Esc** in either camera window, or close any of
the three windows, to exit. Closing during motion stops playback. Omit `--viewer`
to keep headless execution. The same windows also work with `--plan-only`.

`--color` records the later selection request only; every color uses the same rack-centered
WORK goal. The seed varies rack/dish XY and yaw, tube occupancy, colors and fill. Camera mounts,
lighting and material appearance stay fixed. Use a separate output directory for each run;
existing output files are not cleared.

Open `summary.md`, `side_estimated_frames.png`, `overview_after.png` and `wrist_work_rgb.png`
in that directory. `wrist_work_expected_openings.png` adds projections of the four **physical
opening frames** from the RGB rack estimate. These crosses are not detected ring centers and
do not establish occupancy or visibility. `rgb_estimates.json`, `joint_trajectory.json`,
`wrist_work_frames.json` and `result.json` contain poses, robot joints/timing, exposure-matched
wrist intrinsics/FK, tracking results and separate simulator-truth evaluation.

The current project commands MuJoCo joint-position actuators for `joint_1` through `joint_6`
using its Kinova-model FK/IK. It has no ROS controller or MoveIt connection.
[pymoveit2](https://github.com/AndrejOrsula/pymoveit2) is a ROS 2 MoveIt client;
[Kinova's ROS 2 stack](https://github.com/Kinovarobotics/ros2_kortex) includes a Gen3 Lite MoveIt
configuration. This milestone exports named/timed joint trajectory data as an integration point;
it does not claim that the JSON is a ROS message or that hardware execution is validated.

All settings are in [config/work_observation.json](config/work_observation.json); override with
`--config path/to/settings.json`. Defaults include:

| Setting | Default | Meaning |
|---|---:|---|
| `speed_multiplier` | 1.5 | Uniform speed scaling after base-profile retiming (50% faster) |
| `work_tip_clearance_m` | 0.060 | Tip height above estimated tube rim |
| `modeled_rim_above_rack_m` | 0.0015 | Provisional modeled lip height |
| `transit_lift_m` | 0.030 | Lift above the higher of start and WORK before lateral travel |
| `cartesian_speed_m_s` | 0.040 | Cartesian planning speed limit before joint retiming |
| `max_joint_velocity_rad_s` | 0.6 | Sampled joint velocity limit |
| `max_joint_acceleration_rad_s2` | 1.5 | Sampled joint acceleration limit |
| `ik_position_tolerance_m` | 0.00001 | Numerical IK convergence tolerance (not sensor accuracy) |
| `ik_rotation_tolerance_rad` | 0.0001 | Numerical IK angular convergence tolerance |
| `obstacle_padding_m` | 0.020 | Inflation of estimated rack/dish boxes |
| `max_estimated_rack_tilt_deg` | 5 | Reject estimates inconsistent with the level-rack assumption |
| `max_tracking_error_m` | 0.008 | Stop and hold on excessive TCP position tracking error |
| `max_tracking_orientation_error_deg` | 2 | Stop and hold on excessive orientation tracking error |
| `arrival_tolerance_m` | 0.002 | Arrival position error relative to the commanded WORK goal |
| `arrival_orientation_tolerance_deg` | 1 | Arrival orientation error relative to the commanded WORK goal |
| `scene_translation_xy_m` / `scene_yaw_deg` | 0.020 / 10 | Seeded placement ranges around scene defaults |

The speed, joint-velocity and acceleration values above define the base profile. The default
`speed_multiplier=1.5` compresses its timed trajectory to about two-thirds duration, with
effective joint limits of 0.9 rad/s and 3.375 rad/s²; motor/plunger rates remain independent.
Set the multiplier to 1.0 for the previous speed. Local rack-center-to-color and scan moves
travel laterally at the higher endpoint height and then descend, without the earlier extra
30 mm lift. Complete-path collision, IK and tracking checks remain active.

Small initial corrections between observed robot joints and the first IK target now receive
a smooth minimum-jerk blend. Previously a one-sample correction could make acceleration
retiming stretch an entire move by several times. Every blend is checked for <=0.2 mm
Cartesian deviation and passes the same collision and motion-limit checks as the rest of
the trajectory. Tighter IK convergence also reduces staircase artifacts; it does not imply
10 micrometer perception or robot accuracy.

Planning requires accepted RGB poses for **both rack and dish**, so an unreadable dish can
reject motion even when the rack is localized. There is no nominal-pose or truth fallback.
The entire lift/travel/descent path must pass IK, branch-continuity, joint retiming and sampled
collision checks before any motion. Collision checks use a private scene with all movable
fixture collision geometry replaced by padded RGB-estimated boxes, plus known robot/bench
geometry. Execution follows preplanned joints with position and orientation feedback.
These are sampled checks using the current model's collision masks, not continuous collision
certification. Camera/tool mounts remain simulation geometry; physical calibration is pending.

Seeds 0-4: three reached WORK (0, 1, 3), two rejected before motion because the dish had no
usable tag (2, 4). Completed runs had 0.535-0.584 mm arrival error to command, 0.073-0.079 degree
orientation error, no recorded collision events and no liquid transfer. Post-execution truth
scoring measured 57.3-58.4 mm tip clearance above the actual rim, versus 60 mm requested;
tracking accuracy is not rack-pose accuracy. The WORK/viewer tests include 19 focused WORK
and live-camera checks. Camera tests exercise RGB detection and display events with GUI calls
mocked; desktop window layout still needs an interactive check.

The observation pattern uses **stop-and-look** views: rack center, then rack-frame XY
offsets `(-20,-20), (+20,-20), (+20,+20), (-20,+20)` mm at the same 60 mm clearance. These offsets
are a project choice based on the 50 mm hole pitch. The optional color-alignment mode below
checks their reach/collision constraints before use. Capture only after settling, stop when a
stable requested ring is found, and reject after exhausting views. The WORK configuration's
`future_*` fields remain inactive; alignment uses its own configuration below.
[Cheng et al.'s active-vision work](https://proceedings.mlr.press/v87/cheng18a.html) supports
moving the camera to recover visibility under occlusion; it does not prescribe these offsets.
The [MoveIt waypoint example](https://moveit.picknik.ai/main/doc/examples/move_group_interface/move_group_interface_tutorial.html)
provides a future ROS implementation example for Cartesian waypoints, constraints and collision
objects. A continuous raster can follow once settled-image detection and safe discrete views work.

### Align over a requested tube color (simulation)

Add **`--align-color`** to continue from central WORK to the requested ring's centroid.
Without this flag the original WORK-only behavior remains unchanged.

```bash
python scripts/move_to_work.py --seed 40 --color blue --align-color --viewer --output-dir outputs/align_seed40_blue
python scripts/move_to_work.py --seed 40 --color red --align-color --output-dir outputs/align_seed40_red
```

This mode keeps the three-window viewer. The wrist window adds a cross at the last stable
RGB-estimated color target, projected using the current robot FK. The camera windows remain
open at the final pose; Q/Esc or closing a window exits. All saved measurements use the RGB
and camera/tool transforms from the same simulated exposure.

The test proceeds as follows:

1. Use side-camera RGB to estimate rack/dish poses and move to central WORK.
2. Wait for low joint velocity over a sustained dwell. Observe the requested color in three
   wrist RGB frames, 0.1 seconds apart. Try the center and up to four rack-corner offsets
   if no stable ring qualifies; unreachable/colliding scan poses are skipped before motion.
3. Reuse the shared HSV configuration, rectify the estimated rim plane, and fit the ring's
   geometric center. Diameter, circular shape, colored arc coverage and unfilled-interior
   checks reject blobs/strong occlusions. Visible liquid may color part of the bore.
   Multiple plausible same-color rings reject the task rather than choosing one.
4. Intersect the centroid's optical ray with the estimated horizontal rim plane. Use the
   exposure-matched wrist mount and robot FK to produce `T_base_from_centroid`,
   `T_wrist_camera_from_centroid` and `T_tcp_from_centroid`. Centroid axes are explicitly
   assigned from the rack, not measured from color. Opening geometry rejects unrelated
   clutter; the measured centroid is **not snapped** to a modeled slot.
5. Preflight and execute a vertical-tool hover **30 mm above the estimated rim** using the
   existing estimated-scene collision checks, joint limits and trajectory retiming. Re-observe
   the ring after settling and refine if necessary. Require lateral error <=2 mm to the fresh
   RGB-estimated centroid before reporting `aligned_over_color`. Stop without insertion or
   aspiration. The rack/dish must stay stationary during the episode.

Tune behavior in [config/color_alignment.json](config/color_alignment.json), supplied with
`--alignment-config`. It defines hover clearance, lateral tolerance, observation offsets,
stable-frame count/spread, settling thresholds, ring-shape gates and refinement limits.
`--hsv-config config/hsv_thin_rings.json` selects the same versioned HSV settings used by the
color-vision evaluator and tuning scripts. Motion limits/padding still come from
`--config config/work_observation.json`. Hover clearance must exceed obstacle padding plus
arrival tolerance. `--plan-only` cannot be combined with `--align-color`: color targeting needs
wrist images after the robot reaches WORK.

Open the run's `summary.md` and `alignment/*_centroid.png`. `alignment/color_alignment.json`
contains accepted/rejected observations, shape checks, pixel centers, reconstructed points,
named transforms, skipped scan poses, and executed motions. Each observation also has its raw
RGB image; each scan/hover has a saved named/timed joint trajectory. `result.json` separates
online results from `evaluation_only.color_target`, which compares the final tip against the
actual requested-color opening only after targeting completes. A passing estimated alignment
can still score `wrong_valid` against truth; that fails the command's evaluation exit code and
never causes truth-based correction. Physical tube identity/color/pose truth never selects a
target. The dish-readability rejection from the WORK stage still applies.

Simulation camera/tool mounts and the CAD-derived tube dimensions remain calibration/model
assumptions. The 30 mm clearance is relative to the estimated rim plane, so actual clearance
can differ. A successful simulation test does not perform physical calibration.

Validation of the final settings: all three colors passed for seeds 0 and 40, with no recorded
robot/self/tip collision events and no liquid transfer. Measured lateral errors to the actual
requested-color opening, computed only afterward, were:

| Seed | Red (mm) | Green (mm) | Blue (mm) |
|---|---:|---:|---:|
| 0 | 0.968 | 0.950 | 0.687 |
| 40 | 0.678 | 0.875 | 0.532 |

Actual tip clearance was 27.3-27.8 mm versus the estimated-plane command of 30 mm; this exposes
the remaining rack-height estimation error. These are six regression scenes, not a broad
randomized success-rate claim. Automated color-targeting coverage includes ray/plane and
transform calculations, measured-center/no-snap behavior, blob/ambiguity rejection, scan-on-missing
behavior, settling, seed-40 blue and seed-0 green targeting, and oracle-after-targeting order.
Native three-window layout and the new target overlay still need an interactive visual check.

### Aspirate, transfer and blow out using RGB targets (simulation)

Use **`--transfer`** to continue beyond color alignment. It automatically includes `--align-color`:

```bash
python scripts/move_to_work.py --seed 40 --color blue --transfer --viewer --output-dir outputs/rgb_transfer_seed40_blue
python scripts/move_to_work.py --seed 0 --color green --transfer --output-dir outputs/rgb_transfer_seed0_green
```

The sequence is central WORK -> wrist RGB color alignment -> fresh source-ring confirmation
-> press the pipette's volume stop in air -> vertical insertion -> aspiration motor command
-> vertical withdrawal -> fresh side-camera dish tag -> travel to a dish observation pose
-> closer wrist-camera dish tag refinement -> center over the dish -> vertical lowering
-> dispense/blowout -> withdraw with the plunger held down -> reset the plunger in air.
It finishes above the dish with the same three camera/viewer windows available for inspection.

**Adequate source fill is assumed**, as requested. There is no liquid-height perception,
depth input, or simulator-volume fallback in this control path. The modeled tip is 76 mm long,
including a 10 mm collar; the default insertion is its usable length minus 4 mm clearance,
or **62 mm below the RGB-estimated rim**. This is not a literal 76 mm insertion of the collar
and nozzle. Change the model/tool calibration and insertion limit for the final needle/tool.

The source XY/rim target comes from a fresh wrist RGB ring measurement and robot FK. The
coarse side-camera dish estimate is used only to approach for observation. Before descending,
the wrist camera must independently decode dish tag 14 and produce stable poses. This is
important because the distant side-camera tag can have centimeter-scale position/height
error despite decoding successfully. No nominal or actual dish pose replaces a failed fit.

Insertion planning uses the provided open rack/dish geometry, moved only by RGB estimates.
Original logical-tube colliders are disabled in the private planning model; four conservative
tube corridors are created from the fixed rack layout, with the selected corridor centered
on the measured ring. Runtime occupancy is not used. Vertical insertion/withdrawal retains
XY and heading, with separate lateral/orientation feedback limits. Every motion is fully
preflighted. A failure stops the sequence and holds; after aspiration this can leave liquid
in the tip rather than automatically dispensing outside a confirmed dish.

Settings are in [config/sensor_transfer.json](config/sensor_transfer.json), selected with
`--transfer-config`. Main defaults are:

| Setting | Default |
|---|---:|
| Commanded dose (`volume_ul`) | 1000 µL |
| Insertion below estimated rim | 62 mm |
| Tip height above wrist-estimated dish floor at blowout | 5 mm |
| Withdrawal clearance above container rim | 40 mm |
| Insertion / withdrawal base speeds | 25 / 40 mm/s |
| Aspiration release / blowout motor rates | 3 / 4 mm/s |

The base arm speeds receive the motion profile's 1.5× timing multiplier. Pipette motor rates
do not. `SimulatedPipetteActuator` in `pipette_sim/pipette_actuator.py` is an explicit placeholder
for the separate motor: it exposes `prepare(volume_ul)`, `aspirate()`, `blowout()`,
`reset_in_air()`, and encoder confirmation. The present dose/stroke mapping comes from the
provisional simulated 1000 µL pipette; the future motor driver and physical calibration are
**not integrated**. Online reports say **commanded volume**, not measured aspirated volume.

Open `summary.md` and `transfer/sensor_transfer.json` for phases, fresh source/dish RGB
observations, refined dish transforms, per-move trajectories and motor commands. The final
image is `overview_after.png`. Actual source correctness, aspirated/delivered amounts, residual
tip liquid, spills and contacts are read **only after the complete routine returns**, under
`evaluation_only`. `transfer_commands_completed` means the commanded sequence finished;
the separate oracle reports `correct_valid` or `wrong_valid`. Wrong-valid evaluation exits
nonzero and never triggers truth-based targeting or retries.

Validation: all three colors passed for seeds 0 and 40. Each run delivered the commanded
1000 µL to the dish, left 0 µL in the tip, and recorded zero wrong-source draws, spills and
robot/self/tip collision events. All **157 automated tests passed**, including guarded
RGB-only transfer (online container/volume truth access raises), motor cancellation, rejection
before aspiration when insertion preflight fails, four-slot collision layout independent of
occupancy, no-extra-lift paths and the 1.5× speed ratio. In seed 40 the initial WORK trajectory
changed from 27.94 s to 18.64 s; the local color-hover path adds 0 mm of upward transit lift.
These are six focused simulation cases, not a hardware or broad reliability claim.
See `outputs/rgb_transfer_validation/summary.md` after running the validation cases. The new
transfer sequence in the native three-window viewer still needs an interactive visual check.

Runtime optimization regression: the same six seed/color cases completed in **48.4-52.1 s
of simulation time**. Seed-40 blue improved from 130.7 s to 52.1 s. Headless wall times in the
test environment were 13.7-15.7 s; native-viewer time depends on CPU/GPU, camera refresh and
playback pacing, so these are not a guarantee for another computer. All cases retained
1000 µL delivery with no recorded spills/contacts. Source-alignment errors changed by less
than 0.015 mm relative to the previous runs; acceptance tolerances were not relaxed.

Use `--playback-speed 0 --camera-fps 3` to remove pacing and reduce live-window overhead.
OpenCV event processing and scene synchronization are throttled separately from physics;
on supported backends nonblocking key polling avoids a per-control-step desktop delay.
This affects preview cost only. Motor rates, settling checks, full-resolution perception,
20 ms control samples, and collision checks stay active. Increase actual arm speed with
`speed_multiplier` in the motion configuration only after validating tracking/delivery for
your scene; playback speed itself changes no physical simulation limits.

`result.json` now includes `timing.wall_time_to_result_s` and `timing.simulation_time_s`, and
viewer runs also record preview timing under `viewer_timing`. Final window inspection is
excluded. Each trajectory records planning time; execution records contain execution time.
The terminal prints these completion times before leaving the windows open for inspection.
Detailed regression outputs are in `outputs/transfer_runtime_validation/`.

## Webcam color-basins demo

`scripts/webcam_basin_demo.py` is a small real-camera prototype for the future perception path. It
identifies every sufficiently large **red**, **green**, and **blue** region in a laptop-webcam image
using HSV segmentation, draws a labelled bounding box around each region, and shows the currently
detected colors. Each label also displays an explainable 0--1 contour-quality confidence score
(larger, compact, fully visible regions score higher). It is intentionally separate from robot
control and can later be given frames from the simulator or a robot camera.

```bash
conda activate mujoco
pip install -r requirements.txt
python scripts/webcam_basin_demo.py
```

Press `q` or `Esc` to close the camera window. Use `--camera 1` to select another camera and
`--min-area 800` to ignore smaller colored objects (the default is 500 pixels). Built-in HSV ranges
are defined in `pipette_sim/basin_vision.py`; use `--hsv-config` to load alternative settings as
described below. This demo works with visibly colored test objects and does not require physical basins.

The reusable vision module exposes a low-level `BasinDetection` for HSV contours and a higher-level
`BasinObservation` carrying the source camera, capture timestamp, image position, confidence, and
future-facing tube/robot-position fields. This keeps image segmentation separate from calibration
and robot motion logic.

### Simulator camera-vision demo

Run the same HSV pipeline on a MuJoCo-rendered camera image (rather than a laptop webcam):

```bash
python scripts/sim_basin_vision_demo.py
python scripts/sim_basin_vision_demo.py --randomize --seed 0 --show
```

The default side-camera run saves `outputs/sim_basin_vision_side.png` with detection boxes and
confidence scores. Use `--camera wrist` to inspect the wrist view. MuJoCo renders RGB images while
OpenCV uses BGR, so the reusable `observe_rgb_frame()` adapter performs the required conversion.
For the uploaded 2x2 rack, the demo reports color detections and the known slot mapping separately,
and reports tube association as unavailable until its detections are connected to the standalone
ArUco slot projections above.
Simulator truth is printed for comparison and is not used as a perception prediction.

### Randomized vision evaluation

Measure detection and tube-association robustness over reproducible randomized scenes:

```bash
python scripts/evaluate_sim_vision.py --episodes 100 --seed 0
```

The evaluation saves `outputs/vision_eval_summary.md` and `outputs/vision_eval_results.csv`. It
distinguishes a correct mapping, a **safe invalid** result, and a **wrong valid** mapping. By
default, up to 20 annotated PNG/JSON failure pairs are saved in `outputs/vision_eval_failures/`.
Use `--no-save-failures` for a report-only run.

#### Side-camera rings after the rack replacement

The previous 20.5 mm lips appeared only about 13-16 pixels wide and 6-8 pixels high at 640x360.
Their colored borders could be just 1-2 pixels thick; 3x3 morphological opening erased them.
The current uploaded tubes have wider 35 mm lips and fully colored bodies. The thin-ring
configuration is retained for compatibility; rerun the evaluator for current measurements.

`evaluate_sim_vision.py` and `sim_basin_vision_demo.py` now default to
`config/hsv_thin_rings.json`: the same HSV ranges and 20-pixel contour cutoff as the baseline,
with `kernel_size: 1` to preserve thin borders. The historical `config/hsv_baseline.json` retains
its 3x3 cleanup for comparisons; passing it explicitly overrides the thin-ring default.

```bash
python scripts/evaluate_sim_vision.py --episodes 100 --seed 0 --output-dir outputs/ring_evaluation
python scripts/sim_basin_vision_demo.py --randomize --seed 0 --save outputs/side_rings.png
# Optional: larger rendered rings for easier inspection
python scripts/sim_basin_vision_demo.py --width 1280 --height 720 --save outputs/side_rings_large.png
```

The evaluator now reports **matched visible ring locations** separately from **tube assignment**.
It matches raw color detections to visible ring bounding boxes rendered from simulator geometry,
using same-color, one-to-one IoU >= 0.25. Geometry labels are used only after perception, for scoring.
White boxes in saved diagnostic PNGs show these evaluation labels; colored boxes show detections.
`vision_eval_summary.json` and extra CSV columns expose visible/matched rings and extra color regions.
Actual rim misses are also saved separately in `vision_ring_failures/` so they are not hidden by
the first 20 unsupported-mapping examples in `vision_eval_failures/`. The failure cap applies to
each directory; `--no-save-failures` disables both.

Tube assignment in this HSV evaluator remains **NOT AVAILABLE** for the 2x2 rack until image
rim/color detections are associated with the new ArUco-projected slots. An episode may detect all three rims and still have a
`safe_invalid` mapping classification. Conversely, detecting red/green/blue liquid elsewhere does
not count as detecting the rings. Disabling cleanup can also retain extra noise, liquid, and
background regions; a matched color region is not yet a verified ring or approved motion target.
On seeds 0-99 at 640x360, the thin-ring profile matched 299/300 visible rim locations compared
with 0/300 using the historical 3x3 cleanup. The remaining miss at seed 64 is a green ring merged
with a background color region; this needs spatial/ring constraints rather than restoring the
destructive cleanup. These measurements do not establish physical-camera performance.

### Running the vision tools

These are executable Python scripts, not standalone `.exe` applications. Run them from a terminal
in the repository root, with the project Python environment active and `requirements.txt` installed.
Use `python scripts/<script_name>.py --help` to see a tool's arguments. Camera windows and the
labeling editor need a desktop display; the recorded-image evaluator writes files without a window.

The workflow is: **capture images -> label rings and opening centers -> measure the baseline ->
propose/edit HSV settings -> compare validation results**. It measures whether a change helps before
using those settings for tube selection.

| Script in `scripts/` | Purpose | What to view |
|---|---|---|
| `webcam_basin_demo.py` | Live detection; optionally save raw frames with `s` | Camera window; captured `images/` and `manifest.json` |
| `sim_basin_vision_demo.py` | Inspect a single rendered camera view | Annotated PNG; optional `--show` window |
| `capture_sim_vision_dataset.py` | Capture varied wrist poses and side views with geometry labels | Dataset `previews/` and `coverage.md` |
| `annotate_vision_dataset.py` | Paint ring masks, set opening centers, and review labels | Interactive editor; masks and updated manifest |
| `merge_vision_datasets.py` | Combine sessions while checking split grouping | Combined dataset directory |
| `tune_vision_hsv.py` | Fit a candidate configuration from development labels | New HSV JSON; does not apply it automatically |
| `evaluate_vision_dataset.py` | Score labeled recorded images | Output `summary.md`, `summary.json`, `results.csv`, and failure PNG/JSON pairs |
| `evaluate_sim_vision.py` | Run the existing randomized side-camera mapping benchmark | Output `vision_eval_summary.md` and `vision_eval_results.csv` |

### Labeled-image validation and wrist observation poses

The same HSV settings work with the live demos, randomized evaluator, and a labeled-image
evaluator. The simulation tools default to `config/hsv_thin_rings.json`; the recorded-image evaluator
keeps `config/hsv_baseline.json` as its implicit historical baseline, so pass the thin-ring profile
explicitly when checking new rack captures. Both profiles have identical hue ranges. Configurations include
HSV intervals, the minimum contour area, and the morphology kernel size; reports identify the
effective configuration with a content hash. `--min-area` overrides the configuration when supplied.
The webcam keeps its historical 500-pixel default unless a configuration is supplied; simulation and
dataset evaluation default to 20 pixels. Compare runs using the same settings and image resolution.

The wrist camera **does not see every tube from the ready pose**. Dataset capture therefore varies
the robot pose around each tube using `config/wrist_capture_poses.json`. It checks IK convergence,
tip clearance, endpoint contacts, and which rings are actually visible. These are static simulation
captures using known geometry, not validated robot trajectories or perception-driven approaches.
Wrist evaluation expects only visible/partially visible rings; a requested ring outside the view is
reported as requiring another observation pose rather than a missed visible target.

Generate a small reproducible simulation pilot in a new directory:

```bash
python scripts/capture_sim_vision_dataset.py --output-dir outputs/datasets/pilot --scenes 3 --seed 0 --include-challenges
python scripts/annotate_vision_dataset.py outputs/datasets/pilot/manifest.json --include-labeled
python scripts/evaluate_vision_dataset.py outputs/datasets/pilot/manifest.json --split validation --hsv-config config/hsv_thin_rings.json --output-dir outputs/pilot_baseline
```

Each scene captures side/wrist ready views and four wrist observation variants for each of three
tubes. Optional challenge views remove the colored rings while retaining colored liquid as a
distractor. RGB images, visible ring masks, independently projected opening centers, camera/robot
poses, previews, `coverage.md`, and capture-failure reasons are saved. Simulator labels are marked
`generated` until reviewed; they never become perception inputs. Visibility labels are based on
full-scene versus isolated-ring segmentation renders and should be checked against the RGB images.

Capture real-camera images with `s`; `q` or Esc closes the window:

```bash
python scripts/webcam_basin_demo.py --capture-dir outputs/datasets/side_session_a --camera-role side --session-id session_a --scene-id arrangement_a --pose-id fixed_side --lighting overhead
python scripts/annotate_vision_dataset.py outputs/datasets/side_session_a/manifest.json
```

Use `--camera-role wrist`, a suitable `--camera` index, and a descriptive `--pose-id` for wrist
captures at different observation positions. Keep the same session/scene IDs across related views.
The webcam tool records frames only; robot pose changes are performed separately. Captured physical
frames remain `pending` and are excluded from evaluation until labeled. Record robot joint positions
in the metadata when available. Camera exposure/white-balance properties are saved where the backend
supports them; zero values may mean unsupported rather than a known setting.

The editor supports ring painting/erasing, separate opening-center points, rack boxes, and ignore
regions. Its controls and the dataset schema are in [the dataset guide](docs/vision_dataset.md).
Combine labeled sessions before evaluating or tuning:

```bash
python scripts/merge_vision_datasets.py outputs/datasets/side_session_a/manifest.json outputs/datasets/wrist_session_b/manifest.json --output-dir outputs/datasets/labeled
python scripts/tune_vision_hsv.py outputs/datasets/labeled/manifest.json --source physical --camera side --output-config outputs/hsv_side_candidate.json
python scripts/evaluate_vision_dataset.py outputs/datasets/labeled/manifest.json --split validation --hsv-config config/hsv_baseline.json --camera side --source physical --output-dir outputs/baseline_validation
python scripts/evaluate_vision_dataset.py outputs/datasets/labeled/manifest.json --split validation --hsv-config outputs/hsv_side_candidate.json --camera side --source physical --output-dir outputs/candidate_validation
python scripts/evaluate_sim_vision.py --episodes 100 --seed 0 --hsv-config config/hsv_thin_rings.json --output-dir outputs/simulation_regression
```

For a fair comparison, apply the same `--camera`/`--source` filters to both labeled evaluation runs.
Session/scene groups receive stable approximate 60/20/20 development/validation/test splits; with
few sessions, some splits may be empty. The tuner uses development images only, separately by
source and camera. It proposes positive-pixel percentile ranges; choose candidates using validation
results, then evaluate the selected configuration once on the held-out test set. It does not tune
minimum area, kernel size, rack detection, or ring geometry automatically.

Reports include per-color pixel precision/recall/IoU, one-to-one ring matches, misses and extra
detections, opening-center errors in pixels, requested-ring coverage, and the existing side-camera
mapping outcomes. Results are separated by simulation/physical source, camera, pose, and split.
Colored liquid and clutter count as extra pixels relative to the ring masks; HSV alone cannot
distinguish a ring from another object of the same color. Opening-center errors are reported with
ring recall so missed targets cannot improve the apparent localization score. Millimeter accuracy
and the pipette-axis target pixel require camera/tool calibration.

### How to tune HSV using the results

Open `config/hsv_baseline.json` to inspect the historical starting settings, or
`config/hsv_thin_rings.json` for the current simulation profile. Every interval has a `lower` and
`upper` triplet in **[H, S, V]** order. OpenCV hue runs from 0 to 179; saturation and brightness
run from 0 to 255. A pixel must satisfy all three bounds in at least one interval for that color.
Red crosses the hue wrap boundary, so the baseline uses two intervals near 0 and 179.

| Setting | Meaning | Tradeoff when changing it |
|---|---|---|
| H bounds | Accepted hues | Wider intervals may recover color variation but admit other colors |
| Minimum S | Required color saturation | Lower values may recover washed-out rings but admit neutral backgrounds |
| Minimum V | Required brightness | Lower values may recover shadows but admit dark background pixels |
| `min_area_px` | Minimum contour area after morphology | Higher values reject small regions but can discard distant or partial rings |
| `kernel_size` | Odd-sized morphology kernel; historical baseline 3, thin-ring profile 1 | Size 1 disables cleanup; larger kernels can remove noise but also erase thin rings or join nearby regions |

1. Review the labels first. A ring mask must preserve its hole and exclude the liquid. Keep the
   opening-center point independent of the detected contour centroid. Unlabeled physical frames
   are excluded from scoring.
2. Run a baseline evaluation on the validation split using the commands above. Open `summary.md`
   and the failure PNGs: white crosses are labeled opening centers, and white lines show matched
   centroid errors. The accompanying JSON identifies the source image and its metrics.
3. Generate a candidate with `tune_vision_hsv.py`, or save a separate copy of the baseline JSON and
   edit one setting at a time. Keep the original configuration for comparisons. The automatic tuner
   reads development images for the selected camera/source, discards very dark/low-saturation
   samples, and estimates 0.5th-99.5th percentile hue bounds with a 3-unit margin. It sets minimum
   S/V from the lower percentiles minus 20, with floors of 40/30, and retains upper S/V bounds of
   255. Red hue is unwrapped before fitting. Area and kernel settings come from `--base-config`.
4. Evaluate the candidate on the same validation split, source, camera, resolution, and matching
   settings as the baseline. Use a different `--output-dir` to preserve both reports. Only adopt a
   candidate when the relevant detection and localization results improve together.
5. Once a configuration is selected, evaluate it on the held-out `test` split. Use physical-camera
   images to select physical-camera settings; simulation results alone do not establish those values.

Use the failure pattern to decide what to change:

| Observed result | Next investigation |
|---|---|
| Thin ring disappears despite correct raw color | Check morphology first; a 3x3 opening can erase 1-2 pixel borders. Use the thin-ring profile or increase capture resolution |
| Ring pixels are missing from the raw HSV mask | Check H coverage and whether minimum S/V excludes the ring under that lighting |
| Background pixels are selected; pixel precision is low | Inspect which hues/brightness levels overlap; narrow the relevant bounds if possible |
| Many small extra detections | Check minimum area and morphology while preserving thin/distant rings |
| Liquid or same-color clutter is selected | Add rack-region or ring-geometry constraints; color thresholds alone cannot separate identical colors |
| Ring is matched but opening-center error is high | Inspect occlusion, merged contours, and center estimation; HSV adjustment may not solve the geometry |
| Requested ring is outside the wrist view | Use another observation pose; changing HSV cannot recover an unseen target |

Prioritize ring misses, extra detections, requested-ring coverage, and wrong-valid mappings together.
Read mean/p95 center errors alongside the number of matched/labeled centers: a configuration that
misses difficult rings can appear more accurate on its remaining matches. Pixel metrics describe
color segmentation relative to ring material; they do not by themselves prove correct tube selection.
Configuration hashes in the reports help confirm which settings were actually evaluated.

The initial wrist candidate matched the same 62/75 visible rings as the baseline but increased
extra detections from 29 to 55 on 26 simulated validation images. It was rejected despite a lower
mean matched center error. Hue/S/V thresholds remain unchanged; simulation now uses the separate
thin-ring morphology profile described above. See
[initial execution results](docs/vision_dataset.md#initial-execution-results) for details.

The historical 100-scene baseline in the roadmap is 70 correct / 30 invalid / 0 wrong-valid.
A rerun on OpenCV 5.0.0 and MuJoCo 3.17.0 produced 70 / 29 / 1, including a wrong-valid mapping
at seed 26; the original evaluator produced the same outcomes on that environment. Treat baseline
results as environment-dependent measurements. Current association is not ready to select an
aspiration target without further checks.

## The task

Three tubes in randomly selected slots of the four-hole rack hold **red, blue and green** liquid. The task names a color, and the
robot must move 1000 µL of that liquid into the dish, in three phases:

1. **Aspirate.** Go above the tube with the requested color and press the plunger to the first stop.
   Submerge below the predicted final liquid surface, then release the plunger slowly to draw the liquid.
2. **Transfer.** Lift out and carry the loaded tip along an arc to above the dish.
3. **Dispense.** Lower into the dish and press through to blow-out. Withdraw with the plunger held
   down, then release it and return to the ready pose.

The scripted controller (`pipette_sim/scripted.py`) reads which tube holds which color from the
simulator. The vision policy will only get the requested color. Training shuffles the tube colors
(see [Randomization](#randomization)), so the policy has to find the right tube in the camera images.

## The scene

The world frame is at the robot base. The bench top is at z = 0 and +x points forward. Units are
meters; liquid volumes are in µL.

| | |
|---|---|
| source | uploaded 100 x 100 x 185 mm four-hole rack with three 140 mm CAD tubes; one slot stays empty. Logical tube IDs map explicitly to physical slots. Default fill is 20 mL each. Entire tubes are opaque RGB, including their 35 mm retaining lips. Front-left, 0.32 m from the base. |
| destination | clear Petri dish, approximately 137.45 mm outside diameter and 14 mm total height; 0.5 mm wall. The retained assumed 3 mm floor gives 11 mm internal depth. Starts empty. Front-right, 0.32 m from the base; stations remain 0.30 m apart. |

### Petri-dish measurements and pose ambiguity

The dish uses the reported **17-inch outer circumference** (431.8 mm), giving an outer
diameter of approximately **137.45 mm**. Walls are **0.5 mm** thick. The reported 14 mm wall
height is interpreted as total outside bottom-to-rim height. **Floor thickness remains an
unmeasured 3 mm assumption**, leaving 11 mm modeled inside depth. If 14 mm is the height
above the inside floor, the overall height needs correction. Dimensions are recorded in
`config/labware_measurements.json`; visuals, collisions, capacity and planner bounds use
them through `pipette_sim/specs.py`. The decorative band stays inside the outer diameter.
The dish frame remains at the inside-floor center and tag 14 remains centered, facing up;
its body-frame Z=3.2 mm includes the existing 0.2 mm rendering offset.

For physical mounting, use [the white-edge mounting guide](docs/labware_mounting.txt).
Tag 12's top/right white gaps are **71 / 6.5 mm**; tag 13's are **70 / 5.7 mm**, using the
current **37.6 mm** tiles and facing each support upright. Their centers propagate into
simulation and physical transforms; simulation retains nominal 40 mm tiles. Tag 11 stays
on the back upper tab. For tag 14, center the tile on the inside floor: each white-edge
midpoint is **18.8 mm from the dish center**, or approximately **49.4 mm from the inner wall**
along a diameter. Keep its full 4.7 mm white buffer. Newly printed sizes must be measured.

Current measured-geometry checks: **202 tests run, 200 pass, 2 fail**. All configured tags
decode in inspection renders; edge-to-center geometry tests pass. Remaining failures are a
24.03 mm dish-origin error against a 20 mm test limit and the seed-40 transfer rejecting
inconsistent dish observations. No acceptance thresholds were relaxed. The full test log is
`outputs/labware_measurements_test_results.txt`; earlier benchmarks below remain historical.

**Pose ambiguity** means the marker ID has been decoded, but two different 3D poses place
its four corners at almost the same image pixels. A single small/distant flat marker can
have this property; [IPPE's documentation](https://github.com/tobycollins/IPPE) describes the
two candidate poses and why pixel fit alone may not distinguish them. Our policy rejects
when plausible poses disagree geometrically but have similar reprojection errors. Lower
walls can reduce occlusion/interference at the corners; they do not remove planar ambiguity
or guarantee metric pose accuracy. The ambiguity/reprojection limits have not been relaxed.

Historical 70 mm-diameter / 15 mm-height dish validation (predates the measured larger dish
and updated support mounts; rerun before using these results for the current model):

- Seed 300/red: the initial dish frame changed from `ambiguous` to `ok_single_tag`. The full
  transfer later rejected a 30.95 mm difference between side- and wrist-camera dish origins
  against the existing 30 mm consistency limit. No blind blowout was issued.
- Seed 0/green: the full transfer delivered 1000 µL with no recorded collisions or spills.
- Seed 40/blue: the side-camera dish pose is now ambiguous and rejects before motion.
- Full suite: 158 tests run, 153 pass, 3 fail and 2 error. The five failures/errors expose
  remaining dish-pose ambiguity/accuracy and downstream tests whose motion prerequisites
  consequently fail. They have not been skipped or weakened to hide the regression.

The wall-height change is not a complete dish-localization fix. Remaining work is to supply
additional pose information (for example an explicit bench-level dish constraint or another
usable view/marker arrangement), while preserving the separation from simulator truth.
Before/after images and run reports are in `outputs/dish_wall_height_change/`.

### Robot: Kinova Gen3 lite

- **Kinematics and limits:** the 6-DoF kinematics, joint limits and torque limits come from Kinova's
  `ros_kortex` description (`gen3_lite_macro.xacro`). The meshes are Kinova's (BSD-3, see
  `models/assets/gen3_lite/LICENSE`).
- **Inertias:** link masses are Kinova's. Centers of mass and inertias were recomputed from the
  meshes, because the URDF's inertial origins lie outside several links.
- **Actuators:** joint position actuators with gravity compensation, standing in for the real
  arm's internal controllers. Collision shapes are capsules; the meshes are visual only.
- **Ready pose:** keyframe `ready` is an elbow-up posture with the pipette vertical and the tip end
  at (0.30, 0, 0.25).

### Stock Gen3 lite two-finger gripper

The meshes, joint origins, inertias and mimic relations come from Kinova's `ros2_kortex`
hardware description, pinned in [the asset provenance](models/assets/gen3_lite_2f/README.md).
Four finger joints share one position actuator: the left bottom follows the right bottom;
both tip joints follow `-0.1 - 0.276 * driver`. The simulated driver range is 0–0.85 rad,
increasing toward closure. Position gains and damping are simulation settings, not a hardware
controller identification. The stock assembly has a modeled mass of 0.198 kg.

![Stock gripper holding the provisional tool](../media/stock_gripper.png)

The ready driver target is 0.6174 rad, giving about 42 mm between reference points on the pad
faces around the proxy's upper clamp. The pipette assembly has a fixed no-slip transform to the
flange while the fingers articulate. Opening the fingers does not release or drop the tool.
Finger/proxy-body contacts are excluded deliberately; gripper contacts with the environment,
arm, tip and camera are checked. Stock link collision meshes use convex hulls.

### Provisional pipette tool

The stock gripper holds the old clamp assembly with the pipette perpendicular to the flange
axis and 149 mm in front of the flange face. This is a placeholder grasp pending the custom CAD.
Positions below are along the pipette, measured down from the flange height:

| part | detail |
|---|---|
| linear actuator | above the pipette (−170 to −70 mm); its rod presses the plunger button |
| plunger | 10 mm to the first stop (1000 µL), 13 mm to blow-out; at most 10 mm/s (~1 mL/s) |
| manual 1000 µL pipette | handle held by two clamps; nozzle end at 203 mm (site `nozzle`) |
| tip | 1000 µL, 76 mm long, permanently attached; its end at 267 mm (site `tip_end`) is the point the controller steers |
| wrist camera | Intel RealSense D405 on the lower clamp, on the far side of the pipette from the flange. It looks down the pipette, tilted 10° toward it, so the tip end sits just below the image center. |
| mass | 0.331 kg for the external proxy assembly: plate, clamps, actuator, pipette, tip and D405; stock gripper mass is accounted for separately. Connar's exported 4.06 kg remains unverified. |

**Holding direction.** The arm holds the pipette from the side: the flange axis is horizontal and
tangential, so the wrist is on the pipette's right as seen from the front. This setup has at least
13° margin at the 13 checked working poses with the uploaded rack.

### Cameras

| camera | mount | spec | used by |
|---|---|---|---|
| `wrist` | D405 on the pipette clamp (see above) | 42×42×23 mm; FOV 87°×58° (`fovy=58` at 16:9); ideal range 7–50 cm | policy (RGB, optional depth) |
| `side` | Fixed at (0.85, −0.25, 0.45) at the front-right of the bench, looking at the workspace. It shows the rack and dish side by side; a camera directly to the side would line them up behind each other. | `fovy=45` | policy |
| `overview`, `top` | fixed | | documentation |

Updated camera views are generated in `outputs/view_*.png` by `scripts/check_scene.py`.

### Liquid model

MuJoCo does not simulate fluids. Instead, each tube, the dish and the tip track a volume and a color,
and the liquid is drawn as non-colliding shapes resized to match.

- **Aspirating:** releasing the plunger draws liquid only while the tip end is at least 0.5 mm below
  the surface. It can never draw more than the volume above the tip end; past that, it draws air.
- **Dispensing:** pressing the plunger pushes out liquid first. It lands in the container whose
  opening the tip end is inside, below the rim. Anywhere else it counts as a **spill**.
- **Plunger accounting:** liquid follows the actuator's commanded plunger position, not the simulated
  joint. Otherwise small joint vibrations during arm motion would "pump" liquid out.
- **Colors:** mixed liquids blend by volume.
- **Tube insertion limit:** the 76 mm pipette tip cannot safely reach the full 130 mm inner tube depth.
  Aspiration rejects fill levels requiring more than 66 mm insertion; randomized fills stay above
  that limit for a 1000 uL draw. Inner shape and capacity remain provisional.

`sim.events` counts what later rewards will need:
- volumes: aspirated, dispensed and spilled µL, and µL drawn from the wrong tube
- steps with the robot touching labware or the bench
- steps with unintended contacts between the arm, gripper and tool (self-collision)
- steps with the tip touching anything

### Collision groups (`contype` / `conaffinity`)

| bit | group | collides with |
|---|---|---|
| 1 | ENV: bench, rack, tubes, dish | ARM, TOOL, TIP, GRIPPER |
| 2 | ARM: robot links | ENV, TOOL, TIP, GRIPPER |
| 4 | TOOL: plate, actuator, pipette, clamps, camera | ENV, ARM, GRIPPER (except intentional grasp exclusions) |
| 8 | TIP | ENV, ARM, GRIPPER |
| 16 | GRIPPER: stock palm/fingers | ENV, ARM, TOOL, TIP |

Tube and dish walls are rings of thin boxes. That leaves the tops open, so the tip can go inside.

## Python API

```python
from pipette_sim.sim import PipetteSim
from pipette_sim.motion import MotionPrimitives
from pipette_sim import scripted
from pipette_sim.randomization import randomize
import numpy as np

sim = PipetteSim()                          # loads models/scene.xml, 20 ms control step
sim.reset(target_color="blue")              # logical tubes default to red, blue, green in slots 1,2,3
result = scripted.run_task(MotionPrimitives(sim), on_phase=print)   # 1 Aspirate, 2 Transfer, 3 Dispense
# {'color': 'blue', 'source': 'tube_2', 'aspirated_ul': 1000.0, 'dispensed_ul': 1000.0, ...}

rgb = sim.render("wrist", 224, 126)                # uint8 HxWx3
depth = sim.render("wrist", 224, 126, depth=True)  # float32 meters
state = sim.state()        # privileged: tube colors, target, source tube, volumes, tip, TCP, plunger

info = randomize(sim, np.random.default_rng(0))    # shuffled colors, random target, moved labware, ...
print(sim.tube_slots, sim.empty_slots)       # explicit logical tube -> physical slot assignment
sim.reset(active_slots=("slot_4", "slot_1", "slot_3"))  # choose slots for logical tubes 1,2,3
```

**Lower level:**
- `sim.set_arm_targets(q)`: 6 joint angles for the position actuators
- `sim.set_gripper(angle)`: independent stock gripper driver target in radians (0 open, 0.85 closed)
- `sim.set_plunger(m)`: plunger target in meters
- `sim.step()`: advance one control step
- `pipette_sim.ik.VerticalIK`: joint angles for a tip-end position with the pipette vertical

### Randomization

`randomize(sim, rng)` resets the scene and randomizes:
- three occupied holes and the logical-tube assignment within the four physical slots
- which tube holds which color, and the target color
- tube volumes (18–24 mL, within the modeled capacity and insertion limits)
- rack and dish poses (±2 cm, ±10°, never overlapping)
- material colors and lighting
- liquid colors (±0.04, so the three hues stay distinct)
- camera pose errors: ±2 mm / 1° on the wrist, ±2 cm / 2° on the side camera, plus ±1.5° FOV

## Verification (`scripts/check_scene.py`)

All 9 scene checks pass with the stock gripper and provisional held tool:

- **Payload and stability:** the tool is within payload, and the arm holds the ready pose with no
  contacts.
- **Reach:** all 13 working poses can be reached without collisions or self-collisions: above, at the
  surface and at the deepest safe insertion depth of each tube, and at the dish. Every one is at least 13° from all
  joint limits.
- **Each color:** the scripted task takes red, blue and green from the right tube. It moves exactly
  1000 µL into the dish with no spill and no contact of any kind, in about 46–47 s of simulated time
  per task.
- **Randomized scenes:** 20 scenes have no overlaps or contacts, and every tube and the dish can be
  reached. The scripted task succeeds in 6 of 6 scenes with shuffled slots/colors and moved labware.

`scripts/check_gripper.py` also passes 18 checks covering joint coupling, symmetric open/close
motion, independent actuator commands, fixed tool pose, settling and gripper collision reporting.
These checks validate the simulated mechanism; they do not establish a frictional grasp or the
custom tool's hardware feasibility. Performance is reported for the current machine in the report.
The uploaded-rack scene and all 18 gripper checks were rerun with MuJoCo 3.17.0.

Outputs:
- `outputs/check_report.md`: the report
- `outputs/task_demo.mp4`: all three colors, 2× speed, with phase labels
- images in `outputs/`

## Sim-to-real notes

**Hardware to build:**
- Connar's complete CAD, moving-part meshes, measured/estimated mass and stock-finger grasp geometry
- the separate pipette actuator/controller specification and measured stroke/volume calibration
- a wrist camera bracket and cable route (D435i recommended; camera replacement is pending)

The current 10/13 mm plunger stops are provisional. Measure the real stroke and update
`PLUNGER_FIRST_STOP` / `PLUNGER_BLOWOUT` in
`pipette_sim/specs.py`. Update the clamp and camera positions in `models/gen3_lite_pipette.xml` to
match what you build.

**Calibration:**
- wrist-camera intrinsics and hand-eye extrinsics
- the side-camera pose
- rack and dish positions in the robot base frame

**Control interface:** the Kortex API accepts joint-speed and Cartesian twist commands. The planned
policy action (tip velocity plus a plunger command) maps onto these. Kinova's ROS configuration
limits Cartesian speed to 0.3 m/s; the scripted motions use ≤ 0.15 m/s.

**Known simplifications:**
- no fluid dynamics: droplets, bubbles, meniscus, viscosity
- the plunger has no spring or force model
- depth is rendered ideal: the real D405 has noise, a 7 cm minimum range, and trouble with clear plastic
- transparent plastic and glass are approximated
- arm inertias are estimated

## Repository layout

```
models/
  gen3_lite_pipette.xml   robot + clamped pipette + actuator + D405 (hand-written)
  gen3_lite_gripper.xml   stock gripper subtree (included at the tool flange)
  scene.xml               full scene (GENERATED by scripts/build_scene.py)
  assets/gen3_lite/       Kinova meshes + license
  assets/gen3_lite_2f/    stock gripper meshes, MJCF includes, pinned source + license
pipette_sim/              simulation package (see its __init__ docstring)
scripts/                  build_scene.py, check_scene.py, view_scene.py
docs/                     README images
outputs/                  check results (git-ignored)
```

## Roadmap

1. **Task scene.** Stock gripper integrated; custom tool CAD and final wrist camera mount pending.
2. **Controller and scripted expert.** A Cartesian tip-velocity controller and the three-phase state
   machine. This is the control-code deliverable and the demo, and it records demonstrations.
3. **Learning environment.** A Gymnasium environment that runs many simulations in parallel.
   - Observations: wrist and side images, robot and plunger state, and the target color.
   - Actions: tip velocity and a plunger command.
   - Rewards: given per phase (aspirated, transferred, dispensed), with penalties for spills,
     collisions and drawing from the wrong tube.
4. **Policy training.** Behavior cloning from the demonstrations, then PPO fine-tuning. PPO's critic
   can use the simulator's true state.
5. **Sim-to-real on the Gen3 lite.**
