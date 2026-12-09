# ArUco and HSV Camera Calibration Team Runbook

## Latest full-recalibration review

`outputs/calibration_side_full_20261209_02/`: 24 train + 8 check views captured.
Intrinsic RMS is 0.5999 / 0.6645 px: the existing 0.5 px criterion still FAILS.
The diagnostic plate registration in its `diagnostic_registration_01/` passes
the 2 mm plate check (max 1.899 mm; max reprojection 1.485 px).
Four independent nominal height checks at board-plane Z=175.5 mm give RMS
2.225 mm and max absolute 2.767 mm. See
`outputs/side_full_working_height_20261209_01/summary.json` and
`config/side_camera_20261209_review_bundle.json` for sources, hashes and limits.
These are coarse-candidate observations. X/Y at working height is not independently
validated, plate stability was obscured during the raised-board check, and the
new model has NOT replaced active configuration. Do not treat diagnostic mode
or these nominal Z errors as an override of failed optical review.

## December 9 side-camera registration

Same InnoMaker/lens, camera moved only; source is now **2**. New plate annotation
is `outputs/calibration_side-innomaker_20261209T060509083125Z/plate_clicks.json`.
The 8 held-out holes give RMS **2.155 mm**, maximum **3.034 mm**, maximum
reprojection **2.476 px**. This passes the original frozen 5 mm / 3 px protocol
in `outputs/side_plate_grid_extrinsic_20261209_01/` but fails the wizard's stricter
2 mm target. No labels, clicks, intrinsics or thresholds were adjusted to pass.

The separate `config/physical_calibration_side_20261209_coarse_candidate.json`
contains the new coarse pose. It has not replaced the active configuration and
needs a rack/rim-height check. The old active side-camera pose and the December 8
WORK instructions below are historical after this camera movement; do not run
old motion previews against the new scene or relabel their teach provenance.

## Current setup decision and shorter calibration workflow

Read [the living handover](handoff_2026-12-08_pipetting_proof.md) for the current
hardware state and unfinished actions. The older WORK procedure below remains
specific to the unchanged wrist/tool setup; it does not describe a completed
autonomous insertion. The latest route encountered a J6 limit.

For a new stationary overhead C920 setup, use one command from the project root
in the `kinova` environment:

```powershell
python scripts/calibration_workflow.py --setup overhead-c920 --source 2
```

Press **S** for 24 varied training views, then 8 new check views. Fitting runs
automatically; the next window captures the clear plate, then opens numbered-hole
annotation and fits/checks the fixed-camera registration. **K** skips a hidden
hole; **U** undoes; **S** saves annotation. Both fit/check groups need at least
four non-collinear visible points. Keep the final camera mounting/focus unchanged.
Add `--select-plate-roi` to magnify the plate before annotation: drag around the
plate and press **Enter**. During annotation, **R** selects a new magnified region
and **F** returns to the full image. Clicks are always saved in original image
coordinates; the raw camera image and intrinsic calibration are unchanged.

The same entry point supports `--setup side-innomaker --source 3`,
`--setup overhead-d435 --source auto` (optional RealSense SDK), and
`--setup wrist-c920 --source 2 --with-hand-eye`. Add `--plan` to inspect without
hardware. `--intrinsics <file>` skips intrinsic capture only for matching optics,
device/profile and mode. Source indices must be checked after USB reconnection.

Outputs are separate candidates. A plate-plane pass still needs an independent
check at tube-rim height, current tip/TCP alignment and an HSV review. Overhead
robot control is not integrated yet; do not run the wrist controller with a
relocated camera. See [the setup decision and offline diagnosis](camera_setup_decision_2026-12-08.txt)
for the evidence, camera comparison and limits.

## Existing wrist/side setup reference

Follow this runbook from the project root. Do not reuse an existing capture, report, or configuration path. Increment the run number instead.

This runbook uses:

- InnoMaker U20CAM-1080P-S1 side camera at 1920 x 1080, 30 fps, through Windows DirectShow.
- Logitech C920 wrist camera at 1280 x 720 through Windows DirectShow.
- Current physical print batch: both nominal 50 mm scale bars measure 47 mm.
- Measured ChArUco square pitch: 28.2 mm.
- Measured rack/dish ArUco black square: 28.2 mm.
- Side camera for ArUco rack/dish geometry.
- Wrist camera for final tube-color HSV calibration.

## Current physical WORK handoff (2026-12-08)

The plate was moved, so the side camera was registered again using
`data/calibration/side_plate_grid_marked_03/plate_grid_clicks.json`.
The operator confirmed native Kinova Base +X toward row 1..9 and +Y toward
label 9. These are the negative X and negative Y directions of the saved
numbered grid: `T_base_from_plate = diag(-1, -1, 1, 1)`.

Active registration is `config/physical_calibration.json`, sourced from
`outputs/side_plate_grid_extrinsic_04/result.json` and
`config/physical_plate_frame_02.json`. Held-out plate-plane error is RMS
1.040 mm, maximum 1.570 mm. This checks the plate plane; it does not establish
insertion accuracy at the elevated rack.

The saved paired rim photo and robot pose were reprocessed without repeating
the physical rim teach. Use `config/rack_work_red_01_candidate.json`; its
source is `outputs/rack_work_teach_recomputed_02/`. It assumes the same pipette
mount, fixed taught tool orientation, level rack and matching tube seating.
WORK places the tip nominally 10 mm above the rim plane at the rack center.
The 20 mm insertion target remains an offline proposal.

Next, return the rack to the side-camera view with at least two tags visible.
Close other applications holding that camera, then run from the project root:

```powershell
conda activate kinova
python scripts/preview_physical_work.py --source 3 --backend dshow
```

This preview has no robot connection. Check that the yellow `RACK CENTER`
cross lies at the physical rack center and labels 1..4 mark the openings.
The cross is on the rack plane, not the elevated tip. Keep the rack still and
press **S** to save the observation and proposed WORK tool coordinates;
**Q/Esc** exits. Output is a new `outputs/physical_work_preview_*/` directory.
Source indices can change after reconnecting USB devices; the current side
source is 3 and wrist source is 2.

After checking and saving the preview, the supervised physical WORK move is:

```powershell
python scripts/move_to_physical_work.py --preview outputs/physical_work_preview_20261208T160928297763Z/work_preview.json --source 3 --execute
```

That path is the checked preview from this session; use the newly saved path if
repeating the preview. Close other side-camera views first. Keep the rack fixed
and maintain the taught tool orientation. This command acquires fresh rack
observations, reads the robot's commanded and measured pose references, and
prints the route. Review clearance for the complete tool/camera assembly and
type **WORK** to start. Omitting `--execute` prints the route without motion.

The route lifts 20 mm above the higher of the current height and WORK, moves in
XY at that height, then lowers vertically to WORK. Each stage uses one finite
Cartesian action at 5 mm/s and waits up to 15 seconds for a quiet endpoint.
Targets remain anchored to the initial commanded/measured references; there
are no velocity pulses or endpoint retries. Settled endpoint tolerances are
1 mm XY and 0.75 mm Z. The local trial permits at most 150 mm XY and 50 mm
start-to-WORK height difference, with tool orientation within 1 degree of the
rim teach. Fresh side-camera checks stop the trial on observed rack movement
over 3 mm / 1.5 degrees, or loss of usable rack observations for a second.
Ctrl+C stops execution. The camera checks do not provide obstacle detection.

Multi-tag tracking is preferred. During the WORK move, a single unambiguous
tag (11 or 13 in the current checked preview) can also track the rack. Its
pose is compared with that same tag's solution in the saved preview image,
which anchors relative motion to the checked joint rack pose. This cancels the
roughly 9 mm single-versus-joint position discrepancy seen in this saved image;
it does not establish stand-alone single-tag positioning accuracy. When
starting on one tag, WORK retains the checked multi-tag preview coordinates.
The rack must remain at the checked location during this trial.

Single-tag tracking still requires an unambiguous valid estimate, reprojection
RMSE at most 1.5 px, sufficient image size (at least 4 px per cell), and agreement
with the anchored rack pose within the existing 3 mm / 1.5 degree limits. Tags
without a usable reference in the saved image are not accepted. Startup allows
five seconds for camera acquisition; tracking loss during a route still stops
after one second. Failure reports include the last pose status, rejected tags
and `last_side_raw.png` when a frame was received. Capturing a new preview or
rim teach still requires two tags.

After arrival, visually check actual tip clearance from the side. The first
hardware run must confirm the nominal 10 mm clearance; this command does not
scan, insert or actuate the pipette. Reports are saved under
`outputs/physical_work_move_*/report.json`.

If the side camera, robot base or plate moves again, repeat side-to-base
registration and recompute the rim teach before using this handoff.

## 1. Open the project environment

Open Anaconda Prompt or a PowerShell terminal where `conda` is available.

```powershell
$PROJECT_ROOT = "C:\Users\alecc\OneDrive - Duke University\Intro to Robotics\Final Project\intro2robo_final"
Set-Location -LiteralPath $PROJECT_ROOT
conda activate mujoco
python --version
```

Pass condition: `python --version` prints a Python version without an error.

## 2. Set run variables

Use a new run number whenever the listed output paths already exist.

```powershell
$BACKEND = "dshow"
$SIDE_CAMERA_INDEX = 2
$SIDE_PROFILE = "config/camera_side_innomaker_u20cam.json"
$CHARUCO_SQUARE_MM = 28.2
$ARUCO_RUN = "03"
$ARUCO_CAPTURE = "data/calibration/side_innomaker_session_94pct_$ARUCO_RUN"
$SIDE_CALIBRATION = "config/camera_side_innomaker_physical_94pct_$ARUCO_RUN.json"
$ARUCO_REPORT = "outputs/calibration_side_innomaker_94pct_$ARUCO_RUN"
```

Current DirectShow device order on the lab computer:

| Index | Device |
|---:|---|
| 0 | Sharing Camera virtual device |
| 1 | Integrated computer camera |
| 2 | Innomaker-U20CAM-1080p-S1 |

Device indices can change after reconnection. Always confirm the physical lens before collecting a new dataset.

## 3. Verify the printed calibration board

Open:

```text
aruco/calibration/charuco_us_letter_print.html
```

Print using US Letter, portrait, 100% or Actual Size, no Fit to Page, and no browser headers or footers. Mount the sheet flat on rigid matte backing.

Measure both nominal 50 mm scale bars.

Pass condition for the current batch:

- Horizontal bar: 47 mm.
- Vertical bar: 47 mm.
- Paper is flat, not curled, stretched, or warped.

Stop if X and Y measurements differ materially. A single scale correction cannot repair nonuniform printing.

## 4. Focus, lock, and verify the InnoMaker side camera

Close Microsoft Teams and any application that may use a camera:

```powershell
Get-Process ms-teams -ErrorAction SilentlyContinue | Stop-Process -Force
```

First run the live focus assistant. It saves no images and creates no dataset:

```powershell
python scripts/capture_camera_calibration.py --profile $SIDE_PROFILE --source $SIDE_CAMERA_INDEX --backend $BACKEND --focus-assist
```

Place the rigid ChArUco board motionless at the representative working distance so it fills 50-70% of the frame. Slowly rotate the threaded lens barrel until printed edges are crisp, at least 12 ChArUco corners are detected, and blur is at least 50; prefer a stable value well above 50. The second window is a 2x center detail view. UVC focus values of `-1` mean software focus is unsupported, not that the lens is already focused. If a locking screw or adhesive is present, loosen it correctly and do not force the barrel. Secure the lens after focusing; any later focus change invalidates the calibration.

The first diagnostic frame measured only 12.1 blur and was visibly defocused, so do not start dataset capture until this focus check passes.

Open the native InnoMaker controls after focusing:

```powershell
$FFMPEG = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
& $FFMPEG -hide_banner -f dshow -show_video_device_dialog true -i "video=Innomaker-U20CAM-1080p-S1" -t 1 -f null -
```

Set and record:

| Control | Initial InnoMaker setting |
|---|---:|
| Focus | Physical threaded lens; software control unsupported |
| White Balance Auto | Unchecked |
| White Balance | 4600 initially; tune away any green cast, then record the final value in the profile |
| Exposure | -6 initially; use enough diffuse light to keep the board sharp, then record the final value |
| Resolution/rate | 1920 x 1080 at 30 fps, MJPG requested |

Click Apply and OK. If FFmpeg keeps running, press `q`, then `Ctrl+C` if needed.

Confirm the side-camera profile contains the same values:

```powershell
Get-Content $SIDE_PROFILE
```

Probe the expected InnoMaker index:

```powershell
python scripts/capture_camera_calibration.py --profile $SIDE_PROFILE --source $SIDE_CAMERA_INDEX --backend $BACKEND --probe
```

Expected output includes:

```text
Reported focus controls: {'autofocus': -1.0, 'focus': -1.0, 'zoom': -1.0}
Decoded BGR frame: [1920, 1080] | innomaker_u20cam_1080p_s1_side | DSHOW
```

The current DirectShow backend may warn that FOURCC readback is YUY2 although MJPG was requested. The device enumerates MJPG 1920x1080 at 30 fps and the decoded frame/rate are correct; retain the warning and revalidate the enumerated mode on Ubuntu.

If the camera cannot open:

1. Quit Teams completely.
2. Close every camera window.
3. Unplug the InnoMaker for five seconds.
4. Reconnect it and wait ten seconds.
5. Retry the required capture command directly; do not run repeated probes.

# Part A. Side-camera ArUco calibration

## 5. Capture ChArUco training and check images

Keep the InnoMaker mount and focused lens stationary. Move the rigid board by hand.

The capture window scales the complete 1920 x 1080 stream into a 1280 x 720 desktop window. The yellow border represents the actual four image edges, and saved PNGs remain full resolution. Seeing the entire border confirms the GUI is not clipping the right or bottom of the camera image. The camera's 1280 x 960 mode has slightly more vertical but substantially less horizontal field of view; it is a different 4:3 crop and is not used by this profile.

```powershell
python scripts/capture_camera_calibration.py --profile $SIDE_PROFILE --source $SIDE_CAMERA_INDEX --backend $BACKEND --measured-square-mm $CHARUCO_SQUARE_MM --output-dir $ARUCO_CAPTURE
```

Capture controls:

| Key | Action |
|---|---|
| `C` | Save a training view |
| `V` | Save a held-out check view |
| `Q` or `Esc` | Finish |

Collect exactly this minimum-quality set:

- 25 to 40 training views; 32 is a good target.
- 8 to 10 check views; 8 is sufficient with 32 training views.
- Board at the image center, four image corners, and intermediate positions.
- Deliberately cover all nine cells of the on-screen 3x3 guide. Include several views centered in the rightmost column; a left-only dataset cannot constrain this wide-angle lens.
- In at least half of the training views, bring the board close enough that its detected-corner span is at least 0.40 in one image dimension; target roughly 40-70% of the frame while keeping the pattern visible.
- Close, medium, and far distances.
- Left/right out-of-plane tilt.
- Forward/backward out-of-plane tilt.
- Several in-plane rotations.

Before every `C` or `V`, verify the overlay:

- Status says `side ok`.
- Corner count is at least 12; prefer 24.
- Blur score is at least 50; prefer several hundred.
- The view is meaningfully different from earlier views.
- The board remains flat; tilt the backing, never bend the paper.
- The backing is genuinely rigid and planar. Do not flex cardboard while holding one corner; wide-angle calibration is sensitive to a warped target.

Do not use adjacent nearly identical frames as separate check views.

Press `Q` after the required counts are shown.

## 6. Fit camera intrinsics

```powershell
python scripts/calibrate_camera.py $ARUCO_CAPTURE --output-calibration $SIDE_CALIBRATION --output-dir $ARUCO_REPORT
```

Display the report:

```powershell
Get-Content "$ARUCO_REPORT/summary.md"
```

Required pass conditions:

- Train/check counts match the capture.
- Training RMS is no more than 0.5 px.
- Held-out RMS is no more than 0.5 px.
- `Pixel review: True`.
- Terminal prints `Calibration saved.`
- `$SIDE_CALIBRATION` exists.

Verify the file:

```powershell
Test-Path -LiteralPath $SIDE_CALIBRATION
```

Stop if any pass condition fails. Capture a new, more diverse dataset using a new run number. Do not relax the 0.5 px threshold to force a pass.

## 7. Check a live ChArUco board pose

```powershell
$BOARD_CHECK = "data/calibration/side_innomaker_board_check_94pct_$ARUCO_RUN"
python scripts/preview_physical_vision.py --profile $SIDE_PROFILE --calibration $SIDE_CALIBRATION --source $SIDE_CAMERA_INDEX --backend $BACKEND --target board --output-dir $BOARD_CHECK
```

Hold the board at a representative distance and tilt. Press `S` once, then `Q`.

The pose-preview window scales the complete annotated image to fit within 1280 x 720 while preserving its aspect ratio. A yellow border marks all four actual display edges. Saved raw frames remain the profile's full 1920 x 1080 resolution; the annotation panel may make the displayed composite taller than the raw camera frame.

Open the saved `frame_*.json` file and verify:

- `objects.board.valid` is `true`.
- `objects.board.reason` is `ok`.
- `board_observation.corner_count` is at least 12; prefer 24.
- `board_observation.blur_score` is at least 50.
- `objects.board.reprojection_rmse_px` is no more than 0.5 px for a clean full-board view.
- Estimated range agrees with an independent lens-center-to-pattern-center measurement within the measurement uncertainty.

Colored boxes in this preview come from the untuned HSV baseline. Ignore them during the ArUco check.

## 8. Check rack and dish tags

Current physical IDs:

| Object | Tag |
|---|---:|
| Rack front upper tab | 17 |
| Rack back upper tab | 11 |
| Rack left support | 12 |
| Rack right support | 13 |
| Dish inside-floor center | 14 |

Tag 10 is retired and must not be used in new rack data.

Remove the ChArUco board. Place the rack and dish in view.

```powershell
$LABWARE_CHECK = "data/calibration/side_innomaker_labware_check_$ARUCO_RUN"
python scripts/preview_physical_vision.py --profile $SIDE_PROFILE --calibration $SIDE_CALIBRATION --geometry config/object_frames_physical.json --source $SIDE_CAMERA_INDEX --backend $BACKEND --target labware --output-dir $LABWARE_CHECK
```

While the same preview remains open:

1. Orient the rack so tags 11 and 12 are visible. Press `S`.
2. Rotate the rack approximately 180 degrees so tags 17 and 13 are visible. Press `S`.
3. Keep dish tag 14 fully visible in at least one saved frame.
4. Press `Q`.

For each saved JSON, verify:

- `objects.rack.valid` is `true`.
- Rack reason is `ok_multi_tag` when two rack tags are visible.
- `labware.objects.rack.contributing_ids` contains the expected visible pair.
- `objects.rack.reprojection_rmse_px` is no more than 1.5 px.
- `objects.dish.valid` is `true` when tag 14 is visible.
- Dish reason is `ok_single_tag`.
- Dish contributing ID is 14.
- `objects.dish.reprojection_rmse_px` is no more than 1.5 px.
- Each readable tag has at least 3 pixels per cell and at least 60 grayscale levels of contrast.
- `canonical_cells_match` is `true`.

An `upright: false` readability result for tag 14 is allowed when the circular dish is rotated in the camera image. Tag 14's printed top defines dish +Y.

## 9. Optional measured-distance validation

Keep the camera fixed. Save board images at three independently measured ranges, such as approximately 0.4 m, 0.7 m, and 1.0 m. Measure from the optical center of the lens to the center of the patterned board area.

Copy the measurement template next to the saved images:

```powershell
Copy-Item config/camera_pose_measurements.example.json "$BOARD_CHECK/measurements.json"
```

Edit each case in `measurements.json` with the correct image path, target `board`, and independently measured `reference.range_m`. Never copy the program's predicted distance into the reference field.

Run:

```powershell
$METRIC_REPORT = "outputs/side_innomaker_metric_validation_$ARUCO_RUN"
python scripts/validate_camera_pose.py "$BOARD_CHECK/measurements.json" --profile $SIDE_PROFILE --calibration $SIDE_CALIBRATION --output-dir $METRIC_REPORT
```

Default pass threshold: absolute range error no more than 0.005 m. A tape measurement from the outside of the camera housing is not precise enough to claim a 5 mm optical-center check; record measurement uncertainty.

# Part B. Wrist-camera HSV color calibration

Run this part only with the final wrist camera, final resolution, final fixed controls, representative wrist viewing distance, and representative lighting. Do not use side-camera images to fit the wrist HSV configuration.

## 10. Set wrist-camera variables

Set the actual wrist camera index after visually confirming the lens.

```powershell
$WRIST_CAMERA_INDEX = 2
$WRIST_PROFILE = "config/camera_wrist_c920.json"
$HSV_RUN = "01"
$HSV_DEV = "data/calibration/hsv_wrist_c920_dev_$HSV_RUN"
$HSV_VAL = "data/calibration/hsv_wrist_c920_val_$HSV_RUN"
$HSV_TEST = "data/calibration/hsv_wrist_c920_test_$HSV_RUN"
$HSV_DATASET = "data/calibration/hsv_wrist_c920_dataset_$HSV_RUN"
$HSV_CANDIDATE = "config/hsv_wrist_c920_candidate_v1.json"
```

Before capture, update `config/camera_wrist_c920.json` so its `controls` values exactly match the manual values confirmed in the native driver dialog. For the currently tested C920, the locked values were:

```json
"controls": {
  "autofocus": 0,
  "focus": 0,
  "auto_white_balance": 0,
  "white_balance_temperature": 2354,
  "exposure": -7
}
```

If the final wrist lighting requires different manual values, record those values in the wrist profile before capturing any dataset images. Do not change them between development, validation, and test sessions.

## 11. Capture 24 development images

```powershell
python scripts/webcam_basin_demo.py --profile $WRIST_PROFILE --camera $WRIST_CAMERA_INDEX --backend $BACKEND --target-type tube_color_region --split development --session-id "wrist_c920_hsv_dev_$HSV_RUN" --scene-id "wrist_c920_hsv_dev_scene_$HSV_RUN" --lighting normal_workspace --capture-dir $HSV_DEV
```

Press `S` to save a raw image and `Q` to finish. Ignore current colored boxes; they are not labels.

Collect 24 development images:

| Scene type | Count |
|---|---:|
| All three tube colors, varied slots/pose | 6 |
| Two colors, covering all three color pairs | 6 |
| One tube, one color per scene | 3 |
| Empty rack with realistic colored clutter | 4 |
| Partial occlusion, shadow, edge, or difficult view | 5 |

Wait for a sharp frame before every `S`. Keep the camera and controls fixed. Rearrange the rack/tubes meaningfully between frames.

## 12. Capture 12 validation images

Close the development window. Reset the USB connection if DirectShow cannot reopen the camera.

```powershell
python scripts/webcam_basin_demo.py --profile $WRIST_PROFILE --camera $WRIST_CAMERA_INDEX --backend $BACKEND --target-type tube_color_region --split validation --session-id "wrist_c920_hsv_val_$HSV_RUN" --scene-id "wrist_c920_hsv_val_scene_$HSV_RUN" --lighting normal_workspace --capture-dir $HSV_VAL
```

Collect 12 new arrangements:

- 3 with all three colors.
- 3 with one- or two-color combinations.
- 3 empty-rack negatives.
- 3 difficult but realistic views.

Do not recreate development scenes. Do not tune using validation images.

## 13. Capture 10 final-test images

```powershell
python scripts/webcam_basin_demo.py --profile $WRIST_PROFILE --camera $WRIST_CAMERA_INDEX --backend $BACKEND --target-type tube_color_region --split test --session-id "wrist_c920_hsv_test_$HSV_RUN" --scene-id "wrist_c920_hsv_test_scene_$HSV_RUN" --lighting normal_workspace --capture-dir $HSV_TEST
```

Collect 10 genuinely new arrangements:

- 3 with all three colors.
- 3 with one- or two-color combinations.
- 2 empty-rack negatives.
- 2 difficult but realistic views.

Do not inspect or use test performance while selecting HSV values.

## 14. Merge and verify the dataset

```powershell
python scripts/merge_vision_datasets.py "$HSV_DEV/manifest.json" "$HSV_VAL/manifest.json" "$HSV_TEST/manifest.json" --output-dir $HSV_DATASET
```

Expected output:

```text
Merged 46 images into .../manifest.json
```

The merger must finish without split-leakage, shared-session, shared-scene, or duplicate-pixel errors.

## 15. Annotate all visible tube material

```powershell
python scripts/annotate_vision_dataset.py "$HSV_DATASET/manifest.json"
```

Controls:

| Key/action | Result |
|---|---|
| `1`, `2`, `3` | Select region 1, 2, or 3 |
| `K` | Cycle the selected region's true color |
| `G` | Start polygon mode |
| Left-click | Add polygon vertex |
| Right-click in polygon mode | Remove most recent vertex |
| Enter | Fill polygon |
| `M` | Return to mask paint/erase mode |
| Left-drag | Paint selected mask |
| Right-drag | Erase selected mask |
| `[` / `]` | Decrease/increase brush size |
| `X` | Clear selected mask and reset it to outside |
| `V` | Cycle visible, partial, occluded, outside, absent |
| `I` | Paint/erase genuinely ambiguous shared ignore pixels |
| `S` | Save reviewed image and advance |
| `N` | Skip without saving |
| `Q` | Quit; reviewed images remain saved |

Annotation requirements:

- Mask all visible colored tube body and wide-lip material.
- Include shaded colored material.
- Exclude rack plastic, holes, liquid, tags, background, and unrelated colored objects.
- Erase the center hole from a ring-shaped lip mask.
- Never paint material hidden behind the rack.
- Masks for separate regions must not overlap.
- `visible`: essentially all colored material is visible.
- `partial`: some material is visible and some is covered or outside the image.
- `occluded`: tube is present but no labelable colored material is visible.
- `outside`: tube is present but outside the camera frame.
- `absent`: that colored tube is not present in the scene.
- For an empty-rack frame, mark all three regions absent and press `S`.
- Review every validation and test image. Pending images are not scored.

To resume, rerun the same command; reviewed images are skipped. To revisit reviewed images, add `--include-labeled`.

## 16. Fit the initial HSV candidate

```powershell
python scripts/tune_vision_hsv.py "$HSV_DATASET/manifest.json" --source physical --camera wrist --interactive --output-config $HSV_CANDIDATE
```

Interactive controls:

| Key | Action |
|---|---|
| `1`, `2`, `3` | Select red, green, or blue controls |
| `N` / `P` | Next/previous development image |
| `S` | Save candidate configuration |
| `Q` or `Esc` | Cancel without saving |

Review many development views. Adjust hue, saturation, brightness, cleanup radius, and minimum area. Press `S` only after all three colors retain tube material without broadly accepting the background.

Required result:

- Terminal prints `Wrote candidate ...`.
- `$HSV_CANDIDATE` exists.
- Candidate metadata is bound to the wrist camera profile and `tube_color_region` target type.

## 17. Evaluate validation images

```powershell
$HSV_VALIDATION_REPORT = "outputs/hsv_wrist_validation_v1"
python scripts/evaluate_vision_dataset.py "$HSV_DATASET/manifest.json" --split validation --source physical --camera wrist --hsv-config $HSV_CANDIDATE --compare-config config/hsv_baseline.json --output-dir $HSV_VALIDATION_REPORT
```

Open:

```powershell
Get-Content "$HSV_VALIDATION_REPORT/summary.md"
```

Provisional team acceptance gates:

- Per-color pixel precision, recall, and F1 are each at least 0.85.
- Region precision and region recall are each at least 0.90.
- No empty-rack validation image contains an accepted false color region.
- Candidate meets or exceeds the baseline for all three colors.
- Failure images show no systematic missed tube material or background selection.

If validation fails, create version 2 without overwriting version 1:

```powershell
$HSV_CANDIDATE_V2 = "config/hsv_wrist_c920_candidate_v2.json"
python scripts/tune_vision_hsv.py "$HSV_DATASET/manifest.json" --source physical --camera wrist --base-config $HSV_CANDIDATE --adjust-only --interactive --output-config $HSV_CANDIDATE_V2
```

Re-evaluate version 2 into a new report directory. If validation has been repeatedly used for tuning, collect a fresh validation session before claiming generalization.

## 18. Evaluate the final test once

After freezing the selected candidate:

```powershell
$HSV_TEST_REPORT = "outputs/hsv_wrist_test_v1"
python scripts/evaluate_vision_dataset.py "$HSV_DATASET/manifest.json" --split test --source physical --camera wrist --hsv-config $HSV_CANDIDATE --compare-config config/hsv_baseline.json --output-dir $HSV_TEST_REPORT
Get-Content "$HSV_TEST_REPORT/summary.md"
```

Apply the same acceptance gates as validation. Do not tune after reading the final-test result. If any setting changes, the existing test set is no longer final; collect a new independent test session.

## 19. Required saved artifacts

Keep all of the following:

- ChArUco capture directory and manifest.
- Active intrinsic calibration JSON.
- Intrinsic calibration report directory.
- Saved board and labware check frames/JSON.
- Raw HSV development, validation, and test capture directories.
- Merged labeled HSV dataset and masks.
- Frozen HSV candidate JSON.
- Validation and final-test reports.
- Exact camera profile containing resolution and locked controls.

Do not overwrite previous runs. Do not mix images from different physical cameras, camera roles, resolutions, focus settings, exposure settings, white-balance settings, or print scales.

## 20. Stop conditions

Stop and correct the setup if any of the following occurs:

- Wrong physical camera appears.
- The side stream is not the InnoMaker at 1920 x 1080, or the wrist stream is not the C920 at 1280 x 720.
- Side-camera blur is below 50, fewer than 12 ChArUco corners are detected, or the board covers too little of the image.
- Saved board centers do not cover all nine guide cells, especially the rightmost column, or the dataset contains no close views with span at least 0.40.
- The InnoMaker lens barrel or mount moves after calibration.
- C920 wrist autofocus is automatic.
- White balance or exposure is automatic during HSV capture.
- The print measurement does not match the declared 28.2 mm square pitch.
- Training or held-out intrinsic RMS exceeds 0.5 px.
- Active calibration file is not created.
- Rack/dish pose is invalid or uses unexpected tag IDs.
- A validation or test image duplicates a development scene.
- Validation/test masks remain pending.
- HSV candidate is tuned after final-test inspection.
