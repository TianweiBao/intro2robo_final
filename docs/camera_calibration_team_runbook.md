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

This section is for the **Logitech C920 fixed near overhead**, using
`config/camera_overhead_c920.json`. The older side/wrist instructions below are
separate reference procedures. If the C920 is still on the robot wrist, use the
wrist procedure and profile instead. Overhead robot targeting is not integrated;
this calibration workflow does not move the robot or replace active calibration.

### 1. Prepare the camera and board

- Secure the camera in its intended working position with cable strain relief.
- Mount the ChArUco sheet flat on rigid matte backing. Do not bend or curl it.
- Measure checkerboard square pitch in both directions. The current batch uses
  **28.2 mm** (nominal 50 mm scale bars measured 47 mm). Verify your actual print;
  the checkerboard square pitch is distinct from the smaller printed marker size.
  Reprint if horizontal and vertical scaling differ materially.
- Keep camera focus, zoom, resolution and mounting unchanged after calibration.
  Do not use the InnoMaker physical lens-rotation instructions on the C920.
- Close other applications using the camera.

### 2. Open the environment and check the live view

```powershell
cd C:\Users\conno\Downloads\robotics_final\intro2robo_final
conda activate mujoco
python scripts/capture_camera_calibration.py --profile config/camera_overhead_c920.json --source 0 --backend dshow --focus-assist
```

Source 0 previously returned a live 1280 x 720 DirectShow image with 24/24
corners and sharpness 590 (minimum 50). Confirm the feed is physically the C920
by waving in front of its lens; camera indices can change. Lock focus/zoom and
check sharp printed edges. Press **Q** to close both focus-assist windows and
wait for the PowerShell prompt before launching capture.

In the guided workflow, press **S** for 24 varied training views, then 8 new check views. Fitting runs
automatically; the next window captures the clear plate, then opens numbered-hole
annotation and fits/checks the fixed-camera registration. **K** skips a hidden
hole; **U** undoes; **S** saves annotation. Both fit/check groups need at least
four non-collinear visible points. Keep the final camera mounting/focus unchanged.
Add `--select-plate-roi` to magnify the plate before annotation: drag around the
plate and press **Enter**. During annotation, **R** selects a new magnified region
and **F** returns to the full image. Clicks are always saved in original image
coordinates; the raw camera image and intrinsic calibration are unchanged.

**Camera reopening update:** the adapter now avoids redundant driver setters,
cleans up initialization failures, waits briefly after release and retries empty
startup frames. Three actual source-0/DirectShow open/read/close probe processes
passed consecutively without USB reconnection. See
`outputs/camera_reopen_check_2026-12-08/report.json`. Long-term stability is not
yet established. Close other camera programs and do not launch a second check
while the first is still running. Saved overhead intrinsic and plate-registration
candidates now pass their reviews; elevated-target accuracy remains unresolved.

### 3. Capture and fit intrinsics

**Review finding:** the first 24 training images contained 576 detected corners,
all at X=253..806 in the 1280-pixel image. Plate/rack targets lie around
X=900..1018, outside that sampled area. Low held-out pixel RMS did not establish
working-region accuracy. Subpixel hole-center proposals and simpler distortion
models did not resolve elevated errors; they were rejected. Coverage is a
confirmed gap, not proof of the sole cause.

Use the measured **25.4 mm plate-grid candidate** and a new guided capture:

```powershell
python scripts/calibration_workflow.py --setup overhead-c920 --source 0 --backend dshow --grid-spec config/plate_grid_points_1inch_candidate.json --train-views 36 --check-views 12 --coverage-roi 860 160 1150 530
```

The 25.4 mm plate hole pitch is separate from the printed board's measured
28.2 mm checkerboard pitch. If your printed square pitch differs, append
`--measured-square-mm <actual pitch>`. Add `--plan` for a no-hardware preview.
Old datasets, active grid and hardware calibration remain untouched. Each run
writes a new candidate session under `outputs/`.

Keep the **camera fixed** and move the rigid board:

1. Press **S** for at least **36 varied training views**. Include left/center
   coverage, but deliberately place the board over the plate/rack on the RIGHT
   of the image too, varying height and tilt about both board axes.
2. The outlined working region is raw pixels X=860..1150, Y=160..530. Red crosses
   mark corners not yet enclosed by the collected training detections. Move
   detected checkerboard corners through and beyond those locations over
   multiple views. A single board pose need not cover the entire rectangle.
3. The training-corner coverage counter must reach **4/4**. The tool keeps saving
   training images beyond 36 if coverage is incomplete, and refuses fitting if
   you quit with the required region missing. This is a spatial-coverage check,
   not proof of metric accuracy or enough tilt at every location.
4. Keep the board itself flat; tilt the entire rigid board about 15-30 degrees,
   alternately lifting different edges. Hold still for each capture. At least
   12 detected corners and sharpness 50 are required; prefer all 24 and greater
   sharpness. Avoid glare, clipped patterns and near-identical frames.
5. After the tool announces training complete, collect **12 NEW check poses**,
   including multiple right-side working-region views and varied tilts.

Fitting runs automatically. Review training/check RMS (target <=0.5 px), then
follow the plate registration prompts below. Registration uses the explicitly
selected 25.4 mm grid and saves that provenance. Saved plate/base axis/origin
relationship is still inherited from `config/physical_plate_frame.json`; its
legacy plate dimensions are not used in the image solve and require coherent
migration before active hardware calibration changes.

Do not activate a new candidate solely because pixel or plate checks pass.
Repeat independent elevated checks with measured target-corner heights above
the PLATE TOP. Subtract 12.7 mm only when measuring from the TABLETOP. Verify
plumb alignment after moving the target and record reference uncertainty.

Review evidence: `outputs/overhead_annotation_review_2026-12-08_01/report.json`,
`plate_annotations.png`, `hole_crops.png`, `intrinsic_corner_coverage.png`.

**Latest completed capture:** 36/12 views passed (.2754/.3055 px RMS), with
working-region coverage complete. Intrinsics are saved under
`outputs/calibration_overhead-c920_20261209T005559638787Z/`. Camera reopening
failed after fit; do not repeat the capture. Offline reuse of the old plate
image/corrected clicks passes 1.718 mm, provided camera/plate/base stayed fixed:
`outputs/overhead_new_intrinsics_saved_plate_review_01/`. Saved elevated checks
still fail (~4.2-9.3 mm). New live metric checks are pending.

### 4. Register the fixed camera to the plate

After fitting, follow the wizard prompts:

1. Keep the camera fixed; the numbered plate stays fixed in its actual working
   position with its robot-base relationship checked.
2. Press **S** to capture a clear, unobstructed plate image.
3. Click the requested numbered-hole centers. **K** skips a hidden hole,
   **U** undoes, and **S** saves annotations.
4. Both fitting and independent check groups need at least four non-collinear
   visible points. Review the held-out plate registration result.

A plate-plane pass does not validate elevated tube positions. Independently
check targets at actual **tube-rim height**, using height-aware geometry. A
remounted pipette also needs new tip/TCP alignment, route/clearance review and
role-specific HSV checks before physical proof. Do not run the old wrist proof
with a relocated camera or remounted tool.

For current state and remaining work, see
[the living handover](handoff_2026-12-08_pipetting_proof.md).
Other wizard setups are `side-innomaker`, `overhead-d435` and `wrist-c920`;
they require their own matching camera, profile and calibration.

## Elevated rigid-board reference workflow (current next step)

Fresh new-calibration hole-1 plate baseline is .770 mm, but the 180 mm elevated
corner check is 6.523 mm. Do not activate insertion or fit a constant correction.
Use a rigid multipoint measured reference to review registration.

### A. Mount and capture identifiable board anchors

1. Secure the printed ChArUco board on rigid backing, face up, horizontally near
   rim height (about 180 mm above plate TOP). Check level and support all corners;
   the board must not sag or move while measuring. Keep camera/focus/zoom,
   robot base and plate fixed. Do not draw on the detected intersections.
2. Run from the project root in `mujoco`:

```powershell
python scripts/register_elevated_charuco.py --capture
```

3. The tool labels all 24 internal intersections. Anchor **0 is green**, and
   **23 is magenta**. These are checkerboard intersections, not paper or marker
   corners. Orient the whole board for visibility while preparing, then secure
   it. Require all 24 sharp corners visible and press **S** once to save.
4. The camera closes. Keep the board fixed. The output contains `raw.png`,
   `labeled.png`, `capture.json` and `reference_measurements.json` with blank
   measured values. Share the saved directory so the anchors can be reviewed
   before taking measurements.

### B. Easiest reference: backing corner plus parallel edge

User's chosen arrangement: brown backing corner near printed ID 0 plumb over
hole 1; its adjacent ~11.8-inch edge parallel to row 1..9. Keep it level and
rigid. Verify parallelism by equal perpendicular distances from the edge to the
1..9 row at two separated positions. Take a NEW labeled capture after arranging;
old images cannot be assigned a new physical pose.

New templates use `reference_mode: backing_corner_and_edge`. Confirm which way
the chosen edge extends from the hole-1 backing corner (`toward_1` or `toward_9`)
and which side holds the board interior (`toward_14_10` or `away_from_14_10`).
For each PRINTED intersection 0 and 23, measure two perpendicular distances on
the backing's top surface: along the reference edge from its origin, and inward
perpendicular to that edge. These surface distances replace the need to plumb
from internal printed intersections. Do not infer them from the camera or the
approximate 11.8-inch backing length. We will identify directions together from
the fresh labeled image before filling the template.

Measure top-surface heights above plate TOP at the anchors, check level across
the entire board, and record a realistic reference measurement uncertainty.
The tool checks anchor spacing against print geometry without changing scale.
The plate pitch is 25.4 mm; printed checkerboard pitch remains separately measured
28.2 mm. Old templates with two direct internal anchor/hole offsets still work.

If autofocus mismatch occurs, the adapter now attempts to restore requested
optics after first-frame driver startup, then reads three transition frames.
The saved/current readbacks must still match; no check is bypassed. This recovery
is offline-tested, and the current arrangement still needs a successful capture.

### C. Offline candidate fit and independent checks

```powershell
python scripts/register_elevated_charuco.py --solve outputs/<saved-board-session>/reference_measurements.json
```

This fixes the saved intrinsics and fits a candidate camera pose from original
plate FIT points plus 20 elevated board corners. Board corners **0,3,20,23**
and original plate CHECK points are excluded from fitting. Results include
per-point old/new errors. Excluded corner pixels still share physical anchor
uncertainty; they are not independent fixture metrology. A new physical target
at an independent known position is required after any successful candidate fit.
No active hardware calibration is edited and robot motion remains unauthorized.

Defaults use the latest 36/12 intrinsic candidate and corrected-grid saved plate
registration. `--capture --plan` is a no-hardware preview. The new workflow is
validated offline with synthetic geometry only; no physical elevated-board
capture or independently measured anchors have yet been obtained.

### Current measured-fixture result and next diagnostic

Current fixture capture: `outputs/elevated_board_20261209T014531815422Z/`.
Operator measurements are 0:(along67,inward75)mm, 23:(along152,inward218)mm,
height180mm, stated uncertainty ?1mm. Anchor distance differs from print by
1.922mm; no scale adjustment was made. Measured candidate is saved at
`outputs/elevated_board_measured_fit_01/registration_candidate.json`.
Elevated excluded-check max is1.072mm, but plate excluded-check max4.300mm;
combined review fails. This is a local diagnostic candidate, not accepted
hardware calibration. Exploratory intrinsic variants also failed combined gates.

For a fresh independent check, place a target corner plumb above hole9,
rigidly supported at180mm above plate TOP, preserving camera/plate/base:

```powershell
python scripts/check_overhead_height.py --intrinsics outputs/calibration_overhead-c920_20261209T005559638787Z/intrinsics_candidate.json --registration outputs/elevated_board_measured_fit_01/registration_candidate.json --hole 9 --height-mm 180 --diagnostic-candidate
```

S freezes, click exact target corner, S saves. The flag permits read-only
measurement of this unaccepted candidate only at its measured plane and records
the failed plate review; it does not permit robot motion. Fresh physical check above returned4.173mm (hole9/180mm), failing intended
~2mm alignment. Evidence: `outputs/overhead_height_check_20261209T020200555315Z/`.
Focal alternatives also failed4.249/5.005mm on the same observation. Do not
activate a candidate or fit an offset. Next improve the independent mechanical
reference using locating stops and known spacers; manual reference uncertainty
and camera errors are not yet separated.

## Hover height and flat-gripper update

The artificial50mm upper hover ceiling is removed. Existing higher Z is held;
minimum20mm and dynamic Z-drift protection remain. All targets use the fresh
physically level gripper orientation from teach. Re-teach with a level gripper
and record --confirm-gripper-flat; zero Euler angles are not assumed level.
User's reported "z height limit" still needs its exact clearance/error line if
it persists; native workspace/joint faults are not bypassed. Hardware unvalidated.

## Automatic supervised local XY hover execution (new)

Implemented `scripts/execute_overhead_hover.py`; see section5 of
[the hover trial guide](overhead_c920_hover_trial.txt). It uses live Kortex
feedback, new overhead calibration/preview, a fresh mount-specific tip teach,
native IK and live camera monitoring. Default is preflight/no movement;
--execute --confirm-route-clear and typed HOVER enable bounded local XY only.
Start manuallyat least20mm above rim and within30mm XY. No descent or insertion.
Missing SDK on this PC prevents physical testing; validation is offline only.
Do not reuse the old wrist proof route or teach after remounting.

## Portable outputs and manual movement test

Use [the overhead C920 hover trial instructions](overhead_c920_hover_trial.txt).
The stable bundle is `outputs/overhead_c920_hover_trial_2026-12-08/`; full latest
36/12 raw captures/fit reports are included in this checkpoint. Bundle status
retains failed metric review honestly. A fresh final-mount teach is required.
`python scripts/overhead_hover_trial.py status` checks bundled file hashes.
Manual Web App planning remains available; the separate automatic local XY
executor is now implemented but not physically tested. No insertion is supported. Actual installation/teach/movement are still pending.

## Requested supervised hover: current preparation

Camera candidate remains unaccepted for insertion. User reported17 mm tube
opening and3 mm tip, giving nominal7 mm radial clearance; this is not an error
bound or a check of TCP/robot alignment. First requested motion is a supervised
hover20 mm above the rim, followed by visual alignment inspection.

Prepare a read-only opening target (no robot connection):

```powershell
python scripts/preview_overhead_hover.py
```

Remove the calibration board, expose the intended rack/tube, keep camera/plate/
base fixed. S freezes; click opening CENTER; S saves preview.json and images.
The reported XYZ is a TIP target, not a tool-origin pose. Current TCP/fixed-angle
teach, route and hardware connection must be established separately. This PC
currently lacks kortex_api, and the old proof controller is wrist-specific.
The new preview has --plan and two offline tests; no live target preview or robot
hover has been validated yet. User confirms the pipette mount changed and is not installed yet. Install the final rigid assembly before a fresh tip/tool teach; old teach cannot be reused.

## Older side/wrist procedure reference

The remaining sections describe earlier configurations. Their device indices,
paths and camera roles are historical examples; use the overhead section above
for the current stationary C920 workflow.

Follow this runbook from the project root. Do not reuse an existing capture, report, or configuration path. Increment the run number instead.

This runbook uses:

- Logitech C920 at 1280 x 720 through Windows DirectShow.
- Current physical print batch: both nominal 50 mm scale bars measure 47 mm.
- Measured ChArUco square pitch: 28.2 mm.
- Measured rack/dish ArUco black square: 28.2 mm.
- Side camera for ArUco rack/dish geometry.
- Wrist camera for final tube-color HSV calibration.

## 1. Open the project environment

Open Anaconda Prompt or a PowerShell terminal where `conda` is available.

```powershell
$PROJECT_ROOT = "C:\Users\conno\Downloads\robotics_final\intro2robo_final"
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
$SIDE_PROFILE = "config/camera_side_c920.json"
$CHARUCO_SQUARE_MM = 28.2
$ARUCO_RUN = "02"
$ARUCO_CAPTURE = "data/calibration/side_c920_session_94pct_$ARUCO_RUN"
$SIDE_CALIBRATION = "config/camera_side_c920_physical_94pct_$ARUCO_RUN.json"
$ARUCO_REPORT = "outputs/calibration_side_c920_94pct_$ARUCO_RUN"
```

Current DirectShow device order on the lab computer:

| Index | Device |
|---:|---|
| 0 | Sharing Camera virtual device |
| 1 | Integrated computer camera |
| 2 | Logitech C920 |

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

## 4. Lock and verify C920 controls

Close Microsoft Teams and any application that may use a camera:

```powershell
Get-Process ms-teams -ErrorAction SilentlyContinue | Stop-Process -Force
```

Open the native C920 controls:

```powershell
$FFMPEG = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
& $FFMPEG -hide_banner -f dshow -show_video_device_dialog true -i "video=HD Pro Webcam C920" -t 1 -f null -
```

Set and record:

| Control | Required setting for the current C920 |
|---|---:|
| Focus Auto | Unchecked |
| Focus | 0 |
| White Balance Auto | Unchecked |
| White Balance | 2354 |
| Exposure Auto | Unchecked |
| Exposure | -7 |
| Resolution | 1280 x 720 |

Click Apply and OK. If FFmpeg keeps running, press `q`, then `Ctrl+C` if needed.

Confirm the side-camera profile contains the same values:

```powershell
Get-Content $SIDE_PROFILE
```

Probe the expected C920 index:

```powershell
python scripts/capture_camera_calibration.py --profile $SIDE_PROFILE --source $SIDE_CAMERA_INDEX --backend $BACKEND --probe
```

Expected output includes:

```text
Reported focus controls: {'autofocus': 2.0, 'focus': 0.0, 'zoom': 100.0}
Decoded BGR frame: [1280, 720] | logitech_c920_temporary_side | DSHOW
```

For DirectShow, autofocus value `2` is manual and value `1` is automatic.

If the camera cannot open:

1. Quit Teams completely.
2. Close every camera window.
3. Unplug the C920 for five seconds.
4. Reconnect it and wait ten seconds.
5. Retry the required capture command directly; do not run repeated probes.

# Part A. Side-camera ArUco calibration

## 5. Capture ChArUco training and check images

Keep the C920 stationary. Move the rigid board by hand.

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
$BOARD_CHECK = "data/calibration/side_c920_board_check_94pct_$ARUCO_RUN"
python scripts/preview_physical_vision.py --profile $SIDE_PROFILE --calibration $SIDE_CALIBRATION --source $SIDE_CAMERA_INDEX --backend $BACKEND --target board --output-dir $BOARD_CHECK
```

Hold the board at a representative distance and tilt. Press `S` once, then `Q`.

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
$LABWARE_CHECK = "data/calibration/side_c920_labware_check_$ARUCO_RUN"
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
$METRIC_REPORT = "outputs/side_c920_metric_validation_$ARUCO_RUN"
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
- Sharing Camera or the integrated webcam appears instead of the C920.
- Resolution is not 1280 x 720.
- Autofocus is automatic.
- White balance or exposure is automatic during HSV capture.
- The print measurement does not match the declared 28.2 mm square pitch.
- Training or held-out intrinsic RMS exceeds 0.5 px.
- Active calibration file is not created.
- Rack/dish pose is invalid or uses unexpected tag IDs.
- A validation or test image duplicates a development scene.
- Validation/test masks remain pending.
- HSV candidate is tuned after final-test inspection.
