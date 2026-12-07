# ArUco and HSV Camera Calibration Team Runbook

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
