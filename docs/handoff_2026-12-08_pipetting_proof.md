# Living handover: autonomous pipetting proof

Updated 2026-12-09 for the requested side-camera recalibration. Keep this file current;
remove completed or superseded tasks and link detailed evidence instead of logs.

## Current session: full side-camera recalibration restart

Quick remaining-work checklist requested by the operator:
`docs/side_camera_next_steps.txt`. It covers stability, independent raised-point
X/Y checks, qualification and eventual installation/current-tool checks. No new
camera capture, robot command or calibration activation occurred while writing it.

Operator reports no camera-mount stability concern and lacks the materials for
the proposed raised-point X/Y check. On 2026-12-09 they chose to defer both checks
and continue with the reviewed model strictly as a coarse-localization candidate.
This is an operator scope decision, not measured stability or validated X/Y. The
newer candidate is `config/physical_calibration_side_20261209_reviewed_coarse_candidate.json`;
the active `config/physical_calibration.json` remains unchanged pending explicit
installation. Preserve the failed intrinsic result and require current tip/TCP
or observed alignment before any robot motion.

The labware preview originally rejected the retained failed intrinsic report.
`scripts/preview_physical_vision.py` now accepts an explicit `--diagnostic-only`
flag for this coarse-evaluation path. The default still rejects failed pixel
review; diagnostic outputs record `intrinsic_pixel_review_passed=false`,
`diagnostic_only=true` and `robot_motion_authorized=false` and display a warning.
The physical-camera calibration test module passes in the `kinova` environment.

First saved diagnostic labware continuation frame:
`outputs/side_labware_continuation_20261209_03/frame_00000.json`. IDs 11 and 13
were both decoded with zero cell errors and passed size/contrast/canonical checks,
but the rack result was `inconsistent_tags`; this was not a detection failure.
Their best individual solutions imply rack centers 11.47 mm apart while their
orientations differ only 2.14 degrees, so no joint solution met the unchanged
1.5 px rack reprojection gate. Reprocessing the raw frame with the older passing
intrinsics gives the same status. The same 11/13 pair passed in an earlier,
closer/larger-tag view at 0.988 px, so first retry by moving/rotating the rack—not
the camera—to make both tags larger and fully visible. No thresholds were changed.

Operator explicitly chose to redo BOTH intrinsics and extrinsics from scratch.
This supersedes the reuse-only/diagnostic capture sequence; preserve all earlier
images and reports, but do not keep that sequence as the immediate task.

InnoMaker U20CAM-1080P-S1, source **2**, DirectShow, raw **1920x1080 / 30 fps**.
Camera is on a tripod/stand on the wooden bench. Do not move camera/robot/plate
relative to one another after the final extrinsic capture. Keep the laptop clear
of the numbered plate holes. Unsupported white-balance-temperature/focus/zoom
readbacks are recorded by the shared adapter; focus is adjusted physically.

Focus assist finished. The first full-restart session `_01` contained zero
captured images when stopped for the requested UI improvements; it is preserved.
The operator explicitly requested instructions BOTH in chat and in the windows.

Current camera-only guided workflow (reopened at training, no repeated focus step):
`python scripts/calibration_workflow.py --setup side-innomaker --source 2 --measured-square-mm 28.2 --select-plate-roi --session-dir outputs/calibration_side_full_20261209_02`.
No `--intrinsics` is supplied: this is a fresh intrinsic and extrinsic calibration.

On-screen steps now explain actions, controls and what happens next:
- Focus full/detail views: working distance, lens adjustment only if needed,
  no photos saved there, Q finishes focus.
- Guided intrinsic capture: pick board up; keep backing flat; move across image,
  tilt about both axes, vary distance, hold still and S-save each different view.
  Counters guide 24 train + 8 NEW check poses; fitting starts automatically.
  Saved/rejected feedback is also displayed, rather than only printed in terminal.
- Plate capture: clear laptop/board/cables from numbered holes, keep camera/base
  fixed, let stand settle, S saves; next is region selection and annotation.
- Region/annotation windows: drag + Enter, metal-hole center ABOVE its written
  label; U/right-click undo, K skip, R zoom, F full image, S save after all prompts.
Display panels are separate from raw saved pixels; full camera frames and
original annotation coordinates are preserved. Regression checks: **41 passed**
(camera calibration, stationary workflow, hole annotation and plate stability).

Intrinsic capture COMPLETE: all **24 train + 8 check** images are saved under
`outputs/calibration_side_full_20261209_02/intrinsic_captures/`.
The fit has good position/tilt diversity but training RMS **0.5999 px** and check
RMS **0.6645 px**, so it FAILS the unchanged **0.5 px** pixel gate. The failed fit
is preserved in `intrinsic_fit/summary.json`; `intrinsics_candidate.json` was
intentionally not created. Do not retake or discard these 32 images by default.
A standard calibration-aware ChArUco interpolation diagnostic retained all
images/splits/original corner IDs and changed train/check RMS only to 0.5959 /
0.6598 px; it still fails. See `intrinsic_refinement_diagnostic.json`. No global
threshold, physical board dimension or original annotation was changed.

Diagnostic plate registration COMPLETE without overriding that failure, using
`python scripts/calibration_workflow.py --setup side-innomaker --source 2 --intrinsics outputs/calibration_side_full_20261209_02/intrinsic_fit/summary.json --diagnostic-only --select-plate-roi --session-dir outputs/calibration_side_full_20261209_02/diagnostic_registration_01`.
All 16 holes were annotated and the image SHA-256 verified. Plate-only review
PASSES the 2 mm target: held-out maximum **1.899 mm**, reprojection maximum
**1.485 px**. Its result is `diagnostic_registration_01/registration_candidate.json`.
The new mode keeps `intrinsic_pixel_review_passed=false`,
`passed_combined_review=false` and `robot_motion_authorized=false` even if the
plate-only fit passes; diagnostic mode can never produce combined approval.
Sixteen workflow/annotation tests passed, including that guard. Original pixel
gate and default normal workflow remain unchanged. This collects evidence for
the physical metric check, not a permission to activate a failed optical fit.
All existing active configurations remain unchanged; intrinsic review still
fails and the combined registration is not approved for activation.

Working-height check COMPLETE: four snapshots in
`outputs/side_full_working_height_20261209_01/`. Images show the board resting on
the bare rack top with the rack on wood. Printed-plane reference Z is
**175.5 mm = 185 - 12.5 + 3**. All four have 24 ChArUco corners and valid poses.
Nominal Z errors are **-1.52, -2.77, -1.77, -2.59 mm**: RMS **2.225 mm**,
maximum absolute **2.767 mm**. Reference height did NOT enter the camera/board
pose solve, no samples were removed, and all raw-image hashes were verified.
The board obscured plate holes (0/2/7/0 reliable tracks), so same-frame plate pose
and camera/base stability could not be independently verified in these captures.
Measurement/backing uncertainty was not supplied; this is nominal Z evidence,
not a guarantee of 3 mm absolute 3D accuracy. Independent X/Y remains unchecked.
See `summary.json` there and `config/side_camera_20261209_review_bundle.json`.

Recommendation for the proof: evaluate this as a coarse localization candidate,
using visual feedback/current tool calibration for final alignment. Strict
intrinsic review remains FAILED (0.6645 vs 0.5 px); original diagnostic artifacts
keep combined approval false. **No active calibration has been replaced.** Do not
describe the result as fully insertion-qualified or silently flip the pixel gate.
Next required qualification is independent X/Y/current-tip alignment and a
camera/base stability check with the plate visible; old rim-teach/preview data
must not simply be relabeled to match the new registration provenance.

`scripts/check_side_working_height.py` can repeat the diagnostic in a NEW output
directory; it saves two seconds after S and displays instructions/counts. Inputs
with a failed optical review require explicit diagnostic opt-in. Twenty-one
coordinate/workflow/tracking tests passed, including preservation of failed
optical status and proving predicted height is not clamped to the reference.

Known physical references, to reuse in the eventual working-height check:
- Rack flat top: **185 mm above table**; plate top: **12.5 mm above table**.
  Rack top base Z is **172.5 mm**; operator confirmed direct tabletop support.
- ChArUco backing is approximately **3 mm**, so its printed plane lying on the
  table is at base Z approximately **-9.5 mm**. Uncertainties were not supplied.
- Declared ChArUco square pitch: **28.2 mm**. The separate **28.2 mm rack-tag
  black-square size** was reconfirmed by the operator; do not conflate the two.
- Numbered plate coordinates/native base alignment remain in
  `config/physical_plate_frame.json` (native XY reversed from numbered grid).

Earlier evidence (not accepted for new robot motion):
- `config/physical_calibration_side_20261209_coarse_candidate.json`: plate check
  RMS 2.155 mm, max 3.034 mm; failed 2 mm target, passed original 5 mm / 3 px
  protocol. Multi-tag working-height estimates were 4.80-11.17 mm low.
- `outputs/side_working_height_check_20261209_01/height_validation.json` and
  `exploratory_refinement.json`: measured references and unpromoted fits.
- `outputs/side_board_height_check_20261209_01/board_height_review.json`: nine
  valid board snapshots, height RMS 6.69 mm with 3 mm backing accounted for.
  Plate pixels shifted coherently about 7-14 px between snapshots/reference;
  per-frame plate correction did not explain all remaining height error.
- `outputs/side_plate_stability_20261209_01/report.json`: automatic sample was
  inconclusive (29 samples, zero usable plate tracks; laptop occluded holes).
- `outputs/side_labware_check_20261209_02/tracking_snapshot_review.json`: nine
  rack/dish detections valid; single/multi-tag switching moved estimated rack
  origin by 1.13-6.45 mm within the same image. No full dropout was captured.

The default `config/physical_calibration.json` still has the OLD, STALE side-camera
pose. Do not use old WORK previews for motion or relabel their teach provenance.
No detector thresholds, tag sizes, camera intrinsics or active transforms were
changed to force previous checks to pass. Zoom annotation/workflow tests: 15
passed; plate-stability synthetic tests: 2 passed. New intrinsic/extrinsic results
and a fresh working-height check remain the next required validation.

## Engineering review findings (2026-12-09, recommendations, not yet adopted)

Offline code/doc review; no hardware, config or calibration was changed.
Step-by-step recovery plan with pass checks: [PROJECTJESUS.md](PROJECTJESUS.md).
Its Step −1 is a skeptical intake review of an expected new-code branch (not yet
fetched); no code from it runs on hardware before that review's verdict.
Read-only pivot solver ready, not yet run on hardware: `scripts/pivot_tcp_calibration.py`
(8 synthetic tests pass in `kinova`). The old teach predicts tip ≈ (0, +164, −30) mm in tool frame.
`scripts/preflight.py` (8 tests pass) needs `config/hardware_setup.json` (copy the example).
Live 12-09 camera-only run: InnoMaker found by name at index 2, opened 1920x1080 and
flagged the stale `side_source: 3`. The C920 was not connected; only COM4 (Intel AMT,
not the Nano) was present. Robot, pipette and tip checks are untested on hardware.
- No physical end-to-end run exists yet. Recommend a taught-waypoint baseline
  (rack in a fixed locating jig, jogged hover/insert poses, legacy motor cycle)
  before more perception work; it de-risks tip geometry, clearance and liquid.
- Kortex tool frame was never set to the tip (teach offset ~28 mm XY, 164 mm Z).
  Do a pivot (multi-orientation touch) TCP calibration, then set tool transform
  and payload mass/CoG in Kortex; this removes the fixed-orientation/J6 lock-in.
- Tolerances are not derived from an error budget (17 mm bore vs. tip OD). The
  0.5 px intrinsic gate and 1.5 mm WITHDRAW precision gate block progress while
  the 1 deg plate/base yaw bound (~8.7 mm at 0.5 m) and tip-in-holder slip dominate.
- Deployment preflight gaps: `config/proof_of_concept.json` has side_source 3 /
  wrist_source 2, but the side camera is now source 2; cameras are chosen by
  index; no startup check detects a moved camera (add a fixed bench fiducial);
  no tip-verification station; model checker relies on a guessed second env path.

## Objective and actual state

One working physical run: locate a movable rack, identify the requested color,
align the tip, insert 20 mm, aspirate and withdraw. Dish dispensing is outside
the immediate proof. Autonomous hardware insertion has **not** been achieved.

The latest hardware work reached joint-based start preparation, then encountered
a Cartesian J6 limit. The current wrist route keeps one taught tool orientation
and includes a roughly 76 mm optical-center/tip excursion. Its feasible rack
region was constrained to about base X=0.44-0.48 m, Y=-0.08 to -0.12 m. This is a
kinematic issue separate from the unproven load/sag hypothesis. Joint overheating
was reported earlier; follow the manufacturer's operating guidance on return.

No camera/robot was available during the December 8 offline review. The side
camera has since moved, as noted above; no active physical calibration has been
replaced during the new session. Current hardware execution code still
uses the **wrist** camera; overhead autonomous targeting is not integrated yet.

## Recommended setup, pending physical decision

Lighter rigid pipette fixture + stationary near-overhead RGB camera + existing
InnoMaker side view. Prefer the existing C920 for quickest migration; D435 RGB
is an optional alternative. Keep the pipette/actuation needed for aspiration.
Weigh the complete assembly and estimate its center of gravity before attributing
errors to payload. A new remote actuator transmission may add backlash.

Moving camera/tool mounts invalidates the affected wrist pixel map, camera/tip
hint, TCP/rim teach and role-specific HSV assumptions. Do not run the old wrist
proof with a relocated camera or remounted pipette.

## Current evidence

- Four saved wrist hand-eye sessions remain inconsistent: PARK mean translation
  8-22 mm; none demonstrates 2 mm / 0.3 degree consistency.
- Independent FK agrees with recorded robot poses within 0.08 mm. It shares the
  joint encoders and cannot rule out physical deflection.
- Intrinsics changes help some sessions but do not solve all. Gravity-associated
  residuals are predictive in only one of four sessions; payload is not proven
  to be the main cause. The `94pct` intrinsic filename refers to measured print
  size; provenance records a refit, not a simple focal-length scaling.
- Depth on clear tubes/liquid or metal is not a validated insertion measurement.
- The checked side-camera registration remains plate-plane evidence, not a
  general 3D/TCP accuracy guarantee. Old plate/base yaw uncertainty still applies.
- Calibration/geometry regression checks: 46 passed, including mocked RealSense
  device selection, RGB mode, photometry and cleanup; no connected D435 test.
- Broader proof regression: 75/76 passed. The current wrist rehearsal
  `test_moved_rack_and_shuffled_tubes_reach_requested_color` stopped on WITHDRAW:
  settled Z error 2.2 mm exceeded the 1.5 mm limit after two corrections. This
  simulated endpoint failure remains unresolved; no tolerances were relaxed.

Details: [setup decision and diagnosis](camera_setup_decision_2026-12-08.txt),
`outputs/hand_eye_diagnosis_03/report.json`.

## Calibration entry point (kinova environment, repository root)

No-hardware preview:

```powershell
python scripts/calibration_workflow.py --setup overhead-c920 --plan
```

When hardware is available, choose one:

```powershell
python scripts/calibration_workflow.py --setup overhead-c920 --source 2
python scripts/calibration_workflow.py --setup overhead-d435 --source auto
python scripts/calibration_workflow.py --setup side-innomaker --source 3
```

The wizard guides 24 train + 8 new check captures with S, fits intrinsics, then
captures/annotates the stationary plate and checks held-out points. It writes a
new candidate session and never modifies active robot calibration. Source indices
must be verified after reconnecting. D435 needs optional `requirements-realsense.txt`;
its SDK adapter has not been tried with a connected device. Serial/name identifies
D435 vs D435i; `MSIP-REM-CPU-D435C` is registered as D435.

`--intrinsics` skips recapture only with matching optics/mode; `--capture-dir`
reuses saved captures; `--plate-image` + `--clicks` replays registration offline.
`--focus` records a changed UVC focus in the session profile and requires a refit.
Wrist alternative: `--setup wrist-c920 --with-hand-eye` appends read-only paired
capture/evaluation; it requires the board fixed and the operator moving the arm.

## Unfinished actions

1. Choose/mount the lighter assembly and fixed camera; record mass, center of
   gravity, camera support and cable strain relief. If testing sag, compare the
   same poses under two loads with an independent stationary visual reference.
2. Run stationary calibration; validate independent targets at actual tube-rim
   height. Use height-aware rays, not a plate homography at a different height.
3. Establish the new tip/TCP relationship or independent visual tip feedback.
   Replan yaw and the full robot route; camera relocation alone does not remove
   joint limits or qualify physical collision geometry.
4. Add overhead observations to the shared proof supervisor, eliminating the
   wrist-center/offset excursion. Do not just rename a wrist profile.
5. Validate one aligned hover, then one dry insertion/withdrawal, then the water
   proof. Motor adapter/firmware mode must match the actual Nano.

## Operational references

- `scripts/run_pipetting_proof.py`, `pipette_sim/proof_hardware.py`: current wrist controller.
- `scripts/diagnose_wrist_hand_eye.py`: offline analysis; run in kinova/OpenCV 4.
- `pipette_sim/stationary_targeting.py`: fixed-camera, distortion-aware known-height geometry.
- `outputs/calibration_workflow_offline_side_01/registration_candidate.json`:
  saved-data wizard replay, held-out plate maximum 1.570 mm; not hardware validation.
- Side source 2 was probed December 9. C920 source is unconfirmed after USB
  changes (previously 2). Last known Nano CH340 COM6 and robot 192.168.1.10;
  reconfirm on return. Legacy powered servo bench cycle: 6.62 seconds.

## Branch handover

Branch: `Alec_RGBTest`, tracking `origin/Alec_RGBTest`. This handover is included
in the project checkpoint commit along with the pending hardware proof code,
calibration/configuration changes, overhead calibration option and tests.
Checkpoint checks parsed all 50 changed Python files and 24 JSON files, confirmed
the proof configuration's saved inputs are tracked, and verified the preview's
rim-teach SHA-256 matches the committed configuration bytes. Test outcomes and
the unresolved withdrawal failure are recorded above.

The checkpoint includes the saved preview and offset JSON required by
`config/proof_of_concept.json`, the latest hand-eye diagnosis report, checked
side-registration evidence and the offline calibration-workflow result. These
selected artifacts are tracked explicitly despite the general `outputs/` ignore.
They document earlier observations; they do not establish clearance for a new scene.

Raw `data/calibration/` captures and other generated outputs remain local under
the existing ignore rules; they are not transferred by a Git pull. Re-running the
saved-image diagnosis or original capture evaluation elsewhere requires copying
the relevant datasets separately. `tmp/` contains only local test scratch files.

On the other computer, fetch and pull `Alec_RGBTest` before continuing. Preserve
any local edits there, verify device sources/ports and follow the unfinished
actions above. The overhead setup remains a proposal with calibration software
prepared, while the current execution configuration still describes wrist vision.
