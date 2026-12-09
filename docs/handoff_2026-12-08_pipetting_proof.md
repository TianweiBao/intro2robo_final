# Living handover: autonomous pipetting proof

Updated 2026-12-09 (America/New_York). Maintain current state, evidence and next
actions; distinguish offline work from physical validation.

**Branch note (2026-12-09):** branch `PROJECTJESUS` = Alec's side-camera session +
PROJECTJESUS tools + Connor's overhead C920 / supervised XY-hover commits (merged
from `origin/Alec_RGBTest` at 3424223). Connor is still committing to
`Alec_RGBTest`; merge his later commits in before executing the plan. The
PROJECTJESUS Step −1 intake review of the overhead execution code is STILL OWED
before any of it runs on hardware.

## Side-camera full recalibration restart (Alec)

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

## Current objective and physical state

User wants a supervised hover trial before deciding on dry insertion. Ultimate
proof: locate movable rack, select color, align tip, insert20mm, aspirate and
withdraw. Dish dispensing is outside scope. No autonomous hardware insertion
has succeeded, and no robot motion was sent during this session.

**Pipette mount changed; completed installation/new teach are not confirmed in
this checkout.** Last explicit mounting report was not installed; user now
reports a0.75mm Z-related stop from another controller/computer, but no report
or current command was supplied. Secure/confirm final assembly before teaching;
old fixed-orientation rim/TCP teach is invalid for it. User was instructed to connect via Kortex Web App (last known
192.168.1.10), use slow manual positioning in clear space, and initially leave
the downward tip beside the rack ~50mm above rims. Installation, connection and
new teach are pending; do not mark proposed mounts installed.

The side camera has moved since the active `physical_calibration.json` was made;
that file still holds the OLD, STALE side pose and has not been replaced.
Overhead C920 is physically in use, source0/DirectShow on this PC; confirm lens
identity after reconnecting. Keep camera/focus/zoom, metal plate and robot base
fixed. Execution controller remains WRIST-specific; do not run its old routes
with relocated camera/remounted tool. Local supervised overhead XY execution is now implemented; full proof-supervisor
integration, current TCP relation, live joint state and route review remain unfinished.

Reported tube opening17mm and tip3mm imply nominal7mm radial clearance. Tip
diameter at the rim intersection20mm from its end is not explicitly confirmed.
Observed camera error4.173mm is NOT a worst-case bound or combined TCP/robot
error. Hover approval does not establish insertion clearance.

## Portable C920 outputs and manual movement-test path

User requested finalized overhead outputs be pushed for movement testing.
Bundle: `outputs/overhead_c920_hover_trial_2026-12-08/` (byte-preserved latest
intrinsics, profile, portable measured registration, validation and hash manifest).
Stable trial config: `config/overhead_c920_hover_trial.json`. Full latest36/12
capture session INCLUDING all48 raw images and fit reports is now selected for
tracking; original older raw datasets remain local unless in artifact manifest.
Candidate still fails combined and independent metric gates; no false acceptance.

Complete manual trial instructions: [overhead hover trial](overhead_c920_hover_trial.txt).
`overhead_hover_trial.py status` verifies bundle; teach records NEW mount-specific
fixed-angle tip/tool relation from physically known reference + actual Web App
pose; plan checks fresh opening preview hashes, unchanged mount/orientation,
at least20mm current tip clearance and <=30mm local XY travel. It emits manual
Cartesian XY steps<=5mm with Z/orientation unchanged. The manual planner itself has no SDK/robot/motion calls. The separate optional
local XY executor is now available; neither path supports descent/insertion.
`preview_overhead_hover.py` now defaults to the stable bundle. Mount installation,
fresh teach, live tube preview and actual manual movement remain USER PHYSICAL
steps pending; do not mark any as completed. Local automatic XY hover execution is now implemented as described below;
physical execution is unvalidated. Three offline planner tests verify offset conversion and rejection
of stale mount/orientation, low clearance and far targets.

## Latest requested height/orientation tuning

User reports "z height limit", clarified as "0.75 mm Z drop", and requested
broad reductions. No execution reports are local. Repository search finds
0.75mm endpoint limits in LEGACY `move_to_physical_work.py` and
`dry_insert_kinova.py`, not the new overhead executor (2mm drift/1mm settled Z).
Likely runner/version mismatch, not established until exact command/log arrives.
Do not loosen or repurpose the old wrist/side controllers for the remounted tool.
New runner prints script identity and active limits and records them in reports.
A synthetic stable0.75mm Z-drop test completes successfully with existing
2mm drift/1mm settled-Z limits; no physical tolerance validation is claimed. Removed the
artificial50mm UPPER start-clearance ceiling from preview/manual planner/executor;
for XY-only movement the existing higher Z is preserved. Minimum20mm clearance,
2mm dynamic Z-drift stop,0.5degree level-reference guard, native limits and local
XY/speed bounds remain unchanged. This does not bypass native robot workspace
faults, and is not a blanket safety reduction.

Every commanded target now uses the fresh taught gripper Euler orientation,
not the potentially drifted current angles. Teaching must be done with gripper
physically level to table; --confirm-gripper-flat records that assertion, and
runtime typed HOVER confirms that reference. No arbitrary automatic leveling or
assumed zero Euler pose. Re-teach if physical orientation changes. Teach pose is
copied by value so later pose updates cannot mutate the orientation reference.
New tests exercise120mm clearance with Z held unchanged and exact taught-angle
commands. Stop report records observed Z/angle errors; initial measured/commanded
poses survive early failures. Live hardware tuning/validation remains pending.

## NEW requested overhead execution code

`scripts/execute_overhead_hover.py` now connects through Kortex, using the new
bundle-matched live opening preview and a NEW mount-specific fixed-angle tip
teach. Default is read-only camera/telemetry/native-IK preflight. --execute plus
--confirm-route-clear and typed HOVER enables short finite XY actions<=5mm at
2mm/s, holding current Z/orientation. User manually establishes start within30mm
XY andat least20mm above rim; no arbitrary start route, descent, insertion or motor
commands. Old wrist teach is rejected. Actual installation/teach remains pending.

Input guard verifies bundle/preview hashes, recalculated pixel target, live
capture age<=5min, matching intrinsics, rim within5mm of measured fixture plane,
mount identity, unchanged orientation and current measured/commanded consistency.
Native6-axis SINGLE_LEVEL_SERVOING required; no state/mode/fault changes.
Native IK checked before movement, rejecting branch changes>5deg per segment.
Local overhead feature motion/loss/occlusion and stale camera frames stop;
robot drift/endpoint error stops without corrective action. Neither image guard
nor endpoint IK is a full collision or hardware safety system. Full tool/cable
route requires operator review. Ctrl+C/Q stops, report logs every finite action.

Core: `pipette_sim/overhead_execution.py`, injected-I/O tests cover default/no
confirmation, command reference offsets, drift, abort, camera loss, bad endpoint,
IK failure, stale/tampered preview and image motion. Hardware SDK is ABSENT on
this PC, so validation is OFFLINE only and no robot motion was sent. Detailed
commands: [hover trial guide](overhead_c920_hover_trial.txt), section5. Fresh
preview required because capture timestamp/raw-image hash fields were added.
Trial config now advertises limited execution capability with hardware validation
false. Immutable calibration bundle validation remains a historical snapshot;
`overhead_hover_trial.py status` shows snapshot and CURRENT software separately.

## Environment and immediate commands

Repository root: `C:/Users/conno/Downloads/robotics_final/intro2robo_final`.
This PC has Conda base/mujoco, NOT kinova. `mujoco` has OpenCV5.1.0/NumPy/MuJoCo
but **no kortex_api**; no local SDK wheel found in repo. Web App does not require
Python SDK. Other last-reported connections: side source3, Nano CH340 COM6;
reconfirm all ports/IPs on return.

Prepared read-only selected-opening preview, no robot connection or actuation:

```powershell
conda activate mujoco
python scripts/preview_overhead_hover.py
```

Remove calibration backing from the rack view; expose the intended tube. S
freezes, click tube opening CENTER, S saves `outputs/overhead_hover_preview_*/`.
Default reported rim181.61mm and clearance20mm give estimated TIP hover Z201.61mm
above plate. Output is NOT a robot tool-origin command: target remains null,
execution readiness false. Live opening preview has not yet been captured.
Candidate fixture was measured at180mm; rim181.61mm is1.61mm outside that plane.

Next required: final mount installed, Web App/live arm state, fresh fixed-angle
tip/tool teach, read-only overhead opening preview, and reviewed local hover
route. Do not substitute old `config/rack_work_red_01_candidate.json` or run
`run_pipetting_proof.py --execute` for this overhead setup. Missing SDK and missing final-mount teach block physical execution on this PC;
local XY executor is implemented but untested on hardware.

## Actual dimensions and corrected plate grid

Rack and plate rest on same tabletop. User reports:
- Plate top .50in =12.70mm above table.
- Rack top7.25in =184.15mm above table.
- Tube rim .40in =10.16mm above rack; rim181.61mm above plate.
- Target test plane180mm above plate; a lower target measured105mm above TABLE
  was correctly converted to92.3mm above plate.
- Hole1->9 =8in =203.2mm; hole1->14 =2in =50.8mm.

Measured physical hole pitch is **25.4mm**, not legacy25mm. Separate candidate:
`config/plate_grid_points_1inch_candidate.json`. Active legacy grid/fixture and
hardware calibration remain unchanged. Saved plate/base axis/origin transform
is inherited; legacy fixture dimensions are not used in image solve and need
coherent migration before active hardware changes.

Printed ChArUco pitch remains separately declared28.2mm; verify actual print
in both axes. Plate pitch, checkerboard pitch and marker size are distinct.

## Latest intrinsics and plate evidence

NEW physical capture36 train/12 check:
`outputs/calibration_overhead-c920_20261209T005559638787Z/intrinsics_candidate.json`.
Training RMS .2754px, held-out .3055px: pixel review PASS. Training corner bounds
X104..1171,Y77..619; required working-region hull coverage passed physically.
Original24/8 capture had no training corners right ofX806 while working targets
wereX900..1018; coverage was a confirmed gap, not the sole cause of error.

Offline re-registration with new intrinsics, preserved plate image/corrected
25.4mm clicks passes held-out max1.718mm:
`outputs/overhead_new_intrinsics_saved_plate_review_01/registration_candidate.json`.
User confirmed camera/plate/base unchanged. Fresh physical hole1 baseline at
height0: .770mm, signed[+.698,-.326]mm; fresh elevated hole1 at180mm:6.523mm,
signed[+4.761,+4.459]mm. Sources:
`outputs/overhead_height_check_20261209T011033159542Z/` and
`outputs/overhead_height_check_20261209T011331211402Z/`.
Local fit-hole agreement is not independent working-height acceptance.

Original intrinsics, raw plate reference/clicks, corrected-grid replay and
annotation/model diagnostics are preserved. See
`outputs/overhead_grid_1inch_candidate_2026-12-08/`,
`outputs/overhead_annotation_review_2026-12-08_01/`,
`outputs/overhead_height_diagnosis_2026-12-08/`.
Dark-core centroid proposals, simpler distortion models and earlier loose
single-corner refits did not resolve elevated error; none was activated.

## Rigid elevated board: measured fit and FAILED independent validation

Current measured fixture capture:
`outputs/elevated_board_20261209T014531815422Z/` (24/24 corners, sharpness487).
Brown backing corner near ID0 plumb over hole1; adjacent edge parallel to1..9
row toward9, board interior away from14/10. Earlier inconsistent second-corner
grid reference was discarded. Measurements on backing surface:

| Printed ID | Top edge toward bottom | Right edge toward left |
|---|---:|---:|
| 0 |67mm|75mm|
|23|152mm|218mm|

User confirmed180mm above plate and ?1mm ruler uncertainty. Entered confirmed
setup flags in reference_measurements.json. Anchor separation166.355mm vs print
164.433mm differs1.922mm, near the2mm consistency limit. No print scale changed.

OFFLINE fixed-intrinsics noncoplanar fit:
`outputs/elevated_board_measured_fit_01/registration_candidate.json`.
Fits plate FIT points +20 board corners; excludes board0/3/20/23 and plate CHECK
points. Elevated excluded-check max4.989->1.072mm, plate1.718->4.300mm;
combined review FAILS. Focal-only variant .811/3.213mm and focal+principal
variant .550/3.583mm also fail combined gates; variants are separate/unaccepted.

FRESH physical held-out corner above hole9/180mm with fixed-intrinsics candidate:
**4.173mm XY error**, signed[+1.903,+3.714]mm. Source:
`outputs/overhead_height_check_20261209T020200555315Z/` (raw/clicked/report).
Preexisting focal variants give4.249/5.005mm on same observation. No candidate
is accepted for insertion or general robot targeting. Board check pixels share
noisy physical anchors; low residuals did not certify fresh positioning accuracy.
No offset was fitted to cancel the independent error.

`check_overhead_height.py --diagnostic-candidate` permits READ-ONLY checks of an
unaccepted measured candidate at EXACT measured plane; records failed plate
review and never authorizes motion. `register_elevated_charuco.py --capture`
labels anchors and writes blank references; --solve checks measured spacing/
level/provenance and creates candidates only. Detailed procedures and commands:
[team runbook](camera_calibration_team_runbook.md).

## Camera/software validation and checkpoint

Camera reopening was intermittently unreliable. Adapter now avoids redundant
setters, cleans up initialization errors, closes idempotently, waits300ms after
release, retries empty STARTUP samples only, and rechecks requested optics after
first frame. Known mismatches are reapplied once; three transition frames are
discarded; calibration-match checks remain. DSHOW autofocus2 means manual;
errors report actual/saved readbacks. Frozen capture frames are copied.

ACTUAL hardware: three separate-process open/read/close probes succeeded without
USB reconnection; later user captures/checks succeeded, but intervening failures
also occurred. Long-term reliability is NOT established. YUY2 readback vs MJPG
request remains an unverified transport-mode warning. No device reset or process
kill was performed. Evidence: `outputs/camera_reopen_check_2026-12-08/report.json`.

OFFLINE:65 targeted tests pass (29 camera,11 workflow,5 elevated fixture,
3 hover-preview,2 repository-artifact path,3 manual-hover trial,12 overhead-execution tests). Corrected-grid saved-image
wizard replay and new capture/hover --plan pass. No physical hover was executed.
Recorded repository paths are resolved in current checkout without rewriting
original metadata or hashes, supporting transfer to another computer.

```powershell
python -m unittest discover -s tests -p test_physical_camera_calibration.py -q
python -m unittest discover -s tests -p test_stationary_calibration_workflow.py -q
python -m unittest discover -s tests -p test_elevated_board.py -q
python -m unittest discover -s tests -p test_overhead_hover_preview.py -q
python -m unittest discover -s tests -p test_artifact_paths.py -q
python -m unittest discover -s tests -p test_overhead_execution.py -q
```

Branch checkpoint: `origin/Alec_RGBTest`. Full overhead session/bundle and
manual-hover workflow checkpoint `0f48a5f` was pushed successfully, including
all48 latest calibration images and fit reports. User explicitly authorized
calibration images/hardware evidence to this repository. The subsequent local XY
executor is implemented and65 targeted tests pass;
48/48 staged image hashes and all bundle hashes matched before commit.
Installation, teach and physical movement remain pending, not validated.

Selected saved calibration inputs, JSON
reports, board measurements and key PNG evidence are explicitly tracked via
[artifact manifest](checkpoint_2026-12-08_overhead_artifacts.txt), despite general
outputs ignore. The latest36/12 intrinsic images ARE now tracked for the requested transfer.
Older raw intrinsic images, older check PNGs, and `data/calibration/` remain
LOCAL/ignored unless named in the artifact manifest; a pull does not transfer them. Copy raw
datasets separately to reproduce original-image fitting/review. Existing datasets
and active hardware configuration were preserved; keep artifacts within repo.

## Remaining robot/tool work and prior evidence

After securing mount and establishing new TCP/fixed-angle relation: review full
joint/tool/cable sweep, implement overhead observations in proof supervisor,
validate supervised hover, inspect/correct alignment, then one dry insertion/
withdrawal only if physically cleared. Motor adapter must match actual Nano
firmware before any water test. No aspiration volume measurement exists.

Earlier wrist route hit J6 limit with ~76mm camera/tip excursion; feasible rack
region was X.44-.48m,Y-.08 to-.12m. Camera relocation alone does not fix joint
limits. Joint heating was reported; follow manufacturer operating guidance.
Hand-eye PARK residuals8-22mm across four saved sessions do not establish
2mm/.3degree accuracy. Encoder-based FK agreement .08mm cannot rule out flex;
payload/sag remains unproven. Depth on clear tubes/liquid/metal is unvalidated.

Earlier broader proof regression75/76: SIMULATED WITHDRAW Z error2.2mm exceeded
1.5mm after two corrections; unresolved, no tolerance relaxation. Earlier46
calibration tests included mocked RealSense, not connected D435 validation.
References: `docs/camera_setup_decision_2026-12-08.txt`,
`outputs/hand_eye_diagnosis_03/report.json`, `docs/labware_mounting.txt`.

## Operational references

- `scripts/run_pipetting_proof.py`, `pipette_sim/proof_hardware.py`: old WRIST controller.
- `scripts/diagnose_wrist_hand_eye.py`: offline analysis; run in kinova/OpenCV 4.
- `pipette_sim/stationary_targeting.py`: fixed-camera, distortion-aware known-height geometry.
- `outputs/calibration_workflow_offline_side_01/registration_candidate.json`:
  saved-data wizard replay, held-out plate maximum 1.570 mm; not hardware validation.
- Device indices differ per PC: on Alec's laptop (12-09) the InnoMaker side camera
  is DirectShow index 2; on Connor's PC the overhead C920 is source 0. Use
  `python scripts/preflight.py --list-devices`, not remembered indices.
  Last known Nano CH340 COM6, robot 192.168.1.10; reconfirm. Legacy servo cycle 6.62 s.
