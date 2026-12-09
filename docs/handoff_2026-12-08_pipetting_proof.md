# Living handover: autonomous pipetting proof

Updated 2026-12-09 (America/New_York). Maintain current state, evidence and next
actions; distinguish offline work from physical validation.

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
