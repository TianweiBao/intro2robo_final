# Living handover: autonomous pipetting proof

Updated 2026-12-09 (America/New_York). Maintain current state, evidence and next
actions; distinguish offline work from physical validation.

**Branch note (2026-12-09):** `Alec_RGBTest` now = Alec's side-camera session +
PROJECTJESUS tools + Connor's overhead/top-grasp/aspiration/transfer commits
(merged from `origin/Alec_RGBTest` up to 9c071c4). `Alec_RGBTest` is the ONLY
working branch; `PROJECTJESUS` is frozen at 01b5064 (no further merges). The PROJECTJESUS Step −1 intake review of the
overhead/top-grasp execution code is STILL OWED before any of it runs on
hardware from Alec's sessions.

## CURRENT: transfer to dish + dispense (dry-validated on hardware, 2026-12-09)

After a completed aspiration (tip back 10mm above the tube) `scripts/run_top_grasp_transfer.py
--aspiration-report <cycle report.json | hover plan.json run with --aspirate-after-hover>`
captures the overhead C920, finds dish tag 14 (DICT_4X4_50), and plans (no motion by default):
vertical lift to source rim+25mm -> checked joint move over the dish (transit never lower than the
lift height; the source rack stays a NON-relaxed keep-out) -> vertical descent to tip 25mm above
the dish rim -> DISPENSE, dwell 1s, RESET (release in air). `--execute` needs ONE typed DISPENSE
approval before any motion, then `--dry-actuator` (timed waits, no serial) or `--motor-port`
(POC firmware only, port opened only above the dish). The route is re-planned from measured joints
after the lift (refused if yaw changes >30deg). One approved transfer per aspiration
(`outputs/transfer_claims/`). Code: `pipette_sim/top_grasp_transfer.py`,
`config/top_grasp_transfer.json` (dish heights APPROXIMATE: tag -9.5mm, rim +1.3mm vs plate top;
dish XY uses the tag centre at tag height, rim-height affine correction NOT applied).
Offline: `tests/test_top_grasp_transfer.py` 9 pass (dry sequence, cancel, moved robot, yaw change,
failed route, off-point refusal, POC verbs, tag projection, real-model plan from the blue hover).
HARDWARE DRY RUN OK (no liquid, no serial): blue hover `outputs/transfer_dry_blue_hover/` ->
dry cycle `outputs/transfer_dry_blue_cycle/` (endpoints <=0.6mm) -> plan `outputs/transfer_dry_plan/`
-> `outputs/transfer_dry_exec/` status dispensed_above_dish, robot-telemetry tip error
(-0.9, 0.3, -0.1)mm vs the tag-derived dispense point; operator: "it worked perfectly". Second complete
dry cycle on RED (rack moved; blue at raw Y106 was refused as outside the affine correction area):
`outputs/transfer_dry2_red_hover/`, `_red_cycle/` (endpoints <=0.8mm), `transfer_dry2_plan/`,
`transfer_dry2_exec/` dispensed_above_dish, tip error (-0.5, 0.4, -0.1)mm, dish tag (299,-89)mm.
Keep the dish X<=~400mm and >=~13cm from the rack. Dish descent ~180mm at 3mm/s. Wet run still blocked by
/dev/ttyUSB0 permission.

## CURRENT: approval-gated insertion / aspiration implementation (2026-12-09)

User reports centred physical hover, then reduced carried mass to0.4kg and
confirmed pipette seating UNCHANGED and one full press/release test in air
successful on this current setup. These replace the older0.68kg load/blocker
record below. Updated `config/top_grasp_aspiration_candidate.json` with explicit
operator provenance, not an agent measurement or controller payload write.
Recorded qualification blockers are now EMPTY in operator-verified mode:
`outputs/top_grasp_aspiration_20261209T104337903175Z/report.json` (saved-data
preview, exit0). No robot movement, serial opening or payload write in this update.
Actual wet insertion/aspiration remains UNVALIDATED on hardware.

Claude session (05:45, same day): switched aspiration config to `motor_firmware: poc`
(servo_reader_poc.ino: PREPARE in air -> insert -> ASPIRATE -> dwell -> withdraw); at operator
request relaxed runtime checks for the vibrating end effector (stillness off; drift/endpoint XY
2mm, endpoint Z 1.5mm, tilt/orientation 1deg, start change 1mm); added PocCycleTest and
`scripts/check_pipette_poc.py` (in-air HELLO/PREPARE/RESET bench). Nano firmware identity still
unconfirmed (operator in-air test may have been legacy). HARDWARE BLOCKER: `/dev/ttyUSB0` is
root:dialout and labuser is not in dialout (Permission denied) -- needs sudo.

Workflow implemented: `pipette_sim/top_grasp_aspiration.py`, standalone
`scripts/run_top_grasp_aspiration.py`, optional --aspirate-after-hover integration
in `scripts/plan_top_grasp_hover.py`. User full command uses --execute
--live-robot --confirm-route-clear --aspirate-after-hover
--operator-verified-alignment --insertion-depth-mm20 --motor-port/dev/ttyUSB0,
with existing camera/colour/tip-calibration flags. Existing HOVER permission
precedes movement; NEW typed ASPIRATE permission AFTER hover approves insert,
full aspiration stroke and return. No port/reset/motor command before approval.
Instructions: [aspiration workflow](top_grasp_aspiration.txt).

Confirmed geometry: actual hover10mm, tip fits20mm (user says taper interferes
only near100mm), tube bottom safely below requested depth. CAD corroborates17mm
bore/130mm inner depth. Operator path evidence is bound to tip_03b SHA76ad8ada...
5329, with safe depth limited to20mm, NOT100mm. --operator-verified-alignment
uses relative30mm descent from actual hover and same saved return; doesn't need
an exact absolute tip/rim-Z calibration for this displacement. Original and
effective rim frames/provenance are logged. No calibration grade/flags changed.
New tip/regrip invalidates this path evidence. Default calibrated mode remains
strict. Runtime stillness, depth/XY/tilt/fault/endpoint and both-route IK checks
remain; these can stop a live attempt even though recorded qualifications pass.

Actual firmware: legacy servo_reader, one b'1'. It presses WHILE IMMERSED then
releases, waits for Cycle complete, dwells1s, withdraws with no reset/dispense.
It cannot stop mid-cycle; failure can leave tip inserted/actuator still cycling.
No retries or blind recovery. Each approved hover session is claimed once;
cancel before approval consumes nothing. Full stroke/ack does NOT verify liquid
fill/volume. Firmware and active hover/calibration datasets preserved.

Tip_03b remains hover_only, insertion_qualified=false; physical XY centering and
relative-height/path verification are explicitly operator supplied, not promoted
to standard automatic insertion calibration. SDK payload readback last0kg/CoM0;
not changed to a fictitious0.5kg. Actual reported physical load is now0.4kg.
Serial enumeration found CH340/dev/ttyUSB0; user confirms successful current
actuator air test. No new automatic actuator test was performed by the agent.

Validation:24 cycle tests pass (permission/cancel, no preapproval serial open,
one legacy byte, preserved hover, timeout/fault/withdraw failures, replay and
hash guards, refusal before hardware opening, real MuJoCo descent/return,
operator XY/path references and retained payload/bench gates). Existing34 hover
and2 rim-target tests passed earlier. Latest preview above is non-actuating.
Integrated saved-data preview also passed:
`outputs/aspiration_operator_path_preview_20261209T103401608686Z/plan.json`
(old payload/bench blocker list in that saved artifact is superseded).

### Hover baseline and physical state (prior observations)

Grasp: gripper holds the pipette FROM THE TOP; pipette axis = Kortex tool +Z down
(theta_x=180, theta_y=0, yaw free; Web App theta_z range 0..180, 0==180 for
the gripper). Level-gripper workflows below are superseded (code kept). Design and
commands: [top-grasp hover planning](top_grasp_hover_planning.md).

Code: `pipette_sim/top_grasp.py` (planner, fusion, tip solver),
`pipette_sim/top_grasp_execution.py` (guarded executor), `scripts/plan_top_grasp_hover.py`
(overhead colour/pixel/click select, optional side ArUco, plan, `--execute
--confirm-route-clear` with typed HOVER), `scripts/calibrate_top_grasp_tip.py`
(touch-off record/solve/verify/predict, read-only), `config/top_grasp_hover.json`,
`tests/test_top_grasp.py` (33 pass), `tests/test_rim_target_points.py` (2). Route: vertical lift -> joint move to vertical
pre-hover (least joint travel; margin>=10deg, sigma>=.02, |J5|>=15deg) -> vertical
descent. Hover clearance now 10mm tip-above-rim (min 10mm); final descent uses a
5mm rim keep-out margin. Kortex IK returns joint_identifier=0 -> list order used.

State (hardware):
- Overhead C920 moved once, user re-registered: plate-only
  `outputs/calibration_overhead-c920_20261209T072704421317Z/registration_candidate.json`
  ACTIVE in the top-grasp config (held-out 1.57mm; rim-height accuracy unchecked).
- Side camera: not connected/registered; `accepted_for_targeting:false`; rim Z
  uses measured fallback 181.61mm above plate.
- Reach: vertical tool Z max shrinks with X; with ~190mm tip, tubes need
  X <~0.33-0.36m.
- NEW side-mounted pipette installed (tip beside the fingers, ~29mm lateral by
  design). Tip calibration `outputs/top_grasp_tip_02/tip_calibration_20261209T080110426086Z.json`
  (4 table touches): tip_in_tool ~(-6.4,-28.8,189.5)mm, accepted under
  `hover_test` gate profile only (XY residual max ~9mm). Expect real XY aim error
  up to ~5-9mm. tip_01 (old pipette) is obsolete.
- Hardware hovers executed (user-requested, supervised):
  `outputs/top_grasp_hover_exec_01_blue/` (old pipette, 30mm; operator saw ~5mm
  -X offset, height correct) and `outputs/top_grasp_hover_exec_02_green_10mm/`
  (new pipette, green rim (300.6,54.4,181.6)mm, tip goal 10mm above; all stages
  settled, tilt 0.12deg, robot-reported tip error <0.2mm = telemetry + tip model,
  NOT independent). Overhead after-hover image cannot verify (tube occluded);
  operator visual check of exec_02 offset/height pending.
- Target bias (`outputs/top_grasp_rackmove_check/notes.json`): operator-centred tip vs
  overhead opening, true-minus-camera mm: green(310,63) +6.8,-0.8 (headings -90 and
  +105 agree -> tip_02 lateral model OK); red(285,22) +5.9,-1.0; blue(324,-3) +6.2,-6.0.
  X bias constant; Y position-dependent. ACTIVE constant correction
  `overhead.rim_xy_correction` (+6.4,-0.9)mm (sha/rim-height guarded) fixed X on blue
  (`outputs/top_grasp_hover_exec_05_blue_corrected/`) but left ~5mm Y.
- Rim-target dataset `outputs/rim_target_points/points.json` (4 points, rack placement A;
  green twice) via `scripts/record_rim_target_point.py record --live --from-plan
  <hover plan.json> --tube <label> --confirm-centred` (read-only) and `summary`
  (constant + affine fits, leave-one-out). Constant LOO up to 5.4mm (blue). Need
  >=6 points over >=3 rack placements before replacing the constant correction.
- Historical PRE-REDUCTION state: end effector REGRIPPED after rim point 4 (grey housing, 0.68 kg added, > 0.5 kg
  rating, operator-accepted; shaky descent). Kortex payload cannot be set: SetPayloadInformation
  refused for any mass ("Control: Not permitted"); payload 0, tool transform unchanged
  (`scripts/set_kortex_payload.py`, dry-run default).
- FIRST HARDWARE INSERTION (DRY, no liquid, no actuator): `outputs/dry_insert_red_cycle/`
  from hover `outputs/dry_insert_red_hover_tip04/` (operator confirmed centred + cable clear).
  `run_top_grasp_aspiration.py --operator-verified-alignment --dry-actuator --execute`: tip down
  30mm to 20mm below red rim and back; endpoint errors <=0.25mm (robot telemetry + tip_04), max
  lateral drift in corridor reported in report; PREPARE/ASPIRATE were 2.8s waits, no serial
  port opened. Second dry run, hover+cycle back-to-back at operator request (blue, rack moved;
  pre-checked ring whole/cable clear/inside fitted area): `outputs/dry_insert_blue_hover_tip04/`,
  `outputs/dry_insert_blue_cycle/`, endpoints <=0.35mm, drift <=1.0mm. Wet/actuated cycle still blocked by /dev/ttyUSB0 permission (needs labadmin to
  add labuser to dialout) and unconfirmed Nano firmware.
- CURRENT tip calibration: tip_09 `outputs/top_grasp_tip_09/tip_calibration_20261209T165352612701Z.json`
  (re-done after the servo gear slipped at PRESS_US 2500 and was re-seated; firmware now PRESS_US
  2400 on COM5, uncommitted .ino). Rim-level centring red/blue at 35/90/145, 6 obs, none excluded:
  tip_in_tool (-12.9,-32.9,185.1)mm, rms 1.76/max 2.59mm, ACCEPTED hover_only; red-blue 50.2mm.
  HARDWARE hover red `outputs/top_grasp_hover_tip09_red/` almost perfectly centred (operator).
  Aspiration operator_verified_path RE-BOUND to tip_09. run_pipetting_sequence now takes several
  colours (`--color red blue`); camera default 0. Dish tag 14 must face upright in the overhead
  image (|roll|<=60deg) or the transfer refuses.
- HARDWARE-VALIDATED two-colour wet run (2026-12-09, tip_09, PRESS_US 2400, COM5, operator:
  worked perfectly, both colours drawn and landed in dish, gear held): `outputs/pipetting_run_20261209T165610Z/`
  red then blue; hover err <=0.5mm, insert <=0.7mm, dish descent <=1.5mm, tilt <=0.3deg; all four
  motor commands acked per tube. Volume NOT measured.
- PREVIOUS tip calibration (2026-12-09, laptop, after end-effector re-mount + threadlocked horn):
  tip_08 `outputs/top_grasp_tip_08/tip_calibration_20261209T153950766114Z.json`, rim-level
  centring (181.61) red/blue, headings ~35/90/145; obs 1 (extra red at 75deg) excluded as 7.7mm
  outlier. tip_in_tool (-16.5,-37.6,187.1)mm, XY rms 1.49/max 1.79mm, ACCEPTED hover_only. Note
  ~12mm lateral shift vs tip_07 (-3.0,-26.5,189.2) -- pipette re-seated. HARDWARE hover red
  `outputs/top_grasp_hover_tip08_red/` reached; operator: slightly off centre but over the
  opening. Aspiration operator_verified_path RE-BOUND to tip_08 (user-confirmed); tip_07/04
  superseded.
- HARDWARE-VALIDATED full wet transfer (2026-12-09, laptop, operator-observed):
  `outputs/pipetting_run_20261209T160045Z/` via run_pipetting_sequence (blue tube, COM5, tip_08).
  Hover tip err <=1.0mm; 20mm insert/withdraw <=0.34mm; Nano acked PREPARE 2200 / ASPIRATE 800 /
  DISPENSE 2200 / RESET 800; dish descent <=0.5mm, tilt 0.2deg. Operator: liquid drawn into the
  tip, landed in the dish, threadlocked horn stayed tight. Volume NOT measured. Dry run before it
  `outputs/pipetting_run_20261209T154619Z/` (transfer2) also succeeded after the dish was moved
  from X 415mm (no valid dish plan; offline: dish reachable X 300-390mm, fails >=400mm) to X ~310mm.
  Keep the dish within X <=390mm of the base.
- LAPTOP PORTS (changed 2026-12-09): overhead C920 = camera index 0 (dshow; index 1 is now a
  virtual "sharing camera", 2 black). Nano = COM5 (CH340), firmware servo_reader_poc, PRESS_US
  2200. Pass `--overhead-source 0` and `--motor-port COM5`.
- ONE COMMAND (hardware-validated once, see above):
  `scripts/run_pipetting_sequence.py --color red --tip-calibration <tip_08 json>
  --overhead-source 0 --dry` then `--motor-port COM5` instead of `--dry`. Chains hover ->
  aspiration -> transfer/dispense into outputs/pipetting_run_<utc>/, keeping each typed approval;
  refuses before motion if operator_verified_path is not bound to that tip.
- CODE ANNOTATION (2026-12-09, for the report appendix): comments per function/conditional/loop and
  descriptive local names in pipette_sim/top_grasp*.py, the hover/aspiration/transfer/sequence/tip
  calibration/Nano check/record_sim scripts and servo_reader_poc.ino. Comment/rename only: each Python
  file's AST matches the previous commit (renames applied), the firmware hex is byte-identical, and
  73 top-grasp tests pass. No hardware re-run needed.
- DOCS (2026-12-09, committed bc00e90; Media links section added later): README rewritten as action items (sim / calibration / real test);
  old README archived at docs/archive/README_detailed_2026-12-09.md. All media moved out of outputs/
  into docs/media/outputs/<same path> (git-ignored; list in MOVED_FROM_OUTPUTS.txt); curated README
  media in docs/media/. Overhead calibration tools (calibration_workflow + deps) restored after the
  cleanup; new scripts/record_sim.py records a sim run to MP4.
- REPO CLEANUP (committed 61ebe7f): unused code/configs/tests `git rm`-staged (restorable from
  HEAD); sim code kept as FYI (~20 old sim tests expect the removed wrist camera; robot-path tests
  93/93 pass). object_frames(.json/_physical.json) source hashes refreshed for the specs.py change
  (geometry unchanged). Old outputs archived to `outputs/archived_outputs_2026-12-09.zip`
  (2214 files); media, tip calibrations, today's runs and claim folders kept loose.
- SIM (offline only): top-grasp proxy mount, fixed overhead C920; check_scene 6/9 (tube_1/2
  travel poses unreachable at TRAVEL_Z); video outputs/sim_top_grasp_scene1.mp4.
- Rim dataset 8 points (racks A,B,C) `outputs/rim_target_points/points.json`. ACTIVE overhead
  correction is now AFFINE (`overhead.rim_xy_correction.model=affine`,
  `outputs/rim_target_points/affine_fit_20261209T093933258354Z.json`; 7 points, red_rackB excluded
  as post-regrip outlier): Y scale ~1.086, leave-one-out max 4.2mm (median ~1.4mm) vs constant up to
  ~9mm. Guarded by registration sha, fit-file sha, rim height +-5mm, and refuses openings >40mm
  outside the fitted area. Read-only check on blue_rackC: target within 0.6mm of centred tip
  (in-sample). VALIDATED once on an unfitted placement (rack D blue, heading -45,
  `outputs/rim_target_points/rackD_exec_blue_retry/`): operator saw the tip centred with no jog
  (eyeball ~1-2mm), height ~10mm; recorded as point 9 (not yet in the fit). First rack-D attempt
  aborted pre-motion with ROBOT_MOVEMENT_IN_PROGRESS (robot still finishing a jog); retry fine.
  FAILED extrapolated validation (rack E green, camera X 243, 21mm below fitted X range): tip
  7.4mm off (jog +7.2 X, -1.5 Y) -> full affine's X slope is spurious. Candidate (NOT active)
  `affine_fit_20261209T103649153563Z.json`, model x_shift_y_scale (dx +6.0 const, Y scale 1.086),
  9 points: leave-one-out max 3.9mm, rack E green 2.1mm (full affine 6.8mm). Tools: `record_rim_target_point.py
  record|summary|fit`.
- Rack C red hover (`outputs/rim_target_points/rackC_exec_red/`) STOPPED after the joint
  move: arm vibrates 0.3-0.77mm (X) / 0.16deg stationary with the heavy end effector, so the
  0.15mm/0.10deg settle check never passed. Settle range now configurable
  (`execution.settle_position_range_mm` 1.0, `settle_angle_range_deg` 0.3 in top-grasp config;
  `settled_pose` defaults unchanged for other scripts). Operator then had the stillness check
  removed (`settle_require_stillness: false`: >=1 s wait, median pose; per-sample guards and
  1.5mm hover tolerance kept). Resumed descent reached hover
  (`outputs/rim_target_points/rackC_exec_red_resume/`).
- Web App shows the down-pointing tool as (0,180,tz) == planner yaw tz+180.
- Grey bracket near the robot base and orange fixture are not in the collision model.

Next hardware actions: firm grip/qualified payload, standard tip calibration and
independent rim-height/diameter/safe-depth/actuator validation before insertion.
Continue affine validation on an unfitted rack placement and side registration.
The approval-gated cycle is now implemented offline above, not hardware-validated.

## Previous level-gripper overhead workflow (superseded by top grasp)

Next requested workflow after pull: new `scripts/execute_overhead_hover.py`
differs from the continuous runner. Requires fresh physically level tool/reference
teach, actual reference clearance>=20mm, XY within30mm of target, and a NEW live
preview from updated code within5minutes. Executes <=5mm local finite segments
from one command; it is not the previous continuous controller. No fresh
`manual_fixed_orientation_overhead_tip_teach` JSON exists in config/outputs.
Last stop remains~77mm from target, so this local executor cannot run directly
there. Need physical reference/level teach and nearby setup first; never invent
pose/offset or readiness. Last reported tool is empty gripper, not mounted pipette.
Linux camera options: `--source 6 --camera-backend auto` (defaults0/dshow).
Incoming executor's2mm dynamic Z/1mm settled Z and2.5px feature guard differ from
the continuous runner; do not transfer its4px override silently. No new motion.
User reports running `preview_overhead_hover.py --source 6 --backend auto
--rim-height-mm 180 --clearance-mm 30`; this is read-only, and its output path
was not provided for validation. It does not resolve the missing teach or
nearby-start requirements.

Repository sync: local bring-up/continuous-hover changes committed as `a348d0d`
under `connor <csn22@duke.edu>`, then merged upstream through `3424223` without
conflicts. Incoming code adds `scripts/execute_overhead_hover.py`, supervised
local-XY execution and taught level-gripper orientation/higher-hover support.
These incoming paths have NOT been exercised on hardware here. Relevant offline
checks:33 passed (12 upstream execution,9 continuous-route,6 finite-XY,6 hover
preview/trial). Created the ignored repository `tmp/` scratch folder required by
the incoming test. No robot commands or active physical calibration changes were
made by the commit/pull operation. No push requested or performed.

LATEST: user-run remaining approach with4px/2.5mm camera tolerance STOPPED on
GLOBAL HEIGHT, not camera. Source:
`outputs/overhead_continuous_hover_20261209T050335294318Z/report.json`.
After~66.6s/445 moving samples, measured Z235.0373mm crossed original235.7898mm
anchor's lower bound235.0398mm: -0.75248mm, only0.00248mm past the0.75mm limit.
Exactly one recorded sample exceeded the limit; do not call it a harmless false
positive or increase limits automatically. No correction, return or insertion.

Post-stop read-only telemetry:
`outputs/arm_bringup/post_continuous_height_stop_telemetry.json`, nominal tool
XYZ=(390.854,-13.902,235.507)mm; base/joint fault and base warning registers zero.
Tool Z is quiet (~0.0049mm range over3s) and recovered within the original height
band. Selected target X468.273mm is still77.42mm away. Target NOT reached.
Offline summary: `outputs/arm_bringup/continuous_hover_height_stop_review.json`.
No new agent motion or retries. The camera-stop resume command no longer applies:
current pose changed and latest stop is a motion guard, which resume rejects.
Next review: characterize transient tracking and consider a freshly planned
slower approach while retaining guard limits and original height reference;
do not reset height anchors or replay the old report to force completion.

User explicitly requested a less sensitive hover camera threshold and a new
command to continue. Added OPTIONAL `--max-rack-shift-px 4` (default remains2),
hard-capped at4px/axis AND2.5mm equivalent target-plane drift; correlation>=.95
and1s freshness unchanged. Using saved distortion-aware mapping at rim Z=.180m,
observed(+1,-3)px corresponds to1.827mm;5px vertical would be2.896mm and still
rejects. No camera/base transform or calibration datasets were modified. This is
an explicit hover-only tolerance choice, NOT new calibration or insertion approval;
~4.17mm existing calibration error is still not a worst-case bound.

Added `--resume-report FILE`: accepts only this continuous controller's camera-stop
report, two completed stages, same calibration/selected target, live pose within
2mm/.5deg of last stopped reading, and the remaining final-approach corridor.
It recomputes live full-route IK and holds CURRENT Z/orientation; no replay of
completed stages. Robot fault/tool/corridor/endpoint checks remain unchanged.
Nine continuous-route/camera/resume tests pass. New read-only preflight passed:
`outputs/overhead_continuous_hover_20261209T050244807174Z/report.json`, start
(257.807,-14.385,235.789)mm -> (468.273,-14.095,235.789)mm, model margin39.09deg.
No motion sent with the updated tolerance/resume code. User terminal command:
`python -u scripts/run_overhead_hover_route.py --max-rack-shift-px 4 --resume-report outputs/overhead_continuous_hover_20261209T045655187674Z/report.json --execute`.
One continuous remaining action at2mm/s (~105s); stops without retry on failure.

Latest actual continuous trial STOPPED on camera image shift, not an endpoint
or motion-corridor guard. User executed `scripts/run_overhead_hover_route.py
--execute` locally. Stage1 reached X200mm; stage2 reached Y-14.095mm; both passed
settled endpoint checks. Stage3 stopped early. No correction/return/descent was
sent. Selected tube has NOT been reached.
Evidence: `outputs/overhead_continuous_hover_20261209T045655187674Z/report.json`
and `latest_scene.png`. Post-stop read-only telemetry:
`outputs/arm_bringup/post_continuous_camera_stop_telemetry.json`, tool
XYZ=(257.803,-14.386,235.787)mm, Rx/Ry/Rz=(10.753,177.921,82.795)deg. Base/joint
faults and base warnings all zero. Current start differs from the old reviewed
start; do NOT rerun/replay the old approach or manually change its start guard.

Offline image review: rack is clearly visible, not occluded. Saved final frame
matches rack at shift(+1,-3)px, score.988, exceeding the unchanged2px axis limit.
Paper and tabletop references also move roughly(+1,-2)/(0,-2)px. This suggests
camera/view movement; does not prove rack remained fixed or resolve calibration
validity. Evidence `outputs/arm_bringup/continuous_hover_camera_stop_review.json`.
For metric accuracy/insertion: stabilize camera/support/cable and verify camera-base
registration against fixed references. If its pose changed, re-register it; merely
reselecting the tube does not repair the transform. For this user-approved hover
at~56mm nominal clearance, use the bounded tolerance/resume preflight above; do
not disable the guard or retry automatically after another failure.

Code improvement after this trial: camera rejection now records/prints exact
match score, shift and failed snapshot; same.95 score/2px thresholds. Seven
continuous-route/camera guard tests pass; no new hardware motion with this change.
`scripts/run_overhead_hover_route.py` remains a three-stage continuous finite
Cartesian controller at2mm/s, not5mm jogs. Fixed nominal tool Z/orientation,
0.75mm global Z/.5deg orientation,1.5mm stage corridor,1mm XY/.75mm Z endpoint,
active tool/payload checks, fresh rack imagery and fault monitoring retained.
Empty-gripper nominal tool reference only, no pipette-tip or insertion validation.
Old <=10mm diagnostic caps and old saved readiness flags were not changed.

Earlier read-only preflight passed with full-route IK margin28.83deg:
`outputs/overhead_continuous_hover_20261209T045450508000Z/report.json`. It is now
superseded by the actual stopped trial and must not be cited as current readiness.
Earlier instrumented5mm local test:
`outputs/arm_bringup/finite_xy_20261209T044953889978Z.json`, +4.741mm reported;
18moving samples, maxZ excursion.508mm. Earlier10mm corridor stop cause remains
unknown; the new full trial did not repeat that stop before the camera rejection.

Original saved-data package remains preserved, with its original false readiness
and blockers: `outputs/overhead_hover_test_20261209T044308164792Z/test_plan.json`.
It is historical preparation, not a flag to edit or a current pose source.
Updated terminal instructions: [current hover test](overhead_hover_test_current.txt).
Active calibration and hardware configuration were not changed. Overhead camera
remains a hover candidate with~4.17mm independent error, not insertion-qualified.

Independent camera follow-up after user's physical-motion concern: saved
`outputs/arm_bringup/target_hover_readiness_scene.png` visually shows gripper
shift relative to `pre_approach_scene.png`; rack template score .994 with zero
pixel shift. Arm-patch matching estimates (-72,+2)px but low score .64, so do
not use that patch result as metric motion evidence. Visual change supports
some physical arm movement; it does not validate controller displacement accuracy.

User disputes visible physical movement: reports arm did not move at all during
the automatic trial. Prior movement amounts below are ROBOT-REPORTED encoder/FK
telemetry, not independently observed displacement. Do not present them as verified
physical motion. User requests direct local-terminal execution. Added explicit
sending/target/ACTION_END console output to the bounded finite XY diagnostic;
no new diagnostic motion sent by agent after this report. Next: run one local
5 mm test with operator observation and compare Web App/terminal readings; do not
restart the long approach or relax the prior corridor guard.
User subsequently ran two +5 mm X tests directly in the local terminal; both
printed Sending/commanded target/ACTION_END and passed the existing checks.
`outputs/arm_bringup/finite_xy_20261209T043752359516Z.json`: reported +5.019 mm,
endpoint errors X=.019/Y=-.003/Z=-.128 mm.
`outputs/arm_bringup/finite_xy_20261209T043904871317Z.json`: reported +5.371 mm,
errors X=.371/Y=.030/Z=.286 mm. Second settled tool position from supplied output
approximately (176.544,-68.496,235.993) mm. These supersede the old stopped pose
below; operator has not yet explicitly confirmed observing physical movement.
Do not infer the earlier corridor violation is resolved from these two passes,
and do not automatically resume the long route. No additional agent motion sent.

Latest controller-reported state: automatic approach STOPPED before first waypoint;
selected tube was NOT reached. Current measured nominal tool XYZ approximately
(166.121,-68.523,235.805) mm, Rx/Ry/Rz=(10.730,177.861,82.739) deg. Base/joint
fault registers and base warnings zero; joint cores ~49–61 C. Post-stop feedback
is quiet and commanded/measured position gap ~1.029 mm. Evidence:
`outputs/arm_bringup/post_stopped_automatic_approach_telemetry.json`.

User explicitly requested automatic movement. Initial finite +5 mm X trial at
2 mm/s passed: measured +5.253 mm, errors X=.253/Y=.078/Z=.158 mm, held Z/orientation.
Evidence `outputs/arm_bringup/finite_xy_20261209T043019755621Z.json`.
Automatic approval review initially rejected the long route without specific
approval. User then explicitly approved exact waypoints (200,-68), (200,-14),
(440,-14), (468,-14) mm at fixed Z~236 mm, 2 mm/s, <=10 mm steps, and confirmed
full sweep clearance/emergency-stop attendance. Approved retry ran three +10 mm
finite steps successfully, then the fourth step violated its measured-pose
corridor and stopped after only partial progress. No corrective retry, return,
descent or insertion followed. Robot-reported net +X since raised start ~36.6 mm;
user did not observe physical movement.

Approach evidence:
`outputs/arm_bringup/automatic_empty_gripper_approach_20261209T043250047347Z.json`;
failed finite step `outputs/arm_bringup/finite_xy_20261209T043332149528Z.json`.
Rack appearance checks before/during approach: match scores ~.992–.994, zero
estimated image shift; not obstacle detection. Triggering axis/sample was not
recorded by the initial guard implementation; do not infer it from post-stop pose.
Logging now saves last guard pose and exact axis/bounds without changing limits;
no hardware retry with that logging change. Three planner safety tests pass.

New `scripts/check_finite_xy_move.py`: one <=10 mm finite XY action, 2 mm/s,
requires measured Z>=230 mm, checks faults, model local joint margin, live pose
corridor, settled endpoint, stop in cleanup; no corrections/retries. Preview is
default. `scripts/run_approved_empty_gripper_approach.py` is limited to this exact
approved selection and initial start region; current stopped pose is outside
that start region, so it is NOT a resume command. Do not weaken/bypass its checks.
Physical collision safety remains operator-reviewed; fingertip/TCP accuracy is
not independently validated, and overhead calibration remains hover-only.
Next: diagnose commanded/measured tracking and corridor violation while stationary;
retain thresholds and disabled pulse jogging. Any subsequent motion needs a fresh
valid start/route review, not an automatic retry of the failed step.

Earlier offline fixed-height approach from raised start passed sampled IK with
minimum joint margin 24.09 deg; evidence
`outputs/arm_bringup/raised_fixed_height_approach_01.json`. Offline reachability
was not a guarantee of physical tracking, as this actual failed trial demonstrates.

Local checkout fast-forwarded to `08f06dd`; overhead calibration package and
manual hover tools are now present. Local SDK/telemetry changes were preserved.
Repository-local `.venv-kinova` contains Kortex 2.6.0.post3, protobuf 3.20.0,
NumPy, OpenCV and MuJoCo 3.3.7 (offline kinematics only; repository dynamics
environment is separate). Factory login authorized and successful at 192.168.1.10.
Read-only telemetry now uses ControlConfig.GetControlMode and includes joint
faults/temperatures. Latest zero-pose read: no base/joint faults; motors ~31–37 C,
cores ~47–58 C. Earlier pre-move temperatures were lower; no threshold claim made.

One actual empty-gripper +3 mm base-Z trial at 5 mm/s measured +2.069 mm,
0.151 mm XY drift, failing the existing 0.75 mm Z tolerance. No correction/return
was sent. Post-move commanded/measured gap ~0.916 mm; no fault registers set.
Evidence: `outputs/finite_z_check_20261209T033347815486Z.json`,
`outputs/arm_bringup/post_first_motion_telemetry.json`. User then set arm to zero;
the earlier motion-trial poses are stale. Diagnose tracking before larger moves;
pulse jogging remains disabled after earlier reported shaking.

User says overhead RGB detection works. Host access now exposes C920 video6/7
and RealSense video0..5; indices 2 and 4 return 640x480 RealSense images. Camera
visibility requires approved host access outside the sandbox. C920 preview below
uses video6, not RealSense source2.
User reports tube rim 180 mm above robot base plate; confirm that datum matches
this calibration's plate/native-base Z before using `--rim-height-mm 180`.
Gripper last reported empty; no new tool/TCP teach has been performed here.
Bundle is a supervised manual hover candidate, with ~4.173 mm independent error;
not insertion-qualified and no automatic overhead motion supported. Use
`scripts/overhead_hover_trial.py status` and read-only preview first.
The user-requested live preview at source 2 (`--backend auto --rim-height-mm 180
--clearance-mm 30`) was attempted with host access and rejected before opening
the preview: autofocus saved 2.0 versus current -1.0. Do not bypass profile
validation; identify/reconnect the calibrated C920 instead of applying its
registration to the RealSense. No motion was sent by this attempt.
Follow-up host enumeration now identifies C920 at `/dev/video6` (video7 companion)
and RealSense at video0..5. Retried preview with `--source 6 --backend auto
--rim-height-mm 180 --clearance-mm 30`; user selected pixel (466,367) and saved
`outputs/overhead_hover_preview_20261209T041251654157Z/preview.json` successfully.
Estimated rim Base XYZ=(468.273,-14.095,180) mm; estimated TIP hover Z=210 mm.
These are not tool-origin commands: tool target remains null, registration not
hardware-accepted, fresh tip/tool relation and current route review remain pending.
Actual alignment/accuracy has not been independently checked. C920 stream is
1280x720 MJPG 30 fps, focus 0/autofocus 0; exposure setter failed on Linux
(requested -6, readback 166, auto_exposure 3). Preserve the warning; RGB settings
are not fully matched to the saved Windows profile. No robot command was sent.

Autonomous preparation after user requested continuation: read fresh zero-pose
telemetry and active tool configuration, without motion. Current nominal tool
XYZ=(57.063,-10.126,1003.246) mm, joints approximately zero; active tool offset
is flange Z=130 mm/Rz=90 deg, payload/tool mass settings zero. Saved in
`outputs/arm_bringup/current_hover_preparation_telemetry.json` and
`current_tool_configuration.json`. The model agrees with measured tool position
within 0.0029 mm (shared encoder/model reference, not independent physical accuracy).
Zero is near singular (Jacobian smallest singular value ~8.3e-7); selected hover
is 411 mm lateral and 793 mm lower, outside manual local-hover limits.

New offline `scripts/assess_overhead_hover_start.py` produces
`outputs/arm_bringup/hover_start_assessment_01.json`: no valid IK found from tested
seeds at current orientation; downward orientation has endpoint IK solutions.
Staged nominal-tool route candidate, offline only:
(300,-14.095,300) -> (400,-14.095,250) -> (468.273,-14.095,240) ->
(468.273,-14.095,210) mm, Rx/Ry/Rz=(180,0,90) deg. Route IK tracks with minimum
joint margin 36.50 deg; evidence `outputs/arm_bringup/staged_hover_route_assessment_01.json`.
Full-arm transition from zero and physical collision clearance are NOT validated;
no new motion sent. Gripper-frame origin must not be represented as independently
taught fingertip/pipette tip. Next required physical work is operator-controlled
transition to a nearby clear hover and independent reference/clearance check;
then apply the existing <=30 mm local XY hover workflow. Do not execute the
offline candidate joint values as an unchecked Home/stored joint action.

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
withdraw, then transfer and dispense above the dish (see CURRENT transfer section). No autonomous hardware insertion
has succeeded, and the imported calibration work did not send robot motion. See current-client validation above.

**Pipette now grasped from the top (vertical); tip calibration for it is
pending (see CURRENT section).** Earlier mount notes: Last explicit mounting report was not installed; user now
reports a0.75mm Z-related stop from another controller/computer, but no report
or current command was supplied. Secure/confirm final assembly before teaching;
old fixed-orientation rim/TCP teach is invalid for it. User was instructed to connect via Kortex Web App (last known
192.168.1.10), use slow manual positioning in clear space, and initially leave
the downward tip beside the rack ~50mm above rims. Installation, connection and
new teach are pending; do not mark proposed mounts installed.

The side camera has moved since the active `physical_calibration.json` was made;
that file still holds the OLD, STALE side pose and has not been replaced.
Overhead C920 is physically in use, source6/V4L2 on this client (imported Windows
notes used source0/DirectShow); confirm lens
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
