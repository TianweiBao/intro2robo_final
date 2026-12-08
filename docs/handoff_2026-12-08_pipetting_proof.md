# Living handover: autonomous pipetting proof

Updated 2026-12-08 for branch handover after offline camera/setup review. Keep this file current;
remove completed or superseded tasks and link detailed evidence instead of logs.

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

No camera/robot was available during this review. No mount was changed and no
active physical calibration was replaced. Current hardware execution code still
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
- Last known connections: side source 3, C920 source 2, Nano CH340 COM6, robot
  192.168.1.10. Legacy powered servo bench cycle: 6.62 seconds. Reconfirm on return.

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
