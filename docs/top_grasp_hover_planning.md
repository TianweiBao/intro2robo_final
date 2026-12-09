# Top-grasp (vertical pipette) hover planning

Current update (2026-12-09): user reports successful physical centred hover.
The original notes below predate that milestone. The new optional approval-gated
20mm insertion / full-stroke aspiration / return-to-hover extension is documented
in [top_grasp_aspiration.txt](top_grasp_aspiration.txt). It is offline-tested only;
current hover-only calibration and physical qualification still refuse insertion.

Original status 2026-12-09: implemented and tested OFFLINE only (model, synthetic data,
saved overhead frame). No robot motion has been sent with this code. Tip
calibration has not been performed on hardware. The side camera base registration
is being redone, so side-camera estimates are reported but not used for targeting.

## What changed

The gripper now grasps the pipette **from the top**, so the pipette axis is the
Kortex tool +Z (approach) axis and points straight down:
Kortex Euler `theta_x=180, theta_y=0, theta_z=yaw`. The old "level gripper"
side grasp, its fixed-orientation teaches (`overhead_hover_trial.py teach`,
`execute_overhead_hover.py`, `run_overhead_hover_route.py`) do not apply to this
mount. Those scripts are unchanged; do not reuse their teaches.

With a vertical tool, yaw about the pipette axis is free. The planner searches
yaw (default every 15 deg) and IK branches. It picks the plan with the **least
joint travel** that also passes these limits: joint-limit margin >= 10 deg, Jacobian σ_min >= 0.02 (away from
the elbow/reach singularity), and |J5| >= 15 deg (away from the wrist singularity).
Large reorientations are done as one **joint-space** move, never as a Cartesian
move through a singularity.

## Frames and data flow

| Source | Provides | Status |
|---|---|---|
| Overhead C920 (`outputs/overhead_c920_hover_trial_2026-12-08`) | opening **XY** (ray ∩ plane at rim Z), tube **colour** selection, end-effector alignment overlay | calibrated; ~4.2 mm independent error, hover-only |
| Side camera + ArUco tags 11/12/13/17 (`config/top_grasp_hover.json` → `side`) | rack frame → rim **Z**, rack yaw and opening layout, keep-out placement | `accepted_for_targeting: false` until re-registered |
| Measured rim height (`rack.fallback_rim_height_above_plate_mm` = 181.61) | rim Z while side is unaccepted | measured by tape |
| Tip calibration (`scripts/calibrate_top_grasp_tip.py`) | `tip_in_tool_m`: tip in the Kortex tool frame | **not yet done** |
| MuJoCo Gen3 lite (`gripper_tool_frame` = Kortex tool z=130 mm, Rz=90) | IK, joint margins, singularity, keep-out checks | FK matches robot telemetry to 0.03 mm |

```
tip_base = p_tool + R_tool @ tip_in_tool_m
rim_base = overhead_ray(pixel) ∩ {z = rim_z}
rim_z    = side rack origin z + 10.16 mm   (side accepted)
         = plate_top_base_z + 181.61 mm    (otherwise)
hover tip = rim_base + [0, 0, 30 mm];  transit tip = rim_base + [0, 0, 80 mm]
```

When the side registration is accepted, the overhead opening must lie within
6 mm of a side-camera rack opening or the plan is refused. While unaccepted, the
disagreement is only reported (`target.overhead_side_disagreement_mm`).
To accept a new side registration: update `config/physical_calibration.json`
`T_base_from_side_camera` with provenance, then set `side.accepted_for_targeting`
to `true` in `config/top_grasp_hover.json`.

## Route (hover only)

1. Optional vertical lift at the current orientation, used only when a direct joint move would bring the pipette into the keep-out.
2. **Joint move** to the vertical pre-hover. Interpolation is checked against
   the keep-out: pipette tool-origin, mid and tip must stay ≥15 mm above the rim
   within the rack footprint (r = 90 mm, +30 mm if the rack frame is unknown),
   ≥20 mm above the plate elsewhere, and arm links above the floor.
3. **Vertical Cartesian descent** to hover (3 mm/s), holding the orientation.

If the arm cannot reach the 80 mm transit height above that XY, transit is
lowered in 10 mm steps, down to the hover height.

## Reach finding (important for rack placement)

A vertical tool reaches much less height far from the base. Here is the maximum
tool-origin Z (kinematic edge, before margin/singularity gates):

| rack X (m) | Y=-0.014 | Y=-0.10 | max tip protrusion for 30 mm hover (Y=-0.014) |
|---|---|---|---|
| 0.34 | 413 mm | 399 mm | 202 mm |
| 0.38 | 375 mm | 361 mm | 164 mm |
| 0.42 | 328 mm | 314 mm | 117 mm |
| 0.46 | 267 mm | 249 mm | 55 mm |
| 0.48 | 229 mm | 205 mm | 17 mm |

"Tip protrusion" is the distance of the tip below the Kortex tool frame along
tool Z. The last selected tube (X≈468 mm) is only reachable if the tip protrudes
≲40 mm, so **place the rack around X 0.34–0.40 m**. The planner reports the
reach limit when a target is unreachable.

## Commands (`.venv-kinova/bin/python` on Linux; `--overhead-source 6`)

Tip calibration: the robot is jogged manually (Web App); the script only reads poses.

```bash
# vertical tool (theta_x=180, theta_y=0); tip gently touching a pencil dot on the
# TABLE ~(230,88) mm base (between plate and rack); table = -12.70 mm, + paper 0.1
# (plate holes are too close to the base for a vertical pipette: hole 5 unreachable
#  for an ~80 mm tip). Spots marked in outputs/top_grasp_readiness_20261209T0640Z/tip_calibration_touch_spots.png
python scripts/calibrate_top_grasp_tip.py record --session outputs/top_grasp_tip_01 \
    --group table_dot --height-above-plate-mm -12.6 --live --confirm-touching
#   repeat at Web App theta_z 0, 90, 180 (its range is 0..180; 180 deg spread is enough),
#   same point; lift ~10 mm before each rotation
#   second group: gauge block of measured height, >=3 yaws
python scripts/calibrate_top_grasp_tip.py solve --session outputs/top_grasp_tip_01
# independent check (new session, different height/point) before any execution
python scripts/calibrate_top_grasp_tip.py record --session outputs/top_grasp_tip_01_verify \
    --group gauge50 --height-above-plate-mm 50 --live --confirm-touching
python scripts/calibrate_top_grasp_tip.py verify --calibration outputs/top_grasp_tip_01/tip_calibration_*.json \
    --session outputs/top_grasp_tip_01_verify
```

`--pose-mm X Y Z RX RY RZ` replaces `--live` with typed Web App values.
Acceptance gates (`tip_calibration_gates`): >=4 touches, full rank, yaw spread
>=90 deg per unknown-XY group, tilt <=2 deg, residual RMS <=0.5 mm, max <=1 mm.
The tip calibration stays valid only while the pipette stays seated the same way in the gripper. Re-verify
with one touch after any regrasp or bump.

Planning (read-only):

```bash
# colour selection (built-in HSV ranges found red/green/blue on the saved frame)
python scripts/plan_top_grasp_hover.py --overhead-source 6 --color red \
    --tip-calibration outputs/top_grasp_tip_01/tip_calibration_<utc>.json --live-robot
# add side frame comparison:  --side-source N   (or --side-image FILE)
# offline: --overhead-image FILE --pixel U V --telemetry FILE --nominal-tip-mm L
```

Outputs `outputs/top_grasp_hover_<utc>/`: `plan.json` (target fusion, every
evaluated candidate, stages, joints, margins) and `overhead_plan.png`. The
overlay marks the selected opening, the planned tip and tool origin, and side openings.

Execution (supervised): add `--execute --confirm-route-clear` and type `HOVER`.
Execution requires all of these: an accepted tip calibration, a live overhead capture, robot joints unchanged since planning (≤1 deg), Kortex tool
transform = stock (z 130 mm, Rz 90) and matching the calibration, controller
IK within 3 deg of the checked model solution, and no fault registers.
Guards stop the robot without retrying: 2 mm corridor, tilt >1 deg, undershoot >1 mm,
settled tip error >1.5 mm. Afterwards it saves `overhead_after_hover.png` for an
alignment check.

## Tests

```bash
python -m unittest tests.test_top_grasp   # 30 offline tests
```

They cover orientation and Euler equivalence, tip-calibration recovery, noise, observability and gates;
overhead/side fusion and disagreement; colour ambiguity; planner hover geometry,
margins, reach failure and minimum clearance; and executor refusals (cancel,
unaccepted tip, moved robot, IK branch mismatch, wrong tool) and the tilt stop.

## Not done / next

- Physical tip calibration and verification; first supervised hover.
- Side camera re-registration, then set `accepted_for_targeting`.
- Overhead HSV profile bound to the C920 (built-in ranges worked on one frame).
- Closed-loop overhead end-effector alignment, descent and insertion (later stages).
- Collision checking covers only pipette points and arm-link origins, not full CAD.
