# Autonomous pipetting with a Kinova Gen3 lite

A Kinova Gen3 lite holds a manual 1000 µL pipette from above. It finds a coloured tube in a rack
with an overhead camera, inserts the tip, draws liquid with a servo-driven plunger, carries it to
a petri dish located by an ArUco tag, and dispenses it. Each step waits for a typed operator
approval.

**Status (2026-12-09):** the full sequence has been run on hardware, including a two-colour run
(red, then blue) in which both liquids reached the dish. Dispensed volume has not been measured.

| Overhead hover plan (red tube) | Transfer plan (blue tube → dish) |
|---|---|
| ![Hover plan](docs/media/hw_hover_plan.jpg) | ![Transfer plan](docs/media/hw_transfer_plan.jpg) |

The sections below cover:

1. [Simulation](#1-simulation): set up, run, record and view
2. [Calibration](#2-calibration): overhead camera, then pipette tip
3. [Running the real test](#3-running-the-real-test): one command, from hover to dispense

The current working state, open issues and evidence for each result are in
[docs/handoff_2026-12-08_pipetting_proof.md](docs/handoff_2026-12-08_pipetting_proof.md). The old
detailed README is archived at [docs/archive/README_detailed_2026-12-09.md](docs/archive/README_detailed_2026-12-09.md).

All commands are for **Windows PowerShell**, run from the repository root.

---

## 1. Simulation

A MuJoCo model of the arm with the top-grasp pipette mount, the tube rack, the dish and the fixed
overhead C920 camera. It runs the scripted task (pick a colour, aspirate, dispense into the dish)
in randomized scenes.

### Set up (once)

```powershell
py -3.13 -m venv .venv-sim
.venv-sim\Scripts\python -m pip install -r requirements.txt     # pins mujoco==3.17.0
$env:MUJOCO_GL = "glfw"                                          # needed for rendering on Windows
```

### Run

| Action | Command |
|---|---|
| Rebuild the scene after editing models or `pipette_sim/specs.py` | `.venv-sim\Scripts\python scripts\build_scene.py` |
| Deterministic checks (model, reach, scripted task, randomized scenes) | `.venv-sim\Scripts\python scripts\check_scene.py` |

`check_scene.py` writes `outputs\check_report.md`, `outputs\task_demo.mp4` and
`outputs\randomization_examples.png`. Current result: 6/9 checks pass. The travel poses above
tubes 1 and 2 are out of reach at the configured travel height with the longer top-grasp tool.
This is a known limitation of the simulation; the real robot is not affected.

![Randomized simulation scenes: side and overhead camera views](docs/media/sim_randomization.jpg)

### Record a video

```powershell
.venv-sim\Scripts\python scripts\record_sim.py --scene 1                       # -> outputs\sim_scene1.mp4
.venv-sim\Scripts\python scripts\record_sim.py --scene 3 --output outputs\my_run.mp4
```

It saves only runs that complete. If a scene fails, try another `--scene` number. A
recording takes several minutes. Example: [docs/media/sim_task.mp4](docs/media/sim_task.mp4).

### View interactively

```powershell
.venv-sim\Scripts\python scripts\view_scene.py                          # browse the scene
.venv-sim\Scripts\python scripts\view_scene.py --demo --colors red blue # watch the scripted task
.venv-sim\Scripts\python scripts\view_scene.py --demo --randomize --seed 4
```

Viewer controls: double-click a body to select it; Ctrl+right-drag pushes it. Tab hides the
side panels. In the *Rendering* panel, group 3 shows the collision shapes.

---

## 2. Calibration

### Robot environment (once)

```powershell
py -3.13 -m venv .venv-kinova
.venv-kinova\Scripts\python -m pip install numpy opencv-python mujoco pyserial==3.5
.venv-kinova\Scripts\python -m pip install https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.6.0/kortex_api-2.6.0.post3-py3-none-any.whl
.venv-kinova\Scripts\python -m pip install protobuf==3.20.3
$py = ".venv-kinova\Scripts\python"
```

Pip prints a warning about the protobuf version. That combination works, so ignore it.
- **Network:** the robot is at `192.168.1.10`, and its web app (http://192.168.1.10) is used
  for manual jogging.
- **Password:** scripts ask for it, or read it from `$env:KINOVA_PASSWORD`. Never commit it.
- **Arm check:** `& $py scripts\arm_preflight.py --telemetry` is a read-only check of the
  connection, joints and faults.
- **Where to run:** run robot scripts from a standalone PowerShell window, not the VS Code
  terminal, and keep a hand on the E-stop during any motion.

**Find the devices again after replugging USB.** Camera indices and COM ports change.
- **Overhead C920:** this laptop currently uses camera index **0**. Index 1 is a virtual
  "sharing camera".
- **Arduino Nano:** it appears as a `USB-SERIAL CH340` port, currently **COM5**. To list the
  ports:
  ```powershell
  Get-CimInstance Win32_PnPEntity | Where-Object Name -match "\(COM\d+\)" | Select-Object Name
  ```

**Hover only** (used by the calibration checks below). It moves the tip 10 mm above a tube's
rim after you type `HOVER`:
```powershell
& $py scripts\plan_top_grasp_hover.py --overhead-source 0 --overhead-backend dshow --color red `
    --tip-calibration <tip json> --live-robot --execute --confirm-route-clear `
    --skip-after-hover-capture --output-dir outputs\hover_check_red
```

### 2a. Overhead camera (do this only after the camera has moved)

The camera needs three calibrations. Each produces candidate files; nothing changes the active
configuration until you edit `config/top_grasp_hover.json`.

![Overhead view used for plate registration](docs/media/overhead_registration_view.jpg)

1. **Intrinsics and plate registration** (guided; no robot motion):
   ```powershell
   & $py scripts\calibration_workflow.py --setup overhead-c920 --source 0 --backend dshow `
       --grid-spec config\plate_grid_points_1inch_candidate.json
   ```
   - Follow the prompts to capture the ChArUco board (24 training views, 8 check views) for
     the intrinsic fit.
   - Then take a clear photo of the full plate and click the numbered hole centres: **K** skips
     a hidden hole, **S** saves.
   - The workflow fits the camera-to-base registration and checks it against holes it held out.
   - Output: `outputs\calibration_overhead-c920_<utc>\`.
   - If the intrinsics are still valid (same focus and zoom), add `--intrinsics <existing
     intrinsics.json>` to re-register only.
2. **Activate it.** In `config/top_grasp_hover.json`, set these fields in the `overhead` section:
   - `intrinsics` and `registration` to the new files;
   - `bundle` to a folder holding `intrinsics.json`, `profile.json`, `registration.json`,
     `validation.json` and a `manifest.json` with their SHA-256 hashes. The planner refuses to
     run if any of these files changes.
3. **Rim-height correction.** The plate registration is fitted at plate level, but tube openings
   sit 181.6 mm higher. An affine correction fixes the error at that height:
   1. Hover over a tube with the **hover-only** command above.
   2. Jog the tip in the web app until it is centred over the opening, translating only.
   3. Record the point:
      ```powershell
      & $py scripts\record_rim_target_point.py record --live --from-plan outputs\<hover>\plan.json --tube red --confirm-centred
      ```
   4. Repeat over several tubes and rack positions; aim for 7 or more points covering the
      working area.
   5. Review, then fit:
      ```powershell
      & $py scripts\record_rim_target_point.py summary
      & $py scripts\record_rim_target_point.py fit
      ```
   6. Put the new fit file and its SHA-256 hash in `overhead.rim_xy_correction`, along with the
      registration's hash. The planner refuses tube openings more than 40 mm outside the fitted
      area.

Active camera calibration:
- Intrinsics bundle: `outputs/overhead_c920_hover_trial_2026-12-08/`
- Registration: `outputs/calibration_overhead-c920_20261209T072704421317Z/`
- Rim correction: `outputs/rim_target_points/affine_fit_20261209T093933258354Z.json`

### 2b. Pipette tip (do this after any re-grip, re-mount or plunger repair)

This finds where the tip is relative to the robot's tool frame. The script only reads poses; you
jog the arm in the web app.

1. Seat the pipette fully and close the gripper. Put red and blue tubes in the rack, and don't
   move the rack until you're done.
2. For each tube, do this at θz ≈ **45°, 90° and 135°**: centre the tip in the opening at rim
   level without touching, then record. Raise the tip clear before rotating.
   ```powershell
   & $py scripts\calibrate_top_grasp_tip.py record --session outputs\top_grasp_tip_NN --group red  --height-above-plate-mm 181.61 --live --confirm-touching
   & $py scripts\calibrate_top_grasp_tip.py record --session outputs\top_grasp_tip_NN --group blue --height-above-plate-mm 181.61 --live --confirm-touching
   ```
3. Solve:
   ```powershell
   & $py scripts\calibrate_top_grasp_tip.py solve --session outputs\top_grasp_tip_NN --gate-profile hover_only
   ```
   - Check that the result is `"accepted": true` with RMS ≤ 2.5 mm and worst point ≤ 4 mm.
   - If one observation stands out, re-solve without it, giving a reason:
     `--exclude N --exclude-reason "..."`.
4. Hover check: run the **hover-only** command with the new calibration, and confirm by eye
   that the tip is centred over the opening.
5. Re-bind the aspiration safety approval to the new calibration. In
   `config/top_grasp_aspiration_candidate.json`, under `operator_verified_path`, set:
   - `tip_calibration` to the new file;
   - `tip_calibration_sha256` to its SHA-256 hash;
   - `evidence`: add a note describing your hover check.

   Get the hash with `Get-FileHash <file> -Algorithm SHA256`. The run refuses to start until
   this is updated.

Current tip calibration: `outputs/top_grasp_tip_09/tip_calibration_20261209T165352612701Z.json`.
It gives a tip position in the tool frame of (−12.9, −32.9, 185.1) mm, with RMS 1.76 mm.

### 2c. Pipette actuator (Arduino Nano)

The firmware is `servo_reader_poc/servo_reader_poc.ino`. Plunger positions: release at
`RELEASE_US = 800`, press at `PRESS_US = 2400`. Don't go to 2500, where the gear slips.

```powershell
$cli = "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
& $cli compile --fqbn arduino:avr:nano servo_reader_poc
& $cli upload -p COM5 --fqbn arduino:avr:nano servo_reader_poc
& $py scripts\check_pipette_poc.py --port COM5        # bench test: press, then release
```

Opening the port resets the Nano, which drives the plunger to release, so keep your fingers
clear. If the horn slips, check the horn screw; it's secured with threadlocker.

---

## 3. Running the real test

**Before every run:**
- Rack and tubes are in view of the overhead camera, with coloured water in each source tube.
- The dish is no more than **390 mm** from the robot base along X; about (310, 110) mm works well.
- Dish tag 14 is face-up, clean, and **upright in the camera image** (rotated less than 60°).
- The plunger is released, the cable can sweep freely, and someone is on the E-stop.

### Step 1: dry run (arm moves; plunger does not)

```powershell
& $py scripts\run_pipetting_sequence.py --color red --tip-calibration <tip json> --dry
```

### Step 2: wet run, one or more colours

```powershell
& $py scripts\run_pipetting_sequence.py --color red blue --tip-calibration outputs\top_grasp_tip_09\tip_calibration_20261209T165352612701Z.json --motor-port COM5
```

For each colour, the command:
1. **Hover:** finds the tube's coloured ring with the overhead camera and moves the tip 10 mm
   above the rim. Type `HOVER` to approve.
2. **Aspirate:** presses the plunger, inserts 20 mm, releases to draw liquid, then withdraws.
   Type `ASPIRATE`.
3. **Transfer:** lifts, finds dish tag 14, carries the liquid over, descends to 25 mm above the
   dish, then dispenses and resets. Type `DISPENSE`.

Approval and planner behaviour:
- The run stops at the first failure and never retries automatically.
- Every plan is checked for collisions, joint limits and singular poses before you approve.
- Before any motion, the run checks that the tip calibration matches the aspiration approval
  in the config.
- Reports go to `outputs\pipetting_run_<utc>\[<n>_<colour>\]{hover,aspiration,transfer}\`.

| Option | Meaning |
|---|---|
| `--color red blue green` | tubes to transfer, in order (one or more) |
| `--motor-port COM5` / `--dry` | Nano port, or run without the plunger |
| `--overhead-source 0` | overhead camera index (default 0) |
| `--insertion-depth-mm 20` | insertion depth below the rim |
| `--show-commands` | print the underlying commands only |

**If something stops:**

| Message | Fix |
|---|---|
| `No <colour> region ... in the overhead image` | Wrong camera index (use `--overhead-source`), or the ring is hidden. |
| `outside the fitted area` | Move the rack back toward where the rim correction was fitted. |
| `no_valid_dish_plan` | The dish is too far away; move it to X ≤ 390 mm. |
| `Dish tag 14 failed image-quality checks: upright False` | Turn the dish so the tag is upright in the image. |
| `operator_verified_path is bound to a different tip calibration` | Re-bind it after recalibrating (section 2b, step 5). |

If the transfer step fails after a successful aspiration, the arm stays at the hover with liquid
in the tip. Fix the cause, then run only the transfer:

```powershell
& $py scripts\run_top_grasp_transfer.py --aspiration-report outputs\<run>\aspiration\report.json --overhead-source 0 --overhead-backend dshow --motor-port COM5 --execute --output-dir outputs\<run>\transfer2
```

---

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | command-line entry points (the ones above, plus older tools kept for reference) |
| `pipette_sim/` | planning, vision, calibration and simulation library |
| `models/` | MuJoCo models (`scene.xml` is generated by `build_scene.py`) |
| `config/` | active configuration: hover, aspiration and transfer settings, geometry |
| `servo_reader_poc/` | Arduino Nano plunger firmware |
| `outputs/` | run reports and calibrations (git-ignored) |
| `docs/media/` | README images and video; `docs/media/outputs/` holds every image and video moved out of `outputs/` (git-ignored) |
| `tests/` | `.venv-kinova\Scripts\python -m unittest discover -s tests` (some older simulation tests expect the removed wrist camera) |

## Media

| File | What it shows |
|---|---|
| [SingleColorRun.mp4](docs/media/SingleColorRun.mp4) | Real robot: single-colour run, from hover to dispense into the dish |
| [TwoColorRun3x.mp4](docs/media/TwoColorRun3x.mp4) | Real robot: two-colour run (red, then blue) into the dish, 3x speed |
| [TwoColorPetri.jpg](docs/media/TwoColorPetri.jpg) | Real robot: dish after the two-colour run; red and blue mixed into one purple drop on the tag |
| [task_demo.mp4](docs/media/task_demo.mp4) | Simulated three-phase task: red, blue, then green into the dish |
| [sim_top_grasp_scene1.mp4](docs/media/sim_top_grasp_scene1.mp4) | Simulated transfer with the top-grasp pipette mount (randomized scene 1) |
| [overhead_plan.png](docs/media/overhead_plan.png) | Real overhead camera: hover plan over the red tube, with the selected opening and planned tip |
| [view_overhead.png](docs/media/view_overhead.png) | Simulated overhead camera view of the rack, dish and pipette |
| [view_overview.png](docs/media/view_overview.png) | Simulated overview of the arm, rack and dish |
| [rack_placement_guide.png](docs/media/rack_placement_guide.png) | Earlier side-camera rack placement guide (ArUco overlay); not used by the current overhead pipeline |

Every other image and video from past runs is in `docs/media/outputs/`, which is git-ignored and
on this laptop only. `MOVED_FROM_OUTPUTS.txt` in that folder lists the original paths.
