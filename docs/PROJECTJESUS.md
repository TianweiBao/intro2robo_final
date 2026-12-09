# PROJECT JESUS: how to save the pipetting proof

**Goal:** one real, repeatable run on the Gen3 lite. The robot picks the tube of the
requested color, inserts the tip 20 mm, aspirates water and withdraws.

**Rule:** new code from another branch goes through Step −1 before it touches hardware.

**Rule:** do the physical chain first, then perception. Each step has a pass check.
Don't start the next step until the current one passes. If a step fails, fix that
step. Don't add a workaround further down the chain.

---

## Why we are stuck (one paragraph)

We built precise camera gates on a foundation nobody has measured. The robot doesn't
know where the pipette tip is: the Kortex tool frame sits about 28 mm sideways and
164 mm above it. That is why the tool orientation is locked, why we hit the J6 limit
and why we need rim-teach workarounds. Payload was never set. No insertion has ever
happened, even by hand. Our tolerances (0.5 px, 1.5 mm withdrawal) aren't derived
from the real clearance (17 mm bore, about ±5 mm around the tip).

---

## Step −1: Skeptical intake review of the new branch (1–2 h)

New code arrives on a separate branch. **Treat it as unverified until this step
passes.** No code from an unreviewed branch runs on the robot or the motor.

### 1. Protect the current work first
```powershell
git status                                   # must show nothing uncommitted
git add -A; git commit -m "Checkpoint before intake review"   # if it doesn't
git fetch origin
git worktree add ..\intro2robo_review origin/NEW_BRANCH       # review side by side
```
Use a worktree; don't switch this checkout. Local `data/` and `outputs/` stay
untouched. Code that fails in the clean worktree because it needs untracked files
has a hidden dependency, and that counts as a finding.

### 2. See what actually changed
```powershell
git log --oneline Alec_RGBTest..origin/NEW_BRANCH
git diff --stat Alec_RGBTest...origin/NEW_BRANCH
git diff Alec_RGBTest...origin/NEW_BRANCH -- config/          # calibration/config edits
git diff -G "toleran|threshold|gate|limit|max_|min_|margin" --stat Alec_RGBTest...origin/NEW_BRANCH
```

### 3. Red flags. Any one means HOLD for hardware until it is explained
- Tolerances, gates or limits changed without a measured reason (the "a test
  failed, so loosen it" pattern).
- Edits to active calibration/setup files (`physical_calibration.json`,
  `physical_plate_frame*.json`, `object_frames_physical.json`, `proof_of_concept.json`,
  `hardware_setup.json`) or deleted datasets/reports.
- A motion path that skips shadow mode, the typed `RUN` confirmation or
  `preflight.py`; new velocity/twist commands without a stop path.
- New hard-coded camera indices, COM ports or IPs.
- Imports from `scripts/` into `pipette_sim/`, or a second copy of logic that
  already exists (two versions will drift).
- Dependencies on `outputs/` or `data/` files that aren't in the branch.

### 4. Claims against evidence
For every claim in commit messages and docs ("works", "fixed", "validated"), label it:

| Label | Requires |
|---|---|
| **Hardware-verified** | a saved report from a real robot or camera run, with date and config hash |
| **Simulation-only** | a sim report; it proves logic, not physical accuracy |
| **Untested** | everything else, including "it ran on my laptop" without a saved report |

Only hardware-verified claims can change the route below.

### 5. Run it yourself (no hardware motion)
```powershell
conda activate kinova
cd ..\intro2robo_review
python -m unittest discover -s tests         # record pass/fail counts here AND on Alec_RGBTest
python scripts/preflight.py --only config cameras
python scripts/run_pipetting_proof.py --backend sim --stop-after cycle
```
A test that passed on `Alec_RGBTest` and fails here is a regression; it's not "flaky".

### 6. Regauge the route
Map each change onto Steps 0–7 and decide using these rules:
- **Physical change** (new mount, camera, tool or holder): it invalidates Steps 1–2
  (tool offset, payload), the fiducial reference and every teach/preview. Redo them.
- **Delivers a step with hardware evidence:** that step can be marked done only if
  its own pass check is met by that evidence. Otherwise run the pass check anyway.
- **Adds perception, calibration or learning before Step 4 has passed:** it doesn't
  change the route. Park it for Step 7 or later, however good it looks.
- **Conflicts with the route** (for example a new approach that skips the TCP or
  the end-to-end run): keep the route unless the branch has hardware evidence
  that its approach already works end to end.

### 7. Write the verdict
Add an intake note of 5 lines at most to the handover: branch and commit hash, red flags,
test counts before and after, claim labels, and the verdict:
**ADOPT** / **ADOPT PARTS** (list them) / **HOLD**, plus which steps changed.
Merge adopted parts into a new branch from `Alec_RGBTest`; never merge over
uncommitted work.

**Pass:** the intake note exists, every red flag is resolved or explicitly parked,
and the route below has been updated or deliberately left unchanged.

### Bringing in Connor's later commits (repeat until he is done)
Work happens on `PROJECTJESUS`; Connor keeps committing to `Alec_RGBTest`.
Commits up to `3424223` are already merged. For each new batch:
```powershell
git switch PROJECTJESUS; git status                  # must be clean
git fetch origin
git log --oneline PROJECTJESUS..origin/Alec_RGBTest  # only the NEW commits
git merge origin/Alec_RGBTest                        # resolve conflicts keeping both sides
python -m unittest discover -s tests                 # compare counts with before the merge
```
Review only the new commits with points 2–6 above, and add one line to the intake
note. The plan isn't executed on hardware until Connor's final batch has passed this.

## Step 0: Freeze and clean up (30 min)

1. Commit the current branch. Move the working clone **out of OneDrive** (for
   example `C:\dev\intro2robo_final`); OneDrive sync corrupts `.git` and locks outputs.
2. Make one setup sheet (`config/hardware_setup.json`, or the top of the handover)
   with the actual values:
   - camera → device name → current index (side, wrist)
   - Nano COM port and the firmware it runs (`servo_reader` or `servo_reader_poc`)
   - robot IP; the conda environment for the controller and for MuJoCo
3. Fix the known clash: `config/proof_of_concept.json` says `side_source: 3,
   wrist_source: 2`, but the side camera is now **2**. Confirm visually, then
   either pass `--side-source/--wrist-source` explicitly or update the file.

**Pass:** anyone can read one sheet and know what is plugged in where.

## Step 1: Make the tool rigid (1 h)

1. Mount the pipette in a **keyed, clamped holder**, not friction from the gripper
   fingers alone. It must not rotate or slide under a firm push.
2. Put a paint/tape **witness mark** across the pipette and holder so slip is visible.
3. Weigh the full tool assembly (pipette, holder, servo, camera, supported cable) and
   estimate its center of gravity relative to the flange.
4. Strain-relieve cables to the bench so they don't pull the wrist.

**Pass:** the mass is under 0.5 kg, and the witness mark is unchanged after a few
manual pushes.

## Step 2: Tell the robot about its tool (1–2 h)

### 2a. Pivot (TCP) calibration
1. Fix a sharp point on the bench, such as a screw tip or a cone.
2. Jog the robot so the **pipette tip touches that point** from 5–6 clearly
   different wrist orientations (tilt ±20–30° about different axes).
3. Record and solve with the read-only script (it never moves the robot):

   ```powershell
   conda activate kinova
   python scripts/pivot_tcp_calibration.py capture --output-dir outputs/pivot_tcp_01
   # Enter = record the settled pose, u = undo, q = finish and solve
   python scripts/pivot_tcp_calibration.py solve outputs/pivot_tcp_01/poses.json --exclude 3
   ```

   It solves `R_i·t + p_i = p` by least squares. It reports the tip offset `t` in the
   current tool frame, the residual for each pose and a leave-one-out spread. It also
   warns when rotations are only about one axis (a hinge), because those can't
   determine `t`.
4. **Expected value:** the old rim teach implies roughly `t ≈ (0, +164, −30) mm`
   (the pipette sits sideways along tool +Y). A result tens of mm away means a bad
   touch or a slipped tool.

**Pass:** the script prints `PASSED` (≥5 poses, RMS ≤1 mm, max ≤2 mm, span ≥30°,
several rotation axes, leave-one-out ≤1 mm). Repeat once; `t` must agree within 1 mm.

### 2b. Enter it into Kortex
1. In the Kinova Web App (Configurations → Robot / Tool), set the **tool transform**
   to the measured tip offset `t`, and set **payload mass + CoG** from Step 1.
2. Re-read the tool pose and confirm it now reports the tip.

**Pass:** rotate the wrist ±20° about the tip in Cartesian mode. The tip must stay on
the bench point within 1–2 mm.

> This removes the fixed-orientation restriction, the 76 mm camera/tip excursion and
> most rim-teach offsets. Old teach/preview files are invalid afterward; don't reuse them.

## Step 3: Error budget (30 min, on paper)

Fill this in with measured numbers before trusting any gate:

| Source | Estimate | How to measure |
|---|---|---|
| Tube bore radius minus tip radius at 20 mm depth | ~5 mm | calipers |
| Robot repeatability at tip | ? | Step 4 repeat test |
| TCP calibration residual | ? | Step 2a |
| Holder slip / flex | ? | witness mark, push test |
| Camera → base (if used) | ? | fiducial check, Step 6 |

**Rule:** the sum of the errors must be under the clearance, with 2× margin. Set
gates from this table. Withdrawal and transit do **not** need precision. Use
`precise=False` for `withdraw()` in `pipette_sim/proof_hardware.py`.

## Step 4: Dumb end-to-end run, no cameras (2 h). THE KEY MILESTONE

1. Build a **locating jig** for the rack: taped outline, clamped wood stops or a
   printed corner. The rack always goes back to the same place.
2. Jog and record, for each of the 4 slots: **hover** (10 mm above the rim) and
   **insert** (20 mm below the rim).
3. Play back hover → insert → withdraw, slowly, on an **empty tube**, 5 times per slot.
4. Add water. Play back one slot with the motor cycle
   (`LegacyCyclePipette`, COM port from Step 0). Watch the liquid rise.

**Pass:** 5/5 dry insertions per slot with no contact, and visible water aspirated.
**This is already a demo.** Record video now.

## Step 5: Add color choice, rack still in the jig (2 h)

1. Use **one** camera (side or overhead) only to answer "which slot is red?". Reuse the
   existing HSV code. The slot positions come from Step 4, not from the camera.
2. Command the taught hover/insert for that slot.

**Pass:** 3 runs with tubes shuffled between runs; the correct color every time.

## Step 6: Add safety and preflight (1–2 h)

`scripts/preflight.py` sends no motion and refuses a run unless all of these hold:
- robot reachable, `SINGLE_LEVEL_SERVOING`, arm ready, no faults; Kortex tool
  transform and payload equal the Step 1–2 values; motor temperatures logged
- each camera found by **DirectShow name/USB id** (not index), opens at its profile
  size and isn't blank; `proof_of_concept.json` indices match the cameras found
- **bench fiducial:** spare ArUco tag 15, fixed to the bench in the side view, is
  within 3 mm of its recorded corners (this catches a bumped camera)
- the Nano port exists (poc firmware must answer HELLO; legacy needs `--cycle-pipette`)
- **tip check:** jog the tip onto the pivot point; the reported tool point must be
  within 2 mm of it (this catches a slipped tool or a wrong Kortex tool transform)

```powershell
copy config\hardware_setup.example.json config\hardware_setup.json   # fill in once
python scripts/preflight.py --list-devices      # camera names/USB ids, COM ports
python scripts/preflight.py --record-fiducial   # once, right after validating calibration
python scripts/preflight.py                     # before EVERY hardware run
```

**Pass:** it prints `READY` (exit 0). Unplug or move one item; preflight names
exactly what is wrong.

## Step 7 (only if time remains): movable rack

1. Remove the jig; localize the rack with the side camera tags and the current
   `calibration_workflow.py` registration. The 0.66 px intrinsics are fine; judge by
   the Step 3 budget, not the 0.5 px gate.
2. Run `scripts/run_pipetting_proof.py --backend hardware --stop-after aligned`
   first, then `--stop-after cycle`, then `--wet`.

**Pass:** 3 successful runs at 2 rack placements.

---

## Do-not list
- Don't recalibrate cameras unless a measured error in the Step 3 budget demands it.
- Don't tighten a tolerance without a reason from the budget.
- Don't move the camera, holder or jig after the steps that depend on them; if you
  must, redo the affected step and its pass check.
- Don't start new strategy documents. Update the handover in a few lines.
- Keep someone at the e-stop for every motion run.

## Demo fallback ladder
If time runs out, demo the highest step that passed:
Step 4 (taught pipetting) → Step 5 (color-selected) → Step 7 (movable rack).
Simulation results support the story but don't replace a physical run.
