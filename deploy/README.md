# Deploying the wrist RGB-D pour policy on the PiPER-X + Gemini 305 (ROS 2)

This folder runs the trained student policy (`outputs/pour_rl_piperx_wrist/visual_dagger_best.pt` by default;
`visual_ppo_best.pt` has the same actor) on the real AgileX PiPER-X with the wrist-mounted Orbbec Gemini 305.

| File | What it does |
|---|---|
| `ros2_pour_node.py` | The ROS 2 node: sensors → policy → `/control/joint_states`, with startup checks, go-to-ready, stop rule, optional return-to-rack, recording |
| `pour_controller.py` | ROS-free core shared by everything here: image conversion, policy + IK (identical to `PourEnv.step`), stop rule, scripted motions, recorder |
| `check_wrist_cam.py` | Compares one real RGB-D frame with the sim wrist camera at the same joint angles; reports depth/pitch errors and where the policy sees the labware |
| `sim_closed_loop_test.py` | Runs `pour_controller.py` closed-loop in MuJoCo with camera-format inputs (1280×800 RGB, depth in mm) |

## How real data is matched to the sim

| | Real (driver) | Policy / sim |
|---|---|---|
| Color | `/camera/color/image_raw`, rgb8, 1280×800 (16:10, 94°×68°) | resized to 256×160 |
| Depth | `/camera/depth/image_raw`, 16UC1 in mm, **aligned to color** | center-pixel downsample to 256×160, 0.1 mm units, 0 = invalid, valid 0.055–1.2 m |
| Joints | `/feedback/joint_states` `joint1..6` (rad) | same names and convention (AgileX `agx_arm_urdf`); checked at startup |
| Gripper | `gripper` = total width (m), 0–0.1 | finger half-opening: open 0.032 m (64 mm), closed 0.010 m (20 mm) |
| Commands | `/control/joint_states`: arm joints each step; `gripper` width + effort when it changes > 2 mm | 6-D action integrated on the grasp-center pose, solved with the same IK as training |
| Rate | `--rate-hz 5` (default) | trained at 10 Hz. Each step moves as far as in training, so 5 Hz is half speed |

The policy has no "done" output (the sim ends episodes using privileged state), so the node stops when the
policy's own poured estimate is ≥ 0.85 for 3 steps, or after 135 steps, or when you press Enter.

## 0. One-time setup on the robot PC

1. ROS 2 Humble or Jazzy, with these built in a workspace:
   - [agx_arm_ros](https://github.com/agilexrobotics/agx_arm_ros), branch `ros2` (arm + AGX gripper driver).
   - [OrbbecSDK_ROS2](https://github.com/orbbec/OrbbecSDK_ROS2), branch `v2-main` (Gemini 305 needs v2; install its udev rules).
2. Python: `rclpy` is built for the system Python, so the conda env `mujoco` (3.11) can't import it. Use a venv
   that sees the ROS packages:
   ```bash
   source /opt/ros/$ROS_DISTRO/setup.bash
   python3 -m venv --system-site-packages ~/piperx_venv
   source ~/piperx_venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy the checkpoint: `outputs/` is git-ignored, so copy `outputs/pour_rl_piperx_wrist/visual_dagger_best.pt`
   to the same path on the robot PC.
4. GPU is optional. On CPU the policy step takes about 8 ms with 4 torch threads (`--cpu-threads`, default 4).
   With torch's default of one thread per core it took ~700 ms on the lab machine's Core Ultra 9.

## 1. Launch the drivers

Arm (activate the CAN interface first, as in the agx_arm_ros README):
```bash
ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py can_port:=can0 arm_type:=piper_x \
  effector_type:=agx_gripper tcp_offset:='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]' speed_percent:=50
```
- `tcp_offset` must be all zeros, because the startup check compares the sim's flange pose with `/feedback/tcp_pose`.
- `speed_percent` is a second speed cap inside the arm. If it's too low, the arm lags its targets and the node
  stops on tracking error (> 0.6 rad). Treat 50 as a starting value to tune.

Camera (Gemini 305 uses the 301-series launch file):
```bash
ros2 launch orbbec_camera gemini_301_series.launch.py depth_registration:=true \
  color_width:=1280 color_height:=800 color_fps:=30 \
  depth_width:=1280 depth_height:=800 depth_fps:=30
```
- Color and depth fps must match for this camera family.
- `ros2 run orbbec_camera list_camera_profile_mode_node` lists the profiles your unit supports. Any 16:10 profile works.
- With registration on, depth must arrive at the color resolution. The node refuses unaligned depth, and also refuses any color stream that isn't 16:10.
- Check the topics with `ros2 topic list`. If aligned depth comes out on another topic, pass `--depth-topic`.

## 2. Shadow mode (nothing moves)

```bash
python3 deploy/ros2_pour_node.py --record deploy_runs
```
Check the startup lines:
- **FK check**: MuJoCo flange vs. `/feedback/tcp_pose` should be < 5 mm and < 2°. A larger error means the joint
  zero/sign convention or `tcp_offset` differs from the sim model. Live mode refuses to start in that case.
- **Camera**: depth encoding `16UC1` → 0.001 m/unit. Hold a flat target in front of the lens and compare the
  image-center depth with a tape measure. If it's off by 10×, set `--depth-units-m`.
- **Gripper**: a width must be reported (needs `effector_type:=agx_gripper`).
- **Step logs**: `est: tube=(x,y,z) dish=(x,y)` are the policy's estimates in the arm base frame (m). Compare
  them with where the labware actually is. Only the first few steps mean anything here, because the arm doesn't
  follow the commands.

## 3. Wrist-camera alignment check

```bash
python3 deploy/ros2_pour_node.py --live --ready-only --record deploy_runs   # moves to ready, saves a snapshot, stops
python3 deploy/check_wrist_cam.py --snapshot deploy_runs/<stamp>_live.npz --slot 2
```
This writes `outputs/wrist_cam_check.png`: real vs. sim RGB, a blend, real vs. sim depth, and a depth
difference map. Yellow circles are the nominal labware; crosses are the policy's estimates. It also prints:
- **Bench depth error (real − sim)**: more than ~1 cm means wrong depth units, camera mount, or base height. A
  top-vs-bottom difference means the camera pitch on the mount differs from the model's 18°.
- **Dish and rack offsets from nominal**: training covered ±4 cm in x and y and ±10° yaw. The rack-yaw estimate
  is coarse, so check the rack angle by eye against the slot markers too.
- **Nominal placement** in the arm base frame (x forward, y left): rack center (0.420, −0.187) m at 66° yaw,
  dish center (0.420, 0.187) m.

`check_wrist_cam.py` renders MuJoCo offscreen (EGL). On a machine without a GPU, copy the `.npz` to the lab
machine and run it there. Running it without `--snapshot` does a self-test on a randomized sim scene.

## 4. Live runs

```bash
python3 deploy/ros2_pour_node.py --live --record deploy_runs                    # empty tube first
python3 deploy/ros2_pour_node.py --live --return-to-rack --record deploy_runs   # then with the return
```
1. The node checks the arm, then moves to the training ready pose with the gripper open. The move is
   joint-space min-jerk at ≤ 0.3 rad/s; start near home so the path is clear.
2. It waits for **Enter**, then runs the policy. Enter again stops it.
3. After the stop rule fires, with `--return-to-rack` it runs a scripted sequence: rise, unroll, carry to the
   slot where the grasp happened, lower, open, back off, ready. Without it, the arm holds the pour pose.
4. It saves `deploy_runs/<stamp>_live.npz/.json` and exits. The arm holds its last target, and the driver stays
   enabled.

The recording holds every step's 256×160 RGB-D inputs, joints, actions, and aux estimates. The JSON holds the
checkpoint path and SHA-256, the git commit, the arguments, the stop reason, and the grasp pose.

### Safety behavior
- Dry run is the default. `--live` is required to publish anything.
- Before live motion: the FK check against the driver, the gripper must be present, and the images must be 16:10 and aligned.
- While moving: workspace box and per-step joint cap (as in training). Camera or joint data older than 0.3 s
  holds the arm (nothing is published). Joint tracking error above 0.6 rad ends the episode. The FK check runs
  every tick (2× tolerance) and stops on 5 bad ticks.
- Ctrl-C stops publishing. Keep the hardware E-stop in hand regardless.

## Sim check of this code path (2026-12-08, `visual_dagger_best.pt`)

`python deploy/sim_closed_loop_test.py --episodes 60 [--rate-hz 5|10] [--visual-dr] [--return-to-rack]`, with
±4 cm / ±10° labware randomization. Success is judged by the sim at the moment the deploy stop rule fires.

| Rate | Visual randomization | Success | Mean poured / spill | Notes |
|---|---|---|---|---|
| 10 Hz | yes | 60/60 (100%) | 97.2% / 0.4% | original eval of the same policy: 96.7% |
| 5 Hz | no | 57/60 (95%) | 94.9% / 5.1% | 3 failures, all slot 3 (tube knocked over at the grasp) |
| 5 Hz | yes | 54/60 (90%) | 97.7% / 2.3% | 3 lost the tube after pouring, 2 spilled > 10%, 1 poured outside the dish |

- **5 Hz is not free.** The arm path is the same as at 10 Hz, but the gripper and the water move at their own
  speed, so each policy step sees slightly different dynamics. Re-running two of the failed episodes at 10 Hz
  succeeded. Use `--rate-hz 10` once the half-speed runs look safe.
- **Return to rack:** 27/28 when the tube was still held at the stop (seated within 0.3–4.5 mm of the slot
  center). The one miss was a tube that had slid along the fingers during the pour and dropped while unrolling.

## Things not yet verified on hardware
- Topic names and message fields come from the agx_arm_ros and OrbbecSDK_ROS2 docs. The node was tested here
  with stand-in ROS modules driven by MuJoCo, not with real ROS.
- Depth units: the Orbbec docs don't state them. The node assumes mm for integer depth (`--depth-units-m`).
- joint6 limit: the model allows ±170°, but AgileX's camera-variant URDF says ±120°. The pour rolls to about
  123°. If your arm is limited to 120°, pass `--joint6-limit-deg 120`; the policy's roll will then be capped
  there. The node also warns when the driver flags a joint at its limit.
- Grip force: the sim gripper squeezes at about 4.7 N, and the driver accepts 0.5–3.0 N (`--grip-effort`,
  default 2.0). If the tube slips during the pour, try 3.0.
