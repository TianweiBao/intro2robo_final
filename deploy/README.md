# Physical Kinova Gen3 lite + Overhead Logitech C920 Deployment Runbook (ROS 2)

This folder deploys our trained closed-loop visual RL policy (`VisualStudentPolicy`, trained via Stage 1 Privileged PPO Teacher → Stage 2 Visual DAgger → Stage 3 Asymmetric Visual PPO) onto the physical Kinova Gen3 lite using ROS 2 (`ros2_kortex`) and the course `project_cameras` USB webcam package.

## Task & Hardware Setting
- **Labware**: `#FC9A32` 3D-printed 3-hole rack (`models/printable/tube_rack_65mm.stl`, 65 mm pitch) and 70 mm destination dish (`models/printable/pour_dish_70mm.stl`).
- **Tube & Liquid**: 1 uncapped clear/frosted polypropylene 50 mL Falcon tube filled with water, randomly placed in any of the 3 rack holes (`slot_1`, `slot_2`, `slot_3`).
- **Manipulation**: Horizontal Side-Grasp + Wrist-Roll Pour + Return-to-Rack (`grasp_mode="side"`, `layout="shared"`).
- **Primary Checkpoint**: `outputs/pour_rl_water_side/visual_ppo_best.pt`
  - Ready EE Pose (`grasp_center`): `(0.42, 0.00, 0.17) m`, yaw `0°`, roll `0°`, gripper open `0.55 rad`.
  - Nominal Floating Overhead C920 Pose (`base_link`): `(0.36, 0.00, 0.94) m` looking straight down at `(0.36, 0.00, 0.05) m`.

> **Updating to measured physical setup**: Once your overhead C920 bracket, rack, and dish are mounted and measured relative to `base_link`, update `SHARED_OVERHEAD_CAM_POS`, `SHARED_OVERHEAD_CAM_TARGET`, `SHARED_RACK_RADIUS/THETA_DEG`, and `SHARED_DISH_RADIUS/THETA_DEG` in `pour_sim/specs.py`, then run `python scripts/build_pour_scene.py`.

## 1. Camera & Workspace Alignment

1. Start the USB webcam node (`project_cameras` / `v4l2_camera`) and verify `/image_raw`.
2. Save one overhead frame (`lab_c920.png`) with the `#FC9A32` rack, 1 tube, and `#FC9A32` dish on the bench, then run:
   ```bash
   python3 deploy/calibrate_overhead_cam.py \
     --real-image lab_c920.png \
     --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt
   ```
3. Inspect `outputs/overhead_alignment_check.png`:
   - Verify the real rack slots (`S1..S3`) and `DISH` align within `±4 cm / ±10°` of the yellow guides.
   - Verify cyan `PRED_TUBE` lands on the single occupied tube and magenta `PRED_DISH` lands on the dish.

## 2. Shadow Mode (Dry-Run) Check

With `ros2_kortex` and `project_cameras` running, launch the node in safe **dry-run shadow mode** (sends zero commands):

```bash
python3 deploy/ros2_pour_node.py \
  --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt \
  --dry-run \
  --image-topic /image_raw \
  --joint-states-topic /joint_states
```

## 3. Live Physical Execution Progression

1. Move the Kinova to the side-grasp ready posture (`(0.42, 0.00, 0.17) m`, open fingers `0.55 rad`).
2. Test with an **empty 50 mL tube** first at 50% speed:
   ```bash
   python3 deploy/ros2_pour_node.py \
     --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt \
     --live \
     --speed-scale 0.5
   ```
3. Once pick → lift → transfer → roll-pour → return-to-rack is confirmed clean across all 3 holes, test with water while keeping the hardware E-stop in hand.
