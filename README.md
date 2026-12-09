# Closed-Loop Wrist RGB-D Visual RL Water Pick-and-Pour with AgileX PiPER-X + Orbbec Gemini 305 (MuJoCo)

An **AgileX PiPER-X** (6-DoF) arm equipped with its **AGX parallel 2-finger gripper** observes the workspace exclusively through a **wrist-mounted Orbbec Gemini 305 RGB-D camera** (`94° H × 68° V` RGB, `88° H × 65° V` stereo depth, 16:10, mounted via `models/assets/piper_x/meshes/piper_x_gemini305_wrist_mount.stl` tilted `18°` inward toward the fingertips).

One uncapped 50 mL clear/frosted polypropylene tube filled with water is **randomly inserted into one of the three holes** of a `#FC9A32` 3D-printed rack (`models/printable/tube_rack_65mm.stl`, 65 mm pitch). Using only the wrist-mounted Gemini 305 RGB-D stream (`256×160`) and robot joint proprioception (`13-D`), the recurrent visual RL policy:
1. Localizes and **side-grasps** the water tube from whichever rack hole it occupies (at a fixed `15°` downward wrist pitch keeping parallel finger pads vertical and providing comfortable `joint4` margins),
2. **Lifts** the tube cleanly out of the rack,
3. **Transfers** it smoothly near the `#FC9A32` 3D-printed destination dish (`models/printable/pour_dish_70mm.stl`), and
4. **Wrist-rolls (`joint6`)** to pour the water cleanly into the dish (`>= 80%` poured, `<= 10%` spill, while firmly holding the tube).

![PiperX mid-pour](docs/pour_piperx_wrist_midpour_side.png)

---

## Quick Start

```bash
conda activate mujoco
pip install -r requirements.txt

# 1. Regenerate models/pour_scene_shared.xml & verify physics/FOV across all 3 holes + 12 randomized scenes
python scripts/build_pour_scene.py
python scripts/check_pour_scene.py

# 2. Evaluate the trained wrist RGB-D visual RL policy & render 3-panel demo video
python scripts/eval_pour_policy.py \
  --ckpt outputs/pour_rl_piperx_wrist/visual_ppo_best.pt \
  --no-visual-dr \
  --out-video outputs/pour_visual_rl_piperx_wrist_clean_demo.mp4
```

---

## 3-Stage Wrist RGB-D Visual RL Pipeline

Training runs end-to-end in headless EGL MuJoCo (`MUJOCO_GL=egl`):

1. **Stage 1 — Privileged PPO Teacher** (`rl/ppo.py`, `48-D` state → `6-D` 10 Hz Cartesian/yaw/wrist-roll/gripper deltas):
   ```bash
   python scripts/train_pour_teacher.py --out-dir outputs/pour_rl_piperx_wrist
   ```
2. **Stage 2 — Eye-in-Hand RGB-D Visual Pretraining + On-Policy Recurrent DAgger** (`rl/dagger.py`, 5-ch `[R, G, B, depth_norm, depth_valid]` Stride-4 ResNet-18 FPN + GroupNorm + CoordConv + Stride-4 Metric Depth injection + 32-keypoint Spatial Softmax + visibility-masked camera-frame 3D auxiliary supervision + GRU memory with periodic on-policy encoder refresh):
3. **Stage 3 — Asymmetric Visual PPO Fine-Tuning** (`rl/asym_ppo.py`, wrist RGB-D GRU actor + privileged `48-D` MLP critic):
   ```bash
   python scripts/train_pour_visual.py \
     --teacher outputs/pour_rl_piperx_wrist/teacher_best.pt \
     --out-dir outputs/pour_rl_piperx_wrist \
     --lr-encoder 0.0 \
     --ppo-updates 32
   ```

---

## Benchmark Summary (`outputs/pour_rl_piperx_wrist/`)

| Stage / Metric | Result | Notes |
|---|---|---|
| **Stage 1 Privileged PPO Teacher** (`teacher_best.pt`) | **100.0% success** | `94.7%` mean water poured, `0.1%` spill, `100%` hold (`147k` steps) |
| **Stage 2A Wrist RGB-D Encoder** (`256×160` RGB-D + clear-tube depth dropout) | **7.4 mm tube / 11.1 mm dish 3D RMSE** | `99.9%` visibility accuracy across `t=0` and mid-trajectory wrist views |
| **Stage 2B / 3 Visual Policy Validation** (`visual_ppo_best.pt`) | **91.7% success** | `90.8%` mean water poured, `2.3%` spill, `100%` hold under full DR |
| **Held-Out 60-Episode Benchmark (Full Visual + Depth + Extrinsic DR)** | **96.7% success (58/60)** | `93.4%` mean poured, `0.7%` mean spill, `100%` hold (`slot_1: 95%`, `slot_2: 95%`, `slot_3: 100%`) |
| **Held-Out 60-Episode Clean Benchmark** (`--no-visual-dr`, `±4 cm / ±10°` poses) | **96.7% success (58/60)** | `94.4%` mean poured, `0.8%` mean spill, `5.8 mm` `t=0` tube / `6.7 mm` dish XY error (`slot_1: 100%`, `slot_2: 95%`, `slot_3: 95%`) |

---

## Repository Layout

```text
models/
  piper_x_only.xml            AgileX PiPER-X 6-DoF + AGX parallel 2F gripper + Gemini 305 wrist mount MJCF
  pour_scene_shared.xml       Generated MuJoCo scene (#FC9A32 STL rack & dish @ r=0.46 m, 1 water tube)
  printable/                  Watertight 2-manifold STLs (tube_rack_65mm.stl, pour_dish_70mm.stl)
  assets/piper_x/             AgileX PiPER-X & AGX gripper meshes + piper_x_gemini305_wrist_mount.stl
pour_sim/                     MuJoCo wrapper, Gemini 305 RGB-D simulator, analytical pouring, PiperX IK, DR & Gymnasium env
rl/                           Teacher PPO, 5-ch RGB-D Stride-4 FPN + Spatial Softmax + GRU policy, DAgger & Asymmetric PPO
scripts/                      Scene build/check, STL exporters, 3-stage training & 3-panel evaluation/video scripts
deploy/                       ROS 2 deployment on the real PiPER-X + Gemini 305 (see deploy/README.md)
outputs/                      Trained checkpoints (pour_rl_piperx_wrist/), eval reports & 3-panel demo videos
```
