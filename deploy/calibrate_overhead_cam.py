"""Overhead Logitech C920 alignment & offline shadow-mode diagnostic utility.

Two uses in the lab BEFORE running live closed-loop control on the Kinova Gen3 lite:
  1. Compare a captured real overhead C920 frame side-by-side against MuJoCo's nominal overhead
     view of the #FC9A32 `tube_rack_65mm.stl` and `pour_dish_70mm.stl` (or update
     SHARED_OVERHEAD_CAM_POS / SHARED_RACK_* / SHARED_DISH_* in pour_sim/specs.py to match your bracket).
  2. Run the trained VisualStudentPolicy's auxiliary head on a real overhead snapshot to inspect
     its predicted water-tube XY, rack slot XY, dish XY, and rack yaw before moving the robot!

Example:
    python3 deploy/calibrate_overhead_cam.py --real-image lab_c920.png --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from deploy.ros2_pour_node import VisualPourController  # noqa: E402
from pour_sim import specs as S  # noqa: E402
from pour_sim.sim import POUR_SCENE_SHARED_XML, POUR_SCENE_XML, PourSim  # noqa: E402


def project_world_to_overhead_px(sim: PourSim, pts_world: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pinhole projection from world XYZ to MuJoCo `overhead` camera pixels (u, v)."""
    cid = sim.model.cam("overhead").id
    cam_pos = sim.data.cam_xpos[cid]
    cam_R = sim.data.cam_xmat[cid].reshape(3, 3)
    fovy = np.radians(sim.model.cam_fovy[cid])
    fy = 0.5 * height / np.tan(0.5 * fovy)
    fx = fy
    cx, cy = 0.5 * width, 0.5 * height

    uv = []
    for p in pts_world:
        pc = cam_R.T @ (p - cam_pos)
        depth = -pc[2]
        u = cx + fx * (pc[0] / max(depth, 1e-4))
        v = cy - fy * (pc[1] / max(depth, 1e-4))
        uv.append([u, v])
    return np.asarray(uv, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-image", type=Path, default=None, help="Path to captured real C920 overhead PNG/JPG")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "outputs" / "pour_rl_water_side" / "visual_ppo_best.pt")
    ap.add_argument("--grasp-mode", choices=["side", "top_down"], default=None)
    ap.add_argument("--slot-idx", type=int, choices=[0, 1, 2], default=1, help="Slot index (0..2) for sim reference")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "overhead_alignment_check.png")
    args = ap.parse_args()

    grasp_mode = args.grasp_mode
    layout = "shared"
    if args.ckpt.exists():
        meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        mcfg = meta.get("config", {})
        grasp_mode = grasp_mode or meta.get("grasp_mode") or mcfg.get("grasp_mode", "side")
        layout = meta.get("layout") or mcfg.get("layout", "shared")
    grasp_mode = grasp_mode or "side"
    layout = "shared" if (layout == "shared" or grasp_mode == "side") else "compact"

    xml_path = POUR_SCENE_SHARED_XML if layout == "shared" else POUR_SCENE_XML
    sim = PourSim(xml_path=xml_path, grasp_mode=grasp_mode)
    sim.reset(slot_idx=args.slot_idx)
    w, h = 640, 360
    sim_rgb = sim.render("overhead", w, h)
    ready_q = sim.arm_q

    if args.real_image is not None and args.real_image.exists():
        real_img = np.asarray(Image.open(args.real_image).convert("RGB").resize((w, h), Image.BILINEAR))
    else:
        print(f"No --real-image supplied; using MuJoCo overhead image ({grasp_mode}/{layout}, slot_{args.slot_idx+1}) as self-test.")
        real_img = sim_rgb.copy()

    pts = np.array([sim.slot_pos(i) for i in range(S.N_SLOTS)] + [sim.dish_pos()])
    uv_nom = project_world_to_overhead_px(sim, pts, w, h)

    left = Image.fromarray(sim_rgb)
    right = Image.fromarray(real_img)
    dl, dr = ImageDraw.Draw(left), ImageDraw.Draw(right)

    for (u, v), lbl in zip(uv_nom, ("S1", "S2", "S3", "DISH")):
        r = 12 if lbl == "DISH" else 7
        for d in (dl, dr):
            d.ellipse((u - r, v - r, u + r, v + r), outline=(255, 255, 0), width=2)
            d.text((u + r + 2, v - 6), lbl, fill=(255, 255, 0))

    if args.ckpt.exists():
        ctrl = VisualPourController(args.ckpt, grasp_mode=grasp_mode, layout=layout)
        out = ctrl.compute_step(real_img, ready_q, ctrl.grip_open)
        pred_pts = np.array(
            [
                [out["aux_tube_xy"][0], out["aux_tube_xy"][1], 0.06],
                [out["aux_dish_xy"][0], out["aux_dish_xy"][1], 0.02],
            ]
        )
        uv_pred = project_world_to_overhead_px(sim, pred_pts, w, h)
        for (u, v), lbl, col in zip(uv_pred, ("PRED_TUBE", "PRED_DISH"), ((0, 255, 255), (255, 0, 255))):
            dr.ellipse((u - 9, v - 9, u + 9, v + 9), outline=col, width=3)
            dr.text((u + 11, v - 6), lbl, fill=col)
        print(
            f"Auxiliary perception check: "
            f"pred_tube_xy={out['aux_tube_xy'].round(3)} m, pred_dish_xy={out['aux_dish_xy'].round(3)} m, "
            f"pred_rack_yaw={out['aux_rack_yaw_deg']:.1f} deg, action={out['action'].round(3)}"
        )
    else:
        print(f"Checkpoint {args.ckpt} not found yet; showing nominal alignment overlay only.")

    sim.close()
    canvas = Image.new("RGB", (w * 2, h))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (w, 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"Saved alignment comparison to {args.out}")


if __name__ == "__main__":
    main()
