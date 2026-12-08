"""Capture reproducible RGB/ring-mask datasets at static, checked robot poses.

Uses simulator geometry for capture and labels only. This is not a perception
policy and does not execute or validate trajectories between capture poses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.ik import VerticalIK, default_heading  # noqa: E402
from pipette_sim.randomization import randomize  # noqa: E402
from pipette_sim.sim import PipetteSim, TUBES  # noqa: E402
from pipette_sim.vision_dataset import grouped_split  # noqa: E402
from pipette_sim.vision_evaluation import json_safe  # noqa: E402
from pipette_sim.rack_layout import LAYOUT, LAYOUT_ID  # noqa: E402


def project(sim, camera, world, width, height):
    """MuJoCo camera looks along local -Z, +Y up; return OpenCV pixels."""
    cid = sim.model.camera(camera).id
    local = sim.data.cam_xmat[cid].reshape(3, 3).T @ (np.asarray(world) - sim.data.cam_xpos[cid])
    if local[2] >= -1e-8:
        return None
    focal = height / (2 * np.tan(np.radians(sim.model.cam_fovy[cid]) / 2))
    return [float(width / 2 + focal * local[0] / -local[2]),
            float(height / 2 - focal * local[1] / -local[2])]


def segmentation(sim, renderer, camera, only_geom=None):
    original_groups = sim.model.geom_group.copy()
    option = mujoco.MjvOption()
    try:
        if only_geom is not None:
            sim.model.geom_group[:] = 0
            sim.model.geom_group[only_geom] = 5
            option.geomgroup[:] = 0
            option.geomgroup[5] = 1
        renderer.enable_segmentation_rendering()
        renderer.update_scene(sim.data, camera=camera, scene_option=option)
        return renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
        sim.model.geom_group[:] = original_groups


def geom_mask(seg, gid):
    return (seg[:, :, 0] == gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write {path}")


def capture_view(sim, renderer, output, scene, session, split, camera, pose_id, target_tube, info, args):
    identifier = f"{scene}_{camera}_{pose_id}"
    rgb = sim.render(camera, args.width, args.height)
    seg = segmentation(sim, renderer, camera)
    image_path = f"images/{identifier}.png"
    write_png(output / image_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    targets = []
    preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for tube in TUBES:
        gid = sim.model.geom(f"{tube}_target_ring").id
        mask = geom_mask(seg, gid)
        isolated = geom_mask(segmentation(sim, renderer, camera, gid), gid)
        visible, full = int(mask.sum()), int(isolated.sum())
        visibility = ("absent" if sim.model.geom_rgba[gid, 3] == 0 else
                      "outside" if full == 0 else "occluded" if visible == 0 else
                      "partial" if visible < 0.95 * full or isolated[0].any() or isolated[-1].any()
                      or isolated[:, 0].any() or isolated[:, -1].any() else "visible")
        floor, _ = sim.container_frame(tube)
        center = project(sim, camera, [floor[0], floor[1], sim.rim_z(tube)], args.width, args.height)
        if center is not None and not (0 <= center[0] < args.width and 0 <= center[1] < args.height):
            center = None
        path = f"masks/{identifier}_{tube}.png"
        write_png(output / path, mask.astype(np.uint8) * 255)
        targets.append(dict(id=tube, tube_name=tube, slot_id=sim.tube_slots[tube], color=sim.tube_colors[tube], mask=path,
                            opening_center_px=center if visible else None, visibility=visibility,
                            visible_pixels=visible, isolated_pixels_in_frame=full))
        if visible:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(preview, contours, -1, (0, 255, 255), 1)
        if center and visible:
            cv2.drawMarker(preview, tuple(round(v) for v in center), (255, 255, 255), cv2.MARKER_CROSS, 10)
    rack_id = sim.model.body("tube_rack").id
    rack_geoms = np.flatnonzero(sim.model.geom_bodyid == rack_id)
    rack_mask = np.isin(seg[:, :, 0], rack_geoms) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    rack_box = list(cv2.boundingRect(rack_mask.astype(np.uint8))) if rack_mask.any() else None
    if rack_box:
        x, y, w, h = rack_box
        cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 255, 255), 1)
    cv2.putText(preview, f"{camera} {pose_id}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    write_png(output / f"previews/{identifier}.png", preview)
    cid = sim.model.camera(camera).id
    return dict(id=identifier, image=image_path, image_size_px=[args.width, args.height], source="simulation",
                camera=camera, session_id=session, scene_id=scene, split=split, pose_id=pose_id,
                annotation_status="generated", all_targets_labeled=True, targets=targets,
                rack_bbox_px=rack_box, truth_tube_colors=dict(sim.tube_colors),
                requested_color=sim.tube_colors[target_tube] if target_tube else sim.target_color,
                metadata=json_safe(dict(seed=info["seed"], randomization=info, arm_q_rad=sim.arm_q,
                                        rack_layout=sim.rack_layout, rack_layout_id=LAYOUT_ID, tube_slots=sim.tube_slots,
                                        empty_slots=sim.empty_slots,
                                        camera_position_base_m=sim.data.cam_xpos[cid],
                                        camera_rotation_base=sim.data.cam_xmat[cid].reshape(3, 3),
                                        camera_fovy_deg=sim.model.cam_fovy[cid],
                                        capture_method="static_kinematic_pose_no_trajectory")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory, never overwrite a dataset")
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--include-challenges", action="store_true",
                        help="also capture ready views with rings removed but colored liquid retained")
    parser.add_argument("--poses", type=Path, default=ROOT / "config" / "wrist_capture_poses.json")
    args = parser.parse_args()
    if args.scenes <= 0 or min(args.width, args.height) <= 0:
        parser.error("scenes and image dimensions must be positive")
    poses = json.loads(args.poses.read_text(encoding="utf-8"))
    if poses.get("schema_version") != 1 or not poses.get("variants"):
        parser.error("Invalid pose configuration")
    names = [p["name"] for p in poses["variants"]]
    if len(set(names)) != len(names) or any(not n.replace("_", "").isalnum() for n in names):
        parser.error("Pose names must be unique alphanumeric/underscore strings")
    clearance = float(poses["minimum_tip_clearance_m"])
    if not np.isfinite(clearance) or clearance <= 0:
        parser.error("minimum_tip_clearance_m must be positive")
    for pose in poses["variants"]:
        if len(pose["offset_xy_m"]) != 2 or not np.isfinite([*pose["offset_xy_m"], pose["hover_above_rim_m"], pose["heading_offset_deg"]]).all():
            parser.error("Invalid pose values")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "masks", "previews"):
        (args.output_dir / folder).mkdir()
    dataset = dict(schema_version=1, label_provenance="MuJoCo geom IDs and projected tube openings; review required",
                   pose_configuration=poses, images=[], capture_failures=[])
    sim = PipetteSim()
    renderer = None
    try:
        renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
        ik = VerticalIK(sim.model)
        for index in range(args.scenes):
            seed = args.seed + index
            # Scene seed identifies the same underlying scene across capture runs.
            scene = session = f"{LAYOUT['name']}_{LAYOUT_ID}_seed_{seed}"
            # Keep a seed in the same split across fixture revisions, while scene IDs
            # distinguish different geometries and prevent accidental label reuse.
            split = grouped_split(f"sim_seed_{seed}")
            info = randomize(sim, np.random.default_rng(seed))
            info["seed"] = seed
            ready = sim.arm_q.copy()
            for camera in ("side", "wrist"):
                dataset["images"].append(capture_view(sim, renderer, args.output_dir, scene, session, split,
                                                      camera, "ready", None, info, args))
            for tube in TUBES:
                floor, _ = sim.container_frame(tube)
                for variant in poses["variants"]:
                    pose_id = f"{tube}_{variant['name']}"
                    target = np.array([floor[0] + variant["offset_xy_m"][0], floor[1] + variant["offset_xy_m"][1],
                                       sim.rim_z(tube) + variant["hover_above_rim_m"]])
                    reason = None
                    if target[2] < max(sim.rim_z(t) for t in TUBES) + clearance:
                        reason = "insufficient_tip_clearance"
                    else:
                        heading = default_heading(target) + np.radians(variant["heading_offset_deg"])
                        q, ok = ik.solve_robust(target, heading, q_init=ready)
                        if not ok:
                            reason = "ik_failed"
                        else:
                            sim.data.qpos[sim.arm_qadr] = q
                            sim.data.qvel[:] = 0
                            sim.set_arm_targets(q)
                            mujoco.mj_forward(sim.model, sim.data)
                            if sim.contacts():
                                reason = "contact: " + ", ".join(sim.contacts())
                    if reason:
                        dataset["capture_failures"].append(dict(scene_id=scene, split=split, pose_id=pose_id, reason=reason))
                        continue
                    item = capture_view(sim, renderer, args.output_dir, scene, session, split, "wrist", pose_id, tube, info, args)
                    dataset["images"].append(item)
                    intended = next(t for t in item["targets"] if t["id"] == tube)
                    if intended["visibility"] in ("outside", "occluded"):
                        dataset["capture_failures"].append(dict(scene_id=scene, split=split, pose_id=pose_id,
                                                                  reason="intended_target_" + intended["visibility"]))
            if args.include_challenges:
                sim.data.qpos[sim.arm_qadr] = ready
                sim.data.qvel[:] = 0
                sim.set_arm_targets(ready)
                for tube in TUBES:
                    sim.model.geom(f"{tube}_target_ring").rgba[3] = 0
                mujoco.mj_forward(sim.model, sim.data)
                for camera in ("side", "wrist"):
                    item = capture_view(sim, renderer, args.output_dir, scene, session, split,
                                        camera, "ready_missing_rings", None, info, args)
                    item.pop("truth_tube_colors")
                    item["metadata"]["challenge"] = "rings_missing_colored_liquid_distractors"
                    dataset["images"].append(item)
            (args.output_dir / "manifest.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
            print(f"Captured scene seed {seed}: {len(dataset['images'])} total images")
    finally:
        # Persist partial captures and failure evidence if rendering/IK raises.
        (args.output_dir / "manifest.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
        if renderer is not None:
            renderer.close()
        sim.close()
    lines = ["# Static simulation capture coverage", "", "Yellow outlines: visible ring pixels. White crosses: projected opening centers.",
             "White box: visible rack assembly. Poses are endpoint checks, not validated motion paths.", "",
             "| Scene | Pose | Camera | Visible/partial tube IDs |", "|---|---|---|---|"]
    lines += [f"| {i['scene_id']} | {i['pose_id']} | {i['camera']} | {', '.join(t['id'] for t in i['targets'] if t['visibility'] in ('visible', 'partial')) or 'none'} |"
              for i in dataset["images"]]
    lines += ["", f"Capture failures: {len(dataset['capture_failures'])}. See manifest.json for reasons.", ""]
    (args.output_dir / "coverage.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
