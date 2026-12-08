"""Open collision geometry for sensor-estimated pipette insertion/dispensing.

Fresh model assets supply shapes only. Fixture poses and source center come from
RGB estimates; nominal runtime tube occupancy and all liquid state are ignored.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import specs as S
from .coordinate_frames import rack_opening_transforms
from .transforms import RigidTransform, invert_transform_matrix, make_transform_matrix, transform_points_matrix
from .work_observation import ROOT, WorkMotionError


def insertion_collision_model(geometry, rack_pose, dish_pose, padding, robot_qpos, *, source_center_base_m,
                               source_opening, margin_m=.0005):
    """Retain modeled rack/dish openings; conservatively populate all four slots.

    Original logical-tube collision geoms are disabled regardless of occupancy.
    The selected tube corridor is centered on the measured ring, without shifting
    the STL rack holes. All other tube corridors follow fixed measured layout.
    """
    spec = mujoco.MjSpec.from_file(str(ROOT / "models/scene.xml"))
    rack = RigidTransform("base", "rack", rack_pose).matrix
    dish = RigidTransform("base", "dish", dish_pose).matrix
    for name, pose in (("rack", rack), ("dish", dish)):
        definition = geometry["objects"][name]
        body = spec.body(definition["model_body"])
        parent_from_body = pose @ invert_transform_matrix(definition["T_body_from_object"])
        body.pos = parent_from_body[:3, 3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, parent_from_body[:3, :3].ravel())
        body.quat = quat
    for geom in spec.geoms:
        if geom.parent.name in {f"tube_{i}_body" for i in range(1, 4)}:
            geom.contype = geom.conaffinity = 0
        elif geom.contype == 1:
            geom.margin = margin_m
    source_local = transform_points_matrix(invert_transform_matrix(rack), source_center_base_m)
    openings = rack_opening_transforms()
    if source_opening not in {f"tube_{i}" for i in range(1, 5)}:
        raise ValueError("Source opening must be a physical tube_1..4 frame")
    for name, opening in openings.items():
        key = name.replace("T_rack_from_", "")
        xy = source_local[:2] if key == source_opening else opening.matrix[:2, 3]
        body = spec.body("tube_rack").add_body(name=f"estimated_{key}", pos=[*xy, 0.])
        body.add_geom(name=f"estimated_{key}_floor", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname="tube_closed_base_collision", pos=[0, 0, S.TUBE_RACK_HEIGHT],
                      contype=1, conaffinity=30, margin=margin_m, density=0.)
        for prefix, z0, z1, thick, count in (("wall", S.TUBE_FLOOR_Z, S.TUBE_RACK_HEIGHT, S.TUBE_WALL, 16),
                                            ("lip", S.TUBE_RACK_HEIGHT, S.TUBE_RIM_Z, S.TUBE_LIP_RADIUS-S.SOURCE_TUBE.radius, 24)):
            for k in range(count):
                angle = 2*np.pi*k/count
                radius = S.SOURCE_TUBE.radius
                rc = radius+thick/2
                body.add_geom(name=f"estimated_{key}_{prefix}_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[thick/2, (radius+thick)*np.tan(np.pi/count), (z1-z0)/2],
                    pos=[rc*np.cos(angle), rc*np.sin(angle), (z0+z1)/2],
                    quat=[np.cos(angle/2), 0, 0, np.sin(angle/2)], contype=1, conaffinity=30, margin=margin_m, density=0.)
    model = spec.compile()
    data = mujoco.MjData(model)
    if np.asarray(robot_qpos).shape != (model.nq,):
        raise ValueError("Robot observation does not match insertion model")
    data.qpos[:] = robot_qpos
    mujoco.mj_forward(model, data)
    base = data.body("base_link")
    world_from_base = make_transform_matrix(base.xmat.reshape(3, 3), base.xpos)
    if not np.allclose(world_from_base, np.eye(4), atol=1e-6):
        raise WorkMotionError("Insertion adapter currently requires the configured identity robot-base mount")
    return model, data, world_from_base
