"""Simulation robot/camera adapter. Never reads rack, dish, tag or tube state.

Robot FK is a valid dynamic input; virtual mounting geometry is simulation-only.
Labware must be attached to the graph separately via RGB pose estimates.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .coordinate_frames import FrameGraph, add_rack_openings
from .transforms import RigidTransform, make_transform_matrix, invert_transform_matrix

GL_FROM_OPTICAL = np.diag([1., -1., -1., 1.])


def _pose(position, quaternion):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    return make_transform_matrix(rotation.reshape(3, 3), position)


def _fixed_body_chain(model, ancestor, descendant):
    """T_ancestor_body_from_descendant_body from model-local rigid mounts only."""
    result = np.eye(4)
    current = descendant
    while current != ancestor:
        if current == 0 or model.body_jntnum[current]:
            raise ValueError("Requested fixed mount crosses a joint or is not a flange descendant")
        result = _pose(model.body_pos[current], model.body_quat[current]) @ result
        current = int(model.body_parentid[current])
    return result


def simulation_frame_graph(model, data):
    """Fresh frame snapshot for current robot FK and virtual camera mounts.

    Only base_link/flange FK is read from data. TCP/wrist mounts come from fixed
    local model chains. The external camera mount comes from its model entry.
    The rack/opening component remains disconnected until RGB estimates arrive.
    """
    graph = FrameGraph()
    add_rack_openings(graph)
    base = data.body("base_link")
    world_from_base = make_transform_matrix(base.xmat.reshape(3, 3), base.xpos)
    flange_id = model.site("flange").id
    flange = data.site("flange")
    world_from_flange = make_transform_matrix(flange.xmat.reshape(3, 3), flange.xpos)
    graph.add(RigidTransform("base", "flange", invert_transform_matrix(world_from_base) @ world_from_flange),
              kind="robot_fk", source="robot joint state + model FK at flange site")

    flange_body = int(model.site_bodyid[flange_id])
    flange_body_from_flange = _pose(model.site_pos[flange_id], model.site_quat[flange_id])
    tcp_id = model.site("tip_end").id
    flange_body_from_tcp_body = _fixed_body_chain(model, flange_body, int(model.site_bodyid[tcp_id]))
    flange_from_tcp = (invert_transform_matrix(flange_body_from_flange) @ flange_body_from_tcp_body
                       @ _pose(model.site_pos[tcp_id], model.site_quat[tcp_id]))
    graph.add(RigidTransform("flange", "tcp", flange_from_tcp), kind="simulation_model",
              source="fixed modeled pipette grasp + tip_end site; provisional hardware dimensions")

    wrist_id = model.camera("wrist").id
    if int(model.cam_mode[wrist_id]) != int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        raise ValueError("Wrist camera mount must be fixed to its robot body")
    flange_from_wrist = (invert_transform_matrix(flange_body_from_flange)
                         @ _fixed_body_chain(model, flange_body, int(model.cam_bodyid[wrist_id]))
                         @ _pose(model.cam_pos[wrist_id], model.cam_quat[wrist_id]) @ GL_FROM_OPTICAL)
    graph.add(RigidTransform("flange", "wrist_camera", flange_from_wrist), kind="simulation_model",
              source="fixed modeled D405 optical mount; not physical hand-eye calibration")

    side_id = model.camera("side").id
    if model.cam_bodyid[side_id] != 0 or int(model.cam_mode[side_id]) != int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        raise ValueError("Side camera must be a fixed external camera in this adapter")
    base_from_side = (invert_transform_matrix(world_from_base)
                      @ _pose(model.cam_pos[side_id], model.cam_quat[side_id]) @ GL_FROM_OPTICAL)
    graph.add(RigidTransform("base", "side_camera", base_from_side), kind="simulation_model",
              source="current virtual external-camera mount; simulation only, not physical calibration")
    return graph
