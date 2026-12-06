"""Uploaded-rack scale, slot occupancy, seating, collisions, and reset checks."""
from __future__ import annotations

from itertools import combinations
import unittest

import mujoco
import numpy as np

from pipette_sim import specs as S
from pipette_sim.rack_layout import DEFAULT_ACTIVE_SLOTS, SLOT_NAMES, slot_xy
from pipette_sim.randomization import RandomizationConfig, randomize
from pipette_sim.sim import PipetteSim, TUBES, ENV, TIP
from pipette_sim.motion import MotionPrimitives
from pipette_sim.scripted import aspirate
from pipette_sim.tube_geometry import load_tube_geometry


class RackLayoutTests(unittest.TestCase):
    def setUp(self):
        self.sim = PipetteSim()
        self.addCleanup(self.sim.close)

    def test_lip_seating_and_total_length(self):
        sim = self.sim
        rack = sim.data.body("tube_rack")
        for tube in TUBES:
            floor, _ = sim.container_frame(tube)
            self.assertAlmostEqual(sim.rim_z(tube) - (floor[2] - .010), .140)
            # Inspect compiled mesh vertices in world coordinates, including
            # MuJoCo's asset centering/rotation, rather than assuming geom.pos
            # remains the original CAD pivot after compilation.
            bounds = []
            for suffix in ("wall", "target_ring"):
                geom = sim.model.geom(f"{tube}_{suffix}")
                mesh_id = sim.model.geom_dataid[geom.id]
                start = sim.model.mesh_vertadr[mesh_id]
                vertices = sim.model.mesh_vert[start:start+sim.model.mesh_vertnum[mesh_id]]
                world = vertices @ sim.data.geom(geom.id).xmat.reshape(3, 3).T + sim.data.geom(geom.id).xpos
                bounds.append((world[:, 2].min(), world[:, 2].max()))
            self.assertAlmostEqual(bounds[1][0] - rack.xpos[2], .185, places=7)
            self.assertAlmostEqual(bounds[1][1] - rack.xpos[2], .190, places=7)
            self.assertAlmostEqual(bounds[0][0] - rack.xpos[2], .050, places=7)
        self.assertAlmostEqual(S.TUBE_LIP_RADIUS * 2, .035)
        self.assertAlmostEqual(S.TUBE_OUTER_BODY_RADIUS * 2, .019)
        self.assertAlmostEqual(S.TUBE_OUTER_BOTTOM_RADIUS * 2, .009)

    def test_uploaded_triangle_partition_preserves_open_visual_mesh(self):
        geometry = load_tube_geometry()
        self.assertEqual(len(geometry.triangles), 1358)
        self.assertGreater(geometry.lip_mask.sum(), 0)
        self.assertGreater((~geometry.lip_mask).sum(), 0)
        self.assertAlmostEqual(geometry.inner_radius, .0085)
        self.assertAlmostEqual(geometry.floor_z, -.125)
        self.assertAlmostEqual(geometry.triangles[geometry.lip_mask, :, 2].min(), 0)

    def test_all_empty_slot_layouts_follow_rack_transform(self):
        sim = self.sim
        for active in combinations(SLOT_NAMES, 3):
            sim.reset(active_slots=active)
            self.assertEqual(len(sim.empty_slots), 1)
            for tube, slot in sim.tube_slots.items():
                floor, _ = sim.container_frame(tube)
                rack = sim.data.body("tube_rack")
                local = rack.xmat.reshape(3, 3).T @ (floor - rack.xpos)
                np.testing.assert_allclose(local, [*slot_xy(slot), S.TUBE_FLOOR_Z], atol=1e-10)
            self.assertEqual(sim.contacts(), [])

    def test_seeded_randomization_covers_four_empty_slots_and_resets(self):
        sim = self.sim
        empty = set()
        first = randomize(sim, np.random.default_rng(5))
        expected = dict(sim.tube_slots)
        randomize(sim, np.random.default_rng(5))
        self.assertEqual(sim.tube_slots, expected)
        self.assertEqual(first["tube_slots"], expected)
        for seed in range(20):
            randomize(sim, np.random.default_rng(seed))
            self.assertEqual(len(set(sim.tube_slots.values())), 3)
            empty.update(sim.empty_slots)
            self.assertEqual(sim.contacts(), [])
        self.assertEqual(empty, set(SLOT_NAMES))
        sim.reset()
        self.assertEqual(tuple(sim.tube_slots.values()), DEFAULT_ACTIVE_SLOTS)
        randomize(sim, np.random.default_rng(6), RandomizationConfig(shuffle_slots=False))
        self.assertEqual(tuple(sim.tube_slots.values()), DEFAULT_ACTIVE_SLOTS)

    def test_invalid_occupancy_and_overfill_are_rejected(self):
        for slots in (("slot_1",) * 3, ("slot_1", "slot_2"), ("slot_1", "slot_2", "slot_5")):
            with self.assertRaises(ValueError):
                self.sim.reset(active_slots=slots)
        with self.assertRaises(ValueError):
            self.sim.reset(tube_volumes=S.SOURCE_TUBE.capacity_ul + 1)

    def test_tube_collisions_leave_bore_open_and_keep_wall_and_bottom(self):
        sim = self.sim
        probe = sim.model.geom("tip_collar").id
        sim.model.geom_type[probe] = int(mujoco.mjtGeom.mjGEOM_SPHERE)
        sim.model.geom_size[probe] = [.0003, 0, 0]
        sim.model.geom_contype[probe] = TIP
        sim.model.geom_conaffinity[probe] = ENV
        tube = sim.data.body("tube_1_body")
        rotation, origin = tube.xmat.reshape(3, 3).copy(), tube.xpos.copy()
        parent = sim.data.body(int(sim.model.geom_bodyid[probe]))
        parent_rotation, parent_origin = parent.xmat.reshape(3, 3).copy(), parent.xpos.copy()
        # Empty center at mouth, shaft, and just above the floor; then wall/base.
        for local, expected in (([0, 0, .187], False), ([0, 0, .10], False),
                                ([0, 0, .061], False), ([.009, 0, .10], True),
                                ([.012, 0, .187], True), ([0, 0, .055], True)):
            sim.model.geom_pos[probe] = parent_rotation.T @ (origin+rotation @ local-parent_origin)
            qpos, ctrl = sim.data.qpos.copy(), sim.data.ctrl.copy()
            mujoco.mj_setConst(sim.model, sim.data)
            sim.data.qpos[:], sim.data.ctrl[:] = qpos, ctrl
            mujoco.mj_forward(sim.model, sim.data)
            contacts = [c for c in sim.data.contact if probe in (c.geom1, c.geom2)
                        and any(sim.model.geom_bodyid[g] == sim.model.body("tube_1_body").id
                                for g in (c.geom1, c.geom2))]
            self.assertEqual(bool(contacts), expected, local)

    def test_narrow_tube_keeps_tip_submerged_for_full_draw(self):
        self.sim.reset(tube_volumes=18000)
        drawn = aspirate(MotionPrimitives(self.sim), "tube_1")
        self.assertAlmostEqual(drawn, 1000, places=5)
        self.assertAlmostEqual(self.sim.containers["tube_1"].volume, 17000, places=5)
        self.assertEqual(self.sim.events.robot_collision_steps, 0)
        self.assertEqual(self.sim.events.tip_contact_steps, 0)

    def test_low_fill_rejected_before_robot_moves(self):
        self.sim.reset(tube_volumes=5000)
        before = self.sim.arm_q.copy()
        with self.assertRaisesRegex(ValueError, "insertion depth"):
            aspirate(MotionPrimitives(self.sim), "tube_1")
        np.testing.assert_array_equal(self.sim.arm_q, before)
        self.assertEqual(self.sim.data.time, 0)

    def test_collision_decomposition_preserves_empty_holes(self):
        sim = self.sim
        # Move a small existing robot probe (tip_collar geom) through the empty hole,
        # then into the plate. This explicitly checks contact geometry, not renders.
        probe = sim.model.geom("tip_collar").id
        original_size = sim.model.geom_size[probe].copy()
        original_pos = sim.model.geom_pos[probe].copy()
        original_type = int(sim.model.geom_type[probe])
        contype = int(sim.model.geom_contype[probe])
        affinity = int(sim.model.geom_conaffinity[probe])
        try:
            sim.model.geom_type[probe] = int(mujoco.mjtGeom.mjGEOM_SPHERE)
            sim.model.geom_size[probe] = [.001, 0, 0]
            sim.model.geom_contype[probe] = TIP
            sim.model.geom_conaffinity[probe] = ENV
            rack = sim.data.body("tube_rack")
            rotation, origin = rack.xmat.reshape(3, 3).copy(), rack.xpos.copy()
            body = sim.data.body(int(sim.model.geom_bodyid[probe]))
            body_rotation, body_origin = body.xmat.reshape(3, 3).copy(), body.xpos.copy()
            for xy, expected in ((slot_xy("slot_4"), False), (np.array([0., 0.]), True)):
                point = origin + rotation @ np.array([*xy, .1775])
                sim.model.geom_pos[probe] = body_rotation.T @ (point - body_origin)
                qpos, ctrl = sim.data.qpos.copy(), sim.data.ctrl.copy()
                mujoco.mj_setConst(sim.model, sim.data)
                sim.data.qpos[:], sim.data.ctrl[:] = qpos, ctrl
                mujoco.mj_forward(sim.model, sim.data)
                plate_contacts = [c for c in sim.data.contact if probe in (c.geom1, c.geom2)
                                  and any((sim.model.geom(g).name or "").startswith("rack_top_collision_")
                                          for g in (c.geom1, c.geom2))]
                self.assertEqual(bool(plate_contacts), expected)
        finally:
            sim.model.geom_type[probe] = original_type
            sim.model.geom_size[probe] = original_size
            sim.model.geom_pos[probe] = original_pos
            sim.model.geom_contype[probe] = contype
            sim.model.geom_conaffinity[probe] = affinity


if __name__ == "__main__":
    unittest.main()
