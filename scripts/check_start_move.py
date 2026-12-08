"""Offline clearance check for a joint-space move to the proof start pose. No robot SDK.

Input JSON: {"start_deg": [6], "goal_deg": [6] (or "plans": [[stage, ...], ...]), "T_base_from_rack": 4x4,
"tip_in_tool_m": [3], "rack_top_margin_m", "footprint_radius_m", "floor_below_rack_top_m"}.
Candidate plans: a direct move and every ordering of joint groups (base, shoulder/
elbow, wrist). Each stage is reached by synchronized linear joint interpolation
(how Kortex ReachJointAngles moves). The clear plan with fewest stages wins. Pipette points (tool point, mid, tip) are
checked at every sample against the live rack: inside the rack's footprint they
must stay rack_top_margin_m above the rack top; elsewhere above a floor plane.
With "route_tool_xyz_m", "orientation_deg" and "seeds_deg", the goal is solved: the
configuration above the work point (route start) from which every straight segment
of the task route stays within joint limits ("unreachable" otherwise).
Prints a JSON result; exit 0 = clear, 1 = blocked/unreachable.
"""
from pathlib import Path
import argparse
import json
import math
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from pipette_sim.ik import ARM_JOINTS


class Arm:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("ready").id)
        self.limits = np.degrees([self.model.jnt_range[self.model.joint(n).id] for n in ARM_JOINTS])
        self.dofs = [self.model.joint(n).dofadr[0] for n in ARM_JOINTS]
        self.site = self.model.site("gripper_tool_frame").id

    def ik(self, q_deg, xyz, rotation, iters=100):
        """Damped least squares from q_deg; stays on the seed's configuration branch."""
        q = np.radians(np.asarray(q_deg, float))
        for _ in range(iters):
            p, current = self.tool(np.degrees(q))
            base = self.data.body("base_link").xmat.reshape(3, 3).T
            ep = np.asarray(xyz)-p
            e = rotation @ current.T
            eo = .5*np.array([e[2, 1]-e[1, 2], e[0, 2]-e[2, 0], e[1, 0]-e[0, 1]])
            if np.linalg.norm(ep) < 1e-6 and np.linalg.norm(eo) < 1e-6:
                break
            jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site)
            J = np.vstack([base @ jp[:, self.dofs], base @ jr[:, self.dofs]])
            q += J.T @ np.linalg.solve(J @ J.T+1e-5*np.eye(6), np.concatenate([ep, eo]))
        q = (q+np.pi) % (2*np.pi)-np.pi
        return np.degrees(q), float(np.linalg.norm(ep)+np.linalg.norm(eo))

    def margin(self, q_deg):
        q = np.asarray(q_deg)
        values = np.minimum(self.limits[:, 1]-q, q-self.limits[:, 0])
        return float(values.min()), int(np.argmin(values))+1


    def tool(self, q_deg):
        for name, value in zip(ARM_JOINTS, q_deg):
            self.data.qpos[self.model.joint(name).qposadr[0]] = math.radians(value)
        mujoco.mj_forward(self.model, self.data)
        base, site = self.data.body("base_link"), self.data.site("gripper_tool_frame")
        rotation = base.xmat.reshape(3, 3).T
        return rotation @ (site.xpos-base.xpos), rotation @ site.xmat.reshape(3, 3)


def track_route(arm, seed_deg, points, rotation, step_m=.003):
    """Follow straight tool segments (how Kortex Cartesian actions move) from the
    configuration solved at points[0]; return (start joints, worst margin, detail)."""
    q, error = arm.ik(seed_deg, points[0], rotation, 400)
    if error > 1e-4:
        return None, -999., "no IK solution at route start"
    start, worst, detail = q.copy(), np.inf, ""
    current = np.asarray(points[0], float)
    for index, target in enumerate(points[1:], 1):
        target = np.asarray(target, float)
        steps = max(2, int(np.linalg.norm(target-current)/step_m))
        for i in range(1, steps+1):
            q, error = arm.ik(q, current+(target-current)*i/steps, rotation, 40)
            if error > 1e-4:
                return start, -999., f"IK lost on route segment {index}"
            value, joint = arm.margin(q)
            if value < worst:
                worst, detail = value, f"J{joint} on route segment {index}"
        current = target
    return start, float(worst), detail


def signed(q):
    return [((v+180.) % 360.)-180. for v in q]


def pipette_clearances(arm, q, rack, tip_local, margin, radius, floor):
    xyz, rot = arm.tool(q)
    out = []
    for fraction in (0., .5, 1.):
        point = xyz+fraction*(rot @ tip_local)
        near = np.linalg.norm(point[:2]-rack[:2, 3]) <= radius
        required = rack[2, 3]+margin if near else floor
        out.append((float(point[2]-required), fraction, point, bool(near)))
    return out


def check_plan(arm, start, stages, rack, tip_local, margin, radius, floor):
    """Min clearance over the plan. A start that is already low (e.g. beside a
    moved rack) is allowed, but no pipette point may go lower than it started."""
    q = np.asarray(signed(start), float)
    start_clear = [c for c, *_ in pipette_clearances(arm, q, rack, tip_local, margin, radius, floor)]
    allowance = [min(0., c-.003) for c in start_clear]
    worst = {"clearance_m": np.inf}
    for stage_index, goal in enumerate(stages):
        goal = np.asarray(signed(goal), float)
        steps = max(10, int(np.max(np.abs(goal-q))/1.))
        for i in range(steps+1):
            qi = q+(goal-q)*i/steps
            for k, (clearance, fraction, point, near) in enumerate(
                    pipette_clearances(arm, qi, rack, tip_local, margin, radius, floor)):
                slack = clearance-allowance[k]
                if slack < worst["clearance_m"]:
                    worst = {"clearance_m": float(slack), "stage": stage_index, "fraction_of_stage": i/steps,
                             "pipette_point": fraction, "point_xyz_m": point.tolist(), "over_rack": near,
                             "joints_deg": qi.tolist()}
        q = goal
    final = min(c for c, *_ in pipette_clearances(arm, q, rack, tip_local, margin, radius, floor))
    if final < 0:  # the goal (proof start pose) itself must be fully clear
        worst = {"clearance_m": final, "stage": len(stages)-1, "fraction_of_stage": 1., "note": "goal not clear"}
    return worst


def candidate_plans(start, goal):
    """Direct move, plus every ordering of joint groups base / shoulder-elbow / wrist."""
    from itertools import permutations
    groups = ((0,), (1, 2), (3, 4, 5))
    plans = [[list(goal)]]
    for order in permutations(groups):
        q, stages = list(signed(start)), []
        for group in order:
            for j in group:
                q[j] = signed(goal)[j]
            stages.append(list(q))
        plans.append(stages)
    return plans


def solve_goal(request, arm):
    """Start configuration above the work point at the task orientation, chosen so
    that the whole task route stays within joint limits."""
    from scripts.kinova_pose_bridge import rotation_xyz_extrinsic
    rotation = np.asarray(rotation_xyz_extrinsic(*request["orientation_deg"]))
    best = None
    for seed in request["seeds_deg"]:
        start, worst, detail = track_route(arm, seed, request["route_tool_xyz_m"], rotation)
        if start is not None and (best is None or worst > best[1]):
            best = (start, worst, detail)
    return best


def check(request, arm=None):
    arm = arm or Arm()
    if "route_tool_xyz_m" in request:
        best = solve_goal(request, arm)
        if best is None or best[1] < request.get("min_joint_margin_deg", 3.):
            return {"status": "unreachable", "route_margin_deg": None if best is None else best[1],
                    "route_limit": None if best is None else best[2],
                    "worst": {"clearance_m": -1.}}
        request = dict(request, goal_deg=best[0].tolist())
        route = {"route_margin_deg": best[1], "route_limit": best[2], "goal_deg": best[0].tolist()}
    else:
        route = {}
    rack = np.asarray(request["T_base_from_rack"], float)
    tip_local = np.asarray(request["tip_in_tool_m"], float)
    margin = request.get("rack_top_margin_m", .04)
    radius = request.get("footprint_radius_m", .09)
    floor = rack[2, 3]-request.get("floor_below_rack_top_m", .02)
    plans = request.get("plans") or candidate_plans(request["start_deg"], request["goal_deg"])
    scored = []
    for stages in plans:
        worst = check_plan(arm, request["start_deg"], stages, rack, tip_local, margin, radius, floor)
        scored.append((worst["clearance_m"], -len(stages), stages, worst))
    scored.sort(key=lambda item: (item[0] >= 0, item[1], item[0]), reverse=True)
    clearance, _, stages, worst = scored[0]
    end_xyz, _ = arm.tool(np.asarray(signed(stages[-1])))
    return {"status": "clear" if clearance >= 0 else "blocked", "stages_deg": stages, "worst": worst,
            "plans_checked": len(plans), "end_tool_xyz_m": end_xyz.tolist(), **route}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    result = check(json.loads(args.request.read_text(encoding="utf-8")))
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "clear" else 1


if __name__ == "__main__":
    raise SystemExit(main())
