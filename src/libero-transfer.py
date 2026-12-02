"""Run the released Guava tool policy on pinned LIBERO-PRO scenes."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from guava.config import CameraConfig, CollectionConfig, SimConfig
from guava.inference.benchmark_engine import write
from guava.inference.prompts import load
from guava.inference.rollout_env import RolloutEnv
from guava.perception import get_position_solver
from guava.robot.arm import RobotArm
from guava.sim.env import RoboEnv
from guava.tools import tools
from guava.tools.libero_skills import LiberoSkills


class LiberoEnv(RoboEnv):
    def __init__(self, suite_name, task_id, cfg):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        language = re.search(r"\(:language\s+(.*?)\)", bddl.read_text(), re.DOTALL | re.I)
        self.instruction = language[1].strip() if language else task.language
        self.initial_states = suite.get_task_init_states(task_id)
        if len(self.initial_states) == 0:
            raise RuntimeError(f"No benchmark initial states for {suite_name}/{task_id}")
        self.bddl = bddl
        self.wrapper = OffScreenRenderEnv(
            bddl_file_name=str(bddl), controller="JOINT_POSITION",
            camera_names=cfg.camera.name, camera_heights=cfg.camera.height,
            camera_widths=cfg.camera.width, camera_depths=True, horizon=4000,
            control_freq=20, use_camera_obs=False, hard_reset=False,
        )
        super().__init__(self.wrapper.env, cfg)

    def reset(self, seed=1):
        self.wrapper.seed(seed)
        self.wrapper.reset()
        self.state_index = (seed - 1) % len(self.initial_states)
        self.wrapper.set_init_state(np.asarray(self.initial_states[self.state_index]))
        self.rob.sim.forward()
        self._base_idx = self.rob.sim.model.body_name2id("robot0_base")
        self._eef_idx = self.rob.sim.model.body_name2id("gripper0_eef")
        self._cam_cfg = self.cfg.camera
        self._current_joints = self.joint_positions()
        self._gripper_fraction = 1.0
        self._sim_steps = 0
        self._episode_done = False
        self._settle(10)
        self.rob.task_instruction = self.instruction
        if not hasattr(self.rob, "table_offset"):
            self.rob.table_offset = next(
                getattr(self.rob, name) for name in
                ("kitchen_table_offset", "living_room_table_offset", "study_table_offset", "coffee_table_offset", "workspace_offset")
                if hasattr(self.rob, name)
            )
        self.rob.score = lambda: {"version": "libero-native-success", "success": bool(self.wrapper.check_success())}
        return {}

    def gripper_qpos(self):
        indexes = self.rob.robots[0]._ref_gripper_joint_pos_indexes
        return abs(float(self.rob.sim.data.qpos[indexes[0]]))

    def check_success(self):
        return bool(self.wrapper.check_success())

    def close(self):
        self.wrapper.close()

    def step(self, action):
        if self._episode_done:
            raise RuntimeError("LIBERO control horizon reached")
        delta = (np.asarray(action[:7]) - self.joint_positions()) * 20.0
        self.wrapper.step(np.r_[delta, action[7]])
        self._sim_steps += 1
        self._episode_done = self._sim_steps >= 4000


def capture_rgbd(env):
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map,
    )

    sim = env.rob.sim
    camera = env.cfg.camera
    rgb, depth = sim.render(camera_name=camera.name, width=camera.width, height=camera.height, depth=True)
    rgb = rgb[::-1].copy()
    depth = np.clip(np.nan_to_num(depth[::-1], nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    depth = get_real_depth_map(sim, depth).astype(np.float32)
    world_from_base = np.eye(4)
    world_from_base[:3, :3] = sim.data.xmat[env._base_idx].reshape(3, 3)
    world_from_base[:3, 3] = sim.data.xpos[env._base_idx]
    return (
        rgb, depth,
        get_camera_intrinsic_matrix(sim, camera.name, camera.height, camera.width),
        np.linalg.solve(world_from_base, get_camera_extrinsic_matrix(sim, camera.name)),
    )


class MujocoIK:
    def __init__(self, env, *, reject_unreachable=False):
        self.env = env
        self.reject_unreachable = reject_unreachable
        self.sim = env.rob.sim
        self.model = self.sim.model._model
        self.data = mujoco.MjData(self.model)
        robot = env.rob.robots[0]
        self.qpos = np.asarray(robot._ref_joint_pos_indexes)
        self.dofs = np.asarray(robot._ref_joint_vel_indexes)
        joint_ids = self.model.dof_jntid[self.dofs]
        self.limits = self.model.jnt_range[joint_ids].copy()
        self.jac_pos = np.zeros((3, self.model.nv))
        self.jac_rot = np.zeros((3, self.model.nv))
        self.calls = []
        self.multistart = False
        self.retry_live_seed = False

    def sync(self):
        self.data.qpos[:] = self.sim.data.qpos
        base = self.env._base_idx
        self.base_pos = self.sim.data.xpos[base].copy()
        self.base_rot = self.sim.data.xmat[base].reshape(3, 3).copy()

    def fk(self, joints):
        self.data.qpos[self.qpos] = joints
        mujoco.mj_fwdPosition(self.model, self.data)
        index = self.env._eef_idx
        return self.data.xpos[index].copy(), self.data.xmat[index].reshape(3, 3).copy()

    def solve(self, target_pos, target_quat, current_joints, *, record=True, terminal=False):
        self.sync()
        target_pos = self.base_pos + self.base_rot @ target_pos
        target_rot = self.base_rot @ Rotation.from_quat(target_quat, scalar_first=True).as_matrix()
        best_error = float("inf")
        best = np.array(current_joints, copy=True)
        seeds = [best]
        if self.retry_live_seed:
            live = self.env.joint_positions()
            if not np.allclose(live, best, atol=1e-8, rtol=0):
                seeds.append(live)
        if (self.multistart and terminal) or self.retry_live_seed:
            home = getattr(self, "home", self.limits.mean(axis=1))
            for deviation in (0.0, -0.8, 0.8):
                seed = np.array(home, copy=True)
                seed[2] += deviation
                seeds.append(seed)
        attempts = 0
        for seed in seeds:
            attempts += 1
            joints = self._iterate(target_pos, target_rot, seed)
            pos, rot = self.fk(joints)
            translation = np.linalg.norm(target_pos - pos)
            orientation = Rotation.from_matrix(target_rot @ rot.T).magnitude()
            cost = float(np.hypot(translation, 0.25 * orientation))
            if self.retry_live_seed:
                accurate = translation <= .005 and orientation <= np.deg2rad(2)
                if accurate:
                    best = joints
                    break
                if attempts > 1:
                    continue
            if cost < best_error:
                best_error, best = cost, joints
            if translation < 0.001 and orientation < 0.005:
                best = joints
                break
        pos, rot = self.fk(best)
        position_error = float(np.linalg.norm(target_pos - pos))
        orientation_error = float(Rotation.from_matrix(target_rot @ rot.T).magnitude())
        feasible = bool(position_error <= 0.01 and orientation_error <= np.deg2rad(3))
        rejected = not feasible and self.reject_unreachable
        if record:
            self.calls.append({"position_error_mm": 1000 * position_error,
                               "orientation_error_deg": float(np.rad2deg(orientation_error)),
                               "feasible": feasible, "rejected": rejected, "attempts": attempts})
        if rejected:
            raise ValueError(f"Target not reached by IK: {1000 * position_error:.1f} mm, "
                             f"{np.rad2deg(orientation_error):.1f} deg")
        return best

    def _iterate(self, target_pos, target_rot, seed):
        joints = np.clip(seed, self.limits[:, 0], self.limits[:, 1])
        best = joints.copy()
        best_error = float("inf")
        for _ in range(100):
            pos, rot = self.fk(joints)
            translation = target_pos - pos
            orientation = Rotation.from_matrix(target_rot @ rot.T).as_rotvec()
            error = np.r_[translation, 0.25 * orientation]
            norm = np.linalg.norm(error)
            if norm < best_error:
                best_error, best = norm, joints.copy()
            if np.linalg.norm(translation) < 0.001 and np.linalg.norm(orientation) < 0.005:
                break
            mujoco.mj_jacBody(self.model, self.data, self.jac_pos, self.jac_rot, self.env._eef_idx)
            jac = np.vstack([self.jac_pos[:, self.dofs], 0.25 * self.jac_rot[:, self.dofs]])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            joints = np.clip(joints + np.clip(delta, -0.15, 0.15), self.limits[:, 0], self.limits[:, 1])
        return best


class ObservedRobotArm(RobotArm):
    """Record actuator tracking without changing policy feedback or the physics."""

    def __init__(self, env, ik_solver, cfg):
        super().__init__(env, ik_solver, cfg)
        self.tracking = []

    def _move_to_joints(self, target, tolerance=0.02, max_steps=100):
        # Simulator velocity limits can require more than the original 100 steps
        # for a large joint displacement, even with the correct action scaling.
        distance_rad = float(np.max(np.abs(target - self.env.joint_positions())))
        step_budget = max(max_steps, int(np.ceil(200 * distance_rad)) + 20)
        start_step = self.env._sim_steps
        self.ik.sync()
        base_pos = self.ik.base_pos.copy()
        target_pos, target_rot = self.ik.fk(target)
        super()._move_to_joints(target, tolerance, step_budget)
        self._record_tracking(target, base_pos, target_pos, target_rot, start_step, step_budget)

    def _record_tracking(self, target, base_pos, target_pos, target_rot, start_step, step_budget):
        self.ik.sync()
        actual_joints = self.env.joint_positions()
        actual_pos, actual_rot = self.ik.fk(actual_joints)
        model = self.ik.model
        data = self.ik.sim.data._data
        arm_scene_contacts = []
        for contact in data.contact[:data.ncon]:
            names = [model.body(model.geom_bodyid[index]).name for index in contact.geom]
            arm_links = [name.startswith(("robot0_link", "gripper0_")) for name in names]
            if sum(arm_links) == 1:
                arm_scene_contacts.append(names)
        distance = float(1000 * np.linalg.norm(actual_pos - target_pos))
        angle = float(np.rad2deg(Rotation.from_matrix(target_rot @ actual_rot.T).magnitude()))
        self.tracking.append({
            "position_error_mm": distance, "orientation_error_deg": angle,
            "within_reference_tolerance": bool(distance <= 5 and angle <= 2),
            "joint_error_rad": float(np.linalg.norm(actual_joints - target)),
            "base_displacement_mm": float(1000 * np.linalg.norm(self.ik.base_pos - base_pos)),
            "sim_steps": self.env._sim_steps - start_step,
            "joint_step_budget": step_budget,
            "arm_scene_contacts_at_end": arm_scene_contacts,
        })


def tcp_waypoints(start, target, start_rotation, target_rotation):
    distance = float(np.linalg.norm(target - start))
    angle = float((target_rotation * start_rotation.inv()).magnitude())
    segments = max(1, int(np.ceil(distance / 0.035)), int(np.ceil(angle / np.deg2rad(15))))
    fractions = np.arange(1, segments + 1) / segments
    rotations = Rotation.concatenate([start_rotation, target_rotation])
    positions = [target if fraction == 1 else start + fraction * (target - start) for fraction in fractions]
    return list(zip(positions, Slerp([0, 1], rotations)(fractions)))


class CartesianLiberoArm(ObservedRobotArm):
    """Track the native TCP with optional fixture avoidance for direct moves."""

    def __init__(self, env, ik_solver, cfg, *, efficient_waypoints=False):
        super().__init__(env, ik_solver, cfg)
        if np.any(self._tcp_offset):
            raise ValueError("Cartesian transfer uses the native grip-site origin")
        self.motions = []
        self.efficient_waypoints = efficient_waypoints
        self.plan_direct_move = False
        self.carried = None
        self.contact_phase = False
        self.grasp_approach = None

    def _fixture_contacts(self, joints):
        self.ik.fk(joints)
        model, data = self.ik.model, self.ik.data
        carried_root = None
        if self.carried is not None:
            carried_root, relative_pos, relative_rot = self.carried
            address = int(model.jnt_qposadr[model.body_jntadr[carried_root]])
            tcp_rot = data.xmat[self.env._eef_idx].reshape(3, 3)
            data.qpos[address:address + 3] = data.xpos[self.env._eef_idx] + tcp_rot @ relative_pos
            data.qpos[address + 3:address + 7] = (Rotation.from_matrix(tcp_rot) * relative_rot).as_quat(scalar_first=True)
            mujoco.mj_fwdPosition(model, data)
        contacts = {}
        for contact in data.contact[:data.ncon]:
            if contact.dist >= -0.0005:
                continue
            a, b = (int(i) for i in contact.geom)
            bodies = [int(model.geom_bodyid[g]) for g in (a, b)]
            roots = [int(model.body_rootid[body]) for body in bodies]
            robot = [model.body(i).name.startswith(("robot0_link", "gripper0_")) for i in bodies]
            if carried_root is not None and carried_root in roots:
                other = 1 - roots.index(carried_root)
                if robot[other] or roots[other] == carried_root:
                    continue
            else:
                if sum(robot) != 1:
                    continue
                scene_root = roots[1 if robot[0] else 0]
                root_joint = int(model.body_jntadr[scene_root])
                if root_joint >= 0 and model.jnt_type[root_joint] == mujoco.mjtJoint.mjJNT_FREE:
                    continue
            pair = tuple(sorted((a, b)))
            contacts[pair] = max(contacts.get(pair, 0.0), -float(contact.dist))
        return contacts

    def _fixture_route_issue(self, waypoints, start_joints, *, allow_initial_contact):
        self.ik.sync()
        previous = start_joints
        allowed = self._fixture_contacts(previous) if allow_initial_contact else {}
        last_index = len(waypoints) - 1
        for index, (waypoint, rotation) in enumerate(waypoints):
            joints = self.ik.solve(waypoint, rotation.as_quat(scalar_first=True), previous,
                                  record=False, terminal=index == last_index)
            steps = max(1, int(np.ceil(np.max(np.abs(joints - previous)) / 0.08)))
            for sample in range(1, steps + 1):
                contacts = self._fixture_contacts(previous + (sample / steps) * (joints - previous))
                if any(depth > allowed.get(pair, -0.001) + 0.001
                       for pair, depth in contacts.items()) and not (
                           self.contact_phase and index == last_index and sample == steps):
                    return "fixture_contact"
                allowed = {pair: depth for pair, depth in allowed.items() if pair in contacts}
            if index == last_index and contacts and not self.contact_phase:
                return "fixture_at_goal"
            position_limit = 0.005 if index == last_index else 0.020
            if np.linalg.norm(self.ik.base_rot.T @ (self.ik.data.xpos[self.env._eef_idx] -
                                                   self.ik.base_pos) - waypoint) > position_limit:
                return "ik_position"
            actual_orientation = self.ik.base_rot.T @ self.ik.data.xmat[self.env._eef_idx].reshape(3, 3)
            if (rotation * Rotation.from_matrix(actual_orientation).inv()).magnitude() > np.deg2rad(2 if index == last_index else 4):
                return "ik_orientation"
            previous = joints
        return None

    def _joint_waypoint_route(self, joints, target, target_rotation):
        route = []
        for pose in joints:
            position, rotation = self.ik.fk(pose)
            route.append((self.ik.base_rot.T @ (position - self.ik.base_pos),
                          Rotation.from_matrix(self.ik.base_rot.T @ rotation)))
        route[-1] = (target, target_rotation)
        return route

    def _carried_joint_route(self, start_joints, target, rotation):
        self.ik.sync()
        ik = self.ik
        world_position = ik.base_pos + ik.base_rot @ target
        world_rotation = ik.base_rot @ rotation.as_matrix()
        rng = np.random.default_rng(12)
        seeds = [start_joints, getattr(ik, "home", start_joints),
                 *rng.uniform(ik.limits[:, 0], ik.limits[:, 1], (24, len(start_joints)))]
        goals = []
        for seed in seeds:
            joints = ik._iterate(world_position, world_rotation, seed)
            position, orientation = ik.fk(joints)
            if (np.linalg.norm(world_position - position) > .003 or
                    Rotation.from_matrix(world_rotation @ orientation.T).magnitude() > np.deg2rad(2) or
                    any(np.linalg.norm(joints - old) < .08 for old in goals)):
                continue
            goals.append(joints)
        clear = [joints for joints in goals if not self._fixture_contacts(joints)]
        for joints in sorted(clear, key=lambda goal: np.linalg.norm(goal - start_joints)):
            path = self._grasp_joint_detour(start_joints, joints)
            if path:
                return path
        return None

    def _position_route(self, start, target, start_rotation, target_rotation):
        if self.grasp_approach is not None:
            approach, joints = self.grasp_approach
            self.grasp_approach = None
            if np.allclose(approach, target, rtol=0, atol=1e-6):
                route = self._joint_waypoint_route(joints, target, target_rotation)
                return route, {"kind": "grasp_joint_detour", "screened": True, "joint_waypoints": joints}
        straight = tcp_waypoints(start, target, start_rotation, target_rotation)
        if not self.plan_direct_move:
            return straight, {"kind": "straight"}
        joints = self.env.joint_positions()
        issue = self._fixture_route_issue(straight, joints, allow_initial_contact=True)
        if issue is None:
            return straight, {"kind": "straight", "screened": True}
        attempts = []
        for clearance in (0.04, 0.07, 0.10):
            high = max(start[2], target[2]) + clearance
            raised_start, raised_target = np.r_[start[:2], high], np.r_[target[:2], high]
            lift = tcp_waypoints(start, raised_start, start_rotation, start_rotation)
            traverse = tcp_waypoints(raised_start, raised_target, start_rotation, target_rotation)
            descent = tcp_waypoints(raised_target, target, target_rotation, target_rotation)
            route = lift + traverse + descent
            failure = self._fixture_route_issue(route, joints, allow_initial_contact=True)
            attempts.append({"clearance_m": clearance, "issue": failure})
            if failure is None:
                return route, {"kind": "lift_traverse_descend", "straight_issue": issue, "attempts": attempts,
                               "settle_at": [len(lift) - 1, len(lift) + len(traverse) - 1]}
        if self.carried is not None and not self.contact_phase and issue.startswith("fixture_"):
            path = self._carried_joint_route(joints, target, target_rotation)
            attempts.append({"kind": "carried_joint_detour", "found": path is not None})
            if path is not None:
                return self._joint_waypoint_route(path, target, target_rotation), {
                    "kind": "carried_joint_detour", "screened": True,
                    "straight_issue": issue, "attempts": attempts, "joint_waypoints": path}
        return straight, {"kind": "straight_fallback", "straight_issue": issue, "attempts": attempts}

    def choose_grasp_pose(self, candidates):
        self.grasp_approach = None
        if len(candidates) <= 1:
            return next(iter(candidates), None)
        start, quaternion = self.env.eef_pose_base()
        initial_rotation = Rotation.from_quat(quaternion, scalar_first=True)
        current = self.env.joint_positions()
        def pose_error(position, rotation, seed):
            quaternion = rotation.as_quat(scalar_first=True)
            joints = self.ik.solve(position, quaternion, seed, record=False, terminal=True)
            pos, rot = self.ik.fk(joints)
            expected_pos = self.ik.base_pos + self.ik.base_rot @ position
            expected_rot = self.ik.base_rot @ rotation.as_matrix()
            angle = Rotation.from_matrix(expected_rot @ rot.T).magnitude()
            return float(np.linalg.norm(pos - expected_pos) + 0.1 * angle), joints

        ranked = []
        for pose in candidates:
            goal, approach, rotation = pose
            approach_error, joints = pose_error(approach, rotation, current)
            goal_error, _ = pose_error(goal, rotation, joints)
            ranked.append((approach_error + goal_error, pose, joints))
        ranked.sort(key=lambda row: row[0])
        detours = []
        for index, (error, (goal, approach, rotation), joints) in enumerate(ranked):
            if index >= 12 and error >= 0.015:
                break
            self.contact_phase = True
            try:
                issue = self._fixture_route_issue(tcp_waypoints(approach, goal, rotation, rotation),
                                                   joints, allow_initial_contact=False)
            finally:
                self.contact_phase = False
            if issue is not None:
                continue
            _, check = self._position_route(start, approach, initial_rotation, rotation)
            if check["kind"] != "straight_fallback":
                return goal, approach, rotation
            if error < 0.015:
                detours.append((goal, approach, rotation, joints))
        for goal, approach, rotation, joints in detours[:3]:
            joint_path = self._grasp_joint_detour(current, joints)
            if joint_path is not None:
                self.grasp_approach = approach, joint_path
                return goal, approach, rotation
        # The live move still reports the actual contact and endpoint on an
        # imperfect route. Retain the nearest candidate instead of scoring it.
        return ranked[0][1]

    def _grasp_joint_detour(self, start, goal, *, prefer_direct=False):
        """Search for a collision-free connection to a fixed joint endpoint."""
        self.ik.sync()
        initial = self._fixture_contacts(start)
        if self._fixture_contacts(goal):
            return None

        def clear(a, b):
            count = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.075)))
            return all(
                all(depth <= initial.get(pair, -0.001) + 0.001 for pair, depth in
                    self._fixture_contacts(a + (step / count) * (b - a)).items())
                for step in range(1, count + 1)
            )

        if prefer_direct and clear(start, goal):
            return [goal.tolist()]

        def branch(nodes, index):
            path = []
            while index is not None:
                point, parent = nodes[index]
                path.append(point)
                index = parent
            return path

        def extend(nodes, target, *, connect=False):
            index = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i][0] - target))
            while True:
                point = nodes[index][0]
                step = target - point
                extent = float(np.max(np.abs(step)))
                if extent < 1e-8:
                    return index, True
                next_point = target if extent <= 0.30 else point + (0.30 / extent) * step
                if not clear(point, next_point):
                    return index, False
                nodes.append((next_point, index))
                index = len(nodes) - 1
                if extent <= 0.30 or not connect:
                    return index, extent <= 0.30

        first, second = [(start, None)], [(goal, None)]
        rng = np.random.default_rng(0)
        for attempt in range(100):
            sample = second[0][0] if attempt % 4 == 0 else rng.uniform(self.ik.limits[:, 0], self.ik.limits[:, 1])
            left, _ = extend(first, sample)
            right, reached = extend(second, first[left][0], connect=True)
            if reached:
                route = branch(first, left)[::-1] + branch(second, right)[1:]
                if attempt % 2:
                    route.reverse()
                if len(route) == 1:
                    return [goal.tolist()]
                return [point.tolist() for point in route[1:]]
            first, second = second, first
        return None

    def _has_active_contact(self):
        model = self.ik.model
        data = self.ik.sim.data._data
        for contact in data.contact[:data.ncon]:
            if contact.efc_address < 0:
                continue
            bodies = [model.body(model.geom_bodyid[index]).name for index in contact.geom]
            robot = [body.startswith(("robot0_link", "gripper0_")) for body in bodies]
            if sum(robot) == 1:
                return True
        return False

    def move(self, target_pos, target_quat=None):
        target = np.asarray(target_pos, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("TCP target must be a finite 3D position")
        start, start_quat = self.env.eef_pose_base()
        target_quat = start_quat if target_quat is None else target_quat
        rotations = Rotation.from_quat([start_quat, target_quat], scalar_first=True)
        route, plan = self._position_route(start, target, rotations[0], rotations[1])
        motion = {"requested_base_m": target.tolist(), "requested_base_wxyz": rotations[1].as_quat(scalar_first=True).tolist(),
                  "start_base_m": start.tolist(), "waypoints": [], "max_path_error_mm": 0.0, "horizon_reached": False,
                  "plan": plan, "final_waypoint_attempted": False}
        self.motions.append(motion)
        segment_start = start
        settle_at = plan.get("settle_at", [])
        joint_waypoints = plan.get("joint_waypoints")
        # Detect sustained lack of progress in the live simulator. A stalled
        # waypoint still enters the trace and the final target is still attempted.
        stall_window_steps = 12
        stall_joint_motion_rad = 0.002
        try:
            for index, (waypoint, rotation) in enumerate(route):
                if self.env._episode_done:
                    break
                final_waypoint = index == len(route) - 1
                settle = final_waypoint or index in settle_at
                motion["final_waypoint_attempted"] |= final_waypoint
                direction = waypoint - segment_start
                distance_sq = float(direction @ direction)
                actual_joints = self.env.joint_positions()
                if joint_waypoints is None:
                    joints = self.ik.solve(waypoint, rotation.as_quat(scalar_first=True), actual_joints,
                                          terminal=final_waypoint)
                else:
                    joints = np.asarray(joint_waypoints[index])
                self.ik.sync()
                base_pos = self.ik.base_pos.copy()
                solved_pos, solved_rot = self.ik.fk(joints)
                solved_in_base = self.ik.base_rot.T @ (solved_pos - base_pos)
                budget = max(100 if settle else 24,
                             int(np.ceil(200 * np.max(np.abs(joints - actual_joints)))) + 12)
                start_step = self.env._sim_steps
                self.env._current_joints = joints
                stalled = False
                window_start = actual_joints
                window_motion = 0.0
                current_joints = actual_joints
                stop_reason = "step_budget"
                check_free_pose = self.efficient_waypoints and not settle and joint_waypoints is None
                carrying = self.carried is not None
                command = actual_joints.copy()
                velocity = np.zeros_like(command)
                if check_free_pose:
                    waypoint_world = base_pos + self.ik.base_rot @ waypoint
                    rotation_world = self.ik.base_rot @ rotation.as_matrix()
                    rotation_match = 1 + 2 * np.cos(np.deg2rad(1))
                for step in range(1, budget + 1):
                    if np.linalg.norm(current_joints - joints) <= 0.006:
                        stop_reason = "joint_target"
                        break
                    if carrying:
                        # Ramp the command on loaded moves to avoid sudden
                        # pivots that unload one of the fingers.
                        difference = joints - command
                        desired = np.clip(difference, -0.025, 0.025)
                        velocity += np.clip(desired - velocity, -0.005, 0.005)
                        step_command = np.sign(difference) * np.minimum(np.abs(velocity), np.abs(difference))
                        command += step_command
                        self.env.step(self.env.build_action(command))
                    else:
                        self.env.step(self.env.build_action(joints))
                    current_joints = self.env.joint_positions()
                    window_motion = max(window_motion, float(np.linalg.norm(current_joints - window_start)))
                    ee = self.ik.sim.data.xpos[self.env._eef_idx]
                    point = self.ik.base_rot.T @ (ee - base_pos)
                    progress = np.clip(np.dot(point - segment_start, direction) / distance_sq, 0, 1) if distance_sq else 0
                    deviation = float(1000 * np.linalg.norm(point - (segment_start + progress * direction)))
                    motion["max_path_error_mm"] = max(motion["max_path_error_mm"], deviation)
                    if self.env._episode_done:
                        stop_reason = "sim_horizon"
                        break
                    if check_free_pose and np.linalg.norm(ee - waypoint_world) <= 0.002:
                        ee_rotation = self.ik.sim.data.xmat[self.env._eef_idx].reshape(3, 3)
                        if np.sum(ee_rotation * rotation_world) >= rotation_match and not self._has_active_contact():
                            stop_reason = "free_space_pose"
                            break
                    if step % stall_window_steps == 0:
                        if window_motion < stall_joint_motion_rad and self._has_active_contact():
                            stalled = True
                            stop_reason = "contact_stall"
                            break
                        window_start, window_motion = current_joints, 0.0
                self._record_tracking(joints, base_pos, solved_pos, solved_rot, start_step, budget)
                actual, quaternion = self.env.eef_pose_base()
                error = float(1000 * np.linalg.norm(actual - waypoint))
                angle_error = float(np.rad2deg((rotation * Rotation.from_quat(quaternion, scalar_first=True).inv()).magnitude()))
                motion["waypoints"].append({"requested_base_m": waypoint.tolist(),
                                            "ik_base_m": solved_in_base.tolist(), "actual_base_m": actual.tolist(),
                                            "requested_error_mm": error, "requested_error_deg": angle_error,
                                            "contact_stall": stalled,
                                            "stop_reason": stop_reason,
                                            "tracking_index": len(self.tracking) - 1,
                                            "ik_index": len(self.ik.calls) - 1 if joint_waypoints is None else None})
                segment_start = waypoint
        finally:
            self.env._current_joints = self.env.joint_positions()
            actual, quaternion = self.env.eef_pose_base()
            self._last_commanded_quat = quaternion
            final_angle = (rotations[1] * Rotation.from_quat(quaternion, scalar_first=True).inv()).magnitude()
            final_error = float(1000 * np.linalg.norm(actual - target))
            motion.update(actual_base_m=actual.tolist(), actual_base_wxyz=quaternion.tolist(),
                          position_error_mm=final_error, orientation_error_deg=float(np.rad2deg(final_angle)),
                          reached=bool(final_error <= 5 and final_angle <= np.deg2rad(2)),
                          horizon_reached=self.env._episode_done)
        return "success" if motion["reached"] else "target not reached"

    def home_pose(self):
        joints = np.asarray(self.cfg.home_joints)
        self.ik.sync()
        target, rotation = self.ik.fk(joints)
        target = self.ik.base_rot.T @ (target - self.ik.base_pos)
        rotation = Rotation.from_matrix(self.ik.base_rot.T @ rotation)
        start, _ = self.env.eef_pose_base()
        motion = {"requested_base_m": target.tolist(), "requested_base_wxyz": rotation.as_quat(scalar_first=True).tolist(),
                  "start_base_m": start.tolist(), "waypoints": [], "joint_home": True}
        self.motions.append(motion)
        try:
            self._move_to_joints(joints)
        finally:
            self.env._current_joints = self.env.joint_positions()
            actual, quaternion = self.env.eef_pose_base()
            self._last_commanded_quat = quaternion
            error = float(1000 * np.linalg.norm(actual - target))
            angle = float(np.rad2deg((rotation * Rotation.from_quat(quaternion, scalar_first=True).inv()).magnitude()))
            motion.update(actual_base_m=actual.tolist(), actual_base_wxyz=quaternion.tolist(), position_error_mm=error,
                          orientation_error_deg=angle, reached=bool(error <= 5 and angle <= 2),
                          horizon_reached=self.env._episode_done)
        return "success" if motion["reached"] else "home pose not reached"


class LiberoRollout(RolloutEnv):
    """Describe measured outcomes and keep action coordinates paired with tool calls."""

    def __init__(self, *args, collision_aware_moves=False, repaired_skills=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.motion_feedback = []
        self.collision_aware_moves = collision_aware_moves
        self.repaired_skills = repaired_skills
        self.skills = None

    def reset(self, seed=0):
        if self.repaired_skills:
            self.ctx.perception = self.engine.perception
            self.skills = LiberoSkills(self.ctx, self.env.instruction)
            self.ctx.perception = self.skills
            self.ctx.grasp_executor = self.skills.grasp
            self.ctx.align_top_target = self.skills.align_top_target
        state = super().reset(seed)
        sim = self.env.rob.sim
        model, data = sim.model._model, sim.data._data
        arena = self.env.rob._arena_type
        if arena == "floor":
            geom_id = model.geom("floor").id
            if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_PLANE:
                raise RuntimeError("LIBERO floor arena requires a planar support")
            surface_z = float(data.geom_xpos[geom_id, 2])
        else:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
            if geom_id >= 0 and model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                rotation = data.geom_xmat[geom_id].reshape(3, 3)
                surface_z = float(data.geom_xpos[geom_id, 2] + np.abs(rotation[2]) @ model.geom_size[geom_id])
            else:
                surface_z = float(self.env.rob.table_offset[2])
                geom_id = -1
        self.ctx.model_z_offset = float(self.env.base_wxyz_xyz()[6] - surface_z)
        text_part = next(part for part in self.messages[-1]["content"] if part["type"] == "text")
        text_part["text"] = f"\nTask: {self.env.instruction}\n\n{tools._gripper_state_text(self.ctx)}"
        calibration = self.episode_dir / "coordinate_calibration.json"
        saved = json.loads(calibration.read_text())
        saved.update(model_z_equals_base_z_plus=self.ctx.model_z_offset, support_surface_world_z=surface_z,
                     support_geom=model.geom(geom_id).name if geom_id >= 0 else None, arena=arena)
        write(calibration, saved)
        return state

    def _execute_tool(self, name, args):
        before = len(self.arm.motions)
        self.arm.plan_direct_move = self.collision_aware_moves and name == "move"
        carried = None
        if self.skills is not None:
            self.skills.turn = self.turn
            carried = self.skills.carried()
            self.arm.carried = carried if name != "release" else None
            if name in ("move", "align", "grasp", "rotate"):
                self.arm.plan_direct_move = True
        try:
            feedback, ok = super()._execute_tool(name, args)
        finally:
            self.arm.plan_direct_move = False
            self.arm.carried = None
        if self.skills is not None and ok:
            feedback = self.skills.feedback(name, args, feedback, carried)
        motions = self.arm.motions[before:]
        if not motions:
            return feedback, ok
        offset = np.array([0.0, 0.0, self.ctx.model_z_offset])
        for motion in motions:
            motion["requested_table_m"] = (np.asarray(motion["requested_base_m"]) + offset).tolist()
            motion["actual_table_m"] = (np.asarray(motion["actual_base_m"]) + offset).tolist()
            for waypoint in motion["waypoints"]:
                waypoint["requested_table_m"] = (np.asarray(waypoint["requested_base_m"]) + offset).tolist()
                waypoint["actual_table_m"] = (np.asarray(waypoint["actual_base_m"]) + offset).tolist()
        record = {"turn": self.turn, "tool": name, "arguments": args, "motions": motions}
        self.motion_feedback.append(record)
        def position(values):
            return "[" + ", ".join(f"{v:.6f}" for v in values) + "]"

        if name == "move":
            motion = motions[0]
            record["input_transform_error_mm"] = float(
                1000 * np.linalg.norm(np.asarray(args["target_position"]) - motion["requested_table_m"])
            )
            status = "Reached target" if motion["reached"] else "Target not reached"
            stalled = any(w["contact_stall"] for w in motion["waypoints"])
            contact_note = " Motion stalled during contact." if not motion["reached"] and stalled else ""
            if motion["horizon_reached"] and not motion["final_waypoint_attempted"]:
                contact_note += " The simulation ended before the final waypoint."
            feedback = (f"{status}. Requested tabletop position {position(args['target_position'])} m. "
                        f"Measured tabletop position {position(motion['actual_table_m'])} m. "
                        f"Position error {motion['position_error_mm']:.1f} mm.{contact_note}\n"
                        f"{tools._gripper_state_text(self.ctx)}")
            if carried is not None and self.skills.held_body is None:
                feedback += "\nThe object slipped out during this motion. Reacquire it before release."
        elif any(not m["reached"] for m in motions):
            if name == "align" and feedback.startswith("Aligned to "):
                _, _, feedback = feedback.partition(". ")
            elif name in ("rotate", "home_pose"):
                feedback = tools._gripper_state_text(self.ctx)
            elif name == "grasp" and feedback.startswith("Closed gripper — object grasped."):
                _, _, measured = feedback.partition("\n")
                feedback = f"The fingers met resistance after an incomplete approach. Check the grasp.\n{measured}"
            prefix = "Alignment did not reach its target." if name == "align" else "A motion in this tool did not reach its target."
            if any(w["contact_stall"] for m in motions for w in m["waypoints"]):
                prefix += " Motion stalled during contact."
            feedback = f"{prefix}\n{feedback}"
        return feedback, ok


def file_url_messages(messages):
    from base64 import b64encode

    def url(raw):
        path = Path(raw)
        if os.environ.get("GUAVA_INLINE_IMAGES") == "1":
            return "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
        return path.as_uri()

    return [
        {**message, "content": [
            {**part, "image_url": {"url": url(part["image_url"]["url"])}}
            if part["type"] == "image_url" else part
            for part in message["content"]
        ]}
        if isinstance(message["content"], list) else message
        for message in messages
    ]


def run(args):
    from openai import OpenAI

    if not {"grasp_executor", "align_top_target"} <= tools.ToolContext.__dataclass_fields__.keys():
        raise RuntimeError("Apply patches/guava-libero-tools.patch to the pinned Guava checkout first")

    cfg = CollectionConfig(
        sim=SimConfig(task="libero-pro", camera=CameraConfig("agentview", 800, 512), perception="sam3"),
        turn_budget=25, stop_on_reward=False,
    )
    cfg.robot.sam3_url = f"http://127.0.0.1:{args.sam_port}"
    env = LiberoEnv(args.suite, args.task, cfg.sim)
    try:
        env.reset(args.seed)
        native = MujocoIK(env)
        cfg.task_name = env.instruction
        tools._capture_with_depth = capture_rgbd
        arm = CartesianLiberoArm(env, native, cfg.robot, efficient_waypoints=True)
        perception = get_position_solver(cfg.robot, cfg.sim, env)
        ctx = tools.ToolContext(env=env, arm=arm, perception=perception)
        prompt = load()
        prompt += ("\nPreserve distinguishing spatial descriptions in all tools. For placement, align with "
                   "the named support surface (for example the cabinet top or the plate), use the centered "
                   "placement TCP if the tool reports it, and inspect the image after releasing. "
                   "Verify the requested relation visually before declaring Task complete.")
        engine = SimpleNamespace(cfg=cfg, env=env, arm=arm, perception=perception, ctx=ctx,
                                 registry=tools.make_tool_registry(ctx), system_prompt=prompt)
        client = OpenAI(base_url=f"http://127.0.0.1:{args.model_port}/v1", api_key="EMPTY",
                        timeout=180, max_retries=2)
        model = os.environ["GUAVA_WEIGHTS"]
        rows = []
        for seed in range(args.seed, args.seed + args.episodes):
            episode = LiberoRollout(engine=engine, episode_id=seed, output_dir=args.output,
                                    collision_aware_moves=True, repaired_skills=True)
            result = episode.episode_dir / "result.json"
            if result.exists():
                rows.append(json.loads(result.read_text()))
                continue
            started = time.monotonic()
            ctx.was_holding = False
            state = episode.reset(seed)
            if native.sim is not env.rob.sim:
                native = MujocoIK(env)
                arm.ik = native
            native.multistart = True
            native.home = env.joint_positions()
            native.calls.clear()
            arm.tracking.clear()
            arm.motions.clear()
            cfg.robot.home_joints = env.joint_positions().tolist()
            arm.init_orientation()
            responses = []
            print(f"START {args.suite}/{args.task} seed={seed} state={env.state_index}", flush=True)
            while not state["done"]:
                reply = client.chat.completions.create(model=model, messages=file_url_messages(state["messages"]),
                                                       temperature=0, max_tokens=8192)
                choice = reply.choices[0]
                content = choice.message.content or ""
                responses.append({"content": content, "finish_reason": choice.finish_reason,
                                  "usage": reply.usage.model_dump() if reply.usage else None})
                write(episode.episode_dir / "responses.json", responses)
                if choice.finish_reason == "length":
                    state = {"done": True, "info": {"end_reason": "incomplete_model_output"}}
                    break
                try:
                    state = episode.step(content)
                except ValueError as exc:
                    state = {"done": True, "info": {"end_reason": "invalid_tool_format", "error": str(exc)}}
                episode.save_trajectory()
                write(episode.episode_dir / "ik-calls.json", native.calls)
                write(episode.episode_dir / "tcp-tracking.json", arm.tracking)
                write(episode.episode_dir / "motion-feedback.json", episode.motion_feedback)
                write(episode.episode_dir / "skill-feedback.json", episode.skills.history)
            row = {"suite": args.suite, "task_id": args.task, "instruction": env.instruction,
                   "bddl": str(env.bddl) if env.bddl is not None else None,
                   "seed": seed, "init_state_index": env.state_index,
                   "success": env.check_success(), "turns": len(responses),
                   "sim_steps": env._sim_steps, "ik": "libero_mujoco",
                   "ik_calls": len(native.calls), "ik_rejected": sum(c["rejected"] for c in native.calls),
                   "ik_outside_reference": sum(not c["feasible"] for c in native.calls),
                   "tcp_checks": len(arm.tracking),
                   "tcp_outside_reference": sum(not c["within_reference_tolerance"] for c in arm.tracking),
                   "seconds": round(time.monotonic() - started, 2), **state["info"]}
            write(result, row)
            rows.append(row)
            print("DONE", json.dumps(row), flush=True)
        write(args.output / "summary.json", {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
              "end_reasons": dict(Counter(r["end_reason"] for r in rows)), "results": rows})
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite")
    parser.add_argument("task", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--model-port", type=int, default=8000)
    parser.add_argument("--sam-port", type=int, default=8114)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.seed < 1 or args.episodes < 1:
        parser.error("--seed and --episodes must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
