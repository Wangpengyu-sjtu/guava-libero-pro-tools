"""Perception and contact-aware tool execution for the LIBERO adapter."""

import re

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from guava.tools import tools


class LiberoSkills:
    def __init__(self, ctx, instruction):
        self.ctx = ctx
        self.instruction = instruction
        self.perception = ctx.perception
        self.history = []
        self.turn = 0
        self.held_body = None
        self.held_geometry = None
        self.support = None
        self.drawer_heights = {}

    def _cloud(self, mask):
        ctx = self.ctx
        _, points = tools._unproject_pointclouds(ctx.last_depth, ctx.last_K, mask)
        if not len(points):
            raise RuntimeError("The selected mask has no valid RGB-D points")
        return points @ ctx.last_pose_mat[:3, :3].T + ctx.last_pose_mat[:3, 3]

    def _drawer_top_is_destination(self):
        return bool(re.search(r"\b(?:put|place|set)\b.*\b(?:on|onto) (?:the )?top of\b"
                              r".*\b(?:cabinet|drawer)\b", self.instruction.lower()))

    def get_mask(self, prompt, rgb):
        """Ground alternative descriptions and distinguish visually similar instances."""
        query = prompt
        if re.search(r"\b(?:akita|black)\b.*\bbowl\b", prompt, re.I):
            query = "black bowl"
        category = re.search(r"\b(?:alphabet soup|cream cheese|ketchup)\b", prompt, re.I)
        if category:
            aliases = {"alphabet soup": "yellow soup can", "cream cheese": "cream cheese box",
                       "ketchup": "ketchup squeeze bottle"}
            query = aliases[category[0].lower()]
        if self.held_body is not None and "drawer" in prompt.lower() and self._drawer_top_is_destination():
            query = "wooden cabinet"
        levels = r"\b(bottom|lower|lowest|middle|top|upper)\b.*\b(?:drawer|handle)\b"
        handle = re.search(levels, prompt, re.I)
        if (handle is None and re.search(r"\b(?:drawer|handle)\b", prompt, re.I)
                and re.search(r"\bopen\b", self.instruction, re.I)):
            handle = re.search(levels, self.instruction, re.I)
        if handle and query == prompt:
            query = "drawer handle"
        milk = bool(re.search(r"\bmilk\b", prompt, re.I))
        cream_cheese = bool(re.search(r"\bcream cheese\b", prompt, re.I))
        top_k = 6 if handle else 4 if milk or cream_cheese or re.search(r"\bbowls?\b", prompt, re.I) else 1
        try:
            candidates = self.perception.get_candidates(query, rgb, top_k=top_k)
        except RuntimeError:
            if query == prompt:
                raise
            query = prompt
            candidates = self.perception.get_candidates(query, rgb, top_k=top_k)
        index = 0
        grounding = "sam3_score"
        # References come from the visible task instruction. Select among visual
        # candidates without consulting benchmark object names or goal predicates.
        if handle and query == "drawer handle":
            requested = handle[1].lower()
            rank = 1 if requested == "middle" else 2 if requested in ("top", "upper") else 0
            distinct = []
            for i, (mask, score) in enumerate(candidates):
                if score < 0.55 * candidates[0][1] or mask.sum() < 30:
                    continue
                try:
                    z = float(np.median(self._cloud(mask)[:, 2]))
                except RuntimeError:
                    continue
                if all(abs(z - other_z) > 0.027 for other_z, _ in distinct):
                    distinct.append((z, i))
            if len(distinct) == 3:
                height, index = sorted(distinct)[rank]
                self.drawer_heights[rank] = height
                grounding = "drawer_handle_height_order"
            else:
                prior = self.drawer_heights.get(rank)
                matched = [] if prior is None else [(abs(z - prior), i) for z, i in distinct if abs(z - prior) < 0.025]
                if matched:
                    index, grounding = min(matched)[1], "previous_drawer_handle_height"
                else:
                    query = f"{('bottom', 'middle', 'top')[rank]} drawer handle"
                    candidates = self.perception.get_candidates(query, rgb)
                    height = float(np.median(self._cloud(candidates[0][0])[:, 2]))
                    if prior is not None and abs(height - prior) >= 0.025:
                        raise RuntimeError(f"The {query} is occluded; the visible handle is at a different level.")
        elif "bowl" in prompt.lower() and len(candidates) > 1:
            index, grounding = self._bowl_candidate(prompt, rgb, candidates)
        elif (milk or cream_cheese) and len(candidates) > 1:
            height = np.zeros(len(candidates))
            for i, (candidate, _) in enumerate(candidates):
                if candidate.sum() < 40:
                    continue
                try:
                    points = self._cloud(candidate)
                    height[i] = np.percentile(points[:, 2], 95) - np.percentile(points[:, 2], 5)
                except RuntimeError:
                    continue
            # A small, flat package may score slightly higher for the word
            # "milk". Prefer a visible upright carton profile when available.
            if milk:
                taller = np.flatnonzero(height >= max(0.065, height.max() * 0.75))
                if len(taller) and height[0] < 0.55 * height[taller[0]]:
                    index, grounding = int(taller[0]), "upright_carton_profile"
            elif height[0] > 0.075:
                shorter = np.flatnonzero((height >= 0.012) & (height <= 0.55 * height[0]))
                if len(shorter):
                    index, grounding = int(shorter[0]), "flat_box_profile"
        mask = candidates[index][0]
        self.history.append({"turn": self.turn, "kind": "segmentation", "request": prompt,
                             "query": query, "selected": index, "method": grounding,
                             "candidates": [{"score": score, "pixels": int(item.sum()),
                                             "uv_center": np.argwhere(item).mean(axis=0)[::-1].tolist()}
                                            for item, score in candidates]})
        return mask

    def _bowl_candidate(self, prompt, rgb, candidates):
        text = prompt.lower() + " " + self.instruction.lower().split(" and ")[0]
        relation = re.search(r"(?:not |outside )?between (?:the )?(.+?) and (?:the )?([^,.]+)",
                             prompt.lower() + " " + self.instruction.lower())
        # Deduplicate overlapping SAM proposals before applying a relation.
        indices = [0]
        for i, (mask, _) in enumerate(candidates[1:], 1):
            if all(np.count_nonzero(mask & candidates[j][0]) <
                   0.5 * min(mask.sum(), candidates[j][0].sum()) for j in indices):
                indices.append(i)
        if len(indices) < 2:
            return 0, "sam3_score"
        try:
            if relation is not None:
                labels = (relation[1].strip(), re.split(r"\s+and\s+|\s+then\s+", relation[2])[0].strip())
                references = [self.perception.get_candidates(label, rgb)[0][0] for label in labels]
                non_reference = [
                    i for i in indices if all(np.count_nonzero(candidates[i][0] & ref) <
                                             0.35 * min(candidates[i][0].sum(), ref.sum())
                                             for ref in references)
                ]
                if len(non_reference) == 1:
                    return non_reference[0], "excluded_reference_masks"
                if non_reference:
                    indices = non_reference
                centers = np.array([np.median(self._cloud(candidates[i][0]), axis=0) for i in indices])
                a, b = [np.median(self._cloud(ref), axis=0)[:2] for ref in references]
                axis = b - a
                if np.linalg.norm(axis) > 0.03:
                    scale = np.clip((centers[:, :2] - a) @ axis / (axis @ axis), 0.1, 0.9)
                    distance = np.linalg.norm(centers[:, :2] - (a + scale[:, None] * axis), axis=1)
                    if np.ptp(distance) > 0.015:
                        choose = np.argmax if re.match(r"(not |outside )", relation[0]) else np.argmin
                        return indices[int(choose(distance))], "between_reference_objects"
                return indices[0], "filtered_sam3_score"
            if re.search(r"\bbowl\b.*\b(?:in|inside|on top of|on)\b.*\b(?:drawer|cabinet)\b", text):
                centers = np.array([np.median(self._cloud(candidates[i][0]), axis=0) for i in indices])
                cabinet_mask = self.perception.get_candidates("wooden cabinet", rgb)[0][0]
                points = self._cloud(cabinet_mask)
                low, high = np.percentile(points, (5, 95), axis=0)
                height = high[2] - low[2]
                if height > 0.08:
                    near_cabinet = np.all((centers[:, :2] >= low[:2] - 0.04) &
                                          (centers[:, :2] <= high[:2] + 0.04), axis=1)
                    inside = bool(re.search(r"\b(?:in|inside)\b", text))
                    if inside:
                        plausible = near_cabinet & (centers[:, 2] > low[2] + 0.25 * height)
                        plausible &= centers[:, 2] < high[2] + 0.02
                        reference_z = high[2] - 0.30 * height
                    else:
                        plausible = near_cabinet & (centers[:, 2] >= high[2] - 0.04)
                        reference_z = high[2] + 0.03
                    if np.any(plausible):
                        weighted = np.abs(centers[:, 2] - reference_z)
                        weighted[~plausible] = np.inf
                        return indices[int(np.argmin(weighted))], "visible_cabinet_volume"
        except RuntimeError:
            pass
        return 0, "sam3_score"

    def contacts(self):
        """Paired native finger contacts, grouped by movable link or free body."""
        sim = self.ctx.env.rob.sim
        model, data = sim.model._model, sim.data._data
        robot = self.ctx.env.rob.robots[0]
        gripper = robot.gripper
        if isinstance(gripper, dict):
            gripper = next(iter(gripper.values()))
        groups = gripper.important_geoms
        left = set(groups.get("left_fingerpad", ())) | set(groups.get("left_finger", ()))
        right = set(groups.get("right_fingerpad", ())) | set(groups.get("right_finger", ()))
        by_side = [set(), set()]
        for contact in data.contact[:data.ncon]:
            if contact.efc_address < 0:
                continue
            a, b = map(int, contact.geom)
            for finger, other in ((a, b), (b, a)):
                name = model.geom(finger).name
                side = 0 if name in left else 1 if name in right else None
                if side is None:
                    continue
                body = int(model.geom_bodyid[other])
                if model.body(body).name.startswith(("robot0_", "gripper0_")):
                    continue
                while body and model.body_jntnum[body] == 0:
                    body = int(model.body_parentid[body])
                if body:
                    by_side[side].add(body)
        return by_side[0] & by_side[1]

    def carried(self):
        body = self.held_body
        if body is None or body not in self.contacts():
            return None
        sim = self.ctx.env.rob.sim
        model, data = sim.model._model, sim.data._data
        joint = model.body_jntadr[body]
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            return None
        tcp = self.ctx.env._eef_idx
        rotation = data.xmat[tcp].reshape(3, 3)
        position = rotation.T @ (data.xpos[body] - data.xpos[tcp])
        orientation = Rotation.from_matrix(rotation.T @ data.xmat[body].reshape(3, 3))
        return body, position, orientation

    def _edge_poses(self, points, handle):
        # The camera and the robot can be on different sides of the fixture.
        # Include the current side and both normals of the visible handle.
        center = np.median(points, axis=0)
        tcp, quaternion = self.ctx.env.eef_pose_base()
        axes = np.stack([tcp[:2] - center[:2], -center[:2], self.ctx.last_pose_mat[:2, 3] - center[:2]])
        if handle:
            _, _, basis = np.linalg.svd(points[:, :2] - center[:2], full_matrices=False)
            normal = basis[0, ::-1] * [-1, 1]
            axes = np.vstack([axes, normal, -normal])
        norms = np.linalg.norm(axes, axis=1)
        if not np.any(norms > 1e-6):
            return []
        current = Rotation.from_quat(quaternion, scalar_first=True)
        poses = []
        rays = []
        for axis in axes[norms > 1e-6]:
            outward = np.r_[axis / np.linalg.norm(axis), 0.]
            for angle in (0, 30, -30):
                ray = Rotation.from_euler("z", angle, degrees=True).apply(outward)
                if not any(np.dot(ray, old) > 0.97 for old in rays):
                    rays.append(ray)
        vertical = np.array([0., 0., 1.])
        for ray in rays:
            outer = (points - center) @ ray
            goal = center + ray * (np.percentile(outer, 80) - (0.006 if handle else 0.003))
            if not handle:
                goal[2] = np.percentile(points[:, 2], 55) + 0.003
            # An upright palm can reach a protruding rim from the side even
            # when a horizontal wrist would collide with the table.
            down = -vertical
            x = ray if np.dot(current.as_matrix()[:, 0], ray) >= 0 else -ray
            upright = Rotation.from_matrix(np.column_stack([x, np.cross(down, x), down]))
            shallow = goal + 0.005 * ray + [0., 0., 0.010 if handle else 0.004]
            poses.append((shallow, shallow + 0.065 * ray + [0., 0., 0.028], upright))
            for slope in ((0.15, 0.45, 0.8, 1.25, 1.8) if handle else (0.28, 0.65, 1.6)):
                z = -ray - slope * vertical
                z /= np.linalg.norm(z)
                x = vertical - z * z[2]
                x /= np.linalg.norm(x)
                q = min((Rotation.from_matrix(np.column_stack([sign * x, np.cross(z, sign * x), z]))
                         for sign in (1, -1)), key=lambda rot: (current.inv() * rot).magnitude())
                clearance = 0.065
                poses.append((goal.copy(), goal - z * clearance, q))
                if handle and slope >= 0.8:
                    # Keep the palm higher and farther from the cabinet while
                    # grasping the protruding face of a low handle.
                    tip = goal + 0.010 * ray + [0., 0., 0.004]
                    poses.append((tip, tip - z * clearance, q))
        return poses

    def grasp(self, target, points, goal, approach, quat):
        ctx = self.ctx
        arm = ctx.arm
        handle = bool(re.search(r"\b(?:handle|(?:bottom|middle|top) drawer)\b", target.lower()) or
                      re.search(r"\bdrawer\b", target.lower()) and re.search(r"\bopen\b", self.instruction, re.I))
        plate = bool(re.search(r"\b(?:plate|saucer)\b", target.lower()))
        if re.search(r"\bmilk\b", target.lower()):
            low, high = np.percentile(points[:, 2], [10, 95])
            if high - low > 0.04:
                # Pinch the flat carton walls below the tapered top.
                goal = goal.copy()
                goal[2] = low + 0.62 * (high - low)
        candidates = self._edge_poses(points, handle) if handle or plate else [
            (goal, approach, Rotation.from_quat(quat, scalar_first=True))]
        ctx.was_holding = False
        self.held_body = None
        self.held_geometry = None
        if handle or plate:
            self._presqueeze(0.035 if handle else 0.026)
            if ctx.env._episode_done:
                return "The simulation ended while preparing the gripper."
        arm.plan_direct_move = True
        pose = arm.choose_grasp_pose(candidates)
        if pose is None:
            ctx.last_grasp_feedback_raw = "blocked"
            return "No collision-free approach found for the requested grasp. Try another view or approach."
        goal, approach, rotation = pose
        quat = rotation.as_quat(scalar_first=True)
        if arm.move(approach.tolist(), quat) != "success":
            ctx.last_grasp_feedback_raw = "blocked"
            return "Grasp approach was blocked before closing. Reposition and retry."
        arm.contact_phase = True
        try:
            approached = arm.move(goal.tolist(), quat) == "success"
        finally:
            arm.contact_phase = False
        if not approached:
            # A final contact can stop the commanded TCP slightly early. Close
            # only when the observed point is still between the live fingers.
            tcp, actual = ctx.env.eef_pose_base()
            relative = Rotation.from_quat(actual, scalar_first=True).inv().apply(goal - tcp)
            approached = bool(np.all(np.abs(relative) <= [arm.gripper_width() / 2, 0.012, 0.020]))
        if not approached:
            ctx.last_grasp_feedback_raw = "blocked"
            return "Grasp descent was blocked before closing. Try another approach."
        closure = arm.grasp()
        bodies = self.contacts()
        if len(bodies) != 1:
            ctx.last_grasp_feedback_raw = "blocked" if closure == "grasped" else closure
            return "The gripper closed without confirming a grasp on both fingers."
        body = next(iter(bodies))
        self.held_body = body
        # The estimated object geometry here comes from the same RGB-D mask
        # that grounded the grasp. Native contact bodies are used for tactile
        # confirmation and collision checking.
        if not handle:
            point = np.median(points, axis=0)
            point[2] = np.percentile(points[:, 2], 5)
            tcp, actual = ctx.env.eef_pose_base()
            self.held_geometry = Rotation.from_quat(actual, scalar_first=True).inv().apply(point - tcp)
        ctx.was_holding = True
        if self.carried() is not None:
            # Briefly lift free objects to verify the grip before transport.
            self.hold()
            start = np.asarray(ctx.env.eef_pose_base()[0])
            arm.carried = self.carried()
            live = ctx.env.rob.sim.data._data
            before_lift = float(live.xpos[body, 2])
            arm.move((start + [0., 0., 0.018]).tolist(), quat)
            if body not in self.contacts():
                ctx.was_holding = False
                ctx.last_grasp_feedback_raw = "blocked"
                self.held_body = None
                self.held_geometry = None
                return "The object slipped during the grasp check. Reacquire it before moving."
            lift_mm = 1000 * (float(live.xpos[body, 2]) - before_lift)
            self.history.append({"turn": self.turn, "kind": "grasp_check", "lift_mm": lift_mm})
            if lift_mm < 5:
                ctx.last_grasp_feedback_raw = "contact_without_lift"
                return "Both fingers contacted the object, but it did not lift. Check the approach before transport."
        ctx.last_grasp_feedback_raw = "grasped"
        return "grasped"

    def _presqueeze(self, width):
        """Set the jaw opening before low, sideways insertion."""
        env, arm = self.ctx.env, self.ctx.arm
        closing = arm.gripper_width() > width
        env._gripper_fraction = 0. if closing else 1.
        for _ in range(120):
            if env._episode_done or (arm.gripper_width() > width) != closing:
                break
            env._settle(1)
        # With the pinned Panda gripper, zero action holds the actuator target.
        env._gripper_fraction = 0.5
        self.history.append({"turn": self.turn, "kind": "grasp_preshape", "width_m": arm.gripper_width()})

    def hold(self):
        # Keep a small closing reserve after a confirmed grip to maintain force
        # if the object shifts. On Panda this is one native close increment.
        self.ctx.env._gripper_fraction = max(0., self.ctx.env._gripper_fraction - 0.05)

    def placement(self, mask, target):
        """Estimate a support point above a visible horizontal surface."""
        cloud = self._cloud(mask)
        if len(cloud) < 20:
            return None
        high = np.percentile(cloud[:, 2], 95)
        surface = cloud[np.abs(cloud[:, 2] - high) < 0.012]
        if len(surface) < 16 or np.min(np.ptp(surface[:, :2], axis=0)) < 0.025:
            return None
        center = (np.percentile(surface[:, :2], 7, axis=0) +
                  np.percentile(surface[:, :2], 93, axis=0)) / 2
        support = np.r_[center, np.median(surface[:, 2])]
        if "basket" in target.lower() or "bin" in target.lower():
            support[2] = high
        return support

    def align_top_target(self, mask, target, original, clearance):
        self.support = None
        if self.held_geometry is None or self.carried() is None:
            return original
        if not re.search(r"\b(?:plate|saucer|basket|bin|cabinet|drawer|tray)\b", target.lower()):
            return original
        if "drawer" in target.lower() and not self._drawer_top_is_destination():
            return original
        self.support = self.placement(mask, target)
        if self.support is None:
            return original
        _, quaternion = self.ctx.env.eef_pose_base()
        offset = Rotation.from_quat(quaternion, scalar_first=True).apply(self.held_geometry)
        release = self.support - offset + [0., 0., 0.010]
        approach = release.copy()
        approach[2] += clearance
        return approach

    def feedback(self, name, args, feedback, before):
        was_held = self.held_body
        contacts = self.contacts()
        sim_model = self.ctx.env.rob.sim.model._model
        self.history.append({"turn": self.turn, "kind": "tactile", "tool": name,
                             "bilateral_contacts": sorted(sim_model.body(i).name for i in contacts),
                             "had_free_object": before is not None,
                             "closure": self.ctx.last_grasp_feedback_raw if name == "grasp" else None})
        if name == "close_gripper" and len(contacts) == 1:
            self.held_body = next(iter(contacts))
            self.ctx.was_holding = True
        elif name == "close_gripper" and self.held_body is None:
            self.ctx.was_holding = False
            return "The gripper closed without confirming bilateral contact.\n" + tools._gripper_state_text(self.ctx)
        if name == "release":
            self.held_body = self.held_geometry = self.support = None
            if was_held is None:
                return feedback + "\nThe gripper had no confirmed object before this release."
        elif was_held is not None and was_held not in contacts:
            self.held_body = self.held_geometry = self.support = None
            self.ctx.was_holding = False
            return feedback + "\nThe object lost bilateral finger contact. Check the image and reacquire it."
        elif name == "align" and args.get("position") == "top" and self.support is not None:
            _, quaternion = self.ctx.env.eef_pose_base()
            offset = Rotation.from_quat(quaternion, scalar_first=True).apply(self.held_geometry)
            release = self.support - offset + [0., 0., self.ctx.model_z_offset + 0.010]
            self.history[-1]["suggested_release_table_m"] = release.tolist()
            return (feedback + "\nEstimated centered placement TCP in tabletop metres: " +
                    str(release.round(3).tolist()) +
                    ". Use a controlled descent toward this point before releasing.")
        return feedback
