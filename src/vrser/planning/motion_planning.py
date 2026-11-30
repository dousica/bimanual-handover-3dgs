"""Offline TCP IK, collision checking and joint-space planning. Never opens CAN."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh
import fcl

from vrser.kinematics.collisions import CollisionPreview, d455_support_mesh
from vrser.kinematics.joint_trajectory import continuous_joint_profile
from vrser.kinematics.kinematics import Model, corrected_angles, gap, matrix

from vrser.paths import PROJECT_ROOT as ROOT, config_file
ARMS = ("piper", "nero")
TASK_JOINT_CAPS = (30., 20., 220.)  # deg/s, deg/s², deg/s³, as in PiperLab TCP tasks.
SMOOTH_JOINT_CAPS = (50., 50., 450.)  # deg/s, deg/s², deg/s³, smooth steady production speed.
MOVE_J_SPEED_PERCENT = 60
MOVE_J_TAKEOVER_PERCENT = 3
EXECUTION_MODE = "continuous_move_j"
INTER_ARM_CLEARANCE_MM = 10.
TABLE_CLEARANCE_M = .005
D455_KEEPOUT_M = .02
EDGE_STEP = .0075  # L1 joint distance, not a fraction of the full joint range.
# AgileX NERO 7 DoF verified firmware safe limits (device-joint-limits.json: J2 ±100°, J4 -58~123°, J7 ±90°).
# Keep strictly inside firmware limits so CAN MOVE J never hits the -103.3° mechanical stop or lurches past clamp.
NERO_NOMINAL_LIMITS_DEG = (
    (-155., 155.), (-99.5, 99.5), (-158., 158.), (-58., 122.5),
    (-158., 158.), (-42., 55.), (-89.5, 89.5),
)


class PlanningError(ValueError):
    pass


def joint_bounds(arm, cal, model, start):
    """Return application motion bounds in raw encoder coordinates."""
    if arm == "nero":
        low, high = np.radians(NERO_NOMINAL_LIMITS_DEG).T
        offset = np.radians(corrected_angles(arm, np.zeros(len(low)), cal["config"]))
        return low - offset, high - offset, "松灵官网 NERO 标称关节范围"

    rows = json.loads((ROOT / "records/device-joint-limits.json").read_text())[arm]["limits"]
    if all(rows):
        low = np.radians([r["min_deg"] for r in rows])
        high = np.radians([r["max_deg"] for r in rows])
        source = "设备读取的关节限位"
    else:
        joints = [model.root.find(f"joint[@name='joint{i+1}']/limit") for i in range(len(start))]
        offset = np.radians(corrected_angles(arm, np.zeros(len(start)), cal["config"]))
        low = np.array([float(j.get("lower")) for j in joints]) - offset
        high = np.array([float(j.get("upper")) for j in joints]) - offset
        source = "官方 URDF 保守限位（设备未返回限位）"
    if arm == "piper":
        low[-1] = max(low[-1], math.radians(-120.))
        high[-1] = min(high[-1], math.radians(120.))
    return low, high, source


def zero_boundary_feedback(arm, joint, angle):
    if arm == "piper" and ((joint == 2 and -1. <= angle < 0.) or (joint == 3 and 0. < angle <= 1.)):
        return 0.
    return angle


def bounded_joint_start(arm, raw, low, high):
    """Match PiperLab's encoder jitter handling and use legal initial setpoints."""
    tolerance = 1. if arm == "nero" else .5
    angles = zip(np.degrees(raw), np.degrees(low), np.degrees(high), strict=True)
    violations = []
    for index, (value, lower, upper) in enumerate(angles, 1):
        measured = zero_boundary_feedback(arm, index, value)
        if not lower - tolerance - 1e-9 <= measured <= upper + tolerance + 1e-9:
            violations.append(f"J{index} 实测 {value:.2f}°，超出限位 [{lower:g}°, {upper:g}°]")
    if violations:
        detail = "，".join(violations)
        if arm == "nero":
            detail += "（已允许 1° 起点偏差）"
        raise PlanningError(f"{arm.upper()} {detail}。请用示教移回限位内。")
    return np.clip(raw, low, high)


def build_joint_trajectory(path, speed_percent):
    if speed_percent == 10:
        return continuous_joint_profile(np.degrees(path), *SMOOTH_JOINT_CAPS)
    if speed_percent not in (1, 3, 5):
        raise PlanningError("未知轨迹速度档位")
    scale = speed_percent / 5.
    caps = tuple(limit * scale**power for power, limit in enumerate(TASK_JOINT_CAPS, 1))
    return continuous_joint_profile(np.degrees(path), *caps)


def validate_joint_trajectory(scene, trajectory, *, max_step_deg=None, low=None, high=None):
    # Match the geometry check resolution, including smooth bends between knots.
    joint_count = len(trajectory.position(0.))
    step = float(max_step_deg) if max_step_deg is not None else (math.degrees(EDGE_STEP) / joint_count)
    for stamp in trajectory.sample_times(max_step_deg=step):
        q = np.radians(trajectory.position(stamp))
        if low is not None and high is not None and (np.any(q < low - 1e-6) or np.any(q > high + 1e-6)):
            raise PlanningError("圆角过渡轨迹超出关节限位")
        if not scene.valid(q):
            raise PlanningError("连续轨迹碰撞检查失败：" + scene.last_reason)


class ArmKinematics:
    def __init__(self, arm, cal):
        self.arm, self.cal = arm, cal
        self.model = pin.buildModelFromUrdf(str(ROOT / "models" / f"{arm}.urdf"))
        self.data = self.model.createData()
        self.n = 6 if arm == "piper" else 7
        self.indices = [self.model.joints[self.model.getJointId(f"joint{i+1}")].idx_q for i in range(self.n)]
        self.offset = np.radians(corrected_angles(arm, np.zeros(self.n), cal["config"]))
        self.base = matrix(cal["transforms"][f"world_from_{arm}_base"])
        self.fid = self.model.getFrameId("tcp")

    def tcp(self, raw, width=0.):
        q = pin.neutral(self.model)
        q[self.indices] = np.asarray(raw) + self.offset
        for name, value in (("gripper", width), ("gripper_joint1", width*.5), ("gripper_joint2", -width*.5)):
            jid = self.model.getJointId(name)
            if jid < self.model.njoints:
                q[self.model.joints[jid].idx_q] = value
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.base @ self.data.oMf[self.fid].homogeneous

    def solve(self, target, start, low, high, position_only=False, validator=None):
        target = matrix(target)
        # Numeric residuals around Pinocchio FK avoid convention-dependent SE(3) Jacobian signs.
        def residual(q):
            current = self.tcp(q)
            pos = (current[:3, 3]-target[:3, 3]) * 8.
            rot = Rotation.from_matrix(target[:3, :3].T @ current[:3, :3]).as_rotvec()
            regularizer = (q-start) * .0005
            return np.r_[pos, [] if position_only else rot, regularizer]
        rng = np.random.default_rng(17)
        margin = np.minimum(1e-7, (high - low) * 0.25)
        lo_s, hi_s = low + margin, high - margin
        local_seeds = [np.clip(start, lo_s, hi_s)]
        local_seeds += [np.clip(start+rng.normal(0., .35, self.n), lo_s, hi_s) for _ in range(9)]
        best_valid = None
        best_any = None

        def _try_seeds(seeds):
            nonlocal best_valid, best_any
            for seed in seeds:
                fit = least_squares(residual, seed, bounds=(low, high), max_nfev=170,
                                    ftol=1e-9, xtol=1e-9, gtol=1e-9)
                mm, deg = gap(self.tcp(fit.x), target)
                if mm <= .8 and (position_only or deg <= .3):
                    cost = float(np.linalg.norm(fit.x-start))
                    cand = (cost, fit.x.copy(), mm, deg)
                    if best_any is None or cost < best_any[0]:
                        best_any = cand
                    if validator is None or validator(fit.x):
                        if best_valid is None or cost < best_valid[0]:
                            best_valid = cand
                        if cost < .4:
                            return True
            return False

        if not _try_seeds(local_seeds) and best_valid is None and (position_only or validator is not None):
            # Reachable targets far from folded start poses (or obstructed in one orientation)
            # may need wider workspace seeds across the legal joint range.
            mid = 0.5 * (lo_s + hi_s)
            wide_seeds = [mid] + [rng.uniform(lo_s, hi_s) for _ in range(5)]
            _try_seeds(wide_seeds)

        chosen = best_valid if best_valid is not None else best_any
        if chosen is None:
            raise PlanningError("逆运动学无解：目标不可达、姿态受限或关节达到限位；请调整目标位置或选择只约束位置")
        return chosen[1], {"position_error_mm": chosen[2], "orientation_error_deg": chosen[3]}


class PlanningScene:
    """Conservative link hulls; independent instance per planning/execution job."""
    def __init__(self, cal, rows, moving_arm):
        self.cal, self.rows, self.arm = cal, rows, moving_arm
        self.models = {a: Model(ROOT / "models" / f"{a}.urdf") for a in ARMS}
        self.engine = CollisionPreview(self.models, d455_support_mesh(cal))
        self.bases = {a: matrix(cal["transforms"][f"world_from_{a}_base"]) for a in ARMS}
        self.vertices, self.allowed, self.exact = {}, {}, {}
        for arm, model in self.models.items():
            parent = {link: link for link in model.links}
            def root(link):
                while parent[link] != link:
                    link = parent[link]
                return link
            for joint in model.joints:
                if joint.get("type") == "fixed":
                    parent[root(joint.find("child").get("link"))] = root(joint.find("parent").get("link"))
            group = {link: root(link) for link in model.links}
            adjacent = {frozenset((group[j.find("parent").get("link")], group[j.find("child").get("link")])) for j in model.joints}
            # The official NERO wrist meshes overlap across its short intermediate wrist link.
            # This is a fixed local wrist assembly exclusion, never inferred from arbitrary start contacts.
            if arm == "nero":
                adjacent.add(frozenset((group["link5"], group["link7"])))
            allowed = set()
            names = self.engine.links[arm]
            for i, one in enumerate(names):
                for two in names[i+1:]:
                    if group[one] == group[two] or frozenset((group[one], group[two])) in adjacent or {one, two} == {"gripper_link1", "gripper_link2"}:
                        allowed.add(tuple(sorted((one, two))))
            self.allowed[arm] = allowed
            self.vertices[arm] = self.engine.hull_vertices[arm]
            self.exact[arm] = trimesh.collision.CollisionManager()
        self.fixed = {a: self.frames(a, np.radians(rows[a]["joints_deg"])) for a in ARMS}
        self.checks = 0
        self.last_reason = ""

    def _ensure_exact(self, arm, name):
        if name in self.exact[arm]._objs:
            return
        from vrser.kinematics.kinematics import origin
        model = self.models[arm]
        link = model.root.find(f"link[@name='{name}']")
        pieces = []
        for collision in link.findall("collision"):
            node = collision.find("geometry/mesh")
            if node is None:
                continue
            mesh = trimesh.load_mesh(model.path.parent / node.get("filename"), process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.to_geometry()
            mesh = mesh.copy()
            if node.get("scale"):
                mesh.apply_scale([float(v) for v in node.get("scale").split()])
            mesh.apply_transform(origin(collision.find("origin")))
            pieces.append(mesh)
        original = trimesh.util.concatenate(pieces)
        self.exact[arm].add_object(name, original)

    def frames(self, arm, raw):
        width = self.rows[arm]["gripper"]["model_width_m"]
        corrected = corrected_angles(arm, np.degrees(raw), self.cal["config"])
        return {n: self.bases[arm] @ t for n, t in self.models[arm].frames(np.radians(corrected), width).items()}

    def valid(self, q):
        self.checks += 1
        frames = dict(self.fixed)
        frames[self.arm] = self.frames(self.arm, q)
        result = self.engine.evaluate(frames)
        distance_mm = result["distance_mm"]
        if result.get("intersecting") or distance_mm < INTER_ARM_CLEARANCE_MM:
            links = result.get("closest_links", ())
            pair = f"（PiPER {links[0]} / NERO {links[1]}）" if len(links) == 2 else ""
            self.last_reason = f"两臂净距 {distance_mm:.2f} mm，低于 {INTER_ARM_CLEARANCE_MM:g} mm{pair}"
            return False
        for arm, support in result.get("d455_support", {}).items():
            if support["intersecting"]:
                links = "、".join(support["links"])
                self.last_reason = f"{arm.upper()} 与 D455 支撑杆碰撞" + (f"（{links}）" if links else "")
                return False
        camera = matrix(self.cal["transforms"]["world_from_d455"])[:3, 3]
        for arm in ARMS:
            manager = self.engine.managers[arm]
            hit, pairs = manager.in_collision_internal(return_names=True)
            unsafe = {tuple(sorted(pair)) for pair in pairs} - self.allowed[arm]
            # Hull overlap can cover empty space around bent links. Resolve candidate
            # non-adjacent self contacts using the original official triangle meshes.
            for one, two in sorted(unsafe):
                for name in (one, two):
                    self._ensure_exact(arm, name)
                    self.exact[arm].set_transform(name, frames[arm][name])
                if fcl.collide(self.exact[arm]._objs[one]["obj"], self.exact[arm]._objs[two]["obj"],
                               fcl.CollisionRequest(), fcl.CollisionResult()):
                    self.last_reason = f"{arm} 自碰撞：{(one, two)}"
                    return False
            for name, vertices in self.vertices[arm].items():
                if name in ("base_link", "link1"):
                    continue  # Fixed mount and first axis sit on the reference table.
                t = frames[arm][name]
                points = vertices @ t[:3, :3].T + t[:3, 3]
                if points[:, 2].min() < TABLE_CLEARANCE_M:
                    self.last_reason = f"{arm}/{name} 距参考台面 Z=0 不足 {TABLE_CLEARANCE_M*1000:g} mm"
                    return False
                # Conservative bounding-box test of the fixed camera keepout.
                lo, hi = points.min(axis=0), points.max(axis=0)
                if np.linalg.norm(camera-np.clip(camera, lo, hi)) < D455_KEEPOUT_M:
                    self.last_reason = f"{arm}/{name} 进入 D455 的 {D455_KEEPOUT_M*1000:g} mm 保护范围"
                    return False
        self.last_reason = ""
        return True

    def edge(self, one, two):
        count = max(1, int(np.ceil(np.abs(np.asarray(two)-one).sum()/EDGE_STEP)))
        return all(self.valid(np.asarray(one)+(np.asarray(two)-one)*(i/count)) for i in range(count+1))


def plan_arm(request):
    began = time.monotonic()
    cal, rows, arm = request["calibration"], request["rows"], request["arm"]
    if arm not in ARMS:
        raise PlanningError("未知机械臂")
    measured_start = np.radians(rows[arm]["joints_deg"])
    model = Model(ROOT / "models" / f"{arm}.urdf")
    low, high, source = joint_bounds(arm, cal, model, measured_start)
    start = bounded_joint_start(arm, measured_start, low, high)
    kin = ArmKinematics(arm, cal)
    scene = PlanningScene(cal, rows, arm)
    position_only = request.get("position_only", False)
    taught = request.get("home_target_deg")
    if taught is None:
        target = matrix(request["target"])
        mm, deg = gap(kin.tcp(measured_start), target)
        if mm < .2 and (position_only or deg < .2):
            raise PlanningError("目标与当前位置重合，请先拖动 TCP")
        goal, errors = kin.solve(target, start, low, high, position_only,
                                 validator=scene.valid if position_only else None)
    else:
        taught_raw = np.radians(taught)
        if taught_raw.shape != start.shape or not np.isfinite(taught_raw).all():
            raise PlanningError("保存的零位关节角无效")
        goal = bounded_joint_start(arm, taught_raw, low, high)
        target = kin.tcp(taught_raw)
        mm, deg = gap(kin.tcp(goal), target)
        errors = {"position_error_mm": mm, "orientation_error_deg": deg}
    max_change = float(np.degrees(np.max(np.abs(goal-start))))
    if not scene.valid(measured_start):
        raise PlanningError("当前姿态未通过检查："+scene.last_reason)
    if not scene.valid(goal):
        raise PlanningError("目标姿态未通过检查："+scene.last_reason)
    path = [start]
    method = "关节回0" if taught is not None else "连续关节直达"
    if scene.edge(start, goal):
        path.append(goal)
    else:
        if not request.get("allow_detour", False):
            raise PlanningError("直达路径受阻："+scene.last_reason+"。请调整目标，或在高级选项中启用避障绕行")
        from ompl import base as ob, geometric as og
        space = ob.RealVectorStateSpace(len(start))
        bounds = ob.RealVectorBounds(len(start))
        for i in range(len(start)):
            bounds.setLow(i, float(low[i])); bounds.setHigh(i, float(high[i]))
        space.setBounds(bounds)
        ss = og.SimpleSetup(space)
        si = ss.getSpaceInformation()
        ss.setStateValidityChecker(lambda st: scene.valid(np.array([st[i] for i in range(len(start))])))
        # Override OMPL's default coarse edge sampling with the same L1 resolution as direct paths.
        class Validator(ob.MotionValidator):
            def checkMotion(self, s1, s2):
                return scene.edge(np.array([s1[i] for i in range(len(start))]), np.array([s2[i] for i in range(len(start))]))
        validator = Validator(si)
        si.setMotionValidator(validator)
        a, b = space.allocState(), space.allocState()
        for i in range(len(start)):
            a[i], b[i] = float(start[i]), float(goal[i])
        ss.setStartAndGoalStates(a, b)
        ss.setPlanner(og.RRTConnect(si))
        ss.solve(4.)
        if not ss.haveExactSolutionPath():
            raise PlanningError("OMPL 未找到无碰撞路径，请换一个目标位置")
        solution = ss.getSolutionPath()
        points = [np.array([solution.getState(i)[j] for j in range(len(start))]) for i in range(solution.getStateCount())]
        # Greedy shortcuts, all checked with the same validator.
        simplified = [points[0]]; index = 0
        while index < len(points)-1:
            nxt = len(points)-1
            while nxt > index+1 and not scene.edge(points[index], points[nxt]):
                nxt -= 1
            simplified.append(points[nxt]); index = nxt
        path.extend(simplified[1:])
        method = "OMPL RRTConnect"
    if not scene.edge(measured_start, start):
        raise PlanningError("起点限位修正路径受阻：" + scene.last_reason)
    speed_percent = int(request.get("speed_percent", 5))
    trajectory = build_joint_trajectory(path, speed_percent)
    if not trajectory.duration_s:
        raise PlanningError("目标与当前位置重合，请先拖动 TCP")
    if len(path) > 2:
        validate_joint_trajectory(scene, trajectory)
    preview = []
    for stamp in np.linspace(0., trajectory.duration_s, max(3, math.ceil(trajectory.duration_s*25)+1)):
        q = np.radians(trajectory.position(stamp))
        preview.append({"time_s": float(stamp), "q": q.tolist(), "tcp": kin.tcp(q)[:3, 3].tolist()})
    return {"ok": True, "arm": arm, "method": method,
            "waypoints_raw_rad": [q.tolist() for q in path], "preview": preview,
            "goal_raw_rad": goal.tolist(), "actual_target": kin.tcp(goal).tolist(), "requested_target": target.tolist(),
            "execution_mode":EXECUTION_MODE, "speed_percent":speed_percent, "firmware_speed_percent":MOVE_J_SPEED_PERCENT,
            "max_joint_change_deg":max_change,
            "tcp_displacement_mm":float(np.linalg.norm(kin.tcp(goal)[:3,3]-kin.tcp(start)[:3,3])*1000.),
            "ik": errors, "limits_source": source, "lower_raw_rad": low.tolist(), "upper_raw_rad": high.tolist(),
            "boundary_retreat_deg": np.degrees(start-measured_start).tolist(), "checks": scene.checks,
            "home_trim_deg": float(np.max(np.abs(np.degrees(goal) - taught))) if taught is not None else 0.,
            "duration_s": trajectory.duration_s, "planning_s": time.monotonic()-began,
            "scope": "双臂连杆凸包、自碰撞、Z=0参考台面、D455保护区及支撑杆；未建模线缆及被抓物体"}


def plan(request):
    homes = request.get("home_joints_deg")
    if homes is None:
        return plan_arm(request)

    def _try_order(order, allow_detour):
        expected = deepcopy(request["rows"])
        stages = []
        for arm in order:
            goal = np.asarray(homes[arm], dtype=float)
            raw = np.asarray(expected[arm]["joints_deg"], dtype=float)
            if goal.shape != raw.shape or not np.isfinite(goal).all():
                raise PlanningError(f"{arm.upper()} 保存的零位无效")
            low, high, _ = joint_bounds(arm, request["calibration"], Model(ROOT/"models"/f"{arm}.urdf"), np.radians(raw))
            reachable_goal = bounded_joint_start(arm, np.radians(goal), low, high)
            if np.max(np.abs(raw - np.degrees(reachable_goal))) <= 1.:
                continue
            stage_request = {**request, "arm": arm, "rows": deepcopy(expected),
                             "home_target_deg": goal.tolist(),
                             "allow_large_move": True, "allow_detour": allow_detour}
            stage_plan = plan_arm(stage_request)
            stages.append({"arm": arm, "rows": stage_request["rows"], "plan": stage_plan})
            expected[arm]["joints_deg"] = np.degrees(stage_plan["goal_raw_rad"]).tolist()
        return {"ok": True, "execution_mode": EXECUTION_MODE, "stages": stages,
                "duration_s": sum(stage["plan"]["duration_s"] for stage in stages)}

    orders = (ARMS, tuple(reversed(ARMS)))
    order_errors = {}
    blocked_orders = []
    # First pass: prefer a clean direct joint-space order without invoking OMPL.
    for order in orders:
        try:
            return _try_order(order, allow_detour=False)
        except PlanningError as exc:
            message = str(exc)
            order_errors[order] = message
            if "直达路径受阻" in message:
                blocked_orders.append(order)

    # Second pass: if both direct orders were blocked, automatically fall back to OMPL detour.
    if blocked_orders and request.get("allow_detour", True):
        for order in blocked_orders:
            try:
                return _try_order(order, allow_detour=True)
            except PlanningError as exc:
                order_errors[order] = str(exc)

    errors = [f"{' → '.join(order)}：{order_errors[order]}" for order in orders]
    raise PlanningError("回0 无可行顺序。" + "；".join(errors))


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        result = plan(json.loads(request_path.read_text()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result = {"ok": False, "error": str(exc)}
    result_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
