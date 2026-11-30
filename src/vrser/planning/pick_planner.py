"""Offline point-cloud ray picking and 5-phase pick trajectory planner.

Phases planned and validated with FCL (never opens CAN or moves hardware):
  1. open_gripper     : ramp gripper from current width to open_width_mm
  2. move_to_pregrasp : collision-free move (direct or OMPL RRTConnect) to hover pose above target
  3. descend_to_grasp : Cartesian straight-line descent to grasp TCP pose (with open gripper)
  4. close_gripper    : ramp gripper from open_width_mm to close_width_mm
  5. lift_object      : Cartesian straight-line vertical lift (with closed gripper)
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from vrser.kinematics.kinematics import Model, gap, matrix
from vrser.planning.motion_planning import (
    ARMS,
    EXECUTION_MODE,
    MOVE_J_SPEED_PERCENT,
    ArmKinematics,
    PlanningError,
    PlanningScene,
    bounded_joint_start,
    build_joint_trajectory,
    joint_bounds,
    validate_joint_trajectory,
)

from vrser.paths import PROJECT_ROOT as ROOT, config_file


def pick_point_from_ray(points, ray_origin, ray_direction, *, min_radius_m=0.008, angular_ratio=0.012, depth_band_m=0.015):
    """Find the front-most point cloud surface hit along a 3D click ray.

    Returns dict with hit_world_m and matched_count, or None if the ray misses the cloud.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return None
    origin = np.asarray(ray_origin, dtype=np.float64)
    direction = np.asarray(ray_direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if not (np.isfinite(origin).all() and np.isfinite(direction).all()) or norm < 1e-9:
        return None
    direction = direction / norm

    rel = pts - origin
    depth = rel @ direction
    in_front = depth > 0.05
    if not np.any(in_front):
        return None
    pts = pts[in_front]
    rel = rel[in_front]
    depth = depth[in_front]

    perp = rel - depth[:, None] * direction[None, :]
    perp_dist = np.linalg.norm(perp, axis=1)
    radius = np.maximum(float(min_radius_m), float(angular_ratio) * depth)
    hits = perp_dist <= radius
    if not np.any(hits):
        return None

    hit_pts = pts[hits]
    hit_depth = depth[hits]
    hit_perp = perp_dist[hits]

    # Pick only the front-most surface layer so clicks on an object never pierce through to the table.
    front_mask = hit_depth <= (float(hit_depth.min()) + float(depth_band_m))
    front_pts = hit_pts[front_mask]
    front_perp = hit_perp[front_mask]

    # Take median of the tightest core points for millimeter stability.
    order = np.argsort(front_perp)
    core = front_pts[order[: max(1, min(15, len(order)))]]
    chosen = np.median(core, axis=0)
    return {
        "hit_world_m": chosen.tolist(),
        "matched_count": int(len(front_pts)),
        "nearest_ray_mm": round(float(front_perp.min()) * 1000.0, 2),
    }


def top_down_grasp_pose(xyz_m, yaw_deg=0.0):
    """Build World_from_TCP with TCP +Z pointing straight down (-World Z) and rotated by yaw_deg."""
    pose = np.eye(4, dtype=np.float64)
    rot_down = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    rot_yaw = Rotation.from_euler("z", float(yaw_deg), degrees=True).as_matrix()
    pose[:3, :3] = rot_yaw @ rot_down
    pose[:3, 3] = np.asarray(xyz_m, dtype=np.float64)
    return pose


def _solve_cartesian_segment(kin, scene, start_q, start_pose, end_pose, low, high, *, step_m=0.015, label="直线段"):
    """Solve warm-started IK along a straight Cartesian line and verify every joint edge with FCL."""
    dist = float(np.linalg.norm(end_pose[:3, 3] - start_pose[:3, 3]))
    count = max(2, int(math.ceil(dist / step_m)))
    waypoints = [start_q.copy()]
    prev_q = start_q.copy()
    for i in range(1, count + 1):
        frac = i / count
        pose = start_pose.copy()
        pose[:3, 3] = start_pose[:3, 3] * (1.0 - frac) + end_pose[:3, 3] * frac
        q_sol, _ = kin.solve(pose, prev_q, low, high, position_only=False)
        if not scene.valid(q_sol):
            raise PlanningError(f"{label}第 {i}/{count} 步碰撞检查失败：{scene.last_reason}")
        if not scene.edge(prev_q, q_sol):
            raise PlanningError(f"{label}第 {i}/{count} 步路径受阻：{scene.last_reason}")
        waypoints.append(q_sol)
        prev_q = q_sol
    return waypoints


def _plan_free_segment(scene, start_q, goal_q, low, high, *, allow_detour=True, label="移动段"):
    """Plan a collision-free joint path from start_q to goal_q (direct first, then OMPL RRTConnect)."""
    if scene.edge(start_q, goal_q):
        return [start_q.copy(), goal_q.copy()], "连续关节直达"
    if not allow_detour:
        raise PlanningError(f"{label}直达路径受阻：{scene.last_reason}")

    from ompl import base as ob, geometric as og

    dim = len(start_q)
    space = ob.RealVectorStateSpace(dim)
    bounds = ob.RealVectorBounds(dim)
    for i in range(dim):
        bounds.setLow(i, float(low[i]))
        bounds.setHigh(i, float(high[i]))
    space.setBounds(bounds)
    ss = og.SimpleSetup(space)
    si = ss.getSpaceInformation()
    ss.setStateValidityChecker(lambda st: scene.valid(np.array([st[i] for i in range(dim)])))

    class Validator(ob.MotionValidator):
        def checkMotion(self, s1, s2):
            return scene.edge(
                np.array([s1[i] for i in range(dim)]),
                np.array([s2[i] for i in range(dim)]),
            )

    validator = Validator(si)
    si.setMotionValidator(validator)
    a, b = space.allocState(), space.allocState()
    for i in range(dim):
        a[i], b[i] = float(start_q[i]), float(goal_q[i])
    ss.setStartAndGoalStates(a, b)
    ss.setPlanner(og.RRTConnect(si))
    ss.solve(5.0)
    if not ss.haveExactSolutionPath():
        raise PlanningError(f"{label} OMPL 未找到无碰撞路径（{scene.last_reason or '请调整目标或姿态'}）")
    solution = ss.getSolutionPath()
    points = [np.array([solution.getState(i)[j] for j in range(dim)]) for i in range(solution.getStateCount())]
    simplified = [points[0]]
    index = 0
    while index < len(points) - 1:
        nxt = len(points) - 1
        while nxt > index + 1 and not scene.edge(points[index], points[nxt]):
            nxt -= 1
        simplified.append(points[nxt])
        index = nxt
    return simplified, "OMPL RRTConnect"


def _sample_arm_phase(timeline, t_offset, phase_id, phase_label, trajectory, kin, width_m, hz=25):
    dur = float(trajectory.duration_s)
    steps = max(2, math.ceil(dur * hz) + 1)
    tcp_points = []
    for i, local_t in enumerate(np.linspace(0.0, dur, steps)):
        q = np.radians(trajectory.position(float(local_t)))
        tcp = kin.tcp(q, width_m)[:3, 3].tolist()
        tcp_points.append(tcp)
        if i == 0 and timeline:
            continue
        timeline.append({
            "time_s": round(t_offset + float(local_t), 4),
            "phase": phase_id,
            "phase_label": phase_label,
            "q": q.tolist(),
            "width_m": round(float(width_m), 5),
            "tcp": tcp,
        })
    return t_offset + dur, tcp_points


def _sample_gripper_phase(timeline, t_offset, phase_id, phase_label, q_rad, kin, start_w_m, target_w_m, speed_mm_s, hz=25):
    delta_mm = abs(target_w_m - start_w_m) * 1000.0
    dur = max(0.35, delta_mm / max(5.0, float(speed_mm_s))) if delta_mm > 0.5 else 0.25
    steps = max(2, math.ceil(dur * hz) + 1)
    tcp = kin.tcp(q_rad, start_w_m)[:3, 3].tolist()
    for i, frac in enumerate(np.linspace(0.0, 1.0, steps)):
        w = start_w_m + (target_w_m - start_w_m) * float(frac)
        if i == 0 and timeline:
            continue
        timeline.append({
            "time_s": round(t_offset + float(frac) * dur, 4),
            "phase": phase_id,
            "phase_label": phase_label,
            "q": np.asarray(q_rad, dtype=float).tolist(),
            "width_m": round(float(w), 5),
            "tcp": tcp,
        })
    return t_offset + dur, dur


def plan_pick_sequence(request):
    """Plan the complete 5-phase pick sequence with FCL checks and gripper open/close animation."""
    began = time.monotonic()
    cal = request["calibration"]
    rows = deepcopy(request["rows"])
    arm = request.get("arm", "nero")
    if arm not in ARMS:
        raise PlanningError("未知机械臂")

    grasp_pose = matrix(request["grasp_pose"])
    pre_h = float(request.get("pre_grasp_height_mm", 70.0)) / 1000.0
    lift_h = float(request.get("lift_height_mm", 100.0)) / 1000.0
    open_w_m = float(np.clip(float(request.get("open_width_mm", 100.0)) / 1000.0, 0.0, 0.1))
    # Force-controlled adaptive close has NO fixed endpoint on hardware; preview_close_width_mm is for animation only.
    preview_close_w_m = float(np.clip(float(request.get("preview_close_width_mm", request.get("close_width_mm", 45.0))) / 1000.0, 0.0, 0.1))
    cmd_force_n = float(request.get("cmd_force_n", 0.9))
    grasp_min_n = float(request.get("grasp_min_n", 0.50))
    grasp_dwell_s = float(request.get("grasp_dwell_s", 0.5))
    release_max_n = float(request.get("release_max_n", 0.15))
    min_object_width_mm = float(request.get("min_object_width_mm", 3.0))
    gripper_speed = float(request.get("gripper_speed_mm_s", 50.0))
    speed_percent = int(request.get("speed_percent", 5))
    descend_speed = speed_percent
    allow_detour = bool(request.get("allow_detour", True))

    if not (0.02 <= pre_h <= 0.30 and 0.02 <= lift_h <= 0.35):
        raise PlanningError("预抓抬高须在 20~300 mm、抬升高度须在 20~350 mm 之间")

    pre_pose = grasp_pose.copy()
    pre_pose[2, 3] += pre_h
    lift_pose = grasp_pose.copy()
    lift_pose[2, 3] += lift_h

    measured_start = np.radians(rows[arm]["joints_deg"])
    current_w_m = float(np.clip(rows[arm]["gripper"].get("model_width_m", 0.0), 0.0, 0.1))
    model = Model(ROOT / "models" / f"{arm}.urdf")
    low, high, limits_source = joint_bounds(arm, cal, model, measured_start)
    start_q = bounded_joint_start(arm, measured_start, low, high)
    kin = ArmKinematics(arm, cal)

    # Phase 1: check opening gripper in-place at start_q
    rows_open = deepcopy(rows)
    rows_open[arm]["gripper"]["model_width_m"] = open_w_m
    scene_open = PlanningScene(cal, rows_open, arm)
    if not scene_open.valid(measured_start):
        raise PlanningError("起点张爪姿态未通过碰撞检查：" + scene_open.last_reason)
    if not scene_open.edge(measured_start, start_q):
        raise PlanningError("起点限位修正路径受阻：" + scene_open.last_reason)

    # Phase 2: IK and collision-free path to pre-grasp hover pose
    try:
        pre_q, pre_ik = kin.solve(pre_pose, start_q, low, high, position_only=False)
    except PlanningError as exc:
        raise PlanningError(f"上方预抓位不可达（Z={pre_pose[2,3]*1000:.1f} mm）：{exc}") from exc
    if not scene_open.valid(pre_q):
        raise PlanningError("上方预抓位碰撞检查失败：" + scene_open.last_reason)
    approach_path, approach_method = _plan_free_segment(
        scene_open, start_q, pre_q, low, high, allow_detour=allow_detour, label="移至预抓位"
    )
    approach_traj = build_joint_trajectory(approach_path, speed_percent)
    if approach_traj.duration_s > 0.0 and len(approach_path) > 2:
        validate_joint_trajectory(scene_open, approach_traj)

    # Phase 3: Cartesian straight-line descent from pre-grasp to grasp pose (open gripper)
    descend_path = _solve_cartesian_segment(
        kin, scene_open, pre_q, pre_pose, grasp_pose, low, high, step_m=0.015, label="直线下爪"
    )
    grasp_q = descend_path[-1]
    grasp_mm, grasp_deg = gap(kin.tcp(grasp_q, open_w_m), grasp_pose)
    descend_traj = build_joint_trajectory(descend_path, descend_speed)
    validate_joint_trajectory(scene_open, descend_traj)

    # Phase 4 & 5: force-controlled adaptive close at grasp_q and Cartesian vertical lift
    # Check lift collision conservatively with BOTH open width and preview closed width so any actual
    # settled object width between them is guaranteed collision-free!
    rows_closed = deepcopy(rows)
    rows_closed[arm]["gripper"]["model_width_m"] = preview_close_w_m
    scene_closed = PlanningScene(cal, rows_closed, arm)
    if not scene_closed.valid(grasp_q):
        raise PlanningError("闭合夹爪姿态碰撞检查失败：" + scene_closed.last_reason)
    lift_path = _solve_cartesian_segment(
        kin, scene_closed, grasp_q, grasp_pose, lift_pose, low, high, step_m=0.018, label="垂直抬升"
    )
    lift_q = lift_path[-1]
    lift_traj = build_joint_trajectory(lift_path, descend_speed)
    validate_joint_trajectory(scene_closed, lift_traj)
    validate_joint_trajectory(scene_open, lift_traj)

    # Assemble unified 25 Hz preview timeline (including smooth gripper opening & adaptive closing!)
    timeline = []
    t = 0.0
    phases = []

    t, dur_open = _sample_gripper_phase(
        timeline, t, "open_gripper", f"① 缓速张爪 → {open_w_m*1000:.0f} mm",
        start_q, kin, current_w_m, open_w_m, gripper_speed,
    )
    phases.append({"id": "open_gripper", "label": "① 缓速张爪", "kind": "gripper_open",
                   "start_width_mm": round(current_w_m * 1000.0, 1), "target_width_mm": round(open_w_m * 1000.0, 1),
                   "force_n": round(cmd_force_n, 2), "release_max_n": round(release_max_n, 3),
                   "speed_mm_s": round(gripper_speed, 1), "duration_s": round(dur_open, 2)})

    if approach_traj.duration_s > 1e-4:
        t, approach_tcp = _sample_arm_phase(
            timeline, t, "move_to_pregrasp", f"② 移至上方预抓位 ({approach_method})",
            approach_traj, kin, open_w_m,
        )
    else:
        approach_tcp = [kin.tcp(start_q, open_w_m)[:3, 3].tolist(), kin.tcp(pre_q, open_w_m)[:3, 3].tolist()]
    phases.append({"id": "move_to_pregrasp", "label": "② 移至上方预抓位", "kind": "arm",
                   "method": approach_method, "waypoints_raw_rad": [q.tolist() for q in approach_path],
                   "speed_percent": speed_percent, "duration_s": round(float(approach_traj.duration_s), 2)})

    t, descend_tcp = _sample_arm_phase(
        timeline, t, "descend_to_grasp", "③ 竖直直线下爪",
        descend_traj, kin, open_w_m,
    )
    phases.append({"id": "descend_to_grasp", "label": "③ 竖直直线下爪", "kind": "arm",
                   "method": "笛卡尔直线", "waypoints_raw_rad": [q.tolist() for q in descend_path],
                   "speed_percent": descend_speed, "duration_s": round(float(descend_traj.duration_s), 2)})

    t, dur_close = _sample_gripper_phase(
        timeline, t, "close_gripper", f"④ 力控闭爪（|F|≥{grasp_min_n:.2f}N 保持 {grasp_dwell_s:.1f}s）",
        grasp_q, kin, open_w_m, preview_close_w_m, gripper_speed,
    )
    # Append dwell pause frames at the preview closed pose to visualize the force hold period!
    dwell_steps = max(2, math.ceil(grasp_dwell_s * 10))
    grasp_tcp = kin.tcp(grasp_q, preview_close_w_m)[:3, 3].tolist()
    for i in range(1, dwell_steps + 1):
        timeline.append({
            "time_s": round(t + (i / dwell_steps) * grasp_dwell_s, 4),
            "phase": "close_gripper",
            "phase_label": f"④ 力控稳态保持（≥{grasp_min_n:.2f}N · {grasp_dwell_s:.1f}s）",
            "q": np.asarray(grasp_q, dtype=float).tolist(),
            "width_m": round(float(preview_close_w_m), 5),
            "tcp": grasp_tcp,
        })
    t += grasp_dwell_s
    phases.append({"id": "close_gripper", "label": "④ 力控自适应闭爪", "kind": "gripper_close_force",
                   "force_limit_n": round(cmd_force_n, 2), "grasp_min_n": round(grasp_min_n, 3),
                   "dwell_s": round(grasp_dwell_s, 2), "min_object_width_mm": round(min_object_width_mm, 1),
                   "speed_mm_s": round(min(gripper_speed, 60.0), 1),
                   "duration_s": round(dur_close + grasp_dwell_s, 2)})

    t, lift_tcp = _sample_arm_phase(
        timeline, t, "lift_object", "⑤ 垂直抬升",
        lift_traj, kin, preview_close_w_m,
    )
    phases.append({"id": "lift_object", "label": "⑤ 垂直抬升", "kind": "arm",
                   "method": "笛卡尔直线", "waypoints_raw_rad": [q.tolist() for q in lift_path],
                   "speed_percent": descend_speed, "gripper_tolerance_m": 0.008,
                   "duration_s": round(float(lift_traj.duration_s), 2)})

    return {
        "ok": True,
        "arm": arm,
        "execution_mode": EXECUTION_MODE,
        "firmware_speed_percent": MOVE_J_SPEED_PERCENT,
        "limits_source": limits_source,
        "lower_raw_rad": low.tolist(),
        "upper_raw_rad": high.tolist(),
        "pre_pose": pre_pose.tolist(),
        "grasp_pose": grasp_pose.tolist(),
        "lift_pose": lift_pose.tolist(),
        "grasp_ik": {"position_error_mm": grasp_mm, "orientation_error_deg": grasp_deg},
        "pre_ik": pre_ik,
        "phases": phases,
        "paths": {
            "approach": approach_tcp,
            "descend": descend_tcp,
            "lift": lift_tcp,
        },
        "timeline": timeline,
        "total_duration_s": round(t, 2),
        "planning_s": round(time.monotonic() - began, 3),
        "checks": int(scene_open.checks + scene_closed.checks),
        "goal_raw_rad": lift_q.tolist(),
    }


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        result = plan_pick_sequence(json.loads(request_path.read_text()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result = {"ok": False, "error": str(exc)}
    result_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
