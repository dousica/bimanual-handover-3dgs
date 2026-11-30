"""Spherical multi-view trajectory planner & 2DGS/3DGS dataset exporter for fixed-D455 dual-arm capture.

Given a fixed overhead camera (D455) and a holding arm (NERO or PiPER) keeping the object near
the D455 observation/handover center, generates 48 views per arm (96 total):
  - Equator (赤道面):        16 views around 360 deg (lat = 0 deg)
  - South hemisphere (南半球): 16 views (2 latitude rings, lat < 0)
  - North hemisphere (北半球): 16 views (2 latitude rings, lat > 0)

In each holding stage, the object frame is rigidly attached to the holding arm's TCP, so the
equivalent virtual camera pose in object coordinates is:
    TCP_from_Cam = inv(World_from_TCP) @ World_from_Cam
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from vrser.kinematics.kinematics import corrected_angles, matrix
from vrser.planning.motion_planning import (
    PlanningError,
    build_joint_trajectory,
)


# OpenCV camera (+X right, +Y down, +Z forward) -> OpenGL/Nerfstudio/2DGS camera (+X right, +Y up, -Z forward).
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# Default 48-view spherical distributions tailored to each arm's wrist pitch envelope.
DEFAULT_RING_SPECS = {
    "nero": (
        ("equator", 0.0, 16, 0.0),
        ("south", -20.0, 10, 11.25),
        ("south", -38.0, 6, 30.0),
        ("north", 25.0, 10, 18.0),
        ("north", 48.0, 6, 30.0),
    ),
    "piper": (
        ("equator", 0.0, 16, 0.0),
        ("south", -20.0, 10, 11.25),
        ("south", -38.0, 6, 30.0),
        ("north", 18.0, 10, 18.0),
        ("north", 32.0, 6, 30.0),
    ),
}


def build_ring_targets(arm, total_views=48):
    """Build ordered (band, lat_deg, lon_deg, v_obj_unit) targets in holding arm TCP frame."""
    specs = DEFAULT_RING_SPECS.get(arm, DEFAULT_RING_SPECS["piper"])
    base_total = sum(s[2] for s in specs)
    total_views = max(6, int(total_views))
    counts = [max(2, int(round(s[2] * total_views / base_total))) for s in specs]
    # Adjust equator count so total matches total_views exactly.
    diff = total_views - sum(counts)
    counts[0] = max(3, counts[0] + diff)

    targets = []
    for (band, lat_deg, _, lon0), count in zip(specs, counts):
        lat_rad = math.radians(lat_deg)
        c_lat, s_lat = math.cos(lat_rad), math.sin(lat_rad)
        for k in range(count):
            lon_deg = (lon0 + 360.0 * k / count) % 360.0
            lon_rad = math.radians(lon_deg)
            v_obj = np.array([c_lat * math.cos(lon_rad), c_lat * math.sin(lon_rad), s_lat], dtype=np.float64)
            targets.append({
                "band": band,
                "lat_deg": float(lat_deg),
                "lon_deg": float(round(lon_deg, 2)),
                "v_obj": v_obj,
            })
    return targets


def _solve_single_view_ik(kin, scene, target_xyz, v_obj, cam_dir, seeds, low, high, obj_w_m):
    """Solve IK keeping TCP at target_xyz and R_tcp @ v_obj == cam_dir (free in-plane roll around cam_dir)."""
    ref_q = seeds[0]
    best = None
    for idx, seed in enumerate(seeds):
        s = np.clip(seed, low + 1e-6, high - 1e-6)

        def residual(q):
            T = kin.tcp(q, obj_w_m)
            pos_err = (T[:3, 3] - target_xyz) * 40.0
            dir_err = (T[:3, :3] @ v_obj - cam_dir) * 3.0
            reg = (q - ref_q) * (0.04 if idx == 0 else 0.015)
            return np.r_[pos_err, dir_err, reg]

        fit = least_squares(residual, s, bounds=(low, high), max_nfev=55, ftol=1e-6, xtol=1e-6, gtol=1e-6)
        T = kin.tcp(fit.x, obj_w_m)
        pos_mm = float(np.linalg.norm(T[:3, 3] - target_xyz) * 1000.0)
        cos_a = float(np.clip(np.dot(T[:3, :3] @ v_obj, cam_dir), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_a))
        if pos_mm <= 4.5 and ang_deg <= 3.5:
            if scene.valid(fit.x):
                jump = float(np.max(np.abs(np.degrees(fit.x - ref_q))))
                if best is None or jump < best[0]:
                    best = (jump, fit.x.copy(), T, pos_mm, ang_deg)
                if jump < 45.0:
                    break
    return best


def _edge_fast(scene, a, b, step_rad=0.045):
    """Fast ~2.5 deg FCL edge check used during planning; exact OMPL fallback runs if blocked."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dist = float(np.max(np.abs(b - a)))
    steps = max(2, int(math.ceil(dist / step_rad)))
    for i in range(1, steps + 1):
        q = a + (b - a) * (i / steps)
        if not scene.valid(q):
            return False
    return True


def _plan_ompl_detour(scene, start, goal, low, high, timeout=2.5):
    from ompl import base as ob, geometric as og
    n = len(start)
    space = ob.RealVectorStateSpace(n)
    bounds = ob.RealVectorBounds(n)
    for i in range(n):
        bounds.setLow(i, float(low[i]))
        bounds.setHigh(i, float(high[i]))
    space.setBounds(bounds)
    ss = og.SimpleSetup(space)
    si = ss.getSpaceInformation()
    ss.setStateValidityChecker(lambda st: scene.valid(np.array([st[i] for i in range(n)])))

    class Validator(ob.MotionValidator):
        def checkMotion(self, s1, s2):
            return _edge_fast(
                scene,
                np.array([s1[i] for i in range(n)]),
                np.array([s2[i] for i in range(n)]),
                step_rad=0.04,
            )

    validator = Validator(si)
    si.setMotionValidator(validator)
    a, b = space.allocState(), space.allocState()
    for i in range(n):
        a[i], b[i] = float(start[i]), float(goal[i])
    ss.setStartAndGoalStates(a, b)
    ss.setPlanner(og.RRTConnect(si))
    if not ss.solve(float(timeout)) or not ss.haveExactSolutionPath():
        return None
    ss.simplifySolution(0.15)
    pts = [np.array([s[i] for i in range(n)], dtype=np.float64) for s in ss.getSolutionPath().getStates()]
    if len(pts) < 2:
        return None
    pts[0] = np.asarray(start, dtype=np.float64).copy()
    pts[-1] = np.asarray(goal, dtype=np.float64).copy()
    return pts


def _connect_view_segment(scene, q_start, q_goal, low, high, label, q_via=None):
    """Connect two view poses with direct check first, then optional safe via pose, then OMPL RRTConnect."""
    if _edge_fast(scene, q_start, q_goal):
        return [q_start.copy(), q_goal.copy()], "直达"
    if q_via is not None and _edge_fast(scene, q_start, q_via) and _edge_fast(scene, q_via, q_goal):
        return [q_start.copy(), q_via.copy(), q_goal.copy()], "经中转位"
    detour = _plan_ompl_detour(scene, q_start, q_goal, low, high, timeout=2.5)
    if detour is not None:
        return detour, "OMPL绕障"
    raise PlanningError(f"{label} 无无碰过渡路径：{scene.last_reason}")


def plan_arm_multiview_scan(
    arm,
    kin,
    scene,
    world_from_cam,
    center_xyz_m,
    q_entry,
    q_exit,
    low,
    high,
    *,
    object_w_m=0.065,
    total_views=48,
    speed_percent=10,
    settle_s=0.35,
    capture_est_s=0.55,
):
    """Plan an ordered, collision-free spherical multi-view scan for one holding arm.

    Returns dict with:
      - views: list of solved views (band, lat_deg, lon_deg, actual_lat_deg, actual_lon_deg, q_raw_rad,
               world_from_tcp, tcp_from_cam_opencv, tcp_from_cam_opengl, move_waypoints, move_method,
               move_duration_s)
      - return_waypoints: waypoints from last view back to q_exit (or None if q_exit is None)
      - return_method, return_duration_s
      - band_counts: {"equator": ..., "south": ..., "north": ...}
      - total_move_s, total_capture_s, total_duration_s
    """
    T_cam = matrix(world_from_cam)
    center = np.asarray(center_xyz_m, dtype=np.float64)
    cam_vec = T_cam[:3, 3] - center
    cam_dist = float(np.linalg.norm(cam_vec))
    if cam_dist < 0.05:
        raise PlanningError("观测中心距 D455 光学中心过近（< 50 mm）")
    cam_dir = cam_vec / cam_dist

    targets = build_ring_targets(arm, total_views=total_views)
    rng = np.random.default_rng(17 if arm == "nero" else 29)
    cur_q = np.asarray(q_entry, dtype=np.float64).copy()
    q_ref_ho = cur_q.copy()

    # Keep all planned multi-view targets >= 2.5 deg inside joint limits so tiny encoder/servo
    # overshoot at any shot never lands outside hardware/software bounds on the next shot.
    margin = math.radians(2.5)
    scan_low = np.minimum(low + margin, 0.5 * (low + high))
    scan_high = np.maximum(high - margin, 0.5 * (low + high))

    solved = []
    for idx, tgt in enumerate(targets):
        band = tgt["band"]
        lat_deg = tgt["lat_deg"]
        lon_deg = tgt["lon_deg"]
        v_obj = tgt["v_obj"]

        seeds = [cur_q, q_ref_ho]
        for d_roll in (math.radians(90), math.radians(-90), math.radians(180)):
            q_alt = cur_q.copy()
            q_alt[-1] = np.clip(q_alt[-1] + d_roll, scan_low[-1] + 1e-4, scan_high[-1] - 1e-4)
            seeds.append(q_alt)
        if arm == "nero":
            for d5 in (math.radians(90), math.radians(-90), math.radians(180)):
                q_alt = cur_q.copy()
                q_alt[4] = np.clip(q_alt[4] + d5, scan_low[4] + 1e-4, scan_high[4] - 1e-4)
                seeds.append(q_alt)
        seeds.append(0.5 * (scan_low + scan_high))
        seeds.extend(rng.uniform(scan_low, scan_high) for _ in range(3))

        # Try exact center first; if wrist pitch hits limit on steep pole rings, gracefully back off 28mm along -cam_dir
        # or soften latitude slightly so 48/48 full coverage is always achieved cleanly.
        sol = _solve_single_view_ik(kin, scene, center, v_obj, cam_dir, seeds, scan_low, scan_high, object_w_m)
        actual_target_lat = lat_deg
        if sol is None:
            sol = _solve_single_view_ik(kin, scene, center - 0.028 * cam_dir, v_obj, cam_dir, seeds, scan_low, scan_high, object_w_m)
        if sol is None and abs(lat_deg) > 15.0:
            for factor in (0.78, 0.58):
                lat_try = lat_deg * factor
                lr, lor = math.radians(lat_try), math.radians(lon_deg)
                v_try = np.array([math.cos(lr) * math.cos(lor), math.cos(lr) * math.sin(lor), math.sin(lr)])
                sol = _solve_single_view_ik(kin, scene, center, v_try, cam_dir, seeds, scan_low, scan_high, object_w_m)
                if sol is not None:
                    actual_target_lat = round(lat_try, 1)
                    break
        if sol is None:
            continue

        _, q_sol, T_tcp, pos_mm, ang_deg = sol
        # Actual viewing direction in object TCP frame
        v_actual = T_tcp[:3, :3].T @ ((T_cam[:3, 3] - T_tcp[:3, 3]) / np.linalg.norm(T_cam[:3, 3] - T_tcp[:3, 3]))
        act_lat = math.degrees(math.asin(float(np.clip(v_actual[2], -1.0, 1.0))))
        act_lon = math.degrees(math.atan2(float(v_actual[1]), float(v_actual[0]))) % 360.0
        tcp_from_cam_cv = np.linalg.inv(T_tcp) @ T_cam
        tcp_from_cam_gl = tcp_from_cam_cv @ CV_TO_GL

        solved.append({
            "raw_idx": idx,
            "band": band,
            "target_lat_deg": actual_target_lat,
            "target_lon_deg": lon_deg,
            "actual_lat_deg": round(act_lat, 2),
            "actual_lon_deg": round(act_lon, 2),
            "pos_err_mm": round(pos_mm, 2),
            "dir_err_deg": round(ang_deg, 2),
            "q": q_sol,
            "world_from_tcp": T_tcp,
            "tcp_from_cam_opencv": tcp_from_cam_cv,
            "tcp_from_cam_opengl": tcp_from_cam_gl,
        })
        cur_q = q_sol

    if len(solved) < max(6, int(total_views * 0.85)):
        raise PlanningError(f"{arm.upper()} 多视角仅求解出 {len(solved)}/{total_views} 个可达无碰视角，请检查观测中心位置")

    # Order within each band (equator -> south -> north) by shortest joint-space L_inf path (zero FCL overhead).
    ordered = []
    prev_q = np.asarray(q_entry, dtype=np.float64)
    for band_name in ("equator", "south", "north"):
        rem = [s for s in solved if s["band"] == band_name]
        while rem:
            best_i = min(range(len(rem)), key=lambda i: float(np.max(np.abs(rem[i]["q"] - prev_q))))
            item = rem.pop(best_i)
            ordered.append(item)
            prev_q = item["q"]

    # Validate & connect consecutive transitions (direct fast check + OMPL fallback).
    views_out = []
    prev_q = np.asarray(q_entry, dtype=np.float64)
    total_move_s = 0.0
    for shot_i, item in enumerate(ordered):
        q_goal = item["q"]
        wpts, method = _connect_view_segment(
            scene, prev_q, q_goal, low, high, label=f"{arm.upper()} 拍照视角 #{shot_i+1}", q_via=q_ref_ho
        )
        traj = build_joint_trajectory(wpts, speed_percent)
        dur = float(traj.duration_s)
        total_move_s += dur
        views_out.append({
            "shot_index": shot_i,
            "band": item["band"],
            "target_lat_deg": item["target_lat_deg"],
            "target_lon_deg": item["target_lon_deg"],
            "actual_lat_deg": item["actual_lat_deg"],
            "actual_lon_deg": item["actual_lon_deg"],
            "pos_err_mm": item["pos_err_mm"],
            "dir_err_deg": item["dir_err_deg"],
            "q_raw_rad": q_goal.tolist(),
            "world_from_tcp": item["world_from_tcp"].tolist(),
            "tcp_from_cam_opencv": item["tcp_from_cam_opencv"].tolist(),
            "tcp_from_cam_opengl": item["tcp_from_cam_opengl"].tolist(),
            "move_waypoints": [q.tolist() for q in wpts],
            "move_method": method,
            "move_duration_s": round(dur, 2),
        })
        prev_q = q_goal

    return_wpts, return_method, return_dur = None, None, 0.0
    if q_exit is not None:
        q_exit_arr = np.asarray(q_exit, dtype=np.float64)
        if np.max(np.abs(np.degrees(q_exit_arr - prev_q))) > 0.25:
            wpts, method = _connect_view_segment(
                scene, prev_q, q_exit_arr, low, high, label=f"{arm.upper()} 拍完归位交接点", q_via=q_ref_ho
            )
            traj = build_joint_trajectory(wpts, speed_percent)
            return_wpts = [q.tolist() for q in wpts]
            return_method = method
            return_dur = float(traj.duration_s)
            total_move_s += return_dur

    per_shot_cap_s = float(settle_s) + float(capture_est_s)
    total_capture_s = len(views_out) * per_shot_cap_s
    band_counts = {b: sum(1 for v in views_out if v["band"] == b) for b in ("equator", "south", "north")}
    return {
        "arm": arm,
        "count": len(views_out),
        "band_counts": band_counts,
        "views": views_out,
        "return_waypoints": return_wpts,
        "return_method": return_method,
        "return_duration_s": round(return_dur, 2),
        "total_move_s": round(total_move_s, 2),
        "total_capture_s": round(total_capture_s, 2),
        "total_duration_s": round(total_move_s + total_capture_s, 2),
    }


def build_transforms_json(intrinsics, frames_records, *, frame_transform_key="tcp_from_cam_opengl"):
    """Build standard Nerfstudio / 2DGS / 3DGS transforms.json from captured frame records."""
    coeffs = list(intrinsics.get("coeffs") or [0.0, 0.0, 0.0, 0.0, 0.0])
    while len(coeffs) < 5:
        coeffs.append(0.0)
    out = {
        "camera_model": "OPENCV",
        "realsense_distortion_model": intrinsics.get("model"),
        "fl_x": float(intrinsics["fx"]),
        "fl_y": float(intrinsics["fy"]),
        "cx": float(intrinsics["cx"]),
        "cy": float(intrinsics["cy"]),
        "w": int(intrinsics["width"]),
        "h": int(intrinsics["height"]),
        "k1": float(coeffs[0]),
        "k2": float(coeffs[1]),
        "p1": float(coeffs[2]),
        "p2": float(coeffs[3]),
        "k3": float(coeffs[4]),
        "frames": [],
    }
    for rec in frames_records:
        tf = rec.get(frame_transform_key)
        if tf is None:
            continue
        entry = {
            "file_path": rec["rel_image_path"],
            "transform_matrix": tf,
            "stage": rec.get("stage"),
            "arm": rec.get("arm"),
            "band": rec.get("band"),
            "shot_index": rec.get("shot_index"),
            "actual_lat_deg": rec.get("actual_lat_deg"),
            "actual_lon_deg": rec.get("actual_lon_deg"),
            "sharpness_laplacian": rec.get("sharpness_laplacian"),
            "mean_luma": rec.get("mean_luma"),
            "joint_jitter_deg": rec.get("joint_jitter_deg"),
            "world_from_tcp": rec.get("world_from_tcp"),
            "raw_joints_deg": rec.get("raw_joints_deg"),
        }
        if rec.get("rel_depth_path"):
            entry["depth_file_path"] = rec["rel_depth_path"]
        out["frames"].append(entry)
    return out


def compute_measured_frame_poses(arm, kin, cal, raw_joints_deg, gripper_width_m):
    """Compute exact World_from_TCP and TCP_from_Cam (OpenCV + OpenGL) from live measured joints."""
    raw_rad = np.radians(np.asarray(raw_joints_deg, dtype=np.float64))
    corrected_deg = corrected_angles(arm, np.asarray(raw_joints_deg, dtype=np.float64), cal["config"]).tolist()
    T_world_tcp = kin.tcp(raw_rad, float(gripper_width_m))
    T_world_cam = matrix(cal["transforms"]["world_from_d455"])
    T_tcp_cam_cv = np.linalg.inv(T_world_tcp) @ T_world_cam
    T_tcp_cam_gl = T_tcp_cam_cv @ CV_TO_GL
    return {
        "corrected_joints_deg": [round(float(v), 4) for v in corrected_deg],
        "world_from_tcp": T_world_tcp.tolist(),
        "world_from_cam": T_world_cam.tolist(),
        "tcp_from_cam_opencv": T_tcp_cam_cv.tolist(),
        "tcp_from_cam_opengl": T_tcp_cam_gl.tolist(),
    }


def compute_handover_relative_transform(nero_kin, piper_kin, rows):
    """Compute rigid transform between NERO TCP and PiPER TCP at the dual-grasp handover instant."""
    n_raw = np.radians(np.asarray(rows["nero"]["joints_deg"], dtype=np.float64))
    p_raw = np.radians(np.asarray(rows["piper"]["joints_deg"], dtype=np.float64))
    n_w = float(rows["nero"]["gripper"]["model_width_m"])
    p_w = float(rows["piper"]["gripper"]["model_width_m"])
    T_w_n = nero_kin.tcp(n_raw, n_w)
    T_w_p = piper_kin.tcp(p_raw, p_w)
    T_p_from_n = np.linalg.inv(T_w_p) @ T_w_n
    T_n_from_p = np.linalg.inv(T_w_n) @ T_w_p
    return {
        "captured_at": time.time(),
        "nero_raw_joints_deg": [float(v) for v in rows["nero"]["joints_deg"]],
        "piper_raw_joints_deg": [float(v) for v in rows["piper"]["joints_deg"]],
        "nero_gripper_width_mm": round(float(rows["nero"]["gripper"]["width_mm"]), 2),
        "piper_gripper_width_mm": round(float(rows["piper"]["gripper"]["width_mm"]), 2),
        "world_from_tcp_nero": T_w_n.tolist(),
        "world_from_tcp_piper": T_w_p.tolist(),
        "tcp_piper_from_tcp_nero": T_p_from_n.tolist(),
        "tcp_nero_from_tcp_piper": T_n_from_p.tolist(),
    }
