"""Offline dual-arm handover & placement planner (preview-only, never opens CAN).

Plans a full sequential NERO-pick -> mid-air perpendicular handover -> PiPER-place -> dual-return-zero
trajectory with Pinocchio IK, dynamic 90-degree wrist alignment to NERO's actual handover pose,
FCL collision validation, and C2 continuous S-curve joint trajectories.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vrser.kinematics.kinematics import Model, gap, matrix
from vrser.planning.motion_planning import (
    ARMS,
    EXECUTION_MODE,
    ArmKinematics,
    PlanningError,
    PlanningScene,
    bounded_joint_start,
    build_joint_trajectory,
    joint_bounds,
    validate_joint_trajectory,
)
from vrser.planning.multiview_planner import plan_arm_multiview_scan
from vrser.planning.pick_planner import _plan_free_segment, _solve_cartesian_segment, top_down_grasp_pose

from vrser.paths import PROJECT_ROOT as ROOT, config_file


def _normalize(vec):
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        raise PlanningError("零向量无法归一化")
    return arr / n


def _horizontal_facing_axis(from_xy, to_xy):
    delta = np.asarray(to_xy[:2], dtype=np.float64) - np.asarray(from_xy[:2], dtype=np.float64)
    if float(np.linalg.norm(delta)) < 1e-4:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return _normalize([delta[0], delta[1], 0.0])


def _frame_from_z_and_roll(z_axis, roll_deg=0.0):
    """Build an orthonormal rotation matrix with column 2 = z_axis and column 1 rotated by roll_deg."""
    z = _normalize(z_axis)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, ref))) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y0 = _normalize(np.cross(ref, z))
    x0 = _normalize(np.cross(y0, z))
    base_rot = np.column_stack((x0, y0, z))
    return base_rot @ Rotation.from_euler("z", float(roll_deg), degrees=True).as_matrix()


def _solve_axis_aligned_ik(kin, target_xyz, target_z, start_q, low, high):
    """Solve IK matching TCP position and TCP +Z direction while leaving roll around +Z free."""
    target_xyz = np.asarray(target_xyz, dtype=np.float64)
    target_z = _normalize(target_z)

    def residual(q):
        current = kin.tcp(q)
        pos = (current[:3, 3] - target_xyz) * 8.0
        z_err = (current[:3, 2] - target_z) * 2.5
        reg = (q - start_q) * 0.002
        return np.r_[pos, z_err, reg]

    rng = np.random.default_rng(29)
    seeds = [np.clip(start_q, low + 1e-7, high - 1e-7)]
    seeds += [np.clip(start_q + rng.normal(0.0, 0.4, kin.n), low + 1e-7, high - 1e-7) for _ in range(9)]
    best = None
    for seed in seeds:
        fit = least_squares(residual, seed, bounds=(low, high), max_nfev=180, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        cur = kin.tcp(fit.x)
        pos_mm = float(np.linalg.norm(cur[:3, 3] - target_xyz) * 1000.0)
        cos_ang = float(np.clip(np.dot(cur[:3, 2], target_z), -1.0, 1.0))
        axis_deg = float(math.degrees(math.acos(cos_ang)))
        if pos_mm <= 0.8 and axis_deg <= 0.5:
            cost = float(np.linalg.norm(fit.x - start_q))
            if best is None or cost < best[0]:
                best = (cost, fit.x.copy(), cur, pos_mm, axis_deg)
            if cost < 0.5:
                break
    return best


def compute_perpendicular_piper_candidates(nero_tcp_world, overlap_m=0.0, piper_offset_m=(0.0, 0.0, 0.0)):
    """Given NERO's actual handover World_from_TCP, return the two PiPER poses facing opposite with fingers at 90 deg.

    Both AGX grippers open along their local TCP +/-Y axis, so rotating 180 deg around Y (face opposite)
    followed by +/-90 deg around Z guarantees:
      z_piper · z_nero = -1 (head-on opposite)
      y_piper · y_nero =  0 (fingers strictly 90 deg perpendicular)
    overlap_m > 0 advances PiPER's fingertip TCP along z_piper (into NERO's fingers) so both pads enclose the object.
    piper_offset_m shifts PiPER's world handover TCP to compensate any residual cross-arm calibration offset.
    """
    T_n = matrix(nero_tcp_world)
    offset = np.asarray(piper_offset_m, dtype=np.float64)
    overlap = float(overlap_m)
    candidates = []
    for roll_deg in (90.0, -90.0):
        R_p = (
            T_n[:3, :3]
            @ Rotation.from_euler("y", 180.0, degrees=True).as_matrix()
            @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
        )
        T_p = np.eye(4, dtype=np.float64)
        T_p[:3, :3] = R_p
        T_p[:3, 3] = T_n[:3, 3] + R_p[:, 2] * overlap + offset
        candidates.append((roll_deg, T_p))
    return candidates


def _configure_scene(scene, moving_arm, sim_rows):
    """Reuse a single FCL PlanningScene by updating only the moving arm, widths, and fixed frames."""
    scene.arm = moving_arm
    scene.rows = deepcopy(sim_rows)
    scene.fixed = {a: scene.frames(a, np.radians(sim_rows[a]["joints_deg"])) for a in ARMS}
    scene.last_reason = ""
    return scene


def _solve_handover_pair(
    scene,
    cal,
    base_rows,
    handover_xyz_m,
    nero_kin,
    piper_kin,
    nero_seed,
    piper_seed,
    n_low,
    n_high,
    p_low,
    p_high,
    *,
    object_w_m,
    open_w_m,
    backoff_m,
    overlap_m=0.0,
    piper_offset_m=(0.0, 0.0, 0.0),
    taught_handover=None,
):
    """Solve NERO + PiPER handover poses (uses taught_handover directly when provided)."""
    if isinstance(taught_handover, dict) and taught_handover.get("q_nero_deg") and taught_handover.get("q_piper_deg"):
        q_n = bounded_joint_start("nero", np.radians(taught_handover["q_nero_deg"]), n_low, n_high)
        q_p = bounded_joint_start("piper", np.radians(taught_handover["q_piper_deg"]), p_low, p_high)
        T_n = nero_kin.tcp(q_n, object_w_m)
        T_p = piper_kin.tcp(q_p, object_w_m)

        T_n_retreat = T_n.copy()
        T_n_retreat[:3, 3] = T_n[:3, 3] - T_n[:3, 2] * backoff_m
        try:
            q_n_retreat, _ = nero_kin.solve(T_n_retreat, q_n, n_low, n_high, position_only=False)
        except PlanningError:
            q_n_retreat, _ = nero_kin.solve(T_n_retreat, q_n, n_low, n_high, position_only=True)

        T_p_pre = T_p.copy()
        T_p_pre[:3, 3] = T_p[:3, 3] - T_p[:3, 2] * backoff_m
        q_p_pre, _ = piper_kin.solve(T_p_pre, q_p, p_low, p_high, position_only=False)

        rows_app = deepcopy(base_rows)
        rows_app["nero"]["joints_deg"] = np.degrees(q_n).tolist()
        rows_app["nero"]["gripper"]["model_width_m"] = object_w_m
        rows_app["piper"]["joints_deg"] = np.degrees(q_p_pre).tolist()
        rows_app["piper"]["gripper"]["model_width_m"] = open_w_m
        sc_app = _configure_scene(scene, "piper", rows_app)
        if not sc_app.valid(q_p_pre):
            raise PlanningError("示教 PiPER 预交接位碰撞：" + sc_app.last_reason)
        p_slide = _solve_cartesian_segment(
            piper_kin, sc_app, q_p_pre, T_p_pre, T_p, p_low, p_high,
            step_m=0.015, label="PiPER 直线前伸交接段",
        )
        q_p = p_slide[-1]

        rows_both = deepcopy(rows_app)
        rows_both["piper"]["joints_deg"] = np.degrees(q_p).tolist()
        rows_both["piper"]["gripper"]["model_width_m"] = object_w_m
        sc_n_ret = _configure_scene(scene, "nero", rows_both)
        try:
            _solve_cartesian_segment(
                nero_kin, sc_n_ret, q_n, T_n, T_n_retreat, n_low, n_high,
                step_m=0.015, label="NERO 直线后退脱离段",
            )
        except PlanningError:
            if not sc_n_ret.valid(q_n_retreat):
                raise PlanningError("示教 NERO 后退位碰撞：" + sc_n_ret.last_reason)
        return {
            "tag": "taught_handover",
            "q_nero": q_n,
            "q_nero_retreat": q_n_retreat,
            "T_nero": T_n,
            "T_nero_retreat": T_n_retreat,
            "q_piper": q_p,
            "q_piper_pre": q_p_pre,
            "T_piper": T_p,
            "T_piper_pre": T_p_pre,
            "clearance_mm": 0.0,
            "finger_angle_deg": 0.0,
        }

    piper_base = matrix(cal["transforms"]["world_from_piper_base"])[:3, 3]
    z_horiz = _horizontal_facing_axis(handover_xyz_m, piper_base)
    horiz_y = _normalize(np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), z_horiz))

    # Build NERO IK seeds: current seed first, plus a forward-reaching seed if NERO starts folded back.
    nero_seeds = [nero_seed]
    fwd_seed = np.clip(np.radians([85.0, -10.0, -15.0, 110.0, 0.0, -20.0, -10.0]), n_low + 1e-4, n_high - 1e-4)
    if float(np.linalg.norm(fwd_seed - nero_seed)) > 0.3:
        nero_seeds.append(fwd_seed)

    # Prefer strictly orthogonal rolls (0/180/90/-90 deg) at horizontal (0 deg) first,
    # then automatically allow gentle pitch tilts (e.g. +18 deg downward) when the handover point
    # is lower or closer to NERO, falling back to free-roll only if all orthogonal poses fail.
    def _iter_nero_candidates():
        for pitch_deg in (0.0, 18.0, 15.0, 22.0, 12.0, -15.0, 28.0, -25.0):
            z_nero = (
                z_horiz
                if abs(pitch_deg) < 1e-6
                else Rotation.from_rotvec(horiz_y * math.radians(pitch_deg)).apply(z_horiz)
            )
            for roll_deg in (0.0, 180.0, 90.0, -90.0):
                T_cand = np.eye(4, dtype=np.float64)
                T_cand[:3, :3] = _frame_from_z_and_roll(z_nero, roll_deg)
                T_cand[:3, 3] = handover_xyz_m
                for seed in nero_seeds:
                    try:
                        q_n, _ = nero_kin.solve(T_cand, seed, n_low, n_high, position_only=False)
                        yield (f"pitch_{pitch_deg:+.0f}_roll_{roll_deg:+.0f}", q_n, nero_kin.tcp(q_n, object_w_m))
                        break
                    except PlanningError:
                        continue
        for pitch_deg in (0.0, 18.0, 25.0, -15.0):
            z_nero = (
                z_horiz
                if abs(pitch_deg) < 1e-6
                else Rotation.from_rotvec(horiz_y * math.radians(pitch_deg)).apply(z_horiz)
            )
            free_sol = _solve_axis_aligned_ik(nero_kin, handover_xyz_m, z_nero, nero_seeds[-1], n_low, n_high)
            if free_sol is not None:
                yield (f"natural_pitch_{pitch_deg:+.0f}", free_sol[1], free_sol[2])

    best = None
    had_nero = False
    last_reason = "无可行交接姿态"
    for tag, q_n, T_n in _iter_nero_candidates():
        had_nero = True
        # Verify NERO can retreat cleanly along -z_nero after opening gripper.
        T_n_retreat = T_n.copy()
        T_n_retreat[:3, 3] = T_n[:3, 3] - T_n[:3, 2] * backoff_m
        try:
            q_n_retreat, _ = nero_kin.solve(T_n_retreat, q_n, n_low, n_high, position_only=False)
        except PlanningError:
            last_reason = "NERO 在交接点无法沿 -TCP_Z 直线后退脱离"
            continue

        # Dynamically compute PiPER's two 90-deg-perpendicular poses from NERO's ACTUAL solved wrist pose T_n.
        for perp_deg, T_p in compute_perpendicular_piper_candidates(
            T_n, overlap_m=overlap_m, piper_offset_m=piper_offset_m
        ):
            try:
                q_p, _ = piper_kin.solve(T_p, piper_seed, p_low, p_high, position_only=False)
            except PlanningError:
                last_reason = "PiPER 无法对齐垂直 90° 交接姿态"
                continue

            T_p_pre = T_p.copy()
            T_p_pre[:3, 3] = T_p[:3, 3] - T_p[:3, 2] * backoff_m
            try:
                q_p_pre, _ = piper_kin.solve(T_p_pre, q_p, p_low, p_high, position_only=False)
            except PlanningError:
                last_reason = "PiPER 预交接退避位 IK 无解"
                continue

            # Check FCL at: (1) PiPER open approaching NERO holding object, (2) both grippers closed on object,
            # (3) NERO open retreating while PiPER holds object.
            rows_approach = deepcopy(base_rows)
            rows_approach["nero"]["joints_deg"] = np.degrees(q_n).tolist()
            rows_approach["nero"]["gripper"]["model_width_m"] = object_w_m
            rows_approach["piper"]["joints_deg"] = np.degrees(q_p_pre).tolist()
            rows_approach["piper"]["gripper"]["model_width_m"] = open_w_m
            sc_approach = _configure_scene(scene, "piper", rows_approach)
            if not sc_approach.valid(q_p_pre):
                last_reason = "PiPER 预交接位碰撞：" + sc_approach.last_reason
                continue
            if not sc_approach.edge(q_p_pre, q_p):
                last_reason = "PiPER 直线前伸交接碰撞：" + sc_approach.last_reason
                continue
            try:
                p_slide = _solve_cartesian_segment(
                    piper_kin, sc_approach, q_p_pre, T_p_pre, T_p, p_low, p_high,
                    step_m=0.015, label="PiPER 直线前伸交接段",
                )
            except PlanningError as exc:
                last_reason = f"PiPER 直线前伸奇异或无解：{exc}"
                continue
            q_p = p_slide[-1]

            rows_both = deepcopy(rows_approach)
            rows_both["piper"]["joints_deg"] = np.degrees(q_p).tolist()
            rows_both["piper"]["gripper"]["model_width_m"] = object_w_m
            sc_both = _configure_scene(scene, "piper", rows_both)
            if not sc_both.valid(q_p):
                last_reason = "双爪同时闭合交接碰撞：" + sc_both.last_reason
                continue

            frames_both = dict(sc_both.fixed)
            frames_both["piper"] = sc_both.frames("piper", q_p)
            ev = sc_both.engine.evaluate(frames_both)
            clearance_mm = float(ev["distance_mm"])

            rows_retreat = deepcopy(rows_both)
            rows_retreat["nero"]["gripper"]["model_width_m"] = open_w_m
            sc_retreat = _configure_scene(scene, "nero", rows_retreat)
            if not sc_retreat.valid(q_n) or not sc_retreat.edge(q_n, q_n_retreat):
                last_reason = "NERO 松爪直线后退碰撞：" + sc_retreat.last_reason
                continue

            angle_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(T_n[:3, 1], T_p[:3, 1])), 0.0, 1.0))))
            cost = float(np.linalg.norm(q_n - nero_seed) + np.linalg.norm(q_p - piper_seed))
            if best is None or cost < best["cost"]:
                best = {
                    "cost": cost,
                    "tag": tag,
                    "perp_deg": perp_deg,
                    "q_nero": q_n,
                    "q_nero_retreat": q_n_retreat,
                    "T_nero": T_n,
                    "T_nero_retreat": T_n_retreat,
                    "q_piper": q_p,
                    "q_piper_pre": q_p_pre,
                    "T_piper": T_p,
                    "T_piper_pre": T_p_pre,
                    "clearance_mm": clearance_mm,
                    "finger_angle_deg": angle_deg,
                }
        if best is not None:
            break

    if not had_nero:
        raise PlanningError("NERO 无法以水平朝向到达交接点，请调整交接点位置")
    if best is None:
        raise PlanningError(f"空中交接无可行解：{last_reason}")
    return best


def _append_arm_timeline(
    timeline,
    t_offset,
    phase_id,
    phase_label,
    moving_arm,
    traj,
    kins,
    other_q,
    widths,
    ball_mode,
    ball_fixed_xyz,
    hz=20,
):
    dur = float(traj.duration_s)
    steps = max(2, math.ceil(dur * hz) + 1)
    other_arm = "piper" if moving_arm == "nero" else "nero"
    other_tcp = kins[other_arm].tcp(other_q, widths[other_arm])[:3, 3].tolist()
    tcp_pts = []
    for i, local_t in enumerate(np.linspace(0.0, dur, steps)):
        q_mov = np.radians(traj.position(float(local_t)))
        mov_tcp = kins[moving_arm].tcp(q_mov, widths[moving_arm])[:3, 3].tolist()
        tcp_pts.append(mov_tcp)
        if i == 0 and timeline:
            continue
        sample = {
            "time_s": round(t_offset + float(local_t), 4),
            "phase": phase_id,
            "phase_label": phase_label,
            "active_arm": moving_arm,
            moving_arm: {"q": q_mov.tolist(), "width_m": round(float(widths[moving_arm]), 5), "tcp": mov_tcp},
            other_arm: {"q": np.asarray(other_q, dtype=float).tolist(), "width_m": round(float(widths[other_arm]), 5), "tcp": other_tcp},
        }
        sample["ball_xyz"] = (
            sample["nero"]["tcp"] if ball_mode == "nero"
            else (sample["piper"]["tcp"] if ball_mode == "piper" else ball_fixed_xyz)
        )
        timeline.append(sample)
    return t_offset + dur, tcp_pts


def _append_gripper_timeline(
    timeline,
    t_offset,
    phase_id,
    phase_label,
    moving_arm,
    qs,
    kins,
    start_w,
    target_w,
    other_w,
    speed_mm_s,
    ball_mode,
    ball_fixed_xyz,
    hz=20,
):
    delta_mm = abs(target_w - start_w) * 1000.0
    dur = max(0.35, delta_mm / max(5.0, float(speed_mm_s))) if delta_mm > 0.5 else 0.25
    steps = max(2, math.ceil(dur * hz) + 1)
    other_arm = "piper" if moving_arm == "nero" else "nero"
    mov_tcp = kins[moving_arm].tcp(qs[moving_arm], start_w)[:3, 3].tolist()
    other_tcp = kins[other_arm].tcp(qs[other_arm], other_w)[:3, 3].tolist()
    for i, frac in enumerate(np.linspace(0.0, 1.0, steps)):
        w = start_w + (target_w - start_w) * float(frac)
        if i == 0 and timeline:
            continue
        sample = {
            "time_s": round(t_offset + float(frac) * dur, 4),
            "phase": phase_id,
            "phase_label": phase_label,
            "active_arm": moving_arm,
            moving_arm: {"q": np.asarray(qs[moving_arm], dtype=float).tolist(), "width_m": round(float(w), 5), "tcp": mov_tcp},
            other_arm: {"q": np.asarray(qs[other_arm], dtype=float).tolist(), "width_m": round(float(other_w), 5), "tcp": other_tcp},
        }
        sample["ball_xyz"] = (
            sample["nero"]["tcp"] if ball_mode == "nero"
            else (sample["piper"]["tcp"] if ball_mode == "piper" else ball_fixed_xyz)
        )
        timeline.append(sample)
    return t_offset + dur, dur


def plan_handover_sequence(request):
    """Plan the full offline dual-arm pick -> mid-air perpendicular handover -> place -> dual-zero preview."""
    began = time.monotonic()
    cal = request["calibration"]
    rows = deepcopy(request["rows"])
    homes = request["home_joints_deg"]

    grasp_pose = matrix(request["grasp_pose"])
    handover_xyz = np.asarray(request["handover_xyz_m"], dtype=np.float64)
    place_xyz = np.asarray(request["place_xyz_m"], dtype=np.float64)
    if place_xyz[2] < 0.010:
        raise PlanningError(f"放置点 Z={place_xyz[2]*1000:.1f} mm 过低（须 ≥ 10 mm 以满足 5 mm 台面净距并防压物）")

    pre_grasp_h = float(request.get("pre_grasp_height_mm", 70.0)) / 1000.0
    lift_h = float(request.get("lift_height_mm", 100.0)) / 1000.0
    backoff_m = float(request.get("handover_backoff_mm", 70.0)) / 1000.0
    overlap_m = float(request.get("handover_overlap_mm", 0.0)) / 1000.0
    piper_offset_m = np.asarray(request.get("piper_handover_offset_mm", [0.0, 0.0, 0.0]), dtype=np.float64) / 1000.0
    pre_place_h = float(request.get("pre_place_height_mm", 70.0)) / 1000.0
    post_place_h = float(request.get("post_place_lift_mm", 80.0)) / 1000.0
    open_w_m = float(np.clip(float(request.get("open_width_mm", 100.0)) / 1000.0, 0.0, 0.1))
    object_w_m = float(np.clip(float(request.get("object_width_mm", 65.0)) / 1000.0, 0.035, 0.095))
    place_yaw_deg = float(request.get("place_yaw_deg", 0.0))
    speed_percent = int(request.get("speed_percent", 5))
    gripper_speed = float(request.get("gripper_speed_mm_s", 50.0))
    cmd_force_n = float(request.get("cmd_force_n", 0.9))
    grasp_min_n = float(request.get("grasp_min_n", 0.50))
    grasp_dwell_s = float(request.get("grasp_dwell_s", 0.5))
    release_max_n = float(request.get("release_max_n", 0.15))
    min_object_width_mm = float(request.get("min_object_width_mm", 3.0))
    force_by_arm = request.get("force_thresholds", {})
    enable_multiview = bool(request.get("enable_multiview_capture", False))
    views_per_arm = max(6, int(request.get("views_per_arm", 48)))
    capture_settle_s = float(request.get("capture_settle_s", 0.35))

    kins = {a: ArmKinematics(a, cal) for a in ARMS}
    models = {a: Model(ROOT / "models" / f"{a}.urdf") for a in ARMS}
    bounds = {}
    q_cur = {}
    q_home = {}
    w_cur = {}
    for arm in ARMS:
        measured = np.radians(rows[arm]["joints_deg"])
        low, high, _ = joint_bounds(arm, cal, models[arm], measured)
        bounds[arm] = (low, high)
        q_cur[arm] = bounded_joint_start(arm, measured, low, high)
        q_home[arm] = bounded_joint_start(arm, np.radians(homes[arm]), low, high)
        w_cur[arm] = float(np.clip(rows[arm]["gripper"].get("model_width_m", 0.0), 0.0, 0.1))

    sim_rows = deepcopy(rows)
    for arm in ARMS:
        sim_rows[arm]["joints_deg"] = np.degrees(q_cur[arm]).tolist()
        sim_rows[arm]["gripper"]["model_width_m"] = w_cur[arm]

    shared_scene = PlanningScene(cal, sim_rows, "nero")
    timeline = []
    phases = []
    paths = {"nero": [], "piper": [], "handover_approach": [], "place_descend": []}
    t = 0.0
    pick_xyz_list = grasp_pose[:3, 3].tolist()
    place_xyz_list = place_xyz.tolist()

    def _make_scene(arm):
        return _configure_scene(shared_scene, arm, sim_rows)

    def _record_arm(
        phase_id,
        label,
        arm,
        waypoints,
        ball_mode,
        ball_fixed,
        path_key=None,
        *,
        gripper_tolerance_m=0.002,
        other_gripper_tolerance_m=0.002,
    ):
        nonlocal t
        sc = _make_scene(arm)
        traj = build_joint_trajectory(waypoints, speed_percent)
        if len(waypoints) > 2:
            validate_joint_trajectory(sc, traj)
        if traj.duration_s > 1e-4:
            other = "piper" if arm == "nero" else "nero"
            t, pts = _append_arm_timeline(
                timeline, t, phase_id, label, arm, traj, kins,
                q_cur[other], w_cur, ball_mode, ball_fixed,
            )
            paths[arm].extend(pts)
            if path_key:
                paths[path_key] = pts
        q_cur[arm] = np.asarray(waypoints[-1], dtype=np.float64).copy()
        sim_rows[arm]["joints_deg"] = np.degrees(q_cur[arm]).tolist()
        phases.append({
            "id": phase_id,
            "label": label,
            "arm": arm,
            "kind": "arm",
            "waypoints_raw_rad": [np.asarray(q, dtype=float).tolist() for q in waypoints],
            "speed_percent": speed_percent,
            "gripper_tolerance_m": float(gripper_tolerance_m),
            "other_gripper_tolerance_m": float(other_gripper_tolerance_m),
            "duration_s": round(float(traj.duration_s), 2),
        })

    def _record_gripper_open(phase_id, label, arm, target_w, ball_mode, ball_fixed):
        nonlocal t
        other = "piper" if arm == "nero" else "nero"
        th = force_by_arm.get(arm, {})
        rel_max = float(th.get("release_max_n", release_max_n))
        t, dur = _append_gripper_timeline(
            timeline, t, phase_id, label, arm, q_cur, kins,
            w_cur[arm], target_w, w_cur[other], gripper_speed, ball_mode, ball_fixed,
        )
        w_cur[arm] = float(target_w)
        sim_rows[arm]["gripper"]["model_width_m"] = w_cur[arm]
        phases.append({
            "id": phase_id,
            "label": label,
            "arm": arm,
            "kind": "gripper_open",
            "target_width_mm": round(target_w * 1000.0, 1),
            "force_n": round(cmd_force_n, 2),
            "release_max_n": round(rel_max, 3),
            "speed_mm_s": round(gripper_speed, 1),
            "duration_s": round(float(dur), 2),
        })

    def _record_gripper_close_force(phase_id, label, arm, preview_w, ball_mode, ball_fixed):
        nonlocal t
        other = "piper" if arm == "nero" else "nero"
        th = force_by_arm.get(arm, {})
        g_min = float(th.get("grasp_min_n", grasp_min_n))
        min_obj_w = float(th.get("min_object_width_mm", min_object_width_mm))
        t, dur = _append_gripper_timeline(
            timeline, t, phase_id, label, arm, q_cur, kins,
            w_cur[arm], preview_w, w_cur[other], gripper_speed, ball_mode, ball_fixed,
        )
        w_cur[arm] = float(preview_w)
        sim_rows[arm]["gripper"]["model_width_m"] = w_cur[arm]
        phases.append({
            "id": phase_id,
            "label": label,
            "arm": arm,
            "kind": "gripper_close_force",
            "force_limit_n": round(cmd_force_n, 2),
            "grasp_min_n": round(g_min, 3),
            "dwell_s": round(grasp_dwell_s, 2),
            "min_object_width_mm": round(min_obj_w, 1),
            "speed_mm_s": round(min(gripper_speed, 60.0), 1),
            "preview_width_mm": round(preview_w * 1000.0, 1),
            "duration_s": round(float(dur + grasp_dwell_s), 2),
        })

    # Verify start state is collision-free.
    sc0 = _make_scene("nero")
    if not sc0.valid(q_cur["nero"]):
        raise PlanningError("当前起点姿态未通过碰撞检查：" + sc0.last_reason)

    # If PiPER is currently parked right at/near the handover point, move PiPER back to zero first so NERO can enter!
    piper_tcp_start = kins["piper"].tcp(q_cur["piper"], w_cur["piper"])[:3, 3]
    if float(np.linalg.norm(piper_tcp_start - handover_xyz)) < 0.16 and np.max(np.abs(np.degrees(q_cur["piper"] - q_home["piper"]))) > 2.0:
        sc_p0 = _make_scene("piper")
        p0_path, p0_method = _plan_free_segment(
            sc_p0, q_cur["piper"], q_home["piper"], *bounds["piper"], allow_detour=True, label="PiPER 预避让"
        )
        _record_arm("piper_clear_handover", f"⓪ PiPER 先回零避让交接区 ({p0_method})", "piper", p0_path, "fixed", pick_xyz_list)

    # 1. NERO opens gripper.
    _record_gripper_open("nero_open_pick", "① NERO 张爪准备抓取", "nero", open_w_m, "fixed", pick_xyz_list)

    # 2. NERO moves to pre-grasp hover pose.
    pre_grasp_pose = grasp_pose.copy()
    pre_grasp_pose[2, 3] += pre_grasp_h
    lift_pose = grasp_pose.copy()
    lift_pose[2, 3] += lift_h

    q_n_pre, _ = kins["nero"].solve(pre_grasp_pose, q_cur["nero"], *bounds["nero"], position_only=False)
    sc_n_open = _make_scene("nero")
    if not sc_n_open.valid(q_n_pre):
        raise PlanningError("NERO 上方预抓位碰撞：" + sc_n_open.last_reason)
    n_app_path, n_app_method = _plan_free_segment(
        sc_n_open, q_cur["nero"], q_n_pre, *bounds["nero"], allow_detour=True, label="NERO 预抓段"
    )
    _record_arm("nero_pregrasp", f"② NERO 移至预抓位 ({n_app_method})", "nero", n_app_path, "fixed", pick_xyz_list)

    # 3. NERO descends vertically to grasp pose.
    sc_n_desc = _make_scene("nero")
    n_desc_path = _solve_cartesian_segment(
        kins["nero"], sc_n_desc, q_cur["nero"], pre_grasp_pose, grasp_pose, *bounds["nero"],
        step_m=0.015, label="NERO 下探抓取段",
    )
    _record_arm("nero_descend", "③ NERO 竖直下降至抓取位", "nero", n_desc_path, "fixed", pick_xyz_list)

    # 4. NERO closes gripper (force-controlled on real hardware; previewed to object_w_m).
    _record_gripper_close_force("nero_close_pick", f"④ NERO 力控夹紧 (~{object_w_m*1000:.0f}mm)", "nero", object_w_m, "nero", pick_xyz_list)

    # 5. NERO lifts object vertically.
    sc_n_lift = _make_scene("nero")
    n_lift_path = _solve_cartesian_segment(
        kins["nero"], sc_n_lift, q_cur["nero"], grasp_pose, lift_pose, *bounds["nero"],
        step_m=0.015, label="NERO 抬升段",
    )
    _record_arm("nero_lift", "⑤ NERO 垂直抬升物体", "nero", n_lift_path, "nero", pick_xyz_list, gripper_tolerance_m=0.008)

    # 6. Solve dynamic handover pair: NERO horizontal facing PiPER, PiPER dynamically aligned 90 deg perpendicular!
    handover = _solve_handover_pair(
        shared_scene, cal, sim_rows, handover_xyz, kins["nero"], kins["piper"],
        q_cur["nero"], q_cur["piper"], *bounds["nero"], *bounds["piper"],
        object_w_m=object_w_m, open_w_m=open_w_m, backoff_m=backoff_m,
        overlap_m=overlap_m, piper_offset_m=piper_offset_m,
        taught_handover=request.get("taught_handover"),
    )

    sc_n_hand = _make_scene("nero")
    if not sc_n_hand.valid(handover["q_nero"]):
        raise PlanningError("NERO 交接位碰撞：" + sc_n_hand.last_reason)
    n_hand_path, n_hand_method = _plan_free_segment(
        sc_n_hand, q_cur["nero"], handover["q_nero"], *bounds["nero"], allow_detour=True, label="NERO 送至交接位"
    )
    _record_arm("nero_to_handover", f"⑥ NERO 水平送至交接位 ({n_hand_method})", "nero", n_hand_path, "nero", pick_xyz_list, gripper_tolerance_m=0.008)

    multiview_summary = {"enabled": False}

    def _append_scan_timeline(phase_id, scan_label, scan_arm, scan_data):
        nonlocal t
        other_arm = "piper" if scan_arm == "nero" else "nero"
        other_tcp = kins[other_arm].tcp(q_cur[other_arm], w_cur[other_arm])[:3, 3].tolist()
        for v in scan_data["views"]:
            q_v = np.asarray(v["q_raw_rad"], dtype=np.float64)
            q_cur[scan_arm] = q_v
            t += max(0.05, float(v["move_duration_s"]))
            mov_tcp = np.asarray(v["world_from_tcp"], dtype=np.float64)[:3, 3].tolist()
            sample = {
                "time_s": round(float(t), 4),
                "phase": phase_id,
                "phase_label": f"{scan_label} · #{v['shot_index']+1}/{scan_data['count']}",
                "active_arm": scan_arm,
                scan_arm: {"q": q_v.tolist(), "width_m": round(float(w_cur[scan_arm]), 5), "tcp": mov_tcp},
                other_arm: {"q": q_cur[other_arm].tolist(), "width_m": round(float(w_cur[other_arm]), 5), "tcp": other_tcp},
                "ball_xyz": mov_tcp,
            }
            timeline.append(sample)
            t += float(capture_settle_s) + 0.55
        if scan_data.get("return_waypoints"):
            q_ret = np.asarray(scan_data["return_waypoints"][-1], dtype=np.float64)
            q_cur[scan_arm] = q_ret
            t += float(scan_data["return_duration_s"])
            mov_tcp = kins[scan_arm].tcp(q_ret, w_cur[scan_arm])[:3, 3].tolist()
            timeline.append({
                "time_s": round(float(t), 4),
                "phase": phase_id,
                "phase_label": f"{scan_arm.upper()} 拍完归位交接点",
                "active_arm": scan_arm,
                scan_arm: {"q": q_ret.tolist(), "width_m": round(float(w_cur[scan_arm]), 5), "tcp": mov_tcp},
                other_arm: {"q": q_cur[other_arm].tolist(), "width_m": round(float(w_cur[other_arm]), 5), "tcp": other_tcp},
                "ball_xyz": mov_tcp,
            })
        sim_rows[scan_arm]["joints_deg"] = np.degrees(q_cur[scan_arm]).tolist()

    if enable_multiview:
        sc_n_scan = _make_scene("nero")
        n_scan = plan_arm_multiview_scan(
            "nero",
            kins["nero"],
            sc_n_scan,
            cal["transforms"]["world_from_d455"],
            handover_xyz,
            q_entry=q_cur["nero"],
            q_exit=handover["q_nero"],
            low=bounds["nero"][0],
            high=bounds["nero"][1],
            object_w_m=object_w_m,
            total_views=views_per_arm,
            speed_percent=speed_percent,
            settle_s=capture_settle_s,
        )
        nbc = n_scan["band_counts"]
        n_scan_label = f"⑥+ NERO 球面扫拍 {n_scan['count']} 张（赤道{nbc['equator']}/南{nbc['south']}/北{nbc['north']}）并归位交接"
        _append_scan_timeline("nero_multiview_scan", n_scan_label, "nero", n_scan)
        phases.append({
            "id": "nero_multiview_scan",
            "label": n_scan_label,
            "arm": "nero",
            "kind": "multiview_scan",
            "stage": "stage_1_nero",
            "speed_percent": speed_percent,
            "gripper_tolerance_m": 0.010,
            "other_gripper_tolerance_m": 0.004,
            "settle_s": capture_settle_s,
            "skip_frames": 2,
            "scan": n_scan,
            "duration_s": n_scan["total_duration_s"],
        })

    # 7. PiPER opens gripper all the way to its physical maximum (~103.5 mm) before approaching.
    piper_max_open_mm = max(open_w_m * 1000.0, 103.5) if open_w_m * 1000.0 >= 95.0 else open_w_m * 1000.0
    _record_gripper_open("piper_open_handover", f"⑦ PiPER 最大张爪准备接手 ({piper_max_open_mm:.1f}mm)", "piper", min(0.10, piper_max_open_mm / 1000.0), "nero", pick_xyz_list)
    phases[-1]["target_width_mm"] = round(float(piper_max_open_mm), 2)

    # 8. PiPER moves to pre-handover backoff pose with wrist rotated 90 deg perpendicular to NERO's actual wrist angle.
    sc_p_pre = _make_scene("piper")
    if not sc_p_pre.valid(handover["q_piper_pre"]):
        raise PlanningError("PiPER 预交接位碰撞：" + sc_p_pre.last_reason)
    p_pre_path, p_pre_method = _plan_free_segment(
        sc_p_pre, q_cur["piper"], handover["q_piper_pre"], *bounds["piper"], allow_detour=True, label="PiPER 对齐预交接位"
    )
    _record_arm(
        "piper_pre_handover",
        f"⑧ PiPER 对齐垂直 90° 预交接位 ({p_pre_method})",
        "piper",
        p_pre_path,
        "nero",
        pick_xyz_list,
        other_gripper_tolerance_m=0.008,
    )

    # 9. PiPER slides straight forward into handover pose to enclose the object.
    sc_p_in = _make_scene("piper")
    p_in_path = _solve_cartesian_segment(
        kins["piper"], sc_p_in, q_cur["piper"], handover["T_piper_pre"], handover["T_piper"], *bounds["piper"],
        step_m=0.015, label="PiPER 直线前伸交接段",
    )
    _record_arm(
        "piper_slide_in",
        "⑨ PiPER 直线前伸包住物体",
        "piper",
        p_in_path,
        "nero",
        pick_xyz_list,
        path_key="handover_approach",
        other_gripper_tolerance_m=0.008,
    )

    # 10. PiPER closes gripper (force-controlled confirmation).
    _record_gripper_close_force("piper_close_handover", f"⑩ PiPER 力控夹紧确认 (~{object_w_m*1000:.0f}mm)", "piper", object_w_m, "piper", pick_xyz_list)

    if enable_multiview:
        phases.append({
            "id": "record_handover_pose",
            "label": "⑩+ 记录双臂同时夹持瞬间相对位姿",
            "arm": "piper",
            "kind": "record_handover_pose",
            "duration_s": 0.15,
        })
        t += 0.15

    # 11. NERO opens gripper to release object.
    _record_gripper_open("nero_release", "⑪ NERO 松爪释放物体", "nero", open_w_m, "piper", pick_xyz_list)

    # 12. NERO backs straight out along -TCP_Z to clear the held object before swinging home.
    sc_n_back = _make_scene("nero")
    try:
        n_back_path = _solve_cartesian_segment(
            kins["nero"], sc_n_back, q_cur["nero"], handover["T_nero"], handover["T_nero_retreat"], *bounds["nero"],
            step_m=0.015, label="NERO 直线后退脱离段",
        )
    except PlanningError:
        n_back_path, _ = _plan_free_segment(
            sc_n_back, q_cur["nero"], handover["q_nero_retreat"], *bounds["nero"], allow_detour=True, label="NERO 后退脱离段"
        )
    _record_arm(
        "nero_backoff",
        f"⑫ NERO 沿 -TCP_Z 后退 {int(round(backoff_m*1000))}mm 脱离",
        "nero",
        n_back_path,
        "piper",
        pick_xyz_list,
        other_gripper_tolerance_m=0.008,
    )

    # 13. NERO returns to saved workbench zero.
    sc_n_home = _make_scene("nero")
    if not sc_n_home.valid(q_home["nero"]):
        raise PlanningError("NERO 回0 目标位碰撞：" + sc_n_home.last_reason)
    n_home_path, n_home_method = _plan_free_segment(
        sc_n_home, q_cur["nero"], q_home["nero"], *bounds["nero"], allow_detour=True, label="NERO 回0段"
    )
    _record_arm(
        "nero_return_home",
        f"⑬ NERO 回 0 位 ({n_home_method})",
        "nero",
        n_home_path,
        "piper",
        pick_xyz_list,
        other_gripper_tolerance_m=0.008,
    )

    if enable_multiview:
        sc_p_scan = _make_scene("piper")
        p_scan = plan_arm_multiview_scan(
            "piper",
            kins["piper"],
            sc_p_scan,
            cal["transforms"]["world_from_d455"],
            handover_xyz,
            q_entry=q_cur["piper"],
            q_exit=None,
            low=bounds["piper"][0],
            high=bounds["piper"][1],
            object_w_m=object_w_m,
            total_views=views_per_arm,
            speed_percent=speed_percent,
            settle_s=capture_settle_s,
        )
        pbc = p_scan["band_counts"]
        p_scan_label = f"⑬+ PiPER 球面扫拍 {p_scan['count']} 张（赤道{pbc['equator']}/南{pbc['south']}/北{pbc['north']}）"
        _append_scan_timeline("piper_multiview_scan", p_scan_label, "piper", p_scan)
        phases.append({
            "id": "piper_multiview_scan",
            "label": p_scan_label,
            "arm": "piper",
            "kind": "multiview_scan",
            "stage": "stage_2_piper",
            "speed_percent": speed_percent,
            "gripper_tolerance_m": 0.010,
            "other_gripper_tolerance_m": 0.004,
            "settle_s": capture_settle_s,
            "skip_frames": 2,
            "scan": p_scan,
            "duration_s": p_scan["total_duration_s"],
        })
        # Precompute virtual camera poses around the handover center in World frame for Viser frustum coverage preview.
        T_ho_n = handover["T_nero"]
        T_ho_p = handover["T_piper"]
        multiview_summary = {
            "enabled": True,
            "total_views": int(n_scan["count"] + p_scan["count"]),
            "stage_1_nero": {
                "count": int(n_scan["count"]),
                "band_counts": nbc,
                "duration_s": n_scan["total_duration_s"],
                "preview_cam_world": [(T_ho_n @ matrix(v["tcp_from_cam_opencv"])).tolist() for v in n_scan["views"]],
            },
            "stage_2_piper": {
                "count": int(p_scan["count"]),
                "band_counts": pbc,
                "duration_s": p_scan["total_duration_s"],
                "preview_cam_world": [(T_ho_p @ matrix(v["tcp_from_cam_opencv"])).tolist() for v in p_scan["views"]],
            },
        }

    # 14. PiPER moves to pre-place pose above final placement point.
    if request.get("place_pose") is not None:
        place_pose = matrix(request["place_pose"])
    else:
        place_pose = top_down_grasp_pose(place_xyz, yaw_deg=place_yaw_deg)
    pre_place_pose = place_pose.copy()
    pre_place_pose[2, 3] += pre_place_h
    post_place_pose = place_pose.copy()
    post_place_pose[2, 3] += post_place_h

    place_seed = (
        bounded_joint_start("piper", np.radians(request["place_joints_deg"]), *bounds["piper"])
        if request.get("place_joints_deg") else q_cur["piper"]
    )
    try:
        q_p_pre_place, _ = kins["piper"].solve(pre_place_pose, place_seed, *bounds["piper"], position_only=False)
    except PlanningError:
        q_p_pre_place, _ = kins["piper"].solve(pre_place_pose, place_seed, *bounds["piper"], position_only=True)
    sc_p_place = _make_scene("piper")
    if not sc_p_place.valid(q_p_pre_place):
        raise PlanningError("PiPER 上方预放位碰撞：" + sc_p_place.last_reason)
    p_pre_place_path, p_pre_place_method = _plan_free_segment(
        sc_p_place, q_cur["piper"], q_p_pre_place, *bounds["piper"], allow_detour=True, label="PiPER 移至预放位"
    )
    _record_arm(
        "piper_pre_place",
        f"⑭ PiPER 移至上方预放位 ({p_pre_place_method})",
        "piper",
        p_pre_place_path,
        "piper",
        place_xyz_list,
        gripper_tolerance_m=0.008,
    )

    # 15. PiPER descends vertically to placement release height.
    sc_p_desc = _make_scene("piper")
    p_desc_path = _solve_cartesian_segment(
        kins["piper"], sc_p_desc, q_cur["piper"], pre_place_pose, place_pose, *bounds["piper"],
        step_m=0.015, label="PiPER 竖直下降放置段",
    )
    _record_arm(
        "piper_descend_place",
        "⑮ PiPER 竖直下降至放置位",
        "piper",
        p_desc_path,
        "piper",
        place_xyz_list,
        path_key="place_descend",
        gripper_tolerance_m=0.008,
    )

    # 16. PiPER opens gripper to release object onto the table.
    _record_gripper_open("piper_release", "⑯ PiPER 松爪放下物体", "piper", open_w_m, "fixed", place_xyz_list)

    # 17. PiPER lifts vertically clear of the placed object.
    sc_p_lift = _make_scene("piper")
    try:
        p_lift_path = _solve_cartesian_segment(
            kins["piper"], sc_p_lift, q_cur["piper"], place_pose, post_place_pose, *bounds["piper"],
            step_m=0.015, label="PiPER 放后抬升段",
        )
    except PlanningError:
        q_lift_goal, _ = kins["piper"].solve(post_place_pose, q_cur["piper"], *bounds["piper"], position_only=True)
        p_lift_path, _ = _plan_free_segment(
            sc_p_lift, q_cur["piper"], q_lift_goal, *bounds["piper"], allow_detour=True, label="PiPER 放后抬升段"
        )
    _record_arm("piper_post_place_lift", "⑰ PiPER 放后竖直抬升", "piper", p_lift_path, "fixed", place_xyz_list)

    # 18. PiPER returns to saved workbench zero.
    sc_p_home = _make_scene("piper")
    if not sc_p_home.valid(q_home["piper"]):
        raise PlanningError("PiPER 回0 目标位碰撞：" + sc_p_home.last_reason)
    p_home_path, p_home_method = _plan_free_segment(
        sc_p_home, q_cur["piper"], q_home["piper"], *bounds["piper"], allow_detour=True, label="PiPER 回0段"
    )
    _record_arm("piper_return_home", f"⑱ PiPER 回 0 位 ({p_home_method})", "piper", p_home_path, "fixed", place_xyz_list)

    first_arm = phases[0]["arm"] if phases else "nero"
    return {
        "ok": True,
        "mode": "dual_handover",
        "arm": first_arm,
        "execution_mode": EXECUTION_MODE,
        "arm_bounds": {
            a: {"lower_raw_rad": bounds[a][0].tolist(), "upper_raw_rad": bounds[a][1].tolist()}
            for a in ARMS
        },
        "lower_raw_rad": bounds[first_arm][0].tolist(),
        "upper_raw_rad": bounds[first_arm][1].tolist(),
        "grasp_pose": grasp_pose.tolist(),
        "handover_xyz_m": handover_xyz.tolist(),
        "handover_nero_tcp": handover["T_nero"].tolist(),
        "handover_piper_tcp": handover["T_piper"].tolist(),
        "handover_clearance_mm": round(handover["clearance_mm"], 1),
        "handover_finger_angle_deg": round(handover["finger_angle_deg"], 2),
        "place_pose": place_pose.tolist(),
        "object_width_mm": round(object_w_m * 1000.0, 1),
        "multiview_summary": multiview_summary,
        "total_duration_s": round(float(t), 2),
        "planning_s": round(time.monotonic() - began, 2),
        "checks": int(shared_scene.checks),
        "phases": phases,
        "paths": paths,
        "timeline": timeline,
    }


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        result = plan_handover_sequence(json.loads(request_path.read_text()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result = {"ok": False, "error": str(exc)}
    result_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
