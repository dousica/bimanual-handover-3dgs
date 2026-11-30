"""User-confirmed real-hardware 5-phase pick executor (arm motion + force-controlled gripper).

All 5 phases execute inside ONE isolated worker subprocess under a single records/motion.lock:
  - PlanningScene is built once (in parallel with Phase 1 gripper open) and reused across all arm phases.
  - Consecutive arm phases (e.g. ② move_to_pregrasp -> ③ descend_to_grasp) stream back-to-back inside
    a single SDKSession with 0 ms inter-segment wait and continuous 150 ms FCL monitoring.
  - Gripper phases run through the whitelisted 0x159 GripperSDKSession in the same worker with zero
    subprocess respawn overhead before Phase ⑤ lift_object.
"""
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

from vrser.calibration.gripper_calibration import (
    GripperSDKSession,
    WIDTH_CAL_PATH,
    load_width_calibration,
    run_locked_gripper_action,
)
from vrser.hardware.motion_driver import (
    AsyncStatusWriter,
    MotionExecutor,
    SDKSession,
    START_SETTLE,
    StaleFeedback,
    WorkerCancel,
    check_snapshot,
    open_motion_feedback,
)
from vrser.planning.motion_planning import ArmKinematics, EXECUTION_MODE, PlanningError, PlanningScene
from vrser.planning.multiview_planner import (
    build_transforms_json,
    compute_handover_relative_transform,
    compute_measured_frame_poses,
)

from vrser.paths import PROJECT_ROOT as ROOT, config_file
CONTINUE_SETTLE = 0.08


def _phase_bounds(plan, arm):
    bounds = plan.get("arm_bounds", {}).get(arm)
    if bounds:
        return bounds["lower_raw_rad"], bounds["upper_raw_rad"]
    return plan["lower_raw_rad"], plan["upper_raw_rad"]


def _done_message(plan, capture_dir=None, captured_total=0):
    if capture_dir is not None:
        return (
            f"🟢 **双臂 96 视角拍摄交接全流程已完成（双臂已回 0）！**\n\n"
            f"- 已落盘照片：`{captured_total}` 张（含 PNG 原图 + 16-bit 深度 + `frames.jsonl` + `transforms.json` + 换手位姿 + 融合 `combined_transforms.json`）\n"
            f"- 数据目录：`{capture_dir}`"
        )
    if plan.get("mode") == "dual_handover":
        return "🟢 **双臂交接搬运全流程已执行完成（双臂已回 0）！**"
    return "🟢 **5 阶段完整抓取已执行完成（已夹稳并抬升）！**"


def _lock_d455_optimal(base_url, timeout=10.0):
    url = str(base_url).rstrip("/") + "/api/d455/settings"
    req = urllib.request.Request(
        url,
        data=json.dumps({"mode": "lock_optimal"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _capture_fresh_d455(base_url, *, after_ts=0.0, skip_frames=2, timeout=6.0):
    url = (
        f"{str(base_url).rstrip('/')}/api/d455/capture"
        f"?after_ts={float(after_ts):.6f}&skip_frames={int(skip_frames)}&timeout_s={max(2.0, float(timeout)-0.5):.1f}"
    )
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read()
    meta_len, rgb_len = struct.unpack("!II", raw[:8])
    meta = json.loads(raw[8:8 + meta_len].decode("utf-8"))
    rgb_png = raw[8 + meta_len:8 + meta_len + rgb_len]
    depth_png = raw[8 + meta_len + rgb_len:]
    return meta, rgb_png, depth_png


def _finalize_capture_exports(capture_dir, capture_state, status_str):
    if capture_dir is None:
        return
    capture_dir.mkdir(parents=True, exist_ok=True)
    intrinsics = capture_state.get("intrinsics")
    stage_records = capture_state.get("stages", {})
    stage_summaries = {}
    for stage_name, recs in stage_records.items():
        if not recs:
            continue
        stage_dir = capture_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)
        if intrinsics:
            tf_data = build_transforms_json(intrinsics, recs)
            (stage_dir / "transforms.json").write_text(json.dumps(tf_data, ensure_ascii=False, indent=2))
        sharps = [r["sharpness_laplacian"] for r in recs if r.get("sharpness_laplacian") is not None]
        jitters = [r["joint_jitter_deg"] for r in recs if r.get("joint_jitter_deg") is not None]
        bands = {}
        for r in recs:
            b = r.get("band") or "unknown"
            bands[b] = bands.get(b, 0) + 1
        stage_summaries[stage_name] = {
            "count": len(recs),
            "band_counts": bands,
            "mean_sharpness": round(float(np.mean(sharps)), 2) if sharps else None,
            "max_joint_jitter_deg": round(float(max(jitters)), 4) if jitters else None,
            "transforms_path": f"{stage_name}/transforms.json",
            "frames_jsonl_path": f"{stage_name}/frames.jsonl",
        }

    # Build combined 96-frame transforms.json in unified Stage-1 NERO object frame if handover transform was recorded.
    handover_tf = capture_state.get("handover_transform")
    combined_written = False
    if intrinsics and handover_tf and stage_records.get("stage_1_nero") and stage_records.get("stage_2_piper"):
        T_n_from_p = np.asarray(handover_tf["tcp_nero_from_tcp_piper"], dtype=np.float64)
        combined_recs = []
        for r in stage_records["stage_1_nero"]:
            c = dict(r)
            c["rel_image_path"] = f"stage_1_nero/{r['rel_image_path']}"
            if r.get("rel_depth_path"):
                c["rel_depth_path"] = f"stage_1_nero/{r['rel_depth_path']}"
            combined_recs.append(c)
        for r in stage_records["stage_2_piper"]:
            c = dict(r)
            c["rel_image_path"] = f"stage_2_piper/{r['rel_image_path']}"
            if r.get("rel_depth_path"):
                c["rel_depth_path"] = f"stage_2_piper/{r['rel_depth_path']}"
            T_p_cam_gl = np.asarray(r["tcp_from_cam_opengl"], dtype=np.float64)
            c["tcp_from_cam_opengl"] = (T_n_from_p @ T_p_cam_gl).tolist()
            combined_recs.append(c)
        comb_tf = build_transforms_json(intrinsics, combined_recs)
        comb_tf["unified_frame"] = "stage_1_nero_tcp"
        comb_tf["handover_transform_file"] = "handover_transform.json"
        (capture_dir / "combined_transforms.json").write_text(json.dumps(comb_tf, ensure_ascii=False, indent=2))
        combined_written = True

    session_doc = {
        "schema": "vrser.multiview_capture.v1",
        "capture_id": capture_dir.name,
        "plan_id": capture_state.get("plan_id"),
        "status": status_str,
        "started_at": capture_state.get("started_at"),
        "ended_at": time.time(),
        "total_captured": sum(len(v) for v in stage_records.values()),
        "camera_settings_locked": capture_state.get("camera_settings"),
        "intrinsics": intrinsics,
        "handover_transform_saved": handover_tf is not None,
        "combined_transforms_saved": combined_written,
        "stages": stage_summaries,
        "files": {
            "calibration_snapshot": "calibration_snapshot.json",
            "plan_metadata": "plan_metadata.json",
            "camera_settings": "camera_settings.json",
            "handover_transform": "handover_transform.json" if handover_tf is not None else None,
            "combined_transforms": "combined_transforms.json" if combined_written else None,
        },
    }
    (capture_dir / "session.json").write_text(json.dumps(session_doc, ensure_ascii=False, indent=2))


def _wait_fresh_feedback(feedback, cancel, *, min_gripper_ts=0.0, arm=None, timeout=1.5):
    """Poll receive-only CAN feedback until valid (and optionally newer than min_gripper_ts)."""
    deadline = time.monotonic() + float(timeout)
    last_exc = None
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise PlanningError("用户已停止抓取执行")
        rows = feedback.motion_snapshot()
        try:
            check_snapshot(rows)
            if arm is None or rows[arm]["gripper"].get("timestamp", 0.0) >= min_gripper_ts:
                return rows
        except StaleFeedback as exc:
            last_exc = exc
        cancel.wait(0.015)
    rows = feedback.motion_snapshot()
    try:
        check_snapshot(rows)
    except StaleFeedback:
        if last_exc is not None:
            raise last_exc
        raise
    return rows


def _run_gripper_in_locked_worker(arm, config, action, session_factory=GripperSDKSession):
    session = session_factory(arm, config)
    try:
        return action(session)
    finally:
        session.close()


def _execute_pick_in_worker(
    plan_dir,
    request,
    plan,
    feedback,
    config,
    notify,
    cancel,
    *,
    session_factory=SDKSession,
    gripper_session_factory=GripperSDKSession,
):
    """Execute the full 5-phase pick inside a single locked process with shared PlanningScene."""
    arm = request["arm"]
    plan_dir = Path(plan_dir)
    plan_dir.mkdir(parents=True, exist_ok=True)
    log = {
        "plan_id": request["id"],
        "arm": arm,
        "started_at": time.time(),
        "status": "running",
        "electronic_stop_issued": False,
        "phases": [],
    }

    # Build PlanningScene once on a background thread in parallel with CAN warmup and Phase 1 open_gripper.
    scene_box = {"scene": None, "error": None}

    def _preload_scene():
        try:
            scene_box["scene"] = PlanningScene(request["calibration"], request["rows"], arm)
        except Exception as exc:
            scene_box["error"] = exc

    scene_thread = threading.Thread(target=_preload_scene, daemon=True, name="pick-scene-preload")
    scene_thread.start()

    def _get_scene():
        scene_thread.join()
        if scene_box["error"] is not None:
            raise scene_box["error"]
        return scene_box["scene"]

    motion_executor = MotionExecutor(feedback, config, notify, session_factory=session_factory)
    motion_executor.cancel = cancel

    has_multiview = any(p.get("kind") == "multiview_scan" for p in plan.get("phases", []))
    capture_dir = None
    capture_state = {
        "plan_id": request["id"],
        "started_at": time.time(),
        "intrinsics": None,
        "camera_settings": None,
        "handover_transform": None,
        "stages": {},
    }
    kins_cache = {}
    if has_multiview:
        cap_id = f"cap-{time.strftime('%Y%m%dT%H%M%S')}-{str(request['id'])[-6:]}"
        capture_dir = ROOT / "records/captures" / cap_id
        capture_dir.mkdir(parents=True, exist_ok=True)
        (capture_dir / "calibration_snapshot.json").write_text(
            json.dumps(request["calibration"], ensure_ascii=False, indent=2)
        )
        plan_meta = {
            k: plan.get(k)
            for k in (
                "mode", "grasp_pose", "handover_xyz_m", "handover_nero_tcp", "handover_piper_tcp",
                "handover_clearance_mm", "handover_finger_angle_deg", "place_pose", "object_width_mm",
            )
            if k in plan
        }
        plan_meta["request_params"] = {
            k: request.get(k)
            for k in (
                "handover_xyz_m", "place_xyz_m", "handover_backoff_mm", "handover_overlap_mm",
                "piper_handover_offset_mm", "views_per_arm", "capture_settle_s", "speed_percent",
            )
            if k in request
        }
        (capture_dir / "plan_metadata.json").write_text(json.dumps(plan_meta, ensure_ascii=False, indent=2))
        log["capture_dir"] = str(capture_dir)

    def _get_kin(a):
        if a not in kins_cache:
            kins_cache[a] = ArmKinematics(a, request["calibration"])
        return kins_cache[a]

    try:
        width_cal = load_width_calibration(config_file(ROOT, WIDTH_CAL_PATH.name))

        (ROOT / "records").mkdir(parents=True, exist_ok=True)
        with (ROOT / "records/motion.lock").open("a") as lockfile:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _wait_fresh_feedback(feedback, cancel, timeout=2.0)

            phases = plan["phases"]
            arms_moved = set()
            i = 0
            while i < len(phases):
                if cancel.is_set():
                    raise PlanningError("用户已停止抓取执行")
                phase = phases[i]
                idx = i + 1
                pid = phase["id"]
                label = phase["label"]
                kind = phase["kind"]
                phase_arm = phase.get("arm", arm)
                width_points = width_cal[phase_arm].get("points_mm")

                if kind == "gripper_open":
                    trace = {"index": idx, "id": pid, "arm": phase_arm, "label": label, "kind": kind, "started_at": time.time()}
                    log["phases"].append(trace)
                    notify(f"{label} → {phase['target_width_mm']:.0f} mm…", "running")
                    live = feedback.motion_snapshot()[phase_arm]["gripper"]
                    start_w = live["raw_width_mm"] if live.get("ok") else None
                    res = _run_gripper_in_locked_worker(
                        phase_arm,
                        config,
                        lambda s: s.open_and_verify(
                            phase["target_width_mm"],
                            force_n=phase.get("force_n", 0.8),
                            speed_mm_s=phase.get("speed_mm_s", 50.0),
                            release_max_n=phase.get("release_max_n", 0.15),
                            width_points_mm=width_points,
                            start_width_mm=start_w,
                            cancel=cancel,
                        ),
                        session_factory=gripper_session_factory,
                    )
                    ended = time.time()
                    trace.update(status="succeeded", result=res, ended_at=ended)
                    _wait_fresh_feedback(feedback, cancel, min_gripper_ts=ended, arm=phase_arm, timeout=0.35)
                    i += 1

                elif kind == "gripper_close_force":
                    trace = {"index": idx, "id": pid, "arm": phase_arm, "label": label, "kind": kind, "started_at": time.time()}
                    log["phases"].append(trace)
                    notify(
                        f"{label}（目标 ≥ {phase['grasp_min_n']:.2f} N 保持 {phase['dwell_s']:.1f} s）…",
                        "running",
                    )
                    live = feedback.motion_snapshot()[phase_arm]["gripper"]
                    start_w = live["raw_width_mm"] if live.get("ok") else None
                    res = _run_gripper_in_locked_worker(
                        phase_arm,
                        config,
                        lambda s: s.close_until_force(
                            force_limit_n=phase.get("force_limit_n", 0.9),
                            grasp_min_n=phase.get("grasp_min_n", 0.50),
                            dwell_s=phase.get("dwell_s", 0.5),
                            speed_mm_s=phase.get("speed_mm_s", 50.0),
                            min_object_width_mm=phase.get("min_object_width_mm", 3.0),
                            width_points_mm=width_points,
                            start_width_mm=start_w,
                            cancel=cancel,
                            on_progress=lambda msg: notify(msg, "running"),
                        ),
                        session_factory=gripper_session_factory,
                    )
                    ended = time.time()
                    trace.update(status="succeeded", result=res, ended_at=ended)
                    notify(
                        f"✅ {phase_arm.upper()} 已稳态夹紧 · 内距 `{res['actual_width_mm']:.1f} mm` · 夹持力 `{res['abs_force_n']:.2f} N`（保持 `{res['held_s']:.1f} s`）",
                        "running",
                    )
                    _wait_fresh_feedback(feedback, cancel, min_gripper_ts=ended, arm=phase_arm, timeout=0.15)
                    i += 1

                elif kind == "arm":
                    # Group contiguous arm phases belonging to the SAME arm into one continuous SDKSession stream.
                    active_group = []
                    group_traces = []
                    j = i
                    while j < len(phases) and phases[j]["kind"] == "arm" and phases[j].get("arm", arm) == phase_arm:
                        p = phases[j]
                        trace = {
                            "index": j + 1,
                            "id": p["id"],
                            "arm": phase_arm,
                            "label": p["label"],
                            "kind": "arm",
                            "started_at": time.time(),
                        }
                        log["phases"].append(trace)
                        waypoints = p["waypoints_raw_rad"]
                        if len(waypoints) < 2 or p.get("duration_s", 0.0) <= 1e-4:
                            trace.update(status="skipped", reason="已在目标位置", ended_at=time.time())
                        else:
                            active_group.append(p)
                            group_traces.append(trace)
                        j += 1
                    i = j
                    if not active_group:
                        continue

                    combined_label = " → ".join(p["label"] for p in active_group)
                    notify(f"{combined_label} · 复核姿态并连续执行…", "running")
                    scene = _get_scene()
                    fresh_rows = _wait_fresh_feedback(feedback, cancel, timeout=0.5)
                    if not fresh_rows[phase_arm].get("control_status", {}).get("ready"):
                        raise PlanningError(f"{phase_arm.upper()} 控制未就绪，请先点击顶部「连接并使能」")

                    grip_tol = max(float(p.get("gripper_tolerance_m", 0.002)) for p in active_group)
                    other_grip_tol = max(float(p.get("other_gripper_tolerance_m", 0.002)) for p in active_group)
                    low_rad, high_rad = _phase_bounds(plan, phase_arm)
                    group_req = {
                        "id": f"{request['id']}-{active_group[0]['id']}",
                        "arm": phase_arm,
                        "rows": fresh_rows,
                        "calibration": request["calibration"],
                        "gripper_tolerance_m": grip_tol,
                        "other_gripper_tolerance_m": other_grip_tol,
                    }
                    group_plan = {
                        "execution_mode": EXECUTION_MODE,
                        "lower_raw_rad": low_rad,
                        "upper_raw_rad": high_rad,
                        "segments": [
                            {
                                "label": p["label"],
                                "waypoints_raw_rad": p["waypoints_raw_rad"],
                                "speed_percent": int(p["speed_percent"]),
                            }
                            for p in active_group
                        ],
                    }
                    stage_log = {
                        "arm": phase_arm,
                        "samples": [],
                        "setpoints_sent": 0,
                        "electronic_stop_issued": False,
                    }
                    settle_s = START_SETTLE if phase_arm not in arms_moved else CONTINUE_SETTLE
                    scene.arm = phase_arm
                    try:
                        motion_executor._run_stage(group_req, group_plan, stage_log, scene=scene, settle_s=settle_s)
                    except Exception as exc:
                        if stage_log.get("electronic_stop_issued"):
                            exc.electronic_stop_issued = True
                        raise
                    arms_moved.add(phase_arm)
                    ended = time.time()
                    for trace in group_traces:
                        trace.update(
                            status="succeeded",
                            setpoints_sent=stage_log["setpoints_sent"],
                            chained=len(group_traces) > 1,
                            ended_at=ended,
                        )

                elif kind == "record_handover_pose":
                    trace = {"index": idx, "id": pid, "arm": phase_arm, "label": label, "kind": kind, "started_at": time.time()}
                    log["phases"].append(trace)
                    notify(f"{label}…", "running")
                    cancel.wait(0.15)
                    live_rows = _wait_fresh_feedback(feedback, cancel, timeout=0.6)
                    ho_tf = compute_handover_relative_transform(_get_kin("nero"), _get_kin("piper"), live_rows)
                    if "handover_nero_tcp" in plan and "handover_piper_tcp" in plan:
                        T_pn = np.asarray(plan["handover_nero_tcp"], dtype=np.float64)
                        T_pp = np.asarray(plan["handover_piper_tcp"], dtype=np.float64)
                        ho_tf["planned_world_from_tcp_nero"] = plan["handover_nero_tcp"]
                        ho_tf["planned_world_from_tcp_piper"] = plan["handover_piper_tcp"]
                        ho_tf["planned_tcp_nero_from_tcp_piper"] = (np.linalg.inv(T_pn) @ T_pp).tolist()
                    capture_state["handover_transform"] = ho_tf
                    if capture_dir is not None:
                        (capture_dir / "handover_transform.json").write_text(
                            json.dumps(ho_tf, ensure_ascii=False, indent=2)
                        )
                    trace.update(status="succeeded", ended_at=time.time())
                    i += 1

                elif kind == "multiview_scan":
                    trace = {"index": idx, "id": pid, "arm": phase_arm, "label": label, "kind": kind, "started_at": time.time()}
                    log["phases"].append(trace)
                    stage_name = phase.get("stage") or f"stage_{phase_arm}"
                    scan = phase["scan"]
                    views = scan["views"]
                    cap_settle = float(phase.get("settle_s", 0.35))
                    skip_frames = int(phase.get("skip_frames", 2))
                    cam_url = config.get("data_url", "http://127.0.0.1:8766")

                    # Lock manual 50Hz exposure + white balance ONCE right when Stage 1 object is centered under D455.
                    if capture_state["camera_settings"] is None:
                        notify("📷 正在锁定 D455 手动曝光/增益/白平衡（50Hz 抗频闪）…", "running")
                        locked = _lock_d455_optimal(cam_url, timeout=10.0)
                        capture_state["camera_settings"] = locked
                        if capture_dir is not None:
                            (capture_dir / "camera_settings.json").write_text(
                                json.dumps(locked, ensure_ascii=False, indent=2)
                            )

                    stage_dir = capture_dir / stage_name
                    img_dir = stage_dir / "images"
                    dep_dir = stage_dir / "depth"
                    img_dir.mkdir(parents=True, exist_ok=True)
                    dep_dir.mkdir(parents=True, exist_ok=True)
                    frames_jsonl = stage_dir / "frames.jsonl"
                    stage_recs = capture_state["stages"].setdefault(stage_name, [])

                    scene = _get_scene()
                    kin = _get_kin(phase_arm)
                    other_arm = "piper" if phase_arm == "nero" else "nero"
                    low_rad, high_rad = _phase_bounds(plan, phase_arm)
                    grip_tol = float(phase.get("gripper_tolerance_m", 0.010))
                    other_grip_tol = float(phase.get("other_gripper_tolerance_m", 0.004))
                    band_cn_map = {"equator": "赤道面", "south": "南半球", "north": "北半球"}

                    with frames_jsonl.open("a", encoding="utf-8") as jf:
                        for v in views:
                            if cancel.is_set():
                                raise PlanningError("用户已停止多视角拍摄")
                            si = int(v["shot_index"])
                            band_cn = band_cn_map.get(v["band"], v["band"])
                            # 1. Move to next spherical view pose
                            fresh_rows = _wait_fresh_feedback(feedback, cancel, timeout=0.6)
                            if not fresh_rows[phase_arm].get("control_status", {}).get("ready"):
                                raise PlanningError(f"{phase_arm.upper()} 控制未就绪")
                            shot_req = {
                                "id": f"{request['id']}-{stage_name}-shot{si:03d}",
                                "arm": phase_arm,
                                "rows": fresh_rows,
                                "calibration": request["calibration"],
                                "gripper_tolerance_m": grip_tol,
                                "other_gripper_tolerance_m": other_grip_tol,
                            }
                            shot_plan = {
                                "execution_mode": EXECUTION_MODE,
                                "lower_raw_rad": low_rad,
                                "upper_raw_rad": high_rad,
                                "segments": [{
                                    "label": f"{stage_name} #{si+1}/{len(views)} ({band_cn})",
                                    "waypoints_raw_rad": v["move_waypoints"],
                                    "speed_percent": int(phase.get("speed_percent", 10)),
                                }],
                            }
                            shot_stage_log = {"arm": phase_arm, "samples": [], "setpoints_sent": 0, "electronic_stop_issued": False}
                            scene.arm = phase_arm
                            try:
                                motion_executor._run_stage(shot_req, shot_plan, shot_stage_log, scene=scene, settle_s=CONTINUE_SETTLE)
                            except Exception as exc:
                                if shot_stage_log.get("electronic_stop_issued"):
                                    exc.electronic_stop_issued = True
                                raise
                            arms_moved.add(phase_arm)

                            # 2. Settle mechanical vibration completely before grabbing fresh D455 frame
                            if cancel.wait(cap_settle):
                                raise PlanningError("用户已停止多视角拍摄")

                            # 3. Grab fresh lossless PNG + 16-bit aligned depth with before/after joint jitter verification
                            for attempt in range(2):
                                rows_before = _wait_fresh_feedback(feedback, cancel, timeout=0.6)
                                after_ts = time.time()
                                meta, rgb_png, depth_png = _capture_fresh_d455(
                                    cam_url, after_ts=after_ts, skip_frames=skip_frames, timeout=6.0
                                )
                                rows_after = _wait_fresh_feedback(feedback, cancel, timeout=0.6)
                                qb = np.asarray(rows_before[phase_arm]["joints_deg"], dtype=np.float64)
                                qa = np.asarray(rows_after[phase_arm]["joints_deg"], dtype=np.float64)
                                jitter = float(np.max(np.abs(qa - qb)))
                                if jitter <= 0.20 or attempt == 1:
                                    break
                                if cancel.wait(0.25):
                                    raise PlanningError("用户已停止多视角拍摄")

                            q_avg = (0.5 * (qb + qa)).tolist()
                            g_info = rows_after[phase_arm]["gripper"]
                            poses = compute_measured_frame_poses(
                                phase_arm, kin, request["calibration"], q_avg, g_info["model_width_m"]
                            )
                            # Compute actual viewing latitude/longitude from measured TCP pose
                            T_tcp = np.asarray(poses["world_from_tcp"], dtype=np.float64)
                            T_cam = np.asarray(poses["world_from_cam"], dtype=np.float64)
                            vec = T_cam[:3, 3] - T_tcp[:3, 3]
                            v_act = T_tcp[:3, :3].T @ (vec / max(1e-9, float(np.linalg.norm(vec))))
                            act_lat = round(math.degrees(math.asin(float(np.clip(v_act[2], -1.0, 1.0)))), 2)
                            act_lon = round(math.degrees(math.atan2(float(v_act[1]), float(v_act[0]))) % 360.0, 2)

                            rel_img = f"images/{si:03d}.png"
                            (stage_dir / rel_img).write_bytes(rgb_png)
                            rel_dep = None
                            if depth_png:
                                rel_dep = f"depth/{si:03d}.png"
                                (stage_dir / rel_dep).write_bytes(depth_png)

                            if capture_state["intrinsics"] is None and meta.get("intrinsics"):
                                capture_state["intrinsics"] = meta["intrinsics"]

                            metrics = meta.get("metrics") or {}
                            rec = {
                                "shot_index": si,
                                "stage": stage_name,
                                "arm": phase_arm,
                                "band": v["band"],
                                "target_lat_deg": v["target_lat_deg"],
                                "target_lon_deg": v["target_lon_deg"],
                                "actual_lat_deg": act_lat,
                                "actual_lon_deg": act_lon,
                                "rel_image_path": rel_img,
                                "rel_depth_path": rel_dep,
                                "frame_number": meta.get("frame_number"),
                                "captured_at": meta.get("captured_at"),
                                "timestamp_source": meta.get("timestamp_source"),
                                "depth_scale": meta.get("depth_scale"),
                                "delta_ms": meta.get("delta_ms"),
                                "sensor": meta.get("sensor"),
                                "sharpness_laplacian": metrics.get("sharpness_laplacian"),
                                "mean_luma": metrics.get("mean_luma"),
                                "center_luma": metrics.get("center_luma"),
                                "clipped_pct": metrics.get("clipped_pct"),
                                "dark_pct": metrics.get("dark_pct"),
                                "raw_joints_deg": [round(float(x), 4) for x in q_avg],
                                "raw_joints_before_deg": [round(float(x), 4) for x in qb.tolist()],
                                "raw_joints_after_deg": [round(float(x), 4) for x in qa.tolist()],
                                "corrected_joints_deg": poses["corrected_joints_deg"],
                                "joint_jitter_deg": round(jitter, 4),
                                "gripper_width_mm": round(float(g_info.get("width_mm", 0.0)), 2),
                                "gripper_model_width_m": round(float(g_info.get("model_width_m", 0.0)), 5),
                                "gripper_effort_raw": g_info.get("effort_raw"),
                                "other_arm_raw_joints_deg": [round(float(x), 4) for x in rows_after[other_arm]["joints_deg"]],
                                "world_from_tcp": poses["world_from_tcp"],
                                "world_from_cam": poses["world_from_cam"],
                                "tcp_from_cam_opencv": poses["tcp_from_cam_opencv"],
                                "tcp_from_cam_opengl": poses["tcp_from_cam_opengl"],
                            }
                            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            jf.flush()
                            stage_recs.append(rec)
                            notify(
                                f"📷 {phase_arm.upper()} 扫拍 `{si+1}/{len(views)}`（{band_cn}）· 清晰度 `{metrics.get('sharpness_laplacian', 0):.0f}` · 抖动 `{jitter:.3f}°`",
                                "running",
                            )

                    # 4. Return to exact handover pose after Stage 1 NERO scan
                    if scan.get("return_waypoints"):
                        notify(f"{phase_arm.upper()} 拍摄完毕，归位至交接对接姿态…", "running")
                        fresh_rows = _wait_fresh_feedback(feedback, cancel, timeout=0.6)
                        ret_req = {
                            "id": f"{request['id']}-{stage_name}-return",
                            "arm": phase_arm,
                            "rows": fresh_rows,
                            "calibration": request["calibration"],
                            "gripper_tolerance_m": grip_tol,
                            "other_gripper_tolerance_m": other_grip_tol,
                        }
                        ret_plan = {
                            "execution_mode": EXECUTION_MODE,
                            "lower_raw_rad": low_rad,
                            "upper_raw_rad": high_rad,
                            "segments": [{
                                "label": f"{phase_arm.upper()} 拍完归位交接点",
                                "waypoints_raw_rad": scan["return_waypoints"],
                                "speed_percent": int(phase.get("speed_percent", 10)),
                            }],
                        }
                        ret_log = {"arm": phase_arm, "samples": [], "setpoints_sent": 0, "electronic_stop_issued": False}
                        scene.arm = phase_arm
                        try:
                            motion_executor._run_stage(ret_req, ret_plan, ret_log, scene=scene, settle_s=CONTINUE_SETTLE)
                        except Exception as exc:
                            if ret_log.get("electronic_stop_issued"):
                                exc.electronic_stop_issued = True
                            raise

                    trace.update(status="succeeded", captured=len(stage_recs), ended_at=time.time())
                    i += 1
                else:
                    raise PlanningError(f"未知抓取阶段类型：{kind}")

        log.update(status="succeeded")
        total_cap = sum(len(v) for v in capture_state["stages"].values())
        _finalize_capture_exports(capture_dir, capture_state, "succeeded")
        notify(_done_message(plan, capture_dir=capture_dir, captured_total=total_cap), "done")
    except Exception as exc:
        if getattr(exc, "electronic_stop_issued", False):
            log["electronic_stop_issued"] = True
            for tr in reversed(log["phases"]):
                if "status" not in tr:
                    tr["electronic_stop_issued"] = True
        for tr in log["phases"]:
            if "status" not in tr:
                tr.update(status="stopped", error=str(exc), ended_at=time.time())
        log.update(status="stopped", error=str(exc))
        _finalize_capture_exports(capture_dir, capture_state, "stopped")
        notify(f"🔴 **执行中止**：{exc}", "error")
    finally:
        if scene_thread.is_alive():
            scene_thread.join(timeout=5.0)
        log["ended_at"] = time.time()
        plan_dir.mkdir(parents=True, exist_ok=True)
        temp = plan_dir / "execution.json.tmp"
        temp.write_text(json.dumps(log, ensure_ascii=False, indent=2))
        temp.replace(plan_dir / "execution.json")
    return log


class PickExecutor:
    """Sequentially executes a verified 5-phase pick plan after explicit user confirmation."""

    def __init__(self, feedback, config, notify, *, gripper_session_factory=GripperSDKSession, arm_runner=None):
        self.feedback = feedback
        self.config = config
        self.notify = notify
        self.gripper_session_factory = gripper_session_factory
        self.arm_runner = arm_runner
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.thread = None
        self.owner = None
        self.active_cancel_flag = None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, request, plan, owner):
        with self.lock:
            if self.running:
                raise PlanningError("已有抓取执行任务正在运行")
            check_snapshot(self.feedback.snapshot(), request["rows"], request["arm"])
            self.cancel.clear()
            self.owner = owner
            self.active_cancel_flag = None
            use_worker = self.arm_runner is None and self.gripper_session_factory is GripperSDKSession
            target = self._launch_worker if use_worker else self._run_inprocess
            self.thread = threading.Thread(
                target=target, args=(deepcopy(request), deepcopy(plan)), daemon=True, name="pick-executor"
            )
            self.thread.start()

    def stop(self):
        self.cancel.set()
        flag = self.active_cancel_flag
        if flag is not None:
            try:
                flag.touch()
            except OSError:
                pass

    def _launch_worker(self, request, plan):
        """Run the entire 5-phase pick inside ONE isolated CAN worker process."""
        plan_dir = ROOT / "records/plans" / request["id"]
        plan_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("execution.json", "execution-status.json", "cancel.flag"):
            try:
                (plan_dir / stale).unlink()
            except FileNotFoundError:
                pass
        data = {
            "request": request,
            "plan": plan,
            "config": self.config,
            "parent_pid": os.getpid(),
        }
        (plan_dir / "pick-input.json").write_text(json.dumps(data, ensure_ascii=False))
        heartbeat = plan_dir / "parent.heartbeat"
        heartbeat.touch()
        cancel_flag = plan_dir / "cancel.flag"
        self.active_cancel_flag = cancel_flag
        last_notice = None
        try:
            with (plan_dir / "controller.log").open("w") as logfile:
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                proc = subprocess.Popen(
                    [sys.executable, "-m", "vrser.execution.pick_executor", "--worker", str(plan_dir)],
                    cwd=ROOT, stdout=logfile, stderr=logfile, env=env,
                )
                while proc.poll() is None:
                    heartbeat.touch()
                    if self.cancel.is_set():
                        cancel_flag.touch()
                    try:
                        notice = json.loads((plan_dir / "execution-status.json").read_text())
                        if notice != last_notice:
                            self.notify(notice["message"], notice["state"])
                            last_notice = notice
                    except (OSError, ValueError):
                        pass
                    if self.cancel.is_set():
                        time.sleep(0.05)
                    else:
                        self.cancel.wait(0.05)
                outcome_path = plan_dir / "execution.json"
                if outcome_path.exists():
                    outcome = json.loads(outcome_path.read_text())
                    if outcome.get("status") == "succeeded":
                        cap_dir = outcome.get("capture_dir")
                        cap_tot = sum(int(p.get("captured", 0)) for p in outcome.get("phases", []))
                        self.notify(_done_message(plan, capture_dir=cap_dir, captured_total=cap_tot), "done")
                    else:
                        self.notify(f"🔴 **执行中止**：{outcome.get('error', '执行中止')}", "error")
                else:
                    self.notify(
                        f"🔴 **抓取中止**：控制进程异常退出，请查看 {plan_dir / 'controller.log'}",
                        "error",
                    )
        except Exception as exc:
            self.notify(f"🔴 **抓取中止**：{exc}", "error")
        finally:
            self.active_cancel_flag = None
            self.owner = None

    def _run_inprocess(self, request, plan):
        """In-process execution path used by offline unit tests with mocked runners."""
        arm = request["arm"]
        plan_dir = ROOT / "records/plans" / request["id"]
        plan_dir.mkdir(parents=True, exist_ok=True)
        log = {
            "plan_id": request["id"],
            "arm": arm,
            "started_at": time.time(),
            "status": "running",
            "electronic_stop_issued": False,
            "phases": [],
        }
        try:
            width_cal = load_width_calibration(config_file(ROOT, WIDTH_CAL_PATH.name))

            for idx, phase in enumerate(plan["phases"], 1):
                if self.cancel.is_set():
                    raise PlanningError("用户已停止抓取执行")
                pid = phase["id"]
                label = phase["label"]
                kind = phase["kind"]
                phase_arm = phase.get("arm", arm)
                width_points = width_cal[phase_arm].get("points_mm")
                trace = {"index": idx, "id": pid, "arm": phase_arm, "label": label, "kind": kind, "started_at": time.time()}
                log["phases"].append(trace)

                if kind == "gripper_open":
                    self.notify(f"{label} → {phase['target_width_mm']:.0f} mm…", "running")
                    live = self.feedback.snapshot()[phase_arm]["gripper"]
                    start_w = live["raw_width_mm"] if live.get("ok") else None
                    res = run_locked_gripper_action(
                        phase_arm,
                        self.config,
                        lambda s: s.open_and_verify(
                            phase["target_width_mm"],
                            force_n=phase.get("force_n", 0.8),
                            speed_mm_s=phase.get("speed_mm_s", 50.0),
                            release_max_n=phase.get("release_max_n", 0.15),
                            width_points_mm=width_points,
                            start_width_mm=start_w,
                            cancel=self.cancel,
                        ),
                        session_factory=self.gripper_session_factory,
                    )
                    trace.update(status="succeeded", result=res, ended_at=time.time())
                elif kind == "gripper_close_force":
                    self.notify(
                        f"{label}（目标 ≥ {phase['grasp_min_n']:.2f} N 保持 {phase['dwell_s']:.1f} s）…",
                        "running",
                    )
                    live = self.feedback.snapshot()[phase_arm]["gripper"]
                    start_w = live["raw_width_mm"] if live.get("ok") else None
                    res = run_locked_gripper_action(
                        phase_arm,
                        self.config,
                        lambda s: s.close_until_force(
                            force_limit_n=phase.get("force_limit_n", 0.9),
                            grasp_min_n=phase.get("grasp_min_n", 0.50),
                            dwell_s=phase.get("dwell_s", 0.5),
                            speed_mm_s=phase.get("speed_mm_s", 50.0),
                            min_object_width_mm=phase.get("min_object_width_mm", 3.0),
                            width_points_mm=width_points,
                            start_width_mm=start_w,
                            cancel=self.cancel,
                            on_progress=lambda msg: self.notify(msg, "running"),
                        ),
                        session_factory=self.gripper_session_factory,
                    )
                    trace.update(status="succeeded", result=res, ended_at=time.time())
                elif kind == "arm":
                    waypoints = phase["waypoints_raw_rad"]
                    if len(waypoints) < 2 or phase.get("duration_s", 0.0) <= 1e-4:
                        trace.update(status="skipped", reason="已在目标位置", ended_at=time.time())
                        continue
                    self.notify(f"{label} · 正在复核实测姿态并执行…", "running")
                    fresh_rows = self.feedback.snapshot()
                    check_snapshot(fresh_rows)
                    if not fresh_rows[phase_arm].get("control_status", {}).get("ready"):
                        raise PlanningError(f"{phase_arm.upper()} 控制未就绪，请先点击顶部「连接并使能」")
                    low_rad, high_rad = _phase_bounds(plan, phase_arm)
                    phase_req = {
                        "id": f"{request['id']}-{idx:02d}-{pid}",
                        "arm": phase_arm,
                        "rows": fresh_rows,
                        "calibration": request["calibration"],
                        "gripper_tolerance_m": float(phase.get("gripper_tolerance_m", 0.002)),
                        "other_gripper_tolerance_m": float(phase.get("other_gripper_tolerance_m", 0.002)),
                    }
                    phase_plan = {
                        "execution_mode": EXECUTION_MODE,
                        "lower_raw_rad": low_rad,
                        "upper_raw_rad": high_rad,
                        "waypoints_raw_rad": waypoints,
                        "speed_percent": int(phase["speed_percent"]),
                    }
                    outcome = self.arm_runner(plan_dir / f"phase-{idx:02d}-{pid}", phase_req, phase_plan, label)
                    trace.update(status="succeeded", setpoints_sent=outcome.get("setpoints_sent"), ended_at=time.time())
                else:
                    raise PlanningError(f"未知抓取阶段类型：{kind}")

            log.update(status="succeeded")
            self.notify(_done_message(plan), "done")
        except Exception as exc:
            if getattr(exc, "electronic_stop_issued", False):
                log["electronic_stop_issued"] = True
                if log["phases"]:
                    log["phases"][-1]["electronic_stop_issued"] = True
            if log["phases"] and "status" not in log["phases"][-1]:
                log["phases"][-1].update(status="stopped", error=str(exc), ended_at=time.time())
            log.update(status="stopped", error=str(exc))
            self.notify(f"🔴 **抓取中止**：{exc}", "error")
        finally:
            log["ended_at"] = time.time()
            (plan_dir / "execution.json").write_text(json.dumps(log, ensure_ascii=False, indent=2))
            self.owner = None


def pick_worker_main(directory):
    import ctypes
    import signal
    from vrser.hardware.bridge import Feedback

    directory = Path(directory)
    data = json.loads((directory / "pick-input.json").read_text())
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # Parent death requests a controlled stop.
    except Exception:
        pass

    cancel = WorkerCancel(directory, data["parent_pid"], stopped)
    notify = AsyncStatusWriter(directory)
    feedback = open_motion_feedback(Feedback, ROOT, data["config"])
    try:
        _execute_pick_in_worker(
            directory,
            data["request"],
            data["plan"],
            feedback,
            data["config"],
            notify,
            cancel,
        )
    finally:
        feedback.close()
        cancel.close()
        notify.close()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    pick_worker_main(sys.argv[2])
