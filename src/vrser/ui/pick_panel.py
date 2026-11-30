"""Simplified Viser tab for dual-arm 96-view D455 spherical capture, handover, and placement.

Strictly offline planning & animation preview — never transmits CAN motion commands until
explicit user confirmation.
"""
from copy import deepcopy
import json
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

import numpy as np
from scipy.spatial.transform import Rotation
from viser.extras import ViserUrdf

from vrser.calibration.gripper_calibration import load_force_calibration
from vrser.kinematics.kinematics import corrected_angles, matrix, quaternion
from vrser.hardware.motion_driver import check_snapshot
from vrser.planning.motion_planning import PlanningError
from vrser.execution.pick_executor import PickExecutor
from vrser.planning.pick_planner import top_down_grasp_pose

from vrser.paths import PROJECT_ROOT as ROOT, config_file
NAMES = {"piper": "PiPER", "nero": "NERO"}
WAYPOINTS_PATH = ROOT / "records/task-waypoints.json"
TTL = 180.0


def _segments_from_polyline(points):
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 2:
        return np.zeros((1, 2, 3), dtype=np.float32)
    return np.stack((arr[:-1], arr[1:]), axis=1)


def _frustum_line_segments(cam_poses_world, scale=0.022):
    """Build lightweight 3D wireframe pyramid segments for virtual camera pose coverage preview."""
    if not cam_poses_world:
        return np.zeros((1, 2, 3), dtype=np.float32)
    # Local OpenCV camera frustum (+Z forward, image plane at z = scale).
    w = scale * 0.65
    h = scale * 0.40
    z = scale
    pts_local = np.array([
        [0.0, 0.0, 0.0],
        [-w, -h, z],
        [w, -h, z],
        [w, h, z],
        [-w, h, z],
    ], dtype=np.float64)
    edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
    segs = []
    for T_raw in cam_poses_world:
        T = np.asarray(T_raw, dtype=np.float64)
        pts_w = (pts_local @ T[:3, :3].T) + T[:3, 3]
        for a, b in edges:
            segs.append([pts_w[a], pts_w[b]])
    return np.asarray(segs, dtype=np.float32)


def _load_waypoints():
    if WAYPOINTS_PATH.is_file():
        try:
            return json.loads(WAYPOINTS_PATH.read_text())
        except (OSError, ValueError):
            pass
    return {"schema": "vrser.task_waypoints.v1", "waypoints": {}}


def _save_waypoints(data):
    WAYPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = WAYPOINTS_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(WAYPOINTS_PATH)


class PickPanel:
    """Simplified dual-arm multi-view D455 capture + 90-deg handover + placement panel."""

    def __init__(self, viewer, tabs):
        self.v = viewer
        self.lock = threading.RLock()
        self.waypoints = _load_waypoints()
        self.grasp_pose = None
        self.plan = None
        self.request = None
        self.planning = False
        self.process = None
        self.revision = 0
        self.anim_generation = 0
        self.anim_playing = False
        self._scrubbing_from_code = False
        self.executor = PickExecutor(viewer.feedback, viewer.config, self._on_exec_status)
        force_defaults = load_force_calibration(ROOT / "records/gripper-force-calibration.json")["arms"]["nero"]["thresholds"]

        scene = viewer.server.scene
        self.grasp_frame = scene.add_frame("/pick_grasp", axes_length=0.05, axes_radius=0.002, visible=False)
        self.grasp_label = scene.add_label("/pick_grasp_label", "抓取点", visible=False)
        self.handover_frame = scene.add_frame("/pick_handover", axes_length=0.05, axes_radius=0.002, visible=False)
        self.handover_label = scene.add_label("/pick_handover_label", "拍照/交接中心", visible=False)
        self.place_frame = scene.add_frame("/pick_place", axes_length=0.05, axes_radius=0.002, visible=False)
        self.place_label = scene.add_label("/pick_place_label", "放置点", visible=False)

        self.path_nero = scene.add_line_segments(
            "/pick_path_approach", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(178, 77, 201), thickness=3.5, thickness_units="screen", visible=False,
        )
        self.path_piper = scene.add_line_segments(
            "/pick_path_piper", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(14, 165, 233), thickness=3.5, thickness_units="screen", visible=False,
        )
        self.path_handover = scene.add_line_segments(
            "/pick_path_descend", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(245, 158, 11), thickness=4.0, thickness_units="screen", visible=False,
        )
        self.path_place = scene.add_line_segments(
            "/pick_path_lift", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(34, 197, 94), thickness=4.0, thickness_units="screen", visible=False,
        )
        self.frustums_nero = scene.add_line_segments(
            "/pick_frustums_nero", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(192, 96, 240), thickness=1.8, thickness_units="screen", visible=False,
        )
        self.frustums_piper = scene.add_line_segments(
            "/pick_frustums_piper", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(34, 211, 238), thickness=1.8, thickness_units="screen", visible=False,
        )
        self.preview_ball = scene.add_icosphere(
            "/pick_preview_ball", radius=0.0325, color=(204, 240, 56), subdivisions=2, visible=False
        )

        self.ghost_roots = {}
        self.ghosts = {}
        for arm in NAMES:
            base = matrix(viewer.calibration["transforms"][f"world_from_{arm}_base"])
            self.ghost_roots[arm] = viewer._pose(f"/pick_ghost_{arm}", base, show_axes=False, visible=False)
            self.ghosts[arm] = ViserUrdf(
                viewer.server,
                ROOT / "models" / f"{arm}.urdf",
                root_node_name=f"/pick_ghost_{arm}",
                mesh_color_override=(0.56, 0.28, 0.88, 0.42) if arm == "nero" else (0.12, 0.62, 0.88, 0.42),
            )

        wps = self.waypoints.get("waypoints", {})
        fixed_pick_mm = tuple(wps.get("nero_pick_fixed", {}).get("tcp_world_mm", [-105.11, -28.07, 22.4]))
        handover_mm = tuple(wps.get("piper_handover", {}).get("tcp_world_mm", [-18.32, 74.45, 328.81]))
        place_saved = wps.get("piper_place_A", {}).get("tcp_world_mm", [165.48, 4.43, 62.01])
        place_init_z = round(max(15.0, float(place_saved[2])), 1)

        gui = viewer.server.gui
        with tabs.add_tab("双臂拍摄交接"):
            gui.add_markdown(
                "**全自动流程**：NERO 抓取 → 交接中心球面扫拍（赤道+南/北半球）→ 归位交接 → "
                "PiPER 90° 接手并记录换手位姿 → NERO 回 0 → PiPER 球面补拍 → 放置并回 0。"
            )

            with gui.add_folder("多视角球面拍照（D455 固定相机）", expand_by_default=True):
                self.enable_multiview = gui.add_checkbox("开启双臂多视角拍照（导出 2DGS 数据集）", True)
                self.views_per_arm = gui.add_slider("每臂拍摄张数（双臂合计 ×2）", min=12, max=48, step=6, initial_value=36)
                self.capture_settle_s = gui.add_slider("每张停稳静置 / s", min=0.20, max=0.80, step=0.05, initial_value=0.35)
                self.show_frustums = gui.add_checkbox("预览中显示虚拟相机球面视锥", True)
                self.btn_lock_cam = gui.add_button("调优并锁定 D455 手动曝光/白平衡（50Hz）")
                self.cam_status_md = gui.add_markdown("D455 参数：将在拍摄启动时自动按当前物体亮度锁定 50Hz 手动曝光与白平衡。")

            with gui.add_folder("抓取 / 交接 / 放置点位", expand_by_default=False):
                self.picked_xyz = gui.add_vector3("NERO 抓取点 XYZ / mm", fixed_pick_mm, step=0.5)
                self.handover_xyz_mm = gui.add_vector3("拍照与交接中心 XYZ / mm", handover_mm, step=1.0)
                self.piper_handover_offset_mm = gui.add_vector3("PiPER 交接偏差补偿 XYZ / mm", (-8.3, 6.1, 9.9), step=0.5)
                self.place_xyz_mm = gui.add_vector3(
                    "PiPER 放置点 XYZ / mm",
                    (float(place_saved[0]), float(place_saved[1]), place_init_z),
                    step=1.0,
                )
                self.place_match_pick_z = gui.add_checkbox("放置高度 Z 自动对齐抓取高度（+20 mm）", False)
                self.yaw_deg = gui.add_slider("抓取/放置 Yaw / °", min=-180.0, max=180.0, step=5.0, initial_value=0.0)

            with gui.add_folder("轨迹速度与力控夹爪参数", expand_by_default=False):
                self.speed = gui.add_dropdown("机械臂轨迹速度", ("流畅（推荐）", "标准", "慢速", "细调"))
                self.object_width_mm = gui.add_slider("物体直径 / mm", min=45.0, max=90.0, step=1.0, initial_value=65.0)
                self.handover_backoff_mm = gui.add_slider("交接前伸/后退 / mm", min=40.0, max=110.0, step=5.0, initial_value=70.0)
                self.handover_overlap_mm = gui.add_slider("交接指尖重叠 / mm", min=-20.0, max=40.0, step=2.0, initial_value=20.0)
                self.pre_height_mm = gui.add_slider("上方预抓抬高 / mm", min=30, max=220, step=5, initial_value=70)
                self.lift_height_mm = gui.add_slider("抓取后抬升 / mm", min=30, max=260, step=5, initial_value=100)
                self.open_width_mm = gui.add_slider("夹爪张开宽度 / mm", min=20, max=100, step=1, initial_value=100)
                self.cmd_force_n = gui.add_slider("夹持指令力矩 / N", min=0.5, max=1.8, step=0.1, initial_value=0.9)
                self.grasp_min_n = gui.add_slider("夹紧判定阈值 / N", min=0.2, max=1.5, step=0.05, initial_value=float(force_defaults["grasp_min_n"]))
                self.grasp_dwell_s = gui.add_slider("夹紧稳态保持 / s", min=0.15, max=2.0, step=0.05, initial_value=0.25)
                self.gripper_speed = gui.add_slider("夹爪速度 / mm/s", min=10, max=120, step=5, initial_value=90)

            self.plan_button = gui.add_button("规划双臂拍摄与交接轨迹", color="blue", disabled=False)
            self.play_button = gui.add_button("播放 3D 预览动画", disabled=True)
            self.execute_button = gui.add_button("确认执行（实机）", color="green", disabled=True)
            self.stop_anim_button = gui.add_button("停止执行 / 清除预览", color="red")
            self.timeline_slider = gui.add_slider("拖动查看轨迹时刻 / s", min=0.0, max=1.0, step=0.02, initial_value=0.0, disabled=True)
            self.status_md = gui.add_markdown("点位与参数已就绪，点击蓝色按钮规划预览（默认每臂 48 张，共 96 张）。")

            with gui.add_folder("关键点位示教录制（抓取 / 换手 / A-B-C）", expand_by_default=False):
                self.wp_summary = gui.add_markdown(self._format_waypoints_md())
                self.btn_rec_fixed_pick = gui.add_button("记录 NERO 当前位 → 抓取点")
                self.btn_rec_handover = gui.add_button("记录 PiPER 当前位 → 换手/拍照中心")
                self.btn_rec_a = gui.add_button("记录 PiPER 当前位 → 分拣 A 区")
                self.btn_rec_b = gui.add_button("记录 PiPER 当前位 → 分拣 B 区")
                self.btn_rec_c = gui.add_button("记录 PiPER 当前位 → 分拣 C 区")

        for ctrl in (
            self.enable_multiview, self.views_per_arm, self.capture_settle_s,
            self.picked_xyz, self.handover_xyz_mm, self.piper_handover_offset_mm,
            self.place_xyz_mm, self.place_match_pick_z, self.yaw_deg,
            self.speed, self.object_width_mm, self.handover_backoff_mm, self.handover_overlap_mm,
            self.pre_height_mm, self.lift_height_mm, self.open_width_mm,
            self.cmd_force_n, self.grasp_min_n, self.grasp_dwell_s, self.gripper_speed,
        ):
            ctrl.on_update(lambda e: self._on_param_change() if e.client is not None else None)
        self.show_frustums.on_update(lambda e: self._update_frustum_visibility() if e.client is not None else None)
        self.btn_lock_cam.on_click(lambda e: self._lock_camera_now())
        self.plan_button.on_click(lambda e: self._start_plan(owner=e.client.client_id if e.client else None))
        self.play_button.on_click(lambda e: self._play_animation())
        self.execute_button.on_click(self._execute)
        self.stop_anim_button.on_click(lambda e: self._stop_or_clear())
        self.timeline_slider.on_update(self._on_scrub)

        self.btn_rec_fixed_pick.on_click(lambda e: self._record_waypoint("nero_pick_fixed", "nero", "NERO · 抓取点"))
        self.btn_rec_handover.on_click(lambda e: self._record_waypoint("piper_handover", "piper", "PiPER · 换手/拍照中心"))
        self.btn_rec_a.on_click(lambda e: self._record_waypoint("piper_place_A", "piper", "PiPER · 分拣 A 区"))
        self.btn_rec_b.on_click(lambda e: self._record_waypoint("piper_place_B", "piper", "PiPER · 分拣 B 区"))
        self.btn_rec_c.on_click(lambda e: self._record_waypoint("piper_place_C", "piper", "PiPER · 分拣 C 区"))

        self._update_target_markers()

    def _lock_camera_now(self):
        self.cam_status_md.content = "⏳ 正在调优并锁定 D455 50Hz 手动曝光与白平衡…"

        def worker():
            try:
                url = str(self.v.config.get("data_url", "http://127.0.0.1:8766")).rstrip("/") + "/api/d455/settings"
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"mode": "lock_optimal"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    res = json.loads(resp.read())
                s = res.get("settings", {})
                m = res.get("metrics", {})
                self.cam_status_md.content = (
                    f"✅ **D455 已锁定**：曝光 `{s.get('exposure', 0)*0.1:.1f} ms` · 增益 `{s.get('gain', 0):.0f}` · "
                    f"白平衡 `{s.get('white_balance', 0):.0f} K` · 50Hz 抗频闪\n\n"
                    f"亮度 `{m.get('mean_luma', 0):.1f}`（中心 `{m.get('center_luma', 0):.1f}`）· "
                    f"过曝 `{m.get('clipped_pct', 0):.2f}%` · 清晰度 `{m.get('sharpness_laplacian', 0):.1f}`"
                )
            except Exception as exc:
                self.cam_status_md.content = f"🔴 D455 锁定失败：{exc}"

        threading.Thread(target=worker, daemon=True, name="d455-lock").start()

    def _on_exec_status(self, message, state):
        with self.lock:
            self.status_md.content = message
            if state in ("done", "error"):
                self.plan_button.disabled = False
                self.play_button.disabled = self.plan is None
                self.execute_button.disabled = (
                    self.plan is None or not self.v.config.get("motion_execution_enabled", True)
                )

    def _clear_preview_locked(self):
        self.anim_generation += 1
        self.anim_playing = False
        self.plan = None
        self.request = None
        self.play_button.disabled = True
        self.execute_button.disabled = True
        self.timeline_slider.disabled = True
        for h in (
            self.path_nero, self.path_piper, self.path_handover, self.path_place,
            self.frustums_nero, self.frustums_piper, self.preview_ball,
        ):
            h.visible = False
        for root in self.ghost_roots.values():
            root.visible = False

    def _update_frustum_visibility(self):
        with self.lock:
            has_mv = bool(self.plan and self.plan.get("multiview_summary", {}).get("enabled"))
            vis = bool(self.show_frustums.value) and has_mv
            self.frustums_nero.visible = vis
            self.frustums_piper.visible = vis

    def _stop_or_clear(self):
        if self.executor.running:
            self.executor.stop()
            self.status_md.content = "🛑 正在停止实机执行（已拍照片与元数据会自动完整落盘）…"
            return
        with self.lock:
            self.revision += 1
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self.process = None
            self.planning = False
            self._clear_preview_locked()
            self.plan_button.disabled = False
            self.status_md.content = "已停止并清除预览，可随时重新规划。"

    def _on_param_change(self):
        with self.lock:
            self.revision += 1
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self.process = None
            self.planning = False
            self._clear_preview_locked()
            self._update_target_markers()
            self.plan_button.disabled = False

    def _build_grasp_pose(self):
        xyz = np.asarray(self.picked_xyz.value, dtype=np.float64) / 1000.0
        n_pick = self.waypoints.get("waypoints", {}).get("nero_pick_fixed", {})
        if n_pick.get("tcp_world_matrix") is not None and abs(float(self.yaw_deg.value)) < 1e-3:
            pose = np.asarray(n_pick["tcp_world_matrix"], dtype=np.float64).copy()
        else:
            pose = top_down_grasp_pose(xyz, yaw_deg=float(self.yaw_deg.value))
        pose[:3, 3] = xyz
        pose[2, 3] = max(0.010, float(xyz[2]))
        return pose

    def _update_target_markers(self):
        pose = self._build_grasp_pose()
        self.grasp_pose = pose
        self.grasp_frame.position = pose[:3, 3]
        self.grasp_frame.wxyz = quaternion(pose)
        self.grasp_frame.visible = True
        self.grasp_label.position = pose[:3, 3] + np.array([0.0, 0.0, 0.025])
        self.grasp_label.visible = True

        ho = np.asarray(self.handover_xyz_mm.value, dtype=np.float64) / 1000.0
        self.handover_frame.position = ho
        self.handover_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
        self.handover_frame.visible = True
        self.handover_label.position = ho + np.array([0.0, 0.0, 0.055])
        self.handover_label.visible = True

        pl = np.asarray(self.place_xyz_mm.value, dtype=np.float64) / 1000.0
        if self.place_match_pick_z.value:
            pl[2] = max(0.015, float(pose[2, 3]) + 0.020)
        self.place_frame.position = pl
        self.place_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
        self.place_frame.visible = True
        self.place_label.position = pl + np.array([0.0, 0.0, 0.05])
        self.place_label.visible = True

    def _start_plan(self, owner=None):
        with self.lock:
            if self.executor.running:
                self.status_md.content = "⚠️ 正在执行实机任务，请等待完成或先停止。"
                return
            self._update_target_markers()
            rows = self.v.feedback.snapshot()
            try:
                check_snapshot(rows)
            except Exception as exc:
                self.status_md.content = f"🔴 无法规划：{exc}"
                return

            force_cal_all = load_force_calibration(ROOT / "records/gripper-force-calibration.json")["arms"]
            force_th = force_cal_all["nero"]["thresholds"]
            homes_path = ROOT / "records/workbench-zero.json"
            if not homes_path.is_file():
                self.status_md.content = "🔴 未找到双臂回 0 基准文件 `records/workbench-zero.json`。"
                return
            homes_data = json.loads(homes_path.read_text())["arms"]
            home_joints = {
                a: (homes_data[a]["joints_deg"] if isinstance(homes_data[a], dict) else homes_data[a])
                for a in NAMES
            }

            handover_xyz = np.asarray(self.handover_xyz_mm.value, dtype=np.float64) / 1000.0
            place_xyz = np.asarray(self.place_xyz_mm.value, dtype=np.float64) / 1000.0
            if self.place_match_pick_z.value:
                place_xyz[2] = max(0.015, float(self.grasp_pose[2, 3]) + 0.020)

            wps = self.waypoints.get("waypoints", {})
            n_ho = wps.get("nero_handover", {})
            p_ho = wps.get("piper_handover", {})
            p_pl = wps.get("piper_place_A", {})
            taught_handover = (
                {"q_nero_deg": n_ho["raw_joints_deg"], "q_piper_deg": p_ho["raw_joints_deg"]}
                if n_ho.get("raw_joints_deg") and p_ho.get("raw_joints_deg") else None
            )
            place_pose_mat = p_pl.get("tcp_world_matrix")

            enable_mv = bool(self.enable_multiview.value)
            views_n = int(self.views_per_arm.value)
            request = {
                "id": "handover-" + uuid.uuid4().hex[:10],
                "mode": "dual_handover",
                "arm": "nero",
                "owner": owner,
                "grasp_pose": self.grasp_pose.tolist(),
                "handover_xyz_m": handover_xyz.tolist(),
                "place_xyz_m": place_xyz.tolist(),
                "place_pose": place_pose_mat,
                "place_joints_deg": p_pl.get("raw_joints_deg"),
                "taught_handover": taught_handover,
                "pre_grasp_height_mm": float(self.pre_height_mm.value),
                "lift_height_mm": float(self.lift_height_mm.value),
                "handover_backoff_mm": float(self.handover_backoff_mm.value),
                "handover_overlap_mm": float(self.handover_overlap_mm.value),
                "piper_handover_offset_mm": [float(v) for v in self.piper_handover_offset_mm.value],
                "pre_place_height_mm": float(self.pre_height_mm.value),
                "post_place_lift_mm": 65.0,
                "open_width_mm": float(self.open_width_mm.value),
                "object_width_mm": float(self.object_width_mm.value),
                "cmd_force_n": float(self.cmd_force_n.value),
                "grasp_min_n": float(self.grasp_min_n.value),
                "grasp_dwell_s": float(self.grasp_dwell_s.value),
                "release_max_n": float(force_th.get("release_max_n", 0.15)),
                "min_object_width_mm": float(force_th.get("min_object_width_mm", 3.0)),
                "force_thresholds": {
                    a: {
                        "release_max_n": float(force_cal_all[a]["thresholds"].get("release_max_n", 0.15)),
                        "grasp_min_n": float(self.grasp_min_n.value),
                        "min_object_width_mm": float(force_cal_all[a]["thresholds"].get("min_object_width_mm", 3.0)),
                    }
                    for a in NAMES
                },
                "gripper_speed_mm_s": float(self.gripper_speed.value),
                "speed_percent": {"流畅（推荐）": 10, "标准": 5, "慢速": 3, "细调": 1}[self.speed.value],
                "place_yaw_deg": float(self.yaw_deg.value),
                "home_joints_deg": home_joints,
                "enable_multiview_capture": enable_mv,
                "views_per_arm": views_n,
                "capture_settle_s": float(self.capture_settle_s.value),
                "rows": rows,
                "calibration": self.v.calibration,
            }
            self.revision += 1
            rev = self.revision
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self._clear_preview_locked()
            self.planning = True
            self.plan_button.disabled = True
            if enable_mv:
                self.status_md.content = (
                    f"⏳ 正在规划双臂 **{views_n * 2} 视角（NERO {views_n} + PiPER {views_n}）球面拍摄 + 90° 换手 + 放置** 全套无碰轨迹（约需 20~35 秒）…"
                )
            else:
                self.status_md.content = "⏳ 正在规划双臂交接搬运轨迹（无拍照模式）…"

        threading.Thread(target=self._run_plan, args=(request, rev), daemon=True, name="handover-planner").start()

    def _run_plan(self, request, rev):
        directory = ROOT / "records/plans" / request["id"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "request.json").write_text(json.dumps(request, ensure_ascii=False, allow_nan=False))
        timeout_s = 180.0 if request.get("enable_multiview_capture") else 75.0
        try:
            with (directory / "planner.log").open("w") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "vrser.planning.handover_planner",
                     str(directory / "request.json"), str(directory / "result.json")],
                    cwd=ROOT, stdout=log, stderr=log,
                )
                with self.lock:
                    self.process = proc
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise PlanningError("规划超时，请检查目标点或重试")
            if proc.returncode != 0 or not (directory / "result.json").exists():
                raise PlanningError("规划进程异常退出，详情请查看 planner.log")
            result = json.loads((directory / "result.json").read_text())
            with self.lock:
                self.process = None
                self.planning = False
                self.plan_button.disabled = False
                if rev != self.revision:
                    return
                if not result.get("ok"):
                    raise PlanningError(result.get("error", "规划失败"))
                result["ready_at"] = time.time()
                if result.get("arm"):
                    request["arm"] = result["arm"]
                self.plan = result
                self.request = request
                self._show_plan(result)
                self._play_animation()
        except Exception as exc:
            logging.exception("Handover/multiview planning failed")
            with self.lock:
                self.process = None
                self.planning = False
                self.plan_button.disabled = False
                if rev == self.revision:
                    self.status_md.content = f"🔴 **规划失败**：{exc}"

    def _execute(self, event):
        with self.lock:
            try:
                if not self.v.config.get("motion_execution_enabled", True):
                    raise PlanningError("实机运动已在 config.json 中禁用")
                if not self.plan or not self.request or self.planning or self.executor.running:
                    raise PlanningError("请先生成有效规划")
                if self.v.tcp_control.executor.running or self.v.connection_panel.connector.busy:
                    raise PlanningError("请等待另一项机械臂控制任务结束")
                owner = event.client.client_id if event.client else None
                if self.request.get("owner") is not None and owner != self.request["owner"]:
                    raise PlanningError("请在生成此规划的浏览器窗口确认执行")
                if time.time() - self.plan.get("ready_at", 0.0) > TTL:
                    raise PlanningError("规划已超过 180 秒有效期，请重新规划")
                arm = self.plan.get("arm", self.request["arm"])
                rows = self.v.feedback.snapshot()
                check_snapshot(rows, self.request["rows"], arm)
                not_ready = [NAMES[a] for a in ("nero", "piper") if not rows[a].get("control_status", {}).get("ready")]
                if not_ready:
                    raise PlanningError(f"{'、'.join(not_ready)} 控制未就绪，请先点击顶部「连接并使能」")
                self.anim_generation += 1
                self.anim_playing = False
                self.executor.start(deepcopy(self.request), deepcopy(self.plan), owner)
                self.execute_button.disabled = True
                self.plan_button.disabled = True
                self.play_button.disabled = True
                mv = self.plan.get("multiview_summary", {})
                if mv.get("enabled"):
                    self.status_md.content = f"🚀 已确认执行 **双臂 {mv.get('total_views', 96)} 视角拍摄 + 交接全流程（实机）**，正在启动…"
                else:
                    self.status_md.content = "🚀 已确认执行 **双臂交接搬运全流程（实机）**，正在启动…"
            except Exception as exc:
                self.status_md.content = f"🔴 无法执行：{exc}"

    def _apply_ghost_sample(self, arm, q_raw_rad, width_m):
        q = np.radians(corrected_angles(arm, np.degrees(q_raw_rad), self.v.calibration["config"]))
        values = {f"joint{i+1}": float(v) for i, v in enumerate(q)}
        values["gripper"] = float(np.clip(width_m, 0.0, 0.1))
        self.ghosts[arm].update_cfg(
            np.array([values[name] for name in self.ghosts[arm].get_actuated_joint_names()])
        )
        self.ghost_roots[arm].visible = True

    def _apply_timeline_frame(self, plan, row):
        for arm in NAMES:
            self._apply_ghost_sample(arm, row[arm]["q"], row[arm]["width_m"])
        if "ball_xyz" in row:
            self.preview_ball.position = np.asarray(row["ball_xyz"], dtype=np.float32)
            self.preview_ball.visible = True

    def _show_plan(self, result):
        paths = result["paths"]
        self.path_nero.points = _segments_from_polyline(paths.get("nero", []))
        self.path_nero.visible = len(paths.get("nero", [])) >= 2
        self.path_piper.points = _segments_from_polyline(paths.get("piper", []))
        self.path_piper.visible = len(paths.get("piper", [])) >= 2
        self.path_handover.points = _segments_from_polyline(paths.get("handover_approach", []))
        self.path_handover.visible = len(paths.get("handover_approach", [])) >= 2
        self.path_place.points = _segments_from_polyline(paths.get("place_descend", []))
        self.path_place.visible = len(paths.get("place_descend", [])) >= 2

        mv = result.get("multiview_summary") or {}
        if mv.get("enabled"):
            self.frustums_nero.points = _frustum_line_segments(mv["stage_1_nero"].get("preview_cam_world", []))
            self.frustums_piper.points = _frustum_line_segments(mv["stage_2_piper"].get("preview_cam_world", []))
            vis = bool(self.show_frustums.value)
            self.frustums_nero.visible = vis
            self.frustums_piper.visible = vis
        else:
            self.frustums_nero.visible = False
            self.frustums_piper.visible = False

        self._apply_timeline_frame(result, result["timeline"][0])
        total = max(0.05, float(result["total_duration_s"]))
        self._scrubbing_from_code = True
        try:
            self.timeline_slider.max = round(total, 2)
            self.timeline_slider.value = 0.0
            self.timeline_slider.disabled = False
        finally:
            self._scrubbing_from_code = False
        self.play_button.disabled = False
        self.execute_button.disabled = (
            self.executor.running or not self.v.config.get("motion_execution_enabled", True)
        )

        grasp_z = float(result["grasp_pose"][2][3]) * 1000.0
        place_z = float(result["place_pose"][2][3]) * 1000.0
        with self.v.lock:
            not_ready = [
                NAMES[a] for a in ("nero", "piper")
                if not self.v.health["robots"].get(a, {}).get("control_status", {}).get("ready")
            ]
        summary_lines = [
            f"🟢 **轨迹规划就绪（可确认执行）** · 总预估 `{result['total_duration_s']:.1f} s`（规划耗时 `{result['planning_s']:.1f} s`）",
            "",
            f"交接夹角 **`{result['handover_finger_angle_deg']:.1f}°`** · 闭紧净距 **`{result['handover_clearance_mm']:.1f} mm`** · 抓/放高度 `Z={grasp_z:.1f} / {place_z:.1f} mm`",
        ]
        if mv.get("enabled"):
            s1 = mv["stage_1_nero"]
            s2 = mv["stage_2_piper"]
            b1, b2 = s1["band_counts"], s2["band_counts"]
            summary_lines.extend([
                "",
                f"📷 **多视角球面拍照共 `{mv['total_views']}` 张**："
                f"NERO `{s1['count']}` 张（赤道{b1['equator']}/南{b1['south']}/北{b1['north']}） + "
                f"PiPER `{s2['count']}` 张（赤道{b2['equator']}/南{b2['south']}/北{b2['north']}）",
                "🟣 紫色视锥=Stage 1 NERO 覆盖 · 🔵 青色视锥=Stage 2 PiPER 覆盖",
            ])
        if not_ready:
            summary_lines.extend([
                "",
                f"⚠️ **{'、'.join(not_ready)} 尚未切入 CAN 控制**，确认执行前请先点击顶部「连接并使能」。",
            ])
        self.status_md.content = "\n".join(summary_lines)

    def _play_animation(self):
        with self.lock:
            if not self.plan:
                return
            self.anim_generation += 1
            gen = self.anim_generation
            self.anim_playing = True
            plan = self.plan
            timeline = plan["timeline"]
            total_s = float(plan["total_duration_s"])
            # Speed up preview playback automatically when 96-shot timeline is long (~4x) so user reviews quickly.
            playback_speed = 4.0 if total_s > 90.0 else 1.5

        def animate():
            began = time.monotonic()
            last_phase = None
            for row in timeline:
                wait_s = began + float(row["time_s"]) / playback_speed - time.monotonic()
                if wait_s > 0:
                    time.sleep(wait_s)
                with self.lock:
                    if gen != self.anim_generation or self.plan is None:
                        return
                    self._apply_timeline_frame(plan, row)
                    self._scrubbing_from_code = True
                    try:
                        self.timeline_slider.value = min(self.timeline_slider.max, round(float(row["time_s"]), 2))
                    finally:
                        self._scrubbing_from_code = False
                    if row["phase_label"] != last_phase:
                        last_phase = row["phase_label"]
                        nw = row["nero"]["width_m"] * 1000.0
                        pw = row["piper"]["width_m"] * 1000.0
                        self.status_md.content = (
                            f"▶️ **预览（{playback_speed:g}×）**：{row['phase_label']}（`{row['time_s']:.1f} / {total_s:.1f} s`）\n\n"
                            f"NERO 爪 `{nw:.0f} mm` · PiPER 爪 `{pw:.0f} mm`"
                        )
            with self.lock:
                if gen == self.anim_generation and self.plan is not None:
                    self.anim_playing = False
                    self._show_plan(self.plan)
                    self._apply_timeline_frame(self.plan, timeline[-1])

        threading.Thread(target=animate, daemon=True, name="pick-preview-anim").start()

    def _on_scrub(self, event):
        if self._scrubbing_from_code or event.client is None:
            return
        with self.lock:
            if not self.plan:
                return
            self.anim_generation += 1
            self.anim_playing = False
            t = float(self.timeline_slider.value)
            timeline = self.plan["timeline"]
            row = min(timeline, key=lambda r: abs(float(r["time_s"]) - t))
            self._apply_timeline_frame(self.plan, row)
            nw = row["nero"]["width_m"] * 1000.0
            pw = row["piper"]["width_m"] * 1000.0
            self.status_md.content = (
                f"⏸️ **手动预览 `{row['time_s']:.2f} s`**：{row['phase_label']} · "
                f"NERO 爪 `{nw:.1f} mm` · PiPER 爪 `{pw:.1f} mm`"
            )

    def _record_waypoint(self, key, arm, label):
        with self.v.lock:
            pose = self.v.frames.get(arm, {}).get("tcp")
            row = deepcopy(self.v.states.get(arm))
            online = self.v.health["robots"].get(arm, {}).get("online", False)
        if not online or pose is None or not row or not row.get("joints_deg"):
            self.status_md.content = f"🔴 {NAMES[arm]} 反馈不在线，无法录制「{label}」。"
            return
        xyz = pose[:3, 3]
        rpy = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        entry = {
            "label": label,
            "arm": arm,
            "captured_at": time.time(),
            "tcp_world": pose.tolist(),
            "tcp_world_mm": [round(float(v) * 1000.0, 2) for v in xyz],
            "rpy_deg": [round(float(v), 2) for v in rpy],
            "raw_joints_deg": [round(float(v), 3) for v in row["joints_deg"]],
            "gripper_width_mm": round(float(row.get("gripper", {}).get("width_mm", 0.0)), 2),
        }
        with self.lock:
            self.waypoints.setdefault("waypoints", {})[key] = entry
            _save_waypoints(self.waypoints)
            self.wp_summary.content = self._format_waypoints_md()
            mm = entry["tcp_world_mm"]
            if key == "piper_handover":
                self.handover_xyz_mm.value = (float(mm[0]), float(mm[1]), float(mm[2]))
            elif key == "piper_place_A":
                cur_z = float(self.place_xyz_mm.value[2])
                self.place_xyz_mm.value = (float(mm[0]), float(mm[1]), max(10.0, cur_z))
            elif key == "nero_pick_fixed":
                self.picked_xyz.value = (float(mm[0]), float(mm[1]), float(mm[2]))
            self._update_target_markers()
        self.status_md.content = (
            f"✅ 已记录 **{label}**：`({mm[0]:+.1f}, {mm[1]:+.1f}, {mm[2]:+.1f}) mm`"
        )

    def _format_waypoints_md(self):
        wps = self.waypoints.get("waypoints", {})
        if not wps:
            return "尚未录制固定点位（示教摆好姿态后点下方按钮即可保存）。"
        lines = []
        for entry in wps.values():
            mm = entry["tcp_world_mm"]
            lines.append(f"- **{entry['label']}**：`({mm[0]:+.1f}, {mm[1]:+.1f}, {mm[2]:+.1f}) mm`")
        return "\n".join(lines)

    def tick(self):
        with self.lock:
            busy = self.planning or self.executor.running
            if not busy:
                self.plan_button.disabled = False
                self.play_button.disabled = self.plan is None
                self.execute_button.disabled = (
                    self.plan is None or not self.v.config.get("motion_execution_enabled", True)
                )

    def close(self):
        self.executor.stop()
        with self.lock:
            self.anim_generation += 1
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
        if self.executor.thread is not None:
            self.executor.thread.join(timeout=4.0)
