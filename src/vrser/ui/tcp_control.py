"""Native Viser TCP editing, offline planning, preview and explicit execution."""
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation
from viser.extras import ViserUrdf

from vrser.kinematics.kinematics import corrected_angles, matrix, quaternion
from vrser.hardware.motion_driver import MotionExecutor, check_snapshot
from vrser.planning.motion_planning import EXECUTION_MODE, PlanningError

from vrser.paths import PROJECT_ROOT as ROOT, config_file
NAMES = {"piper": "PiPER", "nero": "NERO"}
TTL = 120.


class TCPControl:
    def __init__(self, viewer, tabs):
        self.v = viewer
        self.lock = threading.RLock()
        self.plan = self.request = None
        self.target = None
        self.revision = 0
        self.planning = False
        self.process = None
        self.preview_generation = 0
        self.state = "idle"
        self.home_active = False
        self.last_rates = {}
        self.connected = False
        self.executor = MotionExecutor(viewer.feedback, viewer.config, self._status)
        self.goal_frame = viewer.server.scene.add_frame("/tcp_goal", axes_length=.055, axes_radius=.002, visible=False)
        self.goal_label = viewer.server.scene.add_label("/tcp_goal_label", "目标 TCP", visible=False)
        self.gizmo = viewer.server.scene.add_transform_controls("/tcp_drag", scale=.16, line_width=4.,
                                      disable_rotations=True, depth_test=False, visible=False)
        self.path = viewer.server.scene.add_line_segments("/tcp_plan_path", points=np.zeros((1,2,3), dtype=np.float32),
                                      colors=(178,77,201), thickness=4., thickness_units="screen", visible=False)
        self.ghost_roots, self.ghosts = {}, {}
        for arm in NAMES:
            pose = matrix(viewer.calibration["transforms"][f"world_from_{arm}_base"])
            self.ghost_roots[arm] = viewer._pose(f"/plan_{arm}", pose, show_axes=False, visible=False)
            self.ghosts[arm] = ViserUrdf(viewer.server, ROOT/"models"/f"{arm}.urdf", root_node_name=f"/plan_{arm}",
                                       mesh_color_override=(.61,.25,.82,.35))
        gui = viewer.server.gui
        with tabs.add_tab("TCP 控制"):
            self.arm_select = gui.add_dropdown("控制机械臂", ("PiPER · 六轴", "NERO · 七轴"))
            self.live_position = gui.add_markdown("当前 TCP · 等待实测坐标")
            self.target_xyz = gui.add_vector3("目标 XYZ / mm", (0.,0.,0.), step=.1)
            self.sync = gui.add_button("目标回到当前位置")
            self.speed = gui.add_dropdown("轨迹速度", ("标准", "慢速", "细调"))
            self.mode = gui.add_dropdown("目标约束", ("只约束位置", "保持当前姿态", "自由姿态"))
            self.plan_button = gui.add_button("规划并预览", color="blue", disabled=True)
            self.play_button = gui.add_button("播放路径预览", disabled=True)
            self.execute_button = gui.add_button("确认执行", color="green", disabled=True)
            self.stop_button = gui.add_button("停止", color="red")
            self.message = gui.add_markdown("等待两臂反馈…")
            with gui.add_folder("姿态与规划选项", expand_by_default=False):
                self.actual_rpy = gui.add_vector3("实际 RPY / °", (0.,0.,0.), step=.1, disabled=True)
                self.target_rpy = gui.add_vector3("目标 RPY / °", (0.,0.,0.), step=.1, disabled=True)
                self.allow_detour = gui.add_checkbox("允许避障绕行", True)
            with gui.add_folder("连接诊断", expand_by_default=False):
                self.connection_details = gui.add_markdown("等待 CAN 状态…")
                gui.add_markdown("帧率为本页接收的关节、末端和状态帧；无新帧不等同于 USB 断开。")
            with gui.add_folder("标定与碰撞范围", expand_by_default=False):
                gui.add_markdown("碰撞检查覆盖双臂、Z=0 参考台面、D455 保护区和直径 20 mm 的支撑杆。")
        self.arm_select.on_update(self._selection)
        self.mode.on_update(self._mode_change)
        for item in (self.speed, self.allow_detour):
            item.on_update(lambda e:self._invalidate() if e.client is not None and not self.executor.running else None)
        self.sync.on_click(lambda e: self._sync_actual())
        self.target_xyz.on_update(self._numeric_update)
        self.target_rpy.on_update(self._numeric_update)
        self.gizmo.on_update(self._drag)
        self.plan_button.on_click(self._plan)
        self.play_button.on_click(lambda e: self._preview())
        self.execute_button.on_click(self._execute)
        self.stop_button.on_click(lambda e: self.stop())
        viewer.server.on_client_disconnect(self._disconnect)

    @property
    def arm(self):
        return "piper" if self.arm_select.value.startswith("PiPER") else "nero"

    def _status(self, text, state="idle"):
        with self.lock:
            self.state = state
            self.message.content = text
            busy = state == "running" or self.executor.running
            self.execute_button.disabled = state != "ready" or busy or not self.v.config.get("motion_execution_enabled",True)
            self.plan_button.disabled = busy or self.planning or not self.connected
            self.arm_select.disabled = busy
            self.mode.disabled = busy
            self.speed.disabled = self.allow_detour.disabled = busy
            self.target_xyz.disabled = busy
            self.target_rpy.disabled = busy or self.mode.value != "自由姿态"
            self.sync.disabled = busy or not self.connected
            self.play_button.disabled = self.plan is None or busy
            self.gizmo.visible = self.target is not None and not busy
            conn = getattr(self.v, "connection_panel", None)
            if self.home_active and conn is not None and not conn.connector.busy:
                conn.message.content = (
                    f"{text}\n\n*请在「TCP 控制」页预览并点击「确认执行」。*"
                    if state == "ready" else text
                )
                conn.message.visible = True
        with self.v.lock:
            self.v.health["tcp_control"] = {"state": state, "message": text, "arm": self.arm,
                 "plan_id": self.request["id"] if self.request else None,
                 "target_world": self.target.tolist() if self.target is not None else None,
                 "executing": busy, "planning": self.planning,
                 "execution_mode":EXECUTION_MODE, "feedback_process_isolated":True,
                 "motion_execution_enabled":self.v.config.get("motion_execution_enabled",True),
                 "real_motion_tested": False}

    def _invalidate(self, keep_home=False):
        self.plan = self.request = None
        if not keep_home:
            self.home_active = False
        self.revision += 1
        self.preview_generation += 1
        self.path.visible = False
        for root in self.ghost_roots.values():
            root.visible = False
        if not keep_home:
            self._status("目标已更新，请规划。")

    def _publish_target(self):
        if self.target is None:
            return
        target = self.target
        self.gizmo.position = target[:3,3]
        self.gizmo.wxyz = quaternion(target) if self.mode.value == "自由姿态" else (1.,0.,0.,0.)
        self.gizmo.visible = not self.executor.running
        self.goal_frame.position = target[:3,3]
        self.goal_frame.wxyz = quaternion(target)
        self.goal_frame.visible = True
        self.goal_label.position = target[:3,3]+np.array([.01,.01,.09])
        self.goal_label.text = "目标 · "+NAMES[self.arm]
        self.goal_label.visible = True
        self.target_xyz.value = tuple(target[:3,3]*1000.)
        self.target_rpy.value = tuple(Rotation.from_matrix(target[:3,:3]).as_euler("xyz", degrees=True))
        with self.v.lock:
            if "tcp_control" in self.v.health:
                self.v.health["tcp_control"]["target_world"]=target.tolist()

    def _sync_actual(self):
        if self.executor.running:
            return
        with self.lock:
            with self.v.lock:
                pose = self.v.frames.get(self.arm, {}).get("tcp")
            if pose is None:
                self._status("当前机械臂反馈尚未就绪", "error"); return
            self._invalidate()
            self.target = pose.copy()
            self._publish_target()

    def _selection(self, event):
        if event.client is not None:
            self._sync_actual()

    def _mode_change(self, event):
        if event.client is None:
            return
        with self.lock:
            self._invalidate()
            self.gizmo.disable_rotations = self.mode.value != "自由姿态"
            self.target_rpy.disabled = self.mode.value != "自由姿态"
            if self.mode.value == "保持当前姿态":
                with self.v.lock:
                    pose = self.v.frames.get(self.arm, {}).get("tcp")
                if pose is not None and self.target is not None:
                    self.target[:3,:3] = pose[:3,:3]
            self._publish_target()

    def _numeric_update(self, event):
        if event.client is None or self.target is None or self.executor.running:
            return
        with self.lock:
            values = np.asarray(self.target_xyz.value)/1000.
            if not np.isfinite(values).all() or np.max(np.abs(values)) > 2.:
                self._status("目标位置必须是 ±2000 mm 内的有限坐标", "error"); return
            self.target[:3,3] = values
            if self.mode.value == "自由姿态":
                self.target[:3,:3] = Rotation.from_euler("xyz", self.target_rpy.value, degrees=True).as_matrix()
            self._invalidate(); self._publish_target()

    def _drag(self, event):
        if event.client is None or self.target is None or self.executor.running:
            return
        with self.lock:
            self.target[:3,3] = self.gizmo.position
            if self.mode.value == "自由姿态":
                w,x,y,z = self.gizmo.wxyz
                self.target[:3,:3] = Rotation.from_quat((x,y,z,w)).as_matrix()
            self._invalidate(); self._publish_target()

    def plan_home(self, event):
        self._plan(event, home=True)

    def _plan(self, event, home=False):
        with self.lock:
            pick = getattr(self.v, "pick_panel", None)
            if (event.client is None or self.planning or self.executor.running
                    or (self.target is None and not home) or self.v.connection_panel.connector.busy
                    or (pick is not None and (pick.executor.running or pick.planning))):
                return
            self.home_active = bool(home)
            try:
                rows = self.v.feedback.snapshot()
                check_snapshot(rows)
                with self.v.lock:
                    if not all(self.v.health["robots"].get(a, {}).get("online") for a in NAMES):
                        raise PlanningError("模型与实机反馈尚未通过核对")
                self._invalidate(keep_home=home)
                request = {"id": uuid.uuid4().hex[:12], "arm": self.arm,
                           "target": self.target.tolist() if not home else None,
                           "position_only": not home and self.mode.value == "只约束位置", "rows": rows,
                           "speed_percent":{"标准":5,"慢速":3,"细调":1}[self.speed.value],
                           "allow_detour": True if home else self.allow_detour.value,
                           "allow_large_move": True,
                           "calibration": self.v.calibration, "created_at": time.time(),
                           "owner": event.client.client_id if event.client else None}
                if home:
                    zero_path = ROOT/"records/workbench-zero.json"
                    if not zero_path.is_file():
                        raise PlanningError("工作台尚未保存零位")
                    saved = json.loads(zero_path.read_text())["arms"]
                    if any(saved[a]["adapter_serial"] != self.v.config["adapters"][a] for a in NAMES):
                        raise PlanningError("已保存的零位与当前 USB-CAN 绑定不一致")
                    request["home_joints_deg"] = {a:saved[a]["joints_deg"] for a in NAMES}
                self.planning = True
                revision = self.revision
                self._status("正在检查双臂回0路径…" if home else "正在求逆运动学并检查路径…", "planning")
                threading.Thread(target=self._planning_job, args=(request, revision), daemon=True).start()
            except Exception as exc:
                self._status(str(exc), "error")

    def _planning_job(self, request, revision):
        directory = ROOT/"records/plans"/request["id"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory/"request.json").write_text(json.dumps(request, ensure_ascii=False))
        try:
            with (directory/"planner.log").open("w") as log:
                process = subprocess.Popen([sys.executable, "-m", "vrser.planning.motion_planning",
                           str(directory/"request.json"), str(directory/"result.json")], cwd=ROOT, stdout=log, stderr=log)
                with self.lock:
                    self.process = process
                try:
                    process.wait(timeout=35.)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                    raise PlanningError("规划超时，请缩小目标移动距离")
            if process.returncode != 0 or not (directory/"result.json").exists():
                raise PlanningError("规划已取消或进程退出，详情见 planner.log")
            result = json.loads((directory/"result.json").read_text())
            with self.lock:
                self.process = None
                self.planning = False
                if revision != self.revision:
                    self._status("目标已变化，旧规划已丢弃，请重新规划。"); return
                if not result["ok"]:
                    raise PlanningError(result["error"])
                stages = result.get("stages")
                if stages:
                    request["arm"] = stages[0]["arm"]
                latest = self.v.feedback.snapshot()
                check_snapshot(latest, request["rows"], request["arm"])
                if stages == []:
                    self._status("双臂已在工作零位（关节误差 1° 内）"); return
                result["ready_at"] = time.time()
                self.plan, self.request = result, request
                self._show_goal()
                retreat = max(np.max(np.abs(stage["plan"]["boundary_retreat_deg"])) for stage in self._steps())
                if stages:
                    order = " → ".join(NAMES[stage["arm"]] for stage in stages)
                    detour_note = " · 含避障绕行" if any(stage["plan"]["method"] == "OMPL RRTConnect" for stage in stages) else ""
                    text = f"**回0规划就绪** · {order}{detour_note} · {result['duration_s']:.1f} s"
                    trim = max(stage["plan"]["home_trim_deg"] for stage in stages)
                    if trim > .01:
                        text += f"\n\n零位目标按标称限位修正 {trim:.2f}°。"
                    not_ready = [NAMES[stage["arm"]] for stage in stages
                                 if not latest[stage["arm"]].get("control_status", {}).get("ready")]
                    if not_ready:
                        text += f"\n\n⚠️ {'、'.join(not_ready)} 尚未切入 CAN 控制，请先点击顶部「连接并使能」后再确认执行。"
                else:
                    text = f"**规划就绪** · {result['method']} · {result['duration_s']:.1f} s"
                if request["position_only"]:
                    text += f" · 末端转动 {result['ik']['orientation_error_deg']:.1f}°"
                if retreat > .01:
                    text += f"\n\n起点编码器边界修正 {retreat:.2f}°。"
                self._status(text, "ready")
        except Exception as exc:
            logging.exception("TCP planning failed")
            with self.lock:
                self.process = None; self.planning = False
                if revision == self.revision:
                    self._status(str(exc), "error")
                else:
                    self._status("规划已取消；可以重新拖动目标。")

    def _ghost_q(self, arm, raw):
        q = np.radians(corrected_angles(arm, np.degrees(raw), self.v.calibration["config"]))
        values = {f"joint{i+1}": value for i,value in enumerate(q)}
        values["gripper"] = self.request["rows"][arm]["gripper"]["model_width_m"]
        self.ghosts[arm].update_cfg(np.array([values[name] for name in self.ghosts[arm].get_actuated_joint_names()]))

    def _steps(self):
        return self.plan.get("stages", [{"arm":self.request["arm"], "plan":self.plan}])

    def _show_goal(self):
        segments = []
        for stage in self._steps():
            arm, plan = stage["arm"], stage["plan"]
            self._ghost_q(arm, plan["goal_raw_rad"])
            self.ghost_roots[arm].visible = True
            points = np.array([row["tcp"] for row in plan["preview"]], dtype=np.float32)
            segments.append(np.stack((points[:-1], points[1:]), axis=1))
        self.path.points = np.concatenate(segments)
        self.path.visible = True

    def _preview(self):
        with self.lock:
            if not self.plan or self.executor.running:
                return
            self.preview_generation += 1
            generation = self.preview_generation
            stages = self._steps()
            for stage in stages:
                self._ghost_q(stage["arm"], stage["plan"]["preview"][0]["q"])
        def animate():
            for stage in stages:
                began = time.monotonic()
                for row in stage["plan"]["preview"]:
                    time.sleep(max(0., began+row["time_s"]-time.monotonic()))
                    with self.lock:
                        if generation != self.preview_generation or self.executor.running:
                            return
                        self._ghost_q(stage["arm"], row["q"])
        threading.Thread(target=animate, daemon=True).start()

    def _execute(self, event):
        with self.lock:
            try:
                if not self.v.config.get("motion_execution_enabled",True):
                    raise PlanningError("实机运动正在核验，目前仅可规划预览")
                if not self.plan or self.planning or self.executor.running or self.state != "ready" or self.v.connection_panel.connector.busy:
                    raise PlanningError("请先生成有效规划")
                owner = event.client.client_id if event.client else None
                if owner != self.request["owner"]:
                    raise PlanningError("请在生成此规划的浏览器窗口确认执行")
                if time.time()-self.plan["ready_at"] > TTL:
                    raise PlanningError("规划已过期，请重新规划")
                rows = self.v.feedback.snapshot()
                for stage in self._steps():
                    arm = stage["arm"]
                    if not rows[arm].get("control_status", {}).get("ready"):
                        raise PlanningError(f"{NAMES[arm]} 控制未就绪，请先连接并使能")
                self.preview_generation += 1
                # One-shot: a completed/stopped plan must be planned again before execution.
                self.state = "running"
                self.executor.start(deepcopy(self.request), deepcopy(self.plan), owner)
                self._status("已确认，正在复核实机反馈…", "running")
            except Exception as exc:
                self._status(str(exc), "error")

    def _disconnect(self, client):
        if self.executor.running and self.executor.owner == client.client_id:
            self.executor.stop()

    def stop(self):
        self.executor.stop()
        with self.lock:
            self.revision += 1
            self.preview_generation += 1
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            if not self.executor.running:
                was_home = self.home_active
                self._invalidate(keep_home=was_home)
                self._status("已停止；重新规划后可再次执行。")

    def tick(self):
        with self.v.lock:
            pose = self.v.frames.get(self.arm, {}).get("tcp")
            robots = deepcopy(self.v.health["robots"])
            links = deepcopy(self.v.health.get("can_links",{}))
        self.connected = all(robots.get(a,{}).get("online") for a in NAMES)
        if pose is not None:
            xyz=pose[:3,3]*1000.
            live = robots.get(self.arm,{}).get("online",False)
            self.live_position.content = ("**实测 TCP · 世界坐标 / mm**" if live else "**最近 TCP · 反馈已过期**")+f"\n\n| X | Y | Z |\n|---:|---:|---:|\n| {xyz[0]:+.1f} | {xyz[1]:+.1f} | {xyz[2]:+.1f} |"
            self.actual_rpy.value = tuple(Rotation.from_matrix(pose[:3,:3]).as_euler("xyz", degrees=True))
            if self.target is None:
                self._sync_actual()
        now=time.time(); connection=[]
        for arm in NAMES:
            row=robots.get(arm,{}); diag=row.get("rx_diagnostics",{})
            link=links.get(arm,{})
            count=diag.get("frames",0); old=self.last_rates.get(arm,(now,count,0.))
            rate=old[2]
            if now-old[0]>=1.:
                rate=max(0.,(count-old[1])/(now-old[0]));self.last_rates[arm]=(now,count,rate)
            elif arm not in self.last_rates:self.last_rates[arm]=(now,count,0.)
            last=diag.get("last_rx_at");age=f"{max(0.,now-last)*1000:.0f} ms" if last else "无新帧"
            reason="反馈在线" if row.get('online') else ("未找到 USB-CAN" if not link.get('present') else ("USB 已连接，CAN 未启用" if not link.get('up') else "CAN 已启用，等待新帧"))
            counters=link.get("counters",{})
            connection.append(f"**{NAMES[arm]} · {link.get('interface',row.get('interface','—'))}**\n\n{reason} · {rate:.0f} 帧/s\n\n最近接收 {age} · 缓冲丢帧 {diag.get('kernel_socket_drops',0)} · 网卡接收错误 {counters.get('rx_errors',0)}")
        self.connection_details.content="\n\n---\n\n".join(connection)
        with self.lock:
            if self.state in ("done", "error") and not self.executor.running:
                self.plan_button.disabled = not self.connected
                self.arm_select.disabled = self.mode.disabled = self.target_xyz.disabled = self.sync.disabled = False
                self.speed.disabled = self.allow_detour.disabled = False
                self.target_rpy.disabled = self.mode.value != "自由姿态"
                self.gizmo.visible = self.target is not None
            if not self.executor.running:
                self.plan_button.disabled = self.planning or not self.connected or self.target is None
                self.sync.disabled = not self.connected
            if not self.v.config.get("motion_execution_enabled",True):
                self.execute_button.disabled=True
            if not self.connected and self.state == "idle":
                self.message.content="等待两臂的新鲜 CAN 反馈。连接恢复后可以规划。"
            with self.v.lock:
                self.v.health["tcp_control"].update(executing=self.executor.running,connected=self.connected,
                                                    message=self.message.content,
                                                    target_world=self.target.tolist() if self.target is not None else None)
            if self.state == "ready":
                try:
                    if time.time()-self.plan["ready_at"] > TTL:
                        raise PlanningError("规划已过期，请重新规划")
                    check_snapshot(self.v.feedback.snapshot(), self.request["rows"], self.request["arm"])
                except Exception as exc:
                    was_home = self.home_active
                    self._invalidate(keep_home=was_home)
                    self._status(str(exc), "error")

    def close(self):
        self.stop()
        if self.executor.thread is not None:
            self.executor.thread.join(timeout=4.)
