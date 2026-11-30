"""User-confirmed CAN execution through the official pyAgxArm SDK.

No connection, enable or transmit occurs at import or during offline planning.
Joint commands always use RAW encoder radians, never calibrated display angles.
"""
from collections import deque
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from vrser.hardware.can_reader import RobotPose
from vrser.planning.motion_planning import (EXECUTION_MODE, MOVE_J_SPEED_PERCENT, MOVE_J_TAKEOVER_PERCENT,
                             PlanningError, PlanningScene, bounded_joint_start, build_joint_trajectory,
                             validate_joint_trajectory, zero_boundary_feedback)

from vrser.paths import PROJECT_ROOT as ROOT, config_file
TICK = .020
MAX_DISPATCH_GAP = .075
COLLISION_PERIOD = .150
MAX_COLLISION_AGE = .225
START_SETTLE = .20
START_DRIFT_DEG = .12
TRACKING_TOLERANCE_DEG = 15.
ARRIVAL_TOLERANCE_DEG = 1.
ARRIVAL_DWELL_NS = 80_000_000


class StaleFeedback(PlanningError):
    pass


class LiveCollision(PlanningError):
    pass


class ChainedTrajectory:
    """Seamlessly chain consecutive C2 trajectories with optional C2 superposition corner blending."""

    def __init__(self, segments, blend_s=0.0):
        raw_segs = [(label, traj) for label, traj in segments if float(traj.duration_s) > 0.0]
        self.segments = []
        self._corners = []
        if not raw_segs:
            self.duration_s = 0.0
            return
        if isinstance(blend_s, (int, float)):
            blends = [max(0.0, float(blend_s))] * max(0, len(raw_segs) - 1)
        else:
            blends = [max(0.0, float(v)) for v in blend_s]

        prev_end = 0.0
        for idx, (label, traj) in enumerate(raw_segs):
            dur = float(traj.duration_s)
            if idx == 0:
                start = 0.0
            else:
                prev_start, prev_end_t, _, prev_traj = self.segments[-1]
                prev_dur = prev_end_t - prev_start
                req_blend = blends[idx - 1] if idx - 1 < len(blends) else 0.0
                # Cap each overlap to <= 35% of both adjacent segments so blends never overlap each other.
                ov = min(req_blend, 0.35 * prev_dur, 0.35 * dur)
                start = prev_end_t - ov
                self._corners.append(np.asarray(prev_traj.position(prev_dur), dtype=float))
            end = start + dur
            self.segments.append((start, end, label, traj))
            prev_end = end
        self.duration_s = prev_end

    def position(self, elapsed_s):
        if not self.segments:
            return []
        if elapsed_s <= 0.0:
            return self.segments[0][3].position(0.0)
        if elapsed_s >= self.duration_s:
            _, _, _, last = self.segments[-1]
            return last.position(last.duration_s)
        # Check if inside a C2 corner-blend overlap window between segment k-1 and segment k.
        for k in range(1, len(self.segments)):
            s_prev, e_prev, _, t_prev = self.segments[k - 1]
            s_cur, _, _, t_cur = self.segments[k]
            if s_cur < elapsed_s < e_prev:
                q_prev = np.asarray(t_prev.position(elapsed_s - s_prev), dtype=float)
                q_cur = np.asarray(t_cur.position(elapsed_s - s_cur), dtype=float)
                return (q_prev + q_cur - self._corners[k - 1]).tolist()
        for start, end, _, traj in self.segments:
            if elapsed_s <= end:
                return traj.position(elapsed_s - start)
        _, _, _, last = self.segments[-1]
        return last.position(last.duration_s)

    def sample_times(self, max_step_deg=0.5):
        if not self.segments:
            return (0.0,)
        times = set()
        for start, end, _, traj in self.segments:
            for local_t in traj.sample_times(max_step_deg=max_step_deg):
                times.add(min(self.duration_s, max(0.0, start + local_t)))
        # Add dense samples inside each corner-blend window so collision validation checks the rounded bend.
        for k in range(1, len(self.segments)):
            _, e_prev, _, _ = self.segments[k - 1]
            s_cur, _, _, _ = self.segments[k]
            if e_prev > s_cur:
                n_pts = max(6, int(math.ceil((e_prev - s_cur) / 0.03)))
                for frac in np.linspace(0.0, 1.0, n_pts):
                    times.add(float(s_cur + frac * (e_prev - s_cur)))
        times.add(0.0)
        times.add(self.duration_s)
        return tuple(sorted(times))

    def blend_sample_times(self):
        times = []
        for k in range(1, len(self.segments)):
            _, e_prev, _, _ = self.segments[k - 1]
            s_cur, _, _, _ = self.segments[k]
            if e_prev > s_cur:
                n_pts = max(6, int(math.ceil((e_prev - s_cur) / 0.05)))
                times.extend(float(s_cur + frac * (e_prev - s_cur)) for frac in np.linspace(0.0, 1.0, n_pts))
        return tuple(sorted(set(times)))

    def progress(self, elapsed_s):
        if not self.segments:
            return None, 100.0
        for start, end, label, _ in self.segments:
            if elapsed_s <= end:
                dur = max(1e-6, end - start)
                return label, min(100.0, max(0.0, 100.0 * (elapsed_s - start) / dur))
        return self.segments[-1][2], 100.0


def resume_own_stop_allowed(arm):
    records=[]
    for pattern in ("records/plans/*/execution.json","records/connections/*/result.json"):
        for path in ROOT.glob(pattern):
            try:
                data=json.loads(path.read_text())
                if data.get("arm")==arm:records.append((path.stat().st_mtime,data))
            except (OSError,ValueError):pass
    return bool(records and max(records,key=lambda row:row[0])[1].get("electronic_stop_issued"))


def check_snapshot(rows, expected=None, moving=None, gripper_tolerance_m=.002, other_gripper_tolerance_m=.002):
    for arm in ("piper", "nero"):
        row = rows.get(arm, {})
        stamp = row.get("joint_timestamp") or row.get("timestamp") or 0
        if not row.get("ok") or not -.01 <= time.time()-stamp <= .25:
            raise StaleFeedback(f"{arm} 关节反馈已过期，停止执行")
        grip = row.get("gripper", {})
        if not grip.get("ok") or time.time()-grip.get("timestamp", 0) > .5:
            raise StaleFeedback(f"{arm} 夹爪反馈缺失，无法确认碰撞几何")
        if expected:
            limit = .7 if arm == moving else .4
            diff = np.max(np.abs(np.asarray(row["joints_deg"])-expected[arm]["joints_deg"]))
            if diff > limit:
                raise PlanningError(f"{arm} 已偏离规划起点 {diff:.2f}°，请重新规划")
            grip_tol = float(gripper_tolerance_m) if arm == moving else float(other_gripper_tolerance_m)
            if abs(grip["model_width_m"]-expected[arm]["gripper"]["model_width_m"]) > grip_tol:
                raise PlanningError(f"{arm} 夹爪开度发生变化，请重新规划")


class LiveSceneMonitor:
    """Run FCL outside the CAN cadence, with a deadline on the checked sample."""

    def __init__(self, feedback, scene, arm):
        self.feedback, self.scene, self.arm = feedback, scene, arm
        self.other = "nero" if arm == "piper" else "piper"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="live-collision", daemon=True)
        self.result = (0., None)
        self.max_check_ms = 0.

    def _scan(self):
        sampled_at = time.monotonic()
        rows = self.feedback.motion_snapshot()
        check_snapshot(rows)
        self.scene.rows[self.arm] = rows[self.arm]
        self.scene.rows[self.other] = rows[self.other]
        self.scene.fixed[self.other] = self.scene.frames(self.other, np.radians(rows[self.other]["joints_deg"]))
        if not self.scene.valid(np.radians(rows[self.arm]["joints_deg"])):
            raise LiveCollision("运行碰撞检查失败：" + self.scene.last_reason)
        self.max_check_ms = max(self.max_check_ms, (time.monotonic()-sampled_at)*1000.)
        self.result = (sampled_at, None)

    def _run(self):
        scheduled = self.result[0] + COLLISION_PERIOD
        while not self.stop.wait(max(0., scheduled-time.monotonic())):
            scheduled = time.monotonic() + COLLISION_PERIOD
            try:
                self._scan()
            except StaleFeedback:
                # The sender separately checks feedback on every dispatch.
                continue
            except Exception as exc:
                self.result = (0., str(exc))
                return

    def __enter__(self):
        # Verify an initial sample before starting the send clock.
        self._scan()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()

    def check(self):
        sampled_at, error = self.result
        if error:
            raise LiveCollision(error)
        if time.monotonic()-sampled_at > MAX_COLLISION_AGE:
            raise LiveCollision("运行碰撞检查过期，停止执行")
        return sampled_at


class SDKSession:
    def __init__(self, arm, config, low, high, start):
        from pyAgxArm import AgxArmFactory, create_agx_arm_config, NeroFW, PiperFW
        self.arm, self.config = arm, config
        self.resolver = RobotPose(adapter_serial=config["adapters"][arm], joint_count=6 if arm == "piper" else 7)
        self.channel = self.resolver._resolve_interface()
        self.interface_index = socket.if_nametoindex(self.channel)
        profile = PiperFW.V189 if arm == "piper" else NeroFW.V121
        self.robot = AgxArmFactory.create_arm(create_agx_arm_config(robot=arm, firmeware_version=profile,
                                                       interface="socketcan", channel=self.channel))
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        self.authorized = False
        self.target = np.asarray(start).copy()
        self.tx_count = 0
        original = self.robot._send_msg
        def guarded(msg):
            frame = self.robot._parser.pack(msg)
            if frame is None:
                raise PlanningError("SDK 产生不可识别的控制消息")
            self.validate_frame(frame.arbitration_id, bytes(frame.data))
            self.tx_count += 1
            original(msg)
        self.robot._send_msg = guarded
        self.robot.set_auto_set_motion_mode_enabled(False)
        self.robot.set_joint_limits_enabled(False)  # Enforced before encoding, in raw coordinates here.
        self.robot._msg_mode.move_spd_rate_ctrl = MOVE_J_TAKEOVER_PERCENT
        self.robot._ctx.set_tx_repeat_min_interval(0x151, 0.)
        self.allow_resume = bool(config.get("resume_app_stop", False))
        self.robot.connect()

    def validate_frame(self, ident, data):
        if not self.authorized:
            raise PlanningError("尚未确认执行，禁止发送控制帧")
        if len(data) != 8:
            raise PlanningError("控制帧长度错误")
        if getattr(self, "disable_only", False):
            joint_id = 7 if self.arm == "piper" else 8
            if ident != 0x471 or data != bytes((joint_id, 1, 0, 0, 0, 0, 0, 0)):
                raise PlanningError("断开操作只允许整臂失能命令")
            return
        ids = (0x155, 0x156, 0x157) if self.arm == "piper" else (0x155, 0x156, 0x157, 0x170)
        if ident in ids:
            offset = ids.index(ident)*2
            values = struct.unpack(">ii", data)
            expected = [round(float(v)*180/math.pi*1000) for v in self.target[offset:offset+2]]
            # NERO's final packet contains J7 and an unused zero field.
            expected += [0]*(2-len(expected))
            if list(values) != expected:
                raise PlanningError("SDK 编码关节目标与已验证目标不一致")
        elif ident == 0x151:
            if data[0] != 1 or data[1] != 1 or not 1 <= data[2] <= MOVE_J_SPEED_PERCENT or data[3] != 0:
                raise PlanningError("只允许低速 CAN MOVE J 控制")
        elif ident == 0x471:
            if data[0] != (7 if self.arm == "piper" else 8) or data[1] != 2 or any(data[2:]):
                raise PlanningError("只允许整臂使能，不允许修改电机配置")
        elif ident == 0x150:
            permitted = [b"\x01\x00\x00\x00\x00\x00\x00\x00"]
            if getattr(self, "allow_resume", False):
                permitted.append(b"\x02\x00\x00\x00\x00\x00\x00\x00")
            if data not in permitted:
                raise PlanningError("只允许电子急停，禁止复位及示教写入")
        else:
            raise PlanningError(f"禁止未授权控制帧 0x{ident:x}")

    def send(self, raw):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != self.low.shape or not np.isfinite(raw).all() or np.any(raw < self.low) or np.any(raw > self.high):
            raise PlanningError("关节目标超出已规划的限位范围")
        try:
            current_index = socket.if_nametoindex(self.channel)
        except OSError as exc:
            raise PlanningError("USB-CAN 接口已断开，停止控制") from exc
        if current_index != self.interface_index:
            raise PlanningError("USB-CAN 接口已变化，停止控制")
        self.target = raw.copy()
        self.robot.move_j(raw.tolist())

    def dispatch(self, raw):
        """Refresh one six/seven-axis setpoint and its mode, in PiperLab order."""
        self.send(raw)
        self.robot._msg_mode.move_spd_rate_ctrl = MOVE_J_SPEED_PERCENT
        self.robot.set_motion_mode("j")

    def status(self, enabled=True):
        status = self.robot.get_arm_status()
        if status is None or time.time()-status.timestamp > .4:
            raise PlanningError("官方 SDK 状态反馈缺失")
        msg = status.msg
        preflight_allowed = (0, 1, 6) if self.allow_resume else (0, 6)
        if int(msg.arm_status) not in ((0,) if enabled else preflight_allowed) or msg.err_code:
            raise PlanningError(f"设备状态禁止运动：{msg.arm_status} / 0x{msg.err_code:x}")
        if enabled and (int(msg.ctrl_mode) != 1 or int(msg.mode_feedback) != 1):
            raise PlanningError("设备不在 CAN MOVE J 模式")
        for i in range(len(self.target)):
            state = self.robot.get_driver_states(i+1)
            if state is None or time.time()-state.timestamp > .5:
                raise PlanningError(f"J{i+1} 驱动器反馈缺失")
            flags = state.msg.foc_status
            for name in ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
                         "collision_status", "driver_error_status", "stall_status"):
                if getattr(flags, name):
                    raise PlanningError(f"J{i+1} 驱动器保护：{name}")
            if enabled and not flags.driver_enable_status:
                raise PlanningError(f"J{i+1} 尚未使能")

    def takeover(self, start, cancel):
        self.status(enabled=False)
        self.authorized = True
        # Seed measured setpoints before selecting J mode; never reactivate a historical target.
        self.send(start)
        if cancel.is_set():
            raise PlanningError("执行已取消")
        if self.allow_resume and int(self.robot.get_arm_status().msg.arm_status) == 1:
            self.robot.reset()
            cancel.wait(.2)
        self.robot.set_motion_mode("j")
        deadline = time.monotonic()+2.
        while not cancel.is_set():
            self.send(start)
            if self.robot.enable():
                break
            if time.monotonic() > deadline:
                raise PlanningError("设备使能未确认")
            cancel.wait(.03)
        if cancel.is_set():
            raise PlanningError("执行已取消")
        deadline = time.monotonic() + 1.
        while not cancel.is_set():
            try:
                self.status()
                return
            except PlanningError:
                if time.monotonic() >= deadline:
                    raise
                cancel.wait(TICK)
        raise PlanningError("执行已取消")

    def emergency_stop(self):
        if self.authorized:
            self.robot.electronic_emergency_stop()

    def disable(self, cancel):
        def all_disabled(since=0.):
            states = [self.robot.get_driver_states(i+1) for i in range(len(self.target))]
            now = time.time()
            return all(state is not None and state.timestamp >= max(since, now-.5)
                       and not state.msg.foc_status.driver_enable_status for state in states)

        if cancel.is_set():
            raise PlanningError("已取消断开")
        if all_disabled():
            return
        status = self.robot.get_arm_status()
        if status is None or time.time() - status.timestamp > .4 or int(status.msg.ctrl_mode) != 1:
            raise PlanningError("设备未处于本工作台的 CAN 控制模式")
        self.disable_only = self.authorized = True
        issued = time.time()
        if self.arm == "nero":
            self.robot.disable(timeout=0.)
        else:
            self.robot.disable()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            if all_disabled(issued):
                return
            # Once sent, still verify the outcome if the browser disconnects.
            time.sleep(TICK)
        raise PlanningError("未收到全部驱动器的失能确认，请检查实时状态")

    def close(self):
        self.robot.disconnect()


def release_old_controller():
    """Transfer PiPER ownership only after the user clicks Execute."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:8767/api/status", timeout=.7) as response:
            old = json.load(response)
        if old.get("armed") or old.get("task_reserved") or old.get("taking_over") or old.get("job", {}).get("status") in ("running", "pending"):
            raise PlanningError("旧 PiPER 工作台仍在控制机械臂，请先结束那里的控制")
    except (urllib.error.URLError, TimeoutError):
        pass
    result = subprocess.run(["systemctl", "--user", "stop", "piperlab-workbench.service"], capture_output=True, timeout=4.)
    if result.returncode and b"not loaded" not in result.stderr:
        raise PlanningError("无法释放旧 PiPER 控制器："+result.stderr.decode(errors="replace"))


def tracking_errors(arm, row, sent):
    """Pair each joint's kernel RX timestamp with the last dispatched setpoint."""
    measured = row["joints_deg"]
    stamps = row.get("joint_sample_ns", ())
    if len(stamps) != len(measured) or not all(isinstance(stamp, int) for stamp in stamps):
        raise StaleFeedback("关节反馈缺少可对齐的时间戳")
    errors = []
    for index, (angle, stamp) in enumerate(zip(measured, stamps, strict=True), 1):
        target = next((q for issued, q in reversed(sent) if issued <= stamp), None)
        if target is None:
            raise StaleFeedback(f"J{index} 反馈时间超出已下发指令记录")
        commanded = target[index-1]
        error = abs(zero_boundary_feedback(arm, index, angle) - zero_boundary_feedback(arm, index, commanded))
        errors.append(error)
    return errors


class MotionExecutor:
    def __init__(self, feedback, config, notify, session_factory=SDKSession):
        self.feedback, self.config, self.notify = feedback, config, notify
        self.session_factory = session_factory
        self.cancel = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.owner = None
        self.process = None
        self.last_notice = 0.

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, request, result, owner):
        with self.lock:
            if self.running:
                raise PlanningError("已有执行任务")
            check_snapshot(self.feedback.snapshot(), request["rows"], request["arm"])
            self.cancel.clear(); self.owner = owner
            target = self._launch_worker if self.session_factory is SDKSession else self._run
            self.thread = threading.Thread(target=target, args=(request, result), daemon=True, name="TCP-motion")
            self.thread.start()

    def stop(self):
        self.cancel.set()

    def _launch_worker(self, request, plan):
        """Keep visual rendering and geometry loading out of the CAN control process."""
        directory = ROOT/"records/plans"/request["id"]
        directory.mkdir(parents=True, exist_ok=True)
        data = {"request": request, "plan": plan, "config": self.config, "parent_pid": os.getpid()}
        (directory/"execution-input.json").write_text(json.dumps(data, ensure_ascii=False))
        heartbeat = directory/"parent.heartbeat"
        heartbeat.touch()
        last_status = None
        try:
            with (directory/"controller.log").open("w") as logfile:
                environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                self.process = subprocess.Popen([sys.executable, "-m", "vrser.hardware.motion_driver", "--worker", str(directory)],
                                                cwd=ROOT, stdout=logfile, stderr=logfile, env=environment)
                while self.process.poll() is None:
                    heartbeat.touch()
                    if self.cancel.is_set():
                        (directory/"cancel.flag").touch()
                    try:
                        notice = json.loads((directory/"execution-status.json").read_text())
                        if notice != last_status:
                            self.notify(notice["message"], notice["state"]); last_status = notice
                    except (OSError, ValueError):
                        pass
                    if self.cancel.is_set():
                        time.sleep(.05)
                    else:
                        self.cancel.wait(.05)
                outcome_path = directory/"execution.json"
                if outcome_path.exists():
                    outcome = json.loads(outcome_path.read_text())
                    if outcome["status"] == "succeeded":
                        self.notify("双臂回0完成" if plan.get("stages") is not None else "实测已到位 · 执行完成", "done")
                    else:
                        self.notify(outcome.get("error", "执行中止"), "error")
                else:
                    self.notify("控制进程退出，请查看 controller.log", "error")
        except Exception as exc:
            self.notify(str(exc), "error")
        finally:
            self.process = None
            self.owner = None

    def _settled_start(self, request, settle_s=START_SETTLE):
        arm = request["arm"]
        grip_tol = float(request.get("gripper_tolerance_m", .002))
        other_grip_tol = float(request.get("other_gripper_tolerance_m", .002))
        settle_ns = int(max(0., float(settle_s)) * 1e9)
        began = time.monotonic()
        origin = first_stamp = None
        while time.monotonic() - began < 2.:
            if self.cancel.is_set():
                raise PlanningError("执行已取消")
            rows = self.feedback.motion_snapshot()
            try:
                check_snapshot(rows, request["rows"], arm, gripper_tolerance_m=grip_tol,
                               other_gripper_tolerance_m=other_grip_tol)
            except StaleFeedback:
                origin = first_stamp = None
            else:
                joints = np.asarray(rows[arm]["joints_deg"])
                stamp = min(rows[arm]["joint_sample_ns"])
                if origin is None or np.max(np.abs(joints - origin)) > START_DRIFT_DEG:
                    origin, first_stamp = joints, stamp
                elif stamp - first_stamp >= settle_ns:
                    return rows
            self.cancel.wait(TICK)
        raise PlanningError(f"未收到持续 {int(round(settle_s*1000))} ms 的停稳反馈，请重新规划")

    def _wait_sdk_ready(self, session, timeout=.35):
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if self.cancel.is_set():
                raise PlanningError("执行已取消")
            try:
                session.status()
                return
            except PlanningError:
                self.cancel.wait(TICK)
        session.status()

    def _stream(self, session, arm, rows, scene, trajectory, log, gripper_tolerance_m=.002, other_gripper_tolerance_m=.002):
        monitor = LiveSceneMonitor(self.feedback, scene, arm)
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            # Flush pending garbage before starting the 20 ms CAN clock, then suppress
            # stop-the-world Gen-2 cyclic GC pauses (~45-55 ms) during real-time streaming.
            gc.collect()
            gc.disable()
        try:
            with monitor:
                return self._stream_setpoints(session, arm, rows, monitor, trajectory, log,
                                              gripper_tolerance_m=gripper_tolerance_m,
                                              other_gripper_tolerance_m=other_gripper_tolerance_m)
        finally:
            if gc_was_enabled:
                gc.enable()
            log.setdefault("max_cycle_stage_ms", {})["collision"] = monitor.max_check_ms

    def _stream_setpoints(self, session, arm, rows, monitor, trajectory, log, gripper_tolerance_m=.002, other_gripper_tolerance_m=.002):
        other = "nero" if arm == "piper" else "piper"
        started = previous = last_dispatch = time.monotonic()
        sent = deque([(0, trajectory.position(0.))], maxlen=16)
        elapsed = 0.
        last_notice = 0.
        final_sent_at = stable_since = None
        pending_feedback = None
        goal = np.asarray(trajectory.position(trajectory.duration_s))
        timing = log["max_cycle_stage_ms"] = {}

        def record_stage(name, since):
            now = time.monotonic()
            timing[name] = max(timing.get(name, 0.), (now - since) * 1000.)
            return now

        def check_dispatch_gap(now, phase):
            gap_ms = (now - last_dispatch) * 1000.
            if gap_ms <= MAX_DISPATCH_GAP * 1000.:
                return
            log["dispatch_timeout"] = {"gap_ms": gap_ms, "phase": phase, "pending_feedback": pending_feedback}
            if pending_feedback:
                raise StaleFeedback(f"等待 CAN 反馈超过下发窗口：{pending_feedback}")
            raise PlanningError(f"CAN 下发间隔 {gap_ms:.1f} ms 超过 75 ms")

        while True:
            if self.cancel.is_set():
                raise PlanningError("已停止下发轨迹")
            last_collision_sample = monitor.check()
            now = time.monotonic()
            if final_sent_at is None:
                check_dispatch_gap(now, "before_feedback")
            elif now - previous > MAX_DISPATCH_GAP:
                stable_since = None
            try:
                feedback = self.feedback.motion_snapshot()
                check_snapshot(feedback)
                measured = feedback[arm]
                errors = tracking_errors(arm, measured, sent)
            except StaleFeedback as exc:
                # Freeze path time while waiting for a complete packet, as in PiperLab.
                pending_feedback = str(exc)
                stable_since = None
                if final_sent_at is None:
                    check_dispatch_gap(time.monotonic(), "feedback_wait")
                elif time.monotonic() - final_sent_at >= 2.:
                    raise
                reference = last_dispatch if final_sent_at is None else previous
                remaining = max(.001, MAX_DISPATCH_GAP - (time.monotonic() - reference))
                self.cancel.wait(min(.005, remaining))
                continue
            pending_feedback = None
            feedback_done = record_stage("feedback", now)
            if np.max(np.abs(np.asarray(feedback[other]["joints_deg"]) - rows[other]["joints_deg"])) > .4:
                raise LiveCollision("另一机械臂的位置已变化，停止执行")
            for a in (arm, other):
                tol = float(gripper_tolerance_m) if a == arm else float(other_gripper_tolerance_m)
                if abs(feedback[a]["gripper"]["model_width_m"] - rows[a]["gripper"]["model_width_m"]) > tol:
                    raise LiveCollision("夹爪开度变化，停止执行")
            session.status()
            record_stage("device_status", feedback_done)
            peak = max(errors)
            if peak >= log.get("tracking_peak_deg", -1.):
                log.update(tracking_peak_deg=peak, tracking_peak_joint=errors.index(peak)+1)
            if peak > TRACKING_TOLERANCE_DEG:
                raise PlanningError(f"J{errors.index(peak)+1} 相对已下发目标偏差 {peak:.2f}°，超过 {TRACKING_TOLERANCE_DEG:g}°，已停止下发")
            actual = np.asarray(measured["joints_deg"])
            if final_sent_at is None:
                elapsed = min(trajectory.duration_s, elapsed + min(now - previous, 2.0 * TICK))
                target = trajectory.position(elapsed)
                if self.cancel.is_set():
                    raise PlanningError("已停止下发轨迹")
                monitor.check()
                dispatch_started = time.monotonic()
                check_dispatch_gap(dispatch_started, "before_send")
                session.dispatch(np.radians(target))
                dispatch_done = record_stage("send", dispatch_started)
                sent.append((time.time_ns(), target))
                log["setpoints_sent"] += 1
                log["max_dispatch_gap_ms"] = max(log.get("max_dispatch_gap_ms", 0.), (dispatch_done-last_dispatch)*1000.)
                check_dispatch_gap(dispatch_done, "after_send")
                last_dispatch = dispatch_done
                if elapsed >= trajectory.duration_s:
                    final_sent_at = dispatch_done
            else:
                stamp = min(measured["joint_sample_ns"])
                if stamp >= sent[-1][0] and np.max(np.abs(actual-goal)) <= ARRIVAL_TOLERANCE_DEG:
                    if stable_since is None:
                        stable_since = stamp
                    elif stamp - stable_since >= ARRIVAL_DWELL_NS and last_collision_sample >= final_sent_at:
                        return feedback
                else:
                    stable_since = None
                if now - final_sent_at > 2.:
                    raise PlanningError("已发完轨迹，实测未在 1° 容差内稳定到位")
            if now - last_notice >= .2:
                if hasattr(trajectory, "progress"):
                    seg_label, seg_pct = trajectory.progress(elapsed)
                    prefix = f"{seg_label} · " if seg_label else ""
                    self.notify(f"{prefix}连续轨迹 {seg_pct:.0f}% · 跟踪偏差 {peak:.2f}°", "running")
                else:
                    progress = 100. * elapsed / trajectory.duration_s
                    self.notify(f"连续轨迹 {progress:.0f}% · 跟踪偏差 {peak:.2f}°", "running")
                log["samples"].append({"elapsed_s": now-started, "raw_deg": actual.tolist(), "tracking_error_deg": peak})
                last_notice = now
            previous = now
            self.cancel.wait(max(0., previous + TICK - time.monotonic()))

    def _run_stage(self, request, plan, log, *, scene=None, settle_s=START_SETTLE):
        arm = request["arm"]
        session = None
        try:
            self.notify(f"{arm.upper()} · 等待关节停稳并复核轨迹…", "running")
            if scene is None:
                scene = PlanningScene(request["calibration"], request["rows"], arm)
            rows = self._settled_start(request, settle_s=settle_s)
            raw = np.radians(rows[arm]["joints_deg"])
            low = np.asarray(plan["lower_raw_rad"])
            high = np.asarray(plan["upper_raw_rad"])
            start = bounded_joint_start(arm, raw, low, high)
            scene.arm = arm
            for a in rows:
                scene.rows[a] = rows[a]
                if a != arm:
                    scene.fixed[a] = scene.frames(a, np.radians(rows[a]["joints_deg"]))
            if not scene.edge(raw, start):
                raise PlanningError("接管起点复查失败：" + scene.last_reason)

            raw_segments = plan.get("segments")
            if raw_segments:
                built = []
                seg_meta = []
                prev_end = start
                for seg_idx, seg in enumerate(raw_segments):
                    path = np.asarray(seg["waypoints_raw_rad"], dtype=float).copy()
                    if len(path) < 2:
                        continue
                    if seg_idx == 0:
                        path[0] = start
                    elif not np.allclose(prev_end, path[0], atol=1e-6):
                        if not scene.edge(prev_end, path[0]):
                            raise PlanningError("段间衔接复查失败：" + scene.last_reason)
                        path[0] = prev_end
                    if np.any(path < low) or np.any(path > high):
                        raise PlanningError("轨迹包含超出关节限位的目标")
                    seg_traj = build_joint_trajectory(path, seg["speed_percent"])
                    if not seg_traj.duration_s:
                        prev_end = path[-1]
                        continue
                    # Planned segments were already verified at fine EDGE_STEP by the planner;
                    # re-verify against the live scene at 2.5 deg resolution to avoid multi-second pauses after gripper actions.
                    validate_joint_trajectory(scene, seg_traj, max_step_deg=2.5)
                    built.append((seg.get("label"), seg_traj))
                    seg_meta.append(seg)
                    prev_end = path[-1]
                # Try smooth C2 corner blending between chained segments; automatically fall back to tighter/zero blend if needed.
                if len(built) <= 1:
                    trajectory = ChainedTrajectory(built, blend_s=0.0)
                else:
                    base_blends = []
                    for k in range(1, len(built)):
                        lbl = str(built[k][0] or "")
                        # Use tighter corner blend before precision linear approach/descend, wider blend on airborne transitions.
                        tight = any(word in lbl for word in ("下降", "前伸", "下探", "下爪"))
                        base_blends.append(0.30 if tight else 0.70)
                    trajectory = None
                    for scale in (1.0, 0.5, 0.0):
                        cand = ChainedTrajectory(built, blend_s=[b * scale for b in base_blends])
                        if scale == 0.0:
                            trajectory = cand
                            break
                        ok = True
                        for stamp in cand.blend_sample_times():
                            q = np.radians(cand.position(stamp))
                            if np.any(q < low - 1e-6) or np.any(q > high + 1e-6) or not scene.valid(q):
                                ok = False
                                break
                        if ok:
                            trajectory = cand
                            break
                if not trajectory or not trajectory.duration_s:
                    raise PlanningError("已到达目标，请重新规划")
            else:
                path = np.asarray(plan["waypoints_raw_rad"], dtype=float).copy()
                path[0] = start
                if np.any(path < low) or np.any(path > high):
                    raise PlanningError("轨迹包含超出关节限位的目标")
                trajectory = build_joint_trajectory(path, plan["speed_percent"])
                if not trajectory.duration_s:
                    raise PlanningError("已到达目标，请重新规划")
                if len(path) == 2:
                    if not scene.edge(*path):
                        raise PlanningError("实测起点的直达路径受阻：" + scene.last_reason)
                else:
                    validate_joint_trajectory(scene, trajectory, max_step_deg=0.6)
            if self.cancel.is_set():
                raise PlanningError("执行已取消")
            if arm == "piper" and self.session_factory is SDKSession:
                release_old_controller()
            session = self.session_factory(arm, self.config, low, high, start)
            grip_tol = float(request.get("gripper_tolerance_m", .002))
            other_grip_tol = float(request.get("other_gripper_tolerance_m", .002))
            if self.session_factory is SDKSession:
                self._wait_sdk_ready(session, timeout=.35)
            else:
                self.cancel.wait(.05)
            current = self.feedback.motion_snapshot()
            check_snapshot(current, rows, arm, gripper_tolerance_m=grip_tol, other_gripper_tolerance_m=other_grip_tol)
            if self.cancel.is_set():
                raise PlanningError("执行已取消")
            latest = np.radians(current[arm]["joints_deg"])
            if np.max(np.abs(latest - raw)) > math.radians(START_DRIFT_DEG):
                raise PlanningError("复核期间关节位置变化超过 0.12°，请重新规划")
            if self.session_factory is SDKSession:
                session.status()
                session.authorized = True
            else:
                session.takeover(start, self.cancel)
            current = self.feedback.motion_snapshot()
            check_snapshot(current, rows, arm, gripper_tolerance_m=grip_tol, other_gripper_tolerance_m=other_grip_tol)
            at_start = bounded_joint_start(arm, np.radians(current[arm]["joints_deg"]), low, high)
            if np.max(np.abs(at_start - start)) > math.radians(START_DRIFT_DEG):
                raise PlanningError("接管后关节起点变化超过 0.12°，请重新规划")
            rows = self._stream(session, arm, rows, scene, trajectory, log,
                                gripper_tolerance_m=grip_tol, other_gripper_tolerance_m=other_grip_tol)
            log.update(status="succeeded", tx_count=session.tx_count)
            return rows
        except Exception as exc:
            log.update(status="stopped", error=str(exc))
            if session is not None:
                log["tx_count"] = session.tx_count
                log["last_target_raw_rad"] = session.target.tolist() if hasattr(session, "target") else None
                # Normal aborts stop the setpoint stream, leaving the last small step in force.
                if isinstance(exc, LiveCollision) and getattr(session, "authorized", False):
                    try:
                        session.emergency_stop()
                        log["electronic_stop_issued"] = True
                    except Exception as stop_error:
                        log["stop_error"] = str(stop_error)
            raise
        finally:
            if session is not None:
                session.close()

    def _run(self, request, plan, output_dir=None):
        target_dir = Path(output_dir) if output_dir is not None else (ROOT/"records/plans"/request["id"])
        log = {"arm":request["arm"], "started_at":time.time(), "plan_id":request["id"], "status":"running",
               "execution_mode":EXECUTION_MODE, "samples":[], "setpoints_sent":0, "electronic_stop_issued":False}
        try:
            (ROOT/"records").mkdir(parents=True, exist_ok=True)
            with (ROOT/"records/motion.lock").open("a") as lockfile:
                fcntl.flock(lockfile, fcntl.LOCK_EX|fcntl.LOCK_NB)
                if plan.get("execution_mode") != EXECUTION_MODE:
                    raise PlanningError("旧规划不适用于连续下发，请重新规划")
                actual = None
                stages = plan.get("stages")
                if stages is None:
                    actual = self._run_stage(request, plan, log)
                else:
                    log["stages"] = []
                    moved = set()
                    for stage in stages:
                        arm = stage["arm"]
                        stage_rows = {**stage["rows"]}
                        for completed in moved:
                            stage_rows[completed] = actual[completed]
                        log["arm"] = arm
                        trace = {"arm":arm, "samples":[], "setpoints_sent":0, "electronic_stop_issued":False}
                        log["stages"].append(trace)
                        try:
                            actual = self._run_stage({**request, "arm":arm, "rows":stage_rows}, stage["plan"], trace)
                        finally:
                            log["setpoints_sent"] += trace["setpoints_sent"]
                            log["electronic_stop_issued"] = trace["electronic_stop_issued"]
                        moved.add(arm)
                log.update(status="succeeded", final_rows=actual)
            self.notify("双臂回0完成" if plan.get("stages") is not None else "实测已到位 · 执行完成", "done")
        except Exception as exc:
            log.update(status="stopped", error=str(exc), feedback_at_stop=self.feedback.motion_snapshot())
            self.notify(str(exc), "error")
        finally:
            log["ended_at"] = time.time()
            target_dir.mkdir(parents=True, exist_ok=True)
            temp = target_dir/"execution.json.tmp"
            temp.write_text(json.dumps(log, ensure_ascii=False, indent=2))
            temp.replace(target_dir/"execution.json")
            self.owner = None


class WorkerCancel:
    """Poll parent heartbeat and cancel flag off the 20 ms CAN dispatch thread."""

    def __init__(self, directory, parent_pid, stopped, poll_s=0.025):
        self.directory = Path(directory)
        self.heartbeat = self.directory / "parent.heartbeat"
        self.cancel_flag = self.directory / "cancel.flag"
        self.parent_pid = parent_pid
        self.stopped = stopped
        self.poll_s = float(poll_s)
        self._done = threading.Event()
        self._poll_once()
        self._thread = threading.Thread(target=self._watch, daemon=True, name="worker-cancel-watch")
        self._thread.start()

    def _poll_once(self):
        if self.stopped.is_set() or os.getppid() != self.parent_pid or self.cancel_flag.exists():
            self.stopped.set()
            return True
        try:
            dead = time.time() - self.heartbeat.stat().st_mtime > 1.5
        except OSError:
            dead = True
        if dead:
            self.stopped.set()
            return True
        return False

    def _watch(self):
        while not self._done.is_set() and not self.stopped.is_set():
            if self._poll_once():
                return
            self._done.wait(self.poll_s)

    def is_set(self):
        return self.stopped.is_set()

    def wait(self, seconds):
        if seconds <= 0.:
            return self.stopped.is_set()
        return self.stopped.wait(seconds)

    def close(self):
        self._done.set()
        self._thread.join(timeout=.5)


class AsyncStatusWriter:
    """Coalesce execution-status.json writes off the 20 ms CAN dispatch thread."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._pending = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="worker-status-io")
        self._thread.start()

    def _write(self, message, state):
        temp = self.directory / "execution-status.tmp"
        temp.write_text(json.dumps({"message": message, "state": state}, ensure_ascii=False))
        temp.replace(self.directory / "execution-status.json")

    def _run(self):
        while True:
            self._wake.wait(.25)
            self._wake.clear()
            with self._lock:
                item = self._pending
                self._pending = None
                done = self._closed
            if item is not None:
                try:
                    self._write(*item)
                except OSError:
                    pass
            if done:
                return

    def __call__(self, message, state):
        with self._lock:
            self._pending = (message, state)
        self._wake.set()

    def close(self):
        with self._lock:
            self._closed = True
        self._wake.set()
        self._thread.join(timeout=1.)


def open_motion_feedback(feedback_cls, root, config):
    """Open receive-only feedback with flange pose decoding disabled when supported."""
    try:
        return feedback_cls(root, config, include_poses=False)
    except TypeError:
        return feedback_cls(root, config)


def worker_main(directory):
    import signal
    import ctypes
    from vrser.hardware.bridge import Feedback
    directory = Path(directory)
    data = json.loads((directory/"execution-input.json").read_text())
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_:stopped.set())
    try:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # Parent death requests a controlled stop.
    except Exception:
        pass
    cancel = WorkerCancel(directory, data["parent_pid"], stopped)
    notify = AsyncStatusWriter(directory)
    feedback = open_motion_feedback(Feedback, ROOT, data["config"])
    executor = MotionExecutor(feedback, data["config"], notify)
    executor.cancel = cancel
    try:
        stopped.wait(.3)
        executor._run(data["request"], data["plan"], output_dir=directory)
    finally:
        feedback.close()
        cancel.close()
        notify.close()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    worker_main(sys.argv[2])
