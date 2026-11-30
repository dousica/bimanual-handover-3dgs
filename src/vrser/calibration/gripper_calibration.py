"""Guarded AGX gripper calibration control and persistence (PiPER & NERO).

Strictly isolates gripper CAN frames (0x159, 0x477 enquiry=4, 0x47D range config).
All arm motion/enable/joint CAN frames are unconditionally blocked.
"""
from copy import deepcopy
import fcntl
import json
import math
from pathlib import Path
import socket
import struct
import time
import uuid

import numpy as np

from vrser.hardware.can_reader import RobotPose

from vrser.paths import PROJECT_ROOT as ROOT, config_file
ARMS = ("piper", "nero")
WIDTH_CAL_PATH = config_file(ROOT, "gripper_calibration.json")
FORCE_CAL_PATH = ROOT / "records/gripper-force-calibration.json"

MAX_CMD_WIDTH_MM = 105.0
MAX_CMD_FORCE_N = 2.0
DEFAULT_SPEED_MM_S = 35.0
MIN_SPEED_MM_S = 5.0
MAX_SPEED_MM_S = 150.0
RAMP_TICK_S = 0.04
VALID_RANGES_MM = (70, 100)

DEFAULT_FORCE_THRESHOLDS = {
    "release_max_n": 0.15,
    "grasp_min_n": 0.50,
    "min_object_width_mm": 3.0,
    "dwell_ms": 250,
}


class GripperError(ValueError):
    pass


def validate_gripper_frame(ident, data):
    """Allow ONLY bounded AGX gripper control/config frames; reject all arm frames."""
    if len(data) != 8:
        raise GripperError("夹爪 CAN 帧长度必须为 8 字节")
    if ident == 0x159:
        width_um, force_mn, status_code, set_zero = struct.unpack(">ihBB", data)
        if set_zero not in (0x00, 0xAE):
            raise GripperError(f"非法的夹爪零位标志 0x{set_zero:02x}")
        if set_zero == 0xAE:
            if width_um != 0 or force_mn != 0 or status_code != 0:
                raise GripperError("夹爪零位标定帧不得同时携带运动指令")
            return
        if status_code not in (0x00, 0x01, 0x02, 0x03):
            raise GripperError(f"只允许行程模式夹爪指令，拒绝状态码 0x{status_code:02x}")
        if not 0 <= width_um <= round(MAX_CMD_WIDTH_MM * 1000):
            raise GripperError(f"夹爪开度指令 {width_um / 1000:.1f} mm 超出安全上限 [0, {MAX_CMD_WIDTH_MM:g}] mm")
        if not 0 <= force_mn <= round(MAX_CMD_FORCE_N * 1000):
            raise GripperError(f"夹爪力矩指令 {force_mn / 1000:.2f} N 超出安全上限 [0, {MAX_CMD_FORCE_N:g}] N")
        return
    if ident == 0x477:
        if data not in (b"\x04\x00\x00\x00\x00\x00\x00\x00", b"\x04\x00\x00\x00\x03\x00\x00\x00"):
            raise GripperError("0x477 仅允许查询夹爪示教器/行程参数 (0x04)")
        return
    if ident == 0x47D:
        teach_per, max_range_mm, friction = data[0], data[1], data[2]
        if teach_per != 100 or max_range_mm not in VALID_RANGES_MM or not 1 <= friction <= 10 or any(data[3:]):
            raise GripperError(f"非法的夹爪行程配置：{teach_per}%, {max_range_mm} mm, friction={friction}")
        return
    raise GripperError(f"禁止发送非夹爪 CAN 帧 0x{ident:x}")


class GripperSDKSession:
    """Short-lived, whitelisted pyAgxArm effector session. Never moves arm joints."""

    def __init__(self, arm, config):
        if arm not in ARMS:
            raise GripperError(f"未知机械臂：{arm}")
        from pyAgxArm import AgxArmFactory, NeroFW, PiperFW, create_agx_arm_config

        self.arm = arm
        self.resolver = RobotPose(adapter_serial=config["adapters"][arm], joint_count=6 if arm == "piper" else 7)
        self.channel = self.resolver._resolve_interface()
        self.interface_index = socket.if_nametoindex(self.channel)
        profile = PiperFW.V189 if arm == "piper" else NeroFW.V121
        self.robot = AgxArmFactory.create_arm(
            create_agx_arm_config(
                robot=arm,
                firmeware_version=profile,
                interface="socketcan",
                channel=self.channel,
            )
        )
        self.effector = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.tx_count = 0

        def block_arm_tx(msg):
            raise GripperError(f"夹爪标定会话禁止发送机械臂控制消息：{type(msg).__name__}")

        original_effector_send = self.effector._send_msg

        def guarded_effector_send(msg):
            packet = self.effector._parser.pack(msg)
            if packet is None:
                raise GripperError("SDK 产生无法打包的夹爪消息")
            validate_gripper_frame(packet.arbitration_id, bytes(packet.data))
            try:
                current_index = socket.if_nametoindex(self.channel)
            except OSError as exc:
                raise GripperError("USB-CAN 接口已断开") from exc
            if current_index != self.interface_index:
                raise GripperError("USB-CAN 接口发生变化，停止发送")
            self.tx_count += 1
            original_effector_send(msg)

        self.robot._send_msg = block_arm_tx
        self.effector._send_msg = guarded_effector_send
        self.robot.connect()

    def query_range(self, timeout=1.2):
        res = self.effector.get_gripper_teaching_pendant_param(timeout=timeout, min_interval=0.0)
        if res is None:
            raise GripperError("未收到夹爪行程参数反馈（请检查 CAN 与夹爪供电）")
        return {
            "teaching_range_per": int(res.msg.teaching_range_per),
            "max_range_mm": round(float(res.msg.max_range_config) * 1000.0, 1),
            "teaching_friction": int(res.msg.teaching_friction),
        }

    def set_range(self, max_range_mm, timeout=1.5):
        mm = int(round(float(max_range_mm)))
        if mm not in VALID_RANGES_MM:
            raise GripperError("最大行程仅支持 70 mm 或 100 mm")
        ok = self.effector.set_gripper_teaching_pendant_param(
            teaching_range_per=100,
            max_range_config=mm / 1000.0,
            teaching_friction=1,
            timeout=timeout,
        )
        if not ok:
            raise GripperError(f"写入 {mm} mm 行程未收到设备确认")
        return {"max_range_mm": mm, "tx_count": self.tx_count}

    def disable(self):
        self.effector.disable_gripper()
        time.sleep(0.08)
        self.effector.disable_gripper()
        return {"disabled": True, "tx_count": self.tx_count}

    def calibrate_zero(self, timeout=1.5):
        ok = self.effector.calibrate_gripper(timeout=timeout)
        if not ok:
            raise GripperError("夹爪零点写入未收到 ACK 确认（请先点击失能夹爪并捏紧闭合后再试）")
        return {"zeroed": True, "tx_count": self.tx_count}

    def _read_status(self, timeout=0.5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            gs = self.effector.get_gripper_status()
            if gs is not None and gs.msg.mode == "width":
                return {
                    "raw_width_mm": float(gs.msg.value) * 1000.0,
                    "force_n": float(gs.msg.force),
                    "timestamp": float(gs.timestamp),
                }
            time.sleep(0.02)
        return None

    def _read_current_width_mm(self, timeout=0.5):
        st = self._read_status(timeout=timeout)
        return st["raw_width_mm"] if st is not None else None

    def move(self, width_mm, force_n, *, speed_mm_s=DEFAULT_SPEED_MM_S, start_width_mm=None, tick_s=RAMP_TICK_S, cancel=None):
        width_mm = float(width_mm)
        force_n = float(force_n)
        speed_mm_s = float(speed_mm_s)
        if not math.isfinite(width_mm) or not 0.0 <= width_mm <= MAX_CMD_WIDTH_MM:
            raise GripperError(f"目标开度须在 0 ~ {MAX_CMD_WIDTH_MM:g} mm 之间")
        if not math.isfinite(force_n) or not 0.1 <= force_n <= MAX_CMD_FORCE_N:
            raise GripperError(f"目标夹持力须在 0.1 ~ {MAX_CMD_FORCE_N:g} N 之间")
        if not math.isfinite(speed_mm_s) or not MIN_SPEED_MM_S <= speed_mm_s <= MAX_SPEED_MM_S:
            raise GripperError(f"开合速度须在 {MIN_SPEED_MM_S:g} ~ {MAX_SPEED_MM_S:g} mm/s 之间")

        if start_width_mm is None:
            start_width_mm = self._read_current_width_mm()
        if start_width_mm is None:
            self.effector.move_gripper_m(value=width_mm / 1000.0, force=force_n)
            return {"width_mm": width_mm, "force_n": force_n, "speed_mm_s": speed_mm_s, "steps": 1, "tx_count": self.tx_count}

        start_width_mm = float(np.clip(start_width_mm, 0.0, MAX_CMD_WIDTH_MM))
        delta = width_mm - start_width_mm
        if abs(delta) <= 0.5:
            self.effector.move_gripper_m(value=width_mm / 1000.0, force=force_n)
            return {"width_mm": width_mm, "force_n": force_n, "speed_mm_s": speed_mm_s, "steps": 1, "tx_count": self.tx_count}

        duration_s = abs(delta) / speed_mm_s
        steps = max(1, math.ceil(duration_s / tick_s))
        started = time.monotonic()
        for step in range(1, steps + 1):
            if cancel is not None and cancel.is_set():
                raise GripperError("夹爪动作已取消")
            frac = step / steps
            cmd_mm = start_width_mm + delta * frac
            self.effector.move_gripper_m(value=cmd_mm / 1000.0, force=force_n)
            if step < steps:
                target_t = started + step * (duration_s / steps)
                remaining = target_t - time.monotonic()
                if remaining > 0:
                    if cancel is not None and cancel.wait(remaining):
                        raise GripperError("夹爪动作已取消")
                    elif cancel is None:
                        time.sleep(remaining)
        return {
            "width_mm": width_mm,
            "start_width_mm": round(start_width_mm, 2),
            "force_n": force_n,
            "speed_mm_s": speed_mm_s,
            "duration_s": round(duration_s, 2),
            "steps": steps,
            "tx_count": self.tx_count,
        }

    def open_and_verify(
        self,
        actual_width_mm,
        *,
        force_n=0.8,
        speed_mm_s=DEFAULT_SPEED_MM_S,
        release_max_n=0.15,
        width_points_mm=None,
        start_width_mm=None,
        tick_s=RAMP_TICK_S,
        settle_timeout_s=1.5,
        settle_dwell_s=0.08,
        settle_drift_mm=0.4,
        cancel=None,
    ):
        """Smoothly open to physical width, wait until jaw motion settles, and confirm release force."""
        target_raw_mm = actual_to_raw_width_mm(actual_width_mm, width_points_mm)
        res = self.move(
            target_raw_mm, force_n, speed_mm_s=speed_mm_s,
            start_width_mm=start_width_mm, tick_s=tick_s, cancel=cancel,
        )
        deadline = time.monotonic() + float(settle_timeout_s)
        dwell_s = max(0.0, float(settle_dwell_s))
        drift_mm = max(0.05, float(settle_drift_mm))
        force_cap = max(float(release_max_n), 0.25)
        last = None
        stable_ref_mm = None
        stable_since = None
        stable_samples = 0
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                raise GripperError("夹爪张开已取消")
            st = self._read_status(timeout=0.15)
            if st is not None:
                last = st
                now = time.monotonic()
                raw_mm = st["raw_width_mm"]
                actual = interpolate_width_mm(raw_mm, width_points_mm)
                if abs(raw_mm - target_raw_mm) <= 5.0 and abs(st["force_n"]) <= force_cap:
                    if stable_ref_mm is None or abs(raw_mm - stable_ref_mm) > drift_mm:
                        stable_ref_mm = raw_mm
                        stable_since = now
                        stable_samples = 1
                    else:
                        stable_samples += 1
                    if dwell_s <= 0.0 or (stable_samples >= 2 and now - stable_since >= dwell_s):
                        return {
                            **res,
                            "opened": True,
                            "raw_width_mm": round(raw_mm, 2),
                            "actual_width_mm": round(actual, 2),
                            "force_n": round(st["force_n"], 4),
                        }
                else:
                    stable_ref_mm = None
                    stable_since = None
                    stable_samples = 0
            if cancel is not None:
                if cancel.wait(0.03):
                    raise GripperError("夹爪张开已取消")
            else:
                time.sleep(0.03)
        if last is None:
            raise GripperError("张爪后未收到夹爪反馈")
        return {
            **res,
            "opened": True,
            "raw_width_mm": round(last["raw_width_mm"], 2),
            "actual_width_mm": round(interpolate_width_mm(last["raw_width_mm"], width_points_mm), 2),
            "force_n": round(last["force_n"], 4),
        }

    def close_until_force(
        self,
        *,
        force_limit_n=0.9,
        grasp_min_n=0.50,
        dwell_s=1.0,
        speed_mm_s=30.0,
        min_object_width_mm=3.0,
        width_points_mm=None,
        start_width_mm=None,
        tick_s=RAMP_TICK_S,
        cancel=None,
        on_progress=None,
    ):
        """Force-controlled adaptive close: no fixed endpoint.

        Smoothly closes toward 0 mm until |force| >= grasp_min_n continuously for dwell_s,
        then locks the commanded setpoint to hold that force steadily. Aborts on empty close.
        """
        force_limit_n = float(force_limit_n)
        grasp_min_n = float(grasp_min_n)
        dwell_s = float(dwell_s)
        speed_mm_s = float(speed_mm_s)
        min_object_width_mm = float(min_object_width_mm)
        if not (0.2 <= force_limit_n <= MAX_CMD_FORCE_N):
            raise GripperError(f"夹持指令力矩须在 0.2 ~ {MAX_CMD_FORCE_N:g} N 之间")
        if not (0.1 <= grasp_min_n <= force_limit_n + 0.05):
            raise GripperError("夹紧判定阈值不能高于夹持指令力矩")
        if not (0.1 <= dwell_s <= 5.0):
            raise GripperError("稳态保持时间须在 0.1 ~ 5.0 s 之间")
        if not (MIN_SPEED_MM_S <= speed_mm_s <= MAX_SPEED_MM_S):
            raise GripperError(f"闭爪速度须在 {MIN_SPEED_MM_S:g} ~ {MAX_SPEED_MM_S:g} mm/s 之间")

        if start_width_mm is None:
            st0 = self._read_status(timeout=0.6)
            if st0 is None:
                raise GripperError("未收到夹爪初始反馈，无法开始力控闭爪")
            start_width_mm = st0["raw_width_mm"]
        cmd_mm = float(np.clip(start_width_mm, 0.0, MAX_CMD_WIDTH_MM))
        step_mm = speed_mm_s * tick_s
        max_duration_s = (cmd_mm / speed_mm_s) + dwell_s + 3.5
        started = time.monotonic()
        locked_cmd_mm = None
        hold_since = None
        at_zero_since = None
        last_report = 0.0

        while True:
            now = time.monotonic()
            if cancel is not None and cancel.is_set():
                raise GripperError("力控闭爪已取消")
            if now - started > max_duration_s:
                raise GripperError(f"力控闭爪超时，未在 {dwell_s:.1f} s 内稳定维持 ≥ {grasp_min_n:.2f} N")

            st = self._read_status(timeout=0.25)
            if st is None:
                raise GripperError("闭爪期间夹爪反馈中断，已停止")
            raw_mm = st["raw_width_mm"]
            actual_mm = interpolate_width_mm(raw_mm, width_points_mm)
            force_n = st["force_n"]
            abs_force = abs(force_n)

            if abs_force >= grasp_min_n:
                if locked_cmd_mm is None:
                    locked_cmd_mm = cmd_mm
                    hold_since = now
                held_s = now - hold_since
                # Keep commanding the locked setpoint to maintain steady clamping force without creeping further.
                self.effector.move_gripper_m(value=locked_cmd_mm / 1000.0, force=force_limit_n)
                if held_s >= dwell_s:
                    if actual_mm < min_object_width_mm:
                        raise GripperError(
                            f"空夹到底（内距 {actual_mm:.1f} mm < {min_object_width_mm:g} mm），未夹到物体，已中止抬升"
                        )
                    return {
                        "grasped": True,
                        "locked_cmd_mm": round(locked_cmd_mm, 2),
                        "raw_width_mm": round(raw_mm, 2),
                        "actual_width_mm": round(actual_mm, 2),
                        "force_n": round(force_n, 4),
                        "abs_force_n": round(abs_force, 4),
                        "held_s": round(held_s, 3),
                        "tx_count": self.tx_count,
                    }
                if on_progress and now - last_report >= 0.15:
                    on_progress(
                        f"④ 力控稳态保持中 · 内距 `{actual_mm:.1f} mm` · 夹持力 `{abs_force:.2f} N`（`{held_s:.1f} / {dwell_s:.1f} s`）"
                    )
                    last_report = now
            else:
                locked_cmd_mm = None
                hold_since = None
                cmd_mm = max(0.0, cmd_mm - step_mm)
                self.effector.move_gripper_m(value=cmd_mm / 1000.0, force=force_limit_n)
                if cmd_mm <= 0.01 and actual_mm < min_object_width_mm:
                    if at_zero_since is None:
                        at_zero_since = now
                    elif now - at_zero_since >= 0.6:
                        raise GripperError(
                            f"夹爪已闭合至 0 mm（内距 {actual_mm:.1f} mm）仍未达 {grasp_min_n:.2f} N，未夹到物体"
                        )
                else:
                    at_zero_since = None
                if on_progress and now - last_report >= 0.15:
                    on_progress(
                        f"④ 缓速力控闭爪中 · 内距 `{actual_mm:.1f} mm` · 夹持力 `{abs_force:.2f} / {grasp_min_n:.2f} N`"
                    )
                    last_report = now

            if cancel is not None:
                if cancel.wait(tick_s):
                    raise GripperError("力控闭爪已取消")
            else:
                time.sleep(tick_s)

    def close(self):
        try:
            self.robot.disconnect()
        except Exception:
            pass


def run_locked_gripper_action(arm, config, callback, *, lock_path=ROOT / "records/motion.lock", session_factory=GripperSDKSession):
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GripperError("当前有机械臂运动或使能任务正在占用 CAN 锁，请稍后再试") from exc
        session = session_factory(arm, config)
        try:
            time.sleep(0.12)
            return callback(session)
        finally:
            session.close()


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def validate_width_points(points):
    if not isinstance(points, list) or len(points) < 2:
        raise GripperError("开度标定至少需要 2 组数据点（建议 5~7 组覆盖闭合到最大张开）")
    cleaned = []
    for row in points:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise GripperError("每组标定点必须是 [原始读数mm, 实测内距mm]")
        raw_mm, actual_mm = float(row[0]), float(row[1])
        if not (math.isfinite(raw_mm) and math.isfinite(actual_mm)):
            raise GripperError("标定点包含无效数字")
        if not (-5.0 <= raw_mm <= 130.0 and 0.0 <= actual_mm <= 130.0):
            raise GripperError("标定数值超出合理范围 [0, 130] mm")
        cleaned.append([round(raw_mm, 3), round(actual_mm, 3)])
    cleaned.sort(key=lambda item: item[0])
    for prev, curr in zip(cleaned, cleaned[1:]):
        if curr[0] <= prev[0] + 0.05:
            raise GripperError(f"存在重复或过于接近的原始读数：{prev[0]} mm 与 {curr[0]} mm")
        if curr[1] < prev[1]:
            raise GripperError(f"实测内距必须随原始读数单调不减：{prev} -> {curr}")
    return cleaned


def load_width_calibration(path=WIDTH_CAL_PATH):
    path = Path(path)
    if path.is_file():
        data = json.loads(path.read_text())
    else:
        data = {}
    for arm in ARMS:
        data.setdefault(arm, {"points_mm": None, "status": "uncalibrated"})
    return data


def save_width_calibration(arm, points, *, max_range_mm=None, note="", path=WIDTH_CAL_PATH):
    if arm not in ARMS:
        raise GripperError("未知机械臂")
    cleaned = validate_width_points(points)
    data = load_width_calibration(path)
    entry = dict(data.get(arm, {}))
    entry["points_mm"] = cleaned
    entry["status"] = "physical width calibration"
    entry["updated_at"] = time.time()
    if max_range_mm is not None:
        entry["max_range_mm"] = float(max_range_mm)
    if note:
        entry["note"] = str(note)
    data[arm] = entry
    _atomic_write_json(path, data)
    return data


def interpolate_width_mm(raw_width_mm, points_mm):
    if not points_mm:
        return float(raw_width_mm)
    arr = np.asarray(points_mm, dtype=float)
    return float(np.interp(float(raw_width_mm), arr[:, 0], arr[:, 1]))


def actual_to_raw_width_mm(actual_width_mm, points_mm):
    """Map desired physical inner gap (mm) to raw SDK command width (mm)."""
    if not points_mm:
        return float(np.clip(actual_width_mm, 0.0, MAX_CMD_WIDTH_MM))
    arr = np.asarray(points_mm, dtype=float)
    return float(np.clip(np.interp(float(actual_width_mm), arr[:, 1], arr[:, 0]), 0.0, MAX_CMD_WIDTH_MM))


def load_force_calibration(path=FORCE_CAL_PATH):
    path = Path(path)
    if path.is_file():
        data = json.loads(path.read_text())
    else:
        data = {"schema": "vrser.gripper_force_calibration.v1", "arms": {}}
    arms = data.setdefault("arms", {})
    for arm in ARMS:
        arm_data = arms.setdefault(arm, {})
        thresholds = {**DEFAULT_FORCE_THRESHOLDS, **arm_data.get("thresholds", {})}
        arm_data["thresholds"] = thresholds
        arm_data.setdefault("samples", [])
    return data


def classify_grip_state(abs_force_n, width_mm, thresholds):
    release_max = float(thresholds["release_max_n"])
    grasp_min = float(thresholds["grasp_min_n"])
    min_obj_mm = float(thresholds.get("min_object_width_mm", 3.0))
    if abs_force_n <= release_max:
        return {"code": "released", "label": "已松开", "holding": False}
    if abs_force_n >= grasp_min:
        if width_mm >= min_obj_mm:
            return {"code": "grasped", "label": "已夹紧", "holding": True}
        return {"code": "empty_closed", "label": "空夹到底", "holding": False}
    return {"code": "transition", "label": "过渡中", "holding": False}


def analyze_force_samples(samples, thresholds):
    idle = [float(s["abs_force_n"]) for s in samples if s.get("kind") == "open_idle"]
    grasped = [float(s["abs_force_n"]) for s in samples if s.get("kind") in ("grasp_rigid", "grasp_object")]
    empty_closed = [float(s["actual_width_mm"]) for s in samples if s.get("kind") == "empty_close"]
    grasped_widths = [float(s["actual_width_mm"]) for s in samples if s.get("kind") in ("grasp_rigid", "grasp_object")]

    max_idle = max(idle) if idle else None
    min_grasp = min(grasped) if grasped else None
    recommended_release = None
    recommended_grasp = None
    margin_ok = None
    advice = "请至少采集 1 组「空载松开」与 1 组「夹紧（刚性块 / 网球）」样本。"

    if max_idle is not None and min_grasp is not None:
        gap_n = min_grasp - max_idle
        if gap_n > 0.08:
            recommended_release = round(max(max_idle + 0.05, max_idle + 0.25 * gap_n), 3)
            recommended_grasp = round(min(min_grasp - 0.05, max_idle + 0.65 * gap_n), 3)
            margin_ok = (max_idle < thresholds["release_max_n"] < thresholds["grasp_min_n"] < min_grasp)
            advice = (
                "当前阈值位于安全隔离带内，判定可靠。"
                if margin_ok
                else f"建议调整阈值：松开上限 ≈ {recommended_release:.2f} N，夹紧下限 ≈ {recommended_grasp:.2f} N。"
            )
        else:
            margin_ok = False
            advice = "空载底噪与夹紧力间距偏小（< 0.08 N），建议提高夹持指令力矩后重测。"

    return {
        "idle_count": len(idle),
        "grasp_count": len(grasped),
        "empty_close_count": len(empty_closed),
        "max_idle_force_n": round(max_idle, 4) if max_idle is not None else None,
        "min_grasp_force_n": round(min_grasp, 4) if min_grasp is not None else None,
        "max_empty_close_width_mm": round(max(empty_closed), 2) if empty_closed else None,
        "min_grasp_width_mm": round(min(grasped_widths), 2) if grasped_widths else None,
        "recommended_release_max_n": recommended_release,
        "recommended_grasp_min_n": recommended_grasp,
        "margin_ok": margin_ok,
        "advice": advice,
    }


def save_force_thresholds(arm, thresholds, *, path=FORCE_CAL_PATH):
    if arm not in ARMS:
        raise GripperError("未知机械臂")
    release_max = float(thresholds["release_max_n"])
    grasp_min = float(thresholds["grasp_min_n"])
    min_obj = float(thresholds.get("min_object_width_mm", 3.0))
    dwell_ms = int(round(float(thresholds.get("dwell_ms", 250))))
    if not (0.01 <= release_max < grasp_min <= 2.0):
        raise GripperError("阈值须满足 0.01 <= 松开上限 < 夹紧下限 <= 2.0 N")
    if not (0.0 <= min_obj <= 80.0):
        raise GripperError("最小物体厚度须在 0 ~ 80 mm 之间")
    if not (50 <= dwell_ms <= 3000):
        raise GripperError("稳定确认时长须在 50 ~ 3000 ms 之间")
    data = load_force_calibration(path)
    data["arms"][arm]["thresholds"] = {
        "release_max_n": round(release_max, 4),
        "grasp_min_n": round(grasp_min, 4),
        "min_object_width_mm": round(min_obj, 2),
        "dwell_ms": dwell_ms,
    }
    data["arms"][arm]["updated_at"] = time.time()
    _atomic_write_json(path, data)
    return data


def record_force_sample(arm, sample, *, path=FORCE_CAL_PATH):
    if arm not in ARMS:
        raise GripperError("未知机械臂")
    if sample.get("kind") not in ("open_idle", "empty_close", "grasp_rigid", "grasp_object"):
        raise GripperError("未知力矩样本类型")
    data = load_force_calibration(path)
    row = {
        "id": f"s-{uuid.uuid4().hex[:10]}",
        "captured_at": time.time(),
        "kind": sample["kind"],
        "label": str(sample.get("label") or "").strip(),
        "cmd_width_mm": None if sample.get("cmd_width_mm") is None else round(float(sample["cmd_width_mm"]), 2),
        "cmd_force_n": None if sample.get("cmd_force_n") is None else round(float(sample["cmd_force_n"]), 3),
        "raw_width_mm": round(float(sample["raw_width_mm"]), 3),
        "actual_width_mm": round(float(sample["actual_width_mm"]), 3),
        "force_n": round(float(sample["force_n"]), 4),
        "abs_force_n": round(abs(float(sample["force_n"])), 4),
    }
    data["arms"][arm]["samples"].append(row)
    _atomic_write_json(path, data)
    return data


def delete_force_sample(arm, sample_id, *, path=FORCE_CAL_PATH):
    if arm not in ARMS:
        raise GripperError("未知机械臂")
    data = load_force_calibration(path)
    before = data["arms"][arm]["samples"]
    after = [row for row in before if row.get("id") != sample_id]
    if len(after) == len(before):
        raise GripperError("未找到要删除的样本")
    data["arms"][arm]["samples"] = after
    _atomic_write_json(path, data)
    return data
