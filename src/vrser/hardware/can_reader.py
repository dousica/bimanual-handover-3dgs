"""Receive Piper tool pose feedback on SocketCAN. This module has no CAN write path."""
from collections import deque
from contextlib import closing
import math
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np

IDS = (0x2A2, 0x2A3, 0x2A4)
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
ARM_STATUS = 0x2A1
STATUS_MAX_AGE_S = .15
FRAME = struct.Struct("=IB3x8s")
STAMP = struct.Struct("@ll")
TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)


def base_from_feedback(values):
    """SDK pose uses micrometers and millidegrees; Euler R = Rz(yaw) Ry(pitch) Rx(roll)."""
    x, y, z, rx, ry, rz = values
    rx, ry, rz = [math.radians(v / 1000) for v in (rx, ry, rz)]
    sa, sb, sg = math.sin(rx), math.sin(ry), math.sin(rz)
    ca, cb, cg = math.cos(rx), math.cos(ry), math.cos(rz)
    return np.array([[cg*cb, cg*sb*sa - sg*ca, cg*sb*ca + sg*sa, x*1e-6],
                     [sg*cb, sg*sb*sa + cg*ca, sg*sb*ca - cg*sa, y*1e-6],
                     [-sb, cb*sa, cb*ca, z*1e-6], [0, 0, 0, 1]])


def teaching_ended(mode, teach):
    # PiPER can still report drag mode after the operator ends recording (0x02).
    return (mode == 2 and teach == 2) or (mode in (0, 1) and teach in (0, 2))


class RobotPose:
    def __init__(self, interface="can0", *, adapter_serial=None, joint_count=6, include_poses=True):
        if joint_count not in (6, 7):
            raise ValueError("只支持六轴 PiPER 或七轴 NERO")
        self.interface = interface
        self.adapter_serial = adapter_serial
        self.joint_count = joint_count
        self.include_poses = bool(include_poses)
        self.joint_ids = JOINT_IDS + ((0x2A9,) if joint_count == 7 else ())
        self.driver_ids = tuple(0x261+i for i in range(joint_count))
        self.driver_states = {}
        self._poses = deque(maxlen=2400)
        self._joints = deque(maxlen=2400)
        self._statuses = deque(maxlen=1200)
        self.controller_state = None
        self.rx_diagnostics = {"frames":0,"kernel_socket_drops":0,"last_rx_at":None,"reconnects":0}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._error = "等待机械臂末端位姿反馈"

    def _resolve_interface(self):
        if self.adapter_serial is None:
            return self.interface
        for candidate in sorted(Path("/sys/class/net").glob("can*")):
            device = (candidate / "device").resolve()
            for parent in [device, *device.parents]:
                serial = parent / "serial"
                if serial.exists():
                    if serial.read_text().strip() == self.adapter_serial:
                        return candidate.name
                    break
        raise OSError(f"未找到 USB-CAN · 序列号末尾 {self.adapter_serial[-4:]}")

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="piper-pose-rx")
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.interface = self._resolve_interface()
                with closing(socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)) as sock:
                    mask = socket.CAN_SFF_MASK | socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG
                    filter_ids = (ARM_STATUS, *(IDS if self.include_poses else ()), *JOINT_IDS, 0x2A9, *self.driver_ids)
                    sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                                    b"".join(struct.pack("=II", cid, mask) for cid in filter_ids))
                    sock.setsockopt(socket.SOL_SOCKET, TIMESTAMPNS, 1)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024*1024)
                    sock.setsockopt(socket.SOL_SOCKET, getattr(socket,"SO_RXQ_OVFL",40), 1)
                    sock.settimeout(.2)
                    sock.bind((self.interface,))
                    with self._lock: self.rx_diagnostics["reconnects"]+=1
                    self._collect(sock)
            except OSError as exc:
                with self._lock:
                    self._poses.clear()
                    self._joints.clear()
                    self._statuses.clear()
                    self._error = str(exc)
                self._stop.wait(1)

    def _collect(self, sock):
        packets = {IDS: {}, self.joint_ids: {}}
        allowed_ids = frozenset((ARM_STATUS, *(IDS if self.include_poses else ()), *JOINT_IDS, 0x2A9, *self.driver_ids))
        driver_ids = frozenset(self.driver_ids)
        pose_ids = frozenset(IDS) if self.include_poses else frozenset()
        while not self._stop.is_set():
            try:
                frame, aux, flags, _ = sock.recvmsg(FRAME.size, socket.CMSG_SPACE(STAMP.size)+socket.CMSG_SPACE(4))
            except TimeoutError:
                continue
            if len(frame) != FRAME.size or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                continue
            can_id, length, buf = FRAME.unpack(frame)
            if can_id not in allowed_ids or length != 8:
                continue
            if can_id == 0x2A9 and self.joint_count == 6:
                raise OSError("检测到七轴反馈：此接口不是当前配置的六轴 PiPER")
            stamp_ns = None
            kernel_drops = None
            for level, kind, data in aux:
                if level == socket.SOL_SOCKET and kind == getattr(socket,"SO_RXQ_OVFL",40) and len(data)>=4:
                    kernel_drops = struct.unpack("=I",data[:4])[0]
                if level == socket.SOL_SOCKET and kind == TIMESTAMPNS and len(data) >= STAMP.size:
                    sec, nsec = STAMP.unpack_from(data)
                    stamp_ns = sec * 1_000_000_000 + nsec
            if stamp_ns is None:
                continue
            stamp = stamp_ns / 1e9
            if can_id == ARM_STATUS:
                controller = {"timestamp":stamp,"mode_code":buf[0],"status_code":buf[1],
                              "move_mode":buf[2],"teach_code":buf[3],"motion_code":buf[4],
                              "error_code":int.from_bytes(buf[6:8],"big")}
                with self._lock:
                    if kernel_drops is not None:
                        self.rx_diagnostics["kernel_socket_drops"] = kernel_drops
                    self.rx_diagnostics["frames"]+=1
                    self.rx_diagnostics["last_rx_at"]=stamp
                    self._statuses.append((stamp, buf[0], buf[3]))
                    self.controller_state = controller
                continue
            if can_id in driver_ids:
                driver_state = {"timestamp":stamp,"enabled":bool(buf[5]&0x40),"fault_bits":buf[5]&0xBF}
                with self._lock:
                    if kernel_drops is not None:
                        self.rx_diagnostics["kernel_socket_drops"] = kernel_drops
                    self.rx_diagnostics["frames"]+=1
                    self.rx_diagnostics["last_rx_at"]=stamp
                    self.driver_states[can_id-0x260]=driver_state
                continue
            ids = IDS if can_id in pose_ids else self.joint_ids
            pairs = packets[ids]
            pairs[can_id] = (stamp_ns, struct.unpack(">i", buf[:4]) if can_id == 0x2A9 else struct.unpack(">ii", buf))
            completed = None
            if len(pairs) >= len(ids):
                stamps = [pairs[key][0] for key in ids]
                if max(stamps) - min(stamps) > 12_000_000:
                    del pairs[min(pairs, key=lambda k: pairs[k][0])]
                else:
                    values = [v for key in ids for v in pairs[key][1]]
                    midpoint = (max(stamps) + min(stamps)) / 2e9
                    if ids == IDS:
                        completed = ("pose", (midpoint, base_from_feedback(values)))
                    else:
                        joint_stamps = [pairs[key][0] for key in ids for _ in pairs[key][1]]
                        completed = ("joint", (midpoint, [v / 1000 for v in values], joint_stamps))
                    pairs.clear()
            with self._lock:
                if kernel_drops is not None:
                    self.rx_diagnostics["kernel_socket_drops"] = kernel_drops
                self.rx_diagnostics["frames"]+=1
                self.rx_diagnostics["last_rx_at"]=stamp
                if completed is not None:
                    if completed[0] == "pose":
                        self._poses.append(completed[1])
                        self._error = None
                    else:
                        self._joints.append(completed[1])

    def snapshot(self, t_unix_s=None):
        with self._lock:
            history = list(self._poses)
            joints = list(self._joints)
            statuses = list(self._statuses)
            error = self._error
        now = time.time()
        target = now if t_unix_s is None else float(t_unix_s)
        state = dict(mode_code=None, teach_code=None, teach_ended=None, teach_settled=False,
                     teach_recording_at=max((t for t, mode, teach in statuses if mode == 2 and teach == 1), default=0))
        if statuses and 0 <= now - statuses[-1][0] <= STATUS_MAX_AGE_S:
            _, mode_code, teach_code = statuses[-1]
            window_status = [row for row in statuses if target - .4 <= row[0]]
            settled = (bool(window_status) and window_status[0][0] <= target - .30
                       and all(teaching_ended(mode, teach) for _, mode, teach in window_status)
                       and all(b[0] - a[0] <= STATUS_MAX_AGE_S for a, b in zip(window_status, window_status[1:])))
            state.update(mode_code=mode_code, teach_code=teach_code, teach_ended=teaching_ended(mode_code, teach_code),
                         teach_settled=settled)
        unavailable = dict(ok=False, stable=False, timestamp=None, age_s=None, skew_s=None, base_from_tool=None, **state)
        if not history or not -0.01 <= now - history[-1][0] <= .20:
            return {**unavailable, "error": error or "未收到新鲜的三组末端位姿 CAN 反馈"}
        stamp, pose = min(history, key=lambda entry: abs(entry[0] - target))
        skew = abs(stamp - target)
        if skew > .075:
            return {**unavailable, "error": "相机曝光时刻与末端反馈时间未匹配"}
        window = [(t, p) for t, p in history if target - .40 <= t <= target + .12]
        stable = bool(window and min(t for t, _ in window) <= target - .30)
        # Require a continuous interval, including evidence that no feedback was lost.
        stable = stable and all(b[0] - a[0] <= .045 for a, b in zip(window, window[1:]))
        # Vectorize the dwell window; the web UI also polls while calibration is idle.
        if stable:
            poses = np.stack([p for _, p in window])
            distances = np.linalg.norm(poses[:, :3, 3] - pose[:3, 3], axis=1)
            cosines = (np.einsum('ij,nij->n', pose[:3, :3], poses[:, :3, :3]) - 1) / 2
            stable = bool(np.max(distances) <= .002 and np.min(cosines) >= math.cos(math.radians(1)))
        joint_stamp, angles = min(joints, key=lambda entry: abs(entry[0] - target))[:2] if joints else (None, None)
        if joint_stamp is not None and (abs(joint_stamp - stamp) > .012 or abs(joint_stamp - target) > .025):
            joint_stamp, angles = None, None
        return dict(ok=True, stable=stable, timestamp=stamp, age_s=now-stamp, skew_s=skew,
                    joints_deg=angles, joint_timestamp=joint_stamp,
                    base_from_tool=pose.tolist(), error=None if stable else "请停稳机械臂约半秒", **state)
