"""Lightweight standalone ChArUco hand-eye + dual-arm closed-chain calibration workbench.

Reads raw RGB + intrinsics from the existing RealSense owner (port 8766) and receive-only CAN
feedback via VRSER's bridge.Feedback, so it never double-opens cameras or transmits CAN motion.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
import uuid

import cv2
import numpy as np

from vrser.hardware.bridge import Feedback
from vrser.calibration.calibration_core import (
    ARMS,
    DEFAULT_BOARD,
    MIN_HAND_EYE_SAMPLES,
    build_vrser_calibration,
    check_board_drift,
    detect_charuco,
    evaluate_dual_arm_closure,
    refine_dual_arm_closure,
    solve_arm_handeye_ba,
    solve_d455_board,
)
from vrser.kinematics.kinematics import Model

from vrser.paths import PROJECT_ROOT as ROOT, config_file
SESSIONS_DIR = ROOT / "records/calibration-sessions"


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class CameraProxy:
    """Fetch fresh raw RGB JPEG + intrinsics from the existing 8766 RealSense service."""

    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def _get_json(self, path, timeout=1.2):
        with urllib.request.urlopen(self.base_url + path, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_bytes(self, path, timeout=1.5):
        with urllib.request.urlopen(self.base_url + path, timeout=timeout) as resp:
            return resp.read(), dict(resp.headers.items())

    def status(self):
        try:
            data = self._get_json("/api/status", timeout=1.0)
            cams = data.get("cameras", {})
            out = {}
            for role in ("D455", "D405"):
                c = cams.get(role, {})
                out[role] = {
                    "online": bool(c.get("online")),
                    "serial": c.get("serial"),
                    "width": c.get("width"),
                    "height": c.get("height"),
                    "intrinsics": c.get("intrinsics"),
                    "error": c.get("error"),
                }
            return out
        except Exception as exc:
            err = f"无法连接相机服务 {self.base_url}：{exc}"
            return {r: {"online": False, "error": err} for r in ("D455", "D405")}

    def grab_frame(self, role):
        """Grab an atomic (bgr, intrinsics, captured_at, serial) frame from 8766."""
        if role not in ("D455", "D405"):
            raise ValueError(f"未知相机角色：{role}")
        # Prefer atomic RGBD endpoint (meta + raw JPEG from the exact same frame).
        endpoint = "/api/d455/rgbd" if role == "D455" else "/api/wrist/rgbd"
        meta = None
        jpeg = None
        try:
            payload, _ = self._get_bytes(endpoint, timeout=1.8)
            if len(payload) >= 8:
                meta_len, jpeg_len = struct.unpack("!II", payload[:8])
                if 8 + meta_len + jpeg_len <= len(payload) and jpeg_len > 0:
                    meta = json.loads(payload[8 : 8 + meta_len].decode("utf-8"))
                    jpeg = payload[8 + meta_len : 8 + meta_len + jpeg_len]
        except Exception:
            meta = None
            jpeg = None

        st = self.status().get(role, {})
        if jpeg is None:
            if not st.get("online") or not st.get("intrinsics"):
                raise RuntimeError(st.get("error") or f"{role} 未在线，请检查 USB 连接")
            jpeg, headers = self._get_bytes(f"/api/raw/{role}.jpg", timeout=1.5)
            captured_at = float(headers.get("X-Frame-Captured-At") or time.time())
            intrinsics = st["intrinsics"]
            serial = st.get("serial")
        else:
            captured_at = float(meta.get("captured_at") or meta.get("captured") or time.time())
            intrinsics = meta.get("intrinsics") or st.get("intrinsics")
            serial = meta.get("serial") or st.get("serial")

        if not intrinsics:
            raise RuntimeError(f"{role} 缺少相机内参")
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"{role} 图像解码失败")
        return {
            "role": role,
            "serial": serial,
            "captured_at": captured_at,
            "intrinsics": intrinsics,
            "bgr": bgr,
            "jpeg": jpeg,
        }


class CalibrationWorkbench:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.config = json.loads(config_file(self.root, "config.json").read_text())
        self.cameras = CameraProxy(self.config["data_url"])
        self.feedback = Feedback(self.root, self.config, include_poses=False)
        self.models = {a: Model(self.root / "models" / f"{a}.urdf") for a in ARMS}
        self.lock = threading.RLock()
        self._hold_lock = threading.Lock()
        self.session = None
        self.state = None
        self._load_latest_or_new()

    def _session_dir(self, sid=None):
        sid = sid or self.session
        return SESSIONS_DIR / sid

    def _save_state(self):
        _atomic_write_json(self._session_dir() / "session.json", self.state)

    def _new_state(self, board_spec=None):
        sid = "cal-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.session = sid
        self.state = {
            "id": sid,
            "created_at": time.time(),
            "board": {**DEFAULT_BOARD, **(board_spec or {})},
            "d455_start": [],
            "d455_end": [],
            "d455_result": None,
            "drift_check": None,
            "arms": {"piper": [], "nero": []},
            "arm_results": {"piper": None, "nero": None},
            "offset_mode": {"piper": "auto", "nero": "auto"},
            "closure_pairs": [],
            "closure_eval": None,
            "closure_refine": None,
            "apply_closure": False,
        }
        self._save_state()
        return self.state

    def _load_latest_or_new(self):
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        existing = sorted(SESSIONS_DIR.glob("cal-*/session.json"), reverse=True)
        for path in existing:
            try:
                data = json.loads(path.read_text())
                if "id" in data and "arms" in data:
                    self.session = data["id"]
                    self.state = data
                    return
            except (OSError, ValueError):
                continue
        self._new_state()

    def _wait_settled_joints(self, arm, *, dwell_s=0.25, max_drift_deg=0.12, timeout_s=1.2):
        """Read fresh receive-only CAN joints and verify the arm is physically stationary."""
        deadline = time.monotonic() + timeout_s
        origin = None
        stable_since = None
        last_q = None
        while time.monotonic() < deadline:
            snap = self.feedback.motion_snapshot()[arm]
            if snap.get("ok") and snap.get("joints_deg") is not None:
                q = np.asarray(snap["joints_deg"], dtype=np.float64)
                now = time.monotonic()
                if origin is None or np.max(np.abs(q - origin)) > max_drift_deg:
                    origin = q
                    stable_since = now
                elif now - stable_since >= dwell_s:
                    return q.tolist(), float(snap["joint_timestamp"])
                last_q = q
            time.sleep(0.025)
        if last_q is None:
            raise RuntimeError(f"{arm.upper()} CAN 关节反馈离线，请检查连接")
        raise RuntimeError(f"{arm.upper()} 仍在晃动（未在 {int(dwell_s*1000)} ms 内停稳 ≤ {max_drift_deg}°），请放手停稳后再采集")

    def live_preview(self, role):
        frame = self.cameras.grab_frame(role)
        with self.lock:
            board_spec = deepcopy(self.state["board"])
        det = detect_charuco(frame["bgr"], frame["intrinsics"], board_spec, draw_overlay=True)
        vis = det["overlay"] if det.get("overlay") is not None else frame["bgr"]
        # Draw concise HUD banner on top of preview
        hud = (
            f"{role} | OK: {det['corners']} corners | reproj {det['reprojection_px']:.2f} px | sharp {det['sharpness']:.0f}"
            if det["ok"]
            else f"{role} | {det.get('reason', 'No board')}"
        )
        color = (34, 197, 94) if det["ok"] else (68, 68, 239)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (15, 23, 42), -1)
        cv2.putText(vis, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError("预览图编码失败")
        return buf.tobytes(), {k: v for k, v in det.items() if k not in ("overlay", "corner_ids", "image_points")}

    def capture_d455(self, phase="start", count=5):
        if phase not in ("start", "end"):
            raise ValueError("phase 必须为 start 或 end")
        with self.lock:
            board_spec = deepcopy(self.state["board"])
        captured = []
        last_ts = 0.0
        deadline = time.monotonic() + max(4.0, count * 1.2)
        while len(captured) < int(count) and time.monotonic() < deadline:
            frame = self.cameras.grab_frame("D455")
            if frame["captured_at"] <= last_ts + 0.05:
                time.sleep(0.05)
                continue
            det = detect_charuco(frame["bgr"], frame["intrinsics"], board_spec, draw_overlay=False)
            if not det["ok"]:
                time.sleep(0.08)
                continue
            if det["reprojection_px"] > 1.8:
                time.sleep(0.08)
                continue
            last_ts = frame["captured_at"]
            captured.append({
                "captured_at": frame["captured_at"],
                "serial": frame["serial"],
                "intrinsics": frame["intrinsics"],
                "corners": det["corners"],
                "reprojection_px": det["reprojection_px"],
                "corner_ids": det["corner_ids"],
                "image_points": det["image_points"],
                "camera_from_board": det["camera_from_board"],
            })
        if len(captured) < 3:
            raise RuntimeError(f"仅采集到 {len(captured)}/{count} 帧清晰 D455 ChArUco 画面，请确认标定板未被机械臂遮挡")

        with self.lock:
            if phase == "start":
                self.state["d455_start"] = captured
                self.state["d455_result"] = solve_d455_board(captured, board_spec)
                self.state["drift_check"] = None
            else:
                self.state["d455_end"] = captured
                if len(self.state["d455_start"]) >= 3:
                    self.state["drift_check"] = check_board_drift(self.state["d455_start"], captured, board_spec)
                else:
                    self.state["d455_result"] = solve_d455_board(captured, board_spec)
            self._save_state()
            return {
                "captured": len(captured),
                "d455_result": self.state["d455_result"],
                "drift_check": self.state["drift_check"],
            }

    def set_arm_hold(self, arm, action):
        """Enable (hold current pose) or disable (free drag) an arm via the guarded control_enable worker."""
        if arm not in ARMS:
            raise ValueError("未知机械臂")
        if action not in ("enable", "disable"):
            raise ValueError("action 必须为 enable 或 disable")
        if not self._hold_lock.acquire(blocking=False):
            raise RuntimeError("机械臂固定/释放操作正在执行，请稍候")
        try:
            label = "固定（使能）" if action == "enable" else "结束固定（失能）"
            directory = self.root / "records/connections" / uuid.uuid4().hex[:12]
            directory.mkdir(parents=True, exist_ok=True)
            request = directory / "request.json"
            result_path = directory / "result.json"
            request.write_text(json.dumps({"arm": arm, "action": action, "config": self.config}, ensure_ascii=False))
            proc = subprocess.run(
                [sys.executable, "-m", "vrser.hardware.control_enable", str(request), str(result_path)],
                capture_output=True,
                text=True,
                timeout=14.0,
            )
            (directory / "worker.log").write_text((proc.stdout or "") + (proc.stderr or ""))
            if proc.returncode != 0 or not result_path.exists():
                raise RuntimeError(f"{arm.upper()} {label}进程异常退出")
            answer = json.loads(result_path.read_text())
            if not answer.get("ok"):
                raise RuntimeError(answer.get("error") or f"{arm.upper()} 未确认{label}")
            enabled_n = int(answer.get("enabled_joints", 0))
            msg = (
                f"{arm.upper()} 已固定在当前姿态（{enabled_n} 轴使能），现在可放心拍摄"
                if action == "enable"
                else f"{arm.upper()} 已结束固定（全部关节已失能），可自由拖动"
            )
            return {
                "ok": True,
                "arm": arm,
                "action": action,
                "control_ready": bool(answer.get("control_ready")),
                "enabled_joints": enabled_n,
                "message": msg,
            }
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{arm.upper()} 固定/释放超时，请检查 CAN 连接与急停状态")
        finally:
            self._hold_lock.release()

    def _grab_fresh_frame(self, role, min_ts, timeout_s=0.8):
        """Prefer a camera frame captured after min_ts so buffered pre-settle frames are skipped."""
        deadline = time.monotonic() + timeout_s
        frame = self.cameras.grab_frame(role)
        while frame["captured_at"] < min_ts and time.monotonic() < deadline:
            time.sleep(0.04)
            frame = self.cameras.grab_frame(role)
        return frame

    def capture_arm_sample(self, arm):
        if arm not in ARMS:
            raise ValueError("未知机械臂")
        # 1) Verify arm is physically stationary before capturing image.
        q_raw, q_ts = self._wait_settled_joints(arm, dwell_s=0.22, max_drift_deg=0.12)
        frame = self._grab_fresh_frame("D405", q_ts, timeout_s=0.8)
        # 2) Verify arm did not move during image capture either.
        snap_after = self.feedback.motion_snapshot()[arm]
        if not snap_after.get("ok") or snap_after.get("joints_deg") is None:
            raise RuntimeError(f"{arm.upper()} 采集期间 CAN 反馈中断")
        q_after = np.asarray(snap_after["joints_deg"], dtype=np.float64)
        if np.max(np.abs(q_after - np.asarray(q_raw))) > 0.15:
            raise RuntimeError(f"{arm.upper()} 采集瞬间发生晃动，请松手停稳后重拍")
        q_avg = ((np.asarray(q_raw) + q_after) * 0.5).tolist()

        with self.lock:
            board_spec = deepcopy(self.state["board"])
        det = detect_charuco(frame["bgr"], frame["intrinsics"], board_spec, draw_overlay=False)
        if not det["ok"]:
            raise RuntimeError(f"D405 未识别到有效 ChArUco：{det['reason']}")
        if det["corners"] < 12:
            raise RuntimeError(f"当前仅识别到 {det['corners']} 个角点（建议 ≥ 12 个），请调整角度或距离")
        if det["reprojection_px"] > 1.5:
            raise RuntimeError(f"单帧重投影误差 {det['reprojection_px']:.2f} px 偏大（须 ≤ 1.5 px），请确认对焦清晰")

        with self.lock:
            samples = self.state["arms"][arm]
            # Warn / prevent duplicate exact pose
            for old in samples:
                if np.max(np.abs(np.asarray(old["joints_deg_raw"]) - np.asarray(q_avg))) < 2.0:
                    raise RuntimeError("与已有样本关节角几乎重复（最大差 < 2°），请换一个明显不同的姿态")
            idx = len(samples) + 1
            sample = {
                "id": uuid.uuid4().hex[:8],
                "captured_at": frame["captured_at"],
                "joint_timestamp": q_ts,
                "camera_role": "D405",
                "camera_serial": frame["serial"],
                "intrinsics": frame["intrinsics"],
                "joints_deg_raw": [round(float(v), 4) for v in q_avg],
                "corners": det["corners"],
                "sharpness": det["sharpness"],
                "reprojection_px": det["reprojection_px"],
                "corner_ids": det["corner_ids"],
                "image_points": det["image_points"],
                "camera_from_board": det["camera_from_board"],
            }
            img_dir = self._session_dir() / arm
            img_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / f"sample-{idx:03d}-{sample['id']}.jpg").write_bytes(frame["jpeg"])
            samples.append(sample)
            self.state["arm_results"][arm] = None
            self._save_state()
            return {"count": len(samples), "sample": {k: v for k, v in sample.items() if k not in ("corner_ids", "image_points")}}

    def delete_arm_sample(self, arm, sample_id=None):
        if arm not in ARMS:
            raise ValueError("未知机械臂")
        with self.lock:
            samples = self.state["arms"][arm]
            if not samples:
                raise RuntimeError("暂无可删除的样本")
            if sample_id:
                after = [s for s in samples if s["id"] != sample_id]
                if len(after) == len(samples):
                    raise RuntimeError("未找到该样本")
                self.state["arms"][arm] = after
            else:
                samples.pop()
            self.state["arm_results"][arm] = None
            self._save_state()
            return {"count": len(self.state["arms"][arm])}

    def solve_arm(self, arm, offset_mode="auto"):
        if arm not in ARMS:
            raise ValueError("未知机械臂")
        if offset_mode not in ("auto", "zero", "middle"):
            raise ValueError("offset_mode 必须为 auto / zero / middle")
        with self.lock:
            samples = deepcopy(self.state["arms"][arm])
            board_spec = deepcopy(self.state["board"])
        res = solve_arm_handeye_ba(arm, samples, board_spec, offset_mode=offset_mode)
        with self.lock:
            self.state["offset_mode"][arm] = offset_mode
            self.state["arm_results"][arm] = res
            self._recompute_closure_locked()
            self._save_state()
            return res

    def _current_bases_and_offsets_locked(self):
        # Use solved session results if both arms are solved; otherwise allow evaluating current VRSER calibration.json!
        if self.state["arm_results"]["piper"] and self.state["arm_results"]["nero"]:
            bases = {a: self.state["arm_results"][a]["world_from_base"] for a in ARMS}
            offsets = {a: self.state["arm_results"][a]["joint_offsets_deg"] for a in ARMS}
            source = "session"
            return bases, offsets, source
        cal_path = config_file(self.root, "calibration.json")
        if cal_path.is_file():
            cal = json.loads(cal_path.read_text())
            bases = {a: cal["transforms"][f"world_from_{a}_base"] for a in ARMS}
            cfg = cal.get("config", {})
            joff = cfg.get("joint_offsets_deg")
            if joff:
                offsets = {a: list(joff[a]) for a in ARMS}
            else:
                offsets = {
                    "piper": [0.0, 0.0, 0.0, float(cfg.get("piper_j4_offset_deg", 0.0)), 0.0, 0.0],
                    "nero": [0.0, float(cfg.get("nero_j2_offset_deg", 0.0)), 0.0, 0.0, 0.0, 0.0, 0.0],
                }
            return bases, offsets, "existing_vrser_calibration"
        return None, None, None

    def _recompute_closure_locked(self):
        pairs = self.state["closure_pairs"]
        bases, offsets, source = self._current_bases_and_offsets_locked()
        if not pairs or bases is None:
            self.state["closure_eval"] = None
            self.state["closure_refine"] = None
            return
        ev = evaluate_dual_arm_closure(bases, offsets, pairs, models=self.models)
        ev["source"] = source
        self.state["closure_eval"] = ev
        if len(pairs) >= 4:
            ref = refine_dual_arm_closure(bases, offsets, pairs, models=self.models)
            ref["source"] = source
            self.state["closure_refine"] = ref
        else:
            self.state["closure_refine"] = None

    def capture_closure_pair(self):
        q_p, _ = self._wait_settled_joints("piper", dwell_s=0.22, max_drift_deg=0.12)
        q_n, _ = self._wait_settled_joints("nero", dwell_s=0.22, max_drift_deg=0.12)
        with self.lock:
            pair = {
                "id": uuid.uuid4().hex[:8],
                "captured_at": time.time(),
                "piper_joints_deg": [round(float(v), 4) for v in q_p],
                "nero_joints_deg": [round(float(v), 4) for v in q_n],
            }
            self.state["closure_pairs"].append(pair)
            self._recompute_closure_locked()
            self._save_state()
            return {"count": len(self.state["closure_pairs"]), "closure_eval": self.state["closure_eval"], "closure_refine": self.state["closure_refine"]}

    def delete_closure_pair(self, pair_id=None):
        with self.lock:
            pairs = self.state["closure_pairs"]
            if not pairs:
                raise RuntimeError("暂无闭环对准点")
            if pair_id:
                self.state["closure_pairs"] = [p for p in pairs if p["id"] != pair_id]
            else:
                pairs.pop()
            self._recompute_closure_locked()
            self._save_state()
            return {"count": len(self.state["closure_pairs"]), "closure_eval": self.state["closure_eval"], "closure_refine": self.state["closure_refine"]}

    def apply_to_vrser(self, *, use_closure_refinement=False, restart_vrser=True):
        with self.lock:
            d455_res = self.state.get("d455_result")
            p_res = self.state["arm_results"].get("piper")
            n_res = self.state["arm_results"].get("nero")
            if not (d455_res and p_res and n_res):
                # Allow applying closed-chain refinement directly on top of existing VRSER calibration.json!
                if use_closure_refinement and self.state.get("closure_refine") and self.state["closure_refine"].get("source") == "existing_vrser_calibration":
                    cal_path = config_file(self.root, "calibration.json")
                    existing = json.loads(cal_path.read_text())
                    ref = self.state["closure_refine"]
                    w_p = np.asarray(ref["world_from_bases"]["piper"], dtype=np.float64)
                    w_n = np.asarray(ref["world_from_bases"]["nero"], dtype=np.float64)
                    w_d455 = np.asarray(existing["transforms"]["world_from_d455"], dtype=np.float64)
                    from vrser.calibration.calibration_core import rigid_inverse
                    p_from_n = rigid_inverse(w_p) @ w_n
                    existing["transforms"]["world_from_piper_base"] = w_p.tolist()
                    existing["transforms"]["world_from_nero_base"] = w_n.tolist()
                    existing["transforms"]["piper_base_from_nero_base"] = p_from_n.tolist()
                    existing["transforms"]["nero_base_from_piper_base"] = rigid_inverse(p_from_n).tolist()
                    existing["transforms"]["base_origin_distance_m"] = float(np.linalg.norm(p_from_n[:3, 3]))
                    existing["transforms"]["piper_base_from_d455"] = (rigid_inverse(w_p) @ w_d455).tolist()
                    existing["transforms"]["nero_base_from_d455"] = (rigid_inverse(w_n) @ w_d455).tolist()
                    existing["transforms"]["independent_cross_arm_validation"] = (
                        f"closed_chain_refined_{ref['after']['count']}_pts_loocv_{ref['loocv_rms_mm']}mm"
                    )
                    existing["dual_arm_closure"] = {**ref, "applied": True, "count": ref["after"]["count"], "rms_mm": ref["after"]["rms_mm"]}
                    payload = existing
                else:
                    raise RuntimeError("请先完成 D455 参考、PiPER 手眼与 NERO 手眼求解后再写入 VRSER")
            else:
                closure_payload = None
                if self.state.get("closure_eval"):
                    if use_closure_refinement and self.state.get("closure_refine"):
                        ref = self.state["closure_refine"]
                        closure_payload = {
                            **ref,
                            "applied": True,
                            "count": ref["after"]["count"],
                            "rms_mm": ref["after"]["rms_mm"],
                        }
                    else:
                        ev = self.state["closure_eval"]
                        closure_payload = {**ev, "applied": False}
                payload = build_vrser_calibration(
                    self.state["id"],
                    self.state["board"],
                    d455_res,
                    {"piper": p_res, "nero": n_res},
                    closure_result=closure_payload,
                    drift_check=self.state.get("drift_check"),
                    adapters=self.config.get("adapters"),
                )

            cal_path = config_file(self.root, "calibration.json")
            backup_name = None
            if cal_path.is_file():
                bdir = self.root / "records/calibration-backups"
                bdir.mkdir(parents=True, exist_ok=True)
                backup_name = f"calibration-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
                shutil.copy2(cal_path, bdir / backup_name)
            _atomic_write_json(cal_path, payload)
            _atomic_write_json(self._session_dir() / "exported-calibration.json", payload)

        restarted = False
        restart_msg = ""
        if restart_vrser:
            proc = subprocess.run(["systemctl", "--user", "restart", "vrser.service"], capture_output=True, text=True)
            restarted = proc.returncode == 0
            restart_msg = "已自动重启 vrser.service" if restarted else f"未自动重启 vrser.service：{proc.stderr.strip()}"
        return {"ok": True, "backup": backup_name, "restarted": restarted, "message": f"已写入 calibration.json（旧版已备份为 {backup_name}）。{restart_msg}"}

    def status_payload(self):
        cams = self.cameras.status()
        snap = self.feedback.motion_snapshot()
        robots = {}
        for arm in ARMS:
            r = snap[arm]
            robots[arm] = {
                "ok": bool(r.get("ok")),
                "joints_deg": [round(float(v), 2) for v in r["joints_deg"]] if r.get("joints_deg") else None,
                "gripper_mm": round(float(r["gripper"]["width_mm"]), 1) if r.get("gripper", {}).get("ok") else None,
                "control_status": r.get("control_status") or {},
            }
        with self.lock:
            self._recompute_closure_locked()
            arms_summary = {}
            for arm in ARMS:
                samples = self.state["arms"][arm]
                spans = None
                if len(samples) >= 2:
                    qm = np.array([s["joints_deg_raw"] for s in samples])
                    spans = [round(float(qm[:, j].max() - qm[:, j].min()), 1) for j in range(qm.shape[1])]
                arms_summary[arm] = {
                    "count": len(samples),
                    "min_samples": MIN_HAND_EYE_SAMPLES,
                    "joint_spans_deg": spans,
                    "offset_mode": self.state["offset_mode"][arm],
                    "samples": [
                        {
                            "id": s["id"],
                            "index": i + 1,
                            "corners": s["corners"],
                            "reprojection_px": s["reprojection_px"],
                            "sharpness": s["sharpness"],
                            "joints_deg_raw": [round(v, 1) for v in s["joints_deg_raw"]],
                        }
                        for i, s in enumerate(samples)
                    ],
                    "result": self.state["arm_results"][arm],
                }
            return {
                "session": self.state["id"],
                "board": self.state["board"],
                "cameras": cams,
                "robots": robots,
                "d455": {
                    "start_count": len(self.state["d455_start"]),
                    "end_count": len(self.state["d455_end"]),
                    "result": self.state["d455_result"],
                    "drift_check": self.state["drift_check"],
                },
                "arms": arms_summary,
                "closure": {
                    "count": len(self.state["closure_pairs"]),
                    "eval": self.state["closure_eval"],
                    "refine": self.state["closure_refine"],
                },
            }

    def close(self):
        self.feedback.close()


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VRSER · 轻量双臂高精度标定台</title>
<style>
:root{--bg:#0b1120;--panel:#111827;--panel2:#1e293b;--border:#334155;--text:#f1f5f9;--muted:#94a3b8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--accent:#38bdf8;}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,sans-serif;padding:16px 20px 60px;}
h1{font-size:20px;margin:0 0 6px;} h2{font-size:15px;margin:0 0 10px;color:#e2e8f0;}
.top{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px 16px;margin-bottom:14px;}
.pills{display:flex;flex-wrap:wrap;gap:8px;align-items:center;}
.pill{padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:var(--panel2);border:1px solid var(--border);}
.pill.ok{border-color:var(--ok);color:#86efac;} .pill.err{border-color:var(--err);color:#fca5a5;}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:14px;}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0;}
button{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 12px;font-size:13px;font-weight:600;cursor:pointer;}
button:hover{border-color:var(--accent);} button.primary{background:#0284c7;border-color:#38bdf8;} button.green{background:#15803d;border-color:#22c55e;} button.danger{background:#7f1d1d;border-color:#ef4444;}
select{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:13px;}
.preview{width:100%;max-height:290px;object-fit:contain;background:#020617;border:1px solid var(--border);border-radius:8px;display:block;margin:8px 0;}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;}
th,td{padding:5px 6px;border-bottom:1px solid #1f2937;text-align:left;} th{color:var(--muted);}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;} .muted{color:var(--muted);font-size:12px;}
.badge{padding:2px 6px;border-radius:6px;font-size:11px;font-weight:600;}
.badge.ok{background:#14532d;color:#86efac;} .badge.warn{background:#78350f;color:#fde68a;} .badge.err{background:#7f1d1d;color:#fecaca;}
#toast{position:fixed;right:20px;bottom:20px;max-width:440px;padding:10px 14px;border-radius:10px;background:#0f172a;border:1px solid var(--accent);display:none;z-index:99;box-shadow:0 8px 30px rgba(0,0,0,.45);}
.scroll{max-height:200px;overflow-y:auto;}
</style>
</head>
<body>
<div class="top">
  <div>
    <h1>VRSER · 轻量高精度双臂标定台（ChArUco 像素 BA + 双臂闭环）</h1>
    <div class="muted" id="meta">加载中…</div>
  </div>
  <div class="pills" id="healthPills"></div>
  <div class="row" style="margin:0">
    <button onclick="newSession()">新建会话</button>
    <a href="http://127.0.0.1:8770" target="_blank"><button>打开 VRSER 3D</button></a>
  </div>
</div>

<div class="grid">
  <!-- Step 1: D455 -->
  <div class="card">
    <h2>① 顶部 D455 固定 ChArUco 参考（首尾防漂移）</h2>
    <div class="muted">将 12×9 ChArUco 板平放并固定在双臂公共桌面，确保标定全程板和底座绝对不动。</div>
    <img id="imgD455" class="preview" src="/api/preview/D455.jpg" alt="D455 Preview" />
    <div class="row">
      <button class="primary" onclick="capD455('start')">采集开始参考（5 帧）</button>
      <button onclick="capD455('end')">标完复检未移动（5 帧）</button>
    </div>
    <div id="d455Info" class="muted">尚未采集</div>
  </div>

  <!-- Step 2 & 3: D405 Hand-Eye -->
  <div class="card">
    <h2>②/③ 腕部 D405 手眼采集与全轴零偏诊断（像素 BA）</h2>
    <div class="row">
      <label>当前标定机械臂：</label>
      <select id="armSel" onchange="render()">
        <option value="piper">PiPER（6轴 · 先采）</option>
        <option value="nero">NERO（7轴 · 后采）</option>
      </select>
      <label>零偏模式：</label>
      <select id="offMode">
        <option value="auto">自动推荐（0偏置 vs 中间轴）</option>
        <option value="zero">强制 0 偏置</option>
        <option value="middle">启用中间轴零偏辨识</option>
      </select>
    </div>
    <img id="imgD405" class="preview" src="/api/preview/D405.jpg" alt="D405 Preview" />
    <div class="row">
      <button id="btnHold" class="green" onclick="armHold('enable')">固定（锁住当前姿态）</button>
      <button id="btnRelease" class="danger" onclick="armHold('disable')">结束固定（自由拖动）</button>
      <span id="armHoldBadge" class="badge">状态未知</span>
      <span class="muted">点「结束固定」前请先用手托稳机械臂</span>
    </div>
    <div class="row">
      <button class="primary" onclick="capArm()">采集 1 帧（空格键）</button>
      <button onclick="delArm()">撤销最后 1 帧</button>
      <button class="green" onclick="solveArm()">求解当前臂 BA</button>
    </div>
    <div id="armStats" class="muted">等待采集…</div>
    <div id="armResult"></div>
    <div class="scroll"><table id="armTable"></table></div>
  </div>
</div>

<!-- Step 4: Dual-arm closed loop & export -->
<div class="card" style="margin-top:14px;">
  <h2>④ 双臂闭环实测验证（指尖对顶） & 一键写入 VRSER</h2>
  <div class="muted">两臂在空中 6~8 个不同高度/位置让夹爪指尖中心精确对顶（或共夹同一根短对齐销），直接实测世界系真实交接误差。即便未重拍手眼，也可直接验证/精化当前 VRSER 标定。</div>
  <div class="row">
    <button class="primary" onclick="capClosure()">采集 1 组指尖对顶</button>
    <button onclick="delClosure()">撤销最后 1 组</button>
    <label style="margin-left:8px;"><input type="checkbox" id="useRefine" /> 写入时启用闭环 MAP 精化</label>
    <button class="green" onclick="applyVrser()">一键备份并写入 VRSER/calibration.json</button>
  </div>
  <div id="closureSummary" class="muted">尚未采集双臂对准点。</div>
  <div class="scroll"><table id="closureTable"></table></div>
</div>

<div id="toast"></div>
<script>
let STATE = null;
function toast(msg, err=false){
  const el = document.getElementById('toast');
  el.textContent = msg; el.style.borderColor = err ? '#ef4444' : '#38bdf8';
  el.style.display = 'block';
  clearTimeout(window._tt); window._tt = setTimeout(()=>el.style.display='none', 4500);
}
async function post(url, body={}){
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const d = await r.json();
  if(!r.ok) throw new Error(d.error || ('HTTP '+r.status));
  return d;
}
function curArm(){ return document.getElementById('armSel').value; }
async function refresh(){
  try { STATE = await (await fetch('/api/status')).json(); render(); } catch(e){}
}
function refreshImages(){
  const ts = Date.now();
  document.getElementById('imgD455').src = '/api/preview/D455.jpg?t='+ts;
  document.getElementById('imgD405').src = '/api/preview/D405.jpg?t='+ts;
}
function render(){
  if(!STATE) return;
  document.getElementById('meta').textContent = `会话 ${STATE.session} · 标定板 ${STATE.board.model} (${STATE.board.squares.join('×')}, ${STATE.board.square_m*1000}mm)`;
  const pills = [];
  for(const role of ['D455','D405']){
    const c = STATE.cameras[role] || {};
    pills.push(`<span class="pill ${c.online?'ok':'err'}">${role}: ${c.online?'在线':'离线'}</span>`);
  }
  for(const arm of ['piper','nero']){
    const r = STATE.robots[arm] || {};
    const done = STATE.arms[arm].result && STATE.arms[arm].result.passed;
    pills.push(`<span class="pill ${r.ok?'ok':'err'}">${arm.toUpperCase()}: ${r.ok?'在线':'离线'} · ${STATE.arms[arm].count}帧${done?' ✓':''}</span>`);
  }
  document.getElementById('healthPills').innerHTML = pills.join('');

  // D455
  const d4 = STATE.d455;
  let d4Html = `开始参考：<b>${d4.start_count}</b> 帧 · 结束复检：<b>${d4.end_count}</b> 帧`;
  if(d4.result){
    const zmm = (d4.result.world_from_d455[2][3]*1000).toFixed(1);
    d4Html += ` · <span class="badge ok">已求解</span> 重投影 <b>${d4.result.reprojection_rms_px} px</b> · D455 高度 Z=<b>${zmm} mm</b>`;
  }
  if(d4.drift_check){
    d4Html += `<br><span class="badge ${d4.drift_check.ok?'ok':'err'}">${d4.drift_check.message}</span>`;
  }
  document.getElementById('d455Info').innerHTML = d4Html;

  // Arm
  const arm = curArm();
  const ad = STATE.arms[arm];
  const r = STATE.robots[arm];
  const cs = (r && r.control_status) || {};
  const badge = document.getElementById('armHoldBadge');
  if(cs.ready){
    badge.className = 'badge ok';
    badge.textContent = `${arm.toUpperCase()} 已固定（${cs.enabled_joints}/${cs.joint_count}轴）`;
  } else if(cs.joint_count && cs.enabled_joints === 0){
    badge.className = 'badge warn';
    badge.textContent = `${arm.toUpperCase()} 未固定（可自由拖动）`;
  } else {
    badge.className = 'badge';
    badge.textContent = cs.message || `${arm.toUpperCase()} 状态未知`;
  }
  let stat = `已采 <b>${ad.count}</b> 帧（建议 18~20 帧，至少 ${ad.min_samples} 帧）`;
  if(r && r.joints_deg) stat += ` · 当前原始角 <span class="mono">[${r.joints_deg.join(', ')}]°</span>`;
  if(ad.joint_spans_deg) stat += `<br>各轴已覆盖跨度：<span class="mono">${ad.joint_spans_deg.map((v,i)=>`J${i+1}:${v}°`).join(' ')}</span>`;
  document.getElementById('armStats').innerHTML = stat;

  const res = ad.result;
  if(res){
    const cmp = res.metrics.comparison;
    const rows = res.joint_diagnosis.map(j =>
      `<tr><td>${j.joint}</td><td>${j.identifiable?'可辨识':'吸收'}</td><td class="mono">${j.estimated_offset_deg>=0?'+':''}${j.estimated_offset_deg}° ± ${j.sigma_deg}°</td><td class="mono"><b>${j.applied_offset_deg>=0?'+':''}${j.applied_offset_deg}°</b></td><td>${j.significant?'<span class="badge warn">显著</span>':j.note}</td></tr>`
    ).join('');
    document.getElementById('armResult').innerHTML = `
      <div style="margin:8px 0;padding:8px 10px;background:#0f172a;border:1px solid ${res.passed?'#22c55e':'#f59e0b'};border-radius:8px;">
        <span class="badge ${res.passed?'ok':'warn'}">${res.passed?'通过':'待改进'}</span> <b>${res.reason}</b><br>
        <span class="muted">对比（留出集）：0 偏置 <b>${cmp.zero_offset_holdout.rms_mm} mm / ${cmp.zero_offset_holdout.rms_deg}° / ${cmp.zero_offset_holdout.reprojection_rms_px} px</b> ｜ 中间轴零偏 <b>${cmp.middle_offset_holdout.rms_mm} mm / ${cmp.middle_offset_holdout.rms_deg}° / ${cmp.middle_offset_holdout.reprojection_rms_px} px</b>（当前采用：<b>${res.offset_mode_used}</b>）</span>
        <table><tr><th>轴</th><th>性质</th><th>辨识零偏 ± σ</th><th>当前采用</th><th>说明</th></tr>${rows}</table>
      </div>`;
  } else {
    document.getElementById('armResult').innerHTML = '';
  }

  const per = res ? Object.fromEntries(res.per_sample.map(x=>[x.index, x])) : {};
  document.getElementById('armTable').innerHTML = `<tr><th>#</th><th>角点</th><th>单帧px</th><th>BA残差</th><th>操作</th></tr>` +
    ad.samples.slice().reverse().map(s => {
      const p = per[s.index];
      const bad = p && (p.pos_mm > 4.0 || p.reprojection_px > 2.0);
      const baTxt = p ? `<span class="mono ${bad?'badge err':''}">${p.pos_mm}mm / ${p.rot_deg}° / ${p.reprojection_px}px</span>` : '—';
      return `<tr><td>${s.index}</td><td>${s.corners}</td><td class="mono">${s.reprojection_px}</td><td>${baTxt}</td><td><button onclick="delArm('${s.id}')">删</button></td></tr>`;
    }).join('');

  // Closure
  const cl = STATE.closure;
  if(cl.eval){
    const ev = cl.eval;
    let html = `已采 <b>${ev.count}</b> 组对准点（基准确认源：${ev.source}） · 当前实机双爪距离 RMS=<b>${ev.rms_mm} mm</b> · Max=<b>${ev.max_mm} mm</b> · 平均偏差 (PiPER-NERO) <span class="mono">[${ev.mean_delta_mm.join(', ')}] mm</span>`;
    if(cl.refine){
      const rf = cl.refine;
      html += `<br><span class="badge ${rf.loocv_rms_mm<=2.5?'ok':'warn'}">闭环 MAP 精化留一法 LOOCV：RMS ${rf.loocv_rms_mm} mm / Max ${rf.loocv_max_mm} mm</span> · 拟合后 RMS <b>${rf.after.rms_mm} mm</b> · 底座微调 PiPER(${rf.base_shifts.piper.pos_mm}mm/${rf.base_shifts.piper.rot_deg}°) NERO(${rf.base_shifts.nero.pos_mm}mm/${rf.base_shifts.nero.rot_deg}°)`;
    }
    document.getElementById('closureSummary').innerHTML = html;
    document.getElementById('closureTable').innerHTML = `<tr><th>#</th><th>PiPER TCP / mm</th><th>NERO TCP / mm</th><th>差值 (P-N) / mm</th><th>3D距离</th><th>反向夹角</th></tr>` +
      ev.points.map(p => `<tr><td>${p.index}</td><td class="mono">${p.piper_tcp_mm.join(', ')}</td><td class="mono">${p.nero_tcp_mm.join(', ')}</td><td class="mono">${p.delta_piper_minus_nero_mm.join(', ')}</td><td><b>${p.distance_mm} mm</b></td><td>${p.opposite_axis_err_deg}°</td></tr>`).join('');
  } else {
    document.getElementById('closureSummary').textContent = '尚未采集双臂指尖对准点。';
    document.getElementById('closureTable').innerHTML = '';
  }
}

async function newSession(){
  try { await post('/api/new'); toast('已新建标定会话'); refresh(); } catch(e){ toast(e.message, true); }
}
async function capD455(phase){
  try { toast('正在采集 D455 5 帧…'); await post('/api/d455/capture', {phase, count:5}); toast('D455 采集完成'); refresh(); } catch(e){ toast(e.message, true); }
}
async function armHold(action){
  const arm = curArm();
  const b1 = document.getElementById('btnHold'), b2 = document.getElementById('btnRelease');
  b1.disabled = b2.disabled = true;
  try {
    toast(action === 'enable' ? `正在固定 ${arm.toUpperCase()} 当前姿态…` : `正在释放 ${arm.toUpperCase()}（请托稳机械臂）…`);
    const r = await post('/api/arm/hold', {arm, action});
    toast(r.message);
    refresh();
  } catch(e){
    toast(e.message, true);
  } finally {
    b1.disabled = b2.disabled = false;
  }
}
async function capArm(){
  try { const r = await post('/api/arm/capture', {arm:curArm()}); toast(`${curArm().toUpperCase()} 已保存第 ${r.count} 帧（${r.sample.corners} 角点 / ${r.sample.reprojection_px} px）`); refresh(); } catch(e){ toast(e.message, true); }
}
async function delArm(id=null){
  try { await post('/api/arm/delete', {arm:curArm(), id}); toast('已删除样本'); refresh(); } catch(e){ toast(e.message, true); }
}
async function solveArm(){
  try { toast('正在运行像素重投影 BA 求解…'); const r = await post('/api/arm/solve', {arm:curArm(), offset_mode:document.getElementById('offMode').value}); toast(r.reason, !r.passed); refresh(); } catch(e){ toast(e.message, true); }
}
async function capClosure(){
  try { const r = await post('/api/closure/capture'); toast(`已采集第 ${r.count} 组双臂对顶点`); refresh(); } catch(e){ toast(e.message, true); }
}
async function delClosure(){
  try { await post('/api/closure/delete'); toast('已撤销最后一组对顶点'); refresh(); } catch(e){ toast(e.message, true); }
}
async function applyVrser(){
  try {
    const use_closure = document.getElementById('useRefine').checked;
    const r = await post('/api/apply', {use_closure_refinement:use_closure, restart_vrser:true});
    toast(r.message);
  } catch(e){ toast(e.message, true); }
}

document.addEventListener('keydown', e => {
  if(e.code === 'Space' && !['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)){
    e.preventDefault(); capArm();
  }
});
refresh();
setInterval(refresh, 1200);
setInterval(refreshImages, 800);
</script>
</body>
</html>
"""


def make_handler(wb):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send_json(200, wb.status_payload())
            elif path in ("/api/preview/D455.jpg", "/api/preview/D405.jpg"):
                role = "D455" if "D455" in path else "D405"
                try:
                    jpg, _ = wb.live_preview(role)
                    self._send(200, jpg, "image/jpeg")
                except Exception as exc:
                    blank = np.full((240, 640, 3), (15, 23, 42), dtype=np.uint8)
                    cv2.putText(blank, f"{role}: unavailable", (24, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (148, 163, 184), 2)
                    cv2.putText(blank, str(exc)[:60], (24, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 116, 139), 1)
                    _, buf = cv2.imencode(".jpg", blank)
                    self._send(200, buf.tobytes(), "image/jpeg")
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/new":
                    with wb.lock:
                        st = wb._new_state(body.get("board"))
                    self._send_json(200, {"session": st["id"]})
                elif path == "/api/d455/capture":
                    res = wb.capture_d455(body.get("phase", "start"), int(body.get("count", 5)))
                    self._send_json(200, res)
                elif path == "/api/arm/hold":
                    res = wb.set_arm_hold(body["arm"], body["action"])
                    self._send_json(200, res)
                elif path == "/api/arm/capture":
                    res = wb.capture_arm_sample(body["arm"])
                    self._send_json(200, res)
                elif path == "/api/arm/delete":
                    res = wb.delete_arm_sample(body["arm"], body.get("id"))
                    self._send_json(200, res)
                elif path == "/api/arm/solve":
                    res = wb.solve_arm(body["arm"], body.get("offset_mode", "auto"))
                    self._send_json(200, res)
                elif path == "/api/closure/capture":
                    res = wb.capture_closure_pair()
                    self._send_json(200, res)
                elif path == "/api/closure/delete":
                    res = wb.delete_closure_pair(body.get("id"))
                    self._send_json(200, res)
                elif path == "/api/apply":
                    res = wb.apply_to_vrser(
                        use_closure_refinement=bool(body.get("use_closure_refinement", False)),
                        restart_vrser=bool(body.get("restart_vrser", True)),
                    )
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="VRSER lightweight ChArUco + closed-chain calibration workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8773)
    args = parser.parse_args()
    wb = CalibrationWorkbench(ROOT)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(wb))
    print(f"http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        wb.close()


if __name__ == "__main__":
    main()
