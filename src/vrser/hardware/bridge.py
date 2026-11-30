"""Receive-only CAN and existing RealSense service adapters. No transmit path."""
from copy import deepcopy
import io
import json
from pathlib import Path
from vrser.paths import config_file
import socket
import struct
import threading
import time
import urllib.request

import numpy as np
from PIL import Image
from vrser.hardware.can_reader import RobotPose, FRAME


def control_status(controller,drivers,count,now=None):
    now=time.time() if now is None else now
    ready={"ready":False,"enabled_joints":0,"joint_count":count,"message":"等待驱动器使能反馈"}
    if not controller or not 0<=now-controller.get("timestamp",0)<.4:return ready
    states=[drivers.get(i,{}) for i in range(1,count+1)]
    fresh=all(0<=now-r.get("timestamp",0)<.5 for r in states)
    enabled=sum(bool(r.get("enabled")) for r in states)
    ready["enabled_joints"]=enabled
    if not fresh:return ready
    if any(r.get("fault_bits") for r in states) or controller.get("error_code"):
        return {**ready,"message":"设备保护或驱动器故障"}
    if enabled!=count:return {**ready,"message":f"使能确认 {enabled}/{count} 轴"}
    if controller.get("status_code")!=0:return {**ready,"message":f"设备状态 {controller.get('status_code')}，控制未就绪"}
    if controller.get("mode_code")!=1 or controller.get("move_mode")!=1:
        return {**ready,"message":"已使能，等待切入 CAN 关节控制"}
    return {**ready,"ready":True,"message":"控制就绪 · CAN MOVE J"}


def decode_gripper(data):
    if len(data)!=8:
        raise ValueError("Gripper feedback must contain 8 bytes")
    value, effort, status, mode = struct.unpack(">ihBB",data)
    if mode != 0:
        return {"ok":False,"error":"夹爪返回角度模式，未转换为开度"}
    mm=value/1000.
    if not -.5 <= mm <= 150.:
        return {"ok":False,"error":"夹爪开度超出反馈解析范围"}
    return {"ok":True,"raw_width_mm":mm,"effort_raw":effort,"status":status,"error":None}


class GripperReader:
    def __init__(self,robot,calibration,*,arm=None,calibration_path=None):
        self.robot,self.calibration=robot,calibration
        self.arm,self.calibration_path=arm,Path(calibration_path) if calibration_path else None
        self._cal_mtime=self.calibration_path.stat().st_mtime if self.calibration_path and self.calibration_path.is_file() else None
        self._cal_checked_at=time.monotonic()
        self._points_arr=self._compile_points(calibration)
        self.closed=threading.Event()
        self.lock=threading.Lock()
        self.state={"ok":False,"error":"等待夹爪反馈"}
        self.thread=threading.Thread(target=self._run,daemon=True,name="gripper-rx")

    @staticmethod
    def _compile_points(calibration):
        points=(calibration or {}).get("points_mm")
        return np.asarray(points,dtype=float) if points else None

    def _reload_calibration(self):
        if not self.calibration_path or not self.arm:
            return
        now=time.monotonic()
        if now-self._cal_checked_at<.5:
            return
        self._cal_checked_at=now
        try:
            mtime=self.calibration_path.stat().st_mtime
        except OSError:
            return
        if mtime==self._cal_mtime:
            return
        try:
            loaded=json.loads(self.calibration_path.read_text()).get(self.arm)
            if isinstance(loaded,dict):
                self.calibration=loaded
                self._points_arr=self._compile_points(loaded)
                self._cal_mtime=mtime
        except (OSError,ValueError):
            pass

    def _run(self):
        while not self.closed.is_set():
            try:
                interface=self.robot._resolve_interface()
                with socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock:
                    mask=socket.CAN_SFF_MASK|socket.CAN_EFF_FLAG|socket.CAN_RTR_FLAG
                    sock.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,struct.pack("=II",0x2A8,mask))
                    sock.settimeout(.25)
                    sock.bind((interface,))
                    while not self.closed.is_set():
                        try: packet=sock.recv(FRAME.size)
                        except TimeoutError: continue
                        if len(packet)!=FRAME.size: continue
                        ident,length,data=FRAME.unpack(packet)
                        if ident!=0x2A8 or length!=8: continue
                        self._reload_calibration()
                        state=decode_gripper(data)
                        state.update(timestamp=time.time(),interface=interface)
                        if state["ok"]:
                            points=self._points_arr
                            mm=state["raw_width_mm"]
                            if points is not None:
                                mm=float(np.interp(mm,points[:,0],points[:,1]))
                            state.update(width_mm=mm,model_width_m=float(np.clip(mm*.001,0.,.1)),
                                         width_source=self.calibration.get("status","raw SDK width"))
                        with self.lock: self.state=state
            except OSError as exc:
                with self.lock: self.state={"ok":False,"error":str(exc)}
                self.closed.wait(.5)

    def snapshot(self):
        with self.lock: state=dict(self.state)
        if state.get("ok") and time.time()-state["timestamp"]>.5:
            return {**state,"ok":False,"error":"夹爪反馈已过期"}
        return state


class Feedback:
    def __init__(self,root,config,*,include_poses=True):
        root=Path(root)
        self.root,self.config=root,deepcopy(config)
        cal_path=config_file(root, "gripper_calibration.json")
        widths=json.loads(cal_path.read_text())
        self.robots={a:RobotPose(adapter_serial=config["adapters"][a],joint_count=n,include_poses=include_poses).start()
                     for a,n in (("piper",6),("nero",7))}
        self.grippers={a:GripperReader(robot,widths[a],arm=a,calibration_path=cal_path) for a,robot in self.robots.items()}
        for reader in self.grippers.values(): reader.thread.start()

    def snapshot(self):
        result={}
        for arm,reader in self.robots.items():
            # Render at the latest complete joint packet's timestamp. Asking a
            # calibration reader for "now" can fall between joint packets and
            # incorrectly make an otherwise healthy arm flicker offline.
            with reader._lock:
                packet=reader._joints[-1] if reader._joints else None
                latest=packet[0] if packet else None
                controller=deepcopy(getattr(reader,"controller_state",None))
                drivers=deepcopy(getattr(reader,"driver_states",{}))
            target=latest if latest is not None and time.time()-latest<.12 else None
            row=reader.snapshot(target)
            if packet is not None and 0 <= time.time()-packet[0]<.12 and (not row.get("ok") or row.get("joints_deg") is None):
                # Display uses fresh complete joint packets directly. Flange
                # feedback remains separately timestamped for diagnostics; the
                # original 12ms image-calibration pairing gate is not relevant
                # to rendering and otherwise rejects healthy 13-20ms packets.
                pose_stamp=row.get("timestamp")
                row.update(ok=True,joints_deg=list(packet[1]),joint_timestamp=packet[0],
                           timestamp=pose_stamp or packet[0],
                           pose_joint_skew_s=abs(pose_stamp-packet[0]) if pose_stamp else None,
                           display_joint_source="fresh_complete_packet")
            if packet is not None:
                row["joint_age_s"]=max(0.,time.time()-packet[0])
            row["rx_diagnostics"]=deepcopy(getattr(reader,"rx_diagnostics",{}))
            angles=row.get("joints_deg")
            if row.get("ok") and (angles is None or len(angles)!=reader.joint_count):
                row.update(ok=False,error="等待完整且同步的关节反馈")
            row.update(interface=reader.interface,adapter_serial=reader.adapter_serial,
                       joint_count=reader.joint_count,gripper=self.grippers[arm].snapshot(),controller_state=controller,
                       control_status=control_status(controller,drivers,reader.joint_count))
            result[arm]=row
        return result

    def close(self):
        for reader in self.grippers.values(): reader.closed.set()
        for reader in self.robots.values(): reader.stop()

    def motion_snapshot(self):
        """Read the latest coherent joint packet without scanning camera-pose history."""
        result = {}
        for arm, reader in self.robots.items():
            with reader._lock:
                packet = reader._joints[-1] if reader._joints else None
                controller = dict(reader.controller_state) if reader.controller_state is not None else None
                drivers = {idx: dict(state) for idx, state in reader.driver_states.items()}
            stamp, joints, samples = packet if packet else (None, None, ())
            now = time.time()
            result[arm] = {
                "ok": stamp is not None and 0 <= now - stamp <= .15,
                "timestamp": stamp, "joint_timestamp": stamp,
                "joints_deg": list(joints) if joints is not None else None,
                "joint_sample_ns": list(samples), "interface": reader.interface,
                "controller_state": controller,
                "control_status": control_status(controller, drivers, reader.joint_count, now),
                "gripper": self.grippers[arm].snapshot(),
            }
        return result

    def link_status(self):
        """USB presence and SocketCAN link flags, independent of robot feedback."""
        states={}
        for arm,reader in self.robots.items():
            try:
                channel=reader._resolve_interface()
                node=Path('/sys/class/net')/channel
                up=bool(int((node/'flags').read_text().strip(),16)&1)
                counters={key:int((node/'statistics'/key).read_text()) for key in ('rx_packets','rx_errors','rx_dropped','tx_errors')}
                states[arm]={"present":True,"interface":channel,"up":up,"counters":counters}
            except (OSError,ValueError) as exc:
                states[arm]={"present":False,"up":False,"error":str(exc)}
        return states

    def reconnect(self,arms):
        """Restart selected receive-only sockets after explicit link activation."""
        for arm in arms:
            reader=self.robots[arm]
            reader.stop()
            with reader._lock:
                reader._poses.clear();reader._joints.clear();reader._statuses.clear()
                reader.controller_state=None
                reader.driver_states.clear()
                reader._error="正在重新连接，等待 CAN 反馈"
            reader.start()


class Cameras:
    """Reuse the sole existing RealSense owner, so devices are never double-opened."""
    def __init__(self,url,hz=2,roles=("D455","D405"),rgbd_roles=("D455",)):
        self.url=url.rstrip("/"); self.period=1./hz
        self.roles=tuple(roles); self.rgbd_roles=set(rgbd_roles)
        self.closed=threading.Event(); self.lock=threading.Lock()
        self.frames={role:{"online":False,"error":"等待相机服务"} for role in self.roles}
        self.thread=threading.Thread(target=self._run,daemon=True,name="camera-service-rx")
        self.thread.start()

    def _fetch_d455_rgbd(self):
        with urllib.request.urlopen(self.url+"/api/d455/rgbd",timeout=1.2) as response:
            payload=response.read()
        if len(payload)<8:
            raise ValueError("D455 RGB-D 响应不完整")
        meta_len,jpeg_len=struct.unpack("!II",payload[:8])
        if 8+meta_len+jpeg_len>len(payload):
            raise ValueError("D455 RGB-D 帧长度异常")
        meta=json.loads(payload[8:8+meta_len])
        stamp=float(meta["captured_at"])
        if time.time()-stamp>1.5:
            raise ValueError("相机画面已过期")
        jpeg_bytes=payload[8+meta_len:8+meta_len+jpeg_len]
        png_bytes=payload[8+meta_len+jpeg_len:]
        image=np.array(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))
        depth=np.asarray(Image.open(io.BytesIO(png_bytes)),dtype=np.uint16) if png_bytes else None
        return {**meta,"online":True,"image":image,"depth":depth,"error":None,"depth_error":None}

    def _run(self):
        while not self.closed.is_set():
            started=time.monotonic()
            try:
                with urllib.request.urlopen(self.url+"/api/dual/status",timeout=1.) as response:
                    status=json.load(response)
                for role in self.roles:
                    metadata=dict(status["cameras"].get(role,{}))
                    try:
                        if not metadata.get("online"): raise ValueError(metadata.get("error") or "相机离线")
                        if role=="D455" and role in self.rgbd_roles:
                            try:
                                metadata.update(self._fetch_d455_rgbd())
                            except Exception as depth_exc:
                                with urllib.request.urlopen(self.url+f"/api/raw/{role}.jpg",timeout=.8) as response:
                                    stamp=float(response.headers["X-Frame-Captured-At"])
                                    content=response.read()
                                if time.time()-stamp>1.5: raise ValueError("相机画面已过期")
                                image=np.array(Image.open(io.BytesIO(content)).convert("RGB"))
                                metadata.update(image=image,depth=None,captured_at=stamp,error=None,depth_error=str(depth_exc))
                        else:
                            with urllib.request.urlopen(self.url+f"/api/raw/{role}.jpg",timeout=.8) as response:
                                stamp=float(response.headers["X-Frame-Captured-At"])
                                content=response.read()
                            if time.time()-stamp>1.5: raise ValueError("相机画面已过期")
                            image=np.array(Image.open(io.BytesIO(content)).convert("RGB"))
                            metadata.update(image=image,depth=None,captured_at=stamp,error=None)
                    except Exception as exc:
                        metadata.update(online=False,image=None,depth=None,error=str(exc))
                    with self.lock: self.frames[role]=metadata
            except Exception as exc:
                with self.lock:
                    self.frames={r:{"online":False,"image":None,"depth":None,"error":"相机服务连接中断："+str(exc)} for r in self.roles}
            self.closed.wait(max(.01,self.period-(time.monotonic()-started)))

    def snapshot(self):
        with self.lock: frames={r:dict(v) for r,v in self.frames.items()}
        for row in frames.values():
            if row.get("online") and time.time()-row["captured_at"]>1.5:
                row.update(online=False,image=None,depth=None,error="画面已过期")
        return frames
