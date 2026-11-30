"""VRSER: native Viser dual-arm feedback and user-confirmed TCP control."""
from collections import deque
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import signal
import threading
import time

import numpy as np
from PIL import Image
import viser
from viser.extras import ViserUrdf

from vrser.hardware.bridge import Feedback, Cameras
from vrser.kinematics.collisions import CollisionPreview, d455_support_mesh
from vrser.kinematics.kinematics import Model, matrix, quaternion, corrected_angles, gap, nominal_fk
from vrser.ui.tcp_control import TCPControl
from vrser.hardware.connections import ConnectionPanel
from vrser.ui.pick_panel import PickPanel
from vrser.ui.workspace_cloud import build_workspace_cloud, load_workspace_roi, polygon_wireframe

from vrser.paths import PROJECT_ROOT as ROOT, config_file
NAMES={"piper":"PiPER", "nero":"NERO"}
COLORS={"piper":(69,164,235),"nero":(239,164,58)}
D455_SUPPORT_COLOR=(106,119,135)


def load_calibration():
    data=json.loads(config_file(ROOT, "calibration.json").read_text())
    if not all(data["arms"][a]["passed"] for a in NAMES):
        raise ValueError("Both hand-eye calibrations must have passed")
    if not data.get("external_camera",{}).get("passed"):
        raise ValueError("D455 calibration missing")
    transforms=data["transforms"]
    for a in NAMES:
        matrix(transforms[f"world_from_{a}_base"])
    if max(gap(matrix(transforms["world_from_piper_base"]) @ matrix(transforms["piper_base_from_nero_base"]),
               transforms["world_from_nero_base"])) > 1e-3:
        raise ValueError("Calibration transform loop does not close")
    return data


class Viewer:
    def __init__(self):
        self.config=json.loads(config_file(ROOT, "config.json").read_text())
        self.calibration=load_calibration()
        self.wrist_camera_enabled=bool(self.config.get("wrist_camera_enabled",False))
        self.camera_roles=("D455","D405") if self.wrist_camera_enabled else ("D455",)
        roi_path=ROOT/"records/workspace-roi.json"
        self.workspace_roi=load_workspace_roi(roi_path) if roi_path.is_file() else None
        self.support_mesh=d455_support_mesh(self.calibration)
        self.closed=threading.Event(); self.lock=threading.RLock()
        self.health={"ready":False,"read_only":False,"planning_enabled":True,"updated_at":None,
                     "session":self.calibration["session"],"robots":{},"cameras":{},
                     "workspace_cloud":{"enabled":self.workspace_roi is not None,"points":0,"error":"等待 D455 对齐深度帧"},
                     "collision":{"valid":False,"reason":"等待两臂反馈"}}
        self.frames={}; self.states={}; self.last_q={}; self.last_image_stamp={}
        self.last_cloud_stamp=None; self.last_rgbd_frame=None; self.cloud_dirty=True
        self.workspace_cloud=None; self.workspace_cloud_count=0; self.workspace_cloud_points=None
        self.last_feedback={}
        self.trail_points={a:deque(maxlen=400) for a in NAMES}
        self.models={a:Model(ROOT/"models"/f"{a}.urdf") for a in NAMES}
        self.feedback=Feedback(ROOT,self.config)
        self.cameras=Cameras(self.config["data_url"],self.config["image_hz"],roles=self.camera_roles,rgbd_roles=("D455",))
        self.server=viser.ViserServer(host=self.config["viewer_host"],port=self.config["viewer_port"],label="VRSER · 双臂数字孪生")
        self.server.initial_camera.position=(1.6,2.0,1.4)
        self.server.initial_camera.look_at=(0.,.10,.25)
        self.server.initial_camera.up_direction=(0.,0.,1.)
        self.server.initial_camera.fov=math.radians(55.)
        self.server.gui.configure_theme(control_width="large",dark_mode=False,
                                        show_share_button=False,brand_color=(25,111,132))
        self.server.gui.main_panel.dock_right()
        self.server.gui.set_panel_label("VRSER · 双臂工作台")
        self.server.scene.set_up_direction("+z")
        self._make_scene()
        self._make_gui()
        self._restore_cached_pose()
        self.server.on_client_connect(self._on_connect)
        self._set_camera(None)
        self.collision_engine=CollisionPreview(self.models, self.support_mesh)
        self.collision_thread=threading.Thread(target=self._collision_loop,daemon=True,name="FCL-preview")
        self.collision_thread.start()
        self._serve_health()
        self.health["ready"]=True
        self.health["model_manifest"]=json.loads((ROOT/"models/manifest.json").read_text())

    def _pose(self,name,t,**kwargs):
        return self.server.scene.add_frame(name,wxyz=quaternion(t),position=matrix(t)[:3,3],**kwargs)

    def _make_scene(self):
        scene=self.server.scene
        self.grid=scene.add_grid("/reference_grid",width=1.8,height=1.5,cell_size=.05,section_size=.25,
                                 cell_color=(211,222,225),section_color=(152,179,188),
                                 plane_color=(240,244,245),plane_opacity=.25,shadow_opacity=.15)
        self.origin=scene.add_frame("/board_origin",axes_length=.09,axes_radius=.002)
        self.board_label=scene.add_label("/board_label","世界原点 · Z=0",position=(.025,-.075,.015))
        self.base_frames={}; self.urdfs={}; self.tcp_frames={}; self.tcp_labels={}; self.arm_labels={}; self.trails={}
        self.model_counts={}
        for arm in NAMES:
            base=matrix(self.calibration["transforms"][f"world_from_{arm}_base"])
            self.base_frames[arm]=self._pose(f"/{arm}",base,show_axes=True,axes_length=.08,axes_radius=.002)
            # Use Viser's upstream URDF renderer and controls, not a custom JS app.
            self.urdfs[arm]=ViserUrdf(self.server,ROOT/"models"/f"{arm}.urdf",root_node_name=f"/{arm}",
                                     load_collision_meshes=True,collision_mesh_color_override=(*[v/255. for v in COLORS[arm]],.22))
            self.urdfs[arm].show_collision=False
            self.arm_labels[arm]=scene.add_label(f"/{arm}/label",f"{NAMES[arm]} · 等待反馈",position=(0.,0.,.13))
            self.tcp_frames[arm]=scene.add_frame(f"/{arm}_tcp",axes_length=.045,axes_radius=.0015,visible=False)
            self.tcp_labels[arm]=scene.add_label(f"/{arm}_tcp_label",f"{NAMES[arm]} TCP",visible=False)
            self.trails[arm]=scene.add_line_segments(f"/{arm}_trail",points=np.zeros((1,2,3),dtype=np.float32),
                                                    colors=COLORS[arm],thickness=2.,thickness_units="screen",visible=False)
            geom=self.urdfs[arm]._urdf.scene.geometry
            self.model_counts[arm]={"meshes":len(geom),"faces":sum(len(m.faces) for m in geom.values())}
        camera_pose=matrix(self.calibration["transforms"]["world_from_d455"])
        self.d455_frame=self._pose("/d455",camera_pose,show_axes=True,axes_length=.06,axes_radius=.0015)
        self.d455_frustum=scene.add_camera_frustum("/d455/view",fov=math.radians(58.),aspect=16/9,scale=.13,
                                                 color=(43,145,132),thickness=1.5,thickness_units="screen")
        scene.add_label("/d455/label","D455 · 固定光学中心",position=(0.,-.035,0.))
        self.d455_support=scene.add_mesh_simple(
            "/d455_support", self.support_mesh.vertices, self.support_mesh.faces,
            color=D455_SUPPORT_COLOR, receive_shadow=False)
        self.wrist_frame=scene.add_frame("/wrist_camera",axes_length=.045,axes_radius=.001,visible=False)
        self.wrist_frustum=scene.add_camera_frustum("/wrist_camera/view",fov=math.radians(58.),aspect=16/9,
                                                  scale=.08,color=(155,106,210),thickness=1.,thickness_units="screen")
        self.wrist_label=scene.add_label("/wrist_camera/label","D405 · 腕部相机",position=(0.,-.025,0.))
        if self.workspace_roi is not None:
            z_lo,z_hi=self.workspace_roi["z_range_m"]
            wire_z_lo=max(self.workspace_roi["table_z_m"]+.001,z_lo)
            segments=polygon_wireframe(self.workspace_roi["polygon_xy_m"],wire_z_lo,z_hi)
            self.workspace_roi_lines=scene.add_line_segments(
                "/workspace_roi",points=segments,colors=(20,184,166),thickness=2.,thickness_units="screen",visible=True)
            center_xy=self.workspace_roi["polygon_xy_m"].mean(axis=0)
            self.workspace_roi_label=scene.add_label(
                "/workspace_roi_label","工作区点云裁剪框",
                position=(float(center_xy[0]),float(center_xy[1]),float(wire_z_lo)+.012))
        else:
            self.workspace_roi_lines=None
            self.workspace_roi_label=None

    def _make_gui(self):
        gui=self.server.gui
        self.overall=gui.add_markdown("正在连接实物反馈…")
        self.connection_panel=ConnectionPanel(self)
        self.view_button=gui.add_button("恢复总览视角")
        self.view_button.on_click(lambda event:self._set_camera(event.client))
        tabs=gui.add_tab_group()
        self.robot_gui={}; self.camera_gui={}; self.visibility={}
        self.tcp_control=TCPControl(self,tabs)
        self.pick_panel=PickPanel(self,tabs)
        with tabs.add_tab("实时状态"):
            self.collision_gui=gui.add_markdown("碰撞距离：等待反馈")
            for arm in NAMES:
                with gui.add_folder(f"{NAMES[arm]} · {6 if arm=='piper' else 7}轴"):
                    self.robot_gui[arm]={"status":gui.add_markdown("等待 CAN 反馈"),
                                         "joints":gui.add_text("关节角 / °","—",multiline=True,disabled=True),
                                         "tcp":gui.add_text("TCP 世界坐标 / mm","—",disabled=True),
                                         "gripper":gui.add_text("夹爪开度 / mm","—",disabled=True)}
            with gui.add_folder("标定与数据",expand_by_default=False):
                cfg = self.calibration["config"]
                joff = cfg.get("joint_offsets_deg")
                if joff:
                    p_txt = ", ".join(f"{v:+.2f}" for v in joff.get("piper", [0]*6))
                    n_txt = ", ".join(f"{v:+.2f}" for v in joff.get("nero", [0]*7))
                    off_md = f"PiPER 零偏 `[{p_txt}]°`\n\nNERO 零偏 `[{n_txt}]°`"
                else:
                    off_md = f"PiPER J4 **{cfg.get('piper_j4_offset_deg', 0.0):+.2f}°** · NERO J2 **{cfg.get('nero_j2_offset_deg', 0.0):+.2f}°**"
                gui.add_markdown(f"标定会话：`{self.calibration['session']}`\n\n两底座间距 **{self.calibration['transforms']['base_origin_distance_m']*1000:.1f} mm**\n\n{off_md}\n\nTCP 使用同款夹爪的官方标称尺寸。")
                gui.add_markdown("[新版轻量标定工作台](http://127.0.0.1:8773) · [原双臂标定工作台](http://127.0.0.1:8766/dual-arm)\n\n网格表示标定板 Z=0 参考平面。")
        with tabs.add_tab("相机"):
            for role in self.camera_roles:
                with gui.add_folder(role):
                    self.camera_gui[role]={"status":gui.add_markdown("等待画面"),
                                           "image":gui.add_image(np.zeros((180,320,3),dtype=np.uint8),label=role,format="jpeg",jpeg_quality=80,visible=False)}
            with gui.add_folder("工作区实时点云"):
                self.cloud_status=gui.add_markdown(
                    "等待 D455 对齐深度帧…\n\n*工作区仅用于裁剪点云显示，不限制机械臂运动。*"
                    if self.workspace_roi is not None else "未找到 `records/workspace-roi.json`")
                z_lo_mm=round(self.workspace_roi["z_range_m"][0]*1000.) if self.workspace_roi else -25
                z_hi_mm=round(self.workspace_roi["z_range_m"][1]*1000.) if self.workspace_roi else 450
                self.cloud_z_min=gui.add_slider("最低高度 Z / mm",min=-50,max=200,step=5,initial_value=z_lo_mm)
                self.cloud_z_max=gui.add_slider("最高高度 Z / mm",min=50,max=800,step=10,initial_value=z_hi_mm)
                self.cloud_point_size=gui.add_slider("点云尺寸 / mm",min=1.0,max=8.0,step=0.5,initial_value=2.5)
                self.cloud_voxel_mm=gui.add_slider("体素降采样 / mm",min=0.0,max=6.0,step=0.5,initial_value=1.5)
                self.cloud_filter_edges=gui.add_checkbox("剔除边缘飞点",True)
                for ctrl in (self.cloud_z_min,self.cloud_z_max,self.cloud_point_size,self.cloud_voxel_mm,self.cloud_filter_edges):
                    ctrl.on_update(lambda event:self._mark_cloud_dirty())
        with tabs.add_tab("显示"):
            for key,label,initial in [("visual","机械臂外观",True),("collision","碰撞网格",False),
                                      ("point_cloud","工作区彩色点云",True),("workspace_roi","工作区裁剪框",True),
                                      ("axes","底座与 TCP 坐标轴",True),("trails","TCP 运动轨迹",True),
                                      ("cameras","相机位置、视锥与支撑杆",True),("grid","标定参考网格",True)]:
                self.visibility[key]=gui.add_checkbox(label,initial)
                self.visibility[key].on_update(lambda event:self._apply_visibility())
            clear=gui.add_button("清空 TCP 轨迹")
            clear.on_click(lambda event:self._clear_trails())
            top=gui.add_button("俯视工作台")
            top.on_click(lambda event:self._set_camera(event.client,top=True))
            gui.add_markdown("显示设置只改变视图。实机运动请使用‘TCP 控制’页中的规划与确认按钮。")
        self._apply_visibility()

    def _set_camera(self,client,top=False):
        targets=[client] if client is not None else list(self.server.get_clients().values())
        with self.lock:
            points=[frame[:3,3].copy() for frames in self.frames.values() for frame in frames.values()]
        if not points:
            for arm,row in self.feedback.snapshot().items():
                base=matrix(self.calibration["transforms"][f"world_from_{arm}_base"])
                if row.get("ok") and row.get("joints_deg"):
                    q=corrected_angles(arm,row["joints_deg"],self.calibration["config"])
                    points.extend((base@f)[:3,3] for f in self.models[arm].frames(np.radians(q)).values())
                else: points.append(base[:3,3])
        points.append(matrix(self.calibration["transforms"]["world_from_d455"])[:3,3])
        points=np.asarray(points)
        lower,upper=points.min(axis=0)-.10,points.max(axis=0)+.10
        center=(lower+upper)/2.
        corners=np.array([[x,y,z] for x in (lower[0],upper[0]) for y in (lower[1],upper[1]) for z in (lower[2],upper[2])])
        direction=np.array([0.,0.,1.]) if top else np.array([1.6,2.0,1.15])
        direction/=np.linalg.norm(direction)
        up=np.array([0.,1.,0.]) if top else np.array([0.,0.,1.])
        right=np.cross(-direction,up); right/=np.linalg.norm(right)
        vertical=np.cross(right,-direction)
        for target in targets:
            fov=math.radians(55.)
            aspect=max(.25,float(target.camera.aspect))
            delta=corners-center
            depths=delta@direction
            distance=1.08*float(np.max(depths+np.maximum(np.abs(delta@right)/(math.tan(fov/2)*aspect),np.abs(delta@vertical)/math.tan(fov/2))))
            target.camera.position=center+direction*max(distance,.8)
            target.camera.look_at=center
            target.camera.up_direction=up
            target.camera.fov=fov

    def _on_connect(self,client):
        self._set_camera(client)

    def _restore_cached_pose(self):
        """Show a clearly stale last measured pose after restart, never an invented live pose."""
        cache=ROOT/"records/last-feedback.json"
        if cache.exists():
            try:self.last_feedback=json.loads(cache.read_text())
            except (ValueError,OSError):pass
        # Migrate actual feedback already saved in the execution records.
        for record in (ROOT/"records/plans").glob("*/execution.json"):
            try:
                data=json.loads(record.read_text())
                rows=data.get("final_rows") or data.get("feedback_at_stop") or {}
                for arm,row in rows.items():
                    if row.get("ok") and row.get("joints_deg") and (row.get("joint_timestamp") or row.get("timestamp",0))>(self.last_feedback.get(arm,{}).get("joint_timestamp") or self.last_feedback.get(arm,{}).get("timestamp",0)):
                        self.last_feedback[arm]=row
            except (ValueError,OSError):pass
        for arm,row in self.last_feedback.copy().items():
            try:
                self._update_arm(arm,row)
                self.health["robots"][arm].update(online=False,error="缓存实测姿态，等待新鲜 CAN 反馈")
                self.arm_labels[arm].text=f"{NAMES[arm]} · 缓存实测姿态"
            except Exception:logging.exception("Cached pose unavailable: %s",arm)

    def _clear_trails(self):
        for points in self.trail_points.values(): points.clear()
        for handle in self.trails.values(): handle.visible=False

    def _mark_cloud_dirty(self):
        self.cloud_dirty=True

    def _apply_visibility(self):
        value={k:v.value for k,v in self.visibility.items()}
        for arm in NAMES:
            self.urdfs[arm].show_visual=value["visual"]
            self.urdfs[arm].show_collision=value["collision"]
            self.base_frames[arm].show_axes=value["axes"]
            self.tcp_frames[arm].show_axes=value["axes"]
            self.trails[arm].visible=value["trails"] and len(self.trail_points[arm])>1
        self.origin.visible=value["axes"]
        self.grid.visible=value["grid"]
        self.d455_frame.visible=value["cameras"]
        self.d455_support.visible=value["cameras"] or value["collision"]
        self.wrist_frame.visible=self.wrist_camera_enabled and value["cameras"] and getattr(self,"wrist_attached",False)
        if self.workspace_roi_lines is not None:
            self.workspace_roi_lines.visible=value["workspace_roi"]
            self.workspace_roi_label.visible=value["workspace_roi"]
        if self.workspace_cloud is not None:
            self.workspace_cloud.visible=value["point_cloud"] and self.workspace_cloud_count>0
        self.cloud_dirty=True

    def _serve_health(self):
        viewer=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                if self.path!="/health": self.send_error(404); return
                with viewer.lock: body=json.dumps(viewer.health,ensure_ascii=False,allow_nan=False).encode()
                self.send_response(200); self.send_header("Content-Type","application/json; charset=utf-8")
                self.send_header("Cache-Control","no-store"); self.send_header("Content-Length",str(len(body)))
                self.end_headers(); self.wfile.write(body)
        self.health_server=ThreadingHTTPServer((self.config["viewer_host"],self.config["health_port"]),Handler)
        threading.Thread(target=self.health_server.serve_forever,daemon=True).start()

    def _collision_loop(self):
        while not self.closed.wait(1./self.config["collision_hz"]):
            with self.lock:
                fresh=all(self.health["robots"].get(a,{}).get("online") for a in NAMES)
                frames={a:{k:v.copy() for k,v in f.items()} for a,f in self.frames.items()}
                states=deepcopy(self.states)
            if not fresh or len(frames)!=2 or any(time.time()-states[a]["timestamp"]>.4 for a in NAMES):
                result={"valid":False,"reason":"等待两臂新鲜且通过模型核对的反馈"}
            else:
                try:
                    result=self.collision_engine.evaluate(frames)
                    result["computed_at"]=time.time()
                except Exception as exc:
                    logging.exception("Collision preview failed")
                    result={"valid":False,"reason":str(exc)}
            with self.lock: self.health["collision"]=result

    def _update_arm(self,arm,row):
        gui=self.robot_gui[arm]
        online=bool(row.get("ok") and row.get("joints_deg"))
        info={"online":online,"interface":row.get("interface"),"timestamp":row.get("timestamp"),
              "error":row.get("error"),"gripper":row.get("gripper"),"controller_state":row.get("controller_state"),
              "joint_age_s":row.get("joint_age_s"),"rx_diagnostics":row.get("rx_diagnostics",{})}
        info["control_status"]=row.get("control_status",{})
        if online:
            raw=np.asarray(row["joints_deg"],dtype=float)
            q=corrected_angles(arm,raw,self.calibration["config"])
            grip=row["gripper"]; width=grip.get("model_width_m",0.) if grip.get("ok") else self.last_q.get(arm,{}).get("width",0.)
            local=self.models[arm].frames(np.radians(q),width)
            raw_fk=self.models[arm].frames(np.radians(raw))[f"link{len(raw)}"]
            residual=gap(raw_fk,row["base_from_tool"]) if row.get("base_from_tool") is not None else (None,None)
            info.update(raw_joints_deg=raw.tolist(),display_joints_deg=q.tolist(),fk_feedback_error_mm=residual[0],fk_feedback_error_deg=residual[1])
            model_residual=gap(raw_fk,nominal_fk(arm,raw))
            info.update(model_mdh_error_mm=model_residual[0],model_mdh_error_deg=model_residual[1])
            if model_residual[0]>1. or model_residual[1]>.1:
                online=False; info.update(online=False,error="模型与控制器法兰不一致，暂停更新")
            else:
                base=matrix(self.calibration["transforms"][f"world_from_{arm}_base"])
                frames={key:base@pose for key,pose in local.items()}
                q_map={f"joint{i+1}":value for i,value in enumerate(np.radians(q))}; q_map["gripper"]=width
                values=np.array([q_map[name] for name in self.urdfs[arm].get_actuated_joint_names()])
                self.urdfs[arm].update_cfg(values)
                # Verify Viser's loader's actual FK, not just the independent model.
                loaded=self.urdfs[arm]._urdf.get_transform(f"link{len(raw)}")
                helper_gap=gap(loaded,local[f"link{len(raw)}"])
                info.update(viewer_fk_error_mm=helper_gap[0],viewer_fk_error_deg=helper_gap[1])
                if helper_gap[0]>1e-3 or helper_gap[1]>1e-3:
                    raise ValueError(f"{arm}: Viser and independent model disagree")
                tcp=frames["tcp"]; self.tcp_frames[arm].wxyz=quaternion(tcp); self.tcp_frames[arm].position=tcp[:3,3]
                self.tcp_frames[arm].visible=True
                self.tcp_labels[arm].position=tcp[:3,3]+np.array([.01,.01,.02]); self.tcp_labels[arm].visible=True
                self.tcp_labels[arm].text=f"{NAMES[arm]} TCP"
                points=self.trail_points[arm]
                if not points or np.linalg.norm(points[-1]-tcp[:3,3])>.002:
                    points.append(tcp[:3,3].copy())
                if len(points)>1:
                    array=np.asarray(points,dtype=np.float32)
                    self.trails[arm].points=np.stack((array[:-1],array[1:]),axis=1)
                    self.trails[arm].visible=self.visibility["trails"].value
                self.last_q[arm]={"angles":q,"width":width}
                with self.lock: self.frames[arm]=frames; self.states[arm]=row
                if time.time()-(row.get("joint_timestamp") or row.get("timestamp") or 0)<.25:
                    self.last_feedback[arm]=deepcopy(row)
                xyz=tcp[:3,3]*1000.
                gui["tcp"].value="  ".join(f"{v:+.1f}" for v in xyz)
                gui["joints"].value="\n".join("   ".join(f"J{i+1} {raw[i]:+.1f}" for i in range(start,min(start+3,len(raw)))) for start in range(0,len(raw),3))
                gui["gripper"].value=f"{grip['width_mm']:.1f}" if grip.get("ok") else "反馈缺失 · 保留最近开度"
                gui["status"].content=f"🟢 **反馈在线** · {row['interface']} · {row.get('control_status',{}).get('message','等待使能反馈')}"
                self.arm_labels[arm].text=f"{NAMES[arm]} · 实时"
                info.update(tcp_world_mm=xyz.tolist(),nominal_tcp=True)
        if not online:
            gui["status"].content="🔴 **反馈离线** · "+str(info.get("error") or "等待数据")
            self.arm_labels[arm].text=f"{NAMES[arm]} · 离线缓存"
            self.tcp_labels[arm].text=f"{NAMES[arm]} TCP · 缓存"
        with self.lock: self.health["robots"][arm]=info

    def _update_workspace_cloud(self,frame):
        if self.workspace_roi is None:
            return
        z_min=float(self.cloud_z_min.value)/1000.
        z_max=max(z_min+.02,float(self.cloud_z_max.value)/1000.)
        if self.workspace_roi_lines is not None:
            wire_z_lo=max(self.workspace_roi["table_z_m"]+.001,z_min)
            self.workspace_roi_lines.points=polygon_wireframe(self.workspace_roi["polygon_xy_m"],wire_z_lo,z_max)
        if not self.visibility["point_cloud"].value:
            if self.workspace_cloud is not None:
                self.workspace_cloud.visible=False
            self.cloud_dirty=False
            with self.lock:
                self.health["workspace_cloud"]={"enabled":False,"points":0,"z_range_mm":[z_min*1000.,z_max*1000.],"error":None}
            return
        if frame is not None and frame.get("online") and frame.get("depth") is not None and frame.get("intrinsics"):
            self.last_rgbd_frame=frame
        source=self.last_rgbd_frame
        if source is None:
            err=(frame or {}).get("depth_error") or (frame or {}).get("error") or "等待 D455 对齐深度帧"
            self.cloud_status.content=f"🟠 {err}\n\n*工作区仅用于裁剪点云显示，不限制机械臂运动。*"
            with self.lock:
                self.health["workspace_cloud"]={"enabled":True,"points":0,"error":err}
            return
        stamp=source.get("captured_at")
        if not self.cloud_dirty and stamp==self.last_cloud_stamp:
            return
        started=time.monotonic()
        try:
            pts,cols=build_workspace_cloud(
                source["image"],source["depth"],source["depth_scale"],source["intrinsics"],
                self.calibration["transforms"]["world_from_d455"],
                self.workspace_roi["polygon_xy_m"],z_min,z_max,
                filter_edges=bool(self.cloud_filter_edges.value),
                voxel_m=float(self.cloud_voxel_mm.value)/1000.,
            )
            elapsed_ms=(time.monotonic()-started)*1000.
            self.workspace_cloud_count=len(pts)
            with self.lock:
                self.workspace_cloud_points=pts.copy() if len(pts)>0 else None
            if len(pts)>0:
                self.workspace_cloud=self.server.scene.add_point_cloud(
                    "/workspace_cloud",points=pts,colors=cols,
                    point_size=float(self.cloud_point_size.value)/1000.,
                    point_shape="rounded",precision="float32",point_shading="flat",
                    visible=self.visibility["point_cloud"].value,
                )
            elif self.workspace_cloud is not None:
                self.workspace_cloud.visible=False
            self.last_cloud_stamp=stamp
            self.cloud_dirty=False
            delta=source.get("delta_ms")
            delta_text=f" · 彩色/深度差 {delta:.1f} ms" if delta is not None else ""
            self.cloud_status.content=(
                f"🟢 **{len(pts):,} 点** · 耗时 {elapsed_ms:.1f} ms{delta_text}\n\n"
                f"Z 裁剪 `{z_min*1000:.0f} ~ {z_max*1000:.0f} mm` · 体素 `{self.cloud_voxel_mm.value:.1f} mm`\n\n"
                "*工作区仅用于裁剪点云显示，不限制机械臂运动。*"
            )
            with self.lock:
                self.health["workspace_cloud"]={
                    "enabled":True,"points":int(len(pts)),"captured_at":stamp,
                    "delta_ms":delta,"compute_ms":round(elapsed_ms,2),
                    "z_range_mm":[round(z_min*1000.,1),round(z_max*1000.,1)],
                    "voxel_mm":float(self.cloud_voxel_mm.value),
                    "filter_edges":bool(self.cloud_filter_edges.value),
                    "error":None,
                }
        except Exception as exc:
            logging.exception("Workspace cloud update failed")
            self.cloud_status.content=f"🔴 点云更新失败：{exc}"
            with self.lock:
                self.health["workspace_cloud"]={"enabled":True,"points":0,"error":str(exc)}

    def _update_cameras(self):
        self.wrist_attached=False
        snapshot=self.cameras.snapshot()
        for role,frame in snapshot.items():
            gui=self.camera_gui[role]; online=frame.get("online",False)
            with self.lock: self.health["cameras"][role]={k:v for k,v in frame.items() if k not in ("image","depth")}
            gui["image"].visible=online
            gui["status"].content=(f"🟢 {frame.get('serial')} · {frame.get('width')} × {frame.get('height')}" if online else "🔴 "+str(frame.get("error") or "离线"))
            if online and self.last_image_stamp.get(role)!=frame["captured_at"]:
                image=Image.fromarray(frame["image"]); image.thumbnail((512,288))
                rgb=np.array(image)
                gui["image"].image=rgb
                handle=self.d455_frustum if role=="D455" else self.wrist_frustum
                intr=frame.get("intrinsics")
                if intr:
                    handle.fov=2.*math.atan(intr["height"]/(2.*intr["fy"]))
                    handle.aspect=intr["width"]/intr["height"]
                self.last_image_stamp[role]=frame["captured_at"]
            if role=="D405" and self.wrist_camera_enabled and online:
                candidates=[a for a,r in self.calibration["arms"].items() if r.get("camera_serial")==frame.get("serial")]
                if len(candidates)==1:
                    arm=candidates[0]
                    with self.lock: link=self.frames.get(arm,{}).get(f"link{6 if arm=='piper' else 7}"); live=self.health["robots"].get(arm,{}).get("online")
                    if link is not None and live:
                        pose=link @ matrix(self.calibration["arms"][arm]["tool_from_camera"])
                        self.wrist_frame.wxyz=quaternion(pose); self.wrist_frame.position=pose[:3,3]
                        self.wrist_attached=True
                        self.wrist_label.text=f"D405 · {NAMES[arm]} 腕部"
                        gui["status"].content+=f"\n\n当前匹配 **{NAMES[arm]} 腕部标定**"
        self._update_workspace_cloud(snapshot.get("D455"))
        self.wrist_frame.visible=self.wrist_camera_enabled and self.visibility["cameras"].value and self.wrist_attached

    def run(self):
        last_gui=last_camera=last_record=last_link=0.
        while not self.closed.is_set():
            started=time.monotonic()
            rows=self.feedback.snapshot()
            for arm,row in rows.items():
                try: self._update_arm(arm,row)
                except Exception as exc:
                    logging.exception("Arm update failed: %s",arm)
                    with self.lock: self.health["robots"][arm]={"online":False,"error":str(exc)}
            now=time.monotonic()
            if now-last_link>1.:
                with self.lock:self.health["can_links"]=self.feedback.link_status()
                last_link=now
            if now-last_camera>.25:
                self._update_cameras(); last_camera=now
            if now-last_gui>.25:
                self.connection_panel.tick()
                self.tcp_control.tick()
                self.pick_panel.tick()
                with self.lock: statuses=deepcopy(self.health["robots"]); collision=dict(self.health["collision"])
                n=sum(r.get("online",False) for r in statuses.values())
                ready=sum(r.get("online",False) and r.get("control_status",{}).get("ready",False) for r in statuses.values())
                self.overall.content=f"{'🟢' if ready==2 else '🟠'} **{n}/2 在线 · {ready}/2 控制就绪** · TCP 拖动与规划"
                if collision.get("valid"):
                    text = "🔴 **双臂模型相交**" if collision["intersecting"] else f"双臂净距 **{collision['distance_mm']:.1f} mm**"
                    support = collision["d455_support"]
                    hit = any(row["intersecting"] for row in support.values())
                    distances = " · ".join(
                        f"{NAMES[arm]} {'相交' if row['intersecting'] else format(row['distance_mm'], '.1f') + ' mm'}"
                        for arm, row in support.items())
                    self.collision_gui.content = text + f"\n\n{'🔴 ' if hit else ''}D455 支撑杆 · {distances}"
                    self.d455_support.color = (210,56,53) if hit else D455_SUPPORT_COLOR
                else:
                    self.collision_gui.content = "碰撞距离：" + collision.get("reason","等待计算")
                    self.d455_support.color = D455_SUPPORT_COLOR
                last_gui=now
            with self.lock:
                if not all(self.health["robots"].get(a,{}).get("online") for a in NAMES):
                    self.health["collision"]={"valid":False,"reason":"等待两臂新鲜且通过模型核对的反馈"}
                self.health.update(updated_at=time.time(),model_geometry=self.model_counts,
                                   clients=len(self.server.get_clients()),wrist_camera_attached=self.wrist_attached)
                health=deepcopy(self.health)
            if now-last_record>2.:
                temp=ROOT/"records/health.tmp"
                temp.write_text(json.dumps(health,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
                temp.replace(ROOT/"records/health.json"); last_record=now
                cached=ROOT/"records/last-feedback.tmp"
                cached.write_text(json.dumps(self.last_feedback,ensure_ascii=False,allow_nan=False))
                cached.replace(ROOT/"records/last-feedback.json")
            self.closed.wait(max(.001,1./self.config["feedback_hz"]-(time.monotonic()-started)))

    def close(self):
        self.closed.set(); self.connection_panel.close(); self.tcp_control.close(); self.pick_panel.close(); self.feedback.close(); self.cameras.closed.set()
        self.health_server.shutdown(); self.server.stop()


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    viewer=Viewer()
    signal.signal(signal.SIGTERM,lambda *_:viewer.closed.set())
    signal.signal(signal.SIGINT,lambda *_:viewer.closed.set())
    try: viewer.run()
    finally: viewer.close()


if __name__=="__main__": main()
