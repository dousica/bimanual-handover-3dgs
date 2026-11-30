"""Explicit SocketCAN connection, drive enable, and drive disable."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import sys
import uuid

ARMS=("piper","nero")
NAMES={"piper":"PiPER","nero":"NERO"}
IP="/usr/sbin/ip"
from vrser.paths import PROJECT_ROOT as ROOT, config_file


class ConnectError(RuntimeError):
    pass


class CANConnector:
    def __init__(self, feedback, notify, enable_controller=None, disable_controller=None):
        self.feedback,self.notify=feedback,notify
        self.enable_controller=enable_controller or self._enable
        self.disable_controller=disable_controller or self._disable
        self.lock=threading.RLock()
        self.cancel=threading.Event()
        self.thread=None
        self.process=None
        self.state={"busy":False,"arms":{},"message":"点击连接并使能，接入机械臂控制。"}

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def snapshot(self):
        with self.lock:return deepcopy(self.state)

    def _notice(self,arm,message,**details):
        with self.lock:
            self.state["message"]=message
            if arm:self.state["arms"][arm]={"message":message,**details}
            result=deepcopy(self.state)
        self.notify(result)

    def start(self,arms,action="enable"):
        arms=tuple(arms)
        if not arms or any(a not in ARMS for a in arms):raise ConnectError("未知机械臂")
        if action not in ("enable","disable"):raise ConnectError("未知连接操作")
        with self.lock:
            if self.busy:raise ConnectError("正在处理 CAN 控制，请等待或取消")
            self.cancel.clear()
            self.state={"busy":True,"arms":{},"requested_arms":list(arms),"started_at":time.time(),
                        "message":"正在检查 USB-CAN…","action":action}
            self.thread=threading.Thread(target=self._run,args=(arms,action),daemon=True,name="CAN-control")
            self.thread.start()

    def stop(self):
        self.cancel.set()

    def _command(self,args,timeout):
        if self.cancel.is_set():raise ConnectError("连接已取消")
        process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        with self.lock:self.process=process
        deadline=time.monotonic()+timeout
        try:
            while True:
                try:
                    out,err=process.communicate(timeout=.1)
                    return subprocess.CompletedProcess(args,process.returncode,out,err)
                except subprocess.TimeoutExpired:
                    if self.cancel.is_set() or time.monotonic()>deadline:
                        process.terminate()
                        try:process.communicate(timeout=2.)
                        except subprocess.TimeoutExpired:process.kill();process.communicate()
                        raise ConnectError("连接已取消" if self.cancel.is_set() else "系统授权超时，请再次点击连接并完成桌面授权")
        finally:
            with self.lock:self.process=None

    def _read_link(self,channel):
        result=self._command([IP,"-j","-details","link","show","dev",channel],2.)
        if result.returncode:raise ConnectError("读取 CAN 接口失败："+result.stderr.strip())
        row=json.loads(result.stdout)[0]
        info=row.get("linkinfo",{})
        if info.get("info_kind")!="can":raise ConnectError("解析到的接口不是 CAN")
        return {"up":"UP" in row.get("flags",[]),"bitrate":info.get("info_data",{}).get("bittiming",{}).get("bitrate")}

    def _activate(self,arm):
        reader=self.feedback.robots[arm]
        channel=reader._resolve_interface()
        link=self._read_link(channel)
        if link["up"]:
            if link["bitrate"]!=1000000:raise ConnectError(f"{channel} 已启用，但速率不是 1 Mbps；请先停止该接口的其他控制")
            return channel
        command=[IP,"link","set","dev",channel,"up","type","can","bitrate","1000000"]
        # Use system ip only, never a writable project script as root.
        if os.geteuid()==0:
            result=self._command(command,3.)
        else:
            result=self._command(["/usr/bin/sudo","-n",*command],3.)
            if result.returncode:
                if not shutil.which("pkexec"):raise ConnectError("启用 CAN 需要管理员权限，但系统没有 pkexec 授权组件")
                self._notice(arm,f"{NAMES[arm]} · 正在启用 {channel}；如弹出系统授权，请在桌面完成。",phase="authorization",interface=channel)
                result=self._command(["/usr/bin/pkexec","--disable-internal-agent",*command],45.)
        if result.returncode:
            if result.returncode in (126,127):raise ConnectError("系统授权未完成；请重新连接并完成桌面授权")
            raise ConnectError("启用 CAN 失败："+(result.stderr.strip() or f"退出码 {result.returncode}"))
        if reader._resolve_interface()!=channel:raise ConnectError("USB-CAN 在授权期间发生变化，请重新点击连接")
        confirmed=self._read_link(channel)
        if not confirmed["up"] or confirmed["bitrate"]!=1000000:raise ConnectError("系统未确认 CAN 已以 1 Mbps 启用")
        return channel

    def _enable(self,arm):
        return self._device_action(arm,"enable")

    def _disable(self,arm):
        return self._device_action(arm,"disable")

    def _device_action(self,arm,action):
        label="使能" if action=="enable" else "失能"
        directory=ROOT/"records/connections"/uuid.uuid4().hex[:12]
        directory.mkdir(parents=True)
        request=directory/"request.json";result_path=directory/"result.json"
        request.write_text(json.dumps({"arm":arm,"action":action,"config":self.feedback.config},ensure_ascii=False))
        result=self._command([sys.executable,"-m", "vrser.hardware.control_enable",str(request),str(result_path)],12.)
        (directory/"worker.log").write_text(result.stdout+result.stderr)
        if result.returncode or not result_path.exists():raise ConnectError(f"{label}进程未完成")
        answer=json.loads(result_path.read_text())
        if not answer.get("ok"):raise ConnectError(answer.get("error",f"设备未确认{label}"))
        return answer

    def _run(self,arms,action):
        try:
            for arm in arms:
                if self.cancel.is_set():break
                try:
                    if action=="disable":
                        self._notice(arm,f"{NAMES[arm]} · 正在失能…",phase="disabling")
                        disabled=self.disable_controller(arm)
                        if disabled.get("enabled_joints")!=0:raise ConnectError("设备未确认所有关节失能")
                        self._notice(arm,f"{NAMES[arm]} · 已断开控制并失能",phase="disabled",
                                     online=True,control_ready=False)
                        continue
                    self._notice(arm,f"正在连接 {NAMES[arm]}…",phase="connecting")
                    channel=self._activate(arm)
                    self.feedback.reconnect((arm,))
                    self._notice(arm,f"{NAMES[arm]} · {channel} 已启用，等待反馈…",phase="waiting",interface=channel)
                    deadline=time.monotonic()+2.5
                    while not self.cancel.is_set() and time.monotonic()<deadline:
                        row=self.feedback.snapshot()[arm]
                        if row.get("ok") and row.get("joints_deg"):
                            self._notice(arm,f"{NAMES[arm]} · 反馈在线，正在切入 CAN 控制并使能…",phase="enabling",interface=channel,online=True)
                            enabled=self.enable_controller(arm)
                            if not enabled.get("control_ready"):raise ConnectError("设备未确认控制就绪")
                            self._notice(arm,f"{NAMES[arm]} · {enabled['enabled_joints']} 轴已使能，控制就绪",phase="ready",interface=channel,online=True,control_ready=True)
                            break
                        self.cancel.wait(.1)
                    else:
                        if self.cancel.is_set():raise ConnectError("连接已取消")
                        self._notice(arm,f"{NAMES[arm]} · {channel} 已启用，但未收到关节反馈，使能未完成",phase="no_feedback",interface=channel,online=False,control_ready=False)
                except Exception as exc:
                    detail=str(exc)
                    message=detail if detail.startswith(NAMES[arm]+" ") else f"{NAMES[arm]} · {detail}"
                    self._notice(arm,message,phase="error")
        finally:
            with self.lock:
                self.state["busy"]=False
                self.state["ended_at"]=time.time()
                self.state["message"]="连接已取消" if self.cancel.is_set() else "；".join(v["message"] for v in self.state["arms"].values())
                snapshot=deepcopy(self.state)
            self.notify(snapshot)


class ConnectionPanel:
    def __init__(self,viewer):
        self.v=viewer
        self.needs_sync=False
        self.owner=None
        self.connector=CANConnector(viewer.feedback,self._notify)
        gui=viewer.server.gui
        self.buttons=gui.add_button_group("连接并使能",("双臂","PiPER","NERO"))
        self.disable_buttons=gui.add_button_group("断开并失能",("双臂","PiPER","NERO"))
        self.home=gui.add_button("回0",hint="规划双臂回到已保存的工作零位（自动允许大幅回零并在受阻时避障绕行）")
        self.message=gui.add_markdown("",visible=False)
        self.cancel_button=gui.add_button("取消本次操作",visible=False,color="orange")
        self.buttons.on_click(self._connect)
        self.disable_buttons.on_click(lambda event:self._connect(event,action="disable"))
        self.home.on_click(lambda event:viewer.tcp_control.plan_home(event))
        self.cancel_button.on_click(lambda e:self.connector.stop())
        viewer.server.on_client_disconnect(lambda client:self.connector.stop() if self.connector.busy and self.owner==client.client_id else None)

    def _connect(self,event,action="enable"):
        if event.client is None:return
        tcp=self.v.tcp_control
        with tcp.lock:
            pick=getattr(self.v,"pick_panel",None)
            if tcp.executor.running or tcp.planning or (pick is not None and (pick.executor.running or pick.planning)):
                self.message.content="请先停止当前规划或执行。"
                self.message.visible=True
                return
            if self.connector.busy:return
            tcp._invalidate()
            self.needs_sync=True
            self.owner=event.client.client_id
            selected=event.target.value
            arms=ARMS if selected=="双臂" else (("piper",) if selected=="PiPER" else ("nero",))
            self.connector.start(arms,action=action)
            self.buttons.visible=self.disable_buttons.visible=False
            self.home.disabled=True
            self.cancel_button.visible=True

    def _notify(self,state):
        text=state.get("message","")
        if not state["busy"] and state.get("arms"):
            text="\n\n".join(v["message"] for v in state["arms"].values())
        self.message.content=text
        self.message.visible=True
        with self.v.lock:self.v.health["can_connection"]=state

    def tick(self):
        busy=self.connector.busy
        tcp=self.v.tcp_control
        pick=getattr(self.v,"pick_panel",None)
        blocked=tcp.executor.running or tcp.planning or bool(pick and (pick.executor.running or pick.planning))
        self.buttons.visible=not busy and not blocked
        self.disable_buttons.visible=self.buttons.visible
        self.home.disabled=busy or blocked or not tcp.connected
        self.cancel_button.visible=busy
        if self.needs_sync and not busy:
            with self.v.lock:online=self.v.health["robots"].get(tcp.arm,{}).get("online")
            if online:
                tcp._sync_actual();self.needs_sync=False

    def close(self):
        self.connector.stop()
        if self.connector.thread is not None:self.connector.thread.join(timeout=3.)
