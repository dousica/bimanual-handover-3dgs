"""Explicitly take CAN control and enable while holding the measured joint pose."""
import ctypes
import fcntl
import json
from pathlib import Path
import signal
import sys
import threading
import time
import numpy as np

from vrser.hardware.bridge import Feedback
from vrser.kinematics.kinematics import Model
from vrser.hardware.motion_driver import SDKSession,check_snapshot,release_old_controller,resume_own_stop_allowed
from vrser.planning.motion_planning import bounded_joint_start,joint_bounds,PlanningError,PlanningScene

from vrser.paths import PROJECT_ROOT as ROOT, config_file


class EnableError(PlanningError):
    def __init__(self,message,stop_issued=False):
        super().__init__(message)
        self.stop_issued=stop_issued


def measured_joints(row,arm):
    stamp=row.get("joint_timestamp") or row.get("timestamp") or 0
    q=np.asarray(row.get("joints_deg",[]),dtype=float)
    if not row.get("ok") or not 0<=time.time()-stamp<.25 or q.shape!=(6 if arm=="piper" else 7,) or not np.isfinite(q).all():
        raise PlanningError("未收到新鲜完整的关节反馈，无法保持当前姿态并使能")
    return np.radians(q)


def enable_at_current_pose(arm,config,feedback,cancel,session_factory=SDKSession):
    session=None
    try:
        first=measured_joints(feedback.snapshot()[arm],arm)
        cancel.wait(.2)
        rows=feedback.snapshot()
        current=measured_joints(rows[arm],arm)
        if np.max(np.abs(current-first))>np.radians(.15):raise PlanningError("请停稳机械臂后再连接并使能")
        if cancel.is_set():raise PlanningError("已取消接入控制")
        cal=json.loads(config_file(ROOT, "calibration.json").read_text())
        low,high,_=joint_bounds(arm,cal,Model(ROOT/"models"/f"{arm}.urdf"),current)
        start=bounded_joint_start(arm,current,low,high)
        scene=None
        if np.max(np.abs(start-current)) > 1e-8:
            check_snapshot(rows)
            scene=PlanningScene(cal,rows,arm)
            if not scene.edge(current,start):raise PlanningError("接管修正路径受阻："+scene.last_reason)
        if arm=="piper" and session_factory is SDKSession:release_old_controller()
        # The exact same guarded SDK path is used by user-confirmed TCP execution.
        session=session_factory(arm,{**config,"resume_app_stop":resume_own_stop_allowed(arm)},low,high,start)
        cancel.wait(.3)
        latest_rows=feedback.snapshot()
        latest=measured_joints(latest_rows[arm],arm)
        if np.max(np.abs(latest-current))>np.radians(.15):raise PlanningError("接管前姿态发生变化，请停稳后重试")
        target=bounded_joint_start(arm,latest,low,high)
        if scene is not None:
            check_snapshot(latest_rows,rows,arm)
            other="nero" if arm=="piper" else "piper"
            scene.rows=latest_rows
            scene.fixed[other]=scene.frames(other,np.radians(latest_rows[other]["joints_deg"]))
            if not scene.edge(latest,target):raise PlanningError("接管修正路径受阻："+scene.last_reason)
        elif np.max(np.abs(target-latest)) > 1e-8:
            raise PlanningError("接管前关节进入限位边缘，请重新连接")
        session.takeover(target,cancel)
        if cancel.is_set():raise PlanningError("已取消接入控制")
        cancel.wait(.2)
        actual=measured_joints(feedback.snapshot()[arm],arm)
        if np.max(np.abs(actual-target))>np.radians(1.):raise PlanningError("使能后姿态偏差超过 1°，已停止")
        session.status()
        return {"ok":True,"arm":arm,"control_ready":True,"enabled_joints":len(actual),"electronic_stop_issued":False,
                "raw_joints_deg":np.degrees(actual).tolist(),"tx_count":session.tx_count,
                "mode":"CAN MOVE J","new_tcp_target_sent":False}
    except Exception as exc:
        stop_issued=False
        if session is not None:
            try:session.emergency_stop();stop_issued=bool(getattr(session,"authorized",False))
            except Exception:pass
        raise EnableError(str(exc),stop_issued) from exc
    finally:
        if session is not None:session.close()


def disable_at_current_pose(arm,config,feedback,cancel,session_factory=SDKSession):
    first=measured_joints(feedback.snapshot()[arm],arm)
    if cancel.wait(.25):raise PlanningError("已取消断开")
    latest=measured_joints(feedback.snapshot()[arm],arm)
    if np.max(np.abs(latest-first)) > np.radians(.15):
        raise PlanningError("请在机械臂停稳后断开并失能")
    if arm=="piper" and session_factory is SDKSession:release_old_controller()
    session=session_factory(arm,config,latest,latest,latest)
    try:
        cancel.wait(.3)
        last=measured_joints(feedback.snapshot()[arm],arm)
        if np.max(np.abs(last-latest)) > np.radians(.15):
            raise PlanningError("机械臂正在移动，已取消失能")
        session.disable(cancel)
        return {"ok":True,"arm":arm,"control_ready":False,"enabled_joints":0,
                "electronic_stop_issued":False,"tx_count":session.tx_count}
    finally:
        session.close()


def main(input_path,result_path):
    data=json.loads(Path(input_path).read_text());cancel=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:cancel.set())
    try:ctypes.CDLL(None).prctl(1,signal.SIGTERM)
    except Exception:pass
    feedback=Feedback(ROOT,data["config"])
    try:
        with (ROOT/"records/motion.lock").open("w") as lockfile:
            fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cancel.wait(.4)
            action=disable_at_current_pose if data.get("action")=="disable" else enable_at_current_pose
            result=action(data["arm"],data["config"],feedback,cancel)
    except Exception as exc:
        result={"ok":False,"arm":data["arm"],"error":str(exc),"control_ready":False,"electronic_stop_issued":getattr(exc,"stop_issued",False)}
    finally:feedback.close()
    Path(result_path).write_text(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":main(*sys.argv[1:3])
