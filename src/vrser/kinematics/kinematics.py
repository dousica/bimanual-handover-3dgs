"""Pure, read-only model and frame calculations. All distances are meters."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

MDH = {
    "piper": ((.123,0.,0.,0.), (0.,0.,-math.pi/2,math.radians(-172.22)),
              (0.,.28503,0.,math.radians(-102.78)), (.25075,-.02198,math.pi/2,0.),
              (0.,0.,-math.pi/2,0.), (.091,0.,math.pi/2,0.)),
    "nero": ((.138,0.,0.,0.), (0.,0.,math.pi/2,math.pi), (.31,0.,math.pi/2,math.pi),
             (0.,0.,math.pi/2,math.pi), (.27001,0.,math.pi/2,math.pi/2),
             (0.,0.,math.pi/2,math.pi/2), (.0235,0.,math.pi/2,0.)),
}


def matrix(value):
    t = np.asarray(value, dtype=float)
    if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1]):
        raise ValueError("Invalid homogeneous pose")
    if not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-4):
        raise ValueError("Invalid rotation")
    return t


def quaternion(t):
    x,y,z,w = Rotation.from_matrix(matrix(t)[:3,:3]).as_quat()
    return np.array([w,x,y,z])


def gap(a,b):
    a,b = matrix(a),matrix(b)
    cosine = (np.trace(a[:3,:3].T @ b[:3,:3])-1.)/2.
    return float(np.linalg.norm(a[:3,3]-b[:3,3])*1000), float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))


def corrected_angles(arm, raw, config):
    q = np.asarray(raw, dtype=float).copy()
    if q.shape != (len(MDH[arm]),) or not np.isfinite(q).all():
        raise ValueError(f"{arm}: incomplete joint feedback")
    offsets = (config or {}).get("joint_offsets_deg", {}).get(arm)
    if offsets is not None:
        arr = np.asarray(offsets, dtype=float)
        if arr.shape != q.shape or not np.isfinite(arr).all():
            raise ValueError(f"{arm}: invalid joint_offsets_deg")
        return q + arr
    index, key = (3, "piper_j4_offset_deg") if arm == "piper" else (1, "nero_j2_offset_deg")
    q[index] += float((config or {}).get(key, 0.0))
    return q


def nominal_fk(arm, angles_deg):
    q = np.radians(angles_deg)
    if len(q)!=len(MDH[arm]):
        raise ValueError("Wrong joint count")
    out = np.eye(4)
    for value,(d,a,alpha,theta) in zip(q,MDH[arm]):
        ct,st = np.cos(value+theta),np.sin(value+theta)
        ca,sa = np.cos(alpha),np.sin(alpha)
        out = out @ np.array([[ct,-st,0.,a],[ca*st,ca*ct,-sa,-sa*d],
                              [sa*st,sa*ct,ca,ca*d],[0.,0.,0.,1.]])
    return out


def corrected_feedback_pose(arm, raw_pose, angles_deg, config):
    """Transform raw controller pose by the exact single-joint model correction."""
    # Both chains use the official MDH. Left-multiply by the offset's change,
    # retaining feedback rounding and never correcting an already-corrected pose.
    raw = matrix(raw_pose)
    nominal = nominal_fk(arm, angles_deg)
    corrected = nominal_fk(arm,corrected_angles(arm,angles_deg,config))
    return corrected @ np.linalg.inv(nominal) @ raw


def origin(node):
    result = np.eye(4)
    if node is not None:
        result[:3,3] = [float(v) for v in node.get("xyz","0 0 0").split()]
        result[:3,:3] = Rotation.from_euler("xyz",[float(v) for v in node.get("rpy","0 0 0").split()]).as_matrix()
    return result


class Model:
    """Independent URDF FK, also used to check the browser helper's FK."""
    def __init__(self,path):
        self.path = Path(path)
        self.root = ET.parse(path).getroot()
        self.joints = self.root.findall("joint")
        self.links = [n.get("name") for n in self.root.findall("link")]

    def frames(self, angles_rad, width_m=0.):
        cfg = {f"joint{i+1}":float(q) for i,q in enumerate(angles_rad)}
        cfg["gripper"] = float(width_m)
        frames = {"world":np.eye(4)}
        pending = list(self.joints)
        while pending:
            deferred=[]
            for j in pending:
                parent,child = j.find("parent").get("link"),j.find("child").get("link")
                if parent not in frames:
                    deferred.append(j); continue
                value = cfg.get(j.get("name"),0.)
                mimic=j.find("mimic")
                if mimic is not None:
                    value=cfg.get(mimic.get("joint"),0.)*float(mimic.get("multiplier","1"))+float(mimic.get("offset","0"))
                axis=j.find("axis")
                axis=np.array([float(v) for v in axis.get("xyz","1 0 0").split()]) if axis is not None else np.array([1.,0.,0.])
                motion=np.eye(4)
                if j.get("type") in ("revolute","continuous"):
                    motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
                elif j.get("type")=="prismatic":
                    motion[:3,3]=axis*value
                frames[child]=frames[parent] @ origin(j.find("origin")) @ motion
            if len(deferred)==len(pending):
                raise ValueError("Disconnected or cyclic URDF")
            pending=deferred
        return frames
