"""FCL collision geometry shared by the workbench and motion planner."""
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from vrser.kinematics.kinematics import matrix, origin

from vrser.paths import PROJECT_ROOT as ROOT, config_file
D455_SUPPORT_PATH = ROOT / "records/d455-support.json"
D455_SUPPORT_RADIUS_M = 0.01


def load_d455_support(path=D455_SUPPORT_PATH):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_d455_pole(calibration, cam_xyz, support=None):
    """Resolve the vertical pole XY and radius for the D455 L-shaped support stand."""
    if support is False:
        return float(cam_xyz[0]), float(cam_xyz[1]), D455_SUPPORT_RADIUS_M

    spec = support
    if spec is None and isinstance(calibration, dict) and "d455_support" in calibration:
        spec = calibration["d455_support"]
    if spec is None:
        loaded = load_d455_support()
        if loaded is not None:
            session = loaded.get("calibration_session")
            saved_cam = loaded.get("d455_optical_center_m")
            session_ok = not session or session == (calibration.get("session") if isinstance(calibration, dict) else None)
            cam_ok = True
            if saved_cam is not None:
                cam_ok = float(np.linalg.norm(np.asarray(saved_cam, dtype=float) - cam_xyz)) <= 1e-3
            if session_ok and cam_ok:
                spec = loaded

    if not isinstance(spec, dict) or spec.get("pole_xy_m") is None:
        return float(cam_xyz[0]), float(cam_xyz[1]), D455_SUPPORT_RADIUS_M

    px, py = map(float, spec["pole_xy_m"])
    radius = float(spec.get("radius_m", D455_SUPPORT_RADIUS_M))
    if not (np.isfinite((px, py, radius)).all() and radius > 0.):
        raise ValueError("D455 支撑杆配置中的 pole_xy_m / radius_m 无效")
    return px, py, radius


def d455_support_mesh(calibration, support=None):
    """20 mm D455 support stand: vertical pole from Z=0 to optical Z, plus horizontal L-arm to optical center."""
    x, y, z = matrix(calibration["transforms"]["world_from_d455"])[:3, 3]
    if not np.isfinite((x, y, z)).all() or z <= 0.:
        raise ValueError("D455 光学中心必须在 Z=0 桌面上方")
    px, py, radius = _resolve_d455_pole(calibration, np.array((x, y, z), dtype=float), support=support)
    vertical = trimesh.creation.cylinder(radius=radius, segment=((px, py, 0.), (px, py, z)), sections=48)
    if math.hypot(x - px, y - py) <= 1e-4:
        return vertical
    horizontal = trimesh.creation.cylinder(radius=radius, segment=((px, py, z), (x, y, z)), sections=32)
    elbow = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    elbow.apply_translation((px, py, z))
    return trimesh.util.concatenate([vertical, horizontal, elbow])


class CollisionPreview:
    def __init__(self,models, d455_support=None):
        self.managers={a:trimesh.collision.CollisionManager() for a in models}
        self.links={}; self.models=models; self.hull_vertices={a:{} for a in models}
        self.description="官方碰撞网格的逐连杆凸包；只检查两臂之间，不含台面、线缆和被抓物体"
        self.support_manager = None
        if d455_support is not None:
            self.support_manager = trimesh.collision.CollisionManager()
            self.support_manager.add_object("d455_support", d455_support)
            self.description = "两臂连杆凸包之间以及各臂与 D455 支撑杆之间的模型距离"
        for arm,model in models.items():
            links=[]
            for link in model.root.findall("link"):
                pieces=[]
                for collision in link.findall("collision"):
                    node=collision.find("geometry/mesh")
                    if node is None: continue
                    mesh=trimesh.load_mesh(model.path.parent/node.get("filename"),process=False)
                    if isinstance(mesh,trimesh.Scene): mesh=mesh.to_geometry()
                    mesh=mesh.copy()
                    if node.get("scale"): mesh.apply_scale([float(v) for v in node.get("scale").split()])
                    mesh.apply_transform(origin(collision.find("origin")))
                    pieces.append(mesh)
                if not pieces: continue
                name=link.get("name")
                hull=trimesh.util.concatenate(pieces).convex_hull
                self.managers[arm].add_object(name,hull)
                self.hull_vertices[arm][name]=hull.vertices
                links.append(name)
            self.links[arm]=links

    def evaluate(self,frames):
        for arm,links in self.links.items():
            for link in links:
                self.managers[arm].set_transform(link,frames[arm][link])
        left,right=self.managers["piper"],self.managers["nero"]
        intersects,pairs=left.in_collision_other(right,return_names=True)
        distance,names=left.min_distance_other(right,return_names=True)
        result = {"valid":True,"intersecting":bool(intersects),"distance_mm":max(0.,float(distance*1000.)),
                  "closest_links":list(names) if names else [],"pairs":[list(pair) for pair in sorted(pairs)],
                  "scope":self.description,"motion_protection":False}
        if self.support_manager is not None:
            by_arm = {}
            for arm, manager in self.managers.items():
                hit, contacts = manager.in_collision_other(self.support_manager, return_names=True)
                if hit:
                    by_arm[arm] = {"intersecting":True, "distance_mm":0.,
                                   "links":sorted({link for link, _ in contacts})}
                else:
                    clearance, nearest = manager.min_distance_other(self.support_manager, return_names=True)
                    by_arm[arm] = {"intersecting":False, "distance_mm":max(0., float(clearance*1000.)),
                                   "links":[nearest[0]] if nearest and nearest[0] else []}
            result["d455_support"] = by_arm
        return result
