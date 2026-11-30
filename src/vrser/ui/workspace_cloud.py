"""Workspace-cropped colored point cloud from aligned fixed-D455 RGB-D frames.

The workspace polygon is strictly a perception/display crop in the world frame
(meters, column-vector convention). It never restricts robot motion space.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from vrser.kinematics.kinematics import matrix


def load_workspace_roi(path):
    """Load and validate records/workspace-roi.json."""
    data = json.loads(Path(path).read_text())
    polygon = np.asarray(data["polygon_xy_m"], dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2 or not np.isfinite(polygon).all():
        raise ValueError("工作区多边形角点无效")
    z_range = data.get("z_range_m", [-0.025, 0.45])
    if len(z_range) != 2 or not np.isfinite(z_range).all() or z_range[0] >= z_range[1]:
        raise ValueError("工作区 Z 裁剪范围无效")
    table_z = float(data.get("table_z_m", 0.0))
    if not np.isfinite(table_z):
        raise ValueError("工作区参考桌面高度无效")
    return {
        "schema": data.get("schema", "vrser.workspace_roi.v1"),
        "calibration_session": data.get("calibration_session"),
        "polygon_xy_m": polygon,
        "z_range_m": (float(z_range[0]), float(z_range[1])),
        "table_z_m": table_z,
        "corners": data.get("corners", []),
    }


def polygon_wireframe(polygon_xy_m, z_low, z_high):
    """Return (M, 2, 3) float32 line segments outlining the 3D workspace prism."""
    poly = np.asarray(polygon_xy_m, dtype=np.float32)
    n = len(poly)
    if n < 3:
        return np.zeros((1, 2, 3), dtype=np.float32)
    bottom = np.column_stack([poly, np.full(n, float(z_low), dtype=np.float32)])
    top = np.column_stack([poly, np.full(n, float(z_high), dtype=np.float32)])
    nxt = np.roll(np.arange(n), -1)
    segments = np.concatenate([
        np.stack([bottom, bottom[nxt]], axis=1),
        np.stack([top, top[nxt]], axis=1),
        np.stack([bottom, top], axis=1),
    ], axis=0)
    return segments.astype(np.float32, copy=False)


def point_in_polygon(x, y, polygon_xy):
    """Vectorized ray-casting 2D point-in-polygon check (works for CW or CCW polygons)."""
    poly = np.asarray(polygon_xy, dtype=np.float64)
    px, py = poly[:, 0], poly[:, 1]
    n = len(poly)
    inside = np.zeros(x.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        yi, yj = py[i], py[j]
        xi, xj = px[i], px[j]
        crosses = (yi > y) != (yj > y)
        denom = yj - yi
        if abs(denom) > 1e-12:
            x_intersect = (xj - xi) * (y - yi) / denom + xi
            inside ^= crosses & (x < x_intersect)
        j = i
    return inside


@lru_cache(maxsize=8)
def _cached_rays(width, height, fx, fy, cx, cy, model, coeffs):
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    x = (uu - cx) / fx
    y = (vv - cy) / fy
    model_name = (model or "").lower()
    k1, k2, p1, p2, k3 = (list(coeffs) + [0.0] * 5)[:5]
    if "inverse_brown_conrady" in model_name and any(coeffs):
        # Exact match with librealsense rs2_deproject_pixel_to_point.
        r2 = x * x + y * y
        f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        ux = x * f + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        uy = y * f + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
        x, y = ux, uy
    elif "brown_conrady" in model_name and any(coeffs):
        # Iterative inversion of forward Brown-Conrady distortion.
        ux, uy = x.copy(), y.copy()
        for _ in range(5):
            r2 = ux * ux + uy * uy
            f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2.0 * p1 * ux * uy + p2 * (r2 + 2.0 * ux * ux)
            dy = 2.0 * p2 * ux * uy + p1 * (r2 + 2.0 * uy * uy)
            ux = (x - dx) / f
            uy = (y - dy) / f
        x, y = ux, uy
    return x.astype(np.float32), y.astype(np.float32)


def deprojection_rays(intrinsics):
    """Return cached (ray_x, ray_y) float32 tables of shape (H, W)."""
    coeffs = tuple(float(c) for c in intrinsics.get("coeffs", ()))
    return _cached_rays(
        int(intrinsics["width"]),
        int(intrinsics["height"]),
        float(intrinsics["fx"]),
        float(intrinsics["fy"]),
        float(intrinsics["cx"]),
        float(intrinsics["cy"]),
        str(intrinsics.get("model", "")),
        coeffs,
    )


def project_roi_pixel_bounds(polygon_xy_m, z_min, z_max, world_from_cam, intrinsics, margin_px=24):
    """Project the 3D ROI prism into the camera image to narrow per-frame processing."""
    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    poly = np.asarray(polygon_xy_m, dtype=np.float64)
    corners_world = np.vstack([
        np.column_stack([poly, np.full(len(poly), float(z_min))]),
        np.column_stack([poly, np.full(len(poly), float(z_max))]),
    ])
    cam_from_world = np.linalg.inv(matrix(world_from_cam))
    corners_cam = corners_world @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
    if np.any(corners_cam[:, 2] <= 0.05):
        return 0, 0, width, height
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    u = fx * (corners_cam[:, 0] / corners_cam[:, 2]) + cx
    v = fy * (corners_cam[:, 1] / corners_cam[:, 2]) + cy
    u0 = max(0, int(np.floor(u.min())) - margin_px)
    v0 = max(0, int(np.floor(v.min())) - margin_px)
    u1 = min(width, int(np.ceil(u.max())) + margin_px + 1)
    v1 = min(height, int(np.ceil(v.max())) + margin_px + 1)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return 0, 0, 0, 0
    return u0, v0, u1, v1


def voxel_downsample(points, colors, voxel_m):
    """Fast pure-NumPy 3D voxel averaging for smooth, compact RGB point clouds."""
    if voxel_m <= 0.0 or len(points) == 0:
        return points.astype(np.float32, copy=False), colors.astype(np.uint8, copy=False)
    coords = np.floor(points / float(voxel_m)).astype(np.int64)
    origin = coords.min(axis=0)
    shifted = coords - origin
    span = shifted.max(axis=0) + 1
    flat_key = (shifted[:, 0] * span[1] + shifted[:, 1]) * span[2] + shifted[:, 2]
    _, inverse, counts = np.unique(flat_key, return_inverse=True, return_counts=True)
    counts_f = counts.astype(np.float64)
    out_pts = np.empty((len(counts), 3), dtype=np.float32)
    out_rgb = np.empty((len(counts), 3), dtype=np.uint8)
    for axis in range(3):
        out_pts[:, axis] = (np.bincount(inverse, weights=points[:, axis]) / counts_f).astype(np.float32)
        out_rgb[:, axis] = np.clip(
            np.rint(np.bincount(inverse, weights=colors[:, axis].astype(np.float64)) / counts_f),
            0, 255,
        ).astype(np.uint8)
    return out_pts, out_rgb


def build_workspace_cloud(
    rgb,
    depth_u16,
    depth_scale,
    intrinsics,
    world_from_cam,
    polygon_xy_m,
    z_min,
    z_max,
    *,
    filter_edges=True,
    edge_jump_m=0.012,
    voxel_m=0.0015,
    max_points=80000,
    min_depth_m=0.15,
    max_depth_m=2.5,
):
    """Unproject aligned RGB-D pixels into world coordinates and crop to the 4-corner ROI."""
    if rgb is None or depth_u16 is None:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    height, width = depth_u16.shape[:2]
    if rgb.shape[:2] != (height, width):
        raise ValueError(f"彩色图 {rgb.shape[:2]} 与对齐深度图 {(height, width)} 分辨率不一致")

    world_from_cam = matrix(world_from_cam)
    u0, v0, u1, v1 = project_roi_pixel_bounds(polygon_xy_m, z_min, z_max, world_from_cam, intrinsics)
    if u1 <= u0 or v1 <= v0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    ray_x, ray_y = deprojection_rays(intrinsics)
    z_patch = depth_u16[v0:v1, u0:u1].astype(np.float32) * float(depth_scale)
    valid = (z_patch >= float(min_depth_m)) & (z_patch <= float(max_depth_m))

    if filter_edges and z_patch.shape[0] >= 3 and z_patch.shape[1] >= 3:
        center = z_patch[1:-1, 1:-1]
        tol = np.maximum(float(edge_jump_m), 0.015 * center)
        support = np.zeros(center.shape, dtype=np.uint8)
        for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = z_patch[1 + dv:z_patch.shape[0] - 1 + dv, 1 + du:z_patch.shape[1] - 1 + du]
            nb_ok = valid[1 + dv:z_patch.shape[0] - 1 + dv, 1 + du:z_patch.shape[1] - 1 + du]
            support += (nb_ok & (np.abs(nb - center) <= tol)).astype(np.uint8)
        clean = np.zeros_like(valid)
        clean[1:-1, 1:-1] = valid[1:-1, 1:-1] & (support >= 3)
        valid = clean

    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    z = z_patch[valid]
    rx = ray_x[v0:v1, u0:u1][valid]
    ry = ray_y[v0:v1, u0:u1][valid]
    cam_pts = np.column_stack([rx * z, ry * z, z])
    colors = rgb[v0:v1, u0:u1][valid]

    rot = world_from_cam[:3, :3].astype(np.float32)
    trans = world_from_cam[:3, 3].astype(np.float32)
    world_pts = cam_pts @ rot.T + trans

    in_z = (world_pts[:, 2] >= float(z_min)) & (world_pts[:, 2] <= float(z_max))
    if not np.any(in_z):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    world_pts = world_pts[in_z]
    colors = colors[in_z]

    in_poly = point_in_polygon(world_pts[:, 0], world_pts[:, 1], polygon_xy_m)
    if not np.any(in_poly):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    world_pts = world_pts[in_poly]
    colors = colors[in_poly]

    if voxel_m and voxel_m > 0.0:
        world_pts, colors = voxel_downsample(world_pts, colors, voxel_m)

    if max_points and len(world_pts) > max_points:
        indices = np.linspace(0, len(world_pts) - 1, max_points, dtype=np.int64)
        world_pts = world_pts[indices]
        colors = colors[indices]

    return world_pts.astype(np.float32, copy=False), colors.astype(np.uint8, copy=False)
