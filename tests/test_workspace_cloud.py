"""Offline tests for D455 workspace-cropped colored point cloud generation."""
import json
from pathlib import Path
import unittest

import numpy as np

from vrser.kinematics.kinematics import matrix
from vrser.ui.workspace_cloud import (
    build_workspace_cloud,
    deprojection_rays,
    load_workspace_roi,
    point_in_polygon,
    polygon_wireframe,
    project_roi_pixel_bounds,
)

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceCloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = json.loads((ROOT / "config/calibration.json").read_text())
        cls.roi = load_workspace_roi(ROOT / "records/workspace-roi.json")
        cls.world_from_d455 = matrix(cls.cal["transforms"]["world_from_d455"])
        cls.intrinsics = {
            "fx": 644.854248046875,
            "fy": 643.9066162109375,
            "cx": 649.648681640625,
            "cy": 376.9604797363281,
            "width": 1280,
            "height": 720,
            "model": "distortion.inverse_brown_conrady",
            "coeffs": [-0.05583380162715912, 0.0653706043958664, 0.00041356540168635547,
                       0.0011754096485674381, -0.02135279029607773],
        }

    def test_saved_four_corner_roi_loads_cleanly_and_projects_inside_d455_image(self):
        self.assertEqual(len(self.roi["polygon_xy_m"]), 4)
        u0, v0, u1, v1 = project_roi_pixel_bounds(
            self.roi["polygon_xy_m"], *self.roi["z_range_m"], self.world_from_d455, self.intrinsics
        )
        self.assertGreater(u1 - u0, 100)
        self.assertGreater(v1 - v0, 100)
        self.assertLessEqual(u1, 1280)
        self.assertLessEqual(v1, 720)
        segments = polygon_wireframe(self.roi["polygon_xy_m"], 0.0, 0.45)
        self.assertEqual(segments.shape, (12, 2, 3))

    def test_point_in_polygon_handles_recorded_quadrilateral(self):
        poly = self.roi["polygon_xy_m"]
        center = poly.mean(axis=0)
        xs = np.array([center[0], 0.40, -0.35, 0.0, 0.0])
        ys = np.array([center[1], 0.0, 0.0, 0.25, -0.25])
        mask = point_in_polygon(xs, ys, poly)
        self.assertEqual(mask.tolist(), [True, False, False, False, False])

    def test_build_workspace_cloud_crops_outside_points_and_rejects_flying_pixels(self):
        h, w = 720, 1280
        # Synthesize a flat horizontal table at Z = 0.0 m across the entire image.
        ray_x, ray_y = deprojection_rays(self.intrinsics)
        rot = self.world_from_d455[:3, :3]
        trans = self.world_from_d455[:3, 3]
        # Solve world_z = rot[2, 0]*rx*z + rot[2, 1]*ry*z + rot[2, 2]*z + trans[2] = 0
        denom = rot[2, 0] * ray_x + rot[2, 1] * ray_y + rot[2, 2]
        z_table = -trans[2] / denom
        depth_u16 = np.where((z_table > 0.2) & (z_table < 2.0), np.rint(z_table * 1000.0), 0).astype(np.uint16)

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 1] = 180  # green table

        # Inject a 12x12 raised red block near the center of the workspace (Z = +0.05 m).
        center_world = np.array([*self.roi["polygon_xy_m"].mean(axis=0), 0.05])
        cam_from_world = np.linalg.inv(self.world_from_d455)
        center_cam = cam_from_world[:3, :3] @ center_world + cam_from_world[:3, 3]
        u_c = int(round(self.intrinsics["fx"] * center_cam[0] / center_cam[2] + self.intrinsics["cx"]))
        v_c = int(round(self.intrinsics["fy"] * center_cam[1] / center_cam[2] + self.intrinsics["cy"]))
        depth_u16[v_c - 6:v_c + 6, u_c - 6:u_c + 6] = int(round(center_cam[2] * 1000.0))
        rgb[v_c - 6:v_c + 6, u_c - 6:u_c + 6] = [240, 40, 40]

        # Inject an isolated flying pixel spike (+200 mm above table) inside workspace.
        depth_u16[v_c + 20, u_c + 20] = max(200, int(depth_u16[v_c + 20, u_c + 20]) - 200)

        pts, cols = build_workspace_cloud(
            rgb, depth_u16, 0.001, self.intrinsics, self.world_from_d455,
            self.roi["polygon_xy_m"], -0.025, 0.45, filter_edges=True, voxel_m=0.004,
        )
        self.assertGreater(len(pts), 500)
        self.assertEqual(pts.shape[1], 3)
        self.assertEqual(cols.shape, pts.shape)
        # Every returned point must strictly lie inside the 4-corner polygon and Z range.
        self.assertTrue(np.all(point_in_polygon(pts[:, 0], pts[:, 1], self.roi["polygon_xy_m"])))
        self.assertTrue(np.all((pts[:, 2] >= -0.025) & (pts[:, 2] <= 0.45)))
        # Red raised block must be preserved around Z ~ 0.05 m, while isolated +200 mm spike is filtered out.
        red_mask = (cols[:, 0] > 180) & (cols[:, 1] < 100)
        self.assertGreater(np.count_nonzero(red_mask), 4)
        self.assertLess(float(pts[:, 2].max()), 0.09)


if __name__ == "__main__":
    unittest.main()
