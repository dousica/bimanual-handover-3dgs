"""Offline end-to-end tests for ChArUco pixel-BA hand-eye and dual-arm closed-chain calibration."""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vrser.calibration.calibration_core import (
    DEFAULT_BOARD,
    board_corners_world,
    build_vrser_calibration,
    check_board_drift,
    detect_charuco,
    evaluate_dual_arm_closure,
    make_charuco_board,
    refine_dual_arm_closure,
    rigid_inverse,
    solve_arm_handeye_ba,
    solve_d455_board,
    undistort_pixels_to_rays,
)
from vrser.kinematics.kinematics import Model, corrected_angles, gap, matrix, nominal_fk

ROOT = Path(__file__).resolve().parents[1]


def _make_pose(rpy_deg, xyz_m):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = np.asarray(xyz_m, dtype=np.float64)
    return T


def _project_pinhole(T_cam_board, pts_world, intr):
    cam = (T_cam_board[:3, :3] @ pts_world.T).T + T_cam_board[:3, 3]
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    u = cam[:, 0] / cam[:, 2] * fx + cx
    v = cam[:, 1] / cam[:, 2] * fy + cy
    return np.column_stack([u, v]), cam[:, 2]


def _generate_handeye_samples(arm, X_true, Y_true, dq_true, intr, n_samples=20, noise_px=0.25, seed=42):
    rng = np.random.default_rng(seed)
    world_all = board_corners_world(DEFAULT_BOARD)
    n_j = 6 if arm == "piper" else 7
    samples = []
    # Base nominal pose looking roughly downward at the board
    q_center = np.array([0.0, 75.0, -45.0, 0.0, 55.0, 0.0] if arm == "piper" else [75.0, -15.0, 10.0, 95.0, -10.0, 20.0, 15.0])
    X_inv = rigid_inverse(X_true)

    attempts = 0
    while len(samples) < n_samples and attempts < 800:
        attempts += 1
        q_raw = q_center + rng.uniform(-35.0, 35.0, size=n_j)
        G_true = nominal_fk(arm, q_raw + dq_true)
        T_cb = X_inv @ rigid_inverse(G_true) @ Y_true
        if T_cb[2, 3] < 0.20 or T_cb[2, 3] > 0.85:
            continue
        uv, z = _project_pinhole(T_cb, world_all, intr)
        in_view = (z > 0.15) & (uv[:, 0] > 40) & (uv[:, 0] < 1240) & (uv[:, 1] > 40) & (uv[:, 1] < 680)
        if int(np.sum(in_view)) < 25:
            continue
        ids = np.where(in_view)[0]
        uv_noisy = uv[ids] + rng.normal(0.0, noise_px, size=(len(ids), 2))
        # Solve single-frame PnP from noisy pixels just like real detection
        rays = undistort_pixels_to_rays(uv_noisy, intr)
        ok, rvec, tvec = cv2.solvePnP(world_all[ids], rays, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        T_pnp = np.eye(4)
        T_pnp[:3, :3] = R
        T_pnp[:3, 3] = tvec.ravel()
        samples.append({
            "joints_deg_raw": q_raw.tolist(),
            "camera_role": "D405",
            "camera_serial": "sim-d405",
            "intrinsics": intr,
            "corner_ids": ids.tolist(),
            "image_points": uv_noisy.tolist(),
            "camera_from_board": T_pnp.tolist(),
        })
    assert len(samples) == n_samples, f"only generated {len(samples)} valid views for {arm}"
    return samples


class CalibrationCoreTests(unittest.TestCase):
    def test_charuco_synthetic_detection_has_z_up_and_subpixel_accuracy(self):
        board, spec = make_charuco_board(DEFAULT_BOARD)
        # Render high-res flat board image with exact 100 px/square + 40 px uniform margin -> 1280x980 px
        board_img = board.generateImage((1280, 980), marginSize=40, borderBits=1)
        bgr_board = cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR)

        intr = {"fx": 650.0, "fy": 650.0, "cx": 640.0, "cy": 360.0, "model": "distortion.brown_conrady", "coeffs": [0, 0, 0, 0, 0]}
        # Camera at (0.02, -0.03, 0.55) looking down at +Z-up board
        T_world_cam = _make_pose([175.0, 8.0, 12.0], [0.02, -0.03, 0.55])
        T_cam_world = rigid_inverse(T_world_cam)

        # Map the 4 outer corners of board_img (including 40px uniform margin) to world coords
        W_m = 12 * 0.015
        H_m = 9 * 0.015
        px_per_m = 1200.0 / W_m
        margin_m = 40.0 / px_per_m
        src_pts = np.array([[0, 0], [1279, 0], [1279, 979], [0, 979]], dtype=np.float32)
        world_quad = np.array([
            [-W_m / 2 - margin_m, +H_m / 2 + margin_m, 0.0],
            [+W_m / 2 + margin_m, +H_m / 2 + margin_m, 0.0],
            [+W_m / 2 + margin_m, -H_m / 2 - margin_m, 0.0],
            [-W_m / 2 - margin_m, -H_m / 2 - margin_m, 0.0],
        ], dtype=np.float64)
        dst_uv, _ = _project_pinhole(T_cam_world, world_quad, intr)
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_uv.astype(np.float32))
        warped = cv2.warpPerspective(bgr_board, H_mat, (1280, 720), borderValue=(220, 220, 220))

        det = detect_charuco(warped, intr, spec, draw_overlay=True)
        self.assertTrue(det["ok"], det.get("reason"))
        self.assertGreaterEqual(det["corners"], 60)
        self.assertLess(det["reprojection_px"], 0.6)
        mm, deg = gap(T_cam_world, det["camera_from_board"])
        self.assertLess(mm, 1.5)
        self.assertLess(deg, 0.4)
        # World-from-camera must have positive Z (~+550 mm above board!)
        T_w_c_est = rigid_inverse(det["camera_from_board"])
        self.assertGreater(T_w_c_est[2, 3], 0.50)

    def test_handeye_ba_recovers_zero_and_injected_middle_joint_offsets_accurately(self):
        intr = {"fx": 640.0, "fy": 640.0, "cx": 640.0, "cy": 360.0, "model": "distortion.brown_conrady", "coeffs": [0, 0, 0, 0, 0]}
        # 1) PiPER with ZERO joint offsets: auto mode must stay at zero and achieve < 1.5 mm holdout
        X_p = _make_pose([5.0, -15.0, -90.0], [-0.07, 0.005, 0.04])
        Y_p = _make_pose([0.5, -0.3, 178.0], [0.39, 0.11, -0.01])
        samples_p0 = _generate_handeye_samples("piper", X_p, Y_p, np.zeros(6), intr, n_samples=20, noise_px=0.25, seed=11)
        res_p0 = solve_arm_handeye_ba("piper", samples_p0, DEFAULT_BOARD, offset_mode="auto")
        self.assertTrue(res_p0["passed"], res_p0["reason"])
        self.assertEqual(res_p0["offset_mode_used"], "zero")
        self.assertLess(res_p0["metrics"]["holdout"]["rms_mm"], 1.5)
        self.assertLess(gap(Y_p, res_p0["base_from_board"])[0], 1.5)

        # 2) PiPER with injected J3=+2.2 deg, J4=-3.5 deg: auto mode must detect and recover within 0.2 deg!
        dq_p = np.array([0.0, 0.0, 2.2, -3.5, 0.0, 0.0])
        samples_p1 = _generate_handeye_samples("piper", X_p, Y_p, dq_p, intr, n_samples=20, noise_px=0.25, seed=22)
        res_p1 = solve_arm_handeye_ba("piper", samples_p1, DEFAULT_BOARD, offset_mode="auto")
        self.assertTrue(res_p1["passed"], res_p1["reason"])
        self.assertEqual(res_p1["offset_mode_used"], "middle")
        self.assertIn(3, res_p1["significant_joints"])
        self.assertIn(4, res_p1["significant_joints"])
        np.testing.assert_allclose(res_p1["joint_offsets_deg"], dq_p, atol=0.25)
        self.assertLess(res_p1["metrics"]["holdout"]["rms_mm"], 1.5)
        self.assertLess(gap(Y_p, res_p1["base_from_board"])[0], 2.0)

        # 3) NERO with injected J2=+4.5 deg, J5=-1.8 deg: auto mode recovers both cleanly!
        X_n = _make_pose([-90.0, 15.0, 0.0], [0.075, -0.075, -0.015])
        Y_n = _make_pose([0.2, 0.4, -90.0], [-0.10, -0.35, -0.01])
        dq_n = np.array([0.0, 4.5, 0.0, 0.0, -1.8, 0.0, 0.0])
        samples_n1 = _generate_handeye_samples("nero", X_n, Y_n, dq_n, intr, n_samples=20, noise_px=0.25, seed=33)
        res_n1 = solve_arm_handeye_ba("nero", samples_n1, DEFAULT_BOARD, offset_mode="auto")
        self.assertTrue(res_n1["passed"], res_n1["reason"])
        self.assertEqual(res_n1["offset_mode_used"], "middle")
        self.assertIn(2, res_n1["significant_joints"])
        self.assertIn(5, res_n1["significant_joints"])
        np.testing.assert_allclose(res_n1["joint_offsets_deg"], dq_n, atol=0.25)
        self.assertLess(res_n1["metrics"]["holdout"]["rms_mm"], 1.5)

    def test_dual_arm_closure_refinement_and_vrser_export(self):
        cal = json.loads((ROOT / "config/calibration.json").read_text())
        models = {a: Model(ROOT / "models" / f"{a}.urdf") for a in ("piper", "nero")}
        T_p_true = matrix(cal["transforms"]["world_from_piper_base"])
        T_n_true = matrix(cal["transforms"]["world_from_nero_base"])
        offsets = {"piper": [0.0] * 6, "nero": [0.0] * 7}

        # Perturb initial NERO base by 1.8 deg yaw + 9 mm translation (simulating real cross-arm error!)
        T_n_err = _make_pose([0.0, 0.0, 1.8], [0.006, -0.007, 0.002]) @ T_n_true

        # Build 8 synthetic touching fingertip pairs in true world coordinates
        from vrser.planning.motion_planning import ArmKinematics, joint_bounds
        cal_zero = json.loads((ROOT / "config/calibration.json").read_text())
        cal_zero["config"]["joint_offsets_deg"] = offsets
        p_kin = ArmKinematics("piper", cal_zero)
        n_kin = ArmKinematics("nero", cal_zero)
        p_lo, p_hi, _ = joint_bounds("piper", cal_zero, models["piper"], np.zeros(6))
        n_lo, n_hi, _ = joint_bounds("nero", cal_zero, models["nero"], np.zeros(7))

        pts = [
            [-0.04, 0.05, 0.25], [0.02, 0.12, 0.35], [-0.03, 0.15, 0.42], [0.05, 0.00, 0.30],
            [-0.08, 0.10, 0.38], [0.00, 0.08, 0.22], [0.04, 0.16, 0.40], [-0.02, -0.02, 0.32],
        ]
        pairs = []
        qp_seed = np.radians([5.0, 60.0, -50.0, 0.0, 30.0, 0.0])
        qn_seed = np.radians([85.0, -25.0, 0.0, 90.0, 0.0, 0.0, 20.0])
        for xyz in pts:
            T = np.eye(4)
            T[:3, 3] = xyz
            qp, _ = p_kin.solve(T, qp_seed, p_lo, p_hi, position_only=True)
            qn, _ = n_kin.solve(T, qn_seed, n_lo, n_hi, position_only=True)
            pairs.append({"piper_joints_deg": np.degrees(qp).tolist(), "nero_joints_deg": np.degrees(qn).tolist()})

        ev_before = evaluate_dual_arm_closure({"piper": T_p_true, "nero": T_n_err}, offsets, pairs, models=models)
        self.assertGreater(ev_before["rms_mm"], 8.0)

        refined = refine_dual_arm_closure({"piper": T_p_true, "nero": T_n_err}, offsets, pairs, models=models)
        self.assertLess(refined["after"]["rms_mm"], 1.0)
        self.assertLess(refined["loocv_rms_mm"], 1.5)

        # Verify full-joint corrected_angles backward compatibility
        q_corr = corrected_angles("piper", [10, 20, 30, 40, 50, 60], {"joint_offsets_deg": {"piper": [0, 1, -2, 3, -4, 0]}})
        np.testing.assert_allclose(q_corr, [10, 21, 28, 43, 46, 60])

        # Verify VRSER export closes transform loop
        d455_res = {
            "passed": True,
            "count": 5,
            "reprojection_rms_px": 0.25,
            "d455_from_world": cal["transforms"]["d455_from_world"],
            "world_from_d455": cal["transforms"]["world_from_d455"],
        }
        arm_res = {
            a: {"world_from_base": cal["transforms"][f"world_from_{a}_base"], "joint_offsets_deg": offsets[a]}
            for a in ("piper", "nero")
        }
        exported = build_vrser_calibration(
            "cal-test", DEFAULT_BOARD, d455_res, arm_res,
            closure_result={**refined, "applied": True, "count": len(pairs), "rms_mm": refined["after"]["rms_mm"]},
        )
        tr = exported["transforms"]
        loop_gap = max(gap(matrix(tr["world_from_piper_base"]) @ matrix(tr["piper_base_from_nero_base"]), tr["world_from_nero_base"]))
        self.assertLess(loop_gap, 1e-6)


if __name__ == "__main__":
    unittest.main()
