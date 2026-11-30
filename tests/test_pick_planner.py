"""Offline tests for point-cloud ray picking and 5-phase pick trajectory planning."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vrser.calibration.gripper_calibration import GripperError, GripperSDKSession
import vrser.hardware.motion_driver as motion_driver
from vrser.hardware.motion_driver import check_snapshot, worker_main
from vrser.planning.motion_planning import EXECUTION_MODE, PlanningError, PlanningScene, TABLE_CLEARANCE_M
import vrser.execution.pick_executor as pick_executor
from vrser.execution.pick_executor import PickExecutor, _execute_pick_in_worker
from vrser.planning.pick_planner import pick_point_from_ray, plan_pick_sequence, top_down_grasp_pose

ROOT = Path(__file__).resolve().parents[1]


class PickPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = json.loads((ROOT / "config/calibration.json").read_text())
        cls.rows = json.loads((ROOT / "tests/tcp-start-fixture.json").read_text())["rows"]

    def test_ray_picker_hits_front_tennis_ball_without_piercing_to_table(self):
        # Create a dense flat tabletop at Z=0 and a tennis-ball top patch at Z=0.065 m.
        xs, ys = np.meshgrid(np.linspace(-0.1, 0.1, 41), np.linspace(-0.1, 0.1, 41))
        table = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
        bx, by = np.meshgrid(np.linspace(-0.02, 0.02, 13), np.linspace(-0.02, 0.02, 13))
        ball = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 0.065)])
        cloud = np.vstack([table, ball])

        hit = pick_point_from_ray(cloud, ray_origin=(0.0, 0.0, 0.8), ray_direction=(0.0, 0.0, -1.0))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["hit_world_m"][0], 0.0, delta=0.003)
        self.assertAlmostEqual(hit["hit_world_m"][1], 0.0, delta=0.003)
        self.assertAlmostEqual(hit["hit_world_m"][2], 0.065, delta=0.003)

        miss = pick_point_from_ray(cloud, ray_origin=(0.5, 0.5, 0.8), ray_direction=(0.0, 0.0, -1.0))
        self.assertIsNone(miss)

    def test_top_down_grasp_pose_points_tcp_z_downward(self):
        pose = top_down_grasp_pose([0.02, -0.03, 0.05], yaw_deg=45.0)
        np.testing.assert_allclose(pose[:3, 2], [0.0, 0.0, -1.0], atol=1e-7)
        np.testing.assert_allclose(pose[:3, 3], [0.02, -0.03, 0.05], atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.det(pose[:3, :3])), 1.0, places=6)

    def test_nero_five_phase_pick_plan_includes_open_approach_descend_close_and_lift(self):
        rows = deepcopy(self.rows)
        # Put PiPER at saved workbench zero so workspace is clear for NERO pick.
        zero = json.loads((ROOT / "records/workbench-zero.json").read_text())["arms"]
        rows["piper"]["joints_deg"] = zero["piper"]["joints_deg"]
        rows["nero"]["joints_deg"] = [90.362, -106.871, 2.448, 125.0, -2.599, 0.519, 97.0]
        rows["nero"]["gripper"]["model_width_m"] = 0.0

        # Target a tennis-ball-like point inside the recorded workspace ROI (X=-0.05, Y=-0.02, Z=0.05 m).
        grasp_pose = top_down_grasp_pose([-0.05, -0.02, 0.05], yaw_deg=0.0)
        result = plan_pick_sequence({
            "arm": "nero",
            "calibration": self.cal,
            "rows": rows,
            "grasp_pose": grasp_pose.tolist(),
            "pre_grasp_height_mm": 80.0,
            "lift_height_mm": 100.0,
            "open_width_mm": 100.0,
            "preview_close_width_mm": 45.0,
            "cmd_force_n": 0.9,
            "grasp_min_n": 0.50,
            "grasp_dwell_s": 1.0,
            "gripper_speed_mm_s": 30.0,
            "speed_percent": 3,
            "allow_detour": True,
        })
        self.assertTrue(result["ok"])
        self.assertEqual(
            [p["id"] for p in result["phases"]],
            ["open_gripper", "move_to_pregrasp", "descend_to_grasp", "close_gripper", "lift_object"],
        )
        self.assertEqual(result["phases"][0]["kind"], "gripper_open")
        self.assertEqual(result["phases"][3]["kind"], "gripper_close_force")
        self.assertEqual(result["phases"][3]["grasp_min_n"], 0.5)
        self.assertEqual(result["phases"][3]["dwell_s"], 1.0)
        self.assertLess(result["grasp_ik"]["position_error_mm"], 0.8)
        self.assertLess(result["grasp_ik"]["orientation_error_deg"], 0.3)

        # Verify gripper widths in the unified animation timeline actually open to 100mm then close!
        timeline = result["timeline"]
        self.assertGreater(len(timeline), 40)
        self.assertAlmostEqual(timeline[0]["width_m"], 0.0, places=3)
        descend_widths = [row["width_m"] for row in timeline if row["phase"] == "descend_to_grasp"]
        lift_widths = [row["width_m"] for row in timeline if row["phase"] == "lift_object"]
        self.assertTrue(all(abs(w - 0.100) < 1e-4 for w in descend_widths))
        self.assertTrue(all(abs(w - 0.045) < 1e-4 for w in lift_widths))
        # Verify descent path goes monotonically downward in Z!
        descend_z = [pt[2] for pt in result["paths"]["descend"]]
        self.assertGreater(descend_z[0], descend_z[-1] + 0.07)
        # Verify lift path goes monotonically upward in Z!
        lift_z = [pt[2] for pt in result["paths"]["lift"]]
        self.assertGreater(lift_z[-1], lift_z[0] + 0.09)

    def test_force_controlled_close_locks_on_ball_and_aborts_on_empty_close(self):
        def make_session(object_diameter_mm):
            state = {"cmd_mm": 100.0, "actual_mm": 100.0, "force_n": 0.02, "history": []}

            class FakeEffector:
                def move_gripper_m(self, value, force):
                    cmd_mm = value * 1000.0
                    state["cmd_mm"] = cmd_mm
                    state["history"].append(round(cmd_mm, 2))
                    if object_diameter_mm > 0 and cmd_mm <= object_diameter_mm:
                        state["actual_mm"] = max(object_diameter_mm - 3.0, cmd_mm)
                        compression = object_diameter_mm - cmd_mm
                        state["force_n"] = min(force, 0.12 + 0.18 * compression)
                    else:
                        state["actual_mm"] = cmd_mm
                        state["force_n"] = 0.03 if cmd_mm > 0.5 else 0.75

                def get_gripper_status(self):
                    return SimpleNamespace(
                        msg=SimpleNamespace(mode="width", value=state["actual_mm"] / 1000.0, force=state["force_n"]),
                        timestamp=time.time(),
                    )

            session = GripperSDKSession.__new__(GripperSDKSession)
            session.effector = FakeEffector()
            session.tx_count = 0
            return session, state

        # 1) Grasping a 66 mm tennis ball: locks around ~63 mm, holds steady >= 0.50 N for 0.15 s
        ball_session, ball_state = make_session(66.0)
        res = ball_session.close_until_force(
            force_limit_n=0.9, grasp_min_n=0.50, dwell_s=0.15, speed_mm_s=120.0, tick_s=0.02
        )
        self.assertTrue(res["grasped"])
        self.assertGreaterEqual(res["abs_force_n"], 0.50)
        self.assertGreater(res["actual_width_mm"], 55.0)
        # Once force threshold was reached, last several commanded widths stayed locked equal.
        self.assertEqual(len(set(ball_state["history"][-4:])), 1)

        # 2) Empty close (no object): closes to 0 mm and raises GripperError instead of lifting air!
        empty_session, _ = make_session(0.0)
        with self.assertRaisesRegex(GripperError, "空夹到底|未夹到物体"):
            empty_session.close_until_force(
                force_limit_n=0.9, grasp_min_n=0.50, dwell_s=0.12, speed_mm_s=150.0, tick_s=0.015, start_width_mm=20.0
            )

    def test_pick_executor_runs_all_five_phases_in_order(self):
        rows = deepcopy(self.rows)
        events = []

        class FakeFeedback:
            def snapshot(self):
                now = time.time()
                out = deepcopy(rows)
                for r in out.values():
                    r.update(timestamp=now, joint_timestamp=now, control_status={"ready": True})
                    r["gripper"].update(ok=True, timestamp=now, raw_width_mm=10.0, model_width_m=0.01)
                return out

        class FakeGripperSession:
            def __init__(self, arm, config):
                self.arm = arm

            def open_and_verify(self, width_mm, **kwargs):
                events.append(("open", width_mm))
                return {"opened": True, "actual_width_mm": width_mm}

            def close_until_force(self, **kwargs):
                events.append(("close_force", kwargs["grasp_min_n"], kwargs["dwell_s"]))
                return {"grasped": True, "actual_width_mm": 62.0, "abs_force_n": 0.65, "held_s": 1.0}

            def close(self):
                pass

        def fake_arm_runner(phase_dir, phase_req, phase_plan, label):
            events.append(("arm", phase_req["id"].split("-")[-1], phase_req["gripper_tolerance_m"]))
            return {"status": "succeeded", "setpoints_sent": 10}

        notices = []
        fb = FakeFeedback()
        ex = PickExecutor(
            fb, {}, lambda msg, st: notices.append((msg, st)),
            gripper_session_factory=FakeGripperSession, arm_runner=fake_arm_runner,
        )
        request = {"id": "pick-mock", "arm": "nero", "rows": fb.snapshot(), "calibration": {}}
        plan = {
            "lower_raw_rad": [-3.0] * 7,
            "upper_raw_rad": [3.0] * 7,
            "phases": [
                {"id": "open_gripper", "label": "①", "kind": "gripper_open", "target_width_mm": 100.0},
                {"id": "move_to_pregrasp", "label": "②", "kind": "arm", "waypoints_raw_rad": [[0.0]*7, [0.1]*7], "speed_percent": 3, "duration_s": 1.0},
                {"id": "descend_to_grasp", "label": "③", "kind": "arm", "waypoints_raw_rad": [[0.1]*7, [0.2]*7], "speed_percent": 3, "duration_s": 1.0},
                {"id": "close_gripper", "label": "④", "kind": "gripper_close_force", "grasp_min_n": 0.50, "dwell_s": 1.0},
                {"id": "lift_object", "label": "⑤", "kind": "arm", "waypoints_raw_rad": [[0.2]*7, [0.1]*7], "speed_percent": 3, "gripper_tolerance_m": 0.008, "duration_s": 1.0},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp, patch("vrser.execution.pick_executor.ROOT", Path(tmp)):
            (Path(tmp) / "gripper_calibration.json").write_text(json.dumps({"piper": {"points_mm": None}, "nero": {"points_mm": None}}))
            ex.start(request, plan, owner=1)
            ex.thread.join(timeout=5.0)
            self.assertFalse(ex.running)
            log = json.loads((Path(tmp) / "records/plans/pick-mock/execution.json").read_text())
        self.assertEqual(log["status"], "succeeded", notices)
        self.assertEqual(
            events,
            [
                ("open", 100.0),
                ("arm", "move_to_pregrasp", 0.002),
                ("arm", "descend_to_grasp", 0.002),
                ("close_force", 0.5, 1.0),
                ("arm", "lift_object", 0.008),
            ],
        )

    def test_worker_main_writes_execution_json_into_nested_phase_dir(self):
        """Regression: worker_main must write execution.json into its phase_dir, not ROOT/records/plans/request['id']."""
        rows = deepcopy(self.rows)
        now = time.time()
        for r in rows.values():
            r.update(timestamp=now, joint_timestamp=now)
            r["gripper"].update(ok=True, timestamp=now)

        class FakeFeedback:
            def __init__(self, root, config):
                pass
            def motion_snapshot(self):
                return rows
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            phase_dir = tmp_root / "records/plans/pick-abc123/phase-02-move_to_pregrasp"
            phase_dir.mkdir(parents=True)
            (phase_dir / "parent.heartbeat").touch()
            payload = {
                "request": {
                    "id": "pick-abc123-02-move_to_pregrasp",
                    "arm": "nero",
                    "rows": rows,
                    "calibration": self.cal,
                },
                "plan": {
                    "execution_mode": "invalid-mode-for-fast-exit",
                },
                "config": {},
                "parent_pid": os.getppid(),
            }
            (phase_dir / "execution-input.json").write_text(json.dumps(payload))

            with patch.object(motion_driver, "ROOT", tmp_root), patch("vrser.hardware.bridge.Feedback", FakeFeedback):
                worker_main(phase_dir)

            outcome_path = phase_dir / "execution.json"
            self.assertTrue(outcome_path.exists(), "worker_main did not write execution.json into phase_dir")
            outcome = json.loads(outcome_path.read_text())
            self.assertEqual(outcome["plan_id"], "pick-abc123-02-move_to_pregrasp")
            self.assertEqual(outcome["status"], "stopped")
            self.assertFalse((tmp_root / "records/plans/pick-abc123-02-move_to_pregrasp").exists())

    def test_check_snapshot_respects_moving_arm_gripper_tolerance(self):
        expected = deepcopy(self.rows)
        now = time.time()
        for r in expected.values():
            r.update(ok=True, timestamp=now, joint_timestamp=now)
            r["gripper"].update(ok=True, timestamp=now, model_width_m=0.060)

        measured = deepcopy(expected)
        measured["nero"]["gripper"]["model_width_m"] = 0.065  # 5 mm shift on moving arm holding object
        with self.assertRaises(PlanningError):
            check_snapshot(measured, expected, "nero", gripper_tolerance_m=0.002)
        check_snapshot(measured, expected, "nero", gripper_tolerance_m=0.008)

        # Stationary arm must still keep the strict 2 mm guard.
        measured["piper"]["gripper"]["model_width_m"] = 0.065
        with self.assertRaises(PlanningError):
            check_snapshot(measured, expected, "nero", gripper_tolerance_m=0.008)

    def test_table_clearance_is_5mm(self):
        self.assertAlmostEqual(TABLE_CLEARANCE_M, 0.005, places=6)
        scene = PlanningScene(self.cal, self.rows, "nero")
        q = np.radians(self.rows["nero"]["joints_deg"])
        self.assertTrue(scene.valid(q), scene.last_reason)

        # Shift moving links so lowest vertex sits at 6 mm (pass) vs 4 mm (reject).
        base_frames = scene.frames("nero", q)
        min_z = min(
            float((verts @ base_frames[name][:3, :3].T + base_frames[name][:3, 3])[:, 2].min())
            for name, verts in scene.vertices["nero"].items()
            if name not in ("base_link", "link1")
        )
        original_frames = scene.frames

        def shifted(target_min_z):
            dz = target_min_z - min_z
            def _frames(arm, raw):
                out = original_frames(arm, raw)
                if arm == "nero":
                    out = {k: v.copy() for k, v in out.items()}
                    for m in out.values():
                        m[2, 3] += dz
                return out
            return _frames

        with patch.object(scene, "frames", side_effect=shifted(0.006)):
            self.assertTrue(scene.valid(q), scene.last_reason)
        with patch.object(scene, "frames", side_effect=shifted(0.004)):
            self.assertFalse(scene.valid(q))
            self.assertIn("不足 5 mm", scene.last_reason)

    def test_single_worker_chains_approach_and_descend_and_reuses_scene(self):
        """All 5 phases share one PlanningScene; ②+③ stream continuously in one session, ⑤ in a second."""
        rows = deepcopy(self.rows)
        arm = "nero"
        start = np.radians(rows[arm]["joints_deg"])
        pre = start + 0.004
        grasp = pre + 0.004
        lift = grasp - 0.004

        scene_creations = []
        session_creations = []
        sent_per_session = []

        class FakeFeedback:
            def motion_snapshot(self):
                stamp = time.time_ns()
                out = deepcopy(rows)
                for r in out.values():
                    r.update(
                        ok=True,
                        timestamp=stamp / 1e9,
                        joint_timestamp=stamp / 1e9,
                        joint_sample_ns=[stamp] * len(r["joints_deg"]),
                        control_status={"ready": True},
                    )
                    r["gripper"].update(ok=True, timestamp=stamp / 1e9)
                return out
            snapshot = motion_snapshot

        class FakeGripperSession:
            def __init__(self, a, config):
                self.arm = a
            def open_and_verify(self, width_mm, **kwargs):
                rows[arm]["gripper"]["raw_width_mm"] = width_mm
                rows[arm]["gripper"]["model_width_m"] = width_mm / 1000.0
                return {"opened": True, "actual_width_mm": width_mm}
            def close_until_force(self, **kwargs):
                rows[arm]["gripper"]["raw_width_mm"] = 60.0
                rows[arm]["gripper"]["model_width_m"] = 0.060
                return {"grasped": True, "actual_width_mm": 60.0, "abs_force_n": 0.62, "held_s": 0.5}
            def close(self):
                pass

        class FakeSession:
            def __init__(self, a, config, low, high, s):
                self.tx_count = 0
                self.authorized = True
                self.sent = []
                session_creations.append(a)
                sent_per_session.append(self.sent)
            def takeover(self, s, cancel):
                pass
            def status(self):
                pass
            def dispatch(self, raw):
                self.tx_count += 1
                self.sent.append(raw.copy())
                rows[arm]["joints_deg"] = np.degrees(raw).tolist()
            def emergency_stop(self):
                pass
            def close(self):
                pass

        class FakeScene:
            last_reason = ""
            def __init__(self, cal, init_rows, moving_arm):
                scene_creations.append(moving_arm)
                self.rows = deepcopy(init_rows)
                self.fixed = {}
                self.checks = 0
            def edge(self, *args):
                return True
            def valid(self, *args):
                self.checks += 1
                return True
            def frames(self, *args):
                return {}

        fb = FakeFeedback()
        request = {"id": "pick-chained", "arm": arm, "rows": fb.snapshot(), "calibration": {}}
        plan = {
            "lower_raw_rad": (start - 1.0).tolist(),
            "upper_raw_rad": (start + 1.0).tolist(),
            "phases": [
                {"id": "open_gripper", "label": "① 缓速张爪", "kind": "gripper_open", "target_width_mm": 100.0},
                {"id": "move_to_pregrasp", "label": "② 移至上方预抓位", "kind": "arm", "waypoints_raw_rad": [start.tolist(), pre.tolist()], "speed_percent": 5, "duration_s": 0.6},
                {"id": "descend_to_grasp", "label": "③ 竖直直线下爪", "kind": "arm", "waypoints_raw_rad": [pre.tolist(), grasp.tolist()], "speed_percent": 5, "duration_s": 0.6},
                {"id": "close_gripper", "label": "④ 力控自适应闭爪", "kind": "gripper_close_force", "grasp_min_n": 0.50, "dwell_s": 0.5},
                {"id": "lift_object", "label": "⑤ 垂直抬升", "kind": "arm", "waypoints_raw_rad": [grasp.tolist(), lift.tolist()], "speed_percent": 5, "gripper_tolerance_m": 0.008, "duration_s": 0.6},
            ],
        }
        notices = []
        cancel = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "gripper_calibration.json").write_text(json.dumps({"piper": {"points_mm": None}, "nero": {"points_mm": None}}))
            plan_dir = tmp_root / "records/plans/pick-chained"
            with (
                patch.object(pick_executor, "ROOT", tmp_root),
                patch.object(motion_driver, "ROOT", tmp_root),
                patch.object(pick_executor, "PlanningScene", FakeScene),
                patch.object(motion_driver, "PlanningScene", FakeScene),
            ):
                log = _execute_pick_in_worker(
                    plan_dir, request, plan, fb, {},
                    lambda msg, st: notices.append((msg, st)),
                    cancel,
                    session_factory=FakeSession,
                    gripper_session_factory=FakeGripperSession,
                )
            self.assertEqual(log["status"], "succeeded", notices)
            self.assertEqual(len(scene_creations), 1, "PlanningScene must be created only once per pick")
            self.assertEqual(len(session_creations), 2, "②+③ must chain in one session and ⑤ in a second")
            # Session 1 streamed continuously from start -> pre -> grasp; Session 2 from grasp -> lift.
            np.testing.assert_allclose(sent_per_session[0][-1], grasp, atol=1e-5)
            np.testing.assert_allclose(sent_per_session[1][-1], lift, atol=1e-5)
            self.assertTrue(log["phases"][1]["chained"])
            self.assertTrue(log["phases"][2]["chained"])
            self.assertFalse(log["phases"][4]["chained"])


if __name__ == "__main__":
    unittest.main()
