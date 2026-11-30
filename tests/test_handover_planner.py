"""Offline unit tests for dual-arm handover planning and mocked dual-arm execution (never opens CAN)."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from vrser.planning.handover_planner import compute_perpendicular_piper_candidates, plan_handover_sequence
from vrser.planning.motion_planning import PlanningError
from vrser.execution.pick_executor import _execute_pick_in_worker
from vrser.planning.pick_planner import top_down_grasp_pose

ROOT = Path(__file__).resolve().parents[1]


class HandoverPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = json.loads((ROOT / "config/calibration.json").read_text())
        cls.rows = json.loads((ROOT / "tests/tcp-start-fixture.json").read_text())["rows"]
        cls.homes = {
            a: v["joints_deg"]
            for a, v in json.loads((ROOT / "records/workbench-zero.json").read_text())["arms"].items()
        }

    def test_perpendicular_candidates_are_opposite_and_90_deg_crossed(self):
        from scipy.spatial.transform import Rotation

        T_n = np.eye(4)
        T_n[:3, :3] = Rotation.from_euler("xyz", [17.0, -33.0, 41.0], degrees=True).as_matrix()
        T_n[:3, 3] = [-0.016, 0.178, 0.448]
        cands = compute_perpendicular_piper_candidates(T_n)
        self.assertEqual(len(cands), 2)
        for _, T_p in cands:
            np.testing.assert_allclose(T_p[:3, 3], T_n[:3, 3])
            self.assertAlmostEqual(float(np.dot(T_p[:3, 2], T_n[:3, 2])), -1.0, places=6)
            self.assertAlmostEqual(float(np.dot(T_p[:3, 1], T_n[:3, 1])), 0.0, places=6)

    def test_full_dual_arm_handover_plan_is_executable_and_runs_with_mocked_worker(self):
        rows = deepcopy(self.rows)
        rows["piper"]["joints_deg"] = self.homes["piper"].copy()
        rows["nero"]["joints_deg"] = self.homes["nero"].copy()
        for a in ("piper", "nero"):
            rows[a]["control_status"] = {"ready": True, "enabled_joints": 6 if a == "piper" else 7}
        req = {
            "id": "test-handover-exec",
            "calibration": self.cal,
            "rows": rows,
            "home_joints_deg": self.homes,
            "grasp_pose": top_down_grasp_pose([-0.08949, -0.04650, 0.01730], yaw_deg=0.0).tolist(),
            "handover_xyz_m": [-0.0355656, 0.1115842, 0.4242534],
            "place_xyz_m": [0.1625626, 0.0202840, 0.01730],
            "object_width_mm": 65.0,
            "speed_percent": 5,
        }
        res = plan_handover_sequence(req)
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "dual_handover")
        self.assertAlmostEqual(res["handover_finger_angle_deg"], 90.0, places=1)
        self.assertGreaterEqual(res["handover_clearance_mm"], 10.0)
        self.assertIn("piper", res["arm_bounds"])
        self.assertIn("nero", res["arm_bounds"])
        for p in res["phases"]:
            self.assertIn(p["arm"], ("piper", "nero"))
            if p["kind"] == "arm":
                self.assertGreaterEqual(len(p["waypoints_raw_rad"]), 2)

        # Verify worker executes all dual-arm phases in order (switching arms & grippers cleanly)
        # AND verify abort safety: if PiPER handover force-close fails, NERO never opens!
        for fail_piper_close in (False, True):
            live_rows = deepcopy(rows)
            events = []

            class MockFeedback:
                def motion_snapshot(self):
                    snap = deepcopy(live_rows)
                    now_ns = time.time_ns()
                    now_s = now_ns / 1e9
                    for a, r in snap.items():
                        r.update(timestamp=now_s, joint_timestamp=now_s, joint_sample_ns=[now_ns] * len(r["joints_deg"]))
                        r["gripper"]["timestamp"] = now_s
                    return snap

                snapshot = motion_snapshot

            class MockGripper:
                def __init__(self, arm, config):
                    self.arm = arm

                def open_and_verify(self, width_mm, **kw):
                    events.append(("open", self.arm, width_mm))
                    live_rows[self.arm]["gripper"]["raw_width_mm"] = width_mm
                    live_rows[self.arm]["gripper"]["model_width_m"] = width_mm / 1000.0
                    return {"opened": True, "actual_width_mm": width_mm, "force_n": 0.0}

                def close_until_force(self, **kw):
                    events.append(("close_force", self.arm))
                    if fail_piper_close and self.arm == "piper":
                        raise PlanningError("空夹到底，未夹到物体")
                    live_rows[self.arm]["gripper"]["raw_width_mm"] = 65.0
                    live_rows[self.arm]["gripper"]["model_width_m"] = 0.065
                    return {"grasped": True, "actual_width_mm": 65.0, "abs_force_n": 0.85, "held_s": 0.5}

                def close(self):
                    pass

            class MockArmSession:
                tx_count = 0
                authorized = True

                def __init__(self, arm, config, low, high, start):
                    self.arm = arm
                    events.append(("arm_session", arm))

                def takeover(self, start, cancel):
                    pass

                def status(self):
                    pass

                def dispatch(self, raw):
                    self.tx_count += 1
                    live_rows[self.arm]["joints_deg"] = np.degrees(raw).tolist()

                def emergency_stop(self):
                    pass

                def close(self):
                    pass

            class MockScene:
                last_reason = ""
                def __init__(self, cal, init_rows, arm):
                    self.arm = arm
                    self.rows = deepcopy(init_rows)
                    self.fixed = {}
                    self.seen_arms = []
                def frames(self, arm, q):
                    return {}
                def edge(self, *args):
                    return True
                def valid(self, *args):
                    self.seen_arms.append(self.arm)
                    return True

            # Use short mock trajectories so test runs fast while exercising every phase & handoff.
            fast_plan = deepcopy(res)
            for p in fast_plan["phases"]:
                if p["kind"] == "arm":
                    q0 = np.asarray(p["waypoints_raw_rad"][0], dtype=float)
                    q1 = np.asarray(p["waypoints_raw_rad"][-1], dtype=float)
                    p["waypoints_raw_rad"] = [q0.tolist(), (q0 + (q1 - q0) * 0.001).tolist()]

            # Update start joints smoothly per arm group by matching live_rows inside mock
            def fake_run_stage(self_exec, group_req, group_plan, stage_log, *, scene=None, settle_s=0.0):
                arm = group_req["arm"]
                events.append(("arm_group", arm, [s["label"] for s in group_plan["segments"]]))
                self.assertEqual(scene.arm, arm)
                live_rows[arm]["joints_deg"] = np.degrees(group_plan["segments"][-1]["waypoints_raw_rad"][-1]).tolist()
                stage_log["setpoints_sent"] = 5
                return live_rows

            with tempfile.TemporaryDirectory() as folder, \
                 patch("vrser.execution.pick_executor.ROOT", Path(folder)), \
                 patch("vrser.execution.pick_executor.PlanningScene", MockScene), \
                 patch("vrser.hardware.motion_driver.MotionExecutor._run_stage", fake_run_stage):
                req_copy = deepcopy(req)
                req_copy["arm"] = res["arm"]
                log = _execute_pick_in_worker(
                    Path(folder) / "run",
                    req_copy,
                    res,
                    MockFeedback(),
                    {},
                    lambda *_: None,
                    threading.Event(),
                    session_factory=MockArmSession,
                    gripper_session_factory=MockGripper,
                )
            if fail_piper_close:
                self.assertEqual(log["status"], "stopped")
                # NERO must NOT have opened to release after PiPER failed force close!
                piper_close_idx = events.index(("close_force", "piper"))
                self.assertNotIn(("open", "nero", 100.0), events[piper_close_idx:])
            else:
                self.assertEqual(log["status"], "succeeded", log.get("error"))
                self.assertIn(("close_force", "nero"), events)
                self.assertIn(("close_force", "piper"), events)
                self.assertEqual(events[-1][0], "arm_group")
                self.assertEqual(events[-1][1], "piper")

    def test_rejects_unsafe_place_height_below_10mm(self):
        rows = deepcopy(self.rows)
        req = {
            "calibration": self.cal,
            "rows": rows,
            "home_joints_deg": self.homes,
            "grasp_pose": top_down_grasp_pose([-0.08949, -0.04650, 0.01730]).tolist(),
            "handover_xyz_m": [-0.0355656, 0.1115842, 0.4242534],
            "place_xyz_m": [0.1625626, 0.0202840, -0.003],
        }
        with self.assertRaisesRegex(PlanningError, "放置点 Z"):
            plan_handover_sequence(req)


if __name__ == "__main__":
    unittest.main()
