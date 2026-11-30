"""Offline tests only. No SDK connection, enable, or real CAN transmission."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from pyAgxArm import AgxArmFactory, create_agx_arm_config, NeroFW, PiperFW

from vrser.kinematics.collisions import d455_support_mesh
from vrser.kinematics.kinematics import Model, corrected_angles, gap, matrix
from vrser.planning.motion_planning import (ArmKinematics, EXECUTION_MODE, MOVE_J_SPEED_PERCENT, TASK_JOINT_CAPS, PlanningError,
                             PlanningScene, bounded_joint_start, build_joint_trajectory, joint_bounds, plan)
from vrser.hardware.motion_driver import (AsyncStatusWriter, MotionExecutor, SDKSession, WorkerCancel,
                           check_snapshot, tracking_errors)


ROOT = Path(__file__).resolve().parents[1]


def sample_rows():
    data = json.loads((ROOT/"tests/tcp-start-fixture.json").read_text())
    return data["rows"]


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = json.loads((ROOT / "config/calibration.json").read_text())
        cls.rows = sample_rows()

    def test_pinocchio_tcp_matches_independent_fk_with_each_offset_once(self):
        fixtures = json.loads((ROOT/"tests/feedback-fixtures.json").read_text())
        for arm in ("piper", "nero"):
            kin = ArmKinematics(arm, self.cal)
            model = Model(ROOT/"models"/f"{arm}.urdf")
            base = matrix(self.cal["transforms"][f"world_from_{arm}_base"])
            for row in fixtures[arm]:
                raw = np.asarray(row["joints_deg_raw"])
                expected = base @ model.frames(np.radians(corrected_angles(arm, raw, self.cal["config"])), .04)["tcp"]
                mm, deg = gap(kin.tcp(np.radians(raw), .04), expected)
                self.assertLess(mm, 1e-6)
                self.assertLess(deg, 1e-4)

    def test_both_arms_plan_small_tcp_motion_and_end_in_requested_pose(self):
        for arm in ("piper", "nero"):
            rows = deepcopy(self.rows)
            model = Model(ROOT/"models"/f"{arm}.urdf")
            raw = np.radians(rows[arm]["joints_deg"])
            low, high, _ = joint_bounds(arm, self.cal, model, raw)
            start = np.clip(raw, low, high)
            rows[arm]["joints_deg"] = np.degrees(start).tolist()
            kin = ArmKinematics(arm, self.cal)
            target = kin.tcp(start); target[2,3] += .01
            result = plan({"arm": arm, "rows": rows, "target": target.tolist(), "calibration": self.cal})
            self.assertEqual(result["execution_mode"], EXECUTION_MODE)
            self.assertGreater(result["checks"], 2)
            self.assertLess(gap(kin.tcp(result["goal_raw_rad"]), target)[0], .8)
            self.assertLess(gap(kin.tcp(result["goal_raw_rad"]), target)[1], .3)
            np.testing.assert_allclose(result["waypoints_raw_rad"][0], start)
            trajectory = build_joint_trajectory(result["waypoints_raw_rad"], result["speed_percent"])
            for sample in result["preview"]:
                np.testing.assert_allclose(sample["q"], np.radians(trajectory.position(sample["time_s"])))
            points = np.asarray([sample["q"] for sample in result["preview"]])
            self.assertTrue(np.all(points >= low-1e-8) and np.all(points <= high+1e-8))

    def test_piper_zero_boundary_is_clipped_within_workbench_tolerance(self):
        raw = np.radians(self.rows["piper"]["joints_deg"])
        low, high, _ = joint_bounds("piper", self.cal, Model(ROOT/"models/piper.urdf"), raw)
        self.assertEqual(bounded_joint_start("piper", raw, low, high)[1], 0.)
        raw[1] = math.radians(-1.1)
        with self.assertRaisesRegex(PlanningError, "J2.*超出限位"):
            bounded_joint_start("piper", raw, low, high)

    def test_nero_recovers_up_to_one_degree_past_nominal_range(self):
        raw = np.radians([150.0, -98.0, -6.169, 120.0, -5.061, -6.754, 88.0])
        low, high, source = joint_bounds("nero", self.cal, Model(ROOT/"models/nero.urdf"), raw)
        self.assertIn("官网", source)
        off = corrected_angles("nero", np.zeros(7), self.cal["config"])
        np.testing.assert_allclose(np.degrees(low), np.array([-155., -99.5, -158., -58., -158., -42., -89.5]) - off)
        np.testing.assert_allclose(np.degrees(high), np.array([155., 99.5, 158., 122.5, 158., 55., 89.5]) - off)
        np.testing.assert_array_equal(bounded_joint_start("nero", raw, low, high), raw)

        j4_hi, j7_hi = np.degrees(high[3]), np.degrees(high[6])
        raw[3], raw[6] = np.radians([j4_hi + 0.9, j7_hi + 0.5])
        safe = bounded_joint_start("nero", raw, low, high)
        np.testing.assert_allclose(np.degrees(safe[[3,6]]), [j4_hi, j7_hi])
        np.testing.assert_allclose(np.degrees(raw[[3,6]]), [j4_hi + 0.9, j7_hi + 0.5])
        raw[3], raw[6] = np.radians([j4_hi + 0.99, j7_hi + 0.99])
        bounded_joint_start("nero", raw, low, high)
        raw[3] = math.radians(j4_hi + 1.05)
        with self.assertRaises(PlanningError) as error:
            bounded_joint_start("nero", raw, low, high)
        self.assertIn("J4 实测", str(error.exception))
        self.assertIn("超出限位", str(error.exception))
        self.assertNotIn("J7", str(error.exception))

    def test_return_to_saved_zero_reuses_each_stage_goal_for_collision_planning(self):
        homes = {"piper":[5.333, 6.304, -4.175, 3.852, 5.732, -7.377],
                 "nero":[90.362, -106.871, 2.448, 125.906, -2.599, .519, 97.143]}
        rows = deepcopy(self.rows)
        for arm, joints in homes.items():
            rows[arm]["joints_deg"] = joints.copy()
        request = {"rows":rows, "calibration":self.cal, "home_joints_deg":homes}
        self.assertEqual(plan(request)["stages"], [])
        rows["piper"]["joints_deg"][0] += 3.
        rows["nero"]["joints_deg"][0] -= 3.
        start = deepcopy(rows)
        result = plan(request)
        first, second = result["stages"]
        self.assertEqual((first["arm"], second["arm"]), ("piper", "nero"))
        np.testing.assert_allclose(second["rows"]["piper"]["joints_deg"], homes["piper"])
        np.testing.assert_allclose(np.degrees(second["plan"]["goal_raw_rad"])[[3,6]], [125., 97.])
        self.assertAlmostEqual(second["plan"]["home_trim_deg"], .906)
        self.assertEqual(rows, start)

    def test_return_to_saved_zero_allows_large_joint_motion_and_clamped_zero_jitter(self):
        homes = {"piper":[5.333, 6.304, -4.175, 3.852, 5.732, -7.377],
                 "nero":[90.362, -106.871, 2.448, 125.906, -2.599, .519, 97.143]}
        # J4=124.85 is 0.15 deg from clamped reachable_goal (125.0), even though 1.056 deg from raw 125.906.
        rows = deepcopy(self.rows)
        rows["piper"]["joints_deg"] = homes["piper"].copy()
        rows["nero"]["joints_deg"] = [90.362, -106.871, 2.448, 124.85, -2.599, .519, 96.85]
        self.assertEqual(plan({"rows":rows, "calibration":self.cal, "home_joints_deg":homes})["stages"], [])

        # Realistic working pose requiring 114.3 deg on NERO J2 must succeed even if allow_large_move=False.
        rows["piper"]["joints_deg"] = [24.137, -0.433, 0.372, 6.955, 1.041, 23.872]
        rows["nero"]["joints_deg"] = [61.999, 7.391, -2.245, 111.806, -18.053, -23.511, 50.6]
        result = plan({"rows":rows, "calibration":self.cal, "home_joints_deg":homes,
                       "allow_large_move":False, "allow_detour":False})
        self.assertEqual([s["arm"] for s in result["stages"]], ["piper", "nero"])
        self.assertGreater(result["stages"][1]["plan"]["max_joint_change_deg"], 110.)

    def test_tcp_position_only_allows_large_joint_move_without_60deg_gate(self):
        rows = deepcopy(self.rows)
        homes = json.loads((ROOT / "records/workbench-zero.json").read_text())["arms"]
        rows["piper"]["joints_deg"] = homes["piper"]["joints_deg"].copy()
        rows["nero"]["joints_deg"] = homes["nero"]["joints_deg"].copy()
        target = np.eye(4)
        target[:3, 3] = [-0.036, 0.112, 0.424]
        result = plan({
            "arm": "nero",
            "rows": rows,
            "target": target.tolist(),
            "position_only": True,
            "allow_large_move": False,
            "allow_detour": True,
            "calibration": self.cal,
        })
        self.assertTrue(result["ok"])
        self.assertGreater(result["max_joint_change_deg"], 60.0)

    def test_return_to_saved_zero_prefers_direct_order_before_detour(self):
        homes = {"piper":[5.333, 6.304, -4.175, 3.852, 5.732, -7.377],
                 "nero":[90.362, -106.871, 2.448, 125.906, -2.599, .519, 97.143]}
        rows = deepcopy(self.rows)
        rows["piper"]["joints_deg"] = [5.333 + 5., 6.304, -4.175, 3.852, 5.732, -7.377]
        rows["nero"]["joints_deg"] = [90.362 - 5., -106.871, 2.448, 125., -2.599, .519, 97.]
        calls = []

        def fake_plan_arm(req):
            calls.append((req["arm"], req["allow_detour"]))
            # Block piper when moving first (nero still off-home), allow once nero is at home.
            nero_j1 = req["rows"]["nero"]["joints_deg"][0]
            if req["arm"] == "piper" and abs(nero_j1 - 90.362) > 1. and not req["allow_detour"]:
                raise PlanningError("直达路径受阻：两臂净距不足")
            goal = np.radians(req["home_target_deg"])
            return {"ok":True, "arm":req["arm"], "method":"OMPL RRTConnect" if req["allow_detour"] else "关节回0",
                    "goal_raw_rad":goal.tolist(), "duration_s":1.0, "home_trim_deg":0., "boundary_retreat_deg":[0.]*len(goal)}

        with patch("vrser.planning.motion_planning.plan_arm", side_effect=fake_plan_arm):
            result = plan({"rows":rows, "calibration":self.cal, "home_joints_deg":homes})
        self.assertEqual([s["arm"] for s in result["stages"]], ["nero", "piper"])
        self.assertTrue(all(not detour for _, detour in calls))

        # When both direct orders are blocked, automatically retry with allow_detour=True.
        detour_calls = []
        def blocked_direct(req):
            detour_calls.append((req["arm"], req["allow_detour"]))
            if not req["allow_detour"]:
                raise PlanningError("直达路径受阻：测试障碍")
            goal = np.radians(req["home_target_deg"])
            return {"ok":True, "arm":req["arm"], "method":"OMPL RRTConnect",
                    "goal_raw_rad":goal.tolist(), "duration_s":2.0, "home_trim_deg":0., "boundary_retreat_deg":[0.]*len(goal)}

        with patch("vrser.planning.motion_planning.plan_arm", side_effect=blocked_direct):
            result = plan({"rows":rows, "calibration":self.cal, "home_joints_deg":homes})
        self.assertEqual([s["arm"] for s in result["stages"]], ["piper", "nero"])
        self.assertTrue(any(detour for _, detour in detour_calls))

    def test_unreachable_target_has_no_executable_result(self):
        kin = ArmKinematics("piper", self.cal)
        start = np.radians(self.rows["piper"]["joints_deg"])
        target = kin.tcp(start); target[:3,3] = [3.,3.,3.]
        low, high, _ = joint_bounds("piper", self.cal, Model(ROOT/"models/piper.urdf"), start)
        with self.assertRaises(PlanningError): kin.solve(target, start, low, high)

    def test_blocked_direct_path_does_not_automatically_choose_a_detour(self):
        arm="piper"; kin=ArmKinematics(arm,self.cal)
        target=kin.tcp(np.radians(self.rows[arm]["joints_deg"]));target[2,3]+=.01
        class Blocked:
            last_reason="测试障碍"
            def __init__(self,*args):pass
            def valid(self,*args):return True
            def edge(self,*args):return False
        with patch("vrser.planning.motion_planning.PlanningScene",Blocked), self.assertRaisesRegex(PlanningError,"直达路径受阻"):
            plan({"arm":arm,"rows":self.rows,"target":target.tolist(),"calibration":self.cal})

    def test_collision_checker_rejects_table_and_overlapping_arms(self):
        scene = PlanningScene(self.cal, self.rows, "piper")
        q = np.radians(self.rows["piper"]["joints_deg"])
        self.assertTrue(scene.valid(q), scene.last_reason)
        # Move the reference plane through a moving link.
        original = scene.frames
        def underground(arm, raw):
            frames = original(arm, raw)
            for transform in frames.values(): transform[2,3] -= .3
            return frames
        with patch.object(scene, "frames", side_effect=underground):
            self.assertFalse(scene.valid(q))
            self.assertIn("台面", scene.last_reason)
        with patch.object(scene.engine, "evaluate", return_value={"distance_mm":0.}):
            self.assertFalse(scene.valid(q))
            self.assertIn("两臂", scene.last_reason)
        with patch.object(scene.engine, "evaluate", return_value={"distance_mm":9.99}):
            self.assertFalse(scene.valid(q))
            self.assertIn("低于 10 mm", scene.last_reason)
        with patch.object(scene.engine, "evaluate", return_value={"distance_mm":10.}):
            self.assertTrue(scene.valid(q), scene.last_reason)

    def test_d455_support_spans_the_table_and_blocks_both_arms(self):
        import trimesh
        top = matrix(self.cal["transforms"]["world_from_d455"])[:3,3]
        straight = d455_support_mesh(self.cal, support=False)
        np.testing.assert_allclose(straight.bounds[:, :2], [top[:2]-.01, top[:2]+.01], atol=1e-4)
        np.testing.assert_allclose(straight.bounds[:, 2], [0., top[2]], atol=1e-9)
        self.assertTrue(straight.is_convex)

        # Saved L-shaped support shifts vertical pole to measured XY while keeping D455 optical center unchanged.
        saved = json.loads((ROOT/"records/d455-support.json").read_text())
        pole_xy = np.asarray(saved["pole_xy_m"], dtype=float)
        l_support = d455_support_mesh(self.cal)
        self.assertAlmostEqual(float(l_support.bounds[0, 2]), 0., places=6)
        self.assertGreaterEqual(float(l_support.bounds[1, 2]), float(top[2]))
        cm = trimesh.collision.CollisionManager()
        cm.add_object("support", l_support)
        for pt, expected_hit in (
            ((top[0], top[1], 0.30), False),  # space directly under optical center is clear
            ((pole_xy[0], pole_xy[1], 0.30), True),  # shifted vertical pole collides
            (((pole_xy[0] + top[0]) * 0.5, (pole_xy[1] + top[1]) * 0.5, top[2]), True),  # top L-arm collides
        ):
            probe = trimesh.creation.icosphere(subdivisions=2, radius=0.01)
            probe.apply_translation(pt)
            probe_cm = trimesh.collision.CollisionManager()
            probe_cm.add_object("probe", probe)
            hit, _ = probe_cm.in_collision_other(cm, return_names=True)
            self.assertEqual(bool(hit), expected_hit)

        for arm in ("piper", "nero"):
            calibration = deepcopy(self.cal)
            base = matrix(calibration["transforms"][f"world_from_{arm}_base"])
            calibration["d455_support"] = {"pole_xy_m": base[:2,3].tolist(), "radius_m": 0.01}
            scene = PlanningScene(calibration, self.rows, arm)
            q = np.radians(self.rows[arm]["joints_deg"])
            self.assertFalse(scene.valid(q))
            self.assertIn(f"{arm.upper()} 与 D455 支撑杆碰撞", scene.last_reason)

    def test_d455_keepout_uses_20mm_radius(self):
        arm = "piper"
        q = np.radians(self.rows[arm]["joints_deg"])
        scene = PlanningScene(self.cal, self.rows, arm)
        frames = scene.frames(arm, q)
        tcp = frames["tcp"][:3, 3]
        # Place the D455 optical center above the arm so the vertical support cylinder is out of the way,
        # and evaluate the keepout directly around a moving link's bounding box.
        link = "gripper_base"
        t = frames[link]
        pts = scene.vertices[arm][link] @ t[:3, :3].T + t[:3, 3]
        hi = pts.max(axis=0)

        # 50 mm above link max Z -> allowed (previously blocked by 90 mm keepout)
        cal_far = deepcopy(self.cal)
        cal_far["transforms"]["world_from_d455"][0][3] = float(hi[0])
        cal_far["transforms"]["world_from_d455"][1][3] = float(hi[1])
        cal_far["transforms"]["world_from_d455"][2][3] = float(hi[2] + 0.05)
        scene_far = PlanningScene(cal_far, self.rows, arm)
        with patch.object(scene_far.engine, "evaluate", return_value={"distance_mm": 500., "intersecting": False, "d455_support": {}}):
            self.assertTrue(scene_far.valid(q), scene_far.last_reason)

        # 15 mm above link max Z -> blocked by 20 mm keepout
        cal_near = deepcopy(self.cal)
        cal_near["transforms"]["world_from_d455"][0][3] = float(hi[0])
        cal_near["transforms"]["world_from_d455"][1][3] = float(hi[1])
        cal_near["transforms"]["world_from_d455"][2][3] = float(hi[2] + 0.015)
        scene_near = PlanningScene(cal_near, self.rows, arm)
        with patch.object(scene_near.engine, "evaluate", return_value={"distance_mm": 500., "intersecting": False, "d455_support": {}}):
            self.assertFalse(scene_near.valid(q))
            self.assertIn("进入 D455 的 20 mm 保护范围", scene_near.last_reason)

    def test_continuous_profile_preserves_legacy_caps_and_waypoints(self):
        for count in (6, 7):
            a = np.zeros(count); b = np.arange(count) * 2.; c = b * 2.
            curve = build_joint_trajectory(np.radians([a, b, c]), 5)
            for stamp, point in zip(curve.knot_times_s, (a,b,c), strict=True):
                np.testing.assert_allclose(curve.position(stamp), point, atol=1e-8)
            times = np.linspace(0,curve.duration_s,2001)
            values = np.asarray([curve.position(t) for t in times])
            self.assertLessEqual(np.abs(np.diff(values,axis=0)).max()/(times[1]-times[0]), TASK_JOINT_CAPS[0]+1e-5)


class ControlTests(unittest.TestCase):
    def test_sdk_encoder_guard_accepts_raw_joint_packets_including_nero_170(self):
        for arm, firmware in (("piper", PiperFW.V189), ("nero", NeroFW.V121)):
            sdk = AgxArmFactory.create_arm(create_agx_arm_config(robot=arm, firmeware_version=firmware,
                                                                 interface="socketcan", channel="can0"))
            raw = np.array([.01*i for i in range(6 if arm == "piper" else 7)])
            guard = SDKSession.__new__(SDKSession)
            guard.arm, guard.target, guard.authorized = arm, raw, True
            ids = []
            for message in sdk._deal_move_j_msgs(raw.tolist()):
                packet = sdk._parser.pack(message); ids.append(packet.arbitration_id)
                guard.validate_frame(packet.arbitration_id, bytes(packet.data))
            if arm == "nero": self.assertEqual(ids[-1], 0x170)
            with self.assertRaises(PlanningError): guard.validate_frame(0x159, bytes(8))
            with self.assertRaises(PlanningError): guard.validate_frame(0x151, bytes((1,1,MOVE_J_SPEED_PERCENT+1,0,0,0,0,0)))
            # A display-angle offset may never be quietly sent as a raw angle.
            wrong = raw.copy(); wrong[1] += .1
            packet = sdk._parser.pack(sdk._deal_move_j_msgs(wrong.tolist())[0])
            with self.assertRaises(PlanningError): guard.validate_frame(packet.arbitration_id, bytes(packet.data))
            guard.authorized = False
            with self.assertRaises(PlanningError): guard.validate_frame(0x151, bytes((1,1,5,0,0,0,0,0)))

    def test_disconnect_guard_accepts_only_the_sdk_all_joint_disable(self):
        for arm, firmware, joint_id in (("piper", PiperFW.V189, 7), ("nero", NeroFW.V121, 8)):
            sdk = AgxArmFactory.create_arm(create_agx_arm_config(robot=arm, firmeware_version=firmware,
                                                                 interface="socketcan", channel="can0"))
            guard = SDKSession.__new__(SDKSession)
            guard.arm, guard.authorized, guard.disable_only = arm, True, True
            packet = sdk._parser.pack(sdk._MSG_MotorEnableDisableConfig(joint_index=joint_id, enable_flag=1))
            self.assertEqual(packet.arbitration_id, 0x471)
            guard.validate_frame(packet.arbitration_id, bytes(packet.data))
            with self.assertRaises(PlanningError):
                guard.validate_frame(0x471, bytes((joint_id, 2, 0, 0, 0, 0, 0, 0)))
            with self.assertRaises(PlanningError):
                guard.validate_frame(0x155, bytes(8))

    def test_stale_feedback_and_other_arm_drift_reject_before_sdk_creation(self):
        rows = sample_rows()
        with self.assertRaises(PlanningError): check_snapshot(rows)
        now = time.time()
        for row in rows.values():
            row.update(timestamp=now, joint_timestamp=now)
            row["gripper"]["timestamp"] = now
        expected = deepcopy(rows); rows["nero"]["joints_deg"][0] += 1.
        with self.assertRaises(PlanningError): check_snapshot(rows, expected, "piper")

    def test_tracking_pairs_each_joint_with_the_command_at_its_own_feedback_time(self):
        from collections import deque
        sent = deque([(0,[0.]*7),(100,[20.]*7),(200,[40.]*7)])
        row = {"joints_deg":[29.9]*6+[49.9], "joint_sample_ns":[150]*6+[250]}
        np.testing.assert_allclose(tracking_errors("nero", row, sent), [9.9]*7)
        row["joints_deg"][-1] = 50.1
        self.assertGreater(tracking_errors("nero", row, sent)[6], 10.)

    def test_streaming_both_arms_arrival_tracking_failure_and_stop(self):
        for arm, outcome in (("piper", "succeeded"), ("nero", "succeeded"), ("nero", "stop"),
                             ("piper", "deviation"), ("nero", "slow_collision"), ("nero", "live_collision")):
            rows = sample_rows(); sent = []; emergency = []
            class Feedback:
                def snapshot(self):
                    result = deepcopy(rows)
                    for row in result.values():
                        stamp = time.time_ns()
                        row.update(timestamp=stamp/1e9, joint_timestamp=stamp/1e9,
                                   joint_sample_ns=[stamp]*len(row["joints_deg"]))
                        row["gripper"]["timestamp"] = stamp/1e9
                    return result
                motion_snapshot = snapshot
            feedback = Feedback()
            class Session:
                tx_count = 0
                authorized = True
                def __init__(self, *args): pass
                def takeover(self, start, cancel): pass
                def status(self): pass
                def dispatch(self, raw):
                    sent.append(raw.copy()); self.tx_count += 1
                    actual = np.degrees(raw)
                    if outcome == "deviation": actual[-1] += 15.1
                    rows[arm]["joints_deg"] = actual.tolist()
                    if outcome == "stop": executor.stop()
                def emergency_stop(self): emergency.append(True)
                def close(self): pass
            class Scene:
                last_reason = "测试碰撞"
                def __init__(self, cal, rows, arm): self.rows = deepcopy(rows); self.fixed = {}; self.checks = 0
                def edge(self, *args): return True
                def valid(self, *args):
                    self.checks += 1
                    if outcome == "slow_collision": time.sleep(.065)
                    return outcome != "live_collision" or self.checks < 3
                def frames(self, *args): return {}
            messages = []
            executor = MotionExecutor(feedback, {}, lambda message,state: messages.append((message,state)), session_factory=Session)
            request = {"arm":arm, "id":"mock", "rows":feedback.snapshot(), "calibration":{}}
            start = np.radians(rows[arm]["joints_deg"]); end = start+.005
            result = {"execution_mode":EXECUTION_MODE, "lower_raw_rad":(start-1).tolist(), "upper_raw_rad":(start+1).tolist(),
                      "waypoints_raw_rad":[start.tolist(),end.tolist()], "speed_percent":5}
            with tempfile.TemporaryDirectory() as folder, patch("vrser.hardware.motion_driver.ROOT", Path(folder)), patch("vrser.hardware.motion_driver.PlanningScene", Scene):
                (Path(folder)/"records/plans/mock").mkdir(parents=True)
                executor.start(request, result, 1); executor.thread.join(timeout=5.)
                self.assertFalse(executor.running)
                log = json.loads((Path(folder)/"records/plans/mock/execution.json").read_text())
            if outcome == "live_collision":
                self.assertEqual(emergency, [True])
                self.assertEqual(log["status"], "stopped")
                self.assertIn("运行碰撞检查失败", log["error"])
                continue
            self.assertFalse(emergency)
            if outcome in ("succeeded", "slow_collision"):
                self.assertEqual(log["status"], "succeeded", messages)
                self.assertGreater(len(sent), 20)
                np.testing.assert_allclose(sent[-1], end)
                if outcome == "slow_collision":
                    self.assertGreaterEqual(log["max_cycle_stage_ms"]["collision"], 65.)
                    self.assertLess(log["max_dispatch_gap_ms"], 75.)
            else:
                self.assertEqual(len(sent), 1)
                self.assertEqual(log["status"], "stopped")
                self.assertIn("15°" if outcome == "deviation" else "已停止下发", log["error"])

    def test_streaming_suppresses_cyclic_gc_and_restores_state(self):
        import gc
        rows = sample_rows()
        gc_states_during_dispatch = []

        class Feedback:
            def snapshot(self):
                result = deepcopy(rows)
                for row in result.values():
                    stamp = time.time_ns()
                    row.update(timestamp=stamp/1e9, joint_timestamp=stamp/1e9,
                               joint_sample_ns=[stamp]*len(row["joints_deg"]))
                    row["gripper"]["timestamp"] = stamp/1e9
                return result
            motion_snapshot = snapshot

        class Session:
            tx_count = 0
            authorized = True
            def __init__(self, *args): pass
            def takeover(self, start, cancel): pass
            def status(self): pass
            def dispatch(self, raw):
                gc_states_during_dispatch.append(gc.isenabled())
                self.tx_count += 1
                rows["nero"]["joints_deg"] = np.degrees(raw).tolist()
            def emergency_stop(self): pass
            def close(self): pass

        class Scene:
            last_reason = ""
            def __init__(self, cal, init_rows, arm): self.rows = deepcopy(init_rows); self.fixed = {}; self.checks = 0
            def edge(self, *args): return True
            def valid(self, *args): self.checks += 1; return True
            def frames(self, *args): return {}

        fb = Feedback()
        executor = MotionExecutor(fb, {}, lambda *_: None, session_factory=Session)
        request = {"arm": "nero", "id": "gc-check", "rows": fb.snapshot(), "calibration": {}}
        start = np.radians(rows["nero"]["joints_deg"])
        end = start + 0.004
        result = {
            "execution_mode": EXECUTION_MODE,
            "lower_raw_rad": (start - 1.).tolist(),
            "upper_raw_rad": (start + 1.).tolist(),
            "waypoints_raw_rad": [start.tolist(), end.tolist()],
            "speed_percent": 5,
        }
        was_enabled = gc.isenabled()
        gc.enable()
        try:
            with tempfile.TemporaryDirectory() as folder, patch("vrser.hardware.motion_driver.ROOT", Path(folder)), patch("vrser.hardware.motion_driver.PlanningScene", Scene):
                (Path(folder) / "records/plans/gc-check").mkdir(parents=True)
                executor.start(request, result, 1)
                executor.thread.join(timeout=5.)
                log = json.loads((Path(folder) / "records/plans/gc-check/execution.json").read_text())
            self.assertEqual(log["status"], "succeeded")
            self.assertGreater(len(gc_states_during_dispatch), 5)
            self.assertTrue(all(enabled is False for enabled in gc_states_during_dispatch))
            self.assertTrue(gc.isenabled())
        finally:
            if not was_enabled:
                gc.disable()

    def test_worker_cancel_and_async_status_writer(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            (d / "parent.heartbeat").touch()
            stopped = threading.Event()
            cancel = WorkerCancel(d, os.getppid(), stopped, poll_s=0.01)
            writer = AsyncStatusWriter(d)
            try:
                self.assertFalse(cancel.is_set())
                writer("运行中", "running")
                writer("执行完成", "done")
                (d / "cancel.flag").touch()
                self.assertTrue(cancel.wait(0.3))
                self.assertTrue(cancel.is_set())
            finally:
                cancel.close()
                writer.close()
            payload = json.loads((d / "execution-status.json").read_text())
            self.assertEqual(payload, {"message": "执行完成", "state": "done"})


if __name__ == "__main__":
    unittest.main()
