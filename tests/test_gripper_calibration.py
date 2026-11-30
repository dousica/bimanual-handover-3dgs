"""Offline tests for guarded AGX gripper calibration & force threshold logic."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from pyAgxArm import AgxArmFactory, NeroFW, PiperFW, create_agx_arm_config

from vrser.calibration.gripper_calibration import (
    GripperError,
    GripperSDKSession,
    actual_to_raw_width_mm,
    analyze_force_samples,
    classify_grip_state,
    delete_force_sample,
    interpolate_width_mm,
    load_force_calibration,
    load_width_calibration,
    record_force_sample,
    save_force_thresholds,
    save_width_calibration,
    validate_gripper_frame,
)


class GripperCalibrationTests(unittest.TestCase):
    def test_whitelist_accepts_only_bounded_gripper_frames_and_blocks_arm_frames(self):
        # Valid 0x159 move: 50 mm, 0.8 N, enable width mode
        validate_gripper_frame(0x159, struct.pack(">ihBB", 50_000, 800, 1, 0))
        # Valid 0x159 disable
        validate_gripper_frame(0x159, struct.pack(">ihBB", 0, 0, 0, 0))
        # Valid 0x159 zeroing
        validate_gripper_frame(0x159, struct.pack(">ihBB", 0, 0, 0, 0xAE))
        # Valid 0x477 param query=4
        validate_gripper_frame(0x477, bytes((4, 0, 0, 0, 0, 0, 0, 0)))
        # Valid 0x47D range config (70 or 100 mm)
        validate_gripper_frame(0x47D, bytes((100, 100, 1, 0, 0, 0, 0, 0)))
        validate_gripper_frame(0x47D, bytes((100, 70, 1, 0, 0, 0, 0, 0)))

        # Reject out-of-range width / force / angle mode / arm joint IDs
        with self.assertRaises(GripperError):
            validate_gripper_frame(0x159, struct.pack(">ihBB", 120_000, 800, 1, 0))
        with self.assertRaises(GripperError):
            validate_gripper_frame(0x159, struct.pack(">ihBB", 50_000, 2500, 1, 0))
        with self.assertRaises(GripperError):
            validate_gripper_frame(0x159, struct.pack(">ihBB", 50_000, 800, 5, 0))
        with self.assertRaises(GripperError):
            validate_gripper_frame(0x159, struct.pack(">ihBB", 10_000, 0, 0, 0xAE))
        for arm_id in (0x150, 0x151, 0x155, 0x156, 0x157, 0x170, 0x471):
            with self.assertRaises(GripperError):
                validate_gripper_frame(arm_id, bytes(8))

    def test_official_sdk_packed_gripper_packets_pass_whitelist_for_both_arms(self):
        for arm, fw in (("piper", PiperFW.V189), ("nero", NeroFW.V121)):
            robot = AgxArmFactory.create_arm(
                create_agx_arm_config(robot=arm, firmeware_version=fw, interface="socketcan", channel="can0")
            )
            eff = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            from pyAgxArm.protocols.can_protocol.msgs.effector.agx_gripper.default import (
                ArmMsgGripperCtrl,
                ArmMsgGripperTeachingPendantParamConfig,
            )
            from pyAgxArm.protocols.can_protocol.msgs.piper.default import ArmMsgParamEnquiryAndConfig

            for msg in (
                ArmMsgGripperCtrl(value=65_000, force=900, status_code=1),
                ArmMsgGripperCtrl(status_code=0),
                ArmMsgGripperCtrl(set_zero=0xAE),
                ArmMsgParamEnquiryAndConfig(param_enquiry=4),
                ArmMsgGripperTeachingPendantParamConfig(100, 100, 1),
            ):
                pkt = eff._parser.pack(msg)
                validate_gripper_frame(pkt.arbitration_id, bytes(pkt.data))

    def test_width_calibration_persistence_monotonicity_and_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gripper_calibration.json"
            saved = save_width_calibration("nero", [[0.0, 0.0], [50.0, 44.0], [100.0, 96.0]], max_range_mm=100, path=path)
            self.assertEqual(saved["nero"]["points_mm"], [[0.0, 0.0], [50.0, 44.0], [100.0, 96.0]])
            reloaded = load_width_calibration(path)
            self.assertAlmostEqual(interpolate_width_mm(25.0, reloaded["nero"]["points_mm"]), 22.0)
            self.assertAlmostEqual(actual_to_raw_width_mm(22.0, reloaded["nero"]["points_mm"]), 25.0)
            with self.assertRaises(GripperError):
                save_width_calibration("nero", [[0.0, 0.0], [50.0, 40.0], [60.0, 35.0]], path=path)

    def test_smooth_ramp_streams_monotonic_setpoints(self):
        sent = []

        class FakeEffector:
            def move_gripper_m(self, value, force):
                sent.append((round(value * 1000.0, 3), force))

        session = GripperSDKSession.__new__(GripperSDKSession)
        session.effector = FakeEffector()
        session.tx_count = 0
        res = session.move(80.0, 0.8, speed_mm_s=100.0, start_width_mm=20.0, tick_s=0.05)
        self.assertGreaterEqual(res["steps"], 10)
        self.assertEqual(len(sent), res["steps"])
        self.assertAlmostEqual(sent[-1][0], 80.0)
        widths = [w for w, _ in sent]
        self.assertTrue(all(b > a for a, b in zip(widths, widths[1:])))
        self.assertTrue(all(f == 0.8 for _, f in sent))

    def test_open_and_verify_waits_for_coasting_gripper_to_settle(self):
        from types import SimpleNamespace
        import time

        # Simulate PiPER still opening after ramp ends: 95.5 -> 97.8 -> 99.6 -> 100.1 -> 100.2 -> 100.2
        readings = [95.5, 97.8, 99.6, 100.1, 100.2, 100.2, 100.2, 100.2]
        idx = {"i": 0}

        class CoastingEffector:
            def move_gripper_m(self, value, force):
                pass

            def get_gripper_status(self):
                w = readings[min(idx["i"], len(readings) - 1)]
                idx["i"] += 1
                return SimpleNamespace(
                    msg=SimpleNamespace(mode="width", value=w / 1000.0, force=0.05),
                    timestamp=time.time(),
                )

        session = GripperSDKSession.__new__(GripperSDKSession)
        session.effector = CoastingEffector()
        session.tx_count = 0
        res = session.open_and_verify(
            100.0,
            force_n=0.9,
            speed_mm_s=100.0,
            start_width_mm=99.8,
            settle_dwell_s=0.08,
            settle_drift_mm=0.4,
            settle_timeout_s=1.0,
        )
        self.assertTrue(res["opened"])
        # Must NOT have returned early at 95.5 mm while still coasting!
        self.assertGreaterEqual(res["raw_width_mm"], 100.0)

    def test_force_calibration_classification_and_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "force.json"
            data = load_force_calibration(path)
            th = data["arms"]["nero"]["thresholds"]
            self.assertEqual(classify_grip_state(0.05, 80.0, th)["code"], "released")
            self.assertEqual(classify_grip_state(0.25, 60.0, th)["code"], "transition")
            self.assertEqual(classify_grip_state(0.65, 62.0, th)["code"], "grasped")
            self.assertEqual(classify_grip_state(0.65, 0.5, th)["code"], "empty_closed")

            record_force_sample("nero", {"kind": "open_idle", "label": "空张", "raw_width_mm": 90, "actual_width_mm": 88, "force_n": 0.04}, path=path)
            record_force_sample("nero", {"kind": "grasp_rigid", "label": "刚性块", "raw_width_mm": 42, "actual_width_mm": 40, "force_n": 0.78}, path=path)
            data = record_force_sample("nero", {"kind": "grasp_object", "label": "网球", "raw_width_mm": 64, "actual_width_mm": 61, "force_n": 0.62}, path=path)
            an = analyze_force_samples(data["arms"]["nero"]["samples"], th)
            self.assertTrue(an["margin_ok"])
            self.assertAlmostEqual(an["max_idle_force_n"], 0.04)
            self.assertAlmostEqual(an["min_grasp_force_n"], 0.62)

            saved = save_force_thresholds("nero", {"release_max_n": 0.16, "grasp_min_n": 0.42, "min_object_width_mm": 4.0, "dwell_ms": 300}, path=path)
            self.assertEqual(saved["arms"]["nero"]["thresholds"]["grasp_min_n"], 0.42)

            sid = saved["arms"]["nero"]["samples"][0]["id"]
            after_del = delete_force_sample("nero", sid, path=path)
            self.assertEqual(len(after_del["arms"]["nero"]["samples"]), 2)


if __name__ == "__main__":
    unittest.main()
