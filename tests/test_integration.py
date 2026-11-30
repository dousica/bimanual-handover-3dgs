import ast
import json
from pathlib import Path
import struct
import time
import unittest
from unittest.mock import patch

import numpy as np
import yourdfpy

from vrser.hardware.bridge import decode_gripper, Feedback
from vrser.kinematics.collisions import CollisionPreview
from vrser.kinematics.kinematics import Model, corrected_angles, corrected_feedback_pose, gap, matrix, nominal_fk

ROOT=Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal=json.loads((ROOT / "config/calibration.json").read_text())
        cls.models={a:Model(ROOT/"models"/f"{a}.urdf") for a in ("piper","nero")}
        cls.samples=json.loads((ROOT/"tests/feedback-fixtures.json").read_text())

    def test_official_models_match_all_forty_controller_samples(self):
        for arm,rows in self.samples.items():
            model=self.models[arm]
            for sample in rows:
                q=sample["joints_deg_raw"]
                pose=model.frames(np.radians(q))[f"link{len(q)}"]
                mm,deg=gap(pose,sample["base_from_tool_raw"])
                self.assertLess(mm,.2,(arm,mm))
                self.assertLess(deg,.01,(arm,deg))
                corrected=corrected_angles(arm,q,self.cal["config"])
                actual=model.frames(np.radians(corrected))[f"link{len(q)}"]
                expected=corrected_feedback_pose(arm,sample["base_from_tool_raw"],q,self.cal["config"])
                mm,deg=gap(actual,expected)
                self.assertLess(mm,.2)
                self.assertLess(deg,.01)

    def test_yourdfpy_used_by_viser_preserves_actual_angles_beyond_generic_limits(self):
        for arm,model in self.models.items():
            loader=yourdfpy.URDF.load(model.path,load_meshes=False,build_scene_graph=True)
            for row in self.samples[arm]:
                q=np.radians(corrected_angles(arm,row["joints_deg_raw"],self.cal["config"]))
                cfg={f"joint{i+1}":v for i,v in enumerate(q)}; cfg["gripper"]=.03
                loader.update_cfg(cfg)
                expected=model.frames(q,.03)
                for link in ("tcp","gripper_link1",f"link{len(q)}"):
                    mm,deg=gap(loader.get_transform(link),expected[link])
                    self.assertLess(mm,1e-6)
                    self.assertLess(deg,1e-4)

    def test_same_gripper_meshes_and_individual_mounts(self):
        for part in ("gripper_base","gripper_link1","gripper_link2"):
            paths=[]
            for model in self.models.values():
                node=model.root.find(f"link[@name='{part}']/visual/geometry/mesh")
                paths.append((model.path.parent/node.get("filename")).resolve())
            self.assertEqual(*paths)
            self.assertTrue(paths[0].is_file())
        p=self.models["piper"].frames(np.zeros(6))["tcp"]
        n=self.models["nero"].frames(np.zeros(7))["tcp"]
        self.assertFalse(np.allclose(p,n))

    def test_recorded_independent_table_contact_is_reproduced(self):
        fixture=json.loads((ROOT/"tests/table-contact-fixture.json").read_text())
        for arm,model in self.models.items():
            row=fixture["observation"]["robots"][arm]
            q=corrected_angles(arm,row["joints_deg"],self.cal["config"])
            base=matrix(self.cal["transforms"][f"world_from_{arm}_base"])
            point=(base@model.frames(np.radians(q))["tcp"])[:3,3]*1000.
            np.testing.assert_allclose(point,fixture["expected"][arm]["corrected_tcp_world_mm"],atol=.2)

    def test_fcl_detects_overlap_and_separation(self):
        engine=CollisionPreview(self.models)
        local={a:m.frames(np.zeros(6 if a=="piper" else 7),.03) for a,m in self.models.items()}
        overlap=engine.evaluate(local)
        self.assertTrue(overlap["intersecting"])
        shifted={a:{k:v.copy() for k,v in frames.items()} for a,frames in local.items()}
        for pose in shifted["nero"].values(): pose[0,3]+=10.
        separated=engine.evaluate(shifted)
        self.assertFalse(separated["intersecting"])
        self.assertGreater(separated["distance_mm"],8000.)
        self.assertFalse(separated["motion_protection"])


class FeedbackTests(unittest.TestCase):
    def test_gripper_signed_value_and_mode(self):
        row=decode_gripper(struct.pack(">ihBB",25000,-5,64,0))
        self.assertTrue(row["ok"])
        self.assertEqual(row["raw_width_mm"],25.)
        self.assertEqual(row["effort_raw"],-5)
        self.assertFalse(decode_gripper(struct.pack(">ihBB",25000,0,64,1))["ok"])
        self.assertFalse(decode_gripper(struct.pack(">ihBB",250000,0,64,0))["ok"])

    def test_can_modules_have_no_transmit_calls(self):
        for name in ("can_reader.py","bridge.py"):
            tree=ast.parse((ROOT/name).read_text())
            calls=[node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)]
            self.assertFalse(set(calls)&{"send","sendall","sendto","sendmsg"})

    def test_display_targets_latest_complete_joint_packet(self):
        import threading
        class Reader:
            _lock=threading.Lock(); _joints=[(99.95,[0.]*7)]; joint_count=7
            interface="can1"; adapter_serial="nero"
            def snapshot(self,target=None):
                self.target=target
                return {"ok":True,"joints_deg":[0.]*7}
        class Gripper:
            def snapshot(self): return {"ok":False}
        adapter=Feedback.__new__(Feedback)
        reader=Reader(); adapter.robots={"nero":reader}; adapter.grippers={"nero":Gripper()}
        with patch("vrser.hardware.bridge.time.time",return_value=100.):
            self.assertTrue(adapter.snapshot()["nero"]["ok"])
        self.assertEqual(reader.target,99.95)

    def test_display_accepts_fresh_joint_packet_when_flange_is_13ms_earlier(self):
        import threading
        class Reader:
            _lock=threading.Lock(); _joints=[(99.99,[1.]*7)]; joint_count=7
            interface="can1"; adapter_serial="nero"
            def snapshot(self,target=None):
                return {"ok":True,"timestamp":99.977,"joints_deg":None}
        class Gripper:
            def snapshot(self): return {"ok":False}
        adapter=Feedback.__new__(Feedback)
        adapter.robots={"nero":Reader()}; adapter.grippers={"nero":Gripper()}
        with patch("vrser.hardware.bridge.time.time",return_value=100.):
            row=adapter.snapshot()["nero"]
        self.assertTrue(row["ok"])
        self.assertEqual(row["joints_deg"],[1.]*7)
        self.assertAlmostEqual(row["pose_joint_skew_s"],.013)
        with patch("vrser.hardware.bridge.time.time",return_value=100.2):
            self.assertFalse(adapter.snapshot()["nero"]["ok"])

    def test_current_joint_packet_remains_usable_without_flange_packet(self):
        import threading
        class Reader:
            _lock=threading.Lock();_joints=[(99.99,[1.]*7)];joint_count=7
            interface="can1";adapter_serial="nero"
            def snapshot(self,target=None):
                return {"ok":False,"timestamp":None,"joints_deg":None,"base_from_tool":None}
        class Gripper:
            def snapshot(self):return {"ok":False}
        adapter=Feedback.__new__(Feedback);adapter.robots={"nero":Reader()};adapter.grippers={"nero":Gripper()}
        with patch("vrser.hardware.bridge.time.time",return_value=100.):
            row=adapter.snapshot()["nero"]
        self.assertTrue(row["ok"])
        self.assertEqual(row["joints_deg"],[1.]*7)
        self.assertIsNone(row["base_from_tool"])
        self.assertEqual(row["timestamp"],99.99)


if __name__=="__main__": unittest.main()
