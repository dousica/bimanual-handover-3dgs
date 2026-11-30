"""Enable at the measured pose, with fake hardware only."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import Mock
import numpy as np

from vrser.hardware.bridge import control_status
from vrser.hardware.control_enable import enable_at_current_pose,EnableError

ROOT=Path(__file__).resolve().parents[1]


class EnableTests(unittest.TestCase):
    def test_control_ready_requires_all_joints_enabled_and_can_mode(self):
        now=time.time()
        controller={"timestamp":now,"mode_code":1,"status_code":0,"move_mode":1,"error_code":0}
        for count in (6,7):
            drives={i:{"timestamp":now,"enabled":True,"fault_bits":0} for i in range(1,count+1)}
            self.assertTrue(control_status(controller,drives,count,now)["ready"])
            drives[count]["enabled"]=False
            self.assertFalse(control_status(controller,drives,count,now)["ready"])
            drives[count]["enabled"]=True;drives[count]["fault_bits"]=16
            self.assertFalse(control_status(controller,drives,count,now)["ready"])
            drives[count]["fault_bits"]=0
            self.assertFalse(control_status({**controller,"mode_code":3},drives,count,now)["ready"])
            self.assertFalse(control_status(controller,drives,count,now+1)["ready"])

    def test_enabling_passes_only_the_current_raw_joint_pose_to_sdk(self):
        rows=json.loads((ROOT/"tests/tcp-start-fixture.json").read_text())["rows"]
        rows["nero"]["joints_deg"] = [120.8,-99.,-2.3,121.,-3.9,-5.,88.]
        feedback=Mock()
        def snapshot():
            result=deepcopy(rows)
            for row in result.values():row.update(timestamp=time.time(),joint_timestamp=time.time())
            return result
        feedback.snapshot.side_effect=snapshot
        session=Mock(tx_count=5)
        factory=Mock(return_value=session)
        result=enable_at_current_pose("nero",{},feedback,threading.Event(),factory)
        self.assertTrue(result["control_ready"])
        np.testing.assert_allclose(session.takeover.call_args.args[0],np.radians(rows["nero"]["joints_deg"]))
        session.send.assert_not_called()
        session.close.assert_called_once()
        self.assertFalse(result["new_tcp_target_sent"])

    def test_no_feedback_prevents_sdk_creation(self):
        feedback=Mock();feedback.snapshot.return_value={"piper":{"ok":False}}
        factory=Mock()
        with self.assertRaisesRegex(EnableError,"未收到新鲜完整的关节反馈"):
            enable_at_current_pose("piper",{},feedback,threading.Event(),factory)
        factory.assert_not_called()


if __name__=="__main__":unittest.main()
