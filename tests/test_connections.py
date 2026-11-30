"""Connection tests never activate real interfaces or transmit robot commands."""
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import Mock,patch

from vrser.hardware.connections import CANConnector,ConnectError,IP


def link(up,bitrate=None):
    return subprocess.CompletedProcess([],0,json.dumps([{"flags":["UP"] if up else [],"linkinfo":{"info_kind":"can","info_data":{"bittiming":{"bitrate":bitrate}}}}]),"")


class ConnectionTests(unittest.TestCase):
    def connector(self):
        feedback=Mock()
        feedback.robots={a:Mock() for a in ("piper","nero")}
        feedback.robots["piper"]._resolve_interface.return_value="can5"
        feedback.robots["nero"]._resolve_interface.return_value="can2"
        return CANConnector(feedback,Mock(),enable_controller=Mock(return_value={"control_ready":True,"enabled_joints":7}))

    def test_activation_uses_serial_resolved_channel_and_only_network_ip_command(self):
        controller=self.connector()
        controller._command=Mock(side_effect=[link(False),subprocess.CompletedProcess([],0,"",""),link(True,1000000)])
        with patch("vrser.hardware.connections.os.geteuid",return_value=1000):
            self.assertEqual(controller._activate("piper"),"can5")
        command=controller._command.call_args_list[1].args[0]
        self.assertEqual(command,["/usr/bin/sudo","-n",IP,"link","set","dev","can5","up","type","can","bitrate","1000000"])

    def test_already_up_link_does_not_invoke_authorization(self):
        controller=self.connector();controller._command=Mock(return_value=link(True,1000000))
        self.assertEqual(controller._activate("nero"),"can2")
        self.assertEqual(controller._command.call_count,1)

    def test_wrong_active_bitrate_is_not_changed(self):
        controller=self.connector();controller._command=Mock(return_value=link(True,500000))
        with self.assertRaisesRegex(ConnectError,"速率不是"):
            controller._activate("nero")
        self.assertEqual(controller._command.call_count,1)

    def test_declined_authorization_reports_error_without_marking_connected(self):
        controller=self.connector();controller._command=Mock(side_effect=[link(False),
                    subprocess.CompletedProcess([],1,"","password required"),subprocess.CompletedProcess([],126,"","dismissed")])
        with patch("vrser.hardware.connections.os.geteuid",return_value=1000),patch("vrser.hardware.connections.shutil.which",return_value="/usr/bin/pkexec"):
            with self.assertRaisesRegex(ConnectError,"系统授权未完成"):
                controller._activate("piper")
        self.assertEqual(controller._command.call_args_list[-1].args[0][:3],["/usr/bin/pkexec","--disable-internal-agent",IP])

    def test_missing_one_adapter_does_not_prevent_other_arm_connecting(self):
        controller=self.connector()
        controller._activate=Mock(side_effect=[OSError("adapter missing"),"can2"])
        controller.feedback.snapshot.return_value={"nero":{"ok":True,"joints_deg":[0.]*7}}
        controller.start(("piper","nero"));controller.thread.join(timeout=1.)
        state=controller.snapshot()
        self.assertFalse(state["busy"])
        self.assertEqual(state["arms"]["piper"]["phase"],"error")
        self.assertTrue(state["arms"]["nero"]["online"])
        self.assertTrue(state["arms"]["nero"]["control_ready"])
        controller.enable_controller.assert_called_once_with("nero")
        controller.feedback.reconnect.assert_called_once_with(("nero",))

    def test_disconnect_requires_disabled_ack_and_does_not_reconnect_or_enable(self):
        controller=self.connector()
        controller._activate=Mock()
        controller.disable_controller=Mock(side_effect=[{"enabled_joints":1},{"enabled_joints":0}])
        controller.start(("piper","nero"),action="disable")
        controller.thread.join(timeout=1.)
        state=controller.snapshot()
        self.assertFalse(state["busy"])
        self.assertEqual(state["arms"]["piper"]["phase"],"error")
        self.assertEqual(state["arms"]["nero"]["phase"],"disabled")
        self.assertFalse(state["arms"]["nero"]["control_ready"])
        controller._activate.assert_not_called()
        controller.enable_controller.assert_not_called()
        controller.feedback.reconnect.assert_not_called()

    def test_cancel_interrupts_waiting_command(self):
        controller=self.connector();errors=[]
        def wait():
            try:controller._command([sys.executable,"-c","import time;time.sleep(10)"],10.)
            except ConnectError as exc:errors.append(str(exc))
        thread=threading.Thread(target=wait);thread.start()
        time.sleep(.15);controller.stop();thread.join(timeout=1.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors,["连接已取消"])
        self.assertIsNone(controller.process)


if __name__=="__main__":unittest.main()
