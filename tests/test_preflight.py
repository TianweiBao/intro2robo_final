"""Preflight logic tests; no hardware, camera, serial or network access."""
import unittest

import numpy as np

from scripts.preflight import (FAIL, PASS, SKIP, WARN, Report, check_config, compare_tool, fiducial_shift,
                               parse_dshow_devices, resolve_camera)

NEW_FORMAT = '''[in#0 @ 0001] "Sharing Camera" (video)
[in#0 @ 0001]   Alternative name "@device_pnp_\\\\?\\root#image#0000#{65e8}\\global"
[in#0 @ 0001] "Integrated Camera" (video)
[in#0 @ 0001]   Alternative name "@device_pnp_\\\\?\\usb#vid_04f2&pid_b7e0&mi_00#6&30a6#{65e8}\\global"
[in#0 @ 0001] "Innomaker-U20CAM-1080p-S1" (video)
[in#0 @ 0001]   Alternative name "@device_pnp_\\\\?\\usb#vid_0c45&pid_6366&mi_00#6&183a#{65e8}\\global"
[in#0 @ 0001] "Microphone Array" (audio)
[in#0 @ 0001]   Alternative name "@device_cm_{33D9}\\wave_{B5CA}"
Error opening input file dummy.'''

OLD_FORMAT = '''[dshow @ 01] DirectShow video devices (some may be both video and audio devices)
[dshow @ 01]  "HD Pro Webcam C920"
[dshow @ 01]     Alternative name "@device_pnp_\\\\?\\usb#vid_046d&pid_082d&mi_00#7&1#{65e8}\\global"
[dshow @ 01] DirectShow audio devices
[dshow @ 01]  "Microphone (HD Pro Webcam C920)"
[dshow @ 01]     Alternative name "@device_cm_{33D9}\\wave_{1}"'''


class DeviceTests(unittest.TestCase):
    def test_parses_current_ffmpeg_listing_in_index_order(self):
        devices = parse_dshow_devices(NEW_FORMAT)
        self.assertEqual([d["name"] for d in devices], ["Sharing Camera", "Integrated Camera", "Innomaker-U20CAM-1080p-S1"])
        self.assertEqual(devices[2]["index"], 2)
        self.assertIn("vid_0c45&pid_6366", devices[2]["usb_id"])

    def test_parses_older_sectioned_listing_and_ignores_audio(self):
        devices = parse_dshow_devices(OLD_FORMAT)
        self.assertEqual(len(devices), 1)
        self.assertIn("vid_046d", devices[0]["usb_id"])

    def test_resolves_by_name_and_usb_id(self):
        devices = parse_dshow_devices(NEW_FORMAT)
        found = resolve_camera(devices, {"device_name": "Innomaker-U20CAM-1080p-S1", "usb_id_contains": "VID_0C45"})
        self.assertEqual(found["index"], 2)

    def test_missing_or_ambiguous_camera_is_an_error(self):
        devices = parse_dshow_devices(NEW_FORMAT)
        with self.assertRaises(ValueError):
            resolve_camera(devices, {"device_name": None, "usb_id_contains": "vid_046d"})  # C920 unplugged
        with self.assertRaises(ValueError):
            resolve_camera(devices, {"device_name": None, "usb_id_contains": "usb#"})  # matches two


class GeometryTests(unittest.TestCase):
    def test_fiducial_shift_converts_pixels_to_mm_at_the_tag(self):
        reference = np.array([[100, 100], [156.4, 100], [156.4, 156.4], [100, 156.4]])  # 28.2 mm = 56.4 px
        result = fiducial_shift(reference, reference+[4, 0], .0282)
        self.assertAlmostEqual(result["max_shift_px"], 4.)
        self.assertAlmostEqual(result["max_shift_mm"], 2.)

    def test_tool_comparison_wraps_angles(self):
        expected = dict(x_m=0., y_m=.164, z_m=-.03, theta_x_deg=179.9, theta_y_deg=0., theta_z_deg=0.)
        actual = dict(expected, y_m=.1645, theta_x_deg=-179.9)
        ok, mm, deg = compare_tool(actual, expected, 1., .5)
        self.assertTrue(ok)
        self.assertAlmostEqual(mm, .5)
        self.assertAlmostEqual(deg, .2, places=6)
        self.assertFalse(compare_tool(dict(actual, z_m=-.028), expected, 1., .5)[0])


class VerdictTests(unittest.TestCase):
    def test_verdicts(self):
        report = Report()
        report.add("x", "a", PASS)
        report.add("x", "b", WARN)
        self.assertEqual(report.verdict(), ("READY", 0))
        report.add("x", "c", SKIP)
        self.assertEqual(report.verdict(), ("INCOMPLETE", 2))
        report.add("x", "d", FAIL)
        self.assertEqual(report.verdict(), ("NOT READY", 1))

    def test_detects_stale_proof_camera_index(self):
        """The real clash: proof config side_source 3, InnoMaker now index 2."""
        report = Report()
        check_config(report, {"robot": {}, "tip_check": {}, "pipette": {}},
                     {"side": {"index": 2, "name": "Innomaker-U20CAM-1080p-S1"}})
        side = next(c for c in report.checks if c["name"] == "proof side_source")
        self.assertEqual(side["status"], FAIL)
        self.assertIn("--side-source 2", side["detail"])


if __name__ == "__main__":
    unittest.main()
