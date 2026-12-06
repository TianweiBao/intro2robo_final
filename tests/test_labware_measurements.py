"""Physical white-edge offsets and approximate dish dimensions reach geometry."""
import json
from pathlib import Path
import unittest

import numpy as np

from pipette_sim import specs as S
from pipette_sim.aruco_markers import MARKERS, marker_axes
from pipette_sim.object_frames import load_object_frames
from pipette_sim.physical_print import load_physical_object_frames
from pipette_sim.sim import PipetteSim

ROOT = Path(__file__).resolve().parent.parent


class LabwareMeasurementTests(unittest.TestCase):
    def test_support_white_edges_reconstruct_reported_offsets(self):
        measured = json.loads((ROOT/'config/labware_measurements.json').read_text())['rack_support_tags']
        physical = load_physical_object_frames()['objects']['rack']
        nominal = load_object_frames()['objects']['rack']
        for identifier in (12, 13):
            with self.subTest(tag=identifier):
                report = measured[str(identifier)]
                marker = next(m for m in MARKERS if m['id']==identifier)
                stored = next(m for m in physical['markers'] if m['id']==identifier)
                # White tile size follows this physical print batch, not the 40 mm sim tile.
                half_tile = stored['marker_length_m'] * (40/30) / 2
                center = np.asarray(marker['position_m'])
                right = marker_axes(marker)[:, 0]
                top_gap = S.TUBE_RACK_HEIGHT - (center[2] + half_tile)
                right_gap = measured['support_width_mm']/2000 - (center @ right + half_tile)
                self.assertAlmostEqual(top_gap*1000, report['top_white_edge_below_rack_top_mm'])
                self.assertAlmostEqual(right_gap*1000, report['right_white_edge_from_support_right_mm'])
                expected = np.asarray(physical['T_body_from_object']) @ np.asarray(stored['T_object_from_marker'])
                np.testing.assert_allclose(expected[:3, 3], center)
                original = next(m for m in nominal['markers'] if m['id']==identifier)
                self.assertEqual(stored['T_object_from_marker'], original['T_object_from_marker'])
        back = next(m for m in MARKERS if m['id']==11)
        np.testing.assert_allclose(back['position_m'], [0, .0502, .15])

    def test_dish_dimensions_and_centered_tag_fit(self):
        self.assertAlmostEqual(2*np.pi*(S.DISH.radius+S.DISH_WALL), 17*.0254)
        self.assertAlmostEqual(S.DISH_WALL, .0005)
        self.assertAlmostEqual(S.DISH_HEIGHT, .014)
        self.assertAlmostEqual(S.DISH.depth, .011)
        self.assertAlmostEqual(S.DISH_FLOOR_Z, .003)  # Still an assumption, explicitly recorded.
        for geometry in (load_object_frames(), load_physical_object_frames()):
            marker = geometry['objects']['dish']['markers'][0]
            center = np.asarray(marker['T_object_from_marker'])[:3, 3]
            np.testing.assert_allclose(center[:2], [0, 0])
            self.assertLess(np.sqrt(2)*marker['marker_length_m']*(40/30)/2, S.DISH.radius)
        sim = PipetteSim()
        self.addCleanup(sim.close)
        bottom = sim.model.geom('dish_bottom')
        self.assertAlmostEqual(bottom.size[0], S.DISH_OUTER_RADIUS, places=8)


if __name__ == '__main__':
    unittest.main()
