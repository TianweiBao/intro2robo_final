"""Skipped annotations must preserve independent planar fit/validation coverage."""
import unittest

from scripts.annotate_plate_grid import (load_grid_spec, validate_click_coverage,
                                         roi_from_display, original_pixel)


class GridAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_grid_spec('config/plate_grid_points_01.json')
        self.clicks = [[100., 100.] for _ in self.spec['points']]

    def test_full_coverage_and_hidden_interior_points(self):
        validate_click_coverage(self.spec, self.clicks)
        for i, p in enumerate(self.spec['points']):
            if p['label'] in (16, 17):
                self.clicks[i] = None
        validate_click_coverage(self.spec, self.clicks)

    def test_rejects_incomplete_or_empty_annotations(self):
        for clicks in (self.clicks[:-1], [None] * len(self.clicks)):
            with self.assertRaises(ValueError):
                validate_click_coverage(self.spec, clicks)

    def test_rejects_collinear_remaining_split(self):
        for i, p in enumerate(self.spec['points']):
            if p['split'] == 'validation' and p['grid_steps_xy'][0] != -5:
                self.clicks[i] = None
        with self.assertRaises(ValueError):
            validate_click_coverage(self.spec, self.clicks)

    def test_zoom_preserves_original_full_resolution_hole_coordinates(self):
        roi = roi_from_display((200, 100, 600, 400), (1920, 1080), (1280, 720))
        self.assertEqual(roi, (300, 150, 900, 600))
        zoomed = original_pixel(640, 400, roi, (1280, 800))
        full = original_pixel(500, 300, (0, 0, 1920, 1080), (1280, 720))
        self.assertEqual(zoomed, [750., 450.])
        self.assertEqual(zoomed, full)

    def test_cancelled_region_and_instruction_bar_cannot_be_saved_as_hole(self):
        for rectangle in ((0, 0, 0, 0), (-1, 0, 200, 100), (1200, 0, 200, 100)):
            with self.assertRaises(ValueError):
                roi_from_display(rectangle, (1920, 1080), (1280, 720))
        roi = (300, 150, 900, 600)
        for point in ((100, 820), (1280, 200), (-1, 100)):
            self.assertIsNone(original_pixel(*point, roi, (1280, 800)))


if __name__ == '__main__':
    unittest.main()
