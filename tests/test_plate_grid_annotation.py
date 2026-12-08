"""Skipped annotations must preserve independent planar fit/validation coverage."""
import unittest

from scripts.annotate_plate_grid import load_grid_spec, validate_click_coverage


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


if __name__ == '__main__':
    unittest.main()
