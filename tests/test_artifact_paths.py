"""Recorded data paths follow repository copies without modifying captured hashes."""
from pathlib import Path
import unittest
from pipette_sim.artifact_paths import ROOT,repo_artifact_path


class ArtifactPathTests(unittest.TestCase):
    def test_windows_other_checkout_rebases_to_current_config(self):
        value=r'Z:\another-computer\project\config\plate_grid_points_1inch_candidate.json'
        self.assertEqual(repo_artifact_path(value),ROOT/'config/plate_grid_points_1inch_candidate.json')

    def test_relative_and_missing_dataset_paths_remain_repo_scoped(self):
        self.assertEqual(repo_artifact_path('config/plate_grid_points_1inch_candidate.json'),
                         ROOT/'config/plate_grid_points_1inch_candidate.json')
        self.assertEqual(repo_artifact_path(r'Z:\old\data\calibration\missing-session\manifest.json'),
                         ROOT/'data/calibration/missing-session/manifest.json')


if __name__=='__main__':
    unittest.main()
