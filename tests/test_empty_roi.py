"""Regression tests for K-Lane's point-cloud dataset path."""
import pickle
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from torch.utils.data import DataLoader
from baseline.datasets.klane import KLane


class TestEmptyCrop(unittest.TestCase):
    def project(self, mode, points):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            cloud = path / 'cloud.pcd'
            label = path / 'label.pickle'
            header = [
                '# .PCD v0.7', 'VERSION 0.7', 'FIELDS x y z intensity reflectivity',
                'SIZE 4 4 4 4 4', 'TYPE F F F F F', 'COUNT 1 1 1 1 1',
                f'WIDTH {len(points)}', 'HEIGHT 1', 'VIEWPOINT 0 0 0 1 0 0 0',
                f'POINTS {len(points)}', 'DATA ascii',
            ]
            cloud.write_text('\n'.join(header + points) + '\n')
            label.write_bytes(pickle.dumps(np.zeros((144, 144), dtype=np.uint8)))
            dataset = KLane.__new__(KLane)
            dataset.mode_item = 'pc'
            dataset.data_infos = [dict(pc=str(cloud), bev_tensor_label=str(label))]
            dataset.cfg = SimpleNamespace(
                list_filter_roi=[0, 1, 0, 1] + ([0, 1] if mode == 'xyz' else []),
                filter_mode=mode, list_roi_xy=[0, 1, 0, 1],
                list_grid_xy=[.25, .25], list_img_size_xy=[4, 4],
            )
            batch = next(iter(DataLoader(dataset, batch_size=1)))
            proj = batch['proj'].numpy()
            self.assertEqual(proj.shape, (1, 3, 4, 4))
            self.assertEqual(proj.dtype, np.float32)
            return proj[0]

    def test_empty_xy(self):
        np.testing.assert_array_equal(self.project('xy', ['1 .2 .4 64 45']), 0)

    def test_empty_xyz(self):
        np.testing.assert_array_equal(self.project('xyz', ['.2 .3 2 64 45']), 0)

    def test_retained_point_and_boundary(self):
        expected = np.zeros((3, 4, 4))
        expected[:, 2, 1] = [.6, .5, .5]
        for mode in ('xy', 'xyz'):
            points = ['.5 .25 .1 64 16384', '1 .75 .2 75 24']
            np.testing.assert_allclose(self.project(mode, points), expected)
