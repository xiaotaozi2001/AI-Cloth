import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.repair.regions import grow, windows
from ai_cloth.core.mesh import mesh_edges


class RegionTests(unittest.TestCase):
    def test_clip_and_merge(self):
        active = np.array([True, False, False, True, False])
        np.testing.assert_array_equal(windows(active, 1), [[0, 5]])
        np.testing.assert_array_equal(windows(active, 0), [[0, 1], [3, 4]])

    def test_no_contacts(self):
        self.assertEqual(windows(np.zeros(4, bool), 2).shape, (0, 2))

    def test_growth_stays_on_connected_faces(self):
        edges = mesh_edges(np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]]))
        self.assertEqual(len(edges), 8)
        mask = grow(np.arange(7) == 0, edges, 1)
        np.testing.assert_allclose(mask, [1, 0.5, 0.5, 0, 0, 0, 0])
