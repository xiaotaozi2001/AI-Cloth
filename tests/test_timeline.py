import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.houdini.timeline import (
    sample_times,
    sample_index,
    velocities,
    interpolate_positions,
)


class TimelineTests(unittest.TestCase):
    def test_quarters_and_custom_offsets(self):
        times = sample_times(1, 64, 4)
        self.assertEqual(len(times), 253)
        self.assertEqual(sample_index(times, 25.5), 98)
        self.assertIsNone(sample_index(times, 25.51))
        times = sample_times(-2, -1, 2, ".125,0.5")
        np.testing.assert_array_equal(times, [-2, -1.875, -1.5, -1])
        for t in [1, -0.3, "nan", "inf", ".5000001"]:
            with self.assertRaises(ValueError):
                sample_times(0, 1, 2, str(t))

    def test_velocity_on_nonuniform_grid(self):
        times = sample_times(5, 7, 4, "0.01")
        x = times[:, None, None] * 2.0
        np.testing.assert_allclose(velocities(x, times, 24), 48.0)
        np.testing.assert_array_equal(velocities(x[:1], times[:1], 24), 0.0)

    def test_linear_cloth(self):
        x = np.zeros((3, 3), "f")
        np.testing.assert_array_equal(interpolate_positions(x, x + 2, 0.125), 0.25)
