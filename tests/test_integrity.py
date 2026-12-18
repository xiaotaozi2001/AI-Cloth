"""Cache safety checks with synthetic worker output. No Houdini installation needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.houdini.integrity import fingerprint, validate_result


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        p = np.zeros((2, 3, 3), dtype="f")
        self.data = dict(P=p, allow=np.array([0, 0.5, 1], "f"), times=[10, 10.5])
        self.result = dict(
            repaired=p.copy(),
            mask=np.array([[0, 0.25, 1]] * 2, dtype="f"),
            before=np.zeros((2, 3), "f"),
            after=np.zeros((2, 3), "f"),
            pairs=np.zeros((2, 2), "i"),
            new_self=np.zeros(2, "i"),
            log="{}",
        )

    def test_signed_zero_does_not_hide_small_differences(self):
        x = np.array([[-0.0, 1.0]], dtype="f")
        y = np.abs(x)
        self.assertEqual(fingerprint(x), fingerprint(y))
        self.assertTrue(np.signbit(x[0, 0]))
        y[0, 0] = np.finfo("f").tiny
        self.assertNotEqual(fingerprint(x), fingerprint(y))
        self.assertNotEqual(fingerprint(x), fingerprint(x.reshape(2)))

    def test_permissions(self):
        for index, bad in [(0, 1), (1, 0.51), (2, -0.1)]:
            mask = self.result["mask"].copy()
            mask[1, index] = bad
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, "Mask.*10.5"),
            ):
                validate_result(self.data, dict(self.result, mask=mask), 0)

    def test_locked_point_and_motion_limit(self):
        x = self.result["repaired"]
        x[1, 0, 0] = 1e-7
        with self.assertRaisesRegex(ValueError, "Protected.*10.5"):
            validate_result(self.data, self.result, 0)
        x[1, 0, 0] = 0
        x[1, 1, :2] = 0.0008
        with self.assertRaisesRegex(ValueError, "Displacement.*10.5"):
            validate_result(self.data, self.result, 1.0)
        validate_result(self.data, self.result, 1.2)

    def test_invalid_worker_fields(self):
        for key in ("before", "after", "mask", "repaired", "pairs", "new_self"):
            arr = self.result[key].copy()
            arr.flat[0] = -1 if arr.dtype.kind == "i" else np.nan
            for bad in (arr, arr[:1], None):
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                    validate_result(self.data, {**self.result, key: bad}, 0)
