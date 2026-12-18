"""Synthetic collider regression. Run with the external worker environment."""

import sys
from pathlib import Path
import importlib.util
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.core.mesh import oriented_collider, validate_mesh

F = np.array([[0, 1, 2]], dtype=np.int64)
V = 0.01 * np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype="f",
)
T = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ],
    dtype=np.int64,
)
X = np.array(
    [[0.012, 0.0076, 0], [0.0076, 0.012, 0], [0.012, 0.0076, 0.004]], dtype="f"
)


class ValidationTests(unittest.TestCase):
    def test_fractional_face_indices(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            validate_mesh(X[None], F + 0.8, "cloth")

    def test_flat_closed_shell(self):
        flat = V.copy()
        flat[:, 2] = 0
        with self.assertRaisesRegex(ValueError, "zero volume"):
            oriented_collider(flat[None], T)

    def test_collider_winding(self):
        np.testing.assert_array_equal(oriented_collider(V[None], T[:, [0, 2, 1]]), T)
        with self.assertRaisesRegex(ValueError, "closed"):
            oriented_collider(V[None], T[:-1])

    def test_later_degenerate(self):
        with self.assertRaisesRegex(ValueError, "at frame 1.25"):
            validate_mesh(np.stack([X, X * 0]), F, "cloth", [1.0, 1.25])


@unittest.skipUnless(importlib.util.find_spec("igl"), "requires worker libigl")
class ContactTests(unittest.TestCase):
    def test_reuse_contact_only_when_pose_is_unchanged(self):
        from ai_cloth.collision.mesh import contact
        from ai_cloth.repair.residual import refine

        estimate = X + np.array([0.01, 0, 0], dtype="f")
        gap, _, normals = contact(np.vstack([X, estimate]), V, T)
        for cap in [0, 0.00001]:
            args = X, estimate, np.ones(len(X)), V, F, T, 0.007, cap
            reference = refine(*args)
            batched = refine(*args, initial_contact=(gap[3:], normals[3:]))
            for actual, expected in zip(batched, reference):
                np.testing.assert_array_equal(actual, expected)

    def test_independent_shells(self):
        from ai_cloth.repair.sampled import solve_samples
        from ai_cloth.collision.mesh import contact

        both = np.vstack([V, 0.6 * V + [0.1, 0, 0]])
        faces = np.vstack([T, T[:, ::-1] + len(V)])
        q = np.array([[0.011, 0, 0], [0.009, 0, 0], [0.107, 0, 0], [0.105, 0, 0]])
        gaps = contact(q, both, oriented_collider(both[None], faces))[0]
        np.testing.assert_allclose(gaps, [0.001, -0.001, 0.001, -0.001], atol=1e-8)
        clean = X + np.array([0.12, 0, 0], "f")
        r = solve_samples(
            clean[None], both[None], F, faces, [1001], np.ones(3, "f"), clean
        )
        np.testing.assert_array_equal(r["repaired"][0], clean)
        self.assertFalse(r["mask"].any())

    def test_invalid_gap_even_with_all_points_locked(self):
        from ai_cloth.repair.sampled import solve_samples

        for gap in (float("nan"), -1.0, 0.0):
            with self.assertRaisesRegex(ValueError, "contact gap"):
                solve_samples(X[None], V[None], F, T, [1], np.zeros(3), X, margin=gap)

    def test_report_uses_shot_frames(self):
        import json
        from unittest.mock import patch
        from ai_cloth.repair.sampled import solve_samples

        def unchanged(net, graph, points, *args):
            return points.copy(), {}

        with (
            patch("ai_cloth.repair.solver.optimizer", return_value=(None, None)),
            patch("ai_cloth.repair.solver.patch", unchanged),
        ):
            r = solve_samples(X[None], V[None], F, T, [1001], np.ones(3), X)
        self.assertEqual(json.loads(r["log"])["windows"], [dict(first=1001, last=1001)])

    def run_case(self, weights, limit=0.0):
        from ai_cloth.repair.sampled import solve_samples

        return solve_samples(
            P=np.stack([X] * 3),
            body=np.stack([V - 0.1, V, V - 0.1]),
            faces=F,
            body_faces=T,
            times=[1, 1.5, 2],
            rest=X,
            allow=np.array(weights, "f"),
            limit=limit,
        )

    def test_only_the_interior_intersects(self):
        r = self.run_case([1, 1, 1])
        self.assertGreater(r["before"][1].min(), 0)
        self.assertGreater(r["pairs"][1, 0], 0)
        self.assertEqual(r["pairs"][:, 1].sum(), 0)
        for i in [0, 2]:
            np.testing.assert_array_equal(r["repaired"][i], X)

    def test_all_locked(self):
        r = self.run_case([0, 0, 0])
        np.testing.assert_array_equal(r["repaired"][1], X)
        self.assertGreater(r["pairs"][1, 1], 0)

    def test_partial_lock_and_limit(self):
        r = self.run_case([1, 1, 0], 0.00001)
        self.assertGreater(r["pairs"][1, 1], 0)
        self.assertLessEqual(
            np.linalg.norm(r["repaired"][1] - X, axis=1).max(), 0.00001
        )
        np.testing.assert_array_equal(r["repaired"][1, 2], X[2])
