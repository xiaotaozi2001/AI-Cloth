"""Contract tests only. These fixtures do not exercise the GPU solver."""

from pathlib import Path
import json, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.solver.reference import validate_run


class BackendContract(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "result.json").write_text(
            json.dumps({"steps": 4, "status": "complete"})
        )
        self.metrics = self.root / "metrics.jsonl"
        self.metrics.write_text(
            json.dumps({"step": 4, "energy": {"body_contact": 0.1}})
        )
        self.arrays = dict(
            positions=np.zeros((5, 225, 3)),
            body_positions=np.zeros((5, 4, 3)),
            saved_steps=np.arange(5),
            times=np.arange(5) / 300,
        )
        np.savez(self.root / "rollout.npz", **self.arrays)

    def test_expected_shape(self):
        self.assertEqual(validate_run(self.root, False)["samples"], 5)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_run(self.root, True)

    def test_must_show_contact(self):
        self.metrics.write_text(
            json.dumps({"step": 4, "energy": {"body_contact": 0.0}})
        )
        with self.assertRaisesRegex(ValueError, "contact"):
            validate_run(self.root, False)

    def test_bad_frames(self):
        self.arrays["positions"][-1, 0, :] = np.nan
        np.savez(self.root / "rollout.npz", **self.arrays)
        with self.assertRaisesRegex(ValueError, "positions"):
            validate_run(self.root, False)
