"""Run the upstream CLI in an isolated process and validate its output contract."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def validate_run(directory, reference):
    import numpy as np

    metadata = json.loads((directory / "result.json").read_text(encoding="utf8"))
    rows = [
        json.loads(line)
        for line in (directory / "metrics.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    steps, stride, points = (1800, 10, 13005) if reference else (4, 1, 225)
    if (
        metadata["status"] != "complete"
        or metadata["steps"] != steps
        or not rows
        or rows[-1]["step"] != steps
    ):
        raise ValueError("Upstream rollout was incomplete")
    energy = np.array([r["energy"]["body_contact"] for r in rows])
    if not np.isfinite(energy).all() or not np.any(energy > 0):
        raise ValueError("No verified body contact energy")
    for row in rows:
        if any(v for k, v in row.items() if k.endswith("_dropped_last_query")):
            raise ValueError(f"Collision candidates dropped at step {row['step']}")
    samples = np.arange(0, steps + 1, stride)
    with np.load(directory / "rollout.npz", allow_pickle=False) as data:
        if (
            data["positions"].shape != (len(samples), points, 3)
            or not np.array_equal(data["saved_steps"], samples)
            or not np.allclose(data["times"], samples / 300, rtol=0, atol=1.0e-8)
            or not np.isfinite(data["positions"]).all()
            or not np.isfinite(data["body_positions"]).all()
        ):
            raise ValueError("Unexpected rollout dimensions, time samples or positions")
    return dict(steps=steps, samples=len(samples), points=points, contact_verified=True)


def run(root, reference_output=None):
    import yaml

    with tempfile.TemporaryDirectory(prefix="cloth_probe_") as temp:
        config = root / "examples/configs/sphere.yaml"
        if reference_output is None:
            # Start the sheet inside the contact radius, just above the sphere.
            plan = yaml.safe_load(config.read_text(encoding="utf8"))
            plan.update(
                base_config=str(root / "config.yaml"),
                steps=4,
                check_stride=1,
                save_stride=1,
            )
            plan["scene"].update(resolution=15, layers=1, side=0.2, height=0.001)
            config = Path(temp) / "contact.yaml"
            config.write_text(yaml.safe_dump(plan), encoding="utf8")
            destination = Path(temp) / "probe"
        else:
            destination = reference_output.resolve()
            if destination.exists():
                raise FileExistsError("Choose a new reference output directory")
        args = [
            sys.executable,
            str(root / "infer.py"),
            "--config",
            str(config),
            "--weights",
            str(root / "checkpoints/2026-12-05.pt"),
            "--output",
            str(destination),
        ]
        process = subprocess.run(
            args,
            cwd=root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1800,
        )
        if process.returncode:
            tail = (process.stderr or process.stdout)[-1400:]
            raise RuntimeError(f"NeDO exited with {process.returncode}: {tail}")
        return validate_run(destination, reference_output is not None)
