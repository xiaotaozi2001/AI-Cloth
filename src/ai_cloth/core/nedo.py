"""Load the pinned NeDO optimizer on CPU without loading GPU-only modules."""

import sys, types, os
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
UP = Path(os.environ.get("AI_CLOTH_NEDO", ROOT / "third_party/nedo")).resolve()
CKPT = UP / "checkpoints/2026-12-05.pt"


def optimizer():
    # Isolate upstream network.py and state.py from CUDA-only package initializers.
    for key, folder in [("_cpu_nedo", "nedo"), ("_cpu_nedo.nn", "nedo/nn")]:
        mod = types.ModuleType(key)
        mod.__path__ = [str(UP / folder)]
        sys.modules[key] = mod
    from _cpu_nedo.nn.network import LearnedOptimizer, MeshGraph

    weights = torch.load(CKPT, map_location="cpu", weights_only=True)
    net = LearnedOptimizer(**weights["config"]["network"])
    net.load_state_dict(weights["network"], strict=True)
    return net.eval(), MeshGraph
