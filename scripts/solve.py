"""External worker entry point. Only consume trusted local repair requests."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.repair.solver import solve
from ai_cloth.repair.sampled import solve_samples

if __name__ == "__main__":
    inp, out = sys.argv[1:3]
    with np.load(inp) as params:
        args = {
            k: params[k].item() if params[k].ndim == 0 else params[k]
            for k in params.files
        }
    result = (solve_samples if "times" in args else solve)(**args)
    np.savez_compressed(out, **result)
