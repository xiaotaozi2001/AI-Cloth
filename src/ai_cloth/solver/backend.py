"""Report the capabilities of this interpreter without importing Houdini or Repair."""

import hashlib
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

WEIGHT_HASH = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"


def checkout():
    default = Path(__file__).resolve().parents[3] / "third_party/nedo"
    return Path(os.environ.get("AI_CLOTH_NEDO", default)).resolve()


def describe(root):
    report = {
        "python": sys.executable,
        "version": platform.python_version(),
        "system": platform.system(),
        "upstream": str(root),
        "issues": [],
        "contact_verified": False,
    }
    try:
        devices = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
        report["nvidia_smi"] = devices.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        report["nvidia_smi"] = None
    for name in [
        "infer.py",
        "config.yaml",
        "examples/configs/sphere.yaml",
        "nedo/solver/solver.py",
    ]:
        if not (root / name).is_file():
            report["issues"].append("Missing from NeDO checkout: " + name)
    weights = root / "checkpoints/2026-12-05.pt"
    if weights.is_file():
        report["weights_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
        if report["weights_sha256"] != WEIGHT_HASH:
            report["issues"].append("Unexpected checkpoint checksum for 2026-12-05.pt")
    else:
        report["issues"].append("Missing checkpoint: 2026-12-05.pt")
    for module in ("warp", "triton", "numpy", "yaml", "scipy", "trimesh"):
        if importlib.util.find_spec(module) is None:
            report["issues"].append("Missing Python module: " + module)
    try:
        import torch

        report.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda)
        if not torch.cuda.is_available():
            report["issues"].append("CUDA unavailable to PyTorch in this interpreter")
        else:
            report["device"] = torch.cuda.get_device_name()
            report["capability"] = list(torch.cuda.get_device_capability())
            report["free_vram_mib"] = torch.cuda.mem_get_info()[0] // (1024**2)
    except Exception as error:
        report["issues"].append(f"PyTorch initialization failed: {error}")
    return report
