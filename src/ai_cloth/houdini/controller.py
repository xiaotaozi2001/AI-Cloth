"""HDA entry point. Sibling functions are bundled by scripts/build_hda.py."""

import hou
from pathlib import Path


def bake(node):
    start = node.evalParm("first")
    end = node.evalParm("last")
    if end < start:
        raise hou.NodeError("Invalid frame range")
    if len(node.inputs()) < 2:
        raise hou.NodeError("Connect cloth then collider.")
    py = Path(node.evalParm("interpreter"))
    worker = Path(node.evalParm("worker"))
    if not py.is_file() or not worker.is_file():
        raise hou.NodeError("Check external Python and solve.py paths")

    with hou.InterruptableOperation(
        "Sampling inputs and solving cloth", open_interrupt_dialog=True
    ) as progress:
        inputs = sample(node, start, end, progress)
        result = run_worker(node, py, worker, progress, *inputs)
        pack(node, inputs[0], inputs[1], result, start)
        progress.updateProgress(1.0)
