"""Entry points bundled into the HDA's PythonModule by the builder."""

from pathlib import Path
import time
import hou


def bake(node):
    started = time.perf_counter()
    settings = settings_for(node)
    try:
        times = sample_times(
            settings["first"], settings["last"], settings["steps"], settings["extra"]
        )
    except ValueError as exc:
        raise hou.NodeError(str(exc)) from exc
    if len(node.inputs()) < 2 or None in node.inputs()[:2]:
        raise hou.NodeError("Connect cloth then collider.")
    py = Path(node.evalParm("interpreter")).resolve()
    worker = Path(node.evalParm("worker")).resolve()
    if not py.is_file() or not worker.is_file():
        raise hou.NodeError("Check external Python and solve.py paths")
    identity = dependencies(node)
    if not all(identity.values()):
        raise hou.NodeError("Missing NeDO code or weights. Check AI_CLOTH_NEDO.")
    with hou.InterruptableOperation(
        "Sampling inputs and solving cloth", open_interrupt_dialog=True
    ) as progress:
        data, top, native = sample(node, times, settings, progress)
        sampled = time.perf_counter()
        result = run_worker(settings, py, worker, progress, data)
        if settings_for(node) != settings or dependencies(node) != identity:
            stale("settings or backend changed during bake")
        progress.updateProgress(0.99)
        header = pack(node, data, top, native, result, settings, identity)
        print(
            f"Repair: {len(times)} samples, {len(header['unresolved'])} unresolved; sampling {sampled - started:.2f}s, total {time.perf_counter() - started:.2f}s"
        )


def check_all(node, header, progress):
    times = np.asarray(header["samples"])
    bank = node.parm("clip").evalAsGeometry()
    for i in range(len(times)):
        checked_output(bank, header, i)
    data, top, native = sample(node, times, header["settings"], progress)
    actual = manifest(data, top, native)
    for key, old in header["sources"].items():
        if actual[key] != old:
            if key in ("cloth", "body"):
                bad = next(i for i, x in enumerate(actual[key]) if x != old[i])
                stale(f"{key} at {times[bad]}")
            stale(key)
    if header["unresolved"]:
        raise hou.NodeError(
            f"Unresolved contacts at {header['unresolved'][:10]}. Review before export."
        )


def verify(node):
    header = read_header(node, node.parm("clip").evalAsGeometry(), True)
    with hou.InterruptableOperation(
        "Checking all repair samples", open_interrupt_dialog=True
    ) as progress:
        check_all(node, header, progress)
    message = f"Verified {len(header['samples'])} sampled times."
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(message)
    print(message)
