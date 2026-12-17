import os, subprocess, tempfile, time
import hou
import numpy as np
from pathlib import Path


def run_worker(node, py, worker, progress, P, V, tri, rest, allow):
    with tempfile.TemporaryDirectory(prefix="cloth_") as tmp:
        inp = Path(tmp) / "input.npz"
        out = Path(tmp) / "out.npz"
        log = Path(tmp) / "solve.log"
        np.savez(
            inp,
            P=P,
            body=V,
            faces=tri[0],
            body_faces=tri[1],
            rest=rest,
            allow=allow,
            rings=node.evalParm("rings"),
            iters=node.evalParm("iterations"),
            margin=node.evalParm("gap") * 0.001,
            pad=node.evalParm("padding"),
            bend=node.evalParm("bend"),
        )
        env = os.environ.copy()
        for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV"):
            env.pop(k, None)
        with log.open("wb") as fp:
            proc = subprocess.Popen(
                [str(py), "-E", "-u", str(worker), str(inp), str(out)],
                env=env,
                stdout=fp,
                stderr=subprocess.STDOUT,
                cwd=str(worker.parent),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                begin = time.monotonic()
                while proc.poll() is None:
                    time.sleep(0.15)
                    progress.updateProgress(
                        0.4 + 0.55 * (1.0 - np.exp(-(time.monotonic() - begin) / 20))
                    )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        if proc.returncode:
            raise hou.NodeError(log.read_text(errors="replace")[-1800:])
        with np.load(out) as result:
            return {k: result[k] for k in result.files}
