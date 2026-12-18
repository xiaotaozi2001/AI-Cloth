import os, subprocess, tempfile, time
from zipfile import BadZipFile
import hou
import numpy as np
from pathlib import Path


def run_worker(settings, py, worker, progress, data):
    with tempfile.TemporaryDirectory(prefix="cloth_") as tmp:
        inp = Path(tmp) / "input.npz"
        out = Path(tmp) / "out.npz"
        log = Path(tmp) / "solve.log"
        np.savez(
            inp,
            **data,
            limit=settings["limit"] * 0.001,
            rings=settings["rings"],
            iters=settings["iterations"],
            margin=settings["gap"] * 0.001,
            pad=settings["padding"],
            bend=settings["bend"],
        )
        env = os.environ.copy()
        for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV"):
            env.pop(k, None)
        with log.open("wb") as fp:
            try:
                proc = subprocess.Popen(
                    [str(py), "-E", "-u", str(worker), str(inp), str(out)],
                    env=env,
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    cwd=str(worker.parent),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as exc:
                raise hou.NodeError(
                    f"Cannot start External Python ({py}): {exc}"
                ) from exc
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
            detail = log.read_text(errors="replace")[-1800:]
            raise hou.NodeError(
                f"Repair worker exited with code {proc.returncode}. {detail}"
            )
        if not out.is_file():
            raise hou.NodeError(
                "Repair worker produced no output. Check Worker Script."
            )
        try:
            with np.load(out, allow_pickle=False) as result:
                return {k: result[k] for k in result.files}
        except (BadZipFile, OSError, EOFError, ValueError, TypeError) as exc:
            raise hou.NodeError(
                "Unreadable repair result. Check Worker Script and rebake."
            ) from exc
