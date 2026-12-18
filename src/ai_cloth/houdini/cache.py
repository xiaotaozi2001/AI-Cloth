"""Versioned embedded clip. Never replace the last successful clip during sampling."""

import hashlib
import json
import os
from pathlib import Path
import hou
import numpy as np

CLIP_VERSION = 3


def settings_for(node):
    keys = (
        "first",
        "last",
        "steps",
        "extra",
        "native",
        "gap",
        "limit",
        "rings",
        "padding",
        "iterations",
        "bend",
        "weight",
    )
    values = {k: node.evalParm(k) for k in keys}
    values["fps"] = hou.fps()
    values["weight"] = values["weight"].strip()
    return values


def dependencies(node):
    worker = Path(node.evalParm("worker"))
    root = worker.parent.parent
    upstream = Path(os.environ.get("AI_CLOTH_NEDO", root / "third_party/nedo"))
    model = upstream / "checkpoints/2026-12-05.pt"
    src = root / "src/ai_cloth"
    paths = [worker, upstream / "nedo/nn/network.py", upstream / "nedo/state.py"]
    for package in ("repair", "core", "collision"):
        paths += sorted((src / package).glob("*.py"))

    def digest(files):
        h = hashlib.sha256()
        for path in files:
            if not path.is_file():
                return None
            h.update(path.name.encode())
            h.update(hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()

    return {
        "worker": digest(paths),
        "weights": hashlib.sha256(model.read_bytes()).hexdigest()
        if model.is_file()
        else None,
    }


def manifest(data, top, native):
    return dict(
        topology=[fingerprint(ids) for ids in top],
        reference=fingerprint(data["rest"], data["allow"]),
        cloth=[fingerprint(x) for x in native],
        body=[fingerprint(x) for x in data["body"]],
    )


def pack(node, data, top, native, result, settings, identity):
    times = data["times"]
    P = data["P"]
    try:
        validate_result(data, result, settings["limit"])
    except ValueError as exc:
        raise hou.NodeError(f"Invalid repair result: {exc}") from exc
    bank = hou.Geometry()
    bank.createPoints(P[0].tolist())
    unresolved = (
        (result["pairs"][:, 1] > 0)
        | (result["after"].min(axis=1) < 0)
        | (result["new_self"] > 0)
    )
    header = dict(
        version=CLIP_VERSION,
        settings=settings,
        identity=identity,
        samples=times.tolist(),
        sources=manifest(data, top, native),
        unresolved=times[unresolved].tolist(),
        pairs=result["pairs"].tolist(),
        new_self=result["new_self"].tolist(),
    )
    speed = velocities(result["repaired"], times, settings["fps"])
    if not np.isfinite(speed).all():
        raise hou.NodeError("Invalid repair velocity")
    header["output"] = []
    for i in range(len(times)):
        meta = np.column_stack(
            (result["mask"][i], result["before"][i], result["after"][i])
        )
        arrays = [
            np.ascontiguousarray(x, "f")
            for x in (result["repaired"][i], speed[i], meta)
        ]
        header["output"].append(fingerprint(*arrays))
        for name, x in zip(("fix", "speed", "meta"), arrays):
            tag = f"{name}{i}"
            bank.addAttrib(hou.attribType.Point, tag, (0.0, 0.0, 0.0))
            bank.setPointFloatAttribValuesFromString(tag, x)
    text = json.dumps(header, allow_nan=False)
    report = str(result["log"])
    for key, val in [
        ("manifest", text),
        ("report", report),
        ("checksum", clip_digest(text, report)),
        ("clip_start", int(times[0])),
        ("count", len(P)),
        ("fps", float(hou.fps())),
    ]:
        bank.addAttrib(hou.attribType.Global, key, val)
        bank.setGlobalAttribValue(key, val)
    # Detect storage changes before replacing the last known-good node clip.
    for i in range(len(times)):
        checked_output(bank, header, i)
    node.parm("clip").set(bank)
    return header


def stale(reason):
    raise hou.NodeError(f"Repair cache outdated ({reason}). Bake Repair again.")


def read_header(node, bank, strict=False):
    if bank is None or not bank.findGlobalAttrib("manifest"):
        message = "No compatible clip. Set range and press Bake Repair."
        if strict or (bank is not None and bank.findGlobalAttrib("count")):
            raise hou.NodeError(message)
        raise hou.NodeWarning(message)
    if not bank.findGlobalAttrib("checksum") or not bank.findGlobalAttrib("report"):
        stale("missing integrity data")
    text = bank.attribValue("manifest")
    if clip_digest(text, bank.attribValue("report")) != bank.attribValue("checksum"):
        stale("damaged manifest or report")
    header = json.loads(text)
    if header["version"] != CLIP_VERSION:
        stale("format")
    for key, value in settings_for(node).items():
        if header["settings"].get(key) != value:
            stale(key)
    available = dependencies(node)
    for k, value in available.items():
        if value is not None and header["identity"][k] != value:
            stale(k)
        if value is None and strict:
            raise hou.NodeError(f"Cannot verify {k} for export")
    header["offline"] = not all(available.values())
    return header


def checked_output(bank, header, i):
    try:
        arrays = tuple(buf(bank, f"{name}{i}") for name in ("fix", "speed", "meta"))
    except (hou.Error, ValueError):
        stale(f"missing sample at {header['samples'][i]}")
    if fingerprint(*arrays) != header["output"][i]:
        stale(f"damaged sample at {header['samples'][i]}")
    return arrays


def check_current(node, header, i, cloth, body, indices):
    expected = header["sources"]
    settings = header["settings"]
    t = header["samples"][i]
    for port, g in enumerate(indices):
        if fingerprint(topology(g, t, port + 1)) != expected["topology"][port]:
            stale(f"input {port + 1} topology")
    if fingerprint(buf(body)) != expected["body"][i]:
        stale(f"collider at {t}")
    if fingerprint(buf(cloth)) != expected["cloth"][i]:
        stale(f"cloth at {t}")
    first = settings["first"]
    ref = node.inputGeometryAtFrame(first, 0)
    if fingerprint(*reference_data(ref, settings["weight"])) != expected["reference"]:
        stale("first frame rest or mask")
    if settings["native"] or t == np.floor(t):
        return buf(cloth)
    endpoints = []
    for f in (int(np.floor(t)), int(np.ceil(t))):
        x = buf(node.inputGeometryAtFrame(f, 0))
        if fingerprint(x) != expected["cloth"][sample_index(header["samples"], f)]:
            stale(f"cloth at {f}")
        endpoints.append(x)
    return interpolate_positions(*endpoints, t - np.floor(t))
