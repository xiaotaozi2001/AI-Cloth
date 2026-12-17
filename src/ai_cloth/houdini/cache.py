import hou
import hashlib
import numpy as np


def fingerprint(p, v):
    h = hashlib.blake2s(digest_size=12)
    for a in (p, v):
        h.update(np.ascontiguousarray(a, dtype="f"))
    return h.hexdigest()


def pack(node, P, V, result, start):
    bank = hou.Geometry()
    bank.createPoints(P[0].tolist())
    for key, val in [
        ("clip_start", int(start)),
        ("count", len(P)),
        ("fps", float(hou.fps())),
        ("report", str(result["log"])),
    ]:
        bank.addAttrib(hou.attribType.Global, key, val)
        bank.setGlobalAttribValue(key, val)

    def store(tag, x):
        bank.addAttrib(hou.attribType.Point, tag, (0.0, 0.0, 0.0))
        bank.setPointFloatAttribValuesFromString(tag, np.ascontiguousarray(x, "f"))

    for i in range(len(P)):
        tag = "s%d" % i
        sign = fingerprint(P[i], V[i])
        bank.addAttrib(hou.attribType.Global, tag, "")
        bank.setGlobalAttribValue(tag, sign)
        for j in range(2):
            name = "hits%d_%d" % (j, i)
            bank.addAttrib(hou.attribType.Global, name, 0)
            bank.setGlobalAttribValue(name, int(result["pairs"][i, j]))
        store("fix%d" % i, result["repaired"][i])
        store(
            "meta%d" % i,
            np.column_stack(
                (result["mask"][i], result["before"][i], result["after"][i])
            ),
        )
        lo = max(i - 1, 0)
        hi = min(i + 1, len(P) - 1)
        store(
            "speed%d" % i,
            (result["repaired"][hi] - result["repaired"][lo])
            * (hou.fps() / max(1, hi - lo)),
        )
    node.parm("clip").set(bank)
