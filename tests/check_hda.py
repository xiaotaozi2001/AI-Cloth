"""Run with hython after building. Uses only generated geometry and in-memory caches."""

from pathlib import Path
import hou
import numpy as np

assert not hou.isUIAvailable()
root = Path(__file__).resolve().parents[1]
hou.hda.installFile((root / "build/AI_Cloth_Repair.hda").as_posix())
obj = hou.node("/obj").createNode("geo")
node = obj.createNode("aic::garment_repair::1.0")
cloth = obj.createNode("grid")
body = obj.createNode("box")
node.setInput(0, cloth)
node.setInput(1, body)
hou.setFrame(1)
m = node.hdaModule()
P = m.buf(cloth.geometry()).copy()[None]
V = m.buf(body.geometry()).copy()[None]
result = dict(
    repaired=P + 0.125,
    mask=np.ones(P.shape[:2]),
    before=np.zeros(P.shape[:2]),
    after=np.ones(P.shape[:2]),
    pairs=np.zeros((1, 2)),
    log="[]",
)
m.pack(node, P, V, result, 1)
g = node.geometry()
assert not node.errors(), node.errors()
np.testing.assert_array_equal(m.buf(g), result["repaired"][0])
np.testing.assert_array_equal(m.buf(node.geometryAtFrame(2)), P[0])
assert node.parm("bake") and callable(m.bake)
print("HDA load, embedded cache playback and pass-through passed")
