import hou, numpy as np

n = hou.pwd()
asset = n.parent()
geo = n.geometry()
bank = asset.parm("clip").evalAsGeometry()
if bank is None or not bank.findGlobalAttrib("count"):
    raise hou.NodeWarning("Pass-through. Set range and press Bake Repair.")
m = asset.hdaModule()
f = int(round(hou.frame())) - bank.attribValue("clip_start")
if 0 <= f < bank.attribValue("count"):
    raw = m.buf(geo)
    body = m.buf(n.inputs()[1].geometry())
    if (
        bank.attribValue("s%d" % f) != m.fingerprint(raw, body)
        or abs(hou.fps() - bank.attribValue("fps")) > 1e-5
    ):
        raise hou.NodeError("Cache differs from inputs or fps. Bake Repair again.")
    fixed = m.buf(bank, "fix%d" % f)
    mask, pre, post = m.buf(bank, "meta%d" % f).T
    shift = np.linalg.norm(fixed - raw, axis=1)
    for name, arr in [
        ("P", fixed),
        ("v", m.buf(bank, "speed%d" % f)),
        ("repair_mask", mask),
        ("repair_mm", shift * 1000),
        ("gap_before_mm", pre * 1000),
        ("gap_after_mm", post * 1000),
    ]:
        if not geo.findPointAttrib(name):
            geo.addAttrib(
                hou.attribType.Point, name, (0.0, 0.0, 0.0) if arr.ndim == 2 else 0.0
            )
        geo.setPointFloatAttribValuesFromString(
            name, np.ascontiguousarray(arr, dtype="f")
        )
    if geo.findPointAttrib("N"):
        geo.findPointAttrib("N").destroy()
    if geo.findVertexAttrib("N"):
        geo.findVertexAttrib("N").destroy()
    for key, val in [
        ("hits_before", bank.attribValue("hits0_%d" % f)),
        ("hits_after", bank.attribValue("hits1_%d" % f)),
        ("active_points", int((mask > 0).sum())),
    ]:
        if not geo.findGlobalAttrib(key):
            geo.addAttrib(hou.attribType.Global, key, 0)
        geo.setGlobalAttribValue(key, val)
    if geo.attribValue("hits_after") or post.min() < 0:
        raise hou.NodeWarning(
            "Some intersections remain. Inspect hits_after and gap_after_mm."
        )
