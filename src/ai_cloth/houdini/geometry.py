import hou
import numpy as np


def buf(g, name="P"):
    return np.frombuffer(g.pointFloatAttribValuesAsString(name), dtype="f").reshape(
        -1, 3
    )


def faces(g):
    out = []
    for prim in g.prims():
        if prim.type() != hou.primType.Polygon or not prim.isClosed():
            raise hou.NodeError("Use unpacked triangular / convex quad polygons.")
        v = [p.number() for p in prim.points()]
        if len(v) not in (3, 4):
            raise hou.NodeError("Triangulate n-gons before baking.")
        out.append([v[0], v[2], v[1]])
        if len(v) == 4:
            out.append([v[0], v[3], v[2]])
    if not out:
        raise hou.NodeError("Empty geometry")
    return np.asarray(out, "i")


def sample(node, start, end, progress):
    clips = [[], []]
    tri = [None, None]
    ids = [None, None]
    for f in range(start, end + 1):
        for j in range(2):
            g = node.inputGeometryAtFrame(f, j)
            x = buf(g).copy()
            if f == start and j == 0:
                name = node.evalParm("weight").strip()
                if name and (
                    not g.findPointAttrib(name) or g.findPointAttrib(name).size() != 1
                ):
                    raise hou.NodeError("Expected scalar point mask: " + name)
                allow = (
                    np.frombuffer(g.pointFloatAttribValuesAsString(name), "f").copy()
                    if name
                    else np.ones(len(x), "f")
                )
                if not np.isfinite(allow).all():
                    raise hou.NodeError("Invalid point mask")
                rest = (
                    buf(g, "rest").copy()
                    if g.findPointAttrib("rest")
                    and g.findPointAttrib("rest").size() == 3
                    else x.copy()
                )
            if ids[j] != g.topologyDataId() or ids[j] is None:
                current = faces(g)
                if tri[j] is not None and not np.array_equal(current, tri[j]):
                    raise hou.NodeError("Changing topology at frame %d" % f)
                ids[j] = g.topologyDataId()
                tri[j] = current
            clips[j].append(x)
        progress.updateProgress(0.4 * (f - start + 1) / (end - start + 1))

    return (*map(np.stack, clips), tri, rest, allow)
