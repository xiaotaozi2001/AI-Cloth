import numpy as np
import igl
from igl.copyleft.cgal import intersect_other


def contact(x, v, t):
    s, _, c, n = igl.signed_distance(
        np.ascontiguousarray(x, dtype="d"),
        np.ascontiguousarray(v, dtype="d"),
        t,
        igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
    )
    # At edges use the displacement to the closest feature. Preserve outward sign.
    keep = abs(s) > 1.0e-9
    n[keep] = (x[keep] - c[keep]) / s[keep, None]
    return s.astype("f"), c.astype("f"), n.astype("f")


def intersections(x, f, v, t):
    return intersect_other(x.astype("d"), f, v.astype("d"), t, detect_only=True)[0]
