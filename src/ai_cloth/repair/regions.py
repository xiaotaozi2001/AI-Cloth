import numpy as np


def windows(active, pad):
    expanded = active.copy()
    for _ in range(pad):
        tmp = expanded.copy()
        tmp[1:] |= expanded[:-1]
        tmp[:-1] |= expanded[1:]
        expanded = tmp
    return np.flatnonzero(np.diff(np.r_[False, expanded, False].astype(int))).reshape(
        -1, 2
    )


def grow(seed, edges, rings):
    out = seed.astype("f")
    for r in range(rings):
        current = out > 0
        near = edges[current[edges].any(1)].ravel()
        out[near] = np.maximum(
            out[near], 0.5 + 0.5 * np.cos((r + 1) * np.pi / (rings + 1))
        )
    return out
