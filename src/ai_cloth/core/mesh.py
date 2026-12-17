import numpy as np


def length(v):
    return np.linalg.norm(v, axis=-1)


def mesh_edges(tri):
    return np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
