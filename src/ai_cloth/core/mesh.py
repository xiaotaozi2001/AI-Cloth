import numpy as np


def length(v):
    return np.linalg.norm(v, axis=-1)


def validate_mesh(points, triangles, label, times=None):
    if points.ndim != 3 or not len(points) or points.shape[-1] != 3:
        raise ValueError(f"Invalid {label} point samples")
    if np.asarray(triangles).dtype.kind not in "iu":
        raise ValueError(f"Expected integer {label} triangle indices")
    tri = np.ascontiguousarray(triangles, dtype=np.int64)
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.min() < 0
        or tri.max() >= points.shape[1]
    ):
        raise ValueError(f"Invalid {label} triangle indices")
    for i, x in enumerate(points):
        frame = i + 1 if times is None else times[i]
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite {label} point at frame {frame}")
        a, b, c = x[tri].transpose(1, 0, 2)
        bad = np.flatnonzero(length(np.cross(b - a, c - a)) < 1e-11)
        if len(bad):
            raise ValueError(f"Degenerate {label} triangle {bad[0]} at frame {frame}")
    return tri


def oriented_collider(body, tri):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    forward = np.unique(directed, axis=0)
    if len(forward) != len(directed) or not np.array_equal(
        forward, np.unique(directed[:, ::-1], axis=0)
    ):
        raise ValueError(
            "Collider must be a closed mesh with consistently oriented faces"
        )
    # One signed volume for the entire input lets a large shell hide an
    # inverted smaller collider. Work in each shell's own local coordinates.
    count = body.shape[1]
    graph = csr_matrix(
        (np.ones(len(directed), dtype=bool), directed.T), shape=(count, count)
    )
    _, labels = connected_components(graph, directed=False)
    _, starts, shell = np.unique(
        labels[tri[:, 0]], return_index=True, return_inverse=True
    )
    xyz = body[0].astype("d")
    origin = xyz[tri[starts, 0]]
    a, b, c = (xyz[tri] - origin[shell, None, :]).transpose(1, 0, 2)
    six_vol = np.einsum("ij,ij->i", np.cross(a, b), c)
    volumes = np.bincount(shell, weights=six_vol)
    if np.any(volumes == 0):
        raise ValueError("Collider contains a closed shell with zero volume")
    flip = volumes[shell] < 0
    if not flip.any():
        return tri
    result = tri.copy()
    result[flip] = tri[flip][:, [0, 2, 1]]
    return result


def mesh_edges(tri):
    return np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
