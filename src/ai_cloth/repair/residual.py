"""Local corrections for triangle contacts that a vertex-only projection misses."""

import numpy as np
from ..collision.mesh import contact, intersections
from ..core.mesh import length

# Uniform barycentric probes cover edges as well as the face interior. CGAL,
# not the probes, determines whether a face is clear after each move.
_WEIGHTS = (
    np.array([[i, j, 8 - i - j] for i in range(9) for j in range(9 - i)], dtype=float)
    / 8
)


def constrain(x, original, weights, limit):
    locked = weights <= 0
    x[locked] = original[locked]
    if limit > 0:
        d = x.astype("d") - original
        dist = length(d)
        ids = dist > limit
        x[ids] = original[ids] + d[ids] * ((limit * (1 - 1e-5)) / dist[ids, None])
        # At large world coordinates rounding to float32 may exceed the cap.
        over = length(x.astype("d") - original) > limit
        x[over] = original[over]


def correct_faces(x, triangles, body, collider, hits, weights, margin):
    active = triangles[np.unique(hits[:, 0])]
    active = active[np.any(weights[active] > 0, axis=1)]
    displacement = np.zeros_like(x)
    counts = np.zeros(len(x), dtype=int)
    for start in range(0, len(active), 512):
        faces = active[start : start + 512]
        probes = (_WEIGHTS @ x[faces]).reshape(-1, 3)
        gap, _, normals = contact(probes, body, collider)
        row = gap.reshape(len(faces), -1).argmin(axis=1)
        ids = row + np.arange(len(faces)) * len(_WEIGHTS)
        # Least-norm distribution of each correction among unlocked corners.
        basis = _WEIGHTS[row]
        movable = basis * weights[faces]
        denom = (basis * movable).sum(axis=1)
        step = np.clip(0.1 * margin - gap[ids], 0.025 * margin, margin)
        scale = step / np.maximum(denom, 0.05)
        delta = movable[:, :, None] * (normals[ids] * scale[:, None])[:, None, :]
        np.add.at(displacement, faces, delta)
        np.add.at(counts, faces, movable > 0)
    x += displacement / np.maximum(counts[:, None], 1)


def refine(
    original,
    estimate,
    weights,
    body,
    triangles,
    collider,
    margin,
    limit,
    *,
    initial_contact=None,
):
    x = estimate.copy()
    constrain(x, original, weights, limit)
    for iteration in range(5):
        if (
            iteration == 0
            and initial_contact is not None
            and np.array_equal(x, estimate)
        ):
            gap, normal = initial_contact
        else:
            gap, _, normal = contact(x, body, collider)
        hits = intersections(x, triangles, body, collider)
        if iteration == 4 or (not len(hits) and gap.min() >= 0):
            break
        last = x.copy()
        inside = (gap < 0) & (weights > 0)
        if inside.any():
            x[inside] += normal[inside] * (0.5 * margin - gap[inside, None])
        elif len(hits):
            correct_faces(x, triangles, body, collider, hits, weights, margin)
        constrain(x, original, weights, limit)
        if np.array_equal(x, last):
            break
    return x, gap, hits
