"""Repair a fixed topology garment against a moving triangle mesh, in metres."""

import json
import time
import torch
import numpy as np
from ..collision.mesh import contact, intersections
from ..core.mesh import mesh_edges, length
from ..core.nedo import optimizer
from .regions import grow, windows
from .patch import patch


def solve(
    P,
    body,
    faces,
    body_faces,
    margin=0.007,
    rings=4,
    iters=55,
    allow=None,
    rest=None,
    pad=3,
    bend=0.0,
):
    started = time.perf_counter()
    torch.set_num_threads(4)
    F, T = [np.ascontiguousarray(a, dtype=np.int64) for a in [faces, body_faces]]
    P, body = [np.ascontiguousarray(a, dtype="f") for a in [P, body]]
    if rest is None:
        rest = P[0]
    if allow is None:
        allow = np.ones(P.shape[1], "f")
    allow = np.clip(allow.astype("f"), 0, 1)
    assert len(P) == len(body) and len(P) > 0
    for x, tri in [(P, F), (body, T)]:
        if not np.isfinite(x).all() or tri.min() < 0 or tri.max() >= x.shape[1]:
            raise ValueError("Invalid mesh")
        if (
            np.min(
                length(
                    np.cross(
                        x[0, tri[:, 1]] - x[0, tri[:, 0]],
                        x[0, tri[:, 2]] - x[0, tri[:, 0]],
                    )
                )
            )
            < 1e-11
        ):
            raise ValueError("Degenerate triangle at start")
    a, b, c = body[0, T].astype("d").transpose(1, 0, 2)
    if np.sum(np.cross(a, b) * c) < 0:
        T = np.ascontiguousarray(T[:, [0, 2, 1]])
    edges = mesh_edges(F)
    mask = np.zeros(P.shape[:2], "f")
    S = mask.copy()
    closest = np.zeros_like(P)
    normals = np.zeros_like(P)
    pairs = np.zeros((len(P), 2), "i")
    seed = np.zeros_like(mask, dtype=bool)
    for f, (x, v) in enumerate(zip(P, body)):
        S[f], closest[f], normals[f] = contact(x, v, T)
        hits = intersections(x, F, v, T)
        pairs[f, 0] = len(hits)
        seed[f] = S[f] < 0
        seed[f, F[hits[:, 0]].ravel()] = True
    seed[:, allow <= 0] = False
    print(
        "Scanned",
        len(P),
        "frames. Hit frames",
        np.flatnonzero(seed.any(1)) + 1,
        flush=True,
    )
    projection = P + np.maximum(0, margin - S)[..., None] * normals
    output = P.copy()
    raw = P.copy()
    after = S.copy()
    logs = []
    net, Graph = optimizer()
    for start, end in windows(seed.any(1), pad):
        w = grow(seed[start:end].any(0), edges, rings) * allow
        region = slice(start, end)
        mask[region] = w
        raw[region], trace = patch(
            net,
            Graph,
            P[region],
            rest,
            edges,
            w,
            closest[region],
            normals[region],
            margin,
            iters,
            bend,
        )
        output[region] = raw[region]
        trace.update(first=int(start + 1), last=int(end))
        logs.append(trace)
        print(trace, flush=True)
    # A new nearest triangle can become active after moving a point. Check true
    # mesh distance after filtering and record every residual correction.
    for f in range(len(P)):
        if mask[f].any():
            after[f], _, n = contact(output[f], body[f], T)
            push = np.where(mask[f] > 0, np.maximum(0.50 * margin - after[f], 0), 0)
            if push.max() > 0:
                output[f] += push[:, None] * n
                after[f], _, _ = contact(output[f], body[f], T)
        pairs[f, 1] = len(intersections(output[f], F, body[f], T))
    assert np.array_equal(P[mask == 0], output[mask == 0]) and np.isfinite(output).all()
    print(
        "intersecting frames",
        (pairs > 0).sum(0),
        "min gap mm",
        float(S.min() * 1000),
        float(after.min() * 1000),
        "seconds",
        round(time.perf_counter() - started, 2),
    )
    return dict(
        repaired=output,
        neural=raw,
        projected=projection,
        mask=mask,
        before=S,
        after=after,
        pairs=pairs,
        log=json.dumps(logs),
    )
