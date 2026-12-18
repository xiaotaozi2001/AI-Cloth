"""Preserve the integer-frame solve and check every requested shutter sample."""

import json
import numpy as np
from igl.copyleft.cgal import remesh_self_intersections
from ..collision.mesh import contact, intersections
from ..core.mesh import length, mesh_edges, oriented_collider, validate_mesh
from .regions import grow
from .solver import solve_anchors
from .residual import refine


def self_pairs(x, faces):
    pairs = remesh_self_intersections(x.astype("d"), faces, detect_only=True)[2]
    return {tuple(sorted(pair)) for pair in pairs.tolist()}


def solve_samples(
    P, body, faces, body_faces, times, allow, rest, limit=0.0, **settings
):
    times = np.asarray(times, dtype=float)
    P, body, rest, allow = [
        np.ascontiguousarray(a, dtype="f") for a in (P, body, rest, allow)
    ]
    if (
        times.ndim != 1
        or len(times) != len(P)
        or len(body) != len(P)
        or not len(P)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected increasing times and one mesh pair per sample")
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Invalid displacement limit")
    whole = np.flatnonzero(times == np.floor(times))
    if (
        not len(whole)
        or whole[0] != 0
        or whole[-1] != len(P) - 1
        or np.any(np.diff(times[whole]) != 1)
    ):
        raise ValueError("Include every integer frame and both endpoints")
    F = validate_mesh(P, faces, "cloth", times)
    T = oriented_collider(body, validate_mesh(body, body_faces, "body", times))
    anchors = solve_anchors(
        P[whole], body[whole], F, T, int(times[0]), allow=allow, rest=rest, **settings
    )
    edges = mesh_edges(F)
    allow = np.clip(allow, 0, 1)
    count = len(times)
    mask = np.zeros(P.shape[:2], "f")
    before = np.empty_like(mask)
    after = np.empty_like(mask)
    pairs = np.empty((count, 2), "i")
    output = np.empty_like(P)
    new_self = np.zeros(count, "i")
    report = []
    for i, t in enumerate(times):
        j = int(np.floor(t) - times[0])
        u = t - np.floor(t)
        initial_contact = None
        if u == 0:
            estimate = anchors["repaired"][j]
            mask[i] = anchors["mask"][j]
            before[i] = anchors["before"][j]
            pairs[i, 0] = anchors["pairs"][j, 0]
        else:
            # Interpolate displacements only. A locked point keeps its sampled source.
            a, b = whole[j : j + 2]
            da = anchors["repaired"][j] - P[a]
            db = anchors["repaired"][j + 1] - P[b]
            estimate = (P[i] + (1 - u) * da + u * db).astype("f")
            mask[i] = np.maximum(anchors["mask"][j], anchors["mask"][j + 1])
            # libigl builds a spatial index for every signed-distance call.
            # Both poses share the same collider at this instant. Query them
            # together, but still check each pose's exact triangle contacts.
            if not limit and not np.array_equal(estimate, P[i]):
                n = len(estimate)
                gap, _, normals = contact(np.concatenate([P[i], estimate]), body[i], T)
                before[i] = gap[:n]
                initial_contact = gap[n:], normals[n:]
            else:
                before[i], _, _ = contact(P[i], body[i], T)
            initial = intersections(P[i], F, body[i], T)
            pairs[i, 0] = len(initial)
            # Cover isolated subframe contacts even if both endpoints were clean.
            seed = before[i] < 0
            seed[F[initial[:, 0]].ravel()] = True
            if seed.any():
                mask[i] = np.maximum(
                    mask[i], grow(seed, edges, settings.get("rings", 4)) * allow
                )
        if (
            u == 0
            and not limit
            and not anchors["pairs"][j, 1]
            and anchors["after"][j].min() >= 0
        ):
            # The anchor solve already performed the exact mesh test on this position.
            output[i] = estimate
            after[i] = anchors["after"][j]
            hits = np.empty((0, 2), dtype=int)
        elif (
            u != 0
            and not len(initial)
            and before[i].min() >= 0
            and np.array_equal(estimate, P[i])
        ):
            output[i] = P[i]
            after[i] = before[i]
            hits = initial
        else:
            output[i], after[i], hits = refine(
                P[i],
                estimate,
                mask[i],
                body[i],
                F,
                T,
                settings.get("margin", 0.007),
                limit,
                initial_contact=initial_contact,
            )
        pairs[i, 1] = len(hits)
        if not np.isfinite(output[i]).all() or not np.isfinite(after[i]).all():
            raise ValueError(f"Invalid result at frame {t}")
        if not np.array_equal(P[i, mask[i] == 0], output[i, mask[i] == 0]):
            raise ValueError(f"Protected positions changed at frame {t}")
        if not np.array_equal(output[i], P[i]):
            current = self_pairs(output[i], F)
            if current:
                new_self[i] = len(current - self_pairs(P[i], F))
        report.append(
            dict(
                frame=float(t),
                before=int(pairs[i, 0]),
                after=len(hits),
                residual_faces=np.unique(hits[:, 0]).tolist(),
                new_self=int(new_self[i]),
                min_gap_mm=float(after[i].min() * 1000),
                max_motion_mm=float(length(output[i] - P[i]).max() * 1000),
            )
        )
    return dict(
        repaired=output,
        mask=mask,
        before=before,
        after=after,
        pairs=pairs,
        new_self=new_self,
        log=json.dumps(dict(windows=json.loads(anchors["log"]), samples=report)),
    )
