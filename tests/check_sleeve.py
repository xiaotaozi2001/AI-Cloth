"""External CPU integration test. Only the lower part of one sleeve may move."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.repair.sampled import self_pairs, solve_samples
from ai_cloth.houdini.integrity import validate_result
from ai_cloth.houdini.timeline import sample_times
from igl.copyleft.cgal import intersect_other

N = 24


def cylinder(z, r, close):
    """Generate either an open cloth tube or a capped arm collider."""
    v = []
    f = []
    for i, h in enumerate(z):
        for j in range(N):
            theta = 2 * np.pi * j / N
            v.append((r * np.cos(theta), r * np.sin(theta), h))
            if i:
                p = (i - 1) * N + j
                q = (i - 1) * N + (j + 1) % N
                f.extend([(p, q, p + N), (q, q + N, p + N)])
    if close:
        s = len(v)
        v.extend([(0, 0, z[0]), (0, 0, z[-1])])
        for j in range(N):
            k = (j + 1) % N
            f.extend([(s, k, j), (s + 1, s - N + j, s - N + k)])
    return np.array(v), np.array(f)


def main():
    X, F = cylinder(np.linspace(-0.10, 0.10, 13), 0.060, False)
    V, T = cylinder([-0.15, 0.15], 0.050, True)
    times = sample_times(85, 96, 4)
    cloth, body = [], []
    falloff = np.exp(-(((X[:, 2] - 0.065) / 0.035) ** 2) - ((X[:, 1]) / 0.025) ** 2) * (
        X[:, 0] > 0
    )
    for frame in times:
        t = frame - 85
        a = np.array([-0.18, 0.035 * np.sin(0.23 * t), 0.01 * np.cos(0.2 * t)])
        b = np.array([0.18, 0.042 * np.cos(0.24 * t), 0.012 * np.sin(0.2 * t)])
        dent = 0.024 * np.exp(-(((t - 5.5) / 1.5) ** 2)) * falloff
        cloth.append(np.vstack([X + a - dent[:, None] * [1, 0, 0], X + b]))
        body.append(np.vstack([V + a, V + b]))
    P = np.array(cloth, "f")
    B = np.array(body, "f")
    allow = np.r_[(X[:, 2] > 0).astype("f"), np.zeros(len(X), "f")]
    F = np.vstack([F, F + len(X)])
    T = np.vstack([T, T[:, ::-1] + len(V)])
    data = dict(P=P, body=B, faces=F, body_faces=T, allow=allow, rest=P[0], times=times)
    out = solve_samples(**data)
    validate_result(data, out, 0)
    moved = np.any(out["repaired"] != P, axis=-1)
    assert np.any(moved) and not np.any(moved[:, allow == 0])
    stats = dict(
        samples=len(P),
        before=int((out["pairs"][:, 0] > 0).sum()),
        after=int((out["pairs"][:, 1] > 0).sum()),
        minimum_mm=float(out["after"].min() * 1000),
        protected=int((allow == 0).sum()),
        moved_protected=int(moved[:, allow == 0].sum()),
        self_hits=int(out["new_self"].sum()),
    )
    print(stats)
    assert (
        stats["before"]
        and stats["after"] == 0
        and stats["minimum_mm"] >= 0
        and stats["self_hits"] == 0
    )
    for x, b in zip(out["repaired"], B):
        assert (
            len(
                intersect_other(x.astype("d"), F, b.astype("d"), T, detect_only=True)[0]
            )
            == 0
        )
        assert not self_pairs(x, F)


if __name__ == "__main__":
    main()
