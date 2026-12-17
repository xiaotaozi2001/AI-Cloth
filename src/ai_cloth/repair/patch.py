import torch
import numpy as np
from ..core.mesh import length


@torch.no_grad()
def patch(net, Graph, samples, rest, edges, weights, cp, normal, margin, iters, bend):
    sub = edges[(weights[edges] > 0).any(1)]
    ids, local = np.unique(sub.ravel(), return_inverse=True)
    i, j = torch.as_tensor(local.reshape(-1, 2).T, dtype=torch.long)
    B, V = len(samples), len(ids)
    directed = torch.stack([torch.cat([i, j]), torch.cat([j, i])])
    graph = Graph.build(
        (directed[:, None, :] + torch.arange(B)[None, :, None] * V).reshape(2, -1),
        B * V,
    )
    w = torch.from_numpy(weights[ids])
    pin = w == 0
    # Graph Laplacian regularization inside the free patch. Skip the border,
    # including open garment hems, to avoid contracting an open edge.
    u, v = directed
    deg = torch.bincount(u, minlength=V).float()
    a = rest[ids]
    inv = deg.clamp_min(1).reciprocal()[None, :, None]
    lap_rest = a.copy()
    np.add.at(lap_rest, u.numpy(), -a[v.numpy()] / deg.numpy()[u.numpy(), None])
    scale = length(a[i.numpy()] - a[j.numpy()]).mean()
    rigidity = bend * (w**2) * torch.as_tensor(length(lap_rest) < scale * 0.31)
    target = torch.from_numpy(samples[:, ids])
    x = target.clone()
    rest = torch.from_numpy(rest[ids])
    L = (rest[i] - rest[j]).norm(dim=-1)
    anchor = (0.20 + 60 * (1 - w) ** 3)[None, :]
    plane = torch.from_numpy(cp[:, ids])
    n = torch.from_numpy(normal[:, ids])
    hist = net.initial_history(x)
    record = []
    for k in range(iters + 1):
        d = x - target
        dd = d[1:] - d[:-1]
        e = x[:, i] - x[:, j]
        l = e.norm(dim=-1).clamp_min(1.0e-8)
        dl = l - L
        gap = (((x - plane) * n).sum(-1) - margin).clamp_max(0)
        gap[:, pin] = 0
        E = 0.5 * (
            30 * dl.square().sum()
            + 70 * gap.square().sum()
            + (anchor * d.square().sum(-1)).sum()
            + 2.0 * dd.square().sum()
        )
        if bend:
            lap = x - torch.zeros_like(x).index_add_(1, u, x[:, v]) * inv
            E = E + 0.5 * (lap.square() * rigidity[None, :, None]).sum()
        energy = float(E)
        if not np.isfinite(energy):
            raise ValueError("Divergent energy")
        if k == 0 or energy < min(record):
            best = x.clone()
        record.append(energy)
        if k == iters:
            break
        grad = anchor[..., None] * d + 70 * gap[..., None] * n
        if bend:
            bg = lap * rigidity[None, :, None]
            grad += bg
            grad.index_add_(1, v, -(bg * inv)[:, u])
        force = 30 * (dl / l)[..., None] * e
        grad.index_add_(1, i, force)
        grad.index_add_(1, j, -force)
        grad[1:] += 2.0 * dd
        grad[:-1] -= 2.0 * dd
        grad[:, pin] = 0
        step, hist = net(gradient=grad, history=hist, pinned=pin, graph=graph)
        step[:, pin] = 0
        step.clamp_(-0.005, 0.005)
        x += step
        hist.last_update = step
        hist.log_scale.clamp_max_(np.log(0.005))
    # Regularize displacement only, zero padding for two frames at either end.
    D = np.diff(np.eye(B + 4), n=2, axis=0)[:, 2:-2]
    delta = (best - target).numpy()
    delta = np.linalg.solve(np.eye(B) + 5 * D.T @ D, delta.reshape(B, -1)).reshape(
        delta.shape
    )
    out = samples.copy()
    out[:, ids] = target.numpy() + delta
    return out, dict(
        iteration=int(np.argmin(record)),
        initial=record[0],
        final=min(record),
        points=int((weights > 0).sum()),
    )
