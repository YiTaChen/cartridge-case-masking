"""Retrieve similar independent training surfaces, align their visible structure, then vote on fine boundaries."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .fine import HERE, N, CLASSES, resize
else:
    from fine import HERE, N, CLASSES, resize


def transform(a, index):
    x = np.rot90(a, index % 4, axes=(-2, -1))
    return x[..., ::-1] if index >= 4 else x


def descriptor(x):
    feature = np.stack([resize(a, (24, 24)) for a in x])
    feature = (feature - feature.mean((1, 2), keepdims=True)) / (
        feature.std((1, 2), keepdims=True) + 0.07
    )
    return feature.astype("f")


def warp(source, target):
    """Symmetric intensity-gradient update with a smooth bounded displacement at three scales."""
    last = None
    for size, iters in [(28, 5), (56, 4), (N, 4)]:
        s = np.stack([resize(t, (size, size)) for t in source]).astype("f")
        q = np.stack([resize(t, (size, size)) for t in target]).astype("f")
        for a in (s, q):
            a -= a.mean((1, 2), keepdims=True)
            a /= a.std((1, 2), keepdims=True) + 0.10
        base = np.indices((size, size), dtype="f")
        disp = (
            np.zeros_like(base)
            if last is None
            else np.stack(
                [resize(d, (size, size)) * size / last.shape[-1] for d in last]
            )
        )
        qy, qx = np.gradient(ndi.gaussian_filter(q, (0, 0.85, 0.85)), axis=(1, 2))
        for _ in range(iters):
            coords = base + disp
            a = np.stack(
                [
                    ndi.map_coordinates(
                        v, coords, order=1, mode="nearest", prefilter=False
                    )
                    for v in s
                ]
            )
            dy, dx = np.gradient(ndi.gaussian_filter(a, (0, 0.85, 0.85)), axis=(1, 2))
            dy = (dy + qy) * 0.5
            dx = (dx + qx) * 0.5
            diff = q - a
            den = np.sum(dy * dy + dx * dx + 0.24 * diff * diff, axis=0) + 0.055
            upd = np.stack([np.sum(diff * t, axis=0) / den for t in (dy, dx)])
            disp = ndi.gaussian_filter(
                disp
                + 0.8 * ndi.gaussian_filter(np.clip(upd, -2.1, 2.1), (0, 1.2, 1.2)),
                (0, 0.6, 0.6),
            )
            np.clip(disp, -size * 0.15, size * 0.15, out=disp)
        last = disp
    return base + last


@lru_cache(maxsize=2)
def bank(domain):
    with np.load(HERE / "models" / ("atlas-" + domain + ".npz")) as f:
        xs = f["features"].astype("f")
        mask = f["masks"]
        ok = f["eligible"]
        ids = f["ids"].astype(str)
    desc = np.stack([[descriptor(transform(a, i)) for i in range(8)] for a in xs])
    return xs, mask, ok, ids, desc


def probabilities(feat, domain):
    xs, mask, ok, ids, desc = bank(domain)
    target = descriptor(feat)
    delta = desc - target
    similarity = (delta * delta).mean((2, 3, 4))
    rank = similarity.min(1)
    ori = similarity.argmin(1)
    selected = []
    for idx in range(3):
        eligible = np.flatnonzero(ok[:, idx])
        rr = eligible[np.argsort(rank[eligible])]
        best = []
        seen = set()
        for j in rr:
            if ids[j] in seen:
                continue
            seen.add(ids[j])
            best.append(int(j))
            if len(best) == 4:
                break
        selected.append(best)
    propagated = {}
    dist = {}
    for j in sorted({n for sub in selected for n in sub}):
        a = transform(xs[j], ori[j])
        coords = warp(a, feat)
        result = np.stack(
            [
                ndi.map_coordinates(
                    m.astype("f"), coords, order=1, mode="constant", prefilter=False
                )
                for m in transform(mask[j], ori[j])
            ]
        )
        warped = np.stack(
            [
                ndi.map_coordinates(v, coords, order=1, mode="nearest", prefilter=False)
                for v in a
            ]
        )
        dist[j] = np.mean(np.abs(warped - feat)) + rank[j] * 0.12
        propagated[j] = result
    out = []
    for i, js in enumerate(selected):
        weights = np.exp(
            -(np.array([dist[j] for j in js]) - min(dist[j] for j in js)) / 0.055
        )
        out.append(np.average([propagated[j][i] for j in js], axis=0, weights=weights))
    return np.stack(out).astype("f")
