"""A circular angular grid lets two recess shoulders and interrupted rim segments be learned separately."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .fine import HERE, N, CLASSES, cleanup, model as cart_model
else:
    from fine import HERE, N, CLASSES, cleanup, model as cart_model
ANGLES = 112
RADII = 56
MID = (N - 1) / 2
theta = np.arange(ANGLES, dtype="f") * 2 * np.pi / ANGLES
r = np.linspace(0, MID, RADII, dtype="f")
TO_POLAR = np.stack(
    np.broadcast_arrays(
        MID + np.sin(theta)[:, None] * r, MID + np.cos(theta)[:, None] * r
    )
)
cy, cx = np.indices((N, N), dtype="f") - MID
rad = np.hypot(cx, cy)
TO_CART = np.stack(
    (
        np.mod(np.arctan2(cy, cx), 2 * np.pi) * ANGLES / (2 * np.pi),
        rad * (RADII - 1) / MID,
    )
)


def polarize(feat, order=1):
    return np.stack(
        [
            nd.map_coordinates(
                a, TO_POLAR, order=order, mode="nearest", prefilter=False
            )
            for a in feat
        ]
    )


def cues(feat):
    a = polarize(feat)
    radial = np.broadcast_to((r / MID)[None, :], (ANGLES, RADII))
    return np.concatenate(
        (
            a,
            (a - np.median(a, axis=1, keepdims=True)) * 2,
            np.gradient(a, axis=2) * 3,
            radial[None],
        )
    ).astype("f")


def cartesian(a):
    p = np.stack(
        [
            nd.map_coordinates(
                np.concatenate((m, m[:1]), axis=0),
                TO_CART,
                order=1,
                mode="nearest",
                prefilter=False,
            )
            for m in a
        ]
    )
    p[:, rad > MID] = 0
    return p


class RingBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.k1 = nn.Conv2d(a, b, 3, bias=False)
        self.b1 = nn.BatchNorm2d(b)
        self.k2 = nn.Conv2d(b, b, 3, bias=False)
        self.b2 = nn.BatchNorm2d(b)

    def forward(self, x):
        def pad(t):
            return F.pad(
                F.pad(t, (1, 1, 0, 0), mode="replicate"), (0, 0, 1, 1), mode="circular"
            )

        return F.silu(self.b2(self.k2(pad(F.silu(self.b1(self.k1(pad(x))))))))


class PolarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = RingBlock(10, 12)
        self.b = RingBlock(12, 20)
        self.c = RingBlock(20, 28)
        self.d = RingBlock(28, 40)
        self.e = RingBlock(68, 28)
        self.f = RingBlock(48, 20)
        self.g = RingBlock(32, 12)
        self.out = nn.Conv2d(12, 3, 1)

    def forward(self, x):
        def up(z, t):
            return torch.cat([F.interpolate(z, scale_factor=2, mode="nearest"), t], 1)

        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        return self.out(self.g(up(self.f(up(self.e(up(d, c)), b)), a)))


@lru_cache(maxsize=2)
def get_model(domain):
    meta = torch.load(
        HERE / "models" / ("polar-" + domain + ".pt"),
        map_location="cpu",
        weights_only=True,
    )
    n = PolarNet()
    n.load_state_dict(meta["weights"])
    n.eval()
    return n


def augment_cart(feat, prob, domain, settings):
    if not any(v > 0 for v in settings["weight"]):
        return prob
    net = get_model(domain)
    with torch.inference_mode():
        pr = net(torch.from_numpy(cues(feat)[None])).sigmoid()[0].numpy()
    blend = np.array(settings["weight"], dtype="f")[:, None, None]
    return prob * (1 - blend) + cartesian(pr) * blend
