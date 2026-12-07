"""Local fine-layer candidates for measured Ames heights and Ames slope-rendered rasters."""

from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CLASSES = ("cyan", "drag", "green")
N = 112


def resize(a, shape, mode=Image.Resampling.BILINEAR):
    return np.asarray(
        Image.fromarray(np.asarray(a, np.float32)).resize((shape[1], shape[0]), mode)
    )


def image_grid(image):
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("L"))
    a = np.asarray(image, np.float32)
    if a.ndim == 3:
        if np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(
            a[..., 0], a[..., 2]
        ):
            a = a[..., 0]
        else:
            a = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    if a.ndim != 2 or not np.isfinite(a).all() or min(a.shape) < 20:
        raise ValueError("Expected a finite relief raster")
    return a / (255 if np.max(a) > 1.01 else 1)


def normalize(a, limits):
    lo, hi = np.percentile(a, limits)
    return np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1)


def approximate_elevation(g):
    # Infer the projected light direction from the common outer depression in this acquisition.
    side = min(g.shape)
    yy, xx = np.indices(g.shape, dtype="f")
    yy -= (g.shape[0] - 1) / 2
    xx -= (g.shape[1] - 1) / 2
    rr = np.hypot(xx, yy)
    ring = (rr > 0.305 * side) & (rr < 0.39 * side)
    un = g[ring] - np.median(g[ring])
    norm = np.maximum(rr[ring], 1)
    lx = -np.mean(un * xx[ring] / norm)
    ly = -np.mean(un * yy[ring] / norm)
    s = np.hypot(lx, ly)
    if s < 1e-4:
        lx, ly = -0.7071, 0.7071
    else:
        lx, ly = lx / s, ly / s
    # Regularized integration of a single observed directional derivative.
    fy = np.fft.fftfreq(g.shape[0])[:, None]
    fx = np.fft.rfftfreq(g.shape[1])[None, :]
    k = 2 * np.pi * (fx * lx + fy * ly)
    coef = -1j * k / (k * k + 0.001 + (0.12 * 2 * np.pi) ** 2 * (fx * fx + fy * fy))
    return np.fft.irfft2(
        np.fft.rfft2(g - g.mean()) * coef, s=g.shape, axes=(0, 1)
    ).astype("f")


def relief_from_z(z, v, theta=-np.pi / 4):
    a = np.where(v, z, np.nanmedian(z[v]))
    gy, gx = np.gradient(a)
    # At the nominal angle this matches the Ames working set: -gx + gy.
    q = -np.cos(theta) * gx - np.sin(theta) * gy
    valid = nd.binary_erosion(v, iterations=1, border_value=1)
    lo, hi = np.percentile(q[valid], [2, 98])
    b = np.zeros(q.shape, "f")
    b[valid] = np.clip((q[valid] - lo) / max(hi - lo, 1e-7), 0, 1)
    return b


def bounds(z):
    h, w = z.shape
    s = min(h, w)
    yy, xx = np.ogrid[:h, :w]
    g = nd.gaussian_filter(z, 2)
    eligible = ((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) < (0.211 * s) ** 2
    cy, cx = np.unravel_index(np.argmin(np.where(eligible, g, np.inf)), z.shape)
    half = int(0.26 * s)
    cy = np.clip(cy, half, h - half)
    cx = np.clip(cx, half, w - half)
    return tuple(map(int, (cy - half, cx - half, cy + half, cx + half)))


def encode(a, domain, valid=None):
    a = np.asarray(a)
    if domain == "height":
        v = (
            np.isfinite(a)
            if valid is None
            else np.asarray(valid, bool) & np.isfinite(a)
        )
        if v.sum() < 20:
            raise ValueError("Insufficient native height samples")
        z = np.where(v, a, np.nanmedian(a[v])).astype("f")
        original = z.shape
        scaled = tuple(max(48, round(t * 224 / max(original))) for t in original)
        z0 = resize(z, scaled)
        g = normalize(z0, (1, 99))
        gy, gx = np.gradient(nd.gaussian_filter(z, 0.68))
        slope = np.hypot(gy, gx)
        normals = np.exp(
            -np.minimum(
                (slope / max(np.percentile(slope[v], 52) * 0.55, 1e-9)) ** 2, 80
            )
        )
        field = resize(normals, scaled)
        elevation = g
        gy, gx = np.gradient(nd.gaussian_filter(g, 0.8))
        grad = np.hypot(gx, gy)
        edge = normalize(grad, (1, 95))
    else:
        a = image_grid(a)
        original = a.shape
        scaled = tuple(max(48, round(t * 224 / max(original))) for t in original)
        g = resize(a, scaled)
        elevation = normalize(approximate_elevation(g), (1, 99))
        field = g
        gy, gx = np.gradient(nd.gaussian_filter(g, 0.8))
        edge = normalize(np.hypot(gx, gy), (1, 95))
    by, bx, ey, ex = bounds(elevation)
    h, w = scaled
    box = (
        round(by * original[0] / h),
        round(bx * original[1] / w),
        round(ey * original[0] / h),
        round(ex * original[1] / w),
    )
    stack = []
    for band in (elevation, field, edge):
        stack.append(resize(band[by:ey, bx:ex], (N, N)))
    return np.stack(stack).astype("f"), box


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = conv(3, 10)
        self.b = conv(10, 16)
        self.c = conv(16, 24)
        self.d = conv(24, 32)
        self.e = conv(56, 24)
        self.f = conv(40, 16)
        self.g = conv(26, 10)
        self.out = nn.Conv2d(10, 3, 1)

    def forward(self, x):
        def up(t, skip):
            return torch.cat(
                (F.interpolate(t, scale_factor=2, mode="nearest"), skip), 1
            )

        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        return self.out(self.g(up(self.f(up(self.e(up(d, c)), b)), a)))


@lru_cache(maxsize=2)
def model(domain):
    p = torch.load(
        HERE / "models" / (domain + ".pt"), map_location="cpu", weights_only=True
    )
    n = Local()
    n.load_state_dict(p["weights"])
    n.eval()
    return n, p["thresholds"]


def d4(a, idx, invert=False):
    if invert:
        return np.rot90(a[..., ::-1] if idx >= 4 else a, -(idx % 4), axes=(-2, -1))
    b = np.rot90(a, idx % 4, axes=(-2, -1))
    return b[..., ::-1] if idx >= 4 else b


def cartesian_scores(feat, domain, raw_tta=False):
    net, levels = model(domain)
    recipe = HERE / "models" / ("cart-choice-" + domain + ".json")
    settings = json.loads(recipe.read_text()) if recipe.exists() else {}
    apply = raw_tta or any(v for v in settings.get("weight", []))
    if apply:
        batch = np.stack([d4(feat, i) for i in range(8)])
        with torch.inference_mode():
            pr = net(torch.from_numpy(batch)).sigmoid().numpy()
        avg = np.mean([d4(p, i, True) for i, p in enumerate(pr)], axis=0)
        if raw_tta:
            return pr[0], avg
        w = np.array(settings["weight"], dtype="f")[:, None, None]
        return pr[0] * (1 - w) + avg * w, settings["levels"]
    with torch.inference_mode():
        pr = net(torch.from_numpy(feat[None])).sigmoid()[0].numpy()
    return pr, levels


def cleanup(mask, layer):
    labs, n = nd.label(mask)
    areas = np.bincount(labs.ravel())
    areas[0] = 0
    if n == 0:
        return mask
    if layer == "green":
        return (areas[labs] >= max(7, areas.max() * 0.035)) & (labs > 0)
    return labs == np.argmax(areas)


def restore(prob, box, shape, threshold, key):
    y, x, ey, ex = box
    m = np.zeros(shape, bool)
    local = resize(prob, (ey - y, ex - x)) >= threshold
    m[y:ey, x:ex] = cleanup(local, key)
    return m


def texture_predictor(domain):
    import sys

    sys.path.insert(0, str(HERE.parents[1]))
    from mm_next.green_local import deploy

    return getattr(deploy, "score_" + domain, None)


def combined_scores(feat, domain, with_texture=True):
    p, levels = cartesian_scores(feat, domain)
    recipe = HERE / "models" / ("choice-" + domain + ".json")
    if recipe.exists():
        if __package__:
            from .polar import augment_cart
        else:
            from polar import augment_cart
        chosen = json.loads(recipe.read_text())
        p = augment_cart(feat, p, domain, chosen)
        levels = chosen["levels"]
    recipe = HERE / "models" / ("atlas-choice-" + domain + ".json")
    atlas_file = HERE / "models" / ("atlas-" + domain + ".npz")
    # The atlas contains specimen templates. The curated release can run the
    # learned scorers without it, using the thresholds for those scorers.
    if recipe.is_file() and atlas_file.is_file():
        chosen = json.loads(recipe.read_text())
        levels = chosen["levels"]
        if any(v > 0 for v in chosen["weight"]):
            if __package__:
                from .atlas import probabilities
            else:
                from atlas import probabilities
            w = np.asarray(chosen["weight"], dtype="f")[:, None, None]
            p = (1 - w) * p + w * probabilities(feat, domain)
    recipe = HERE / "models" / ("green-choice-" + domain + ".json")
    if with_texture and recipe.exists():
        config = json.loads(recipe.read_text())
        if config["weight"] > 0:
            provider = texture_predictor(domain)
            if provider is None:
                raise RuntimeError("Released green texture predictor is missing")
            extra, _ = provider(feat, model(domain)[0])
            w = float(config["weight"])
            p[2] = (1 - w) * p[2] + w * extra
            levels = list(levels)
            levels[2] = config["threshold"]
    return p, levels


def predict_single(a, domain, valid=None):
    feat, box = encode(a, domain, valid)
    shape = np.asarray(a).shape[:2]
    yy, xx = np.indices((N, N), dtype="f") - (N - 1) / 2
    radius = np.hypot(yy, xx) / N
    center = feat[0][radius < 0.14]
    shoulder = feat[0][(radius > 0.37) & (radius < 0.47)]
    depth_contrast = float(np.median(shoulder) - np.median(center))
    structure = np.std(nd.gaussian_filter(feat[1], 3)) / max(
        1e-6, float(np.std(feat[1]))
    )
    y, x, ey, ex = box
    if (
        depth_contrast < 0.09
        or structure < 0.32
        or (valid is not None and np.mean(valid[y:ey, x:ex]) < 0.65)
    ):
        return {k: np.zeros(shape, bool) for k in CLASSES}
    p, levels = combined_scores(feat, domain)
    shape = np.asarray(a).shape[:2]
    out = {k: restore(pr, box, shape, t, k) for k, pr, t in zip(CLASSES, p, levels)}
    if valid is not None:
        out = {k: m & valid for k, m in out.items()}
    # Peripheral context is required to distinguish a local drag/shear candidate from an isolated bowl.
    scale_shape = (64, 64)
    raw = np.asarray(a, np.float32) if domain == "height" else image_grid(a)
    if valid is not None:
        raw = np.where(valid, raw, np.nanmedian(raw[valid]))
    frame = resize(raw, scale_shape)
    yy, xx = np.indices(scale_shape, dtype="f") - 31.5
    rr = np.hypot(xx, yy) / 64
    ring = frame[(rr > 0.32) & (rr < 0.44)]
    full_span = np.ptp(np.percentile(frame, [1, 99]))
    rim_span = np.ptp(np.percentile(ring, [5, 95]))
    if rim_span < 0.055 * max(full_span, 1e-8):
        out["drag"][:] = False
        out["green"][:] = False
    return out


def predict(a, domain, valid=None):
    output = predict_single(a, domain, valid)
    policy = HERE / "models/multiview-height.json"
    if domain == "height" and policy.exists():
        if __package__:
            from .surface_vote import apply
        else:
            from surface_vote import apply
        weights = json.loads(policy.read_text())["weights"]
        return apply(a, np.isfinite(a) if valid is None else valid, output, weights)
    return output
