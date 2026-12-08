"""Verify a procedural-render texture signature on an image first routed as gray relief."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def texture_descriptor(image):
    image = ImageOps.exif_transpose(image).convert("L")
    values = np.asarray(image.resize((112, 112), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    # Ignore attached solid matte, keeping the gradients inside the measured surface.
    border = np.zeros(values.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    edge_level = np.median(values[[0, -1], :])
    uniform = np.abs(values - edge_level) < 0.01
    exterior = ndimage.binary_propagation(border & uniform, mask=uniform)
    interior = ~ndimage.binary_dilation(exterior, iterations=2)
    interior[:3] = interior[-3:] = False
    interior[:, :3] = interior[:, -3:] = False
    if interior.sum() < 0.15 * values.size:
        interior[:] = True
    descriptor = list(np.quantile(values[interior], [0.02, 0.10, 0.25, 0.5, 0.75, 0.90, 0.98]))
    for sigma in (0.7, 1.6, 3.5):
        smooth = ndimage.gaussian_filter(values, sigma)
        residual = values - smooth
        dx = ndimage.sobel(smooth, axis=0) / 8
        dy = ndimage.sobel(smooth, axis=1) / 8
        magnitude = np.hypot(dx, dy)
        energy = np.sqrt(ndimage.gaussian_filter(residual * residual, 3))
        direction_strength = np.hypot(ndimage.gaussian_filter(dx * dx - dy * dy, 3),
                                      2 * ndimage.gaussian_filter(dx * dy, 3))
        coherence = direction_strength / (ndimage.gaussian_filter(dx * dx + dy * dy, 3) + 1e-7)
        for channel in (np.abs(residual), magnitude, energy, coherence):
            descriptor.extend(np.quantile(channel[interior], [0.10, 0.35, 0.65, 0.85, 0.97]))
    return np.asarray(descriptor)


@lru_cache(maxsize=1)
def _parameters():
    with np.load(Path(__file__).with_name("procedural-route.npz"), allow_pickle=False) as store:
        return dict(store)


def supports_procedural_render(image):
    descriptor = texture_descriptor(image)
    params = _parameters()
    standardized = np.clip((descriptor - params["mean"]) / params["scale"], -5, 5)
    score = standardized @ params["coef"] + params["bias"]
    if score < params["gate"]:
        return False
    neighbor_errors = np.mean(((descriptor - params["examples"]) / params["localScale"]) ** 2, axis=1)
    distance = np.sqrt(np.partition(neighbor_errors, 2)[:3].mean())
    return bool(distance <= params["distanceGate"])
