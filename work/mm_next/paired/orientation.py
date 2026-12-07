"""Rotation-aligned inference for the released Ames fine layers."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .fine import CLASSES, N, bounds, combined_scores, encode, image_grid, normalize, resize, restore
from multimodal.height.segment import measured_window

# The released blue head already pools quarter turns and reflections.
# These phases add the four missing offsets between quarter turns.
PHASES = (0., 45., 112.5, 247.5)


def rotate(array, degrees, mode='nearest'):
    return ndi.rotate(array, degrees, axes=(-2, -1), reshape=False,
                      order=1, mode=mode, prefilter=False)


def aligned_scores(features, domain):
    support = np.ones(features.shape[-2:], np.float32)
    total = np.zeros((len(CLASSES), *support.shape), np.float32)
    weight = np.zeros_like(support)
    for phase in PHASES:
        result, cutoffs = combined_scores(rotate(features, phase), domain)
        visible = rotate(rotate(support, phase, 'constant'), -phase, 'constant') >= .999
        total += rotate(result, -phase) * visible
        weight += visible
    return total / np.maximum(weight, 1), cutoffs


def relief_features(image):
    gray = image_grid(image)
    # Use the trained photometric encoder when its rim gives a light bearing.
    shape = gray.shape
    scaled = tuple(max(48, round(n * 224 / max(shape))) for n in shape)
    reduced = resize(gray, scaled)
    yy, xx = np.ogrid[:scaled[0], :scaled[1]]
    dy, dx = yy - (scaled[0] - 1) / 2, xx - (scaled[1] - 1) / 2
    radial = np.hypot(dy, dx)
    ring = (radial > .305 * min(scaled)) & (radial < .39 * min(scaled))
    signal = (reduced[ring] - np.median(reduced[ring])) / radial[ring]
    bearing_strength = np.hypot(np.mean(signal * np.broadcast_to(dx, scaled)[ring]),
                                np.mean(signal * np.broadcast_to(dy, scaled)[ring]))
    if bearing_strength >= 1.e-4:
        return encode(gray, 'relief')

    # With no reliable bearing, preserve only isotropic local luminance contrast.
    elevation = normalize(ndi.gaussian_filter(reduced, 2) - ndi.gaussian_filter(reduced, 9), (1, 99))
    gy, gx = np.gradient(ndi.gaussian_filter(reduced, .8))
    edge = normalize(np.hypot(gx, gy), (1, 95))
    y, x, ey, ex = bounds(elevation)
    box = (round(y * shape[0] / scaled[0]), round(x * shape[1] / scaled[1]),
           round(ey * shape[0] / scaled[0]), round(ex * shape[1] / scaled[1]))
    return np.stack([resize(a[y:ey, x:ex], (N, N)) for a in (elevation, reduced, edge)]), box


def predict(image, domain, valid=None):
    """Return masks on the exact input grid using multiple working orientations."""
    if domain == 'height':
        image = np.asarray(image)
        finite = np.isfinite(image)
        if valid is not None and np.shape(valid) != image.shape:
            raise ValueError('Validity mask is off-grid')
        valid = finite if valid is None else np.asarray(valid, bool) & finite
        window = measured_window(valid)
        if window is not None:
            local = predict_local(image[window], domain, valid[window])
            masks = {layer: np.zeros(image.shape, bool) for layer in CLASSES}
            for layer, mask in local.items():
                masks[layer][window] = mask
            return masks
    return predict_local(image, domain, valid)


def predict_local(image, domain, valid):
    features, box = encode(image, domain, valid) if domain == 'height' else relief_features(image)
    shape = np.asarray(image).shape[:2]
    yy, xx = np.ogrid[:N, :N]
    radius = np.hypot(yy - (N - 1) / 2, xx - (N - 1) / 2) / N
    center = features[0][radius < .14]
    shoulder = features[0][(radius > .37) & (radius < .47)]
    contrast = np.median(shoulder) - np.median(center)
    structure = np.std(ndi.gaussian_filter(features[1], 3)) / max(1.e-6, np.std(features[1]))
    y, x, ey, ex = box
    if contrast < .09 or structure < .32 or (valid is not None and np.mean(valid[y:ey, x:ex]) < .65):
        return {layer: np.zeros(shape, bool) for layer in CLASSES}

    score, cutoffs = aligned_scores(features, domain)
    masks = {layer: restore(prob, box, shape, threshold, layer)
             for layer, prob, threshold in zip(CLASSES, score, cutoffs)}
    if valid is not None:
        masks = {key: mask & valid for key, mask in masks.items()}

    raw = np.asarray(image, np.float32) if domain == 'height' else image_grid(image)
    if valid is not None:
        raw = np.where(valid, raw, np.median(raw[valid]))
    frame = resize(raw, (64, 64))
    yy, xx = np.ogrid[:64, :64]
    radius = np.hypot(yy - 31.5, xx - 31.5) / 64
    rim = frame[(radius > .32) & (radius < .44)]
    span = np.ptp(np.percentile(frame, [1, 99]))
    if np.ptp(np.percentile(rim, [5, 95])) < .055 * max(span, 1.e-8):
        masks['drag'][:] = False
        masks['green'][:] = False
    return masks
