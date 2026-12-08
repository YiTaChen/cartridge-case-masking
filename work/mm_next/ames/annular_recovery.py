"""Recover a supported annular face from quantitative height around a missing center."""

import numpy as np
from scipy import ndimage as ndi
from PIL import Image


def _on_window(z, valid):
    h, w = z.shape
    ratio = valid.mean()
    if min(h, w) < 90 or not 0.20 < ratio < 0.80:
        return None
    small = tuple(round(n * 240 / max(h, w)) for n in (h, w))

    def res(x, mode=Image.Resampling.BILINEAR):
        return np.asarray(Image.fromarray(x.astype('f')).resize(small[::-1], mode))

    density = res(valid)
    support = density > 0.84
    if support.sum() < 160:
        return None
    rows, cols = np.mgrid[: small[0], : small[1]].astype('f')
    local = res(np.where(valid, z, 0)) / np.maximum(1e-6, density)
    # Identify an off-centre, unmeasured bowl surrounded by measured material.
    dy = (rows - (small[0] - 1) / 2) / min(small)
    dx = (cols - (small[1] - 1) / 2) / min(small)
    dist = ndi.distance_transform_edt(~support)
    center = np.unravel_index(np.argmax(np.where(np.hypot(dx, dy) < 0.29, dist, -1)), small)
    hole = float(dist[center])
    scale = min(small)
    if not 0.065 * scale < hole < 0.28 * scale:
        return None
    sy = (rows - center[0]) / scale
    sx = (cols - center[1]) / scale
    radial = np.hypot(sy, sx)
    yy, xx = rows / scale, cols / scale
    A = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    sm = ndi.gaussian_filter(np.where(support, local, 0.0), 1) / np.maximum(
        1e-5, ndi.gaussian_filter(support.astype('f'), 1)
    )
    gy, gx = np.gradient(sm)
    interior = ndi.binary_erosion(support, iterations=2)
    if interior.sum() < 100:
        return None
    grad = np.hypot(gy, gx)
    fit = interior & (grad <= np.percentile(grad[interior], 58)) & (radial > 0.18)
    if fit.sum() < 100:
        return None
    for _ in range(4):
        plane = A @ np.linalg.lstsq(A[fit], local[fit], rcond=None)[0]
        residual = local - plane
        spread = np.percentile(np.abs(residual[fit]), 80)
        nextfit = fit & (abs(residual) < max(1e-8, spread * 1.5))
        if nextfit.sum() < 100:
            break
        fit = nextfit
    amplitude = np.ptp(np.percentile(residual[interior], (1, 99)))
    # A mask-shaped footprint also occurs on blank planes or noise. Require a
    # spatially coherent inner shoulder which separates in height from the face.
    local_rough = float(np.median(np.abs(residual[fit])))
    outer = interior & (radial > hole / scale + 0.16)
    inner = interior & (radial < hole / scale + 0.14)
    if min(outer.sum(), inner.sum()) < 80:
        return None
    residual_sm = ndi.gaussian_filter(np.where(support, residual, 0), 2)
    sign = 1 if np.mean(residual_sm[inner]) > np.mean(residual_sm[outer]) else -1
    shift = float(np.median(sign * residual_sm[inner]) - np.median(sign * residual_sm[outer]))
    scale_z = max(np.finfo(np.float32).tiny, float(np.ptp(local[interior])))
    spread = max(
        scale_z * 1e-8, float(np.median(np.abs(residual_sm[outer] - np.median(residual_sm[outer]))))
    )
    if shift < max(scale_z * 1e-5, 0.12 * amplitude, 4 * spread, 3 * local_rough):
        return None
    if amplitude < scale_z * 1e-4:
        return None
    core = (abs(residual) < max(3.5 * np.median(abs(residual[fit])), 0.085 * amplitude)) & support
    core = ndi.binary_closing(core, iterations=2)
    labels, n = ndi.label(core)
    if not n:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    core = labels == counts.argmax()
    which = (np.degrees(np.arctan2(sy[core], sx[core])) + 360) % 360
    coverage = np.bincount((which // 10).astype(int), minlength=36)
    if not 0.18 < core.mean() < 0.68 or (coverage >= 8).sum() < 21:
        return None
    full = np.asarray(Image.fromarray(core).resize((w, h), Image.Resampling.NEAREST)) & valid
    return full


def recover(z, valid):
    """Try the whole capture first, then measurable support when the scan is padded."""
    if z.ndim != 2 or valid.shape != z.shape:
        raise ValueError('Native surface and validity must share their input grid')
    result = _on_window(z, valid)
    if result is not None:
        return result
    stride = max(1, min(valid.shape) // 320)
    sampled = valid[::stride, ::stride]
    labels, count = ndi.label(ndi.binary_closing(sampled, iterations=1))
    if not count:
        return None
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    component = int(areas.argmax())
    if areas[component] < 0.65 * sampled.sum():
        return None
    bounds = ndi.find_objects(labels)[component - 1]
    window = tuple(
        slice(max(0, (part.start - 3) * stride), min(length, (part.stop + 3) * stride))
        for part, length in zip(bounds, valid.shape)
    )
    local = valid[window]
    if local.size > 0.85 * valid.size:
        return None
    adjusted = _on_window(z[window], local)
    if adjusted is None:
        return None
    result = np.zeros(valid.shape, bool)
    result[window] = adjusted
    return result
