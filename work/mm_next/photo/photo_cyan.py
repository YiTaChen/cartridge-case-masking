"""Check the inner rim of a photographed firing-pin ROI against the original luminance."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from coarse_boundaries import circle_from_mask, paint, select_geometry, thumbnail

from photo_green import rim_response
from photo_robust import update_single
from paired import estimate_paired
from photo_model import camera_frame, disk, framed_image, normalized_gray, restore_frame, to_small
from photo_model import predict as calibrated_prediction
from v1_photo import DX, DY, profiles


_ANGLES = np.arange(64) * (2 * np.pi / 64)
_DIRECTIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _circle_evidence(image, centers, radii, band):
    """Score inside-to-outside contrast around each circle, capping bright highlights."""
    offsets = np.linspace(-band, band, 7)
    start = radii.min() - band - .5
    distances = np.arange(start, radii.max() + band + 1, .5)
    x = centers[:, 0, None, None] + distances[None, :, None] * _DIRECTIONS[0]
    y = centers[:, 1, None, None] + distances[None, :, None] * _DIRECTIONS[1]
    radial = map_coordinates(image, (y, x), order=1, mode='nearest')
    ids = np.rint((radii[:, None] + offsets - start) / .5).astype(int)
    samples = radial[:, ids, :]
    dark = samples[:, :, :3, :].mean(axis=2)
    light = samples[:, :, 4:, :].mean(axis=2)
    signed = (light - dark) / (.16 + light + dark)
    score = (np.clip(signed, -.25, .65) - .5 * dark).mean(axis=-1)
    center, radius = np.unravel_index(int(np.argmax(score)), score.shape)
    return np.r_[centers[center], radii[radius]], float(score[center, radius])


def _center_grid(xy, offsets):
    return np.stack(np.meshgrid(xy[0] + offsets, xy[1] + offsets), axis=-1).reshape(-1, 2)


def _first_rise(image, seed):
    """Fit the start of the bright shoulder on supported rays and reject isolated glints."""
    circle = seed.copy()
    for _ in range(3):
        x, y, radius = circle
        radii = np.arange(.61 * radius, 1.30 * radius, .42)
        samples = profiles(image, x, y, radii)
        rise = samples - np.minimum.accumulate(samples, axis=0)
        peak = rise.max(axis=0)
        first = radii[np.argmax(rise >= np.maximum(.045, .15 * peak), axis=0)]
        supported = (peak > .13) & (first > .68 * radius) & (first < 1.19 * radius)
        # A localized glint cannot by itself support an entire ROI. Require rays
        # in several directions, even if a shadow hides one side of the pin.
        sectors = np.array_split(supported, 8)
        if supported.sum() < 40 or sum(np.mean(sector) >= .45 for sector in sectors) < 4:
            return None
        points = (circle[:2] + np.stack((DX[0], DY[0]), axis=1) * first[:, None])[supported]
        limit = radius * np.array([.20, .20, .15])
        result = least_squares(lambda c: np.linalg.norm(points - c[:2], axis=1) - c[2],
                               circle, bounds=(circle - limit, circle + limit),
                               loss='soft_l1', f_scale=1.)
        circle = result.x
    return circle


def refine_pin(small, pin):
    """Return a replacement only when an inner edge has substantially stronger support."""
    pin = np.asarray(pin, dtype=float)
    radius = pin[2]
    if radius < 8:
        return pin, {'applied': False}
    image = gaussian_filter(small, .7)
    band = .105 * radius
    _, old_score = _circle_evidence(image, pin[None, :2], pin[2:], band)
    # The maximum possible angular evidence is .65.
    if old_score >= .45:
        return pin, {'applied': False}
    centers = _center_grid(pin[:2], np.arange(-3, 4) * .065 * radius)
    coarse, _ = _circle_evidence(image, centers, radius * np.arange(.64, 1.151, .035), band)
    centers = _center_grid(coarse[:2], np.arange(-2, 3) * .022 * radius)
    radii = coarse[2] + radius * np.arange(-.045, .046, .015)
    edge, score = _circle_evidence(image, centers, radii, band)
    audit = {'applied': False, 'original_edge_score': old_score, 'inner_edge_score': score}
    if edge[2] >= .95 * radius or score - old_score < .20 or score < .22:
        return pin, audit
    inner = _first_rise(image, edge)
    if (inner is None or not .65 * radius <= inner[2] < .98 * radius
            or np.linalg.norm(inner[:2] - pin[:2]) > .35 * radius):
        return pin, audit
    return inner, dict(audit, applied=True, original_circle=pin.tolist(), inner_circle=inner.tolist())


def _predict(grey, illumination):
    grey = np.asarray(grey)
    packet = calibrated_prediction(grey, illumination)
    diagnostics = packet['diagnostics']
    layers = packet['layers']
    inner_audit = {'applied': False}
    if diagnostics.get('geometry_supported'):
        small, sx, sy = to_small(normalized_gray(grey))
        circle, inner_audit = refine_pin(small, diagnostics['corrected'][1])
        diagnostics['cyan_inner_rim'] = inner_audit
        if inner_audit['applied']:
            layers['cyan'].mask = disk(grey.shape, sx, sy, circle)
            layers['cyan'].reason = '沿多方向由暗轉亮的內緣定位擊針粗區域'

    previous = [circle_from_mask(layers[k].mask) for k in ('red', 'cyan')]
    proposed, audit = select_geometry(thumbnail(grey), previous, inner_audit['applied'], grey.shape)
    diagnostics['photo_coarse_review'] = audit
    if proposed is not None:
        if not inner_audit['applied']:
            layers['cyan'].mask = paint(grey.shape, proposed[1])
            layers['cyan'].reason = '依反射原照與局部邊界定位擊針粗區域'
        layers['red'].mask = paint(grey.shape, proposed[0]) & ~layers['cyan'].mask
        layers['red'].reason = '依反射原照定位端面外緣並扣除本次擊針粗區域'
        for layer in ('red', 'cyan'):
            layers[layer].status = 'candidate'
            # The fitted contours carry no calibrated per-image probability.
            layers[layer].confidence = None
    return packet


def predict(grey, illumination='unknown'):
    source = normalized_gray(grey)
    frame = camera_frame(source)
    work, mapping = framed_image(source, frame)
    portrait = work.shape[1] < work.shape[0]
    if portrait:
        work = np.rot90(work)
    packet = _predict(work, illumination)
    update_single(work, packet)
    green = packet['layers']['green']
    if green.mask is not None and green.mask.any():
        audit = rim_response(work, green.mask, packet['layers']['cyan'].mask)
        packet['diagnostics']['greenRimReview'] = audit
        if audit.get('isolatedSpecularRim'):
            green.reason = '候選區的多個截面只見單道反光亮脊，需人工複核孔剪切痕'
    for layer in packet['layers'].values():
        if layer.mask is not None and portrait:
            layer.mask = np.rot90(layer.mask, -1)
        layer.mask = restore_frame(layer.mask, mapping, source.shape)
    packet['width'], packet['height'] = source.shape[::-1]
    packet['diagnostics']['photoAnalysisFrame'] = {
        'cameraRectangleRecovered': frame is not None,
        'rotationDegrees': float(np.degrees(frame[3])) if frame is not None else (90 if portrait else 0),
        'size': list(work.shape[::-1]),
    }
    return packet


def predict_paired(ring, side):
    circles, (sx, sy), diagnostics = estimate_paired(ring, side)
    if circles is None:
        return {'red': None, 'cyan': None, 'diagnostics': diagnostics}
    outer, inner = (disk(side.shape, sx, sy, c) for c in circles)
    # The source study defines an independent annular red ROI. Its historical
    # boundary is evaluated separately; only the displayed cyan estimate changes.
    red = outer & ~inner
    small, _, _ = to_small(normalized_gray(side))
    circle, audit = refine_pin(small, circles[1])
    diagnostics['cyan_inner_rim'] = audit
    if audit['applied']:
        inner = disk(side.shape, sx, sy, circle)
    return {'red': red, 'cyan': inner, 'diagnostics': diagnostics}
