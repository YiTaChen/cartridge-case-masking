"""Ames analysis ROI with observed or sampled illumination bearings."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .partial_annulus import predict_partial_annulus
from .predictor import NOMINAL, SIZE, features, gradients, luma, render, resize, result, weights
from .route import coefficients, rim_harmonic
from multimodal.height.segment import measured_window

ANGLES = np.arange(0, 360, 45)
NOMINAL_BEARING = np.arctan2(NOMINAL[1], NOMINAL[0])
MIN_LIGHT_STRENGTH = .92


def rotate(field, degrees, mode='nearest'):
    return ndi.rotate(field, degrees, reshape=False, order=1, mode=mode, prefilter=False)


def rotate_probabilities(views, model):
    import torch

    frames, angles = [], []
    for grey, angle in views:
        frames.append(features(rotate(grey, angle)))
        angles.append(angle)
    net, checkpoint = weights(model)
    with torch.inference_mode():
        probabilities = net(torch.from_numpy(np.stack(frames))).sigmoid().numpy()[:, 0]
    cutoff = float(checkpoint['thresholds'][0])
    total = np.zeros((SIZE, SIZE), np.float32)
    weight = np.zeros_like(total)
    atomic_support = np.ones_like(total)
    for field, angle in zip(probabilities, angles):
        view_support = rotate(atomic_support, angle, 'constant')
        available = rotate(view_support, -angle, 'constant') >= .999
        total += rotate(field, -angle) * available
        weight += available
    return total / np.maximum(weight, 1), cutoff


def predict_height(z, valid=None, xy_spacing=None):
    grid = np.asarray(z)
    measured = np.isfinite(grid) if valid is None else np.asarray(valid, bool) & np.isfinite(grid)
    window = measured_window(measured)
    if window is None:
        output = _predict_height(grid, measured, xy_spacing)
    else:
        output = _predict_height(grid[window], measured[window], xy_spacing)
        mask = np.zeros(grid.shape, bool)
        mask[window] = output['red']
        output['red'] = mask
        output['diagnostics']['measured_window_yx'] = [[s.start, s.stop] for s in window]
    if not output['red'].any():
        from .annular_recovery import recover
        candidate = recover(grid, measured)
        if candidate is not None:
            output['red'] = candidate
            output['status'] = 'annular_breech_face_roi_candidate'
            output['confidence'] = None
            output['diagnostics']['previous_route'] = output['diagnostics']['route']
            output['diagnostics']['route'] = 'native_height_annular_plane'
    return output


def _predict_height(z, valid, xy_spacing):
    gx, gy, supported, measured = gradients(z, valid, xy_spacing)
    shape = np.asarray(z).shape
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    central = np.hypot(yy - (shape[0] - 1) / 2, xx - (shape[1] - 1) / 2) < .42 * min(shape)
    sample = central & supported
    if sample.sum() >= 40:
        x_spread = np.ptp(np.percentile(gx[sample], (5, 95)))
        y_spread = np.ptp(np.percentile(gy[sample], (5, 95)))
        typical = np.median(np.hypot(gx[sample], gy[sample]))
        if np.hypot(x_spread, y_spread) <= max(1.e-12, .06 * typical):
            return result(np.zeros((SIZE, SIZE), np.float32), .5, shape, 'height_planar_surface', measured)
    nominal = luma(render(gx, gy, supported))
    repaired = predict_partial_annulus(nominal, shape, measured)
    if repaired is not None:
        repaired['diagnostics']['light_direction_xy'] = list(NOMINAL)
        return repaired

    def views():
        for angle in ANGLES:
            bearing = NOMINAL_BEARING + np.deg2rad(angle)
            direction = (np.cos(bearing), np.sin(bearing))
            sample = nominal if not angle else luma(render(gx, gy, supported, direction))
            yield resize(sample, (SIZE, SIZE)), angle

    field, cutoff = rotate_probabilities(views(), 'nominal')
    value = result(field, cutoff, shape, 'height_full_circle_virtual_light', measured)
    value['diagnostics']['sampled_light_offsets_degrees'] = ANGLES.tolist()
    return value


def observed_light(grey):
    """Estimate the physical lighting direction without choosing a trace bearing."""
    mean, std, coefficient = coefficients()
    transformations = np.arange(4)
    rotated = np.stack([np.rot90(grey, turn) for turn in transformations])
    phase = ((rim_harmonic(rotated) - mean) / std) @ coefficient
    restored = (phase[:, 0] + 1j * phase[:, 1]) * np.exp(.5j * np.pi * transformations)
    average = np.mean(restored)
    return float(np.angle(average, deg=True)), float(abs(average))


def predict_relief(image):
    grey = luma(image)
    work = resize(grey, (SIZE, SIZE))
    smooth = ndi.gaussian_filter(work, 2)
    span = np.ptp(np.percentile(work, (1, 99)))
    coherence = np.std(smooth) / max(np.std(work), 1.e-8)
    local_contrast = np.std(smooth - ndi.gaussian_filter(smooth, 4))
    if span < .045 or coherence < .25 or local_contrast < .025 * span:
        return result(np.zeros_like(work), .5, grey.shape, 'relief_insufficient_structure')
    repaired = predict_partial_annulus(grey)
    if repaired is not None:
        return repaired
    angle, strength = observed_light(work)
    if strength >= MIN_LIGHT_STRENGTH:
        field, cutoff = rotate_probabilities(((work, angle),), 'nominal')
        output = result(field, cutoff, grey.shape, 'observed_light_aligned')
        if output['red'].any():
            output['diagnostics'].update(observed_light_phase_deg=angle, phase_strength=strength)
            return output

    field, cutoff = rotate_probabilities(((work, angle) for angle in ANGLES), 'multilight-trained')
    output = result(field, cutoff, grey.shape, 'relief_full_circle_consensus')
    output['diagnostics'].update(phase_strength=strength, analysis_rotations_degrees=ANGLES.tolist())
    return output
