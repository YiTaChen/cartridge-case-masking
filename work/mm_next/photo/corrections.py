"""Shared development and inference transformations in the 224-pixel analysis frame."""
from __future__ import annotations

import numpy as np


def numerical_correction(model, values):
    scale = np.asarray(model['scale'])
    normalized = (np.asarray(values) - model['center']) / scale
    features = np.r_[1, np.clip(normalized, -3, 3)]
    return float(np.clip(features @ np.asarray(model['beta']), -9, 5))


def radial_features(row, mode):
    if mode.startswith('median'):
        return []
    local = row['pin_features']
    global_light = row['features']
    if mode.startswith('ridge'):
        harmonics = local['pin_harmonics']
        return [local['pin_ratio'], local['pin_strength'], global_light['annular_luma'],
                np.linalg.norm(harmonics[1]), np.linalg.norm(harmonics[2])]
    if mode == 'profile':
        profile = local['pin_luma']
        return [local['pin_ratio'], global_light['annular_luma'], profile[9], profile[12],
                profile[16] - profile[12], profile[12] - profile[9]]
    raise ValueError(mode)


def locate_vector(row, which):
    local = row['pin_features']
    if isinstance(which, int):
        vector = np.asarray(local['pin_harmonics'][which])
    elif which == 'global':
        vector = np.array([row['features'][k] for k in ('gradient_x', 'gradient_y')])
    else:
        vector = np.asarray(local['pin_radial_harmonic'])
    minimum = 1e-12 if which == 'radial' else .025
    return vector / max(minimum, float(np.linalg.norm(vector)))


def correct(row, guide):
    mode = guide['mode']
    corrections = np.array([
        [model['median'] if 'median' in model else numerical_correction(model, radial_features(row, mode))
         for model in models]
        for models in guide['models']
    ])
    # A fixed pixel offset learned in camera coordinates has no direction on a
    # new photograph. Keep scalar calibration and only apply measured vectors.
    corrections[0, :2] = 0.
    if mode.endswith('_rot'):
        direction = locate_vector(row, guide['rot_feature'])
        transverse = np.array([-direction[1], direction[0]])
        along, across = corrections[1, :2]
        corrections[1, :2] = along * direction + across * transverse
    else:
        corrections[1, :2] = 0.
    return np.asarray(row['geometry']) + corrections
