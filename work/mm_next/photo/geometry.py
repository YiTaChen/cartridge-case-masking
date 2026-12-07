"""Candidate generation from radial edge contrast, using photos alone."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter
from v1_photo import DX, DY, center_candidates, contour, profiles, radial_fit


def geometry(gray, illumination):
    smooth = gaussian_filter(gray, 1.3)
    h, w = gray.shape
    scale = min(gray.shape)
    centers = center_candidates((w - 1) / 2, (h - 1) / 2, .169 * scale, .036 * scale)
    radius = np.arange(.267 * scale, .477 * scale, 1.2)
    large = radial_fit(smooth, centers, radius, 'plate', .345 * scale)
    if large is None:
        return None, None, {}
    _, x, y, rad, *_ = large
    centers = [(x + dx, y + dy) for dx in np.arange(-5, 6, 2) for dy in np.arange(-5, 6, 2)]
    radius = np.arange(max(.253 * scale, rad - 8), min(.49 * scale, rad + 8), .65)
    plate = contour(smooth, 'plate', radial_fit(smooth, centers, radius, 'plate', rad), 5)
    if plate is None or plate.strength < .045 or plate.coverage < .49:
        return None, None, {}

    # The raised outer shoulder can cast a shadow larger than the circular pin region.
    # These scale constraints exclude tiny reflections and keep pin within the primer.
    px, py, pr = plate.x, plate.y, plate.radius
    centers = center_candidates(px, py, .42 * pr, .10 * pr)
    radius = np.arange(max(.068 * scale, .29 * pr), min(.268 * scale, .63 * pr), .9)
    coarse_pin = radial_fit(smooth, centers, radius, 'pin', .45 * pr)
    pin = None
    if coarse_pin:
        _, x, y, r, *_ = coarse_pin
        centers = [(x + dx, y + dy) for dx in np.arange(-4, 5, 2) for dy in np.arange(-4, 5, 2)]
        fine = np.arange(max(.068 * scale, .28 * pr, r - 7), min(.28 * scale, r + 7), .60)
        pin = contour(smooth, 'pin', radial_fit(smooth, centers, fine, 'pin', r), 4)
    if pin is not None:
        contained = math.hypot(pin.x - plate.x, pin.y - plate.y) + pin.radius <= .96 * plate.radius
        if pin.strength < .043 or pin.coverage < .48 or not contained:
            pin = None

    # Cast-shadow direction uses long-baseline plate brightness, far outside the pin.
    annulus = profiles(smooth, px, py, np.linspace(.59 * pr, .88 * pr, 18))
    angular_luma = np.median(annulus, axis=0)
    gradient_x = 2 * float(np.mean(angular_luma * DX[0]))
    gradient_y = 2 * float(np.mean(angular_luma * DY[0]))
    directional_strength = math.hypot(gradient_x, gradient_y)
    return plate, pin, {
        'brightness': float(np.mean(gray)), 'annular_luma': float(np.median(annulus)),
        'gradient_x': gradient_x, 'gradient_y': gradient_y, 'directional_strength': directional_strength,
        'lighting_coverage': float(np.mean(angular_luma > .2)),
    }


def pin_features(gray, pin, plate):
    """Angular lighting cues plus local intensity gradients around the candidate."""
    smooth = gaussian_filter(gray, 1.25)
    values = profiles(smooth, pin.x, pin.y, np.arange(.45, 1.44, .04) * pin.radius)
    means = values.mean(axis=1)
    angles = [
        np.mean(values[r0:r1], axis=0)
        for r0, r1 in ((2, 10), (8, 14), (13, 17), (17, 22))
    ]
    harmonics = [
        [float(2 * np.mean(luma * DX[0])), float(2 * np.mean(luma * DY[0]))]
        for luma in angles
    ]
    edge = np.max(np.diff(values[8:19], axis=0), axis=0)
    strongest = np.argmax(np.diff(values[8:19], axis=0), axis=0)
    extra = {
        'pin_ratio': pin.radius/plate.radius,
        'pin_center_offset_x': (pin.x-plate.x)/plate.radius,
        'pin_center_offset_y': (pin.y-plate.y)/plate.radius,
        'pin_strength': pin.strength, 'pin_coverage': pin.coverage,
        'pin_luma': [float(a) for a in means],
        'pin_harmonics': harmonics,
        'pin_edge_harmonic': [float(2 * np.mean(edge * DX[0])),float(2 * np.mean(edge * DY[0]))],
        'pin_radial_harmonic': [float(2 * np.mean(strongest * DX[0])),float(2 * np.mean(strongest * DY[0]))],
    }
    return extra
