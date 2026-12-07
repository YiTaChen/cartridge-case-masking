"""Optional corroboration of side-lit ROI with a separately registered ring-lit photo."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from photo_model import camera_frame, disk, estimate, framed_image, normalized_gray, to_small


def descriptor(gray):
    axis_y, axis_x = np.gradient(gaussian_filter(gray, 1.25))
    norm = np.hypot(axis_x, axis_y)
    cap = max(.025, np.quantile(norm, .96))
    mag = np.sqrt(np.clip(norm / cap, 0, 1.0))
    # The phase descriptor ignores reversed light-dark contrast on a matched edge.
    denominator = norm ** 2 + 1e-5
    return np.stack((mag, mag * (axis_x ** 2 - axis_y ** 2) / denominator,
                        mag * 2 * axis_x * axis_y / denominator))


def normalized(x):
    v = x - x.mean(axis=1, keepdims=True)
    return v / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True))


def angular_signature(features, plate, angles):
    radial = np.linspace(.68, 1.19, 25)[:, None] * plate[2]
    x = plate[0] + radial * np.cos(angles)
    y = plate[1] + radial * np.sin(angles)
    magnitude, axis_x, axis_y = (map_coordinates(layer, (y, x), order=1)
                                  for layer in features)
    # Express doubled edge phase relative to the radial direction so that image
    # rotation only shifts columns. Remove evidence shared by a plain circle.
    c, s = np.cos(2 * angles), np.sin(2 * angles)
    signature = np.concatenate((magnitude, .5 * (axis_x * c + axis_y * s),
                                .5 * (axis_y * c - axis_x * s)))
    signature -= signature.mean(axis=1, keepdims=True)
    return signature / max(1e-6, float(np.linalg.norm(signature)))


def register(source, target, source_plate, target_plate):
    features_source, features_target = descriptor(source), descriptor(target)
    height, width = source.shape
    grid_y, grid_x = np.indices((height, width))
    u, v = grid_x - source_plate[0], grid_y - source_plate[1]
    distance = np.hypot(u, v)
    # Hold the pin out of alignment; use outer primer and matching annular surface.
    available = (distance > source_plate[2] * .68) & (distance < source_plate[2] * 1.22)
    available &= ((grid_x + grid_y) % 3 == 0)
    vectors = features_source[:, available]
    full_vectors = normalized(vectors)
    uv = np.array([u[available], v[available]])
    target_center = np.asarray(target_plate[:2])
    target_height, target_width = target.shape
    scale_guess = np.log(target_plate[2] / source_plate[2])
    scale_bounds = (min(scale_guess, 0.) - .055, max(scale_guess, 0.) + .055)

    def score(p):
        dx, dy, radians, log_scale = p
        c, s = np.cos(radians), np.sin(radians)
        rotate = np.exp(log_scale) * np.array([[c, -s], [s, c]])
        coords = (rotate @ uv) + (target_center + [dx, dy])[:, None]
        x, y = coords
        common = (x >= 0) & (x <= target_width - 1) & (y >= 0) & (y <= target_height - 1)
        coverage = float(common.mean())
        if coverage < .65:
            return -1.
        reference = full_vectors
        if coverage < 1.:
            coords = coords[:, common]
            reference = normalized(vectors[:, common])
        values = np.stack([map_coordinates(layer, coords[::-1], order=1, mode='constant', cval=0.)
                           for layer in features_target])
        # Undo the transform on target gradient directions before comparing them.
        phase_x, phase_y = values[1:].copy()
        c, s = np.cos(2 * radians), np.sin(2 * radians)
        values[1] = c * phase_x + s * phase_y
        values[2] = c * phase_y - s * phase_x
        agreement = (normalized(values) * reference).sum(axis=1)
        return float(.70 * agreement[0] + .15 * np.sum(agreement[1:]) - .18 * (1. - coverage))

    initial_score = score((0, 0, 0, 0))
    angles = np.arange(180) * (2 * np.pi / 180)
    source_sig = angular_signature(features_source, source_plate, angles)
    target_sig = angular_signature(features_target, target_plate, angles)
    spectrum = np.fft.rfft(target_sig, axis=1) * np.fft.rfft(source_sig, axis=1).conj()
    angular_scores = np.fft.irfft(spectrum.sum(axis=0), n=len(angles))
    peaks = np.flatnonzero((angular_scores >= np.roll(angular_scores, 1))
                          & (angular_scores >= np.roll(angular_scores, -1)))
    peaks = peaks[np.argsort(angular_scores[peaks])[::-1]]
    # Keep several distinct alignments so near-symmetry does not silently select
    # an angle. The zero-shift seed is only one of the hypotheses.
    guesses = [0.]
    for index in peaks:
        radians = (angles[index] + np.pi) % (2 * np.pi) - np.pi
        if all(abs(np.angle(np.exp(1j * (radians - guess)))) > .16 for guess in guesses):
            guesses.append(radians)
        if len(guesses) >= 5:
            break
    candidates = []
    for angle in guesses:
        seeds = [(x, y, angle, scale) for y in (-3, 0, 3) for x in (-3, 0, 3)
                 for scale in (scale_guess, 0.)]
        candidates.append(max(((score(seed), seed) for seed in seeds), key=lambda match: match[0]))
    candidates.sort(key=lambda match: match[0], reverse=True)
    matches = []
    for rank, (rough, seed) in enumerate(candidates):
        # Refine the competitive hypotheses; preserve the other scores as an
        # ambiguity check instead of favoring the upright candidate.
        if rank >= 2 and candidates[0][0] - rough > .12:
            matches.append((rough, seed))
            continue
        angle = seed[2]
        bounds = [(-8, 8), (-8, 8), (angle - .15, angle + .15), scale_bounds]
        result = minimize(lambda p: -score(p) + .0004 * float(p[0]**2 + p[1]**2),
                          x0=seed, bounds=bounds, method='Powell',
                          options={'maxiter': 16, 'xtol': .015, 'ftol': .0001})
        best = max((rough, seed), (score(result.x), result.x), key=lambda match: match[0])
        matches.append(best)
    agree, best = max(matches, key=lambda match: match[0])
    dx, dy, radians, log_scale = best
    c, s = np.cos(radians), np.sin(radians)
    stretch = np.exp(log_scale)
    transform = stretch * np.array([[c, -s], [s, c]])
    alternatives = [value for value, params in matches
                    if abs(np.angle(np.exp(1j * (params[2] - radians)))) > .16]
    margin = agree - max(alternatives, default=-1.)
    ok = (agree >= .35 and margin >= .028 and abs(dx) < 7 and abs(dy) < 7
          and np.linalg.norm([dx, dy]) <= 8)
    return transform, target_center + [dx, dy], {'registered': bool(ok), 'agreement': agree,
                 'initial_agreement': initial_score, 'orientation_margin': float(margin),
                 'rotation_deg': float((np.degrees(radians) + 180) % 360 - 180),
                 'translation': [float(dx), float(dy)], 'scale': float(stretch)}


def estimate_paired(ring, side):
    ring = normalized_gray(ring)
    side = normalized_gray(side)
    ring_frame, side_frame = camera_frame(ring), camera_frame(side)
    ring_work, _ = framed_image(ring, ring_frame)
    side_work, mapping = framed_image(side, side_frame)
    ring_small, _, _ = to_small(ring_work)
    side_small, sx, sy = to_small(side_work)
    source_sx, source_sy = sx, sy
    if mapping is not None:
        height, width = side.shape
        factor = min(1, 224 / min(side.shape))
        source_sx = round(width * factor) / width
        source_sy = round(height * factor) / height

    def in_source(circles):
        if mapping is None or circles is None:
            return circles
        axes, offset = mapping
        native = ((circles[:, :2] + .5) / [sx, sy] - .5) @ axes.T + offset
        centers = (native + .5) * [source_sx, source_sy] - .5
        radii = circles[:, 2] * np.sqrt(source_sx * source_sy / (sx * sy))
        return np.column_stack((centers, radii))

    ring_fit, _ = estimate(ring_small, 'ring')
    side_fit, _ = estimate(side_small, 'side')
    if ring_fit is None or side_fit is None:
        return in_source(side_fit), (source_sx, source_sy), {
            'registered': False, 'reason': 'missing single-view geometry'}
    transform, center, stats = register(ring_small, side_small, ring_fit[0], side_fit[0])
    ring_adjusted = []
    for c in ring_fit:
        xy = transform @ (c[:2] - ring_fit[0,:2]) + center
        ring_adjusted.append([*xy, c[2] * stats['scale']])
    ring_adjusted = np.array(ring_adjusted)
    delta= np.linalg.norm(ring_adjusted[1, :2]-side_fit[1, :2]) + abs(ring_adjusted[1,2]-side_fit[1,2])
    stats['pin_disagreement_px'] = float(delta)
    stats['projected_ring'] = in_source(ring_adjusted).tolist()
    stats['single_side'] = in_source(side_fit).tolist()
    ring_angle = np.degrees(ring_frame[3]) if ring_frame is not None else 0.
    side_angle = np.degrees(side_frame[3]) if side_frame is not None else 0.
    stats['rotation_deg'] = float((stats['rotation_deg'] + side_angle - ring_angle + 180) % 360 - 180)
    stats['cameraRectanglesRecovered'] = [ring_frame is not None, side_frame is not None]
    if not stats['registered'] or delta > .28 * side_fit[1, 2]:
        return in_source(side_fit), (source_sx, source_sy), dict(stats,pair_used=False)
    combined = side_fit.copy()
    # The side image still supplies the primer; the less shadow-sensitive ring bounds the pin.
    combined[1] = .30*side_fit[1]+.70*ring_adjusted[1]
    return in_source(combined), (source_sx, source_sy), dict(stats,pair_used=True)


def predict_paired(ring, side):
    """Return the optional registered side-view red/cyan ROI masks and audit diagnostics."""
    estimate, (sx,sy), status = estimate_paired(ring, side)
    if estimate is None:
        return {'red': None, 'cyan': None, 'diagnostics': status}
    outer, inner = (disk(side.shape, sx, sy, c) for c in estimate)
    return {'red': outer & ~inner, 'cyan': inner, 'diagnostics': status}
