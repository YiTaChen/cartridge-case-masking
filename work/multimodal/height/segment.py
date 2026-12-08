"""Provisional segmentation in the original scalar topography coordinate system."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError

LAYERS = ('red', 'cyan', 'green', 'drag', 'purple')
N_ANGLES = 144
ANGLE = np.arange(N_ANGLES) * (2 * np.pi / N_ANGLES)
SIN, COS = np.sin(ANGLE), np.cos(ANGLE)
CONN = np.ones((3, 3), bool)
WORK_SIZE = 376


def scale_mask(mask, native):
    yi = np.minimum(mask.shape[0] - 1, ((np.arange(native[0]) + .5) * mask.shape[0] / native[0]).astype(int))
    xi = np.minimum(mask.shape[1] - 1, ((np.arange(native[1]) + .5) * mask.shape[1] / native[1]).astype(int))
    return mask[np.ix_(yi, xi)]


def resample(image, valid, shape):
    ratio = tuple(dst / src for src, dst in zip(image.shape, shape))
    num = ndi.zoom(np.where(valid, image, 0), ratio, order=1)
    support = ndi.zoom(valid.astype(np.float32), ratio, order=1)
    keep = support >= .99
    return np.divide(num, np.maximum(support, 1e-5), dtype=np.float32), keep


def quiet_smoothed(image, valid):
    weight = ndi.gaussian_filter(valid.astype(np.float32), 1.2)
    value = ndi.gaussian_filter(np.where(valid, image, 0), 1.2)
    return np.divide(value, np.maximum(weight, 1e-4), dtype=np.float32)


def measured_frame(valid):
    """Recover the shorter side of rectangular scan support inside a padded canvas."""
    valid = np.asarray(valid, bool)
    if not .24 <= valid.mean() <= .88:
        return None
    stride = max(1, min(valid.shape) // 384)
    view = valid[::stride, ::stride]
    boundary = view & ~ndi.binary_erosion(view, border_value=0)
    points = np.column_stack(np.nonzero(boundary)) * stride
    if len(points) < 12:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    polygon = points[hull.vertices]
    edges = np.roll(polygon, -1, axis=0) - polygon
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    axis = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    other = np.stack((-axis[:, 1], axis[:, 0]), axis=1)
    first, second = polygon @ axis.T, polygon @ other.T
    width, height = np.ptp(first, axis=0), np.ptp(second, axis=0)
    areas = width * height
    best = np.argmin(areas)
    side = min(width[best], height[best]) + stride
    # A genuine rotated scan has four observable sides. Other missing regions
    # may support local cues but do not establish the original framing scale.
    if not .60 * min(valid.shape) <= side < .91 * min(valid.shape) or hull.volume < .94 * areas[best]:
        return None
    center = (np.min(first[:, best]) + np.max(first[:, best])) / 2 * axis[best]
    center += (np.min(second[:, best]) + np.max(second[:, best])) / 2 * other[best]
    return center, side


def measured_window(valid):
    """Return a centered internal working window and keep the original grid intact."""
    frame = measured_frame(valid)
    if frame is None:
        return None
    center, side = frame
    half = int(side / 2)
    y, x = np.rint(center).astype(int)
    return (slice(max(0, y - half), min(valid.shape[0], y + half)),
            slice(max(0, x - half), min(valid.shape[1], x + half)))


def sample(array, center, radius):
    yy = center[0] + SIN[:, None] * radius
    xx = center[1] + COS[:, None] * radius
    return ndi.map_coordinates(array, (yy, xx), order=1, mode='nearest', prefilter=False)


def polar(y, x, center):
    dy, dx = y - center[0], x - center[1]
    angle = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    ix = np.minimum(N_ANGLES - 1, (angle * N_ANGLES / (2 * np.pi)).astype(int))
    return np.hypot(dy, dx), ix


def first_region(mask, seed):
    ids, _ = ndi.label(mask, CONN)
    index = ids[tuple(seed)]
    return ids == index if index else np.zeros_like(mask)


def largest(mask):
    ids, n = ndi.label(mask, CONN)
    if n < 2:
        return mask
    mass = np.bincount(ids.ravel())
    mass[0] = 0
    return ids == mass.argmax()


def ring_edges(z, seen, center, side):
    radii = np.linspace(.16, .48, 96) * side
    rays = sample(z, center, radii)
    enough = sample(seen.astype(np.float32), center, radii) >= .97
    interior = (radii >= .23 * side) & (radii < .286 * side)
    search = radii >= .30 * side
    reliable = (enough[:, interior].mean(axis=1) > .90) & (enough[:, search].mean(axis=1) > .80)
    plateau = np.median(rays[:, interior], axis=1)
    trough_i = np.argmin(np.where(search & enough, rays, np.inf), axis=1)
    trough_z = rays[np.arange(N_ANGLES), trough_i]
    strength = plateau - trough_z
    good = reliable & (strength > .22) & (radii[trough_i] < .463 * side)
    return radii, rays, plateau, trough_i, strength, good


def fit_ring(z, seen, center, side):
    radii, _, _, trough, _, good = ring_edges(z, seen, center, side)
    if good.sum() >= .55 * N_ANGLES:
        yy = SIN[good] * radii[trough[good]]
        xx = COS[good] * radii[trough[good]]
        fit, *_ = np.linalg.lstsq(np.column_stack((2 * yy, 2 * xx, np.ones(len(yy)))), (yy * yy + xx * xx), rcond=None)
        if np.linalg.norm(fit[:2]) < .07 * side:
            center = center + fit[:2]
    radii, rays, plateau, trough, strength, good = ring_edges(z, seen, center, side)
    valley = radii[trough]
    if good.sum() < .66 * N_ANGLES or np.std(valley[good]) > .043 * side:
        return None, center, good.mean()
    # The roll-off starts before the deep surrounding groove. This uses height only.
    start = (radii[None, :] > np.maximum(.244 * side, valley[:, None] * .68))
    crossing = (rays < plateau[:, None] - .135 * strength[:, None]) & start
    crossing &= radii[None, :] <= valley[:, None]
    radii_out = radii[np.argmax(crossing, axis=1)]
    good &= crossing.any(axis=1)
    typical = np.median(radii_out[good])
    radii_out = np.where(good, np.clip(radii_out, typical - .027 * side, typical + .027 * side), typical)
    radii_out = ndi.gaussian_filter1d(radii_out, 6, mode='wrap')
    return radii_out, center, good.mean()


def central_pit(z, seen, radius, side):
    zone = seen & (radius <= .245 * side)
    reference = seen & (radius >= .22 * side) & (radius <= .285 * side)
    if zone.sum() < 100 or reference.sum() < 100:
        return None
    blurred = ndi.gaussian_filter(z, max(1.8, side * .012))
    seed = np.array(np.unravel_index(np.argmin(np.where(zone, blurred, np.inf)), z.shape))
    floor = float(blurred[tuple(seed)])
    plateau = float(np.median(z[reference]))
    depth = plateau - floor
    if depth < .20:
        return None
    r0, _ = polar(*np.ogrid[:z.shape[0], :z.shape[1]], seed)
    allowed = (r0 < .26 * side) & seen
    core = ndi.binary_fill_holes(first_region((z < floor + .64 * depth) & allowed, seed)) & seen
    pixels = int(core.sum())
    if pixels < .006 * side**2 or pixels > .135 * side**2:
        return None
    loose = first_region((z < floor + .89 * depth) & allowed, seed)
    cy, cx = ndi.center_of_mass(core)
    center = np.array((cy, cx))
    return core, loose, center, float(np.sqrt(pixels / np.pi)), float(depth)


def halo_boundary(z, center, core_radius, side):
    radius = np.linspace(max(.05 * side, core_radius * .8), min(.31 * side, core_radius * 2.5), 75)
    ray = sample(z, center, radius)
    last = np.median(ray[:, -10:], axis=1)
    peaks = np.argmax(ray, axis=1)
    peak = ray[np.arange(N_ANGLES), peaks]
    peak_radius = radius[peaks]
    good = (peak - last > .075) & (peak_radius < radius[-1] - .025 * side) & (peaks > 1)
    if good.mean() < .37:
        return np.full(N_ANGLES, max(core_radius * 1.60, .095 * side)), float(good.mean())
    height = last + (peak - last) * .24
    after = (np.arange(len(radius))[None, :] > peaks[:, None]) & (ray < height[:, None])
    crossing = radius[np.argmax(after, axis=1)]
    good &= after.any(axis=1)
    if not good.any():
        return np.full(N_ANGLES, core_radius * 1.60), 0.0
    typical = np.median(crossing[good])
    fitted = np.where(good, np.clip(crossing, typical - .025 * side, typical + .025 * side), typical)
    return ndi.gaussian_filter1d(fitted, 6, mode='wrap'), float(good.mean())


def blue_lobe(core, loose, radius, angles, core_radius):
    # A directional depression attached to the central basin supports a separate review candidate.
    maxima = np.zeros(N_ANGLES)
    np.maximum.at(maxima, angles[core], radius[core])
    baseline = ndi.gaussian_filter1d(maxima, 4, mode='wrap')
    reach = np.zeros(N_ANGLES)
    np.maximum.at(reach, angles[loose], radius[loose])
    extra = ndi.gaussian_filter1d(np.maximum(0, reach - baseline) / max(1, core_radius), 4, mode='wrap')
    peak = float(extra.max())
    center = int(np.argmax(extra))
    sweep = np.minimum((np.arange(N_ANGLES) - center) % N_ANGLES, (center - np.arange(N_ANGLES)) % N_ANGLES)
    selected = (extra >= max(.15, peak * .53)) & (sweep <= 22)
    support = float(selected.mean())
    contrast = peak / max(.055, float(np.median(extra)))
    mask = loose & ~core & selected[angles] & (radius > .80 * core_radius)
    mask = largest(ndi.binary_closing(mask, CONN))
    reliable = peak > .235 and contrast >= 1.75 and .026 < support < .25 and mask.sum() > .045 * core.sum()
    return mask if reliable else None, {'extension_relative_core_radius':peak, 'angular_arc_fraction':support, 'localization_ratio':contrast}


def green_structure(z, seen, core, radius, angle, halo):
    # Detect a local patch of coherent residual surface texture at the rim, after removing broad form.
    band = seen & ~core & (radius >= .76 * halo[angle]) & (radius <= 1.05 * halo[angle])
    if band.sum() < 100:
        return None, {'localized_texture_ratio':0.0, 'coherence':0.0}
    residual = z - ndi.gaussian_filter(z, 3.1)
    dy, dx = np.gradient(residual)
    smooth = lambda v: ndi.gaussian_filter(v, 2.1)
    a, b, c = smooth(dx * dx), smooth(dy * dy), smooth(dx * dy)
    energy = np.sqrt(a + b)
    coherence = np.sqrt((a - b)**2 + 4 * c**2) / np.maximum(a + b, 1e-8)
    striation = energy * np.maximum(0, coherence - .28)
    count = np.bincount(angle[band], minlength=N_ANGLES)
    score = np.bincount(angle[band], np.minimum(striation[band], np.quantile(striation[band], .97)), minlength=N_ANGLES)
    score = ndi.gaussian_filter1d(score / np.maximum(1, count), 2.5, mode='wrap')
    peak = float(score.max())
    local_ratio = peak / max(.0002, float(np.median(score)))
    dominant = int(np.argmax(score))
    difference = np.minimum((np.arange(N_ANGLES) - dominant) % N_ANGLES, (dominant - np.arange(N_ANGLES)) % N_ANGLES)
    arc = (score > peak * .55) & (difference <= 22)
    support = float(arc.mean())
    cut = max(.003, float(np.quantile(striation[band], .64)))
    candidate = band & arc[angle] & (striation > cut)
    coherent_strength = float(np.median(coherence[candidate])) if candidate.any() else 0.0
    reliable = .02 <= support <= .23 and peak > .004 and local_ratio > 1.85 and coherent_strength > .52
    return candidate if reliable else None, {'localized_texture_ratio':local_ratio, 'coherence':coherent_strength,
                                               'angular_arc_fraction':support}


def _predict_previous(image, valid=None):
    """Return same-grid masks, heuristic evidence scores, and per-layer statuses."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError('predict expects a 2-D scalar height field')
    finite = np.isfinite(image)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != image.shape:
            raise ValueError('validity shape differs from height shape')
        finite &= valid
    masks = {layer: np.zeros(image.shape, dtype=bool) for layer in LAYERS}
    statuses = {layer:'insufficient_native_evidence' for layer in LAYERS}
    statuses['purple'] = 'independent_identity_unvalidated'
    confidence = dict.fromkeys(LAYERS, 0.0)
    diagnostics = {'valid_fraction':float(finite.mean())}
    if min(image.shape) < 48 or finite.mean() < .24:
        return masks | {'statuses':statuses, 'confidence':confidence, 'diagnostics':diagnostics}
    stride = max(1, max(image.shape) / WORK_SIZE)
    shape = tuple(round(n / stride) for n in image.shape)
    reduced, seen = resample(image, finite, shape)
    lo, hi = np.percentile(reduced[seen], (8, 91))
    if hi <= lo:
        return masks | {'statuses':statuses, 'confidence':confidence, 'diagnostics':diagnostics}
    z = quiet_smoothed(np.clip((reduced - lo) / (hi - lo), -3, 3), seen)
    side = min(shape)
    y, x = np.ogrid[:shape[0], :shape[1]]
    default = (np.asarray(shape) - 1) / 2
    frame = measured_frame(seen)
    if frame is not None:
        default, side = frame
        diagnostics['measured_frame_short_side'] = float(side)
    outer, center, ring_support = fit_ring(z, seen, default, side)
    r, ring_angles = polar(y, x, center)
    diagnostics['annular_ray_support'] = float(ring_support)
    update = lambda mask: scale_mask(mask, image.shape) & finite
    pit = central_pit(z, seen, r, side)
    if pit:
        core, loose, pin, pin_radius, depth = pit
        masks['cyan'] = update(core)
        confidence['cyan'] = float(np.clip(.4 + .28 * depth, .4, .95))
        statuses['cyan'] = 'central_recess_candidate'
        pr, pa = polar(y, x, pin)
        halo, halo_support = halo_boundary(z, pin, pin_radius, side)
        diagnostics.update({'pit_centroid_yx_native':[float((p + .5) * n / s - .5) for p, n, s in zip(pin, image.shape, shape)],
                            'pit_depth_normalized':depth, 'halo_ray_support':halo_support,
                            'median_inner_roi_radius_work_px':float(np.median(halo))})
        if outer is not None:
            red = seen & (r < outer[ring_angles]) & (pr > halo[pa]) & ~core
            red = largest(red)
            if red.sum() > .035 * side**2:
                masks['red'] = update(red)
                confidence['red'] = float(np.clip(.45 + .34 * ring_support + .16 * halo_support, .4, .95))
                statuses['red'] = 'annular_breech_face_roi_candidate'
        shear, evidence = green_structure(z, seen, core, pr, pa, halo)
        diagnostics['green_evidence'] = evidence
        if shear is not None and shear.sum() >= 20:
            masks['green'] = update(shear)
            confidence['green'] = float(min(.69, .36 + .07 * evidence['localized_texture_ratio']))
            statuses['green'] = 'provisional_local_rim_striation'
        lobe, evidence = blue_lobe(core, loose, pr, pa, pin_radius)
        diagnostics['drag_evidence'] = evidence
        if lobe is not None:
            masks['drag'] = update(lobe)
            confidence['drag'] = float(min(.66, .35 + .12 * evidence['extension_relative_core_radius']))
            statuses['drag'] = 'provisional_directional_recess_lobe'
    return masks | {'statuses':statuses, 'confidence':confidence, 'diagnostics':diagnostics}


def predict(image, valid=None, xy_spacing=None):
    """Segment the native height grid and recover a measured face around an observable basin."""
    result = _predict_previous(image, valid)
    if result['red'].any():
        return result
    if __package__:
        from .face_recovery import recover_plateau
    else:
        from face_recovery import recover_plateau
    finite = np.isfinite(image) if valid is None else valid
    candidate = recover_plateau(image, finite, xy_spacing)
    if candidate is not None:
        result['red'] = candidate
        result['statuses']['red'] = 'annular_breech_face_roi_candidate'
        result['confidence']['red'] = None
        result['diagnostics']['red_method'] = 'measured_plateau_and_central_rim'
    return result


def main():
    """Export a single X3P file to an explicit directory."""
    import argparse
    import json
    from pathlib import Path
    from PIL import Image
    from x3p_io import height_gray, read_x3p

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x3p', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    height, valid, metadata = read_x3p(args.x3p)
    result = predict(height, valid, metadata['xy_spacing_metadata'])
    args.output.mkdir(parents=True, exist_ok=True)
    preview, percentiles = height_gray(height, valid)
    Image.fromarray(preview).save(args.output / 'height_gray.png')
    Image.fromarray(valid.astype(np.uint8) * 255).save(args.output / 'valid.png')
    for layer in LAYERS:
        Image.fromarray(result.pop(layer).astype(np.uint8) * 255).save(args.output / f'{layer}.png')
    report = {'file':str(args.x3p), 'metadata':metadata, 'display_percentiles_z':percentiles, **result}
    (args.output / 'evidence.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
