"""An observed plateau around a complete deep impression on a cropped surface scan."""

import numpy as np
from PIL import Image
from scipy import ndimage as nd


def measured_patch(valid, xy_spacing):
    """Check the physical outer arc of the observed scan, including partial views.

    The fallback describes a primer-only measurement. Whole-head views may show
    a second surface and headstamp outside the primer. A cropped whole head can
    have a small area, so test the measured, non-frame outer curve as well.
    Spacing is in metres per sample as stored by X3P.
    """
    if xy_spacing is None or len(xy_spacing) != 2:
        return False
    dx, dy = np.abs(np.asarray(xy_spacing, dtype=float)) * 1000
    if not np.all(np.isfinite([dx, dy])) or min(dx, dy) <= 0:
        return False
    area = np.count_nonzero(valid) * dx * dy
    if not 1.5 <= 2 * np.sqrt(area / np.pi) <= 5.65:
        return False
    h, w = valid.shape
    step = max(1, round(max(h, w) / 300))
    sampled = np.asarray(valid[::step, ::step], bool)
    ids, count = nd.label(sampled)
    if not count:
        return False
    mass = np.bincount(ids.ravel())
    mass[0] = 0
    footprint = nd.binary_fill_holes(ids == mass.argmax())
    boundary = footprint & ~nd.binary_erosion(footprint)
    boundary[:2] = boundary[-2:] = False
    boundary[:, :2] = boundary[:, -2:] = False
    iy, ix = np.nonzero(boundary)
    if len(ix) < 30:
        return False
    x, y = ix * step * dx, iy * step * dy
    design = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    target = x * x + y * y
    use = np.ones(x.shape, bool)
    for _ in range(3):
        solution, _, rank, _ = np.linalg.lstsq(design[use], target[use], rcond=None)
        if rank != 3:
            return False
        cx, cy, c = solution
        rad = np.sqrt(max(0, c + cx * cx + cy * cy))
        distance = np.abs(np.hypot(y - cy, x - cx) - rad)
        use = distance <= max(0.04, np.quantile(distance, 0.72) * 1.6)
    occupied = np.unique(
        ((np.arctan2(y[use] - cy, x[use] - cx) % (2 * np.pi)) * (48 / (2 * np.pi))).astype(int)
    )
    return bool(
        1.55 <= 2 * rad <= 5.65
        and len(occupied) >= 18
        and np.median(distance) <= max(0.06, 0.09 * rad)
    )


def surface_measure(z, valid):
    if min(z.shape) < 80 or valid.sum() < 300:
        return None
    # Estimate scale from the footprint, so a padded rotation has the same physical filter scale.
    h, w = z.shape
    size = tuple(max(32, round(n * 300 / max(h, w))) for n in (h, w))

    def shrink(x):
        return np.asarray(
            Image.fromarray(x.astype('f')).resize(size[::-1], Image.Resampling.BILINEAR)
        )

    support = shrink(valid)
    sampled = support > 0.92
    if sampled.mean() > 0.985 or sampled.mean() < 0.18:
        return None
    small = shrink(np.where(valid, z, 0)) / np.maximum(support, 1e-5)
    labels, count = nd.label(sampled)
    masses = np.bincount(labels.ravel())
    masses[0] = 0
    if not count or masses.max() < 0.92 * sampled.sum():
        return None
    keep = labels == masses.argmax()
    y, x = np.indices(size, dtype='f')
    my, mx = nd.center_of_mass(keep)
    radius = np.sqrt(keep.sum() / np.pi)
    at = ((y - my) ** 2 + (x - mx) ** 2) ** 0.5 / radius
    # Plane fit on well-supported peripheral points, rejecting both curved edges and the basin.
    interior = nd.binary_erosion(keep, iterations=2)
    ring = interior & (at > 0.5) & (at < 0.91)
    if ring.sum() < 400:
        return None
    mat = np.stack([(y - my) / radius, (x - mx) / radius, np.ones(size)], -1)
    select = ring.copy()
    for _ in range(4):
        if select.sum() < 250:
            return None
        plane = mat @ np.linalg.lstsq(mat[select], small[select], rcond=None)[0]
        residual = small - plane
        med = np.median(residual[select])
        tolerance = np.percentile(abs(residual[select] - med), 70) * 1.5
        select = ring & (abs(residual - med) < max(tolerance, 1e-18))
    anchor = interior & (at < 0.65)
    if anchor.sum() < 50:
        return None
    depth = -np.percentile(residual[anchor], 5)
    upper = np.percentile(abs(residual[select]), 75)
    if depth <= max(10 * upper, 1e-5 * np.ptp(small[interior]), 1e-18):
        return None
    central = nd.gaussian_filter(np.where(keep, residual, 0), 1.0) < -0.50 * depth
    lab, ct = nd.label(central & keep)
    n = np.bincount(lab.ravel())
    n[0] = 0
    if not ct:
        return None
    hold = lab == n.argmax()
    cy, cx = nd.center_of_mass(hold)
    if np.hypot(cy - my, cx - mx) > 0.56 * radius or not 0.025 < hold.sum() / keep.sum() < 0.39:
        return None
    # Complete measured core and sufficient peripheral surface on each azimuth.
    if nd.binary_dilation(hold, iterations=4)[~keep].sum() > 0.04 * hold.sum():
        return None
    sectors = np.mod(np.arctan2(y - cy, x - cx), 2 * np.pi) / (2 * np.pi) * 36
    bins = sectors.astype(int) % 36
    flat = (abs(residual) < 0.15 * depth) & interior & (at > 0.36)
    angular = np.bincount(bins[flat], minlength=36)
    if (angular >= 8).sum() < 27:
        return None
    dist = nd.distance_transform_edt(np.pad(keep, 4, mode='edge'))[4:-4, 4:-4]
    return keep, residual / depth, dist / radius, hold


def rim_curves(measured):
    keep, residual, dist, core = measured
    center = nd.center_of_mass(core)
    radius = np.sqrt(keep.sum() / np.pi)
    angles = np.arange(192) * 2 * np.pi / 192
    radii = np.linspace(0, 1.5, 181)
    coords = (
        center[0] + np.sin(angles[:, None]) * radii[None, :] * radius,
        center[1] + np.cos(angles[:, None]) * radii[None, :] * radius,
    )
    observed = nd.map_coordinates(keep.astype('f'), coords, order=1, mode='constant') > 0.92
    rays = nd.map_coordinates(residual, coords, order=1, mode='nearest')
    samples = nd.gaussian_filter(rays, (2, 1.4), mode=('wrap', 'nearest'))
    slope = np.abs(np.gradient(samples, radii, axis=1))
    core_r = np.sqrt(core.sum() / np.pi) / radius
    outer = np.array([radii[np.flatnonzero(x)[-1]] if x.any() else 0.8 for x in observed])
    # Limit reference samples to actually captured outer surface on each radial line.
    band = (
        observed
        & (radii[None, :] > 0.76 * outer[:, None])
        & (radii[None, :] < 0.92 * outer[:, None])
        & (radii[None, :] > core_r + 0.14)
    )
    foot = np.array([np.median(line[b]) if b.any() else 0 for line, b in zip(samples, band)])
    return center, radius, radii, samples, slope, core_r, outer, foot, observed


def recover_plateau(height, valid, xy_spacing):
    """Return a measured annular analysis ROI when the native surface supports it."""
    z = np.asarray(height, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(z)
    if not measured_patch(valid, xy_spacing):
        return None
    measured = surface_measure(z, valid)
    if measured is None:
        return None
    keep, residual, dist, core = measured
    center, radius, radii, ys, slope, r_core, peripheral, flat, observed = rim_curves(measured)
    grad_limit, z_limit, trim = 0.45, 0.025, 0.055
    signal = ((slope > grad_limit) & (abs(ys - flat[:, None]) > z_limit)) | (
        abs(ys - flat[:, None]) > z_limit * 2.6
    )
    allowable = (
        observed
        & (radii[None, :] < np.minimum(0.76, peripheral - 0.11)[:, None])
        & (radii > r_core * 0.80)
    )
    candidates = signal & allowable
    boundary = np.array(
        [radii[np.flatnonzero(bits)[-1]] if bits.any() else r_core for bits in candidates]
    )
    boundary = nd.gaussian_filter1d(nd.median_filter(boundary, 9, mode='wrap'), 3, mode='wrap')
    if np.median(boundary) < r_core + 0.03 or np.median(boundary) > 0.76:
        return None
    yy, xx = np.indices(keep.shape)
    theta = (np.arctan2(yy - center[0], xx - center[1]) % (2 * np.pi)) * len(boundary) / (2 * np.pi)
    inside = np.interp(theta, np.arange(len(boundary)), boundary, period=len(boundary))
    m = keep & (dist >= trim) & (np.hypot(yy - center[0], xx - center[1]) / radius > inside)
    if not 0.27 < m.sum() / keep.sum() < 0.91:
        return None
    return np.asarray(Image.fromarray(m).resize(z.shape[::-1], Image.Resampling.NEAREST)) & valid
