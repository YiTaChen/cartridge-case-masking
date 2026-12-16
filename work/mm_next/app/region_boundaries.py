"""Conservative shared-edge adjustment of two existing 2-D regions.

No class inference. The inputs are a grayscale raster and two disjoint masks.
Sample the image along rays from a circular seed, and move only a shared
boundary. Distances in the profiles are percentages of the seed radius.
"""
from math import pi, sqrt

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates


def _support(delta, contrast, fraction):
    # A local highlight or a directional shadow is insufficient.
    votes = delta >= contrast
    sectors = votes.reshape(8, -1).mean(axis=1)
    if votes.mean() >= fraction and (sectors >= .5).sum() >= 6:
        return float(votes.mean())
    return None


def _edge(samples, inside):
    # samples[:, r] is the intensity at r percent of the input radius.
    m = np.median(samples, axis=0)
    # A bright ridge close to the seed may be enclosed by a much wider
    # dark band and a second rising edge. Require the band to be inside
    # the available partition all the way around, with a margin.
    limit = min(345, int(np.argmax(np.r_[~inside.all(axis=0), True])) - 6)
    if limit >= 230:
        ridge = m[95:146].max()
        floor = np.median(m[170:216])
        if ridge - floor >= 15 and floor < .7 * ridge:
            peak = 230 + int(np.argmax(m[230:limit+1] - m[205:limit-24]))
            high = samples[:, peak-5:peak+6].mean(axis=1)
            low = samples[:, peak-65:peak-25].mean(axis=1)
            support = _support(high - low, 12, .7)
            if support and m[peak] - m[peak-25] >= 20:
                # Take the dark side of the transition, not the peak.
                level = np.median(m[peak-65:peak-25]) + .08 * (m[peak] - floor)
                foot = np.flatnonzero(m[peak-45:peak] <= level)
                if foot.size:
                    end = peak - 45 + int(foot[-1])
                    valley = end - int(np.argmin(m[peak-60:end+1][::-1]))
                    # Split the uncertainty interval between the trough
                    # and the last dark sample to avoid crossing glare.
                    return (valley + end) / 2, support, 'enclosing_edge'

    # A broad, closed bright band can straddle the initial boundary.
    # Only pull back to the foot when the seed cuts through the transition
    # on some rays, and the band is supported on almost every ray.
    if limit >= 150:
        peak = 95 + int(np.argmax(m[95:136]))
        floor = np.median(m[80:90])
        rise = m[peak] - floor
        if peak >= 117 and rise >= 30:
            low = np.median(samples[:, 80:90], axis=1)
            high = np.median(samples[:, 108:120], axis=1)
            near = np.median(samples[:, 96:103], axis=1)
            support = _support(high - low, 15, .9)
            partial = float(np.mean(near - low >= 8))
            if support and .45 <= partial < .9:
                half = floor + .5 * rise
                left = np.flatnonzero(m[85:peak] <= half)
                right = np.flatnonzero(m[peak:151] <= half)
                foot = np.flatnonzero(m[85:peak] <= floor + .08 * rise)
                if left.size and right.size and foot.size:
                    width = peak + right[0] - (85 + left[-1])
                    start = 85 + int(foot[-1])
                    if 15 <= width <= 35 and 90 <= start <= 97 and 85 + left[-1] >= 100:
                        return start, support, 'broad_ridge'

    # If the seed ends inside an essentially flat patch, advance partway
    # to a sustained rise. Leave gradual transitions alone.
    if limit >= 140 and np.ptp(m[80:111]) <= 4:
        low = np.median(samples[:, 80:101], axis=1)
        high = np.median(samples[:, 120:141], axis=1)
        support = _support(high - low, 10, .6)
        floor = np.median(m[80:101])
        step = np.median(m[120:141]) - floor
        if support and step >= 12:
            crossing = np.flatnonzero(m[101:141] > floor + .15 * step)
            if crossing.size and 10 <= crossing[0] <= 25:
                return 100 + .5 * int(crossing[0]), support, 'flat_margin'
    return None


def refine_partition(gray, inner, outer):
    """Return (inner, outer, diagnostics or None) without mutating inputs."""
    keep = inner, outer, None
    if (not all(isinstance(a, np.ndarray) and a.ndim == 2 for a in (gray, inner, outer))
            or inner.shape != gray.shape or outer.shape != gray.shape
            or gray.dtype != np.uint8 or inner.dtype != bool or outer.dtype != bool
            or not inner.any() or not outer.any() or (inner & outer).any()):
        return keep
    height, width = gray.shape
    counts = inner.sum(axis=0)
    area = int(counts.sum())
    r = sqrt(area / pi)
    if r < 24:
        return keep
    x = float(counts @ np.arange(width)) / area
    y = float(inner.sum(axis=1) @ np.arange(height)) / area
    # Reject noncircular or clipped inputs. Preserve the original union
    # exactly, including holes, and never overwrite other layers.
    theta = np.arange(128)[:, None] * (2 * pi / 128)
    distances = r * .01 * np.arange(351)
    coords = (y + np.sin(theta) * distances, x + np.cos(theta) * distances)
    seed = map_coordinates(inner, coords, order=0)
    if not seed[:, :96].all() or seed[:, 105:].any():
        return keep
    union = inner | outer
    inside = map_coordinates(union, coords, order=0)
    values = map_coordinates(gray, coords, order=1, output=np.float32)
    edge = _edge(gaussian_filter1d(values, 2, axis=1), inside)
    if edge is None:
        return keep
    percent, support, reason = edge
    radius = r * percent / 100
    yy, xx = np.ogrid[:height, :width]
    disk = (xx - x)**2 + (yy - y)**2 <= radius**2
    if (disk & ~union).any():
        return keep
    changed = int(np.count_nonzero(disk ^ inner))
    if not changed or not (union & ~disk).any():
        return keep
    return disk, union & ~disk, {
        'method': reason, 'center': [x, y], 'radiusBefore': r,
        'radiusAfter': radius, 'angularSupport': support, 'movedPixels': changed,
    }
