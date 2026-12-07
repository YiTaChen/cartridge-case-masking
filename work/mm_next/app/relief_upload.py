"""Check uploaded single-view relief candidates against native-grid image evidence."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


ANGLES = np.linspace(0, 2 * np.pi, 96, endpoint=False)
COS = np.cos(ANGLES)[:, None]
SIN = np.sin(ANGLES)[:, None]


def _rays(image, x, y, radii):
    return ndi.map_coordinates(image, (y + SIN * radii, x + COS * radii), order=1, mode='nearest')


def _reduced(gray):
    height, width = gray.shape
    scale = min(1., 448 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    image = Image.fromarray(np.asarray(gray, dtype=np.float32))
    return np.asarray(image.resize(size, Image.Resampling.BILINEAR))


def _dark_basin(gray):
    """Find a dark interior bounded by a locally lighter wall in many directions."""
    g = _reduced(gray)
    h, w = g.shape
    short = min(w, h)
    if short < 64:
        return None
    # In a textured slope render, the darkest feature can be a directional
    # shadow on one wall. Use this intensity-based contour only on smooth views.
    fine_detail = np.abs(g - ndi.gaussian_filter(g, 1.3))
    if np.quantile(fine_detail, .90) > .012:
        return None
    yp, xp = np.ogrid[:h, :w]
    frame_distance = np.hypot(xp - (w - 1) / 2, yp - (h - 1) / 2) / short
    inner_frame = frame_distance < .37
    scale_levels = short * np.linspace(.10, .27, 10)
    blur = ndi.gaussian_filter(g, max(1., short * .009))
    best = None
    for radius in scale_levels:
        sharp = ndi.gaussian_filter(g, .32 * radius)
        background = ndi.gaussian_filter(g, .80 * radius)
        away_from_edges = (xp > radius * 1.4) & (yp > radius * 1.4) & (
            xp < w - 1 - radius * 1.4) & (yp < h - 1 - radius * 1.4)
        response = np.where(inner_frame & away_from_edges, background - sharp, -1.)
        score_order = (response == ndi.maximum_filter(response, size=max(3, round(radius * .55))))
        points = np.argwhere(score_order & (response > .05))
        points = sorted(points, key=lambda point: response[tuple(point)], reverse=True)[:3]
        for y, x in points:
            profile = _rays(blur, x, y, radius * np.array([.25, .48, .68, .83, 1., 1.15, 1.30, 1.42]))
            interior = np.median(profile[:, :3], axis=1)
            rim = np.max(profile[:, 4:], axis=1)
            difference = rim - interior
            support = np.mean(difference >= .095)
            if support < .70 or np.median(difference) < .12:
                continue
            # Avoid a strong edge off to one side or a rim several times the interior size.
            score = np.quantile(difference, .27) + .6 * np.median(difference) + .12 * response[y, x]
            first_rise = np.argmax(profile[:, 3:] >= (interior + .55 * difference)[:, None], axis=1)
            step_cost = np.mean(abs(first_rise - 1)) * .017
            score -= step_cost + .23 * frame_distance[y, x]
            if best is None or score > best[0]:
                best = float(score), int(x), int(y), float(radius), float(support)
    if best is None:
        return None
    score, x, y, radius, support = best
    distances = radius * np.linspace(.48, 1.52, 45)
    profile = _rays(blur, x, y, distances)
    inside = np.median(profile[:, :8], axis=1)
    peak_index = np.argmax(profile[:, 16:], axis=1) + 16
    peak = profile[np.arange(len(ANGLES)), peak_index]
    level = inside + .50 * (peak - inside)
    above = profile >= level[:, None]
    crossing = np.argmax(above & (np.arange(len(distances)) >= 12), axis=1)
    detected = (crossing > 12) & (peak - inside >= .07)
    if np.mean(detected) < .62:
        return None
    rad = np.interp(np.arange(len(ANGLES)), np.flatnonzero(detected), distances[crossing[detected]],
                    period=len(ANGLES))
    rad = ndi.gaussian_filter1d(ndi.median_filter(rad, size=5, mode='wrap'), 1.6, mode='wrap')
    if np.quantile(rad, .85) > 1.52 * np.quantile(rad, .15):
        return None
    angle = (np.arctan2(yp - y, xp - x) % (2 * np.pi)) * len(ANGLES) / (2 * np.pi)
    mask = np.hypot(yp - y, xp - x) <= np.interp(angle, np.arange(len(ANGLES)+1), np.r_[rad, rad[0]])
    native_mask = np.asarray(Image.fromarray(mask).resize(gray.shape[::-1], Image.Resampling.NEAREST))
    return {'mask':native_mask, 'center':[(x+.5)*gray.shape[1]/w-.5, (y+.5)*gray.shape[0]/h-.5],
            'fitRadius':float(np.median(rad)*min(gray.shape)/short), 'support':support, 'contrastScore':score}


def _frame(gray, cyan):
    g = _reduced(gray)
    mask = np.asarray(Image.fromarray(np.asarray(cyan, dtype=bool)).resize(g.shape[::-1], Image.Resampling.NEAREST))
    if not mask.any():
        return None
    y, x = ndi.center_of_mass(mask)
    radius = np.sqrt(mask.sum() / np.pi)
    py, px = np.ogrid[:g.shape[0], :g.shape[1]]
    radial = np.hypot(py - y, px - x)
    return g, mask, x, y, radius, radial


def _directional_wall(frame, shape):
    g, core, cx, cy, radius, radial = frame
    separation = ndi.distance_transform_edt(~core)
    wall = (~core) & (separation < .68 * radius) & (radial < 1.76 * radius)
    short = min(g.shape)
    residual = ndi.gaussian_filter(g, .64) - ndi.gaussian_filter(g, 1.8)
    dy, dx = np.gradient(residual)
    xx, yy, xy = [ndi.gaussian_filter(channel, 2.8) for channel in (dx*dx, dy*dy, dx*dy)]
    energy = np.sqrt(ndi.gaussian_filter(residual**2, 2.4))
    direction = xx - yy + 2j * xy
    coherence = abs(direction) / (xx + yy + 1.e-7)
    typical = np.quantile(energy[wall], .50) if wall.any() else 0
    visible = wall & (coherence > .60) & (energy >= max(.011, 1.15 * typical))
    if visible.sum() < .032 * radius**2:
        return None
    orientation = np.sum(direction[visible] / (abs(direction[visible]) + 1.e-7) * energy[visible])
    strength = abs(orientation) / (energy[visible].sum() + 1.e-7)
    if strength < .45:
        return None
    theta = np.angle(orientation) / 2
    y, x = np.indices(g.shape, dtype=np.float32)
    # Parallel ridges should recur transverse to their direction. A single
    # sharp brightness step or a smooth shading gradient contributes no repeat.
    axis = dx * np.cos(theta) + dy * np.sin(theta)
    delta = max(2.1, min(3.4, short / 72))
    profiles = np.stack([ndi.map_coordinates(
        axis, (y + j*delta*np.sin(theta), x + j*delta*np.cos(theta)), order=1, mode='nearest')
        for j in range(-3, 4)])
    sign_change = (profiles[:-1] * profiles[1:] < -1.2e-5).sum(axis=0)
    agrees = np.real(direction * np.exp(-2j * theta)) / (abs(direction) + 1.e-7) >= .55
    seed = visible & agrees & (sign_change >= 3)
    groups, count = ndi.label(ndi.binary_closing(seed, iterations=2) & wall, np.ones((3, 3)))
    if not count:
        return None
    keep = np.bincount(groups.ravel()) >= max(14, .035 * radius**2)
    keep[0] = False
    selected = keep[groups]
    if not selected.any():
        return None
    mask = np.asarray(Image.fromarray(selected).resize(shape[::-1], Image.Resampling.NEAREST))
    return {'mask':mask, 'directionalStrength':float(strength), 'pixelCount':int(mask.sum())}


def _annular_view(frame, red):
    g, _, cx, cy, radius, radial = frame
    red = np.asarray(Image.fromarray(np.asarray(red, dtype=bool)).resize(g.shape[::-1], Image.Resampling.NEAREST))
    if not red.any():
        return True
    extent = np.quantile(radial[red], .93)
    y, x = np.nonzero(red & (radial >= 1.2 * radius))
    bearings = np.mod(np.arctan2(y - cy, x - cx), 2 * np.pi)
    counts, _ = np.histogram(bearings, bins=24, range=(0, 2 * np.pi))
    angular_share = np.mean(counts >= max(3, red.sum() * .006))
    px = cx + COS[:, 0] * extent
    py = cy + SIN[:, 0] * extent
    out = np.mean((px < 1) | (py < 1) | (px >= g.shape[1] - 1) | (py >= g.shape[0] - 1))
    return out <= .19 or angular_share >= .72


def review_upload(route, gray, masks, statuses, confidence, scopes, diagnostics, *, review_annulus=True):
    """Check rendered relief proposals with a second view of the same full raster."""
    if diagnostics.get('fineCenterObservability') or min(gray.shape) < 64:
        return
    bas = _dark_basin(gray)
    changes = {}
    cyan = masks.get('cyan')
    if bas and bas['contrastScore'] >= .58:
        located = cyan is not None and cyan.any()
        agreement = 0.
        offset = None
        if located:
            cy, cx = ndi.center_of_mass(cyan)
            x, y = bas['center']
            offset = np.hypot(cx - x, cy - y) / bas['fitRadius']
            agreement = 2 * np.count_nonzero(cyan & bas['mask']) / (cyan.sum() + bas['mask'].sum())
        if not located or (agreement < .69 and offset > .34):
            cyan = bas['mask']
            masks['cyan'] = cyan
            statuses['cyan'] = 'candidate'
            confidence['cyan'] = None
            scopes['cyan'] = '依原圖凹區邊界重新定位'
            changes['cyan'] = {k:v for k,v in bas.items() if k != 'mask'} | {
                'previousOverlap': float(agreement), 'previousOffsetInRadii': offset}
            # The learned drag head relied on the displaced core. Treat the
            # independent two-flank test as corroboration before retaining it.
            blue = masks.get('drag')
            flank = diagnostics.get('projection_cues', {}).get('drag', {})
            if blue is not None and blue.any() and flank.get('reason'):
                masks['drag'] = np.zeros_like(cyan)
                statuses['drag'] = 'review'
                confidence['drag'] = None
                scopes['drag'] = '拖痕的連續雙側邊界證據不足，待複核'
                changes['drag'] = 'uncorroborated_after_cyan_relocation'
    if review_annulus and cyan is not None and cyan.any() and route == 'ames_relief':
        red = masks.get('red')
        if red is not None and red.any():
            frame = _frame(gray, cyan)
            if frame and not _annular_view(frame, red):
                masks['red'] = np.zeros_like(cyan)
                statuses['red'] = 'review'
                confidence['red'] = None
                scopes['red'] = '可見畫幅不足以核對端面分析環帶，待複核'
                changes['red'] = 'incomplete_annular_support'
                green = _directional_wall(frame, gray.shape)
                if green:
                    masks['green'] = green.pop('mask')
                    statuses['green'] = 'candidate'
                    confidence['green'] = None
                    scopes['green'] = '依原圖孔壁上反覆出現的方向紋理標示候選'
                    changes['green'] = green
    if changes:
        diagnostics['rectangularReliefReview'] = changes
