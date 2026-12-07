"""Single-image region prediction for 9 mm reflectance microscopy photos."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform
from scipy.spatial import ConvexHull

from corrections import correct
from geometry import geometry, pin_features
from v1_photo import Layer, auxiliary, circles, save, to_small

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def coefficients():
    return json.loads((HERE / 'calibration.json').read_text())['coefficients']


def normalized_gray(grey):
    image = np.asarray(grey)
    if image.ndim != 2 or min(image.shape) < 64 or not np.isfinite(image).all():
        raise ValueError('Expected a finite 2D grayscale reflectance photograph, at least 64 pixels in both dimensions')
    if np.issubdtype(image.dtype, np.unsignedinteger):
        return image.astype('float32') / np.iinfo(image.dtype).max
    result = image.astype('float32')
    if result.min() < 0 or result.max() > 1:
        raise ValueError('Floating luminance must be in [0, 1]')
    return result


def camera_frame(image):
    """Recover a rotated camera rectangle only when a uniform matte is visible."""
    stride = max(1, round(max(image.shape) / 400))
    sample = image[::stride, ::stride]
    corner = sample[np.ix_([0, -1], [0, -1])]
    if np.ptp(corner) > 2 / 255:
        return None
    present = np.abs(sample - np.median(corner)) > 4 / 255
    rows = np.flatnonzero(present.any(axis=1))
    if len(rows) < .85 * len(sample) or not .30 < present.mean() < .95:
        return None
    first = present[rows].argmax(axis=1)
    last = present.shape[1] - 1 - present[rows, ::-1].argmax(axis=1)
    points = np.concatenate((np.column_stack((first, rows)), np.column_stack((last, rows))))
    if np.ptp(first) < 5 or np.ptp(last) < 5:
        return None
    hull = ConvexHull(points)
    edge = points[hull.vertices]
    directions = np.roll(edge, -1, axis=0) - edge
    angles = np.arctan2(directions[:, 1], directions[:, 0]) % (np.pi / 2)
    x = edge[:, 0, None]
    y = edge[:, 1, None]
    c, s = np.cos(angles), np.sin(angles)
    spans = [(x * c + y * s), (-x * s + y * c)]
    areas = np.ptp(spans[0], axis=0) * np.ptp(spans[1], axis=0)
    winner = int(np.argmin(areas))
    area = areas[winner]
    if hull.volume < .97 * area or area > .96 * sample.size:
        return None
    angle = angles[winner]
    if min(angle, np.pi / 2 - angle) < np.deg2rad(2):
        return None
    width, height = (np.ptp(axis[:, winner]) for axis in spans)
    if width < height:
        angle += np.pi / 2
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array(((c, -s), (s, c)))
    local = edge @ axes
    center = (local.min(axis=0) + local.max(axis=0)) / 2
    size = np.maximum(2, np.rint(np.ptp(local, axis=0) * stride).astype(int))
    return axes, axes @ center * stride, tuple(size[::-1]), angle


def framed_image(image, frame):
    """Sample a working copy in the camera frame; keep its inverse pixel mapping."""
    if frame is None:
        return image, None
    axes, center, shape, _ = frame
    offset = center - axes @ ((np.asarray(shape[::-1]) - 1) / 2)
    matrix = axes[::-1, ::-1]
    return affine_transform(image, matrix, offset[::-1], output_shape=shape, order=1), (axes, offset)


def restore_frame(mask, mapping, shape):
    if mask is None or mapping is None:
        return mask
    axes, offset = mapping
    matrix = axes.T[::-1, ::-1]
    return affine_transform(mask, matrix, -matrix @ offset[::-1], output_shape=shape, order=0)


def estimate(small, illumination):
    plate, pin, photo_features = geometry(small, illumination)
    if plate is None or pin is None:
        return None, {'geometry_supported': False}
    local = pin_features(small, pin, plate)
    row = {
        'geometry': [[item.x, item.y, item.radius] for item in (plate, pin)],
        'features': photo_features,
        'pin_features': local,
    }
    if illumination == 'ring':
        side_weight = 0.
    elif illumination == 'side':
        side_weight = 1.
    else:
        side_weight = float(np.clip((.259 - photo_features['brightness']) / .027, 0, 1))
    candidate = (1 - side_weight) * correct(row, coefficients()['ring']) + side_weight * correct(row, coefficients()['side'])
    a, b = candidate
    if min(a[2], b[2]) <= 0 or np.linalg.norm(a[:2] - b[:2]) + b[2] > .98 * a[2]:
        return None, {'geometry_supported': False}
    diag = dict(photo_features, pin_ratio=local['pin_ratio'], geometry_supported=True, side_weight=side_weight,
                uncorrected=[asdict(plate), asdict(pin)], corrected=candidate.tolist())
    return candidate, diag


def disk(shape, sx, sy, circle):
    height, width = shape
    center_x, center_y, radius = circle
    x = (np.arange(width) + .5) * sx - .5
    y = (np.arange(height) + .5) * sy - .5
    return (x[None, :] - center_x) ** 2 + (y[:, None] - center_y) ** 2 <= radius ** 2


def predict(grey, illumination='unknown'):
    """Accept normalized float or native unsigned 2D pixels. Return native-sized masks."""
    if illumination not in ('ring', 'side', 'unknown'):
        raise ValueError('illumination must be one of ring, side, unknown')
    image = normalized_gray(grey)
    small, sx, sy = to_small(image)
    candidate, diagnostics = estimate(small, illumination)
    plate, pin = circles(small, illumination)
    provisional, more = auxiliary(small, plate, pin, illumination)
    height, width = image.shape
    for layer in provisional.values():
        if layer.mask is not None:
            preview = Image.fromarray(layer.mask.astype('uint8'))
            layer.mask = np.asarray(preview.resize((width, height), Image.Resampling.NEAREST)) > 0
    layers = {
        'red': Layer(None, 'review', 0., '沒有足夠照片邊界定位端面 ROI'),
        'cyan': Layer(None, 'review', 0., '沒有足夠照片邊界定位擊針 ROI'),
        **provisional,
    }
    if candidate is not None:
        outer, inner = (disk(image.shape, sx, sy, p) for p in candidate)
        base = diagnostics['uncorrected']
        layers['red'] = Layer(outer & ~inner, 'candidate', float(min(1., .8*base[0]['coverage']+base[0]['strength'])),
                              '反射邊界與照明校準支持的端面環帶 ROI 代理')
        layers['cyan'] = Layer(inner, 'candidate', float(min(1., .8*base[1]['coverage']+base[1]['strength'])),
                               '中央反射邊界與照明校準支持的擊針 ROI 代理')
    return dict(width=width, height=height, layers=layers, diagnostics=dict(
        diagnostics, **more, illumination=illumination, scale=[sx, sy]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--illumination', choices=['ring', 'side', 'unknown'], default='unknown')
    args = parser.parse_args()
    with Image.open(args.input) as source:
        gray = np.asarray(source.convert('L'))
    save(predict(gray, args.illumination), args.output)


if __name__ == '__main__':
    main()
