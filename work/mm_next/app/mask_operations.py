"""Apply native-pixel mask patches without a browser or a prediction rerun."""

from __future__ import annotations

from base64 import b64decode
from binascii import Error as Base64Error
from collections import defaultdict
from io import BytesIO
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from mm_next.app.inputs import IMAGE_PIXELS
from mm_next.app.mask_store import KEYS, binary_image, png

MAX_OPERATIONS = 64
MAX_POINTS_PER_SHAPE = 512
MAX_POINTS = 4096
MAX_COORDINATE = 16_000_000
MAX_RASTER_WORK = 200_000_000
MAX_MASK_BASE64 = 32 * 1024 * 1024


def _integer(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{label} 須為 {minimum:,} 至 {maximum:,} 的整數。')
    return value


def _integers(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f'{label} 須為含 {length} 個整數的陣列。')
    return tuple(_integer(v, -MAX_COORDINATE, MAX_COORDINATE, label) for v in value)


def _points(value, minimum):
    if not isinstance(value, list) or not minimum <= len(value) <= MAX_POINTS_PER_SHAPE:
        raise ValueError(f'points 須有 {minimum} 至 {MAX_POINTS_PER_SHAPE} 個座標。')
    return [_integers(point, 2, 'point') for point in value]


def _clip(box, size):
    left, top, right, bottom = box
    return max(0, left), max(0, top), min(size[0], right), min(size[1], bottom)


def _bounds(points, pad=0):
    xs, ys = zip(*points)
    return min(xs)-pad, min(ys)-pad, max(xs)+pad+1, max(ys)+pad+1


def _area(box):
    left, top, right, bottom = box
    return max(right-left, 0) * max(bottom-top, 0)


def _shape(value, size):
    if not isinstance(value, dict):
        raise ValueError('shape 須為物件。')
    kind = value.get('type')
    if kind == 'rectangle' and value.keys() == {'type', 'bounds'}:
        bounds = _integers(value['bounds'], 4, 'bounds')
        if not bounds[0] < bounds[2] or not bounds[1] < bounds[3]:
            raise ValueError('矩形的右界與下界須大於左界與上界。')
        box = _clip(bounds, size)
        return kind, box, 0, _area(box)
    if kind == 'polygon' and value.keys() == {'type', 'points'}:
        points = _points(value['points'], 3)
        if len(set(points)) < 3:
            raise ValueError('多邊形至少需要三個不同的點。')
        box = _clip(_bounds(points), size)
        cost = _area(box)
        if cost:
            cost += (box[3] - box[1]) * len(points)
        return kind, (points, box), len(points), cost
    if kind == 'circle' and value.keys() == {'type', 'center', 'radius'}:
        center = _integers(value['center'], 2, 'center')
        radius = _integer(value['radius'], 1, MAX_COORDINATE, 'radius')
        box = _clip(_bounds((center,), radius), size)
        return kind, (center, radius, box), 0, _area(box)
    if kind == 'stroke' and value.keys() == {'type', 'points', 'width'}:
        points = _points(value['points'], 1)
        width = _integer(value['width'], 1, MAX_COORDINATE, 'width')
        pairs = list(pairwise(points)) or [(points[0], points[0])]
        segments = [(start, end, _clip(_bounds((start, end), (width+1)//2), size))
                    for start, end in pairs]
        return kind, (segments, width), len(points), sum(_area(box) for _, _, box in segments)
    raise ValueError('shape 須為指定欄位的 rectangle、polygon、circle 或 stroke。')


def _prepare(operations, size):
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_OPERATIONS:
        raise ValueError(f'operations 須有 1 至 {MAX_OPERATIONS} 筆操作。')
    grouped = defaultdict(list)
    points = work = 0
    for item in operations:
        if not isinstance(item, dict):
            raise ValueError('每筆 operations 須為物件。')
        layer, operation = item.get('layer'), item.get('op')
        if layer not in KEYS or operation not in ('add','remove','replace','reset'):
            raise ValueError('layer 或 op 無效。')
        keys = set(item)
        kind = descriptor = None
        if operation == 'reset':
            if keys != {'layer','op'}:
                raise ValueError('reset 僅需 layer 與 op。')
            work += size[0] * size[1]
        elif keys == {'layer','op','shape'}:
            kind, descriptor, vertices, cost = _shape(item['shape'], size)
            points += vertices
            work += cost
        elif keys == {'layer','op','pngBase64'}:
            kind, descriptor = 'png', item['pngBase64']
            if not isinstance(descriptor, str) or not 0 < len(descriptor) <= MAX_MASK_BASE64:
                raise ValueError('pngBase64 須為非空且在大小上限內的 Base64 PNG。')
            work += size[0] * size[1]
        else:
            raise ValueError('操作須提供 shape 或 pngBase64 其中一項。')
        if operation == 'replace':
            work += size[0] * size[1]
        if points > MAX_POINTS or work > MAX_RASTER_WORK:
            raise ValueError('操作範圍過大，請分成較小的批次。')
        grouped[layer].append((operation, kind, descriptor))
    return grouped


def _read_edit_png(value, size):
    try:
        raw = b64decode(value, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.format != 'PNG' or image.size != size or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('遮罩須為單張 PNG，且像素尺寸與原圖相同。')
            if image.mode in ('1', 'L') and 'transparency' not in image.info:
                data = np.asarray(image.convert('L'))
            else:
                channels = np.asarray(image.convert('RGBA'))
                data = channels[:,:,0]
                if (np.any(channels[:,:,3] != 255) or np.any(channels[:,:,1] != data)
                        or np.any(channels[:,:,2] != data)):
                    raise ValueError('遮罩 PNG 像素須為不透明的純黑或純白。')
            if np.any((data != 0) & (data != 255)):
                raise ValueError('遮罩 PNG 像素須為純黑或純白。')
            return data > 0
    except (Base64Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('無法讀取 pngBase64 遮罩。') from exc


def _pixel_patches(mask, box, contains, value):
    left, top, right, bottom = box
    for x in range(left, right, 1024):
        x_end = min(right, x+1024)
        columns = np.arange(x, x_end, dtype='float64')[None,:]
        for y in range(top, bottom, 256):
            y_end = min(bottom, y+256)
            rows = np.arange(y, y_end, dtype='float64')[:,None]
            mask[y:y_end,x:x_end][contains(columns, rows)] = value


def _apply_span(mask, box, start, end, width, value):
    dx, dy = end[0]-start[0], end[1]-start[1]
    norm = dx*dx + dy*dy
    radius_squared = (width/2)**2
    def contains(x, y):
        x, y = x-start[0], y-start[1]
        if not norm:
            return x*x + y*y < radius_squared
        projection = np.clip((x*dx+y*dy)/norm, 0, 1)
        return (x-projection*dx)**2 + (y-projection*dy)**2 < radius_squared
    _pixel_patches(mask, box, contains, value)


def _apply_shape(mask, kind, data, value):
    if kind == 'rectangle':
        left, top, right, bottom = data
        if _area(data):
            mask[top:bottom,left:right] = value
    elif kind == 'polygon':
        points, box = data
        left, top, right, bottom = box
        if _area(box):
            fill = Image.new('1', (right-left,bottom-top))
            ImageDraw.Draw(fill).polygon([(x-left,y-top) for x,y in points], fill=1)
            mask[top:bottom,left:right][np.asarray(fill)] = value
    elif kind == 'circle':
        center, radius, box = data
        if _area(box):
            _pixel_patches(mask, box, lambda x,y:(x-center[0])**2+(y-center[1])**2<=radius**2, value)
    else:
        segments, width = data
        for start, end, box in segments:
            if _area(box):
                _apply_span(mask, box, start, end, width, value)


def _pixels(blob, size):
    if blob is None:
        return np.zeros((size[1], size[0]), dtype=bool)
    return np.asarray(binary_image(blob,size)) > 0


def _delta_stats(layer, before, after, present_before, present_after):
    delta = before ^ after
    changed = int(np.count_nonzero(delta))
    previous = int(np.count_nonzero(before))
    current = int(np.count_nonzero(after))
    added = (changed + current - previous) // 2
    bounds = None
    if changed:
        xs = np.flatnonzero(delta.any(axis=0))
        ys = np.flatnonzero(delta.any(axis=1))
        bounds = [int(xs[0]),int(ys[0]),int(xs[-1])+1,int(ys[-1])+1]
    return dict(layer=layer,beforePixels=previous,afterPixels=current,addedPixels=added,
                removedPixels=changed-added,changedPixels=changed,bbox=bounds,
                beforePresent=present_before,afterPresent=present_after,
                changed=bool(changed or present_before != present_after))


def apply_operations(size, current, predicted, operations):
    """Return sparse overrides suitable for the existing stores and per-layer net changes.

    A null override clears edits and restores the prediction. Current and predicted maps
    distinguish a missing layer (None) from a present mask with zero foreground pixels.
    The input buffers are never mutated. All changes are computed before the caller commits.
    """
    size = tuple(size)
    if len(size) != 2 or any(type(d) is not int or d < 1 for d in size) or size[0]*size[1] > IMAGE_PIXELS:
        raise ValueError('原圖尺寸不在可編輯範圍內。')
    grouped = _prepare(operations, size)
    changes = {}
    stats = []
    for layer, instructions in grouped.items():
        requested = current.get(layer)
        baseline = predicted.get(layer)
        before = _pixels(requested, size)
        after = before.copy()
        explicit = requested is not None
        original = before if requested is baseline else None
        for operation, kind, descriptor in instructions:
            if operation == 'reset':
                if original is None:
                    original = _pixels(baseline, size)
                after[:] = original
                explicit = baseline is not None
                continue
            if operation == 'replace':
                after.fill(False)
                explicit = True
            value = operation != 'remove'
            if kind == 'png':
                after[_read_edit_png(descriptor, size)] = value
            else:
                _apply_shape(after, kind, descriptor, value)
        present = explicit or bool(after.any())
        summary = _delta_stats(layer, before, after, requested is not None, present)
        stats.append(summary)
        if summary['changed']:
            if original is None:
                original = _pixels(baseline,size)
            restore = present == (baseline is not None) and np.array_equal(after, original)
            changes[layer] = None if restore else png(Image.fromarray(after))
    return changes, stats
