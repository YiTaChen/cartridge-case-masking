"""Segment local tone and texture on a single 2-D display grid.

This module uses image pixels only. It never reads a case, model, annotation,
class name or a second view. Texture is independent of the two tone layers.
"""
from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from mm_next.app.inputs import IMAGE_FORMATS, IMAGE_PIXELS, MAX_UPLOAD


def _smooth(values, valid, sigma):
    """Normalized smoothing avoids spreading background into foreground."""
    def blur(a):
        if sigma < 2:
            return ndi.gaussian_filter(a, sigma, mode='reflect')
        # Three box filters approximate a Gaussian in linear time.
        width = max(3, 2 * round(sigma) + 1)
        for _ in range(3):
            a = ndi.uniform_filter(a, width, mode='reflect')
        return a

    if valid.all():
        return blur(values)
    num = blur(np.where(valid, values, np.float32(0)))
    weight = blur(valid.astype(np.float32))
    np.divide(num, np.maximum(weight, 1e-5), out=num)
    return num


def _select(signal, valid, high, area):
    """Grow only connected regions containing a clear contrast peak."""
    weak = (signal >= high * 0.72) & valid
    labels, count = ndi.label(weak, structure=np.ones((3, 3), dtype=bool))
    keep = np.bincount(labels.ravel(), minlength=count + 1) >= area
    peaks = np.zeros(count + 1, dtype=bool)
    peaks[labels[signal >= high]] = True
    keep &= peaks
    keep[0] = False
    return keep[labels]


def _tone_masks(y, valid, scale):
    fine = _smooth(y, valid, 0.82 * scale)
    lo, center, hi = np.percentile(fine[valid], (5, 50, 95))
    high = max(8., (hi - lo) * .25)
    delta = fine - _smooth(y, valid, max(3, min(y.shape) * 0.045))
    # A broad, smoothly shaded patch can have almost zero fine-scale contrast.
    coarse = fine - _smooth(y, valid, max(5, min(y.shape) * 0.16))
    coarse *= .68
    np.copyto(delta, coarse, where=np.abs(coarse) > np.abs(delta))
    del coarse
    area = max(6, round(8 * scale * scale))
    # Require either a tone offset from the image median or a local extremum.
    # A lone bright patch must not produce a dark halo on a uniform field.
    window = 2 * max(3, round(min(y.shape) * 0.045)) + 1
    results = {}
    for name, sign in (('dark', -1), ('bright', 1)):
        tone = fine * sign
        floor = ndi.grey_opening(np.where(valid, tone, np.float32(256)), size=(window, window))
        support = np.maximum(tone - sign * center, tone - floor)
        # Use each side of the observed tone range separately. Comparing to
        # theoretical black or white loses broad dim patches after resizing.
        room = center - lo if sign < 0 else hi - center
        # Apply the noise floor continuously so a rounding change near
        # eight gray levels cannot switch to an unrelated threshold.
        cutoff = max(8., min(high, .85 * room))
        results[name] = _select(np.minimum(delta * sign, support), valid, cutoff, area)
    return results


def _texture(y, valid, scale):
    # Dense fine-scale changes produce both signs in a small neighbourhood.
    # Use the weaker sign so a single bright or dark outlier cannot dominate.
    detail = _smooth(y, valid, .55 * scale) - _smooth(y, valid, 1.65 * scale)
    radius = 2.1 * scale
    positive = _smooth(np.clip(detail, 0, 18), valid, radius)
    negative = _smooth(np.clip(-detail, 0, 18), valid, radius)
    energy = np.minimum(positive, negative)
    base, upper = np.percentile(energy[valid], (50, 95))
    # A full field of repeated detail can have almost constant high energy.
    # In that case the median must not push the cutoff above the signal.
    high = max(2.8, min(1.55 * base, .92 * upper), .83 * upper)
    # Repeated changes of contrast distinguish texture from a single step.
    d = max(1, round(scale))
    reversals = np.zeros(y.shape, np.float32)
    for axis in (0, 1):
        x, v, count = (np.moveaxis(a, axis, 0) for a in (detail, valid, reversals))
        flip = (x[:-d] * x[d:] < -1) & v[:-d] & v[d:]
        count[:-d] += flip
        count[d:] += flip
    density = _smooth(reversals, valid, radius)
    # Even a high-contrast isolated edge has only one reversal along its
    # normal. Reject it independently of its brightness.
    energy[density < .50 * d / scale] = 0
    return _select(energy, valid, high, max(16, round(26 * scale * scale)))


def segment(image):
    """Return boolean masks at image size without forcing a minimum coverage."""
    gray = np.asarray(image.convert('L'))
    valid = np.ones(gray.shape, dtype=bool)
    if 'A' in image.getbands() or 'transparency' in image.info:
        valid = np.asarray(image.convert('RGBA').getchannel('A')) > 0
    # Remove uniform padding only when it dominates the perimeter. Interior
    # pixels of the identical value are retained unless connected to the edge.
    rim = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
    bins = np.bincount(rim, minlength=256)
    if valid.all() and bins.max() > .55 * rim.size:
        mode = int(bins.argmax())
        # Neutral padding can acquire a narrow antialiased fringe and small
        # islands of compression noise. Bridge those before the flood fill.
        neutral = 32 <= mode <= 223
        tolerance = 12 if neutral else 7
        flat = (gray >= mode - tolerance) & (gray <= mode + tolerance)
        if neutral:
            flat = ndi.minimum_filter(ndi.maximum_filter(flat, 3), 3)
        border = flat.copy()
        border[1:-1, 1:-1] = False
        inside = ~ndi.binary_propagation(border, mask=flat)
        if inside.mean() > .35 and gray[inside].std() > 5:
            if neutral:
                # Avoid selecting the interpolated seam as a texture band.
                inner = ndi.binary_erosion(inside, iterations=2, border_value=1)
                if inner.sum() >= .75 * inside.sum():
                    inside = inner
            valid = inside
        del flat, border, inside
    if not valid.any():
        return {k: np.zeros(gray.shape, dtype=bool) for k in ('dark','bright','texture')}
    scale = max(1., min(gray.shape) / 320.)
    y = gray.astype(np.float32)
    result = _tone_masks(y, valid, scale)
    result['texture'] = _texture(y, valid, scale)
    return result


def decode_image(data):
    if not 0 < len(data) <= MAX_UPLOAD:
        raise ValueError('請提供 35 MiB 以內的單張影像。')
    try:
        with Image.open(BytesIO(data), formats=sorted(IMAGE_FORMATS)) as im:
            if min(im.size) < 32 or im.width * im.height > IMAGE_PIXELS:
                raise ValueError('短邊至少 32 像素，總像素不可超過 16,000,000。')
            if getattr(im, 'n_frames', 1) != 1:
                raise ValueError('只接受單張影像。')
            return ImageOps.exif_transpose(im)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('無法讀取影像，請使用 PNG、JPEG、TIFF、WebP 或 BMP。') from exc


def encode_mask(mask):
    buf = BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format='PNG')
    return buf.getvalue()


def analyze_bytes(data):
    image = decode_image(data)
    layers = {
        key: dict(pngBase64=b64encode(encode_mask(mask)).decode('ascii'),
                  pixels=int(mask.sum()))
        for key, mask in segment(image).items()
    }
    return dict(width=image.width, height=image.height, layers=layers)
