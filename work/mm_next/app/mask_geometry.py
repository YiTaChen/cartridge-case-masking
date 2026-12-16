"""Pixel overlap between two aligned binary masks, with explicit missing states."""

import numpy as np


def _pixels(mask, name):
    if mask is None:
        return None
    if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
            or mask.dtype != np.bool_):
        raise TypeError(f'{name} must be a boolean NumPy array or None')
    if mask.ndim != 2 or not mask.size:
        raise ValueError(f'{name} must have two nonzero dimensions')
    return int(np.count_nonzero(mask))


def compare(pred, ref):
    """Compare two 2-D boolean arrays, using None for an unavailable mask.

    The caller must establish that the inputs represent the same feature and
    coordinate system. No resampling is performed. Missing or mismatched masks
    retain their individual counts but have no overlap statistics. Two blank
    masks have zero difference pixels and undefined IoU and Dice.
    """
    p = _pixels(pred, 'pred')
    r = _pixels(ref, 'ref')
    result = dict(predictedPixels=p, referencePixels=r, common=None,
                  predictedOnly=None, referenceOnly=None, iou=None, dice=None)
    if p is None:
        result['status'] = 'neither' if r is None else 'noPrediction'
    elif r is None:
        result['status'] = 'noReference'
    elif pred.shape != ref.shape:
        result['status'] = 'differentShape'
    else:
        common = int(np.count_nonzero(pred & ref))
        result.update(common=common, predictedOnly=p - common, referenceOnly=r - common)
        if p + r:
            result.update(status='compared', iou=common / (p + r - common),
                          dice=2 * common / (p + r))
        else:
            result['status'] = 'bothEmpty'
    return result
