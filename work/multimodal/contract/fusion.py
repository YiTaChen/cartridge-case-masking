"""Registered per-layer comparison and conservative, selectable fusion policies."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Blend:
    mask: np.ndarray
    decision: str
    agreement: float | None


STRUCTURE = np.ones((3, 3), dtype=np.uint8)
UNREADY = {'unassessed', 'not_supported', 'unsupported', 'unavailable'}
METHODS = ('edge_consensus','confirmed_only','local_extend','boundary_blend','source_only')


def score(pred, expected):
    a = np.count_nonzero(pred)
    b = np.count_nonzero(expected)
    shared = int(np.count_nonzero(pred & expected))
    return {'tp':shared, 'fp':int(a - shared), 'fn':int(b - shared), 'predicted':int(a), 'reference':int(b),
            'dice':2*shared/(a+b) if a+b else None,
            'iou':shared/(a+b-shared) if a+b-shared else None}


def overlap(a, b):
    return score(a,b)['dice']


def signed(mask):
    return ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)


def trusted_fragments(mask, overlap_mask, limit):
    labels, count = ndi.label(mask, STRUCTURE)
    if not count:
        return mask
    kept = np.flatnonzero(np.bincount(labels[overlap_mask], minlength=count+1) >= limit)
    kept = kept[kept != 0]
    return np.isin(labels,kept)


def fuse(primary, secondary, layer, method='edge_consensus', status='candidate', confidence=None):
    if method not in METHODS:
        raise ValueError(method)
    if layer == 'purple':
        return Blend(primary.copy(), 'independent-only', None)
    if status in UNREADY or not primary.any():
        return Blend(primary.copy(), 'insufficient-specialized-evidence', None)
    if secondary is None or not secondary.any():
        return Blend(primary.copy(), 'no-grayscale-confirmation', None)
    common = primary & secondary
    agreement = overlap(primary, secondary)
    if method == 'source_only':
        return Blend(primary.copy(), 'specialized-selected', agreement)
    thin = layer in ('green','drag')
    if agreement < (.31 if thin else .26):
        return Blend(primary.copy(), 'disagreement-review', agreement)
    if confidence is not None and confidence < .22:
        return Blend(primary.copy(), 'low-specialized-support', agreement)
    pixel = max(1, int(round(min(primary.shape) / 550)))
    if method == 'confirmed_only':
        return Blend(common,'confirmed-overlap',agreement)
    if method == 'boundary_blend':
        p = signed(primary)
        s = signed(secondary)
        # Smaller support radius on thin regions. Opposing boundaries cannot vote from afar.
        width = (3 if thin else 11)*pixel
        added = (.70*p + .30*np.clip(s,-width,width))>0
        selected = trusted_fragments(added,common,max(2,pixel))
        return Blend(selected if selected.any() else primary.copy(),'signed-boundary',agreement)
    if method == 'local_extend':
        radius = (2 if thin else 7)*pixel
        added = secondary & (ndi.distance_transform_edt(~primary) <= radius)
        return Blend(primary | added,'local-secondary-support',agreement)
    radius = (1 if thin else 4)*pixel
    proposed = secondary & (ndi.distance_transform_edt(~primary) <= radius)
    # Remove weak tips only if both masks overlap substantially. High-evidence primary can retain its tips.
    if not thin and agreement >= .68 and (confidence is None or confidence < .84):
        supported = primary & ((ndi.distance_transform_edt(~secondary) <= (4*pixel)) |
                               (ndi.distance_transform_edt(primary) > (2*pixel)))
    else:
        supported = primary
    trial = trusted_fragments(supported | proposed, common, max(2,pixel))
    if not trial.any():
        return Blend(primary.copy(), 'kept-specialized-components', agreement)
    return Blend(trial,'evidence-near-specialized-edge',agreement)
