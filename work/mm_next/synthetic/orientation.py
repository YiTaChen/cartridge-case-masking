"""Pool synthetic-mask evidence in the input frame, independent of its orientation."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .synthetic import grayscale


ANGLES = tuple(range(0, 360, 45))
MAX_WORK_SIDE = 192
DETAIL_LAYERS = {'synthetic_single': {'green', 'drag'}, 'synthetic_multilight': {'green'}}


class AnalysisGrid:
    """Isotropic working copy with a reversible rectangle inside its model grid."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        scale = min(MAX_WORK_SIDE / max(shape), 1.)
        self.height, self.width = (max(1, round(side * scale)) for side in shape)
        extent = max(self.height, self.width)
        if (extent - self.height) % 2 or (extent - self.width) % 2:
            # Preserve half-pixel centers. Interpolation absorbs at most one working pixel.
            self.height += (extent - self.height) % 2
            self.width += (extent - self.width) % 2
        self.top, self.left = (extent - self.height) // 2, (extent - self.width) // 2
        self.region = (slice(self.top, self.top + self.height), slice(self.left, self.left + self.width))
        self.valid = np.zeros((extent, extent), dtype=bool)
        self.valid[self.region] = True

    def working(self, image):
        source = grayscale(image)
        if source.shape != self.shape:
            raise ValueError('All aligned inputs must use the same source grid')
        reduced = np.asarray(Image.fromarray(source).resize((self.width, self.height), Image.Resampling.BILINEAR))
        return np.pad(reduced, ((self.top, self.top), (self.left, self.left)), mode='edge')

    def restore(self, plane):
        image = Image.fromarray(np.asarray(plane[self.region], dtype=np.float32))
        return np.asarray(image.resize(self.shape[::-1], Image.Resampling.BILINEAR))


def turn(plane, degrees, *, label=False, mode='reflect'):
    if degrees % 90 == 0:
        return np.rot90(plane, k=int(degrees // 90))
    return ndi.rotate(plane, degrees, reshape=False, order=0 if label else 1, mode=mode, prefilter=False)


def turned_lighting(metadata, degrees):
    if metadata is None:
        return None
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    lights = np.asarray(metadata['light_directions'], dtype=float)
    return {**metadata, 'light_directions':(lights @ rotation.T).tolist()}


def prepare_views(group, valid, ambient):
    """Keep opaque borders from being mistaken for an uncalibrated six-light capture."""
    stack = np.stack(group)
    dark = np.max(stack, axis=0) < ambient - .025
    white = np.min(stack, axis=0) > .995
    outside = ndi.binary_propagation(~valid, mask=dark | white | ~valid)
    # A square source may have an opaque frame but no explicit padding in the working grid.
    if valid.all():
        border = np.ones(valid.shape, bool)
        border[1:-1, 1:-1] = False
        outside = ndi.binary_propagation(border & (dark | white), mask=dark | white)
    observed = valid & ~outside
    if outside.any() and observed.any():
        nearest = ndi.distance_transform_edt(~observed, return_distances=False, return_indices=True)
        stack = stack[:, nearest[0], nearest[1]]
    return stack, observed


def predict_upload(image, mode, *, views=None, metadata=None, include_trial=False, angles=ANGLES):
    """Vote in source coordinates, ignoring padded or clipped pixels in each working view."""
    from . import predict

    if include_trial:
        from .single_local import predict as predict_trial
    grid = AnalysisGrid(grayscale(image).shape)
    display = grid.working(image)
    group = [grid.working(view) for view in views] if views is not None else None
    observed = grid.valid
    if group is not None:
        group, observed = prepare_views(group, observed, metadata.get('ambient', .28))
        display = group[metadata.get('display_index', 0)] if 'display_index' in metadata else display
    coverage = np.zeros(grid.valid.shape, dtype=np.uint8)
    totals = {}
    trial_diagnostics = []
    view_diagnostics = []
    detail = {}
    for angle in angles:
        rotated_light = turned_lighting(metadata, angle)
        rotated_views = [turn(view, angle) for view in group] if group is not None else None
        rotated_image = turn(display, angle)
        packet = predict(rotated_image, mode=mode, views=rotated_views, metadata=rotated_light)
        view_diagnostics.append(packet['diagnostics'])
        masks = packet['masks'].copy()
        if angle == 0:
            # Cross-angle voting can erase thin traces. These heads already score an
            # oriented response bank, and the input-frame results retained more detail.
            for key in DETAIL_LAYERS[mode]:
                detail[key] = grid.restore(np.asarray(masks[key], bool) & observed) >= .50
        if include_trial:
            trial = predict_trial(rotated_image)
            masks['experimental_drag'] = trial['mask']
            trial_diagnostics.append(trial['diagnostics'])
        support = turn(observed, angle, label=True, mode='constant')
        back = turn(support, -angle, label=True, mode='constant') & observed
        coverage += back
        for key, mask in masks.items():
            votes = turn(np.asarray(mask, bool) & support, -angle, label=True, mode='constant')
            if key not in totals:
                totals[key] = np.zeros(grid.valid.shape, dtype=np.uint8)
            totals[key] += votes & back
    if not view_diagnostics:
        raise ValueError('At least one analysis orientation is required')

    # The experimental blue path retains a stricter presence rule.
    consensus = {}
    for key, votes in totals.items():
        fraction = votes / np.maximum(coverage, 1)
        threshold = .55 if key == 'experimental_drag' else .50
        consensus[key] = grid.restore(fraction) >= threshold
    consensus.update(detail)
    diagnostics = dict(view_diagnostics[0], shape=list(grid.shape),
                       rotationConsensus={'passes':len(view_diagnostics),'analysisGrid':list(coverage.shape),
                                          'inputFrameDetailLayers':sorted(detail)})
    outcome = {'masks':consensus, 'status':{key:'candidate' if mask.any() else 'review'
                                          for key, mask in consensus.items()}, 'diagnostics':diagnostics}
    if include_trial:
        outcome['trial'] = consensus.pop('experimental_drag')
        outcome['trial_diagnostics'] = dict(
            trial_diagnostics[0],
            evidence=float(np.median([item['evidence'] for item in trial_diagnostics])),
            input_shape=list(grid.shape),
        )
        outcome['status'].pop('experimental_drag')
    return outcome
