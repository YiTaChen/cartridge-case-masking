"""Native-grid aperture-shear shadow predictor for assignment grayscale images."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

DEFAULT_MODEL = Path(__file__).with_name('green.npz')
FEATURE_NAMES = (
    'luminance', 'smooth_luminance', 'local_mean', 'band_mean', 'residual', 'near_contrast',
    'far_contrast', 'local_variance', 'band_variance', 'local_roughness', 'band_roughness',
    'gradient_energy', 'coherence', 'radial_gradient', 'tangential_gradient', 'radial_coherence',
    'cyan_distance', 'center_distance', 'baseline_distance', 'baseline_soft', 'baseline_broad',
    'baseline_area_ratio', 'local_gray_rank', 'normalized_brightness',
)


def signed_distance(mask):
    if not np.any(mask):
        return np.full(mask.shape, -max(mask.shape), dtype=np.float32)
    if np.all(mask):
        return np.full(mask.shape, max(mask.shape), dtype=np.float32)
    return ndi.distance_transform_edt(mask).astype(np.float32) - ndi.distance_transform_edt(~mask).astype(np.float32)


def features(gray, cyan, prior):
    source = np.asarray(gray, dtype=np.uint8)
    if source.ndim != 2 or source.shape != cyan.shape or source.shape != prior.shape:
        raise ValueError('Expected a grayscale frame and co-registered binary masks')
    anatomy = np.asarray(cyan, dtype=bool)
    prior = np.asarray(prior, dtype=bool)
    rows, cols = np.nonzero(anatomy)
    if not len(rows):
        return None
    center_y, center_x = rows.mean(), cols.mean()
    radius = np.sqrt(rows.size / np.pi)
    if radius < 11:
        return None
    padding = int(np.ceil(radius * .69))
    y0, y1 = max(0, rows.min()-padding), min(source.shape[0], rows.max()+padding+1)
    x0, x1 = max(0, cols.min()-padding), min(source.shape[1], cols.max()+padding+1)
    box = np.s_[y0:y1, x0:x1]
    aperture = anatomy[box]
    previous = prior[box]
    s = np.sqrt(source[box].astype(np.float32) / 255.0)
    unit = max(0.45, radius / 83.0)

    def smooth(image, scale):
        return ndi.gaussian_filter(image, sigma=max(0.55, unit * scale), mode='nearest')

    cy = signed_distance(aperture) / radius
    previous_dist = np.clip(signed_distance(previous) / radius, -1., .65)
    interior_margin = -.22
    exterior_margin = .46
    search = (cy >= -exterior_margin) & (cy <= -interior_margin)
    search |= previous & (cy >= -.54) & (cy <= .27)
    if not search.any():
        return None

    light = smooth(s, .85)
    near = smooth(s, 2.5)
    mid = smooth(s, 5.0)
    far = smooth(s, 11.0)
    residual = s - light
    local_variance = np.sqrt(np.maximum(smooth(s*s, 2.5)-near*near, 0))
    band_variance = np.sqrt(np.maximum(smooth(s*s, 5.0)-mid*mid, 0))
    near_roughness = np.sqrt(smooth(residual * residual, 2.5))
    far_roughness = np.sqrt(smooth(residual * residual, 6.0))
    grad_y, grad_x = np.gradient(light)
    grad_y *= unit
    grad_x *= unit
    jxx, jyy, jxy = [smooth(component, 3.3) for component in (grad_x**2, grad_y**2, grad_x*grad_y)]
    gradient = np.sqrt(jxx+jyy)
    coherence = np.sqrt((jxx-jyy)**2+4*jxy*jxy) / (jxx+jyy+0.0002)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    yy = yy-center_y
    xx = xx-center_x
    radial_distance = np.hypot(xx, yy)
    safe = np.maximum(1., radial_distance)
    uy, ux = yy/safe, xx/safe
    radial_energy = jxx*ux*ux + 2*jxy*ux*uy + jyy*uy*uy
    radial_gradient = np.sqrt(np.maximum(0., radial_energy))
    tangential_gradient = np.sqrt(np.maximum(0., jxx+jyy-radial_energy))
    directionality = (2*radial_energy-jxx-jyy) / (jxx+jyy+0.0002)
    soft = smooth(previous.astype(np.float32), 2.2)
    broad = smooth(previous.astype(np.float32), 9)
    area_ratio = rows.size and float(previous.sum()/rows.size)
    contrast_band = s[search]
    lo, hi = np.percentile(contrast_band, [30, 90])
    relative = np.clip((s-lo)/max(.08, hi-lo), -.7, 2.0)
    measures = (
        s,light,near,mid,residual,light-near,near-far,local_variance,band_variance,near_roughness,far_roughness,
        gradient,coherence,radial_gradient,tangential_gradient,directionality,
        cy,radial_distance/radius,previous_dist,soft,broad,np.full(cy.shape,area_ratio,dtype=np.float32),relative,s-mid,
    )
    matrix = np.column_stack([measure[search] for measure in measures]).astype(np.float32)
    return box, search, matrix, radius


@lru_cache(maxsize=3)
def load_model(path=DEFAULT_MODEL):
    with np.load(path, allow_pickle=False) as model:
        return {name: model[name] for name in model.files}


def pixel_probability(matrix, model):
    summed = np.full(matrix.shape[0], float(model['intercept']), dtype=np.float32)
    for feature, split, left, right, is_leaf, value in zip(
            model['feature'],model['split'],model['left'],model['right'],model['leaf'],model['value']):
        positions=np.zeros(len(matrix),dtype=np.int32)
        active = np.arange(len(matrix),dtype=np.int32)
        while len(active):
            nodes = positions[active]
            need_split = ~is_leaf[nodes]
            if not np.any(need_split):
                break
            active = active[need_split]
            nodes = nodes[need_split]
            go_left = matrix[active,feature[nodes]] <= split[nodes]
            positions[active] = np.where(go_left,left[nodes],right[nodes])
        summed += value[positions]
    return np.reciprocal(1+np.exp(-summed))


def combine_scores(search, values, previous, radius, threshold, prior_weight, min_area_ratio):
    output=np.zeros(search.shape,dtype=np.float32)
    output[search] = values
    if prior_weight:
        softness = ndi.gaussian_filter(previous.astype(np.float32), max(.6, radius*.031), mode='nearest')
        output[search] = (1-prior_weight)*values + prior_weight*softness[search]
    output = ndi.gaussian_filter(output, max(.55, radius*.013), mode='constant')
    segmented = (output >= threshold)&search
    if not segmented.any():
        return segmented
    labels,_ = ndi.label(segmented, structure=np.ones((3,3)))
    sizes = np.bincount(labels.ravel())
    minimum = max(5, round(min_area_ratio * np.pi * radius**2))
    return segmented & (sizes[labels]>=minimum)


def predict(gray, cyan, baseline_green, *, model_path=DEFAULT_MODEL):
    """Return a native-size boolean mask for a source with an aligned cyan and baseline green mask."""
    anatomy = np.asarray(cyan,dtype=bool)
    previous = np.asarray(baseline_green,dtype=bool)
    feat=features(gray,anatomy,previous)
    if feat is None:
        return previous.copy()
    box, search, matrix, radius = feat
    model=load_model(Path(model_path).resolve())
    field=pixel_probability(matrix,model)
    threshold, prior_weight, minimum, *sector_weight=model['config']
    if sector_weight and sector_weight[0]:
        from .sector import band_score, mix_signals
        angular=band_score(gray,anatomy,previous,model,packet=feat)
        if angular is not None:
            field=mix_signals(field,angular,sector_weight[0])
    result = np.zeros(anatomy.shape,dtype=bool)
    result[box]=combine_scores(search,field,previous[box],radius,float(threshold),float(prior_weight),float(minimum))
    return result
