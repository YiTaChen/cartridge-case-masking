"""Verify otherwise unassigned grayscale relief images with local shading evidence."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.special import expit

WEIGHTS = Path(__file__).with_name('relief_recovery_weights.npz')
MEASURED_WEIGHTS = Path(__file__).with_name('measured_relief_weights.npz')
TARGETS = ('ames_relief','relief_gray')


@lru_cache(maxsize=4)
def coordinates(side):
    j, i = np.mgrid[:side, :side].astype(np.float32)
    x, y = (i+.5)/side-.5, (j+.5)/side-.5
    radius = np.hypot(x,y)
    tiles = tuple((np.abs(x-a) <= .14) & (np.abs(y-b) <= .14)
                  for a in (-.30,0,.30) for b in (-.30,0,.30))
    return x, y, radius, tiles


def q(array, quantiles):
    ordered = np.sort(array, axis=None)
    indices = (len(ordered)-1) * np.asarray(quantiles)
    floor = indices.astype(int)
    ceil = np.minimum(floor+1,len(ordered)-1)
    return ordered[floor] + (ordered[ceil]-ordered[floor])*(indices-floor)


def relief_features(rgb):
    """Measure the whole frame and small neighborhoods without a fixed light direction."""
    gray = rgb.astype(np.float32) @ np.array([.299,.587,.114],np.float32)/255
    x, y, rad, tile_masks = coordinates(len(gray))
    a, b = q(gray,[.035,.965])
    contrast = max(b-a,.06)
    norm = np.clip((gray-a)/contrast,0,1)
    smooth = gaussian_filter(norm,.9)
    meso = gaussian_filter(norm,2.4)
    dy, dx = np.gradient(smooth)
    my, mx = np.gradient(meso)
    speed = np.hypot(dx,dy)
    speed2 = np.hypot(mx,my)
    narrow = np.abs(norm-smooth)
    medium = np.abs(smooth-meso)
    # The ratio is high on photographic or granular texture and low on broad slope lighting.
    grain = narrow/(.015+medium+speed)
    aa, bb = gaussian_filter(dx*dx,2.1), gaussian_filter(dy*dy,2.1)
    ab = gaussian_filter(dx*dy,2.1)
    coherence = np.hypot(aa-bb,2*ab)/(.00005+aa+bb)
    pulse = uniform_filter(norm*norm,7)-uniform_filter(norm,7)**2
    pulse = np.sqrt(np.maximum(0,pulse))
    radial = (dx*x+dy*y)/np.maximum(rad,.03)
    tangential = (dx*y-dy*x)/np.maximum(rad,.03)
    curvature = gaussian_filter(norm,1.5,order=(2,0))+gaussian_filter(norm,1.5,order=(0,2))
    # Useful distinctions include clipped near-black fields, textured gray material,
    # bright annuli and the lack or presence of a directed low-frequency gradient.
    obs = [a,b,gray.mean(),gray.std(),contrast]
    masks = (rad<1,rad<.21,(rad>=.21)&(rad<.36),(rad>=.36)&(rad<.48),rad>=.48)
    brightness_breaks = (.045,.11,.21,.32,.42,.52,.66,.81,.94)
    for region in masks:
        gray_region = gray[region]
        obs.extend([(gray_region<c).mean() for c in brightness_breaks])
        obs.extend(q(gray_region,[.04,.16,.33,.50,.67,.84,.96]))
        for band in (speed,speed2,narrow,medium,grain,coherence,pulse):
            value = band[region]
            obs.extend((value.mean(),*q(value,[.22,.60,.90])))
        r, t = radial[region], tangential[region]
        energy = np.abs(r).sum()+np.abs(t).sum()+.01
        obs.extend((np.abs(r).sum()/energy,r.sum()/energy,t.sum()/energy,
                    np.abs(curvature[region]).mean(),speed[region].mean()/(.002+speed2[region].mean())))

    # Inspect texture alongside median shading. Patches keep contributing after crop or rotation.
    for mat in (gray, speed, narrow, medium, coherence, pulse):
        values = np.asarray([mat[m].mean() for m in tile_masks])
        obs.extend(q(values,[0,.18,.5,.82,1]))
        obs.extend((values[4],values[4]-values.mean(),values.std()))
    for low, high in ((0,.12),(.12,.33),(.33,.61),(.61,.83),(.83,1.01)):
        use = (gray>=low)&(gray<high)
        obs.append(use.mean())
        for band in (narrow,speed,speed2,coherence,pulse):
            obs.append(band[use].mean() if use.any() else 0)

    return np.asarray(obs,dtype=np.float32)


@lru_cache(maxsize=1)
def fitted_models():
    with np.load(WEIGHTS,allow_pickle=False) as data:
        return {
            name: tuple(data[f'{name}_{key}'] for key in ('mu','sigma','weights','mix','floor'))
            for name in TARGETS
        }


def texture_scores(feature, fitted):
    mean, scale, coefficients, _, _ = fitted
    normalized = np.clip((feature-mean)/scale,-8,8)
    return normalized@coefficients[:-1]+coefficients[-1]


@lru_cache(maxsize=1)
def measured_model():
    with np.load(MEASURED_WEIGHTS, allow_pickle=False) as data:
        return tuple(data[key] for key in ('mean','scale','coefficients','minimum'))


def supports_measured_relief(rgb):
    """Check whether a single-render candidate is closer to the measured relief controls."""
    features = [relief_features(np.rot90(rgb, turn)) for turn in range(4)]
    models = fitted_models()
    scores = np.concatenate([
        np.mean([texture_scores(feature, models[name]) for feature in features], axis=0)
        for name in TARGETS
    ])
    mean, scale, coefficients, minimum = measured_model()
    vector = np.clip((scores-mean)/scale,-8,8)
    score = expit(vector@coefficients[:-1]+coefficients[-1])
    return score >= minimum


def supports_generic_relief(rgb, classes):
    """Verify relief when the raster classifier expects a different rendering style."""
    # A genuine colored height ramp uses a separate path. Some height displays
    # are monochrome, so monochrome pixels by themselves do not select relief.
    if (np.ptp(rgb, axis=2)>12).mean() > .04:
        return False
    # Require visible surface detail as well as broad shading. A smooth gradient
    # graphic can have a similar low-frequency profile without a measured texture.
    gray = rgb.astype(np.float32).mean(axis=2) / 255
    detail = np.abs(gray-gaussian_filter(gray,.8))
    if detail.mean() < .012:
        return False
    lower, median = np.quantile(uniform_filter(detail,5), [.25,.50])
    if lower < .40*median:
        return False
    model = fitted_models()
    candidate = classes.index('relief_gray')
    features = [relief_features(np.rot90(rgb, turn)) for turn in range(4)]
    for name in TARGETS:
        scores = np.stack([texture_scores(feature, model[name]) for feature in features])
        support = scores[:,candidate]
        alternative = np.max(np.delete(scores, candidate, axis=1), axis=1)
        margin = support-alternative
        if support.mean() < 2. or margin.mean() < .35 or np.count_nonzero(margin>0) < 3:
            return False
    return True


def suggest(rgb, prior, classes, original_generic_margin):
    """Recover an abstention with independent texture support and a compatible prior."""
    candidates = {classes[i] for i in np.argsort(-prior)[:2]}.intersection(TARGETS)
    if not candidates:
        return None
    feature = relief_features(rgb)
    supported = []
    for name in candidates:
        fitted = fitted_models()[name]
        mix, margin = fitted[-2:]
        score = texture_scores(feature, fitted)+mix*prior
        first, second = np.argsort(-score)[:2]
        if classes[first] == name and score[first]-score[second] >= margin:
            supported.append(name)
    if len(supported)!=1:
        return None
    name, = supported
    if prior[classes.index(name)] < 0:
        return None
    ames, generic = map(classes.index,TARGETS)
    if name=='relief_gray' and np.argmax(prior)==ames and prior[ames]-prior[generic] > original_generic_margin:
        return None
    return name
