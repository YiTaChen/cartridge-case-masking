"""Classify the raster appearance used to select a cartridge-image workflow."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

WEIGHTS = Path(__file__).with_name('raster_type_weights.npz')
CROP_WEIGHTS = Path(__file__).with_name('raster_photo_crop_weights.npz')
SIDE = 112
CLASSES = ('assignment_gray', 'ames_relief', 'photo', 'synthetic_single',
           'height_palette', 'relief_gray', 'unknown')
REASONS = {
    'assignment_gray': '灰階亮環、暗色凹區與外圈紋理接近作業灰階範例。',
    'ames_relief': '明暗坡面、孔緣與背景紋理接近 Ames 浮雕渲染。',
    'photo': '表面反射、底火外圈與紋理接近反射顯微實拍。',
    'synthetic_single': '表面平滑度、灰階分布與紋理接近本專案已知的單張仿真。',
    'height_palette': '平坦高度面與邊緣分布接近高度顯示圖。',
    'relief_gray': '表面有方向性的陰影與立體邊緣，接近一般浮雕範例。',
}
Y, X = np.mgrid[:SIDE, :SIDE].astype(np.float32)
X = (X - (SIDE - 1) / 2) / (SIDE / 2)
Y = (Y - (SIDE - 1) / 2) / (SIDE / 2)
R = np.hypot(X, Y)
RINGS = tuple((R >= lo) & (R < hi) for lo, hi in zip(
    [0, .16, .30, .44, .58, .72, .87, 1.02],
    [.16, .30, .44, .58, .72, .87, 1.02, 2.0],
))
CORNER = (np.abs(X) > .77) & (np.abs(Y) > .77)
BORDER = (np.abs(X) > .96) | (np.abs(Y) > .96)
INNER = R < .68
CORE = R < .23
RIM = (R > .34) & (R < .90)
QUADRANTS = tuple((R < .86) & (X*a > .06) & (Y*b > .06) for a, b in
                  ((1,1),(1,-1),(-1,1),(-1,-1)))


def sample(image):
    """Return a fixed grid used for appearance only, independent of file name or format."""
    display = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
    if display.mode != 'RGB':
        display = display.convert('RGB')
    rgb = display.resize((SIDE,SIDE), Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32) / 255.


def appearance_features(rgb):
    gray = rgb @ np.array([.299,.587,.114], dtype=np.float32)
    spread = np.ptp(rgb,axis=2)
    coarse = gaussian_filter(gray, 3)
    smooth = gaussian_filter(gray, .85)
    high = np.abs(gray-smooth)
    mid = np.abs(smooth-coarse)
    dy,dx = np.gradient(smooth)
    magnitude = np.hypot(dx,dy)
    values = []
    for mask in (*RINGS, CORNER, BORDER, INNER, *QUADRANTS):
        g = gray[mask]
        values.extend(np.quantile(g,[.07,.25,.50,.75,.93]))
        values.extend((g.mean(), g.std(), (g<.05).mean(), (g<.18).mean(), (g>.73).mean(),
                       high[mask].mean(), mid[mask].mean(), magnitude[mask].mean()))
    for mask in (CORE,INNER,RIM,CORNER):
        axis_energy = magnitude[mask].sum() + 1e-5
        radial = np.abs((dx*X + dy*Y) / np.maximum(R,.05))
        values.extend((radial[mask].sum()/axis_energy, np.abs(dx[mask]).sum()/axis_energy,
                       np.abs(dy[mask]).sum()/axis_energy))
        values.extend(np.quantile(high[mask],[.5,.85,.96]))
        values.extend(np.quantile(mid[mask],[.5,.85,.96]))
        values.extend((spread[mask].mean(), (spread[mask]>.09).mean()))
    values.extend(np.quantile(gray,[.015,.04,.96,.985]))
    values.extend((spread.mean(), (spread>.10).mean(), ((rgb[...,1]-rgb[...,0])>.04).mean(),
                   ((rgb[...,1]-rgb[...,2])>.09).mean(), ((rgb[...,0]-rgb[...,1])>.08).mean(),
                   ((rgb[...,2]-rgb[...,0])>.06).mean()))
    return np.array(values, dtype=np.float32)


def palette_signature(rgb):
    """Recognize the blue/green/yellow ramp used by the known height display sources."""
    red, green, blue = np.moveaxis(rgb,-1,0)
    sample_area = INNER & (np.max(rgb,axis=2)>.17)
    samples = np.count_nonzero(sample_area)
    if samples < .16*rgb.shape[0]*rgb.shape[1]:
        return False
    colors = np.ptp(rgb,axis=2)
    saturated = sample_area & (colors>.12)
    blue_ramp = saturated & (blue>red+.07) & (red<.28)
    yellow_ramp = saturated & (red>blue+.20) & (green>blue+.23) & (green>.46) & (red>.40)
    green_ramp = saturated & (green>red+.06) & (green>blue+.08)
    dark_border = np.mean(np.max(rgb[CORNER],axis=1)<.20)
    return (dark_border>.55 and saturated.sum()>.48*samples and blue_ramp.sum()>.045*samples
            and yellow_ramp.sum()>.20*samples and green_ramp.sum()>.025*samples
            and (blue_ramp | yellow_ramp | green_ramp).sum()>.76*saturated.sum())


@lru_cache(maxsize=1)
def _load_model():
    with np.load(WEIGHTS,allow_pickle=False) as data:
        return tuple(data[name] for name in ('mean','scale','references','labels','radii'))


def classify_features(features, model):
    """Rank held-out calibrated near neighbors using standardized appearance features."""
    mean, scale, references, labels, radii = model
    values = np.clip((features-mean)/scale, -8, 8)
    distances = np.mean((references-values)**2,axis=1)
    # Average the closest reference examples so an isolated close match is insufficient.
    ranking = np.array([np.sort(distances[labels==i])[:3].mean() for i in range(len(CLASSES))])
    order = np.argsort(ranking)
    first, second = order[:2]
    separation = (ranking[second]+.008) / (ranking[first]+.008)
    safe = (first != CLASSES.index('unknown') and ranking[first] <= radii[first] and separation >= 1.28
            and (first != CLASSES.index('relief_gray') or separation >= 1.50))
    return order, safe, ranking


@lru_cache(maxsize=1)
def _crop_references():
    with np.load(CROP_WEIGHTS, allow_pickle=False) as data:
        refs, labels = data['references'], data['labels']
    return tuple(refs[labels == index] for index in range(len(CLASSES)))


def matches_photo_crop(features, model):
    """Check crop-matched references only when the full-frame decision abstains."""
    mean, scale, *_ = model
    vector = np.clip((features - mean) / scale, -8, 8)
    distances = []
    for group in _crop_references():
        error = np.mean((group - vector)**2, axis=1)
        distances.append(float(np.partition(error, 2)[:3].mean()))
    photo_index = CLASSES.index('photo')
    photo = distances[photo_index]
    competitor = min(value for i, value in enumerate(distances) if i != photo_index)
    return photo <= .42 and (competitor + .008) / (photo + .008) >= 1.30


def detect_raster(image):
    from mm_next.app.raster_texture import detect_raster as classify_upload

    return classify_upload(image)
