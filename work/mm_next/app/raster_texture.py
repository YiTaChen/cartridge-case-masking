"""Crop-tolerant raster classification from pooled local image features."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from mm_next.app.rotation_frame import without_rotation_frame

SIDE = 80
CLASSES = ('assignment_gray', 'ames_relief', 'photo', 'synthetic_single',
           'height_palette', 'relief_gray', 'unknown')
LAYERS = (5, 3, 3, 3)
WEIGHTS = Path(__file__).with_name('raster_texture_weights.npz')
REASONS = {
    'assignment_gray': '局部的明暗、表面顆粒與邊緣接近作業灰階範例。',
    'ames_relief': '局部的灰階分布與坡面紋理接近 Ames 浮雕範例。',
    'photo': '局部的表面反光與紋理接近反射顯微實拍範例。',
    'synthetic_single': '表面的明暗變化與局部紋理接近已知的單張仿真圖。',
    'height_palette': '局部的平坦區域與高度邊緣接近高度顯示圖。',
    'relief_gray': '局部的坡面陰影與立體邊緣接近一般灰階浮雕範例。',
}
RELIEF = {'ames_relief','relief_gray'}


def sample(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    return np.asarray(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS), dtype=np.uint8)


def channels(rgb):
    rgb = rgb.astype(np.float32) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    gray = .299 * red + .587 * green + .114 * blue
    normalized = (gray - gray.mean()) / max(gray.std(), .07)
    return np.stack((gray, normalized.clip(-4, 4), green-red, green-blue), axis=-1)


@lru_cache(maxsize=1)
def load_model():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return (tuple((data[f'kernel{i}'], data[f'bias{i}']) for i in range(len(LAYERS))),
                data['head'], data['intercept'], data['min_margin'])


def logits(rgb, state):
    activations = channels(rgb)
    summaries = []
    layers, head, intercept, _ = state
    for side, (kernel, bias) in zip(LAYERS, layers):
        pad = side // 2
        padded = np.pad(activations, ((pad, pad), (pad, pad), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (side, side), axis=(0, 1))
        patches = windows[::2, ::2].reshape(-1, kernel.shape[0])
        height = (activations.shape[0] + 1) // 2
        width = (activations.shape[1] + 1) // 2
        activations = np.maximum(patches @ kernel + bias, 0).reshape(height, width, -1)
        summaries.extend((activations.mean(axis=(0, 1)),
                          np.sqrt((activations**2).mean(axis=(0, 1)) + 1e-6)))
    return np.concatenate(summaries) @ head + intercept


def score_grid(rgb, state):
    # Average quarter turns so the score does not depend on the camera's orientation.
    return np.mean([logits(np.rot90(rgb, i), state) for i in range(4)], axis=0)


def has_signal(rgb):
    gray = rgb.mean(axis=2)
    low, high = np.quantile(gray, [.03, .97])
    return gray.std() >= .026 and high-low >= .075


def known_palette(rgb):
    """Look for the known blue-to-green-to-yellow height ramp without its frame."""
    red, green, blue = np.moveaxis(rgb, -1, 0)
    visible = np.max(rgb, axis=2) > .17
    count = np.count_nonzero(visible)
    if count < .22 * visible.size:
        return False
    chroma = (np.ptp(rgb, axis=2) > .12) & visible
    blue_band = chroma & (blue>red+.066) & (red<.30) & (green<.71)
    green_band = chroma & (green>red+.055) & (green>blue+.072)
    yellow_band = chroma & (red>blue+.20) & (green>blue+.20) & (green>.48) & (red>.39)
    band_pixels = np.count_nonzero(blue_band | green_band | yellow_band)
    return (chroma.sum() >= .78*count and band_pixels >= .88*chroma.sum()
            and blue_band.sum() >= .055*count and green_band.sum() >= .075*count
            and yellow_band.sum() >= .20*count)


def has_document_panel(rgb):
    """Check for a broad, light page and a separate dark inset in screenshots."""
    gray = rgb.mean(axis=2)
    light = gray > .90
    dark = gray < .30
    if light.mean() < .24 or dark.mean() < .12:
        return False
    for whites, blacks in ((light, dark), (light.T, dark.T)):
        white_rows = whites.mean(axis=1) >= .76
        dark_rows = blacks.mean(axis=1) >= .38
        runs = np.flatnonzero(np.diff(np.r_[False, white_rows, False]))
        uniform_band = (runs[1::2] - runs[::2]).max(initial=0) >= max(4, len(whites)//18)
        if uniform_band and white_rows.mean() >= .18 and dark_rows.mean() >= .25:
            return True
    return False


def quick_decision(rgb):
    """Return an appearance-based result when no learned comparison is needed."""
    if not has_signal(rgb):
        return dict(route=None, confidence='low', candidates=[],
                    reason='目前畫面可辨識的亮暗細節太少。請手動選擇圖種。')
    if has_document_panel(rgb):
        return dict(route=None, confidence='low', candidates=[],
                    reason='畫面同時有頁面背景與嵌入影像。請上傳影像檔，或手動選擇圖種。')
    if known_palette(rgb):
        return dict(route='height_palette', confidence='high', candidates=['height_palette'],
                    reason='影像中可辨識已知高度顯示圖的藍、綠、黃連續色階。')
    return None


def resolve(scores, thresholds):
    order = np.argsort(-scores)
    first, second = order[:2]
    best, runner = CLASSES[first], CLASSES[second]
    choices = [CLASSES[i] for i in order if CLASSES[i]!='unknown'][:3]
    margin = scores[first] - scores[second]
    if best != 'unknown' and margin >= thresholds[first]:
        confidence = 'high' if margin >= thresholds[first]+1.7 else 'medium'
        return dict(route=best, confidence=confidence, candidates=choices, reason=REASONS[best])
    reason = (
        '影像同時接近 Ames 與一般灰階浮雕。請依原始圖檔的來源選擇。'
        if {best,runner}==RELIEF else
        '這張圖的局部特徵與多種來源接近，或超出已驗證的範圍。請手動選擇圖種。'
    )
    return dict(route=None, confidence='low', candidates=choices, reason=reason)


def has_common_matte(rgb):
    """Check for a consistent editor-added border even when its edge cannot be rectified."""
    side = 5
    corners = np.concatenate([rgb[y,x].reshape(-1,3)
                              for y in (slice(side),slice(-side,None))
                              for x in (slice(side),slice(-side,None))])
    return np.max(np.ptp(corners, axis=0)) <= 6


def confirm_ambiguous(rgb, scores, state, outcome, *, rectified_frame):
    """Retry an abstention with two corroborating views of the preprocessed copy."""
    # Photos need evidence of an inset or rotation matte to justify looking past the
    # entire upload. An assignment scan needs its full-frame lighting pattern.
    plausible = {CLASSES[index] for index in np.argsort(-scores)[:2]} - {'unknown','assignment_gray'}
    if 'photo' in plausible and not (rectified_frame or has_common_matte(rgb)):
        plausible.discard('photo')
    # Recovery into the false-color route requires actual color in the input.
    # The full-frame route can still recognize validated monochrome height displays.
    if (np.ptp(rgb, axis=2) > 12).mean() <= .04:
        plausible.discard('height_palette')
    if not plausible:
        return outcome

    image = Image.fromarray(rgb)
    views = []
    for margin in (.10, .18):
        inset = round(SIDE * margin)
        crop = image.crop((inset, inset, SIDE-inset, SIDE-inset))
        views.append(np.asarray(crop.resize((SIDE,SIDE), Image.Resampling.LANCZOS)))
    low, high = np.quantile(rgb.mean(axis=2), (.05,.95))
    gain = float(np.clip(188 / max(high-low, 1), 1., 2.30))
    if gain > 1.02:
        midpoint = (low+high)/2
        normalized = np.rint(np.clip((rgb-midpoint)*gain+127.5,0,255)).astype(np.uint8)
        views.append(normalized)

    thresholds = state[-1]
    votes = []
    for view in views:
        view_scores = score_grid(view, state)
        best, runner = np.argsort(-view_scores)[:2]
        margin = view_scores[best] - view_scores[runner]
        if CLASSES[best] in plausible and margin >= 1.30 * thresholds[best]:
            votes.append(CLASSES[best])
    for route in votes:
        if votes.count(route) >= 2:
            remaining = [key for key in outcome['candidates'] if key != route]
            return dict(route=route, confidence='medium', candidates=[route,*remaining[:2]],
                        reason=REASONS[route])
    return outcome


def detect_raster(image):
    unframed = without_rotation_frame(image)
    rgb = sample(unframed if unframed is not None else image)
    early = quick_decision(rgb.astype(np.float32) / 255)
    if early is not None:
        return early
    state = load_model()
    scores = score_grid(rgb, state)
    thresholds = state[-1]
    outcome = resolve(scores, thresholds)
    route = outcome['route']
    if route not in (None,'height_palette','synthetic_single'):
        return outcome

    from mm_next.app.relief_recovery import suggest, supports_generic_relief, supports_measured_relief

    relief = None
    if route == 'synthetic_single':
        if not supports_measured_relief(rgb):
            return outcome
        relief = 'relief_gray'
    else:
        if route is None:
            relief = suggest(rgb, scores, CLASSES, thresholds[CLASSES.index('relief_gray')])
        if relief is None and supports_generic_relief(rgb, CLASSES):
            relief = 'relief_gray'
    if relief is None:
        if route is None:
            return confirm_ambiguous(rgb, scores, state, outcome, rectified_frame=unframed is not None)
        return outcome
    choices = [key for key in outcome['candidates'] if key!=relief]
    outcome.update(
        route=relief,
        confidence='medium',
        candidates=[relief, *choices[:2]],
        reason='兩組影像特徵均支持此浮雕圖種，包含坡面明暗、背景與局部紋理。',
    )
    return outcome
