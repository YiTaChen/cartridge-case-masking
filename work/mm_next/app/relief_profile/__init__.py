"""Refine an already observable depression in generic directional grayscale relief."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from multimodal.relief.evidence import detect
from mm_next.app.relief_local.texture import predict_table
from mm_next.app.relief_support import surface_gap
from .radial import descriptor, result

@lru_cache(maxsize=1)
def model():
    with np.load(Path(__file__).with_name('model.npz')) as packed:
        return {key: packed[key].copy() for key in packed.files}

def apply(pixels, masks, statuses, confidence, scopes, diagnostics):
    """Return a source-grid proposal only when both pre-existing cues identify the bowl."""
    old = masks.get('cyan')
    if old is None or not np.any(old) or diagnostics.get('fineCenterObservability'):
        return
    if surface_gap(pixels) is not None:
        return
    image = Image.fromarray(np.asarray(pixels)).convert('L')
    anchor = detect(np.asarray(image, dtype=np.float32) / 255)[0].get('cyan')
    if anchor is None or not np.any(anchor):
        return
    anchor = np.asarray(anchor, dtype=bool)
    overlap = 2 * np.count_nonzero(anchor & old) / (np.count_nonzero(anchor) + np.count_nonzero(old))
    if overlap < .75:
        return
    polar = descriptor(image, anchor)
    if polar is None:
        return
    features, center, _ = polar
    packed = model()
    candidate = result(predict_table(features, packed), center, old.shape, float(packed['cutoff']))
    if candidate is None or not np.any(candidate):
        return
    masks['cyan'] = candidate
    statuses['cyan'] = 'candidate'
    confidence['cyan'] = None
    scopes['cyan'] = '浮雕凹區內緣候選 · 依配對高度的局部影像特徵校正'
    diagnostics['reliefCyanProfile'] = {'method': 'paired_relative_profile', 'anchorDice': float(overlap)}
