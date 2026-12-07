"""Use alternative, co-registered slope renders only when raw height is supplied."""

import json
import numpy as np
from PIL import Image
from scipy import ndimage as nd

if __package__:
    from .fine import HERE, CLASSES, relief_from_z, predict_single
else:
    from fine import HERE, CLASSES, relief_from_z, predict_single
ANGLES = (-np.pi / 4, np.pi / 4, 3 * np.pi / 4)


def alternatives(height, valid):
    results = []
    for a in ANGLES:
        display = Image.fromarray(
            np.rint(relief_from_z(height, valid, a) * 255).astype("uint8")
        )
        display.thumbnail((550, 550), Image.Resampling.LANCZOS)
        masks = predict_single(np.asarray(display), "relief")
        results.append(
            {
                k: np.asarray(
                    Image.fromarray(m).resize(
                        height.shape[::-1], Image.Resampling.NEAREST
                    )
                )
                for k, m in masks.items()
            }
        )
    return results


def distance(mask):
    return nd.distance_transform_edt(mask).astype("f") - nd.distance_transform_edt(
        ~mask
    ).astype("f")


def fields(primary, peers):
    if not primary.any():
        return None
    active = []
    for m in peers:
        if m.any() and 2 * (m & primary).sum() / (m.sum() + primary.sum()) >= 0.36:
            active.append(m)
    if len(active) < 2:
        return None
    main = distance(primary)
    width = max(3, round(min(primary.shape) * 0.026))
    second = np.median([np.clip(distance(a), -width, width) for a in active], axis=0)
    return main, second


def blend(primary, evidence, weight):
    if evidence is None or not weight:
        return primary
    main, secondary = evidence
    return (main * (1 - weight) + secondary * weight) > 0


def apply(height, valid, primary, weights):
    if not any(weights.values()) or not any(
        primary[k].any() for k, w in weights.items() if w
    ):
        return primary
    peers = alternatives(height, valid)
    return {
        k: blend(
            m,
            fields(m, [r[k] for r in peers]) if weights.get(k) else None,
            weights.get(k, 0),
        )
        & valid
        for k, m in primary.items()
    }
