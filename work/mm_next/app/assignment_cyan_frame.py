"""Recover impression and fine masks when rotation adds a uniform outer matte."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull, QhullError

from mm_next.app.rotation_frame import RotationFrame
from multimodal.baseline.prepare import prepare
from multimodal.contract.evaluate import read_binary, regrid, save_mask


WORK = Path(__file__).resolve().parents[2]


def expanded_matte_frame(source):
    """Detect a blank matte and an inset, rotated rectangular footprint."""
    thumbnail = source.copy()
    thumbnail.thumbnail((240, 240), Image.Resampling.BILINEAR)
    pixels = np.asarray(thumbnail, dtype=np.int16)
    h, w = pixels.shape
    n = round(min(h, w)*.08)
    if n < 5:
        return None
    patches = (pixels[:n, :n], pixels[:n, -n:], pixels[-n:, :n], pixels[-n:, -n:])
    matte = round(float(np.median(patches)))
    if any((np.abs(patch-matte) > 1).mean() > .005 for patch in patches):
        return None
    visible = np.abs(pixels-matte) > 2
    if not .10 <= visible.mean() <= .62:
        return None
    ys, xs = np.nonzero(visible)
    points = np.stack((xs, ys), axis=1)
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    edge = np.roll(hull.points[hull.vertices], 1, axis=0) - hull.points[hull.vertices]
    phases = np.unique(np.arctan2(edge[:, 1], edge[:, 0]) % (np.pi / 2))
    c, s = np.cos(phases), np.sin(phases)
    vertices = points[hull.vertices]
    ux = vertices[:, 0, None]*c + vertices[:, 1, None]*s
    uy = vertices[:, 1, None]*c - vertices[:, 0, None]*s
    dims = np.stack((np.ptp(ux, axis=0)+1, np.ptp(uy, axis=0)+1))
    areas = dims[0]*dims[1]
    i = int(areas.argmin())
    tilt = min(phases[i], np.pi/2-phases[i])
    if tilt < np.deg2rad(10) or not .35 < areas[i]/(h*w) < .67 or hull.volume/areas[i] < .88:
        return None
    axes = np.array(((c[i], -s[i]), (s[i], c[i])))
    corner = np.array((ux[:, i].min(), uy[:, i].min()))
    center = axes @ (corner+dims[:, i]/2)
    if np.any(np.abs(center-np.array((w, h))/2) > .08*np.array((w, h))):
        return None

    # One scalar pixel pitch recovers the enclosed view at its original scale.
    scaling = np.array((source.width/w, source.height/h))
    spacing = float(scaling.mean())
    forward = np.diag(scaling) @ axes
    offset = forward @ corner + (scaling-1)/2
    shape = tuple(round(float(axis*spacing)) for axis in dims[::-1, i])
    if min(shape) < 64:
        return None
    return RotationFrame(shape, (source.height, source.width), forward[::-1, ::-1]/spacing,
                         offset[::-1], float(np.degrees(phases[i])))


def recover_rotated_layers(manifest, replay):
    """Rectify a working copy and restore supported layers in original upload coordinates."""
    case = json.loads(manifest.read_text())[0]
    with Image.open(case['display']) as image:
        source = image.convert('L')
    frame = expanded_matte_frame(source)
    if frame is None:
        return None

    candidate = replay / 'expanded-cyan'
    candidate.mkdir()
    corrected = candidate / 'rectified.png'
    Image.fromarray(frame.working(source)).save(corrected)
    identifier = case['id']
    candidate_case = candidate / 'case.json'
    candidate_case.write_text(json.dumps([dict(case, display=str(corrected), masks={}, refs={})], ensure_ascii=False))
    result = {'applied': False, 'frameAngleDegrees': frame.angle, 'inputSize': list(source.size),
              'rectifiedSize': list(reversed(frame.shape))}
    prepare([candidate_case], candidate)
    proc = subprocess.run([sys.executable, str(WORK / 'multimodal' / 'baseline' / 'run.py'),
                           str(candidate), '--shards', '1'], check=False)
    if proc.returncode:
        return dict(result, reason='rectified_replay_failed')

    adjusted = json.loads((candidate / 'receipt.json').read_text())['cases'][identifier]
    if adjusted.get('error'):
        return dict(result, reason='rectified_prediction_failed')
    receipt_path = replay / 'receipt.json'
    baseline_receipt = json.loads(receipt_path.read_text())
    baseline = baseline_receipt['cases'][identifier]
    restored = {}
    for key in ('cyan', 'green', 'drag'):
        layer = adjusted['layers'][key]
        if layer['status'] not in ('predicted', 'candidate', 'provisional') or not layer['count']:
            continue
        estimate = read_binary(candidate / 'predictions' / identifier / f'{key}.png')
        native = frame.restore(regrid(estimate, frame.shape))
        if not native.any():
            continue
        previous = baseline['layers'][key]
        path = replay / 'predictions' / identifier / f'{key}.png'
        if path.is_file():
            path.rename(path.with_name(f'{key}-before-frame.png'))
        save_mask(path, native)
        pixels = int(native.sum())
        baseline['layers'][key] = {**layer, 'count': pixels, 'size': None, 'nativeSize': list(source.size)}
        restored[key] = {'previousWorkingPixels': previous['count'], 'maskNativePixels': pixels}
    receipt_path.write_text(json.dumps(baseline_receipt, ensure_ascii=False, indent=2) + '\n')
    return dict(result, applied=bool(restored), restoredLayers=restored, **restored.get('cyan', {}))


def recover_cyan(manifest, replay):
    """Compatibility entry point for the assignment upload pipeline."""
    return recover_rotated_layers(manifest, replay)
