"""Apply the frozen surface/ribbon heads after upload registration in the source working grid."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
try:
    from .local_pipeline import fields, green, blue
except ImportError:
    from local_pipeline import fields, green, blue
HERE = Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def settings():
    return json.loads((HERE / 'development-selection.json').read_text())

def update(pixels, masks, statuses, confidence, scopes, diagnostics):
    if diagnostics.get('fineCenterObservability'):
        return
    policy = settings()
    result = fields(pixels, include_texture=policy['include_texture'])
    if result is None:
        return
    sh = pixels.shape[:2]
    changed = []
    for key in ('green','drag'):
        choice = policy[key]
        if key=='green':
            candidate = green(result, sh, choice['weight'], choice['threshold'])
        elif choice['weight']:
            previous = masks.get(key)
            if previous is None: previous = np.zeros(sh, dtype=bool)
            candidate = blue(result, previous, choice['weight'], choice['offset'], choice['threshold'])
        else:
            continue
        masks[key] = candidate
        statuses[key] = 'candidate' if candidate.any() else 'review'
        confidence[key] = None
        scopes[key] = 'Ames 浮雕孔緣局部方向紋理候選' if key=='green' else 'Ames 浮雕局部輪廓與拖痕融合候選'
        changed.append(key)
    diagnostics['reliefLocalReview'] = {'layers': changed, 'checkpoint': policy['checkpoint_sha256'][:12]}

def apply(source, frame, masks, statuses, confidence, scopes, diagnostics):
    """Refine the final upload output, preserving the exact original coordinate system."""
    if diagnostics.get('fineCenterObservability'):
        return
    native = np.asarray(source.convert('RGB'))
    pix = frame.working(native) if frame is not None else native
    stage = {k:(frame.working(m.astype('uint8')).astype(bool)
                if frame is not None and m is not None else m) for k,m in masks.items() if k in ('green','drag')}
    update(pix,stage,statuses,confidence,scopes,diagnostics)
    changed = diagnostics.get('reliefLocalReview',{}).get('layers',())
    for k in changed:
        masks[k] = frame.restore(stage[k]) if frame is not None else stage[k]
