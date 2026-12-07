"""Image-only synthetic relief segmentation with verified optional dense layers."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

from .synthetic import predict as predict_primary

__all__ = ['predict','predict_primary']


@lru_cache(maxsize=1)
def _integrity(folder: Path, receipt: str):
    record=json.loads(receipt)
    if sha256((folder/'freeze.json').read_bytes()).hexdigest()!=record['freeze_sha256']:
        raise ValueError('Synthetic dense deployment recipe does not match its frozen digest')
    if sha256((folder/'model.pt').read_bytes()).hexdigest()!=record['weights_sha256']:
        raise ValueError('Synthetic dense deployment weights do not match their checked digest')
    return record


def predict(image, *, mode='synthetic_single', metadata=None, views=None, use_defaults=True, include_baseline=False):
    folder=Path(__file__).resolve().parent/'dense'
    marker=folder/'deployment.json'
    if mode!='synthetic_multilight' or not use_defaults or not marker.is_file():
        return predict_primary(image,mode=mode,metadata=metadata,views=views,
                               use_defaults=use_defaults,include_baseline=include_baseline)
    deployment=_integrity(folder,marker.read_text())
    if not deployment['layers']:
        return predict_primary(image,mode=mode,metadata=metadata,views=views,include_baseline=include_baseline)
    # The portable app imports as mm_next.synthetic with only work/ initially on sys.path.
    project=folder.parents[3]
    if str(project) not in sys.path:
        sys.path.append(str(project))
    from work.mm_next.synthetic.dense.runtime import predict as predict_dense
    packet=predict_dense(image,views=views,metadata=metadata,include_constituents=True)
    previous=packet['baseline_masks']
    layers=set(deployment['layers'])
    result={k:(packet['dense_masks'][k] if k in layers else old) for k,old in previous.items()}
    output={'masks':result,'status':{k:'candidate' if mask.any() else 'review' for k,mask in result.items()},
            'diagnostics':{**packet['diagnostics'],'deployed_dense_layers':sorted(layers),
                           'model_routes':{k:'dense' if k in layers else 'primary' for k in result}}}
    if include_baseline:
        prior=predict_primary(image,mode=mode,metadata=metadata,views=views,include_baseline=True)
        output['baseline_masks']=prior['baseline_masks']
        output['primary_masks']=previous
    return output
