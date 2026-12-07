"""Optional same-raster posterior fusion. No external observations are used."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as nd
from scipy.special import expit,logit

from work.mm_next.synthetic import synthetic as primary
from work.mm_next.synthetic.single_local.runtime import HERE,PAD


def field(image):
    feat,_=primary.features(image,'synthetic_single')
    weights=primary.params('single')
    p=primary.forward(feat,weights)[...,3]
    old,info=primary.old_infer(feat[None,...,:71],'pixel_single')
    route=str(weights['policy'][3])
    if route=='old':
        p=old[0,3]
        threshold=info['thresholds'][3]
    else:
        if route=='blend':
            p=.65*p+.35*old[0,3]
        sigma=float(weights['smoothing'][3])
        p=nd.gaussian_filter(p,sigma) if sigma else p
        threshold=float(weights['thresholds'][3])
    return (logit(np.clip(p[PAD:-PAD,PAD:-PAD],.0005,.9995))-logit(threshold)).astype(np.float32)


def combine(new,old_relative,weight,new_reference):
    centered=logit(np.clip(new,.0005,.9995))-logit(new_reference)
    return expit((1-weight)*centered+weight*old_relative)


def found(seed):
    from work.mm_next.synthetic import data
    _,views,_=data.specimen(seed)
    return field(views[2])


if __name__=='__main__':
    from work.mm_next.synthetic.single_local.prepare import DEV
    with ThreadPoolExecutor(max_workers=4) as pool:
        x=np.stack(list(pool.map(found,DEV)))
    np.savez_compressed(HERE/'primary_dev_fields.npz',seeds=DEV,relative_logit=x)
