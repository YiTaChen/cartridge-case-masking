"""Experimental local-red inference. The official Ames annular ROI is a separate task."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import expit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from mm_next.paired.fine import approximate_elevation

SIZE=128
Y,X=np.indices((SIZE,SIZE),dtype=np.float32)


def resize(a,shape,method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(np.asarray(a,dtype='f4')).resize(shape[::-1],method))


def scale(a, q=(2,98)):
    lo,hi=np.percentile(a,q)
    return np.clip((a-lo)/max(float(hi-lo),1e-7),0,1).astype('f')


def evidence(array,domain,valid=None):
    original=np.asarray(array)
    if original.ndim!=2 or min(original.shape)<64:
        raise ValueError('Expected a scalar surface or monochrome relief raster')
    if domain=='height':
        good=np.isfinite(original)
        if valid is not None:
            good &= np.asarray(valid,dtype=bool)
        if not good.any():
            raise ValueError('Height has no valid data')
        plane=np.where(good,original,np.nanmedian(original[good]))
        coarse=scale(resize(plane,(SIZE,SIZE)))
        gy,gx=np.gradient(ndi.gaussian_filter(plane,.7))
        fine=np.hypot(gx,gy)
        normals=np.exp(-np.minimum((fine/max(np.percentile(fine[good],60),1e-8))**2,80))
        shade=resize(normals,(SIZE,SIZE))
        usable=resize(good,(SIZE,SIZE),Image.Resampling.NEAREST)>.5
    elif domain=='relief':
        shade=resize(original,(SIZE,SIZE))
        if shade.max()>1.01:
            shade=shade/255.
        if not np.isfinite(shade).all():
            raise ValueError('Relief has invalid luma')
        coarse=scale(approximate_elevation(shade))
        usable=np.ones(coarse.shape,dtype=bool)
    else:
        raise ValueError('Use height or relief')
    center_mask=((Y-63.5)**2+(X-63.5)**2)<31**2
    n=np.where(center_mask,ndi.gaussian_filter(coarse,2.7),np.inf)
    y,x=np.unravel_index(n.argmin(),n.shape)
    dx,dy=X-x,Y-y
    distance=np.hypot(dx,dy)
    rx=dx/np.maximum(1,distance)
    ry=dy/np.maximum(1,distance)
    features=[coarse,shade,usable,(X-63.5)/SIZE,(Y-63.5)/SIZE,
              np.hypot(X-63.5,Y-63.5)/SIZE,distance/SIZE,dx/SIZE,dy/SIZE]
    for a in (coarse,shade):
        for sigma in (.85,2.,4.,8.,13.):
            smooth=ndi.gaussian_filter(a,sigma)
            residual=a-smooth
            grad_y,grad_x=np.gradient(smooth)
            radial=grad_x*rx+grad_y*ry
            energy=ndi.gaussian_filter(residual**2,sigma)**.5
            features.extend([smooth,residual,energy,np.hypot(grad_x,grad_y),radial])
        # Radial inner and outer contrasts localize a wide zone without imposing an annulus.
        for step in (2,6,12):
            lo=ndi.map_coordinates(a,[Y-step*ry,X-step*rx],order=1,mode='nearest')
            hi=ndi.map_coordinates(a,[Y+step*ry,X+step*rx],order=1,mode='nearest')
            features.extend([lo,hi,hi-lo])
    return np.stack(features,axis=-1).astype('f')


def morphology(mask, minimum_area=13):
    labels,_=ndi.label(mask)
    size=np.bincount(labels.ravel())
    size[0]=0
    return (labels>0)&(size[labels]>=minimum_area)


@lru_cache(maxsize=2)
def weights(domain):
    with np.load(HERE/f'{domain}-weights.npz',allow_pickle=False) as raw:
        return {k:raw[k] for k in raw.files}


def probability(encoded,snapshot):
    pixels=encoded.reshape(-1,encoded.shape[-1])
    raw=np.full(len(pixels),float(snapshot['intercept'][0]),dtype='f8')
    for root in snapshot['offsets'][:-1]:
        index=np.full(len(pixels),root,dtype='i4')
        pending=np.arange(len(pixels),dtype='i4')
        while len(pending):
            nodes=index[pending]
            active=pending[~snapshot['is_leaf'][nodes].astype(bool)]
            if not len(active):
                break
            current=index[active]
            sample=pixels[active,snapshot['feature_idx'][current]]
            go_left=np.where(np.isfinite(sample),sample<=snapshot['num_threshold'][current],
                             snapshot['missing_go_to_left'][current])
            index[active]=root+np.where(go_left,snapshot['left'][current],snapshot['right'][current])
            pending=active
        raw+=snapshot['value'][index]
    return expit(raw).reshape(SIZE,SIZE)


def mask_field(field,shape,threshold,sigma,valid=None):
    if sigma:
        field=ndi.gaussian_filter(field,sigma)
    mask=morphology(field>=threshold)
    mask=resize(mask,shape,Image.Resampling.NEAREST)>.5
    return mask if valid is None else mask&valid


def predict(array,domain,valid=None):
    """Return a native-grid local-red candidate and configured cutoff."""
    config=json.loads((HERE/'freeze.json').read_text())['policy'][domain]
    encoded=evidence(array,domain,valid)
    p=probability(encoded,weights(domain))
    mask=mask_field(p,np.asarray(array).shape,config['threshold'],config['sigma'],valid)
    return {'red':mask,'threshold':config['threshold'],'sigma':config['sigma'],
           'status':'research_candidate' if mask.any() else 'review'}
