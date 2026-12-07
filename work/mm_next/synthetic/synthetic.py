"""Segmentation of synthetic rendered surface features from source pixel evidence."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'multimodal'/'relief'
if str(OLD) not in sys.path:
    sys.path.insert(0,str(OLD))
from relief import CLASSES, SIZE, grayscale, resize
from pixel_fit import maps as old_maps, infer_maps as old_infer

# Oriented response bank covers the sampled raster, independent of data-creation parameters.
ANGLES=np.arange(0,np.pi,np.pi/12)
SIN,COS=np.sin(ANGLES),np.cos(ANGLES)


def oriented_bank(grey, albedo=False):
    p=24
    g=ndi.gaussian_filter(grey,.72).astype(np.float32)
    padded=np.pad(g,p,mode='reflect')
    h,w=g.shape
    def shifted(a,dy,dx):
        cy,cx=int(np.rint(dy)),int(np.rint(dx))
        return a[p+cy:p+cy+h,p+cx:p+cx+w]
    maps=[]
    for radius in (2,4,6):
        scores=[]
        crest=[]
        coherence=[]
        for sy,sx in zip(SIN,COS):
            left=shifted(padded,radius*sx,-radius*sy)-g
            right=shifted(padded,-radius*sx,radius*sy)-g
            valley=np.maximum(np.minimum(left,right),0)
            peak=np.maximum(np.minimum(-left,-right),0)
            score=np.maximum(valley,peak) if albedo else valley
            vein=np.pad(score,p,mode='reflect')
            bridge=(2*score+sum(shifted(vein,t*sy,t*sx) for t in (-8,-4,4,8)))/6
            along=(shifted(padded,4*sy,4*sx)+shifted(padded,-4*sy,-4*sx))*.5-g
            cross=(left+right)*.5
            texture=np.maximum(np.abs(cross)-.34*np.abs(along),0)
            scores.append(bridge)
            crest.append(cross)
            coherence.append(texture)
        q=np.stack(scores)
        c=np.stack(crest)
        texture=np.max(coherence,axis=0)
        best=q.argmax(axis=0)
        val=q.max(axis=0)
        contrast=q.mean(axis=0)
        maps.extend([val,contrast,np.maximum(val-contrast,0),
                     val*np.cos(2*ANGLES[best]),val*np.sin(2*ANGLES[best]),
                     np.max(c,axis=0),np.min(c,axis=0),texture,ndi.gaussian_filter(texture,2.6)])
    return [a.astype(np.float32) for a in maps]


def features(image,mode,views=None,metadata=None):
    legacy,support=old_maps(image,mode,views,metadata)
    g=legacy[...,0]
    albedo=mode=='synthetic_single'
    bank=oriented_bank(g,albedo)
    magn=legacy[...,3]
    radial=legacy[...,6]
    dir_x=legacy[...,4]
    dir_y=legacy[...,5]
    norm=1/np.maximum(radial,.005)
    rk=np.stack([dir_x*norm,dir_y*norm],axis=0)
    signal=legacy[...,7]
    slope=np.clip(legacy[...,8],-.8,.8)
    theta_pos=np.indices(g.shape)
    band=[]
    for source in (g,signal,slope,magn):
        for radius in (4,8):
            vals=[ndi.map_coordinates(source,theta_pos+np.stack((rk[1],rk[0]))*(factor*radius),
                                      order=1,mode='nearest') for factor in (-1,1)]
            band.extend([vals[0],vals[1],vals[1]-vals[0]])
    head=np.stack(bank+band,axis=-1)
    out=np.concatenate([legacy,head],axis=-1)
    return out,support


def model(channels):
    from torch import nn
    return nn.Sequential(nn.Linear(channels,110),nn.LayerNorm(110),nn.SiLU(),
                         nn.Linear(110,76),nn.LayerNorm(76),nn.SiLU(),
                         nn.Linear(76,40),nn.LayerNorm(40),nn.SiLU(),nn.Linear(40,len(CLASSES)))


@lru_cache(maxsize=2)
def params(name):
    with np.load(HERE/'models'/f'{name}.npz') as m:
        return {k:m[k] for k in m.files}


def forward(feat,weights):
    x=np.clip((feat-weights['mean'])/weights['std'],-12,12)
    for i in (0,3,6):
        x=x@weights[f'{i}.weight'].T+weights[f'{i}.bias']
        x=(x-x.mean(axis=-1,keepdims=True))/np.sqrt(x.var(axis=-1,keepdims=True)+1e-5)
        x=x*weights[f'{i+1}.weight']+weights[f'{i+1}.bias']
        x=x*expit(x)
    return expit(x@weights['9.weight'].T+weights['9.bias'])


def post(probability,threshold,smooth,component,edge_min=4):
    if smooth:
        probability=ndi.gaussian_filter(probability,smooth)
    data=probability>=threshold
    if not component:
        return data
    if component==2:
        floor=max(.13,threshold-.1)
        growth=probability>=floor
        data=ndi.binary_propagation(data,mask=growth)
    lab,n=ndi.label(data,np.ones((3,3),np.uint8))
    if not n:
        return data
    count=np.bincount(lab.ravel(),minlength=n+1)
    weighted=np.bincount(lab.ravel(),weights=probability.ravel(),minlength=n+1)
    # Component has both sufficient pixels and coherent aggregate support.
    score=weighted*np.sqrt(count)
    score[0]=-1
    best=int(np.argmax(score))
    if count[best]<edge_min:
        return np.zeros_like(data)
    return lab==best


@lru_cache(maxsize=2)
def frozen_contours(name):
    f=HERE/'models'/f'{name}_contours.json'
    if not f.is_file():
        return {}
    r=json.loads(f.read_text())
    if r['source_sha256']!=hashlib.sha256((HERE/'models'/f'{name}.npz').read_bytes()).hexdigest():
        raise ValueError('Contour settings must match the frozen base checkpoint')
    return r['layers']


def predict(image, *, mode='synthetic_single', metadata=None, views=None, use_defaults=True, include_baseline=False):
    """Return exact-grid 0/1 masks, evidence status, and frozen per-class treatment."""
    if mode not in ('synthetic_single','synthetic_multilight'):
        raise ValueError('This model only accepts synthetic rendered surface imagery')
    grey=grayscale(image)
    target=grey.shape
    if mode=='synthetic_multilight':
        fs,support=features(grey,mode,views,metadata)
        name='multi'
    else:
        fs,support=features(grey,mode)
        name='single'
    w=params(name)
    new=forward(fs,w)
    old,out=old_infer(fs[None,...,:71],f'pixel_{name}')
    masks={};statuses={};config={};baseline={}
    contours=frozen_contours(name) if use_defaults else {}
    for j,k in enumerate(CLASSES):
        field=new[...,j]
        t=float(w['thresholds'][j]); sm=float(w['smoothing'][j]); cc=int(w['components'][j])
        selected=str(w['policy'][j]) if use_defaults else 'new'
        if selected=='old':
            field=old[0,j]; t=out['thresholds'][j];sm=0;cc=0
        elif selected=='blend':
            field=.65*field+.35*old[0,j]
        contour=contours.get(k,{}).get('mode',0)
        if contour:
            if __package__:
                from .contour import ellipse_post
            else:
                from contour import ellipse_post
            mask=ellipse_post(resize(field,target),t,sm,cc,contour,post).astype(np.uint8)
        else:
            mask=post(resize(field,target),t,sm,cc).astype(np.uint8)
        masks[k]=mask; statuses[k]='candidate' if mask.any() else 'review'
        config[k]={'policy':selected,'threshold':t,'smooth':sm,'component':cc,'contour':contour}
        if include_baseline:
            baseline[k]=(resize(old[0,j],target)>=out['thresholds'][j]).astype(np.uint8)
    result={'masks':masks,'status':statuses,'diagnostics':{'mode':mode,'shape':list(target),'layers':config,
            'photometric_support':support,'weight_file':f'{name}.npz'}}
    if include_baseline:
        result['baseline_masks']=baseline
    return result
