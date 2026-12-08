"""Estimate whether local wall sectors carry recurring texture on the native grid."""

from __future__ import annotations


import numpy as np
from scipy import ndimage as ndi

from .green import features

ANGLE_BINS=96


def clock_features(aperture, search, matrix):
    ys,xs=np.nonzero(aperture)
    if ys.size==0:
        return None
    y,x=np.nonzero(search)
    angle=np.arctan2(y-ys.mean(),x-xs.mean())
    bins=(np.floor((angle+np.pi)*ANGLE_BINS/(2*np.pi)).astype(np.int32))%ANGLE_BINS
    near=(matrix[:,16]>=-.28)&(matrix[:,16]<=.125)
    b=bins[near]
    total=np.bincount(b,minlength=ANGLE_BINS)
    count=np.maximum(total,1)
    def means(per_pixel):
        return np.bincount(b,weights=per_pixel[near],minlength=ANGLE_BINS)/count
    def peak(per_pixel):
        aggregate=np.zeros(ANGLE_BINS,dtype=np.float32)
        np.maximum.at(aggregate,b,per_pixel[near]); return aggregate
    field = matrix[:,5]
    color=np.stack([means(matrix[:,i]) for i in (0,4,5,6,7,9,10,11,12,13,14,15,19,20,21,22)],axis=-1)
    peaks=np.stack([peak(matrix[:,i]) for i in (7,9,10,11,13,14,19,22)],axis=-1)
    supports=np.stack([means(matrix[:,9]>.024),means(matrix[:,11]>.04),means(abs(field)>.045),
                       means(matrix[:,12]>.62),means(matrix[:,14]>matrix[:,13]),means(matrix[:,19]>.40)],axis=-1)
    features = np.concatenate((color,peaks,supports),axis=-1)
    padded=np.concatenate((features,ndi.gaussian_filter1d(features,1.35,axis=0,mode='wrap'),
                           ndi.gaussian_filter1d(features,4.1,axis=0,mode='wrap')),axis=-1).astype(np.float32)
    return bins,total,padded


def band_score(gray, cyan, prior, model, packet=None):
    from .green import pixel_probability
    if packet is None:
        packet=features(gray,cyan,prior)
    if packet is None:
        return None
    box,search,matrix,_=packet
    bins,total,clock=clock_features(cyan[box],search,matrix)
    estimator={name.split('sector_',1)[1]:arr for name,arr in model.items() if name.startswith('sector_')}
    result=pixel_probability(clock,estimator)
    result[total<4]=.5
    angle_probability=ndi.gaussian_filter1d(result,.8,mode='wrap')
    return angle_probability[bins]


def mix_signals(pixel, angular, intensity):
    return np.clip(pixel+intensity*(angular-.5),0,1)
