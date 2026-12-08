"""Relative radial profile model for the inner edge of a visible grayscale depression."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from pathlib import Path

NA,NR=80,52
ANGLES=np.arange(NA)*2*np.pi/NA
R=np.linspace(.22,1.95,NR)
UY=np.sin(ANGLES)[:,None];UX=np.cos(ANGLES)[:,None]
def descriptor(img,prior):
    if prior is None or not np.any(prior):return None
    cy,cx=nd.center_of_mass(prior);r=np.sqrt(prior.sum()/np.pi)
    if r<5 or r>.38*min(img.size):return None
    size=136;p=np.arange(size)-(size-1)/2;u=(2.12*r)/(size/2)
    src=np.asarray(img.convert('L'),dtype='f')/255
    gy,gx=np.meshgrid(cy+p*u,cx+p*u,indexing='ij')
    patch=nd.map_coordinates(src,(gy,gx),order=1,mode='nearest')
    ps=(size-1)/2;scale=r/u
    rays=(ps+UY*R*scale,ps+UX*R*scale)
    def pol(v):return nd.map_coordinates(v,rays,order=1,mode='nearest')
    base=pol(patch);inner=(R>.46)&(R<1.08);q=base[:,inner].mean(1)-np.median(base[:,inner])
    signal=np.array([np.mean(UY[:,0]*q),np.mean(UX[:,0]*q)]);strength=np.linalg.norm(signal);signal/=max(1.e-7,strength)
    l=UY*signal[0]+UX*signal[1]
    vals=[np.broadcast_to(R,base.shape),np.broadcast_to(l,base.shape),base,np.broadcast_to(strength,base.shape)]
    for sig in (.8,2,4):
        smooth=nd.gaussian_filter(patch,sig);sy,sx=np.gradient(smooth)
        inten=pol(smooth);ry=pol(sy);rx=pol(sx);rad=ry*UY+rx*UX;tan=rx*UY-ry*UX
        grad=np.hypot(ry,rx)
        vals.extend((inten,inten-base,rad,abs(tan),grad,pol(nd.gaussian_filter((patch-smooth)**2,sig*2.2))**.5))
        for channel in (inten,grad):
            norm=np.quantile(channel,.9,axis=1)-np.quantile(channel,.1,axis=1)
            vals.append((channel-np.median(channel,axis=1)[:,None])/(norm[:,None]+.015))
        for a,b in ((.48,.87),(.9,1.20),(1.35,1.75)):
            sl=(R>a)&(R<b)
            vals.append(np.broadcast_to(inten[:,sl].mean(1)[:,None],base.shape))
        vals.extend((nd.gaussian_filter(grad,(2,3),mode=('wrap','nearest')),nd.gaussian_filter(rad*l,(4,2),mode=('wrap','nearest'))))
    ys,xs=cy+UY*R*r,cx+UX*R*r
    return np.stack(vals,axis=-1).astype('f'),(cy,cx,r),(ys,xs)
def result(prob,center,shape,cutoff):
    cy,cx,r=center;prob=nd.gaussian_filter(prob,(2.3,1.0),mode=('wrap','nearest'))
    edge=R[np.argmax(prob<cutoff,axis=1)]
    reliable=(edge>.45)&(edge<1.82)
    if reliable.sum()<NA*.73:return None
    edge=nd.gaussian_filter1d(np.interp(np.arange(NA),np.flatnonzero(reliable),edge[reliable],period=NA),2,mode='wrap')
    yy,xx=np.ogrid[:shape[0],:shape[1]];dy,dx=yy-cy,xx-cx
    rad=np.interp(np.arctan2(dy,dx),ANGLES,edge,period=2*np.pi)*r
    return np.hypot(dy,dx)<=rad
