"""Frozen, label-independent descriptors of the encoded 112-pixel height crop."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

N=112
Y,X=np.indices((N,N),dtype=np.float32)
X-=55.5;Y-=55.5
R=np.hypot(X,Y)
DX=X/np.maximum(1,R)
DY=Y/np.maximum(1,R)


def unit(array):
    a,b=np.percentile(array,(3,97))
    return np.clip((array-a)/max(.0001,b-a),-2,3).astype('f')


def stack(feat):
    g,texture,edge=feat.astype(np.float32)
    out=[g,texture,edge,R/N,DX*DX-DY*DY,2*DX*DY]
    contrast=[]
    for a in (g,texture,edge):
        for sigma in (.85,2.,4.,8.):
            sm=nd.gaussian_filter(a,sigma)
            diff=a-sm
            out.extend((sm,diff,nd.gaussian_filter(diff*diff,sigma)**.5))
        for sigma in (1.,3.):
            gy,gx=np.gradient(nd.gaussian_filter(a,sigma))
            n=(gy*gy+gx*gx)**.5
            radial=gy*DY+gx*DX
            tangent=-gy*DX+gx*DY
            aa,bb,cc=(nd.gaussian_filter(v,sigma*2) for v in (gx*gx,gy*gy,gx*gy))
            strength=(aa+bb)**.5
            coherence=np.hypot(aa-bb,2*cc)/np.maximum(aa+bb,1e-8)
            orient=((aa-bb)*(DX*DX-DY*DY)+(2*cc)*(2*DX*DY))/np.maximum(aa+bb,1e-8)
            out.extend((n,radial,tangent,strength,coherence,orient))
            if a is g and sigma==1.:
                contrast=[n,strength,coherence,orient]
    gy,gx=np.gradient(nd.gaussian_filter(g,1.2))
    out.extend([unit(a) for a in contrast])
    for radius in (2.,4.,7.,12.):
        near=nd.map_coordinates(g,[Y+55.5-radius*DY,X+55.5-radius*DX],order=1,mode='nearest')
        far=nd.map_coordinates(g,[Y+55.5+radius*DY,X+55.5+radius*DX],order=1,mode='nearest')
        e=nd.map_coordinates(edge,[Y+55.5-radius*DY,X+55.5-radius*DX],order=1,mode='nearest')
        out.extend((near,far,far-near,e))
    return np.stack(out,axis=-1).astype('f')


