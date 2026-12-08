"""Avoid assigning a continuous central measurement gap to the firing-pin depression."""
import numpy as np
from scipy import ndimage as ndi

def surface_gap(pixels):
    image=np.asarray(pixels)
    if image.ndim==3:
        if np.max(np.ptp(image[::12,::12,:3].astype(np.int16),axis=2))>3:return None
        image=image[...,0]
    if image.dtype!=np.uint8 or min(image.shape)<64:return None
    # NIST-style raster exports use zero for unavailable slope samples. Isolated
    # black texture and directional shadows are much smaller than the target gap.
    step=max(1,round(min(image.shape)/260))
    small=image[::step,::step]
    zero=small==0
    if zero.sum()<.005*zero.size:return None
    sy,sx=small.shape;yy,xx=np.ogrid[:sy,:sx]
    center=np.hypot((yy-(sy-1)/2)/min(sy,sx),(xx-(sx-1)/2)/min(sy,sx))<.30
    d=ndi.distance_transform_edt(zero)
    y,x=np.unravel_index(np.argmax(d*center),small.shape)
    if d[y,x]<.045*min(sy,sx):return None
    labels,_=ndi.label(zero)
    comp=labels==labels[y,x]
    if comp[0].any() or comp[-1].any() or comp[:,0].any() or comp[:,-1].any():return None
    if not .005<comp.mean()<.19:return None
    surroundings=ndi.binary_dilation(comp,iterations=max(3,int(d[y,x]/2)))&~comp
    if np.percentile(small[surroundings],50)<30 or np.percentile(small[surroundings],85)-np.percentile(small[surroundings],15)<12:return None
    core=image==0
    seed=np.zeros_like(core);seed[y*step,x*step]=True
    return ndi.binary_propagation(seed,mask=core)

def apply(pixels,masks,statuses,confidence,scopes,diagnostics):
    hole=surface_gap(pixels)
    if hole is None:return
    counts={}
    for key in ('cyan','drag','green'):
        layer=masks.get(key)
        if layer is None or not np.any(layer):continue
        original=np.asarray(layer,bool);conflict=original&hole
        if not conflict.any():continue
        counts[key]=int(conflict.sum())
        updated=original&~hole
        if key in ('cyan','drag') and conflict.sum()>=.45*original.sum():
            updated=np.zeros_like(original)
        masks[key]=updated
        if not updated.any():
            statuses[key]='review_flat_center';confidence[key]=None;scopes[key]='中央缺少可判讀的表面紋理'
    if counts:diagnostics['centralFlatSupport']={'pixels':int(hole.sum()),'overlap':counts}
