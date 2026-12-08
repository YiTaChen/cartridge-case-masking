"""Recover photographed coarse ROIs when a crop breaks the native camera aspect ratio."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
from scipy.special import expit

from coarse_boundaries import SIZE, convolution, thumbnail, upsample


@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name('crop-weights.npz'), allow_pickle=False) as p:
        return {k: np.ascontiguousarray(p[k]) for k in p.files}


def fields(raw):
    p=weights()
    def stage(image, name, stride=1):
        for index, step in enumerate((stride,1)):
            v=convolution(image,p[f'{name}{index}w'],p[f'{name}{index}b'],step)
            image=v*expit(v)
        return image
    h,w=raw.shape
    yy,xx=np.mgrid[:h,:w]
    lo,hi=np.percentile(raw,(1,99))
    light=np.clip((raw.astype('f')-lo)/max(20.,hi-lo),0,1)*2-1
    a=stage(np.ascontiguousarray(np.stack((light,2*xx/(w-1)-1,2*yy/(h-1)-1),-1),dtype='f'),'first',2)
    b=stage(a,'second',2)
    c=stage(b,'third',2)
    d=stage(c,'context',2)
    for skip,name in ((c,'decode3'),(b,'decode2'),(a,'decode1')):
        d=stage(np.concatenate((upsample(d),skip),axis=-1),name)
    return expit(d@p['outw'].T+p['outb'])


def circle_from_field(field, aspect):
    """Fit only visible contour samples in physical (isotropic pixel) coordinates."""
    h,w=field.shape
    region=field>=.5
    edge=region & ~binary_erosion(region)
    edge[[0,-1],:]=False
    edge[:,[0,-1]]=False
    ey,ex=np.nonzero(edge)
    if len(ey)<16:
        return None
    yy,xx=np.mgrid[:h,:w]
    scale=aspect*h/w
    x=(ex+.5)*scale
    y=ey+.5
    cx=(xx[region].mean()+.5)*scale
    cy=yy[region].mean()+.5
    r=np.sqrt(region.sum()*scale/np.pi)
    def residual(c):
        return np.hypot(x-c[0],y-c[1])-c[2]
    fitted=least_squares(residual,(cx,cy,r),loss='soft_l1',f_scale=.8,max_nfev=35)
    cx,cy,r=fitted.x
    if not .03*h<r<.85*max(h,w*scale):
        return None
    included=np.hypot((xx+.5)*scale-cx,yy+.5-cy)<=r+.35
    overlap=2*np.count_nonzero(region&included)/max(1,region.sum()+included.sum())
    if overlap<.86:
        return None
    return (cx/h,cy/h,(r+.35)/h)


def paint(shape,circle):
    h,w=shape
    cx,cy,r=circle
    x=(np.arange(w)+.5)/h-cx
    y=(np.arange(h)+.5)/h-cy
    return y[:,None]**2+x[None,:]**2<=r**2


def adjusted(grey):
    h,w=grey.shape
    aspect=w/h
    if abs(aspect/(SIZE[0]/SIZE[1])-1)<=.10:
        return None
    thumb=thumbnail(grey)
    if np.ptp(np.percentile(thumb,(1,99)))<16:
        return None
    distribution=(fields(thumb)+fields(thumb[::-1,::-1])[::-1,::-1])*.5
    outer,inner=[circle_from_field(distribution[...,i],aspect) for i in range(2)]
    if outer is None or inner is None:
        return None
    if not (.12 < inner[2]/outer[2] < .79):
        return None
    if np.hypot(outer[0]-inner[0],outer[1]-inner[1])+inner[2]>.96*outer[2]:
        return None
    return outer,inner


def update_single(work,packet):
    """The caller supplies its camera-aligned copy. It handles the inverse transform."""
    circles=adjusted(work)
    if circles is None:
        return False
    outer,inner=(paint(work.shape,c) for c in circles)
    for key,mask in (('red',outer&~inner),('cyan',inner)):
        slot=packet['layers'][key]
        slot.mask=mask
        slot.status='candidate'
        slot.confidence=None
        slot.reason='從裁切照片的可見輪廓定位底火與擊針粗區域'
    packet['diagnostics']['photoCropBoundaries']={'applied':True,'circlesInImageHeights':circles}
    return True


def pair_masks(single,paired):
    """Anchor pair fusion to the measured single-view estimate in the side camera frame."""
    if not paired['diagnostics'].get('pair_used'):
        return paired
    result=dict(paired)
    if single['layers']['red'].mask is None or single['layers']['cyan'].mask is None:
        return paired
    base=single['layers']['cyan'].mask
    extra=paired['cyan']
    if extra is None or not extra.any():
        return paired
    def describe(mask):
        # Each registered ROI is circular on the source grid and can thus be interpolated
        # without resampling the retained optical photograph.
        yy=np.flatnonzero(mask.any(axis=1))
        xx=np.flatnonzero(mask.any(axis=0))
        return np.array([.5*(xx[0]+xx[-1]+1),.5*(yy[0]+yy[-1]+1),
                         .25*(xx[-1]-xx[0]+yy[-1]-yy[0]+2)])/mask.shape[0]
    if not base.any():
        return paired
    a=describe(base)
    b=describe(extra)
    distance=np.hypot(a[0]-b[0],a[1]-b[1])+abs(a[2]-b[2])
    if distance<.35*a[2] and not single['diagnostics'].get('cyan_inner_rim',{}).get('applied'):
        inner=paint(base.shape,.8*a+.2*b)
    else:
        inner=base
    outer=single['layers']['red'].mask|base
    result.update(red=outer&~inner,cyan=inner)
    result['diagnostics']=dict(paired['diagnostics'],singleImageAnchored=True)
    return result
