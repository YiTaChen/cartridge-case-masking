"""Descriptive geometry checks for localized Ames candidates."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SECTORS=72
STEP_DEGREES=360//SECTORS
NEAR_RING_DEGREES=315
MIN_COVERED_FIELD=330
WARNING='近整圈，需核對局部刮紋'


def longest_gap(covered):
    missing=~covered
    if missing.all():
        return len(covered)*STEP_DEGREES
    first=int(np.flatnonzero(covered)[0])
    longest=0
    current=0
    for empty in np.roll(missing,-first):
        current=current+1 if empty else 0
        longest=max(longest,current)
    return longest*STEP_DEGREES


def green_coverage(cyan,green,valid=None):
    """Describe angular green coverage around the same-grid cyan component.

    A sector is evaluated only when most of the measured annular sector lies on
    valid pixels. The check carries no model score and never edits the rasters.
    """
    if cyan is None or green is None or cyan.shape!=green.shape or cyan.ndim!=2:
        return {'status':'insufficient','reason':'缺少同格網的青色或綠色候選'}
    measured=np.ones(cyan.shape,bool) if valid is None else np.asarray(valid,dtype=bool)
    selected=np.asarray(cyan,dtype=bool)&measured
    texture=np.asarray(green,dtype=bool)&measured
    if selected.sum()<25 or texture.sum()<25:
        return {'status':'insufficient','reason':'青色或綠色候選像素不足'}
    labels,count=ndi.label(selected,np.ones((3,3),np.uint8))
    areas=np.bincount(labels.ravel(),minlength=count+1)
    areas[0]=0
    major=int(areas.argmax())
    if areas[major]<.7*selected.sum():
        return {'status':'insufficient','reason':'青色沒有占優勢的連通區中心'}
    cy,cx=ndi.center_of_mass(labels==major)
    equivalent=np.sqrt(areas[major]/np.pi)
    y,x=np.ogrid[:cyan.shape[0],:cyan.shape[1]]
    dy,dx=y-cy,x-cx
    radius=np.hypot(dx,dy)
    observed=radius[texture]
    lo,hi=np.quantile(observed,(.05,.95))
    lo=max(.52*equivalent,float(lo)-1.5)
    hi=min(3.*equivalent,float(hi)+1.5)
    if hi-lo<max(2.,.06*equivalent):
        return {'status':'insufficient','reason':'預測綠色缺少能分辨的徑向帶'}
    band=(radius>=lo)&(radius<=hi)
    angular=(np.arctan2(dy,dx)%(2*np.pi))*SECTORS/(2*np.pi)
    bins=np.minimum(SECTORS-1,np.floor(angular).astype(np.int16))
    valid_area=np.bincount(bins[band&measured],minlength=SECTORS)
    green_area=np.bincount(bins[band&texture],minlength=SECTORS)
    nominal=np.pi*(hi*hi-lo*lo)/SECTORS
    evaluable=valid_area>=max(3,.64*nominal)
    occupied=evaluable&(green_area>=np.maximum(3,.08*valid_area))
    angle=int(occupied.sum()*STEP_DEGREES)
    assessable=int(evaluable.sum()*STEP_DEGREES)
    gap=longest_gap(occupied)
    if assessable<MIN_COVERED_FIELD:
        status='insufficient'
    elif angle>=NEAR_RING_DEGREES and gap<=45:
        status='near_ring_review'
    else:
        status='measured'
    result=dict(status=status,coverageDegrees=angle,evaluableDegrees=assessable,largestGapDegrees=gap,
                centerXY=[round(float(cx),2),round(float(cy),2)],radiusRangePx=[round(lo,2),round(hi,2)],
                sectorWidthDegrees=STEP_DEGREES,warningThresholdDegrees=NEAR_RING_DEGREES,
                validity='X3P validity bitmap' if valid is not None else 'raster support')
    if status=='near_ring_review':
        result['warning']=WARNING
    elif status=='insufficient':
        result['reason']='可評角度不足以可靠檢查近整圈'
    return result
