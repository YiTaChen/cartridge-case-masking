"""Optional image-probability shape refinement selected on development items."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

def ellipse_post(field,threshold,smooth,component,mode,base_post):
    """Preserve local evidence while extending a strongly supported elongated candidate."""
    if not mode:
        return base_post(field,threshold,smooth,component)
    initial=base_post(field,threshold,smooth,max(component,1))
    if initial.sum()<8:
        return initial
    rr,cc=np.where(initial)
    a=np.column_stack((rr,cc))
    cov=np.cov(a.T)
    eigen, basis=np.linalg.eigh(cov)
    if eigen[-1] < 1.45*max(.25,eigen[0]):
        return initial
    ny,nx=basis[:,1]
    softened=ndi.gaussian_filter(field,max(.40,smooth))
    if mode in (1,2):
        # Average aligned evidence along the learned axis without bridging low-support gaps.
        grid=np.indices(field.shape).astype(np.float32)
        step=np.array([ny,nx],np.float32)[:,None,None]
        offsets=(-5,-3,-1,1,3,5) if mode==1 else (-8,-5,-2,2,5,8)
        reinforced=(2*softened+sum(ndi.map_coordinates(softened,grid+step*i,order=1,mode='nearest') for i in offsets))/(2+len(offsets))
        combined=.57*softened+.43*reinforced
        total=combined>max(.28,threshold-(.025 if mode==1 else .045))
        cropped=ndi.binary_propagation(initial & total,mask=total)&(softened>threshold-.20)
        return cropped
    # A smooth boundary can fill locally weak interior pixels if joined to the original component.
    grow=ndi.binary_fill_holes(ndi.binary_closing(initial,iterations=2 if mode==3 else 3))
    if np.sum(grow)>np.sum(initial)*1.42:
        return initial
    floor=max(.32,threshold-(.17 if mode==3 else .24))
    return initial | (grow & (softened>=floor))
