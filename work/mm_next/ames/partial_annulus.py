"""Trace an annular analysis ROI when the centre of a surface scan is unmeasured.

The two contours come from a directional relief derived from the surface, or the
supplied relief image alone. The stored X3P annotation is never an input.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIZE = 256
ANGLES = np.arange(256) * (2*np.pi/256)
RADII = np.arange(int(.88*SIZE))


def _central_void(smoothed):
    components, count = ndi.label(smoothed < .019)
    if not count:
        return None
    candidates = np.unique(components[SIZE//2-35:SIZE//2+35, SIZE//2-35:SIZE//2+35])
    candidates = candidates[candidates != 0]
    if not len(candidates):
        return None
    area = np.bincount(components.ravel())
    hole = components == candidates[np.argmax(area[candidates])]
    fraction = hole.mean()
    if not .035 <= fraction <= .22 or hole[[0,-1],:].any() or hole[:,[0,-1]].any():
        return None
    center = ndi.center_of_mass(hole)
    if max(abs(x/SIZE-.5) for x in center) > .22:
        return None
    return center, fraction, hole


def _trace(scores, permitted, penalty):
    """Maximum-evidence closed contour; limit jumps between adjacent angular sectors."""
    lo, hi = np.flatnonzero(permitted)[[0,-1]]
    band = scores[:, lo:hi+1]
    radii = np.arange(band.shape[1])
    offsets = np.arange(-4,5)
    source = radii[None,:] + offsets[:,None]
    inside = (source>=0) & (source<len(radii))
    source = source.clip(0,len(radii)-1)
    cost = penalty*(np.abs(offsets)+.1*offsets**2)
    transition = np.where(inside,cost[:,None],1e5)
    ns = len(band)
    next_score = band[0].copy()
    predecessors = []
    # Two turns put both ends of the displayed contour away from the free endpoints.
    for sector in np.arange(1,ns*2) % ns:
        options = next_score[source]-transition
        best = options.argmax(axis=0)
        predecessors.append(source[best,radii])
        next_score = band[sector]+options[best,radii]
    index = next_score.argmax()
    backwards = [index]
    for previous in reversed(predecessors):
        index = previous[index]
        backwards.append(index)
    central_turn = np.asarray(backwards[::-1])[ns//2:ns//2+ns]
    return np.roll(central_turn,ns//2)+lo


def _mask_from_contours(center, inner, outer, shape):
    y,x = np.indices((SIZE,SIZE))
    angle = np.arctan2(y-center[0], x-center[1])*(len(ANGLES)/(2*np.pi))
    dist = np.hypot(y-center[0],x-center[1])
    limits = [np.interp(angle.ravel(),np.arange(len(ANGLES)),curve,period=len(ANGLES)).reshape(dist.shape)
              for curve in (inner,outer)]
    signed = np.minimum(dist-limits[0],limits[1]-dist).astype('f4')
    return np.asarray(Image.fromarray(signed).resize((shape[1],shape[0]),Image.Resampling.BILINEAR)) >= 0


def predict_partial_annulus(grey, output_shape=None, height_valid=None):
    """Return None when the measured-ring morphology is unsupported, for legacy fallback."""
    if height_valid is not None and np.mean(height_valid) > .86:
        return None
    h,w = grey.shape
    if min(h,w)<64 or not .72 <= w/h <= 1.39:
        return None
    im = np.asarray(Image.fromarray(np.asarray(grey,dtype='f4')).resize((SIZE,SIZE),Image.Resampling.BILINEAR))
    if not .16 <= np.mean(im < .04) <= .76:
        return None
    smoothed = ndi.uniform_filter(im,3)
    located = _central_void(smoothed)
    if located is None:
        return None
    center, void_fraction, hole = located
    valid_fraction_in_void = None
    if height_valid is not None:
        support = np.asarray(Image.fromarray(np.asarray(height_valid,bool)).resize((SIZE,SIZE),Image.Resampling.NEAREST))
        valid_fraction_in_void = float(np.mean(support[hole]))
        if valid_fraction_in_void > .30:
            return None
    void_radius = np.sqrt(np.sum(hole)/np.pi)
    coords = np.array([center[0] + np.sin(ANGLES[:,None])*RADII,
                       center[1] + np.cos(ANGLES[:,None])*RADII])
    rays = ndi.map_coordinates(smoothed,coords,order=1,mode='constant')
    modes = ('wrap','nearest')
    detail = ndi.gaussian_filter(rays,(2,1),mode=modes)
    broad = ndi.gaussian_filter(rays,(3,4),mode=modes)
    following = ndi.uniform_filter1d(detail,9,axis=1,mode='nearest')
    # The outer edge of the sloping pin wall has a dark groove. Reject the earlier
    # void-to-wall transition, where the radial strip immediately inside is still dark.
    trough = ndi.minimum_filter1d(detail,5,axis=1)
    evidence = np.roll(detail,-4,1) - np.roll(trough,2,1)
    evidence += .22*(np.roll(broad,-5,1) - np.roll(broad,3,1))
    evidence -= .35*((RADII-1.67*void_radius)/(.08*SIZE))**2
    inner_wall = np.roll(ndi.maximum_filter1d(broad,9,axis=1),10,1)
    evidence -= 1.7*np.maximum(0,.24-inner_wall)
    evidence -= np.clip((.12 - np.roll(broad,10,1))*2,0,.25)
    allowed = (RADII>max(.19*SIZE,1.06*void_radius)) & (RADII<min(.45*SIZE,2.15*void_radius))
    inner = _trace(evidence,allowed,.06)+1.
    # Follow the outer transition from measured texture to background. Ignore the
    # intervening dark groove even when it creates the image's stronger gradient.
    outer_evidence = .75*(np.roll(broad,5,1)-np.roll(broad,-4,1)) + .15-np.roll(following,-9,1)
    outer_evidence -= .002*(RADII-.50*SIZE)
    outer_evidence[RADII[None,:] < inner[:,None]+3] = -9
    outer = _trace(outer_evidence,(RADII>.19*SIZE)&(RADII<.82*SIZE),.06)-1.5
    bins = np.arange(len(ANGLES))
    exterior_step = detail[bins,(outer-4).astype(int)] - detail[bins,(outer+10).astype(int)]
    supported = float(np.mean(exterior_step>.12))
    if supported < .54 or np.mean(outer>inner+6)<.72:
        return None
    mask = _mask_from_contours(center,inner,outer,output_shape or grey.shape)
    if height_valid is not None:
        mask &= height_valid
    coverage = float(np.mean(mask))
    if not .055 <= coverage <= .71:
        return None
    return dict(red=mask, status='annular_breech_face_roi_candidate', confidence=None,
                diagnostics=dict(route='partial_surface_radial_contours',working_grid=[SIZE,SIZE],
                                 center_xy_256=[float(center[1]),float(center[0])],
                                 central_void_fraction=float(void_fraction),
                                 valid_fraction_in_void=valid_fraction_in_void,
                                 exterior_supported_angles_fraction=supported,
                                 median_inner_radius_256=float(np.median(inner)),
                                 median_outer_radius_256=float(np.median(outer)),
                                 area_fraction_before_gate=coverage))
