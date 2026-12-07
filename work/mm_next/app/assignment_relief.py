"""Evidence-based geometry for textured, grayscale cartridge relief renderings."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


BEARINGS = np.arange(96) * (2*np.pi/96)
UNIT = np.column_stack((np.sin(BEARINGS), np.cos(BEARINGS)))
HARMONICS = np.column_stack((np.ones_like(BEARINGS), np.cos(BEARINGS), np.sin(BEARINGS),
                             np.cos(2*BEARINGS), np.sin(2*BEARINGS)))


def polar(image, centers, radii):
    points = np.asarray(centers)[...,None,None,:] + radii[:,None,None]*UNIT
    y, x = np.moveaxis(points, -1, 0)
    inside = (y>=0)&(x>=0)&(y<image.shape[0]-1)&(x<image.shape[1]-1)
    return ndi.map_coordinates(image,(y,x),order=1,mode='nearest'), inside


def fit_boundary(image, center, span, limits, rising):
    """Locate a common center and scale from contrast across the whole circumference."""
    short = min(image.shape)
    center = np.asarray(center)
    offset = np.linspace(-span,span,9)
    grid = np.stack(np.meshgrid(offset,offset),axis=-1).reshape(-1,2)
    centers = center + grid[np.linalg.norm(grid,axis=1)<=span+.01]
    radii = np.arange(*limits,1.)
    shift = max(2,round(short*(.025 if rising else .035)))
    if radii.size <= 2*shift:
        return None
    values, visible = polar(image,centers,radii)
    contrast = (values[:,2*shift:]-values[:,:-2*shift])*(1 if rising else -1)
    visible = visible[:,2*shift:]&visible[:,:-2*shift]
    contrast *= visible
    response = np.maximum(contrast,0)
    support = np.mean(contrast>.09,axis=-1)
    score = .52*response.mean(axis=-1) + .48*np.quantile(response,.32,axis=-1)
    score *= .3+.7*support
    score -= .025*np.linalg.norm(centers-center,axis=1)[:,None]/max(span,1.)
    row, column = np.unravel_index(score.argmax(),score.shape)
    return centers[row], radii[shift+column], float(score[row,column]), float(support[row,column])


def angular_filter(radius):
    return ndi.gaussian_filter1d(ndi.median_filter(radius,size=5,mode='wrap'),1.3,mode='wrap')


def contour(radius, usable):
    points = np.flatnonzero(usable)
    return angular_filter(np.interp(np.arange(len(BEARINGS)),points,radius[points],period=len(BEARINGS)))


def first_run(condition):
    supported = condition[:-4] & condition[2:-2] & condition[4:]
    return supported.argmax(axis=0), supported.any(axis=0)


def inner_boundaries(gray, center, radius, outer):
    """Separate the darker cavity from the higher, brighter textured face."""
    radii = np.arange(.38*radius,min(2.65*radius,.94*outer),.5)
    near = (radii>.52*radius)&(radii<.90*radius)
    far = radii>1.53*radius
    if near.sum()<3 or far.sum()<5:
        return None
    values, visible = polar(gray,center,radii)
    dark = np.quantile(values[near],.36,axis=0)
    face = np.quantile(values[far],.76,axis=0)
    contrast = face-dark
    cutoff = dark+.46*contrast
    cutoff = np.clip(cutoff,np.median(cutoff)-.065,np.median(cutoff)+.065)
    crossing, good = first_run((values>=cutoff)&visible&(radii[:,None]>.66*radius))
    good &= contrast>.17
    if good.mean()<.75:
        return None
    cavity = contour(radii[crossing],good)
    face_cutoff = dark+.87*contrast
    start = cavity[:,None].T+max(1.5,.055*radius)
    rim, trace = first_run((values>=face_cutoff)&visible&(radii[:,None]>=start))
    trace &= good & (radii[rim] <= cavity+.68*radius)
    fallback = cavity+max(3.,.35*radius)
    shoulder = angular_filter(np.where(trace,radii[rim],fallback))
    return cavity, shoulder, float(good.mean()), float(np.median(contrast))


def outer_boundary(gray, center, radius):
    """Follow the first sustained fall from the textured endface, before the scan rim."""
    radii = np.arange(.58*radius,1.30*radius,.60)
    values, visible = polar(gray,center,radii)
    plateau = np.quantile(values[(radii>.68*radius)&(radii<.91*radius)],.73,axis=0)
    cutoff = plateau-.17
    crossings, found = first_run((values<=cutoff)&visible&(radii[:,None]>=.82*radius))
    found &= plateau>.49
    if found.mean()<.66:
        return None
    return contour(radii[crossings],found), float(found.mean()), float(np.median(plateau))


def region(shape,center,radii):
    y,x = np.ogrid[:shape[0],:shape[1]]
    y,x = y-center[0],x-center[1]
    bearings = np.arctan2(y,x) * len(BEARINGS)/(2*np.pi) % len(BEARINGS)
    boundary = np.interp(bearings,np.arange(len(BEARINGS)+1),np.r_[radii,radii[0]])
    return np.hypot(y,x)<=boundary


def lobe_direction(boundary):
    """Remove low-order eccentricity and measure a localized positive extension."""
    median = np.quantile(boundary,.42)
    baseline = np.full_like(boundary,median)
    for _ in range(9):
        error = np.maximum(boundary-baseline,0)
        weights = .075+.925*np.exp(-(error/max(2.,.075*median))**2)
        system = (HARMONICS.T*weights)@HARMONICS+np.diag([0.,.01,.01,4.,4.])
        baseline = HARMONICS@np.linalg.solve(system,(HARMONICS.T*weights)@boundary)
    excess = np.maximum(boundary-baseline-.10*median,0)
    indices = np.flatnonzero(excess>0)
    if not 4<=len(indices)<=30:
        return None
    signal = excess@UNIT
    concentration = np.linalg.norm(signal)/max(1.e-6,excess.sum())
    if concentration<.82 or np.max(excess)<.19*median:
        return None
    return signal/np.linalg.norm(signal)


def separate_bowl(gray, center, axis, inside, radius):
    """Find the transition from the smooth proximal bowl to the distal track."""
    normal = np.array((-axis[1],axis[0]))
    steps = np.linspace(-.30,1.02,57)*radius
    offsets = np.linspace(-.40,.40,13)*radius
    points = center + steps[:,None,None]*axis + offsets[None,:,None]*normal
    values = ndi.map_coordinates(gray,np.moveaxis(points,-1,0),order=1,mode='nearest')
    intensity = ndi.gaussian_filter1d(np.median(values,axis=1),1.4)
    # A saddle before the distal continuation is a stronger cut cue than the bowl silhouette.
    minima = np.flatnonzero((intensity[1:-1]<=intensity[:-2])&(intensity[1:-1]<intensity[2:]))+1
    eligible = minima[(steps[minima]>.43*radius)&(steps[minima]<.92*radius)]
    seam = steps[eligible[0]] if eligible.size else .62*radius
    y,x = np.ogrid[:gray.shape[0],:gray.shape[1]]
    axial = (y-center[0])*axis[0]+(x-center[1])*axis[1]
    distal = inside&(axial>=seam)
    # The darker upstream wall does not establish a separate shear. Follow the
    # descending crest on multiple parallel profiles rather than fill the whole bowl.
    focal = np.flatnonzero((steps>-.21*radius)&(steps<.27*radius))
    crest = focal[np.argmax(intensity[focal])]
    descent = intensity[crest]-np.interp(seam,steps,intensity)
    proximal = None
    if descent>=.055:
        lanes = np.linspace(-.93,.93,45)*radius
        patch = center + steps[:,None,None]*axis + lanes[None,:,None]*normal
        shading = ndi.map_coordinates(gray,np.moveaxis(patch,-1,0),order=1,mode='nearest')
        shading = ndi.gaussian_filter(shading,(1.2,1.4))
        crests = focal[shading[focal].argmax(axis=0)]
        drops = shading[crests,np.arange(len(lanes))]-shading[np.argmin(abs(steps-seam))]
        strength = np.clip((drops-.018)/.065,0.,1.)
        start = ndi.gaussian_filter1d(strength*steps[crests]+(1-strength)*seam,1.2)
        tangent = (y-center[0])*normal[0]+(x-center[1])*normal[1]
        entrance = np.interp(tangent,lanes,start,left=seam,right=seam)
        proximal = inside & (axial>=entrance) & ~distal
    points = np.argwhere(distal)
    if not len(points):
        return None
    position = (points-center)@axis
    tip_zone = points[position>=np.quantile(position,.97)]
    tip_target = np.median(tip_zone,axis=0)
    tip = tip_zone[np.argmin(np.linalg.norm(tip_zone-tip_target,axis=1))]
    if len(points)<.12*int(inside.sum()) or float((tip-center)@axis)<1.28*radius:
        return None
    return proximal,distal,tip,float(seam)


def aperture_ridge(gray, center, cavity, shoulder, direction):
    """Retain a narrow, circumferential crest with visible rise and fall."""
    radius = float(np.median(cavity))
    if direction is None:
        return None
    radii = np.arange(max(3,.77*radius),1.70*radius,.60)
    samples, visible = polar(gray,center,radii)
    reach = max(2,round(.065*radius/.60))
    crest = np.minimum(samples-np.roll(samples,reach,axis=0),samples-np.roll(samples,-reach,axis=0))
    band = (radii[:,None]>cavity+.09*radius)&(radii[:,None]<shoulder+.09*radius)
    crest[(~visible)|(~band)] = 0
    crest[:reach] = crest[-reach:] = 0
    crest = ndi.gaussian_filter(crest,(.7,1.4),mode=('nearest','wrap'))
    peak = crest.max(axis=0)
    opposite = (UNIT@direction)<-.45
    seed = (peak > .013)&opposite
    if np.count_nonzero(seed)<6 or np.quantile(peak[opposite],.75)<.018:
        return None
    # The outer lip is the visible crest, not the broader illuminated wall.
    picked = radii[crest.argmax(axis=0)]
    connection = (abs(picked-np.roll(picked,1))<.10*radius)|(abs(picked-np.roll(picked,-1))<.10*radius)
    weak = (peak>.006)&connection&opposite
    support = ndi.binary_propagation(np.tile(seed,3),mask=np.tile(seed|weak,3))
    supported=support[len(BEARINGS):2*len(BEARINGS)]
    centerline = angular_filter(np.where(supported,picked,.5*(cavity+shoulder)))
    outer = region(gray.shape,center,centerline+.064*radius)
    inner = region(gray.shape,center,centerline-.064*radius)
    y,x = np.ogrid[:gray.shape[0],:gray.shape[1]]
    theta = np.arctan2(y-center[0],x-center[1]) * len(BEARINGS)/(2*np.pi) % len(BEARINGS)
    return outer&~inner&supported[np.rint(theta).astype(int)%len(BEARINGS)]


def predict(image):
    """Return reviewable geometry on the original raster or abstain when evidence is weak."""
    raster = np.asarray(image)
    if raster.ndim not in (2,3):
        return None
    original = Image.fromarray(raster).convert('RGB')
    if min(original.size)<96:
        return None
    preview = original.copy()
    preview.thumbnail((330,330),Image.Resampling.LANCZOS)
    rgb = np.asarray(preview,dtype=np.float32)/255
    if np.mean(np.ptp(rgb,axis=-1)>.06)>.04:
        return None
    raster = np.asarray(preview.convert('L'),dtype=np.float32)/255
    short = min(raster.shape)
    gray = ndi.gaussian_filter(raster,.008*short)
    outer = fit_boundary(gray,(np.array(gray.shape)-1)/2,.18*short,(.26*short,.62*short),False)
    if outer is None:
        return None
    center,radius,contrast,support = outer
    if contrast<.105 or support<.62:
        return None
    pin = fit_boundary(gray,center,.40*radius,(.07*short,.25*short),True)
    if pin is None:
        return None
    origin,anchor,inner_contrast,inner_support = pin
    if inner_contrast<.105 or inner_support<.64:
        return None
    boundaries = inner_boundaries(gray,origin,anchor,radius)
    outside = outer_boundary(gray,center,radius)
    if boundaries is None or outside is None:
        return None
    cavity,shoulder,inner_share,range_signal = boundaries
    rim,outer_share,face_luma = outside
    pin_radius = float(np.quantile(cavity,.38))
    if face_luma<.64 or range_signal<.25 or not .28<pin_radius/np.median(rim)<.55:
        return None
    # Colored/rasterized height palettes and broad shadow photographs can have nested edges too.
    # Require matte texture on the bright annulus and the absence of a near-black filled bowl.
    hollow = region(gray.shape,origin,.69*cavity)
    plate = region(gray.shape,center,rim)
    flat = region(gray.shape,center,.87*rim)&~region(gray.shape,origin,shoulder)
    if flat.sum()<80 or np.median(gray[hollow])<.17:
        return None
    fine = np.abs(raster-ndi.gaussian_filter(raster,.92))
    if np.quantile(fine[flat],.70)<.022 or np.median(gray[flat])<.64:
        return None
    red = plate&~region(gray.shape,origin,shoulder)
    if red.sum()<.16*plate.sum():
        return None
    inside = region(gray.shape,origin,cavity)
    direction = lobe_direction(cavity)
    parts = None if direction is None else separate_bowl(gray,origin,direction,inside,pin_radius)
    proposed = {'red':red,'cyan':inside,'green':None,'drag':None,'purple':None}
    info = {'outerSupport':outer_share,'cavitySupport':inner_share,'hasDistalTrace':parts is not None,
            'plateTexture':float(np.quantile(fine[flat],.70))}
    marker = None
    if parts is not None:
        proximal,distal,tip,seam = parts
        proposed.update(cyan=distal,drag=distal,purple=proximal)
        green = aperture_ridge(gray,origin,cavity,shoulder,direction)
        if green is not None and green.any():
            proposed['green'] = green&~red&~inside
        info.update(transitionRadius=seam,layerStyle='assignment_illustration',
                    purpleIdentity='review_appearance_proxy')
        height,width = gray.shape
        marker = {'origin':[(float(origin[1])+.5)/width,(float(origin[0])+.5)/height],
                  'tip':[(float(tip[1])+.5)/width,(float(tip[0])+.5)/height],
                  'circleRadius':.34*pin_radius/short}
    masks = {
        key:np.asarray(Image.fromarray(mask).resize(original.size,Image.Resampling.NEAREST)).astype(bool)
        if mask is not None and mask.any() else None
        for key,mask in proposed.items()
    }
    return {'masks':masks,'diagnostics':info,'dragDirection':marker}
