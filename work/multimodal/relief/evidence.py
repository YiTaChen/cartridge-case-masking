"""Conservative, polarity-aware cue proposals on single projected slope rasters."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from PIL import Image

WORK_SHORT_SIDE=128
WORK_LONG_LIMIT=512
ANGLES=np.linspace(0,2*np.pi,72,endpoint=False)
XX=np.cos(ANGLES)
YY=np.sin(ANGLES)


def _samples(a,x,y):
    return ndi.map_coordinates(a,(y,x),order=1,mode='nearest')


def _stats(arr):
    return float(np.median(arr)),float(np.median(np.abs(arr-np.median(arr)))*1.4826)


def _contour(g,edge,ring):
    mid_y,mid_x=(np.asarray(g.shape)-1)/2
    cy,cx=mid_y,mid_x
    expected=None
    if ring is not None and ring.any():
        closed=ndi.binary_closing(ring,iterations=2)
        hole=ndi.binary_fill_holes(closed)&~closed
        lab,num=ndi.label(hole)
        if num:
            counts=np.bincount(lab.ravel());counts[0]=0
            h=lab==counts.argmax()
            if 70<h.sum()<2800:
                cy,cx=ndi.center_of_mass(h)
                expected=np.sqrt(h.sum()/np.pi)
    if np.hypot(cx-mid_x,cy-mid_y)>30:
        return None,{'reason':'off-center prior', 'center':[float(cx),float(cy)]}
    rs=np.arange(max(7,(expected or 18)*.59),min(41,(expected or 21)*1.51),.65)
    base,noise=_stats(edge[18:-18,18:-18])
    floor=max(.017,base+1.20*noise)
    shifts=np.linspace(-3,3,3) if expected else np.linspace(-10,10,5)
    best=None
    for sy in shifts:
        for sx in shifts:
            xs=cx+sx+XX[:,None]*rs
            ys=cy+sy+YY[:,None]*rs
            b=_samples(edge,xs,ys)
            f=np.abs(_samples(g,xs+2.3*XX[:,None],ys+2.3*YY[:,None])-
                     _samples(g,xs-2.3*XX[:,None],ys-2.3*YY[:,None]))*.27
            a=b+f
            for j,r in enumerate(rs):
                subset=np.abs(rs-r)<max(2.5,.20*r)
                peak=np.max(a[:,subset],axis=1)
                # Median evidence in angular sectors limits support from two strong sides.
                support=np.mean(peak>floor)
                # Overlapping circular sectors avoid a boundary tied to the
                # raster's horizontal axis.
                sectors=ndi.median_filter(peak,size=9,mode='wrap')
                score=np.quantile(sectors,.20)+.25*np.median(sectors)+.025*support
                score-= .002*(abs(r-expected) if expected else 0)
                if best is None or score>best[0]:
                    best=(score,r,cx+sx,cy+sy,a,support,sectors)
    if best is None:
        return None,{'reason':'empty plausible search'}
    score,rad,cx,cy,a,support,sectors=best
    diag={'score':float(score),'angular_support':float(support),
          'sectors_above_noise':float(np.mean(sectors>floor)*8), 'center':[float(cx),float(cy)],'radius':float(rad)}
    if support<.61 or diag['sectors_above_noise']<5 or score<.041:
        diag['reason']='insufficient independent angular support'
        return None,diag
    y,x=np.ogrid[:g.shape[0],:g.shape[1]]
    rr=np.hypot(x-cx,y-cy)
    ag=np.mod(np.arctan2(y-cy,x-cx),2*np.pi)*len(ANGLES)/(2*np.pi)
    fitted=[]
    span=np.abs(rs-rad)<max(3.2,.24*rad)
    for row in a:
        fitted.append(rs[np.argmax(np.where(span,row-.0035*np.abs(rs-rad),-10))])
    fitted=ndi.gaussian_filter1d(ndi.median_filter(fitted,size=5,mode='wrap'),1.4,mode='wrap')
    radial_fit=np.interp(ag,np.arange(len(fitted)+1),np.r_[fitted,fitted[0]])
    diag['contour_radius_range']=[float(fitted.min()),float(fitted.max())]
    return rr<=radial_fit,diag


def _green(g,cx,cy,radius):
    # Green evidence is near one radial band across multiple angular runs.
    fine=ndi.gaussian_filter(g,.7)
    broad=ndi.gaussian_filter(g,2.2)
    residual=fine-broad
    yy,xx=np.gradient(residual)
    fine_power=ndi.gaussian_filter(residual**2,1.2)**.5
    sx=ndi.gaussian_filter(xx*xx,1.55)
    sy=ndi.gaussian_filter(yy*yy,1.55)
    sxy=ndi.gaussian_filter(xx*yy,1.55)
    coherence=np.sqrt((sx-sy)**2+4*sxy**2)/(sx+sy+1e-5)
    y,x=np.ogrid[:g.shape[0],:g.shape[1]]
    grid_radius=np.hypot(x-cx,y-cy)
    local=(grid_radius>radius*.80)&(grid_radius<radius*1.28)
    texture=local&(fine_power>max(.017,np.quantile(fine_power[local],.80)))&(coherence>.59)
    n_theta=len(ANGLES)
    rad=np.linspace(.78*radius,1.35*radius,20)
    xs=cx+XX[:,None]*rad
    ys=cy+YY[:,None]*rad
    t=_samples(texture.astype(np.float32),xs,ys)
    ribbon=t.mean(axis=1)
    support=ribbon>.24
    energ=_samples(fine_power,xs,ys)
    # Short repeating structures have multiple energy peaks across angles.
    angular_energy=energ[:,4:17].mean(axis=1)
    segments=[]
    starts=np.flatnonzero(support & ~np.roll(support,1))
    stops=np.flatnonzero(~support & np.roll(support,1))
    for begin in starts:
        length=int(np.min((stops-begin)%n_theta))
        if not 5<=length<=24:
            continue
        arr=(begin+np.arange(length))%n_theta
        vals=angular_energy[arr]
        highs=(angular_energy[arr]>angular_energy[(arr-1)%n_theta])&(
            angular_energy[arr]>angular_energy[(arr+1)%n_theta])
        hikes=int(highs.sum())
        score=float(vals.mean())
        if hikes>=2 and score>.025 and float(coherence[texture].mean())>.67:
            segments.append((arr,score))
    diag={'rim_texture_fraction':float(texture[local].mean()),'supported_segments':len(segments),
          'coherence_median':float(np.median(coherence[local])),
          'limit':'Directional rim texture is a grayscale proposal.'}
    if not segments:
        diag['reason']='no repeated, locally coherent short rim segment'
        return None,diag
    r=grid_radius
    a=np.mod(np.arctan2(y-cy,x-cx),2*np.pi)*n_theta/(2*np.pi)
    sectors=np.zeros(n_theta,bool)
    for ids,_ in segments:
        sectors[ids]=True
    mask=texture&sectors[np.rint(a).astype(int)%n_theta]
    if mask.sum()<8:
        diag['reason']='too few supported pixels'
        return None,diag
    diag['max_short_arc_score']=float(max(score for _,score in segments))
    return mask,diag


def _drag(g,cx,cy,radius):
    offset=np.arange(-5,6)*.88
    best=None
    for theta in np.linspace(0,2*np.pi,72,endpoint=False):
        length=np.linspace(max(9,radius*.79),min(54,radius*2.05),25)
        cs,sn=np.cos(theta),np.sin(theta)
        xs=cx+cs*length[:,None]-sn*offset
        ys=cy+sn*length[:,None]+cs*offset
        swath=_samples(g,xs,ys)
        c=swath[:,4:7].mean(axis=1)
        left=swath[:,:3].mean(axis=1)-c
        right=swath[:,-3:].mean(axis=1)-c
        signed=np.where(np.sign(left)==np.sign(right),np.minimum(abs(left),abs(right)),0)
        supported=signed>=.032
        paired=np.mean(supported)
        polarity=np.sign(np.median((left+right)[supported])) if supported.any() else 0
        if polarity:
            stable=supported & (((left+right)*polarity)>0)
        else:
            stable=supported
        core=np.convolve(stable.astype(np.uint8),np.ones(9),mode='valid')
        continuity=core.max()/9
        score=float(np.percentile(signed,60)*paired*continuity)
        if best is None or score>best[0]:
            best=(score,continuity,paired,theta,length,stable,signed)
    score,cont,paired,theta,length,stable,signed=best
    diag={'paired_wall_fraction':float(paired),'continuous_fraction':float(cont),'score':score}
    if paired<.49 or cont<.78 or score<.023 or not stable[:9].any():
        diag['reason']='no adjacent continuous two-wall feature'
        return None,diag
    yy,xx=np.ogrid[:g.shape[0],:g.shape[1]]
    x=(xx-cx)*np.cos(theta)+(yy-cy)*np.sin(theta)
    y=-(xx-cx)*np.sin(theta)+(yy-cy)*np.cos(theta)
    stable=ndi.binary_closing(stable,iterations=1)
    groups,num=ndi.label(stable)
    if num:
        counts=np.bincount(groups);counts[0]=0
        ids=np.flatnonzero(groups==counts.argmax())
    else:
        ids=np.flatnonzero(stable)
    if len(ids)<5:
        diag['reason']='two-flank response ends too early'
        return None,diag
    a,b=length[ids[0]],length[ids[-1]]
    mask=(x>=a)&(x<=b)&(np.abs(y)<2.4)
    diag['length']=float(b-a)
    return mask,diag


def detect(grey, annular=None):
    shape=grey.shape
    resize=lambda a,sz,k: np.asarray(Image.fromarray(a).resize(sz[::-1], k))
    scale=min(WORK_SHORT_SIDE/min(shape),WORK_LONG_LIMIT/max(shape))
    working_shape=tuple(max(1,round(n*scale)) for n in shape)
    if min(working_shape)<48:
        reason={'reason':'insufficient short-side resolution for relief contours'}
        return dict.fromkeys(('cyan','green','drag')),dict.fromkeys(('cyan','green','drag'),reason)
    g=resize(grey.astype(np.float32),working_shape,Image.Resampling.BILINEAR)
    r=resize(annular.astype(np.uint8),working_shape,Image.Resampling.NEAREST)>0 if annular is not None else None
    use=ndi.gaussian_filter(g,1.0)
    gy,gx=np.gradient(use)
    edge=np.hypot(gx,gy)
    cyan,info=_contour(use,edge,r)
    output={'cyan':cyan}
    diag={'cyan':info}
    if cyan is None:
        for k in ('green','drag'):
            output[k]=None
            diag[k]={'reason':'insufficient local contour anchor on this projection'}
    else:
        cx,cy=info['center']
        for k, fn in [('green',_green),('drag',_drag)]:
            output[k],diag[k] = fn(g,cx,cy,info['radius'])
    return {k:(resize(v.astype(np.uint8),shape,Image.Resampling.NEAREST) if v is not None else None)
            for k,v in output.items()},diag
