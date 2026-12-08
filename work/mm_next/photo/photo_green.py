"""Detect isolated specular rim responses in an optical aperture-shear proposal."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

def rim_response(raw, mask, pin):
    if mask is None or pin is None or not mask.any() or not pin.any():
        return {}
    py,px=np.flatnonzero(pin.any(axis=1)),np.flatnonzero(pin.any(axis=0))
    cx,cy=(px[0]+px[-1])*.5,(py[0]+py[-1])*.5
    radius=.25*(px[-1]-px[0]+py[-1]-py[0]+2)
    yy,xx=np.nonzero(mask);angle=np.arctan2(yy-cy,xx-cx)
    mid=np.angle(np.exp(1j*angle).mean())
    delta=np.angle(np.exp(1j*(angle-mid)))
    dist=np.hypot(xx-cx,yy-cy)
    scale=max(radius*.013,1.)
    if radius<8:return {}
    profiles=[]
    # Independent cross sections, each centered on the proposed arc in its own image.
    for q in np.linspace(.12,.88,11):
        theta=np.quantile(delta,q)
        active=abs(delta-theta) < max(.008,.065*(np.ptp(delta)))
        if active.sum()<3:continue
        center=np.median(dist[active])
        half=max(4*scale,np.ptp(dist[active])*.64)
        t=np.linspace(-2.15*half,2.15*half,65)
        phi=mid+theta
        s=map_coordinates(raw.astype('f',copy=False),[cy+(center+t)*np.sin(phi),cx+(center+t)*np.cos(phi)],order=1,mode='nearest')
        s=gaussian_filter1d(s,1.6)
        amp=s.max()-s.min()
        if amp<.04 or amp<np.percentile(s,90)*.22: continue
        peaks,_=find_peaks(s,prominence=max(.16*amp,.012),distance=5)
        near=np.flatnonzero(abs(t)<=half)
        significant=peaks[np.abs(t[peaks])<=half*1.15]
        if len(significant)==1:
            p=significant[0]
            rise=min(s[p]-min(s[:p+1]),s[p]-min(s[p:]))
            single=bool(rise>.45*amp)
        else:single=False
        profiles.append((int(len(significant)),single))
    if len(profiles)<6:return {'evaluatedProfiles':len(profiles)}
    strong=np.mean([s for n,s in profiles]);repeat=np.mean([n>=2 for n,s in profiles])
    return {'evaluatedProfiles':len(profiles),'singleRidgeFraction':float(strong),'multipleRidgeFraction':float(repeat),
            'isolatedSpecularRim':bool(strong>=.62 and repeat<.25)}
