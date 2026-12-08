"""Directional striation evidence in polar coordinates anchored to the local depression."""
import numpy as np
from scipy import ndimage as nd
A,R=88,48
ANGLE=np.linspace(0,2*np.pi,A,endpoint=False,dtype=np.float32)
RAD=np.linspace(.62,1.63,R,dtype=np.float32)
DY=np.sin(ANGLE)[:,None];DX=np.cos(ANGLE)[:,None]
def coordinates(cyan):
    labels,n=nd.label(cyan)
    if not n:return None
    size=np.bincount(labels.ravel());size[0]=0;cyan=labels==size.argmax()
    cy,cx=nd.center_of_mass(cyan);scale=np.sqrt(cyan.sum()/np.pi)
    if not 8<scale<46:return None
    rr=np.linspace(.35*scale,1.7*scale,60)
    y=cy+DY*rr;x=cx+DX*rr
    sampled=nd.map_coordinates(cyan.astype('f'),(y,x),order=1,mode='constant')
    edge=np.max(np.where(sampled>.5,rr,0),axis=1)
    if np.min(edge)<.5*scale:return None
    edge=nd.gaussian_filter1d(edge,1.75,mode='wrap')
    y=cy+DY*edge[:,None]*RAD;x=cx+DX*edge[:,None]*RAD
    return (y,x),(cy,cx,edge)
def features(field,geometry):
    yx,(cy,cx,edge)=geometry
    vals=[]
    def sample(v):
        return nd.map_coordinates(v,yx,order=1,mode='nearest')
    for band in field:
        z=sample(band);vals.append(z)
        for sigma in (.8,2.3):
            s=nd.gaussian_filter(band,sigma)
            gy,gx=np.gradient(s)
            val=sample(s); radial=sample(gy)*DY+sample(gx)*DX;tangent=sample(gx)*DY-sample(gy)*DX
            vals.extend((val,abs(radial),abs(tangent),radial,z-val))
            xx,yy,xy=(sample(nd.gaussian_filter(g,sigma*2+.65)) for g in (gx*gx,gy*gy,gx*gy))
            power=xx+yy+1.e-8
            vals.extend((np.sqrt(power),np.hypot(xx-yy,2*xy)/power,((xx-yy)*(DX**2-DY**2)+4*xy*DX*DY)/power))
        for v in (z,vals[-3],vals[-2]):
            for start,end in ((10,23),(23,42)):
                arc=nd.gaussian_filter1d(v[:,start:end].mean(1),2.,mode='wrap')
                vals.append(np.broadcast_to(arc[:,None],z.shape))
    vals.extend((np.broadcast_to(RAD,(A,R)),np.broadcast_to((edge/edge.mean())[:,None],(A,R)),np.broadcast_to((np.roll(edge,3)-np.roll(edge,-3))[:,None]/edge.mean(),(A,R))))
    return np.stack(vals,axis=-1).astype('f')

def unpack(field,geometry,shape):
    cy,cx,edge=geometry[1];y,x=np.indices(shape,dtype='f')-(np.asarray([cy,cx])[:,None,None])
    angles=np.arctan2(y,x)%(2*np.pi);ex=np.interp(angles,ANGLE,edge,period=2*np.pi)
    r=(np.hypot(y,x)/ex-RAD[0])*(R-1)/(RAD[-1]-RAD[0]);a=angles*A/(2*np.pi)
    return nd.map_coordinates(np.r_[field,field[:1]],(a,r),order=1,mode='constant',cval=0).astype('f')
def predict_table(x,forest):
    pts=x.reshape(-1,x.shape[-1]);rows=np.arange(len(pts));prob=np.zeros(len(pts),np.float32)
    for left,right,feature,threshold,pval in zip(*(forest[k] for k in ('left','right','feature','threshold','value'))):
        j=np.zeros(len(pts),int)
        for _ in range(forest['depth'].item()+1):
            alive=left[j]>=0
            if not alive.any():break
            rr=rows[alive];ix=j[alive]
            j[alive]=np.where(pts[rr,feature[ix]]<=threshold[ix],left[ix],right[ix])
        prob+=pval[j]
    return (prob/len(forest['left'])).reshape(x.shape[:2])
