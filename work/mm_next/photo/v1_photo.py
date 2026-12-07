"""Geometry-first reflectance segmentation. Prediction takes image pixels only."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from dataclasses import asdict, dataclass
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, label
from scipy.optimize import least_squares

AX=np.linspace(0,2*np.pi,100,endpoint=False)
DX,DY=np.cos(AX)[None,:],np.sin(AX)[None,:]

@dataclass(frozen=True)
class Rim:
    x:float
    y:float
    radius:float
    strength:float
    coverage:float
    support:str

@dataclass
class Layer:
    mask:np.ndarray|None
    status:str
    confidence:float
    reason:str

def to_small(image):
    h,w=image.shape
    side=min(h,w)
    f=min(1,224/side)
    resized=Image.fromarray(np.float32(image)).resize((max(2,round(w*f)),max(2,round(h*f))),Image.Resampling.BILINEAR)
    g=np.asarray(resized).copy()
    scale=np.quantile(g,(.025,.975))
    d=max(.12,float(scale[1]-scale[0]))
    return np.clip((g-scale[0])/d,0,1),g.shape[1]/w,g.shape[0]/h

def profiles(g,x,y,r):
    rr=np.asarray(r,dtype=float)[:,None]
    u=x+rr*DX
    v=y+rr*DY
    return map_coordinates(g,np.stack((v,u)),order=1,mode='nearest')

def center_candidates(x, y, span, spacing):
    centers = [(x, y)]
    for radius in np.linspace(spacing, span, max(1, round(span / spacing))):
        angles = np.arange(max(8, round(2 * np.pi * radius / spacing)))
        angles = angles * (2 * np.pi / len(angles))
        centers.extend(zip(x + radius * np.cos(angles), y + radius * np.sin(angles)))
    return centers

def edge_scores(values,step,kind):
    left=np.roll(values,step,axis=0)
    right=np.roll(values,-step,axis=0)
    delta=(left-right)*(1 if kind=='plate' else -1)
    evidence=np.maximum(delta,0)
    score=.55*np.quantile(evidence,.45,axis=1)+.45*np.mean(np.minimum(evidence,.55),axis=1)
    support=np.mean(delta>.04,axis=1)
    return score,support,delta

def radial_fit(g, centers, radii, kind, expected):
    if not len(radii):return None
    step=max(1,round(.011*min(g.shape)))
    rr=np.asarray(radii)
    coords=np.asarray(centers,dtype=float)
    if coords.size==0 or len(rr)<2*step+1:return None
    h,w=g.shape
    spans=np.min(np.column_stack((coords[:,0],coords[:,1],w-1-coords[:,0],h-1-coords[:,1])),axis=1)
    best=None
    for first in range(0,len(coords),12):
        near=coords[first:first+12]
        span=spans[first:first+12]
        xx=near[:,0,None,None]+rr[None,:,None]*DX[None]
        yy=near[:,1,None,None]+rr[None,:,None]*DY[None]
        values=map_coordinates(g,np.stack((yy,xx)),order=1,mode='nearest')
        signed=(values[:,:-2*step]-values[:,2*step:])*(1 if kind=='plate' else -1)
        evidence=np.maximum(signed,0)
        strength=.55*np.quantile(evidence,.45,axis=-1)+.45*np.mean(np.minimum(evidence,.55),axis=-1)
        fraction=np.mean(signed>.04,axis=-1)
        radii=rr[step:-step]
        valid=(span[:,None]>=rr.min()*.75)&(radii[None,:]<=span[:,None]-1)
        rank=np.where(valid,strength*(.28+.72*fraction)-.008*np.abs(radii-expected)/max(1,expected),-np.inf)
        i,a=np.unravel_index(int(rank.argmax()),rank.shape)
        if not valid[i,a] or (best is not None and rank[i,a]<=best[0]):continue
        best=(float(rank[i,a]),float(near[i,0]),float(near[i,1]),float(radii[a]),float(strength[i,a]),float(fraction[i,a]))
    return best

def contour(gray,kind,initial,shift):
    if initial is None: return None
    _,x,y,r,support,cov=initial
    radii=np.arange(max(4,np.floor(r-shift)),np.ceil(r+shift)+1)
    values=profiles(gray,x,y,radii)
    s,_,diff=edge_scores(values,2,kind)
    dr=np.arange(len(radii))[:,None]
    local=diff-.007*np.abs(radii-r)[:,None]
    local[(dr[:,0]<2)|(dr[:,0]>=len(radii)-2),:]=-100
    winner=local.argmax(axis=0)
    theta=AX
    found=local[winner,np.arange(len(theta))]
    chosen=(found>max(.038,np.quantile(found,.30)))&(np.abs(radii[winner]-r)<=shift)
    if chosen.sum()<46:return Rim(x,y,r,support,cov,"polar_circle")
    edges=np.stack((x+radii[winner]*DX[0],y+radii[winner]*DY[0]),axis=1)[chosen]
    a,b=np.moveaxis(edges,-1,0)
    def residual(p):
        cx,cy,rad=p
        return np.hypot(a-cx,b-cy)-rad
    params=least_squares(residual,(x,y,r),bounds=((x-shift,y-shift,r-.7*shift),(x+shift,y+shift,r+.7*shift)),
         loss='soft_l1',f_scale=1.5).x
    return Rim(float(params[0]),float(params[1]),float(params[2]),support,cov,"robust_polar_circle")

def circles(g,illumination):
    smooth=gaussian_filter(g,1.3)
    h,w=g.shape
    k=min(g.shape)
    # The plate is in the image's central field. Background headstamp edges tend to be partial.
    centers=center_candidates((w - 1) / 2, (h - 1) / 2, .169 * k, .036 * k)
    # A one-sided wash frequently makes the inner pin/wall look like a smaller plate.
    outer_minimum=.271 if illumination=='side' else .205
    r=np.arange(outer_minimum*k,.477*k,1.2)
    plate=radial_fit(smooth,centers,r,'plate',.345*k)
    if plate is None: return None,None
    _,x,y,r,*_=plate
    centers=[(x+dx,y+dy) for dx in np.arange(-5,6,2) for dy in np.arange(-5,6,2)]
    fine=np.arange(max((outer_minimum-.015)*k,r-8),min(.49*k,r+8),.65)
    plate=contour(smooth,'plate',radial_fit(smooth,centers,fine,'plate',r),5)
    if plate is None or plate.strength<.045 or plate.coverage<.49:
        return None,None
    p=plate
    centers=center_candidates(p.x, p.y, .42 * p.radius, .10 * p.radius)
    r=np.arange(max(.065*k,.21*p.radius),min(.27*k,.67*p.radius),.9)
    pin=radial_fit(smooth,centers,r,'pin',.45*p.radius)
    if pin:
        _,x,y,r,*_=pin
        centers=[(x+dx,y+dy) for dx in np.arange(-4,5,2) for dy in np.arange(-4,5,2)]
        fine=np.arange(max(.06*k,r-7),min(.28*k,r+7),.60)
        pin=contour(smooth,'pin',radial_fit(smooth,centers,fine,'pin',r),4)
    if pin is not None and (pin.strength<.043 or pin.coverage<.48 or math.hypot(pin.x-p.x,pin.y-p.y)+pin.radius>.96*p.radius):
        pin=None
    return plate,pin

def blank(reason):
    return Layer(None,'review',0.,reason)

def arc_groups(flags):
    start=np.flatnonzero(~flags)
    if not len(start):return []
    groups,part=[],[]
    for k in range(1,len(flags)+1):
        i=(int(start[0])+k)%len(flags)
        if flags[i]:part.append(i)
        elif part:
            groups.append(np.asarray(part));part=[]
    return groups

def connected_mask(mask, size, portion):
    m,count=label(mask,np.ones((3,3)))
    areas=np.bincount(m.ravel());areas[0]=0
    total=int(areas.sum())
    if not count or total<size or total>portion:return None
    part=m==int(np.argmax(areas))
    return part if part.sum()>=.72*total else None

def auxiliary(g,plate,pin,illumination):
    if not pin:
        reason='中央邊界不足以定位局部痕跡'
        return {'green':blank(reason),'drag':blank(reason),
                'purple':Layer(None,'unassessed',0.,'光學照片無接觸面量測')},{}
    smooth=gaussian_filter(g,1.2)
    fine=g-gaussian_filter(g,2.2)
    radial=np.linspace(max(4,.75*pin.radius),1.47*pin.radius,45)
    values=profiles(smooth,pin.x,pin.y,radial)
    detail=profiles(np.abs(fine),pin.x,pin.y,radial)
    med=np.median(detail,axis=1,keepdims=True)
    bright=np.clip(values,.0,1.0)
    flare=float(np.mean((bright>.95)|(bright<.025)))
    pattern=gaussian_filter(np.maximum(0,detail-med),sigma=(1,1),mode=('nearest','wrap'))
    strongest=pattern.max(axis=0)
    centered=strongest-np.median(strongest)
    contrast=float(np.quantile(centered,.95))
    support=int(np.count_nonzero(centered>max(.035,.60*contrast)))
    # Reflection along a section, by itself, cannot distinguish shear from a curved wall.
    green_reason=('孔緣有局部紋理，缺照明互證，先列待複核' if .03<contrast and 4<=support<=42 else '沿孔緣的可見紋理不足以隔離局部剪切')
    gray_y,gray_x=np.indices(g.shape)
    distance=np.hypot(gray_x-pin.x,gray_y-pin.y)
    bins=np.floor((np.arctan2(gray_y-pin.y,gray_x-pin.x)%(2*np.pi))*len(AX)/(2*np.pi)+.5).astype(int)%len(AX)
    arc_step=max(2,int(round(.050*pin.radius/(radial[1]-radial[0]))))
    left=np.roll(values,arc_step,axis=0);right=np.roll(values,-arc_step,axis=0)
    # The bright ridge must have two shoulder slopes; the circular bright rim alone is insufficient.
    ridge=np.minimum(values-left,values-right)
    ridge[:arc_step]=0;ridge[-arc_step:]=0
    ridge[radial<pin.radius*.98]=0;ridge[radial>pin.radius*1.23]=0
    ridge_room=gaussian_filter(np.maximum(0,ridge),sigma=(.6,.75),mode=('nearest','wrap'))
    ridge_peak=ridge_room.max(0)
    sector=np.maximum(0,ridge_peak-np.median(ridge_peak))
    joint=np.minimum(sector/.12,np.maximum(0,centered)/.11)
    groups=arc_groups(joint>=.73)
    plausible=[a for a in groups if 4<=len(a)<=16 and np.median(joint[a])>=.82]
    green=None
    # Emit only locally isolated photo evidence, and no candidate in strongly directional side light.
    if illumination=='ring' and len(plausible)==1 and flare<.28:
        block=plausible[0]
        choose=np.argmax(ridge_room[:,block],axis=0)
        picked=np.full(len(AX),-1.)
        picked[block]=radial[choose]
        band=(picked[bins]>0)&(abs(distance-picked[bins])<=np.clip(pin.radius*.044,1.0,1.8))
        band&=(distance>=pin.radius)&((gray_x-plate.x)**2+(gray_y-plate.y)**2<plate.radius**2)
        green=connected_mask(band,7,90)
    # Compare a crater protrusion with the measured limit, while rejecting one-sided highlights.
    threshold=np.quantile(values[radial<pin.radius*.92],.50)+.075
    dark=(values<threshold)
    geometry=[]
    for j in range(values.shape[1]):
        q=np.nonzero(dark[:,j])[0]
        geometry.append(radial[q[-1]]/pin.radius if len(q) else 0.)
    g95=float(np.quantile(geometry,.95))
    drag_reason=('有偏心暗部但無連續雙側支持' if g95>1.10 else '未見可分離且雙側連續的拖曳區')
    # The medial continuation must stay attached, and its two tangential shoulders have to brighten.
    dst=radial[:,None]/pin.radius
    dark_limit=max(.028,float(np.quantile(values[radial<pin.radius*.90],.62)))+.035
    shoulders=np.minimum(np.roll(values,5,axis=1)-values,np.roll(values,-5,axis=1)-values)
    low=(values<dark_limit)&(shoulders>=.105)&(dst>=.96)&(dst<=1.30)
    contiguous=np.logical_and.reduce([low,np.roll(low,1,axis=0),np.roll(low,-1,axis=0)])
    reach=np.where(contiguous,dst,0).max(axis=0)
    lanes=arc_groups(reach>=1.09)
    valid_lanes=[a for a in lanes if 3<=len(a)<=9 and np.median(reach[a])>=1.125]
    drag=None
    if illumination=='ring' and len(valid_lanes)==1 and flare<.28:
        a=valid_lanes[0]
        distance_limit=np.full(len(AX),-1.)
        distance_limit[a]=reach[a]*pin.radius
        strip=(distance<=distance_limit[bins])&(distance>=pin.radius*.965)&(smooth<dark_limit)
        strip&=((gray_x-plate.x)**2+(gray_y-plate.y)**2<plate.radius**2)
        drag=connected_mask(strip,7,110)
    purple_reason='反射照片缺參考面量測及獨立照明，無法確認未接觸區'
    reasons={'green':green_reason,'drag':drag_reason,'purple':purple_reason}
    if illumination in ('side','side light') and flare>.30:
        reasons['green']='側光高反差紋無環光互證，保留待複核'
    layers={k:blank(r) for k,r in reasons.items()}
    layers['purple']=Layer(None,'unassessed',0.,purple_reason)
    if green is not None:
        layers['green']=Layer(green,'candidate',round(min(.57,float(joint[plausible[0]].mean())*.54),4),
            '環光下的局部雙肩與紋理共同支持；孔剪切暫定，未有照片逐像素參照')
    if drag is not None:
        layers['drag']=Layer(drag,'candidate',round(min(.58,float(np.median(reach[valid_lanes[0]])-1.)*2.8),4),
            '環光下與擊針區相連的狹窄暗帶，雙側可見；拖曳輪廓暫定，方向未驗證')
    return layers,dict(local_texture_contrast=contrast,texture_rays=support,flare_share=flare,radial_dark_extent_p95=g95,
        qualified_green_arcs=len(plausible),qualified_drag_arcs=len(valid_lanes))

def predict(grey,illumination='unknown'):
    image=np.asarray(grey)
    if image.ndim!=2 or min(image.shape)<64 or not np.isfinite(image).all():raise ValueError('Expected a finite, 2D grayscale reflectance photograph')
    if np.issubdtype(image.dtype,np.unsignedinteger):
        intensity=image.astype('f4')/np.iinfo(image.dtype).max
    else:
        intensity=image.astype('f4')
    if intensity.min()<0 or intensity.max()>1:raise ValueError('Float grayscale input must be normalized to 0…1')
    g,sx,sy=to_small(intensity)
    plate,pin=circles(g,illumination)
    h,w=image.shape
    X=(np.arange(w)+.5)*sx-.5
    Y=(np.arange(h)+.5)*sy-.5
    def disk(roi):
        return (X[None,:]-roi.x)**2+(Y[:,None]-roi.y)**2<=roi.radius**2
    red=blank('底火端面外線缺足夠反射邊界')
    cyan=blank('中央反射邊界不足')
    if pin:
        measure=disk(pin)
        cyan=Layer(measure,'candidate',round(min(1,pin.coverage*.8+pin.strength),4),'擊針區圓形反射 ROI 代理')
    if plate and pin:
        red=Layer(disk(plate)&~measure,'candidate',round(min(1,plate.coverage*.8+plate.strength),4),'端面環帶反射 ROI 代理，排除擊針 ROI')
    elif plate:
        red=blank('端面外線可見，待確認擊針中心才能產生環帶')
    more,evidence=auxiliary(g,plate,pin,illumination)
    for v in more.values():
        if v.mask is not None:
            v.mask=np.asarray(Image.fromarray(v.mask.astype('u1')).resize((w,h),Image.Resampling.NEAREST))>0
    return dict(width=w,height=h,layers={'red':red,'cyan':cyan,**more},
                diagnostics={'outer':asdict(plate) if plate else None,'pin':asdict(pin) if pin else None,
                             'illumination':illumination,'scale':[sx,sy],**evidence})

def save(packet,folder):
    folder.mkdir(parents=True,exist_ok=True)
    layers={}
    for name,obj in packet['layers'].items():
        info={'status':obj.status,'reason':obj.reason,'confidence':obj.confidence}
        if obj.mask is not None:
            f=folder/f'{name}.png';Image.fromarray(obj.mask.astype('u1')*255).save(f)
            info['mask']=str(f)
        layers[name]=info
    (folder/'status.json').write_text(json.dumps({**packet,'layers':layers},ensure_ascii=False,indent=2)+'\n')
    return layers

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--illumination',choices=['side','ring','unknown'],default='unknown')
    a=p.parse_args()
    gray=np.asarray(Image.open(a.input).convert('L'))
    save(predict(gray,a.illumination),a.output)
