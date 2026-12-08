"""Grayscale firing-pin drag in coordinates anchored to the predicted cyan impression."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROWS, ANGLES = 80, 176
RADIAL_MIN, RADIAL_MAX = .35, 1.94
RADIAL = np.linspace(RADIAL_MIN, RADIAL_MAX, ROWS, dtype=np.float32)
THETA = np.arange(ANGLES, dtype=np.float32) * (2 * np.pi / ANGLES)
Y, X = np.sin(THETA)[None, :] * RADIAL[:, None], np.cos(THETA)[None, :] * RADIAL[:, None]
CHANNELS = 13
WIDTHS = (10, 16, 24, 38)


def longest(mask, weights=None):
    labels, count = ndi.label(mask, structure=np.ones((3,3), bool))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel(), None if weights is None else weights.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


@dataclass
class PolarFrame:
    y: float
    x: float
    radius: float
    shape: tuple[int, int]

    def radial_sample(self, value, order=1, outside=0):
        return ndi.map_coordinates(value, (self.y + self.radius * Y, self.x + self.radius * X),
                                   order=order, mode='constant', cval=outside, prefilter=False)

    def rasterize(self, probability):
        height,width = self.shape
        length = self.radius * RADIAL_MAX
        y0,x0 = max(0, int(self.y-length)),max(0,int(self.x-length))
        y1,x1 = min(height,int(self.y+length)+1),min(width,int(self.x+length)+1)
        yy,xx = np.ogrid[y0:y1,x0:x1]
        dy,dx = yy - self.y,xx - self.x
        unit = np.hypot(dy,dx)/self.radius
        rad = (unit-RADIAL_MIN)/(RADIAL_MAX-RADIAL_MIN)*(ROWS-1)
        angles = np.mod(np.arctan2(dy,dx),2*np.pi) * (ANGLES/(2*np.pi))
        coords = np.stack((rad,angles)).astype(np.float32)
        out = np.zeros(self.shape,dtype=np.float32)
        circular = np.pad(probability, ((0,0),(0,1)), mode='wrap')
        out[y0:y1,x0:x1] = ndi.map_coordinates(circular,coords,order=1,mode='constant',cval=0)
        return out


def frame_for(shape, cyan, jitter=None):
    if not cyan.any():
        return None
    part = longest(cyan)
    yy,xx = np.where(part)
    radius = np.sqrt(len(yy)/np.pi)
    if not .045*min(shape) <= radius <= .37*max(shape):
        return None
    # The largest component and area radius remain well conditioned under rotation.
    y,x = float(yy.mean()),float(xx.mean())
    if jitter is not None:
        dy,dx,scale=jitter
        y += dy * radius
        x += dx * radius
        radius *= scale
    return PolarFrame(y,x,radius,shape)


def extract(source, cyan, jitter=None, augmentation=None):
    pixels = np.asarray(source.convert('L') if isinstance(source,Image.Image) else source, dtype=np.float32)/255
    cyan = np.asarray(cyan,bool)
    frame = frame_for(pixels.shape,cyan,jitter)
    if frame is None:
        return None,None
    distance = ndi.distance_transform_edt(cyan) - ndi.distance_transform_edt(~cyan)
    distance = distance.astype(np.float32)/frame.radius
    vals = frame.radial_sample(pixels)
    anchor = frame.radial_sample(distance,outside=-1.)
    yy,xx=frame.y+frame.radius*Y,frame.x+frame.radius*X
    valid=(yy>=0)&(yy<=pixels.shape[0]-1)&(xx>=0)&(xx<=pixels.shape[1]-1)
    if augmentation is not None:
        scale,offset,gamma=augmentation
        vals=np.clip(vals*scale+offset,0,1)**gamma
    light = np.sqrt(vals)
    fine = ndi.gaussian_filter(light,(.8,.9),mode=('nearest','wrap'))
    smooth = ndi.gaussian_filter(light,(1.7,3.0),mode=('nearest','wrap'))
    next_smooth = ndi.gaussian_filter(light,(3.0,6.5),mode=('nearest','wrap'))
    radial_gradient = np.gradient(fine,axis=0) * 8
    angular_gradient = (np.roll(fine,-1,axis=1)-np.roll(fine,1,axis=1)) * 4
    roughness = ndi.gaussian_filter((light-fine)**2,(2.2,2.2),mode=('nearest','wrap'))
    radial_shape = (RADIAL[:,None]-1.)*np.ones_like(vals)
    # The outer bright face is present across a longer radial interval than a thin specular line.
    face = ndi.uniform_filter1d(vals, size=7, axis=0, mode='nearest')
    outer = (RADIAL[:,None]>.73) & (face>.30)
    indices = np.argmax(outer,axis=0)
    outer_r = np.where(outer.any(axis=0), RADIAL[indices], RADIAL_MAX)
    outer_r = ndi.gaussian_filter1d(outer_r, sigma=2.0, mode='wrap')
    face_gap = RADIAL[:,None]-outer_r[None,:]
    features = np.stack((vals,light,fine,smooth,next_smooth,radial_gradient,angular_gradient,
                         np.sqrt(roughness)*5, np.clip(anchor,-1,1),radial_shape,
                         face_gap, valid.astype(np.float32),anchor>=0)).astype(np.float32)
    return features,frame


def center_jitter(gray, cyan):
    """Follow a distinct near-center gray peak when it can constrain the anchor."""
    gray=np.asarray(gray,dtype=np.float32)/255.
    frame=frame_for(gray.shape,cyan)
    if frame is None:
        return 0.,0.,1.
    radius=frame.radius
    half=round(radius*.43)
    y0,x0=round(frame.y)-half,round(frame.x)-half
    y1,x1=y0+2*half+1,x0+2*half+1
    if x0<0 or y0<0 or x1>gray.shape[1] or y1>gray.shape[0]:
        return 0.,0.,1.
    tile=gray[y0:y1,x0:x1]
    smooth=ndi.gaussian_filter(tile,max(1.,.045*radius))
    yy,xx=np.ogrid[:tile.shape[0],:tile.shape[1]]
    radius_image=np.hypot(y0+yy-frame.y,x0+xx-frame.x)/radius
    peak=np.argmax(np.where(radius_image<.38,smooth,-1))
    y,x=np.unravel_index(peak,tile.shape)
    floor=np.median(smooth[radius_image<.41])
    signal=smooth[y,x]-floor
    if signal<.06:
        return 0.,0.,1.
    displacement=np.array((y0+y-frame.y,x0+x-frame.x))/radius
    weight=np.clip((signal-.06)/.19,.0,.55)
    dy,dx=displacement*weight
    return float(dy),float(dx),1.


def anchor_variations(gray,cyan,settings):
    versions=settings.get('anchors', ['default'])
    geometries={'default':None,'small':(0.,0.,.92),'large':(0.,0.,1.08),
                'center':center_jitter(gray,cyan) if 'center' in versions else None}
    return [extract(gray,cyan,geometries[key]) for key in versions]


class PolarConv(nn.Conv2d):
    def __init__(self,in_features,out_features):
        super().__init__(in_features,out_features,3,bias=False)

    def forward(self,x):
        x=F.pad(x,(1,1,0,0),mode='circular')
        x=F.pad(x,(0,0,1,1),mode='replicate')
        return super().forward(x)


def block(in_width,out_width):
    return nn.Sequential(PolarConv(in_width,out_width), nn.GroupNorm(2,out_width), nn.SiLU(),
                         PolarConv(out_width,out_width), nn.GroupNorm(2,out_width), nn.SiLU())


class PolarSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        a,b,c,e=WIDTHS
        self.stem=block(CHANNELS,a)
        self.enc1=block(a,b)
        self.enc2=block(b,c)
        self.middle=block(c,e)
        self.dec2=block(e+c,c)
        self.dec1=block(c+b,b)
        self.dec0=block(b+a,a)
        self.out=nn.Conv2d(a,1,1)
        # Auxiliary angle supervision separates orientation learning from contour detail.
        self.angular_head=nn.Conv2d(e,1,1)

    @staticmethod
    def merge(upper, lower):
        return torch.cat((F.interpolate(upper,size=lower.shape[-2:],mode='nearest'),lower),dim=1)

    def forward(self,x):
        a=self.stem(x)
        b=self.enc1(F.avg_pool2d(a,2))
        c=self.enc2(F.avg_pool2d(b,2))
        e=self.middle(F.avg_pool2d(c,2))
        direction=self.angular_head(e).amax(dim=2)
        d=self.dec2(self.merge(e,c))
        d=self.dec1(self.merge(d,b))
        d=self.dec0(self.merge(d,a))
        return self.out(d),direction


class AngularBlock(nn.Module):
    def __init__(self,width,spacing):
        super().__init__()
        self.spacing=spacing
        self.spatial=nn.Conv1d(width,width,3,dilation=spacing,bias=False)
        self.norm=nn.GroupNorm(6,width)
        self.project=nn.Conv1d(width,width,1)

    def forward(self,x):
        patch=F.pad(x,(self.spacing,self.spacing),mode='circular')
        return x+self.project(F.silu(self.norm(self.spatial(patch))))


class AngularSegmenter(nn.Module):
    """Keep full radial resolution and mix local evidence across circular sectors."""
    def __init__(self):
        super().__init__()
        width=60
        self.embed=nn.Conv1d(CHANNELS*ROWS,width,1)
        self.context=nn.Sequential(*(AngularBlock(width,d) for d in (1,2,4,9,18,31)))
        self.trace=nn.Sequential(nn.Conv1d(width,width,1),nn.SiLU(),nn.Conv1d(width,ROWS,1))
        self.angle=nn.Conv1d(width,1,1)
        self.local=nn.Conv2d(CHANNELS,1,1)

    def forward(self,x):
        batch,channels,radial,angles=x.shape
        evidence=self.embed(x.reshape(batch,channels*radial,angles))
        evidence=self.context(F.silu(evidence))
        angle=self.angle(evidence)
        response=self.trace(evidence)+angle
        return response[:,None]+self.local(x),angle


def create_model(architecture):
    return {'angular': AngularSegmenter,'unet': PolarSegmenter}[architecture]()


@lru_cache(maxsize=8)
def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model=create_model(data['settings'].get('architecture','unet'))
    model.load_state_dict(data['weights'])
    model.eval()
    return model,data['settings']


@torch.inference_mode()
def torch_prob(model, x):
    logits, angle=model(x)
    return torch.sigmoid(logits[:,0]),torch.sigmoid(angle[:,0])


@torch.inference_mode()
def periodic_probability(model, x, shifts):
    maps=[]
    for shift in shifts:
        p,_=torch_prob(model,torch.roll(x,shifts=shift,dims=-1))
        maps.append(torch.roll(p,shifts=-shift,dims=-1))
    return torch.stack(maps).mean(0)


def finalize(probability, settings, baseline=None):
    threshold=settings['threshold']
    if probability.max() < settings.get('min_peak',0.0):
        return np.zeros_like(probability,dtype=bool) if baseline is None else baseline.copy()
    mask = probability>=threshold
    yy=np.flatnonzero(mask.any(axis=1))
    xx=np.flatnonzero(mask.any(axis=0))
    if not len(yy):
        return mask
    roi=np.s_[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1]
    component=longest(mask[roi],probability[roi])
    mask[roi]=ndi.binary_fill_holes(component)
    return mask


def face_offset(gray,cyan):
    """Infer a soft direction from eccentricity of the bright face around the pin."""
    source=np.asarray(gray,dtype=np.float32)/255
    frame = frame_for(source.shape,cyan)
    if frame is None:
        return None
    radius=frame.radius
    y0=max(0,int(frame.y-2.7*radius)-4)
    x0=max(0,int(frame.x-2.7*radius)-4)
    y1=min(source.shape[0],int(frame.y+2.7*radius)+5)
    x1=min(source.shape[1],int(frame.x+2.7*radius)+5)
    yy,xx=np.ogrid[y0:y1,x0:x1]
    ran=np.hypot(yy-frame.y,xx-frame.x)/radius
    nearby=source[y0:y1,x0:x1]
    face=longest((ran>.9)&(ran<2.7)&(ndi.gaussian_filter(nearby,2.)>.28))
    ys,xs=np.where(face)
    if len(ys)<.24*cyan.sum():
        return None
    vec=np.array((frame.y-y0-float(ys.mean()),frame.x-x0-float(xs.mean())))
    magnitude=float(np.linalg.norm(vec)/radius)
    if magnitude<.14:
        return None
    return frame,vec/np.linalg.norm(vec),magnitude


def face_weight(probability, direction, amount, mode):
    if direction is None or not amount:
        return probability
    frame,unit,mag=direction
    yy,xx=np.ogrid[:probability.shape[0],:probability.shape[1]]
    dy,dx=yy-frame.y,xx-frame.x
    cos=(unit[0]*dy+unit[1]*dx)/np.maximum(np.hypot(dy,dx),1.)
    gain=amount*np.clip((mag-.14)/.30,0.,1.)
    if mode=='add':
        # Reward only actual model support. A directional cue alone cannot create a mask.
        support=np.clip(probability/.34,0.,1.)
        return np.clip(probability+gain*(cos-.35)*support,0.,1.)
    return probability*(1.-gain*np.square((1.-cos)/2.))


def native_probability(weights, gray, cyan):
    """Return native-grid float probabilities and the frozen settings, or None without a cyan anchor."""
    cyan=np.asarray(cyan,bool)
    size=(gray.height, gray.width) if isinstance(gray,Image.Image) else np.asarray(gray).shape
    if cyan.shape!=size:
        raise ValueError('Prediction inputs must be on the original grayscale pixel grid')
    model,settings = load(str(Path(weights).resolve()))
    views=[(features, frame) for features,frame in anchor_variations(gray,cyan,settings) if frame is not None]
    if not views:
        return None,settings
    data = torch.from_numpy(np.stack([features for features,_ in views]))
    probability = periodic_probability(model,data,settings['shifts'])
    native = np.mean([frame.rasterize(p.numpy()) for p,(_,frame) in zip(probability,views)],axis=0)
    if amount:=settings.get('face_offset_amount',0.):
        native=face_weight(native,face_offset(gray,cyan),amount,settings['face_offset_mode'])
    return native,settings


def predictor(weights, gray, cyan, baseline_blue):
    supplied=np.asarray(baseline_blue,dtype=bool)
    if supplied.shape!=np.asarray(cyan).shape:
        raise ValueError('Prediction inputs must be on the original grayscale pixel grid')
    native,settings=native_probability(weights,gray,cyan)
    return supplied.copy() if native is None else finalize(native,settings,supplied)


def predict(gray, cyan, baseline_blue):
    """Return one native-grid binary blue mask. Use only when routed to assignment grayscale."""
    return predictor(HERE/'blue.pt',gray,cyan,baseline_blue)
