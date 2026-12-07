"""Single-image central blue segmentation; height is a training-only task."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
FULL=128
PATCH=104
PAD=(FULL-PATCH)//2
D=9


def as_grey(image):
    if isinstance(image,(str,Path)):
        with Image.open(image) as im:
            return as_grey(im)
    if isinstance(image,Image.Image):
        image=np.asarray(image.convert('L'))
    a=np.asarray(image)
    if a.ndim==3:
        a=np.asarray(a,dtype=np.float32)[...,:3] @ np.array([.299,.587,.114],np.float32)
    a=a.astype(np.float32)
    if a.ndim!=2 or min(a.shape)<32 or not np.isfinite(a).all():
        raise ValueError('Expected one finite grayscale view with at least 32 pixels per side')
    if a.max()>1.01:
        a=a/255
    return np.clip(a,0,1)


def resize(a,shape):
    return np.asarray(Image.fromarray(np.asarray(a,np.float32)).resize(tuple(shape)[::-1],Image.Resampling.BILINEAR))


def encode(image):
    g=resize(as_grey(image),(FULL,FULL))
    sm=nd.gaussian_filter(g,.82)
    gy,gx=np.gradient(sm)
    broad=nd.gaussian_filter(g,3.2)
    fine=g-sm
    rough=g-broad
    lap=nd.laplace(sm)
    loc=nd.gaussian_filter(np.hypot(gx,gy),2.6)
    y,x=np.mgrid[:FULL,:FULL]
    radial=(np.hypot(y-63.5,x-63.5)/64).astype(np.float32)
    maps=np.stack([g*2-1, 6*gx, 6*gy, 5*fine, 5*rough,7*lap,4*loc,2*broad-1,radial]).astype(np.float32)
    return maps[:,PAD:-PAD,PAD:-PAD]


def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU(), 
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())


class SingleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(4*D,15,1,bias=False),nn.BatchNorm2d(15),nn.ReLU())
        self.a=block(15,16)
        self.b=block(16,22)
        self.c=block(22,34)
        self.mid=nn.Sequential(nn.Conv2d(34,34,3,dilation=2,padding=2,bias=False),nn.BatchNorm2d(34),nn.ReLU())
        self.d=block(56,22)
        self.e=block(38,17)
        self.out=nn.Conv2d(17,20,1)
        self.spread=nn.Conv2d(5,5,3,padding=1,groups=5)
        self.presence=nn.Sequential(nn.Linear(68,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.spread.weight)
        nn.init.zeros_(self.spread.bias)
    def forward(self,x):
        a=self.a(self.stem(F.pixel_unshuffle(x,2)))
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        t=c+self.mid(c)
        presence=self.presence(torch.cat([t.amax(dim=(2,3)),t.mean(dim=(2,3))],dim=1)).squeeze(1)
        d=self.d(torch.cat([F.interpolate(t,scale_factor=2,mode='nearest'),b],dim=1))
        e=self.e(torch.cat([F.interpolate(d,scale_factor=2,mode='nearest'),a],dim=1))
        raw=F.pixel_shuffle(self.out(e),2)
        return raw+self.spread(raw),presence


def mask_policy(probability,presence,recipe):
    if presence<recipe['presence']:
        return np.zeros(probability.shape,bool)
    if recipe['blur']:
        probability=nd.gaussian_filter(probability,recipe['blur'])
    p=probability>=recipe['pixel']
    mode=recipe['component']
    if mode=='total':
        return p
    if mode=='grow':
        p=nd.binary_propagation(p,mask=probability>=recipe['pixel']-.10)
    labels,n=nd.label(p,np.ones((3,3),np.uint8))
    if not n:
        return p
    counts=np.bincount(labels.ravel());counts[0]=0
    index=int(np.argmax(counts))
    if counts[index]<recipe['minimum']:
        return np.zeros(p.shape,bool)
    return labels==index


def restore(probability,presence,recipe,shape):
    patch=mask_policy(probability,presence,recipe)
    a=np.zeros((FULL,FULL),dtype=np.uint8)
    a[PAD:-PAD,PAD:-PAD]=patch
    if tuple(shape)==(FULL,FULL):
        return a
    return (resize(a,shape)>=.5).astype(np.uint8)


@lru_cache(maxsize=1)
def weights():
    freeze=json.loads((HERE/'inference.json').read_text())
    source=HERE/'model.pt'
    if sha256(source.read_bytes()).hexdigest()!=freeze['checkpoint_sha256']:
        raise ValueError('Unexpected single-image model weights')
    ckpt=torch.load(source,map_location='cpu',weights_only=True)
    m=SingleNet()
    m.load_state_dict(ckpt['weights'])
    return m.eval(),freeze


def model_outputs(features,m,flip_average=False):
    fields,presence=m(features)
    p=fields[:,0].sigmoid()
    conf=presence.sigmoid()
    if not flip_average:
        return p,conf
    mean=p.clone()
    evidence=conf.clone()
    for axes in ((-1,),(-2,),(-1,-2)):
        v=torch.flip(features,axes)
        if -1 in axes:
            v[:,1].neg_()
        if -2 in axes:
            v[:,2].neg_()
        g,h=m(v)
        mean+=torch.flip(g[:,0].sigmoid(),axes)
        evidence+=h.sigmoid()
    return mean/4,evidence/4


def predict(image):
    """Return one blue candidate mask from only a single grayscale raster."""
    original=as_grey(image)
    feat=encode(original)
    model,frozen=weights()
    features=torch.from_numpy(feat[None].astype(np.float16).astype(np.float32))
    r=frozen['config']
    with torch.inference_mode():
        p,presence=model_outputs(features,model,r.get('flip_average',False))
        blue=p[0].numpy()
        evidence=float(presence[0])
    if r.get('prior_fraction',0):
        from .prior_fields import field,combine
        blue=combine(blue,field(original),r['prior_fraction'],r['new_reference'])
    mask=restore(blue,evidence,r,original.shape)
    return {'mask':mask,'status':'candidate' if mask.any() else 'review',
            'diagnostics':{'scope':'Synthetic single gray C','evidence':evidence,'recipe':r,
              'input_shape':list(original.shape),'training_only_height':True}}
