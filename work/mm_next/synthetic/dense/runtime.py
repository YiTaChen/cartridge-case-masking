"""Compact dense model for calibrated multilight synthetic surface rasters."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from work.mm_next.synthetic import synthetic as parent
from relief import grayscale, photometric, resize

HERE=Path(__file__).resolve().parent
S=128
CLASSES=parent.CLASSES
D=12


def project(image,views,metadata):
    g=grayscale(image)
    gx,gy,z,support=photometric(views,metadata.get('light_directions'),metadata.get('ambient',.28))
    if z.shape!=g.shape or support<.65:
        raise ValueError('Dense models require the aligned, calibrated image set')
    g,px,py,t=[resize(a,(S,S)) for a in (g,gx,gy,z)]
    q10,q90=np.quantile(t,[.10,.90])
    q=np.maximum(q90-q10,.12)
    h=np.clip((t-(q10+q90)/2)/q,-2.6,1.6)
    a=ndi.gaussian_filter(h,.9)
    b=ndi.gaussian_filter(h,3.0)
    c=ndi.gaussian_filter(h,6)
    yy,xx=np.gradient(a)
    ys,xs=np.gradient(b)
    r=xx-xs
    t=yy-ys
    lap=ndi.laplace(a)
    valley=np.clip(c-h,-1.2,1.6)
    energy=ndi.gaussian_filter(np.hypot(r,t),2.15)
    feat=np.stack([g*2-1,h,np.clip(px,-1.6,1.6),np.clip(py,-1.6,1.6),
                   h-a,h-b,valley, lap,energy, np.hypot(px,py),c,np.abs(lap)])
    return np.clip(feat,-4,4).astype(np.float32),support


class ConvBlock(nn.Module):
    def __init__(self,i,o):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.SiLU(),
                                  nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
    def forward(self,x):
        return self.layers(x)


class DenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(4*D,18,1,bias=False),nn.BatchNorm2d(18),nn.SiLU())
        self.a=ConvBlock(18,20)
        self.b=ConvBlock(20,28)
        self.c=ConvBlock(28,40)
        self.d=ConvBlock(40,56)
        self.e=ConvBlock(96,36)
        self.f=ConvBlock(64,26)
        self.g=ConvBlock(46,22)
        self.h=nn.Conv2d(22,20,1)
        self.tail=nn.Conv2d(5,5,3,padding=1,groups=5)
        nn.init.zeros_(self.tail.weight);nn.init.zeros_(self.tail.bias)
    def forward(self,x):
        def down(v):
            return F.max_pool2d(v,2)
        def merge(v,skip):
            return torch.cat([F.interpolate(v,scale_factor=2,mode='nearest'),skip],dim=1)
        a=self.a(self.stem(F.pixel_unshuffle(x,2)))
        b=self.b(down(a));c=self.c(down(b));d=self.d(down(c))
        e=self.e(merge(d,c)); f=self.f(merge(e,b));g=self.g(merge(f,a))
        h=F.pixel_shuffle(self.h(g),2)
        return h+self.tail(h)


@lru_cache(maxsize=1)
def load_model(path=None):
    if path is None:
        path=HERE/'model.pt'
    device=torch.device('cpu')
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    net=DenseNet()
    net.load_state_dict(checkpoint['weights'])
    return net.eval(),checkpoint


def decide(probability, config):
    return parent.post(probability,float(config['threshold']),float(config['smooth']),int(config['component']))


def probabilities(net,x,flip_blue=False):
    plain=net(x).sigmoid()
    if not flip_blue:
        return plain,plain
    blue=plain[:,3:4].clone()
    for axes in ((-1,),(-2,),(-1,-2)):
        transformed=torch.flip(x,axes)
        if -1 in axes:
            transformed[:,2].neg_()
        if -2 in axes:
            transformed[:,3].neg_()
        recovered=torch.flip(net(transformed).sigmoid()[:,3:4],axes)
        blue+=recovered
    result=plain.clone()
    result[:,3:4]=blue/4
    return plain,result


def predict(image, *, views, metadata, candidate_only=True, include_constituents=False):
    feat,support=project(image,views,metadata)
    receipt=HERE/'freeze.json'
    if candidate_only and not receipt.exists():
        raise ValueError('No deployment candidate was promoted on independent development data')
    release=json.loads(receipt.read_text()) if receipt.exists() else None
    selected=release['selected_layers'] if release else {k:'dense' for k in CLASSES}
    baseline=None
    if include_constituents or any(v=='primary' for v in selected.values()):
        baseline=parent.predict(image,mode='synthetic_multilight',views=views,metadata=metadata)['masks']
    net,ckpt=load_model()
    configuration=release['dense_dev'] if release else ckpt['layer']
    result_shape=grayscale(image).shape
    with torch.inference_mode():
        tensor=torch.from_numpy(feat[None].astype(np.float16).astype(np.float32))
        _,p=probabilities(net,tensor,flip_blue=bool(release and release['flip_tta_blue']))
        field=p.numpy()[0]
    out={};status={};dense={}
    for idx,k in enumerate(CLASSES):
        conf=configuration[k]
        a=decide(resize(field[idx],result_shape),conf)
        dense[k]=a.astype(np.uint8)
        out[k]=dense[k] if selected[k]=='dense' else baseline[k]
        status[k]='candidate' if out[k].any() else 'review'
    result={'masks':out,'status':status,'diagnostics':{'mode':'synthetic_dense_multilight',
            'support':support,'layer':configuration,'shape':list(result_shape),'selection':selected}}
    if include_constituents:
        result['baseline_masks']=baseline
        result['dense_masks']=dense
    return result
