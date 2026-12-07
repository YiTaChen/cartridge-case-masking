"""Comparison pixel classifier for projected views and photometric maps."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from .relief import CLASSES, HERE, SIZE, grayscale, resize, photometric
else:
    from relief import CLASSES, HERE, SIZE, grayscale, resize, photometric

keys={'pixel_single':'synthetic_single', 'pixel_multi':'synthetic_multilight'}


def maps(image,mode,views=None,metadata=None):
    grey=grayscale(image)
    g=resize(grey,(SIZE,SIZE))
    if mode=='synthetic_multilight':
        if metadata is None:
            raise ValueError('Registered calibrated light metadata is required')
        px,py,z,usable=photometric(views,metadata.get('light_directions'),metadata.get('ambient',.28))
        if px.shape!=grey.shape or usable<.65:
            raise ValueError('Insufficient calibrated support on the stated grid')
        q=np.quantile(z,[.04,.97])
        g=resize(np.clip((z-q[0])/max(.01,q[1]-q[0]),0,1).astype(np.float32),(SIZE,SIZE))
        src=np.stack([g,resize(px,g.shape),resize(py,g.shape)])
    else:
        usable=None
        dy,dx=np.gradient(ndi.gaussian_filter(g,.9))
        src=np.stack([g,dx*8,dy*8])
    gx,gy=src[1:]
    angle=np.linspace(-1,1,SIZE,dtype=np.float32)
    x,y=np.meshgrid(angle,angle)
    radius=np.hypot(x,y)
    rad=(x*x+y*y+1e-4)**-.5
    out=[g,gx,gy,np.hypot(gx,gy),x,y,radius,gx*x*rad+gy*y*rad,gx*y*rad-gy*x*rad]
    for sigma in (.7,1.5,3.,6.,11.):
        sm=ndi.gaussian_filter(g,sigma)
        sy,sx=np.gradient(sm)
        ey,ex=np.gradient(sx)
        yy,yx=np.gradient(sy)
        amp=np.hypot(sx,sy)
        lap=ex+yy
        ct=g-sm
        out.extend([sm,ct,amp*sigma,lap*sigma*sigma, (ex-yy)*sigma*sigma,(ey+yx)*sigma*sigma,
                    (sx*x+sy*y)*rad*sigma,(sx*y-sy*x)*rad*sigma,
                    ndi.gaussian_filter(ct*ct,sigma)**.5, ndi.gaussian_filter(gx*gx+gy*gy,sigma)**.5])
    # Fixed oriented offsets provide local contextual support without shape templates.
    for dy,dx in [(-5,0),(5,0),(0,-5),(0,5),(-4,-4),(-4,4),(4,-4),(4,4),(-13,0),(13,0),(0,-13),(0,13)]:
        out.append(ndi.shift(g,(dy,dx),order=0,mode='nearest')-g)
    return np.moveaxis(np.stack(out),0,-1).astype(np.float32),usable


def model(d):
    from torch import nn
    return nn.Sequential(nn.Linear(d,80),nn.LayerNorm(80),nn.SiLU(),
                         nn.Linear(80,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,len(CLASSES)))


def main(opt):
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(3)
    torch.manual_seed(389)
    rnd=np.random.default_rng(8817)
    mode=keys[opt.name]
    rows=json.loads((HERE/'stage.json').read_text())
    fit=[r for r in rows if r['mode']==mode and r['split']=='train' and r['variant'] not in ('b','d','e','f')]
    dev=[r for r in rows if r['mode']==mode and r['split']=='dev' and r['variant'] not in ('b','d','e','f')]
    def row(e):
        views=[HERE/p for p in e['views']] if mode.endswith('multilight') else None
        a,_=maps(HERE/e['display'],mode,views,e)
        refs=[]
        for k in CLASSES:
            with Image.open(HERE/e['refs'][k]['path']) as im:
                refs.append(np.asarray(im)>0)
        return a,np.moveaxis(np.stack(refs),0,-1).astype(np.float32)
    fs=[];ft=[]
    for e in fit:
        a,y=row(e)
        a=a.reshape(-1,a.shape[-1]);y=y.reshape(-1,y.shape[-1])
        sample=[rnd.integers(0,len(a),size=850)]
        for k in range(1,len(CLASSES)):
            good=np.flatnonzero(y[:,k])
            if len(good):
                sample.append(rnd.choice(good,size=160,replace=True))
        sample=np.concatenate(sample)
        fs.append(a[sample]);ft.append(y[sample])
    x,y=np.concatenate(fs),np.concatenate(ft)
    dev_x,dev_y=map(np.stack,zip(*(row(e) for e in dev)))
    mean=x.mean(axis=0);std=np.maximum(x.std(axis=0),.006)
    def tensor(a):
        return torch.from_numpy(np.clip((a-mean)/std,-12,12).astype(np.float32))
    x=tensor(x); y=torch.from_numpy(y)
    vx=tensor(dev_x)
    model_=model(x.shape[-1])
    optim=torch.optim.AdamW(model_.parameters(),lr=.0018,weight_decay=.0002)
    best=-1
    levels=np.arange(.3,.81,.06)
    print(opt.name,'fit',x.shape,'dev',vx.shape,flush=True)
    for ep in range(1,opt.epochs+1):
        model_.train()
        for sub in np.array_split(rnd.permutation(len(x)),int(np.ceil(len(x)/4096))):
            p=model_(x[sub]); target=y[sub]
            ce=F.binary_cross_entropy_with_logits(p,target)
            s=p.sigmoid(); dn=1-((2*(s*target).sum(dim=0)+1)/((s+target).sum(dim=0)+1)).mean()
            loss=.64*ce+.36*dn
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        if ep%2 or ep<4:
            continue
        with torch.inference_mode():
            model_.eval()
            p=np.stack([model_(view).sigmoid().numpy() for view in vx])
        opts=[]
        for k in range(len(CLASSES)):
            choices=[]
            yt=dev_y[:,:,:,k]>0
            npix=yt.sum(axis=(1,2))
            for smooth in (0,.8,1.5):
                pk=p[:,:,:,k] if not smooth else ndi.gaussian_filter(p[:,:,:,k],(0,smooth,smooth))
                for t in levels:
                    fg=pk>=t
                    sp=fg.sum(axis=(1,2)); tp=(fg&yt).sum(axis=(1,2))
                    dd=2*tp[npix>0]/(npix+sp)[npix>0]
                    neg=(sp[npix==0]/(SIZE*SIZE)).mean() if (npix==0).any() else 0
                    choices.append((dd.mean()-2.5*neg,dd.mean(),t,smooth,neg))
            opts.append(max(choices))
        score=np.mean([v[0] for v in opts])
        print(opt.name,ep,round(float(score),5),[round(float(v[1]),4) for v in opts],flush=True)
        if score<=best:
            continue
        best=score
        dst=HERE/'models';dst.mkdir(exist_ok=True)
        fs=dst/f'{opt.name}.npz'
        state={k:v.detach().numpy() for k,v in model_.state_dict().items()}
        np.savez_compressed(fs,mean=mean,std=std,thresholds=np.array([v[2] for v in opts]),
                            smooth=np.array([v[3] for v in opts]),epoch=ep,**state)
        (dst/f'{opt.name}.json').write_text(json.dumps({'epoch':ep,'test_labels_used':False,
          'score':float(score),'dev_mean_dice':{k:float(v[1]) for k,v in zip(CLASSES,opts)},
          'checkpoint_sha256':hashlib.sha256(fs.read_bytes()).hexdigest(),'train_count':len(fit),'dev_count':len(dev)},indent=2)+'\n')
    print('FROZEN',opt.name,best,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=keys)
    parser.add_argument('--epochs',type=int,default=30)
    main(parser.parse_args())


@lru_cache(maxsize=2)
def pixel_parameters(name):
    with np.load(HERE/'models'/f'{name}.npz') as p:
        return {k:p[k] for k in p.files}


def infer_maps(feats,name):
    from scipy.special import expit
    p=pixel_parameters(name)
    x=np.clip((feats-p['mean'])/p['std'],-12,12)
    for i in (0,3):
        x=(x@p[f'{i}.weight'].T)+p[f'{i}.bias']
        x=(x-x.mean(axis=-1,keepdims=True))/np.sqrt(x.var(axis=-1,keepdims=True)+1e-5)
        x=x*p[f'{i+1}.weight']+p[f'{i+1}.bias']
        x=x*expit(x)
    probs=expit((x@p['6.weight'].T)+p['6.bias'])
    for k,sigma in enumerate(p['smooth']):
        if sigma:
            probs[...,k]=ndi.gaussian_filter(probs[...,k],(0,sigma,sigma))
    info={'epoch':int(p['epoch']),'thresholds':p['thresholds'].tolist(),
          'scope':'Controlled analytical regions, domain-specific raster/pixel evidence'}
    return np.moveaxis(probs,-1,1),info
