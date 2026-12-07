"""Ames annular ROI candidates on native height or an existing relief raster."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from .x3p_io import read_x3p
    from .partial_annulus import predict_partial_annulus
else:
    from x3p_io import read_x3p
    from partial_annulus import predict_partial_annulus

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
SIZE = 128
NOMINAL = (-.58, .58)


def luma(image):
    if isinstance(image,(str,Path)):
        with Image.open(image) as im:
            return luma(im)
    if isinstance(image,Image.Image):
        image = np.asarray(image.convert('L'))
    data = np.asarray(image)
    if data.ndim==3 and data.shape[2]>=3:
        data = data[...,:3] @ np.array([.299,.587,.114],dtype=np.float32)
    if data.ndim!=2 or not data.size or not np.isfinite(data).all():
        raise ValueError('Expected a finite grayscale or RGB relief raster')
    data = data.astype(np.float32)
    if data.max()>1.01:
        data /= 255
    return np.clip(data,0,1)


def resize(values,shape):
    return np.asarray(Image.fromarray(values).resize((shape[1],shape[0]),Image.Resampling.BILINEAR))


def features(grey):
    g = resize(grey,(SIZE,SIZE))
    gy,gx = np.gradient(ndi.gaussian_filter(g,1.1))
    gx *= 8
    gy *= 8
    side = np.linspace(-1,1,SIZE,dtype=np.float32)
    x,y = np.meshgrid(side,side)
    local = g - ndi.gaussian_filter(g,3.3)
    return np.stack([g,gx,gy,np.hypot(gx,gy),np.clip(local*4,-1,1),x,y,np.hypot(x,y)]).astype(np.float32)


def model():
    import torch
    from torch import nn
    def conv(a,b):
        return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),
                             nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=conv(8,12); self.b=conv(12,20); self.c=conv(20,28); self.d=conv(28,40)
            self.e=conv(68,28); self.f=conv(48,20); self.g=conv(32,12); self.out=nn.Conv2d(12,1,1)
        def forward(self,x):
            pool=nn.functional.max_pool2d
            def up(t,skip):
                return torch.cat((nn.functional.interpolate(t,scale_factor=2,mode='nearest'),skip),dim=1)
            a=self.a(x); b=self.b(pool(a,2)); c=self.c(pool(b,2)); d=self.d(pool(c,2))
            return self.out(self.g(up(self.f(up(self.e(up(d,c)),b)),a)))
    return SmallUNet()


@lru_cache(maxsize=4)
def weights(name):
    import torch
    ckpt = torch.load(MODELS / (name + '.pt'),map_location='cpu',weights_only=True)
    net = model()
    net.load_state_dict(ckpt['weights'])
    net.eval()
    return net,ckpt


def gradients(z,valid=None,xy_spacing=None):
    z = np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or min(z.shape)<12:
        raise ValueError('Expected a 2D native X3P height grid')
    keep = np.isfinite(z)
    if valid is not None:
        valid = np.asarray(valid,dtype=bool)
        if valid.shape!=z.shape:
            raise ValueError('Validity mask is off-grid')
        keep &= valid
    if keep.sum()<40:
        raise ValueError('Too few valid height measurements')
    dx,dy = tuple(xy_spacing) if xy_spacing is not None else (1,1)
    if min(dx,dy)<=0:
        raise ValueError('Native pixel spacing must be positive')
    gy,gx = np.gradient(np.where(keep,z,np.median(z[keep])))
    ok = keep.copy()
    ok[1:,:]&=keep[:-1,:]; ok[:-1,:]&=keep[1:,:]; ok[:,1:]&=keep[:,:-1]; ok[:,:-1]&=keep[:,1:]
    if ok.sum()<30:
        raise ValueError('Too few valid local neighborhoods')
    return gx/dx,gy/dy,ok,keep


def render(gx,gy,ok,direction=NOMINAL):
    shade = direction[0]*gx+direction[1]*gy
    lo,hi = np.percentile(shade[ok],(2,98))
    gray = np.zeros(shade.shape,dtype=np.uint8)
    gray[ok] = np.rint(np.clip((shade[ok]-lo)/max(1e-12,hi-lo),0,1)*255).astype(np.uint8)
    im=Image.fromarray(gray)
    im.thumbnail((550,550),Image.Resampling.LANCZOS)
    return im


def model_prob(grey,name):
    import torch
    net,ckpt=weights(name)
    with torch.inference_mode():
        p=net(torch.from_numpy(features(grey)[None])).sigmoid().numpy()[0,0]
    return p,float(ckpt['thresholds'][0])


def result(p,threshold,shape,route,keep=None):
    field=resize(p,shape)
    mask=field>=threshold
    if keep is not None:
        mask &= keep
    fraction=float(mask.mean())
    confidence=float(np.mean(field[mask])) if mask.any() else 0.
    gate=.045<=fraction<=.53
    return {'red':mask if gate else np.zeros(shape,bool),
            'status':'annular_breech_face_roi_candidate' if gate else 'review_insufficient_annular_support',
            'confidence':confidence if gate else 0.,
            'diagnostics':{'route':route,'area_fraction_before_gate':fraction,'threshold':float(threshold),
                           'working_grid':[SIZE,SIZE]}}


def predict_height(z,valid=None,xy_spacing=None):
    gx,gy,ok,keep=gradients(z,valid,xy_spacing)
    proxy=render(gx,gy,ok)
    grey=luma(proxy)
    repaired=predict_partial_annulus(grey,np.asarray(z).shape,keep)
    if repaired is not None:
        repaired['diagnostics']['light_direction_xy']=list(NOMINAL)
        return repaired
    p,t=model_prob(grey,'nominal')
    output=result(p,t,np.asarray(z).shape,'height_to_fixed_nominal_light',keep)
    output['diagnostics']['light_direction_xy']=list(NOMINAL)
    return output


def predict_x3p(path):
    z,valid,meta=read_x3p(path)
    out=predict_height(z,valid,meta['xy_spacing_metadata'])
    out['diagnostics']['native']=meta
    return out


def predict_relief(image):
    grey=luma(image)
    repaired=predict_partial_annulus(grey)
    if repaired is not None:
        return repaired
    activation=json.loads((MODELS/'relief-freeze.json').read_text())
    p,t=model_prob(grey,activation['model'])
    calibration=MODELS/'relief-route.json'
    diagnostics={}
    route=activation['model']
    if calibration.is_file():
        selector=json.loads(calibration.read_text())
        if selector['mode']=='image_phase_route':
            if selector['augmented_model_sha256']!=activation['sha256']:
                raise ValueError('Relief route does not match the frozen segmentation weights')
            if __package__:
                from .route import corrected
            else:
                from route import corrected
            p,route,angle,strength=corrected(grey,p,t,selector)
            diagnostics={'relative_light_phase_deg':angle,'phase_strength':strength}
    out=result(p,t,grey.shape,route)
    out['diagnostics'].update(diagnostics)
    return out


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--domain',choices=('height','relief'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=predict_x3p(args.input) if args.domain=='height' else predict_relief(args.input)
    args.out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(result.pop('red').astype(np.uint8)*255).save(args.out/'red.png')
    (args.out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
