"""Image-only relief rendering candidates; no physical part or process is modelled."""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
CLASSES = ('red', 'cyan', 'green', 'drag', 'purple')
SIZE = 128
LUMA = np.array([.299, .587, .114], dtype=np.float32)


def grayscale(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return grayscale(im)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert('RGB'))
    a = np.asarray(image)
    if not a.size or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[-1] < 3):
        raise ValueError('Expected a nonempty grayscale or RGB raster')
    a = a.astype(np.float32) / (255 if np.nanmax(a) > 1.01 else 1)
    if a.ndim == 3:
        a = a[..., :3] @ LUMA
    if not np.all(np.isfinite(a)):
        raise ValueError('Rendered image contains invalid pixels')
    return np.clip(a, 0, 1)


def resize(a, shape, method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(a).resize(tuple(shape)[::-1], method))


def photometric(views, directions, ambient=.28):
    """Recover slopes only from a registered calibrated Lambertian render stack."""
    if views is None or not 3<=len(views)<=12 or directions is None or not 0<=ambient<1:
        raise ValueError('Need 3 to 12 registered view files and light directions')
    rasters=[grayscale(im) for im in views]
    if len({a.shape for a in rasters})!=1:
        raise ValueError('All views must share the displayed raster grid')
    stack = np.stack(rasters,axis=0)
    lights = np.asarray(directions,dtype=np.float64).copy()
    if lights.shape != (len(stack),3) or not np.all(np.isfinite(lights)) or np.linalg.cond(lights)>10:
        raise ValueError('Need at least three well-conditioned registered light directions')
    brightness=np.linalg.norm(lights,axis=1,keepdims=True)
    if (brightness<=1e-6).any():
        raise ValueError('Every light needs a nonzero direction')
    lights /= brightness
    intensity = np.clip((stack - ambient) / (1 - ambient), 0, 1)
    # Discard shadowed and saturated observations in each pixel.
    visible = (stack > ambient + .012) & (stack < .990)
    signal = np.einsum('ki,kxy->ixy', np.linalg.pinv(lights).T, intensity)
    # We use calibrated render directions so each shadow pattern has few combinations.
    bits = np.bitwise_or.reduce(visible.astype(np.uint16) << np.arange(len(stack), dtype=np.uint16)[:,None,None], axis=0)
    available = np.ones(bits.shape, dtype=bool)
    for code in np.unique(bits):
        kk = np.flatnonzero((int(code) >> np.arange(len(stack))) & 1)
        positions = bits == code
        if len(kk) < 3 or np.linalg.cond(lights[kk]) > 10:
            available[positions] = False
            continue
        signal[:, positions] = np.linalg.pinv(lights[kk]) @ intensity[kk][:, positions]
    nz = signal[2]
    usable = available & (nz > .18)
    px = np.divide(-signal[0], nz, out=np.zeros_like(nz), where=usable)
    py = np.divide(-signal[1], nz, out=np.zeros_like(nz), where=usable)
    px, py = (np.clip(a, -2, 2).astype(np.float32) for a in (px,py))
    qx, qy = np.meshgrid(2*np.pi*np.fft.fftfreq(px.shape[1]), 2*np.pi*np.fft.fftfreq(px.shape[0]))
    den = qx*qx+qy*qy
    den[0,0] = 1
    height = np.fft.ifft2((-1j*qx*np.fft.fft2(px)-1j*qy*np.fft.fft2(py))/den).real.astype(np.float32)
    return px, py, height, float(usable.mean())


def features(image, mode, views=None, metadata=None):
    grey = grayscale(image)
    g = resize(grey, (SIZE, SIZE))
    if mode == 'synthetic_multilight':
        if views is None or not metadata or 'light_directions' not in metadata:
            raise ValueError('Multi-light requires calibrated registered render inputs')
        if len(views) > 12:
            raise ValueError('At most 12 registered light images are accepted')
        px, py, z, usable = photometric(views, metadata['light_directions'], metadata.get('ambient', .28))
        if px.shape != grey.shape or usable < .65:
            raise ValueError('Insufficient valid photometric support on the stated grid')
        gx, gy = [resize(t, g.shape) for t in (px,py)]
        z = resize(z, g.shape)
        q = np.quantile(z, [0.05, 0.95])
        g = np.clip((z-q[0])/max(.02, q[1]-q[0]),0,1).astype(np.float32)
    else:
        smooth = ndi.gaussian_filter(g, 1.1)
        gy, gx = np.gradient(smooth)
        gx*=8
        gy*=8
        usable = None
    side = np.linspace(-1,1,SIZE,dtype=np.float32)
    x, y = np.meshgrid(side,side)
    local = g - ndi.gaussian_filter(g, 3.3)
    return np.stack([g, gx, gy, np.hypot(gx,gy), np.clip(local*4,-1,1), x, y, np.hypot(x,y)]), usable


def model(channels):
    import torch
    from torch import nn
    def conv(n,m):
        return nn.Sequential(nn.Conv2d(n,m,3,padding=1),nn.BatchNorm2d(m),nn.ReLU(),
                             nn.Conv2d(m,m,3,padding=1),nn.BatchNorm2d(m),nn.ReLU())
    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=conv(8,12); self.b=conv(12,20); self.c=conv(20,28); self.d=conv(28,40)
            self.e=conv(68,28); self.f=conv(48,20); self.g=conv(32,12)
            self.out=nn.Conv2d(12,channels,1)
        def forward(self,x):
            pool=nn.functional.max_pool2d
            def up(t,skip):
                return torch.cat([nn.functional.interpolate(t,scale_factor=2,mode='nearest'),skip],dim=1)
            a=self.a(x);b=self.b(pool(a,2));c=self.c(pool(b,2));d=self.d(pool(c,2))
            return self.out(self.g(up(self.f(up(self.e(up(d,c)),b)),a)))
    return SmallUNet()


@lru_cache(maxsize=3)
def load_checkpoint(name):
    import torch
    checkpoint = torch.load(HERE/'models'/f'{name}.pt',map_location='cpu',weights_only=True)
    network = model(len(checkpoint['thresholds']))
    network.load_state_dict(checkpoint['weights'])
    network.eval()
    return network, checkpoint


def infer_features(batch, name):
    import torch
    network, ckpt = load_checkpoint(name)
    with torch.inference_mode():
        probabil = network(torch.from_numpy(batch.astype(np.float32))).sigmoid().numpy()
    return probabil, ckpt


def predict(image, *, mode='relief_gray', metadata=None, views=None):
    grey = grayscale(image)
    result = {'masks':{k:np.zeros(grey.shape,np.uint8) for k in CLASSES},
              'status':{k:'unassessed' for k in CLASSES},
              'diagnostics':{'mode':mode,'shape':list(grey.shape)}}
    diagnostics = result['diagnostics']
    if mode=='height_palette':
        diagnostics['limitation'] = 'Palette color requires confirmed height mapping, valid support and calibration.'
        return result
    if mode=='relief_gray':
        return add_local_cues(grey,result)

    modes = {'ames_relief':('ames',('red',)),
             'synthetic_single':('pixel_single',CLASSES),
             'synthetic_multilight':('pixel_multi',CLASSES)}
    if mode not in modes:
        raise ValueError('Unsupported relief input mode')
    name, keys = modes[mode]
    try:
        if name.startswith('pixel'):
            if __package__:
                from .pixel_fit import maps, infer_maps
            else:
                from pixel_fit import maps, infer_maps
            feat, support = maps(grey,mode,views,metadata)
            pred,ckpt=infer_maps(feat[None],name)
        else:
            feat, support = features(grey, mode, views, metadata)
            pred,ckpt=infer_features(feat[None],name)
    except ValueError as e:
        diagnostics['limitation'] = str(e)
        for key in keys:
            result['status'][key] = 'review'
        return result
    diagnostics.update(reference_scope=ckpt['scope'], levels=ckpt['thresholds'], valid_photometric_fraction=support)
    for k, probability, cutoff in zip(keys,pred[0],ckpt['thresholds']):
        full = resize(probability, grey.shape)
        mask = full >= cutoff
        result['masks'][k] = mask.astype(np.uint8)
        result['status'][k] = 'candidate' if mask.any() else 'review'
    return add_local_cues(grey,result) if mode=='ames_relief' else result


def add_local_cues(grey,result):
    if __package__:
        from .evidence import detect
    else:
        from evidence import detect
    masks,diagnostics=detect(grey,result['masks']['red'])
    for target,mask in masks.items():
        result['status'][target]='candidate' if mask is not None and mask.any() else 'review'
        if mask is not None:
            result['masks'][target]=mask
    result['diagnostics']['projection_cues']=diagnostics
    result['diagnostics']['local_layer_scope']='Independent image cues; no real registered layer reference.'
    return result
