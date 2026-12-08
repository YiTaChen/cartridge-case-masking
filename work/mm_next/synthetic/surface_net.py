"""Dense synthetic segmentation from visible texture or photometric height, in input coordinates."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .synthetic import CLASSES, grayscale
from relief import photometric

HERE = Path(__file__).resolve().parent
SIZE = 128

class InsufficientPhotometry(ValueError):
    """The supported lights provide too little information for the learned height features."""

def fields(raster, views=None, metadata=None):
    """Only measured image intensities and supplied light calibration enter these channels."""
    g = grayscale(raster)
    scale = SIZE / max(g.shape)
    small = (max(1, round(g.shape[1]*scale)), max(1, round(g.shape[0]*scale)))
    def reduce(a):
        return np.asarray(Image.fromarray(np.asarray(a,dtype='float32')).resize(small,Image.Resampling.BILINEAR))
    outside = None
    if views is not None:
        stack = np.stack([reduce(grayscale(v)) for v in views])
        # Rotated uploads can have an opaque matte. Extend the valid surface on the working copy.
        matte = (np.max(stack, axis=0) < metadata.get('ambient', .28) - .08) | (np.min(stack, axis=0) > .995)
        edge = np.zeros_like(matte); edge[[0,-1],:] = True; edge[:,[0,-1]] = True
        outside = ndimage.binary_propagation(edge & matte, mask=matte)
        if outside.any() and not outside.all():
            nearest = ndimage.distance_transform_edt(outside,return_distances=False,return_indices=True)
            stack = stack[:, nearest[0], nearest[1]]
        _, _, plane, support = photometric(stack, metadata['light_directions'], metadata.get('ambient', .28))
        if support < .65:
            raise InsufficientPhotometry('Insufficient calibrated pixels in synthetic capture')
    else:
        plane = reduce(g)
        # The calibrated generator has an ambient floor. A rotated image's black matte
        # acquires a dim interpolation fringe which can distort even robust percentiles.
        black = plane < .08
        if black.any() and not black.all():
            edge = np.zeros_like(black); edge[[0,-1],:] = True; edge[:,[0,-1]] = True
            outside = ndimage.binary_propagation(edge & black, mask=plane<.24)
            outside = ndimage.binary_dilation(outside,iterations=2)
            if not outside.all():
                nearest = ndimage.distance_transform_edt(outside,return_distances=False,return_indices=True)
                plane = plane[tuple(nearest)]
    # Normalize the central dynamic range, leaving local variations at their observed scale.
    normal = ndimage.gaussian_filter(plane, 1)
    observed = normal if outside is None or outside.all() else normal[~outside]
    low, high = np.percentile(observed, [4,96])
    span = max(float(high-low), .24 if views is not None else .035)
    plane = (plane-(low+high)*.5)/span
    blur = ndimage.gaussian_filter(plane,.85)
    broad = ndimage.gaussian_filter(plane,4)
    medium = ndimage.gaussian_filter(plane,2)
    fine = plane - blur
    dy = ndimage.sobel(blur,axis=0) / 8
    dx = ndimage.sobel(blur,axis=1) / 8
    values = np.stack([plane, broad, 3*(plane-broad), 5*(plane-medium), 8*fine,
                       5*np.hypot(dx,dy), 10*ndimage.laplace(blur),
                       np.full_like(blur,float(views is not None))])
    hpad, wpad = SIZE-small[1], SIZE-small[0]
    top,left = hpad//2,wpad//2
    values = np.pad(values,((0,0),(top,hpad-top),(left,wpad-left)),mode='edge')
    return np.clip(values,-5,5).astype('float32'), (top,left,small[1],small[0])

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class SurfaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=block(32,24)
        self.s2=block(24,36)
        self.s3=block(36,48)
        self.s4=block(48,64)
        self.s5=block(64,80)
        self.u4=block(80+64,54)
        self.u3=block(54+48,42)
        self.u2=block(42+36,32)
        self.u1=block(32+24,26)
        self.out=nn.Conv2d(26,20,1)
    def forward(self,x):
        def merge(a,b):
            return torch.cat([F.interpolate(a,size=b.shape[-2:],mode='nearest'),b],dim=1)
        a=self.stem(F.pixel_unshuffle(x,2))
        b=self.s2(F.max_pool2d(a,2)); c=self.s3(F.max_pool2d(b,2))
        d=self.s4(F.max_pool2d(c,2)); e=self.s5(F.max_pool2d(d,2))
        z=self.u4(merge(e,d)); z=self.u3(merge(z,c)); z=self.u2(merge(z,b)); z=self.u1(merge(z,a))
        return F.pixel_shuffle(self.out(z),2)

@lru_cache(maxsize=1)
def trained():
    model=SurfaceNet()
    model.load_state_dict(torch.load(HERE/'models/surface.pt',weights_only=True,map_location='cpu'))
    return model.eval()

def probabilities(image, views=None, metadata=None):
    stack,region=fields(image,views,metadata)
    # Rotation pooling takes place internally. All channels are scalars under image rotation.
    tensor=torch.from_numpy(stack[None])
    with torch.inference_mode():
        tensors=torch.cat([torch.rot90(tensor,k,(-2,-1)) for k in range(4)])
        result=trained()(tensors).sigmoid()
        probs=torch.stack([torch.rot90(result[k],-k,(-2,-1)) for k in range(4)]).mean(0).numpy()
    top,left,h,w=region
    shape=grayscale(image).shape
    return np.stack([np.asarray(Image.fromarray(p[top:top+h,left:left+w]).resize(shape[::-1],Image.Resampling.BILINEAR))
                     for p in probs])

def make_mask(prob, threshold, area):
    mask=prob>=threshold
    if area:
        labels,n=ndimage.label(mask,np.ones((3,3),bool))
        if n:
            counts=np.bincount(labels.ravel())
            minimum=area*mask.size/(SIZE*SIZE)
            mask=(labels!=0) & (counts[labels]>=minimum)
    return mask

@lru_cache(maxsize=1)
def configuration():
    return json.loads((HERE/'models/surface.json').read_text())

def refined_masks(image, mode, views=None, metadata=None):
    recipe=configuration()[mode]
    if not recipe:
        return {}
    prob=probabilities(image,views,metadata)
    return {key:make_mask(prob[CLASSES.index(key)],cfg['threshold'],cfg['min_area'])
            for key,cfg in recipe.items()}

def predict_selected(image, mode, *, metadata=None, views=None, include_trial=False):
    """Use the frozen development winner for each layer and retain the explicit blue trial."""
    from .orientation import predict_upload
    try:
        updated = refined_masks(image, mode, views, metadata)
    except InsufficientPhotometry:
        packet = predict_upload(image, mode, metadata=metadata, views=views, include_trial=include_trial)
        packet['diagnostics']['surfaceModelLayers'] = []
        packet['diagnostics']['surfaceModelStatus'] = 'insufficient_photometric_support'
        return packet
    if set(updated) == set(CLASSES) and not include_trial:
        packet = {'masks': {}, 'status': {}, 'diagnostics': {}}
    else:
        packet = predict_upload(image, mode, metadata=metadata, views=views, include_trial=include_trial)
    packet['masks'].update(updated)
    packet['status'].update({key: 'candidate' if mask.any() else 'review' for key, mask in updated.items()})
    packet['diagnostics']['surfaceModelLayers'] = sorted(updated)
    return packet
