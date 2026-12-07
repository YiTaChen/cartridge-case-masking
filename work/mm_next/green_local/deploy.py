"""Height-only specialist for the measured-hole-shear candidate."""
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit, logit

if __package__:
    from .texture_features import stack
else:
    from texture_features import stack

HERE=Path(__file__).resolve().parent
CUTOFF=.52


@lru_cache(maxsize=1)
def weights():
    with np.load(HERE/'height_texture.npz',allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def texture_score(feat):
    pixels=stack(feat).reshape(-1,98)
    w=weights()
    response=np.full(len(pixels),float(w['intercept'][0]),dtype=np.float64)
    for first in w['offsets'][:-1]:
        node=np.full(len(pixels),first,dtype=np.int32)
        pending=np.arange(len(pixels),dtype=np.int32)
        while pending.size:
            paths=node[pending]
            leaves=w['is_leaf'][paths].astype(bool)
            active=pending[~leaves]
            if not active.size:
                break
            step=node[active]
            values=pixels[active,w['feature_idx'][step]]
            goes_left=np.where(np.isnan(values),w['missing_go_to_left'][step],values<=w['num_threshold'][step])
            node[active]=first+np.where(goes_left,w['left'][step],w['right'][step])
            pending=active
        response+=w['value'][node]
    return expit(response).reshape(112,112)


def score_height(feat, network):
    """Return (continuous green score, cutoff) from encoded height and the base CNN.

    The network is the existing frozen height Local instance used for the crop.
    Call on a 3×112×112 finite float32 tensor. This route is for Ames height only.
    """
    import torch
    image=np.asarray(feat,dtype=np.float32)
    if image.shape != (3,112,112) or not np.isfinite(image).all():
        raise ValueError('Expected one finite height feature tensor with shape 3×112×112')
    views=[]
    keys=[]
    for turn in range(4):
        rotated=np.rot90(image,turn,axes=(-2,-1))
        views.extend((rotated,rotated[...,::-1]))
        keys.extend(((turn,False),(turn,True)))
    with torch.inference_mode():
        proposals=network(torch.from_numpy(np.ascontiguousarray(views))).sigmoid()[:,2].cpu().numpy()
    aligned=[np.rot90(a[:,::-1] if mirror else a,-turn) for a,(turn,mirror) in zip(proposals,keys)]
    rotation=np.mean(aligned,axis=0)
    texture=texture_score(image)
    mixed=expit(.45*logit(np.clip(rotation,.003,.997))+.55*logit(np.clip(texture,.003,.997)))
    return ndi.gaussian_filter(mixed,1.2).astype(np.float32), CUTOFF
