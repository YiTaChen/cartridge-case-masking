"""Shared release candidate in the working image coordinates of an Ames slope raster."""
from pathlib import Path
from functools import lru_cache
import json,numpy as np
from scipy import ndimage as nd
from mm_next.paired.fine import resize,cleanup
from mm_next.paired.orientation import relief_features
try:
    from .learned import network,probabilities
    from .texture import coordinates,features,unpack,predict_table
except ImportError:
    from learned import network,probabilities
    from texture import coordinates,features,unpack,predict_table
HERE=Path(__file__).resolve().parent
@lru_cache(maxsize=4)
def load_checkpoint(name):
    import torch
    ck=torch.load(HERE/name,map_location='cpu',weights_only=True)
    net=network();net.load_state_dict(ck['weights']);net.eval()
    return net,ck['levels']
@lru_cache(maxsize=1)
def forest():
    with np.load(HERE/'texture.npz') as a:return {k:a[k].copy() for k in a.files}
def fields(pixels,net_name='local.pt',include_texture=False):
    feat,box=relief_features(pixels)
    rr=np.hypot(*(np.indices(feat.shape[1:],dtype='f')-(feat.shape[1]-1)/2))/feat.shape[1]
    if np.median(feat[0][(rr>.37)&(rr<.47)])-np.median(feat[0][rr<.14])<.09:return None
    if np.std(nd.gaussian_filter(feat[1],3))<.32*max(1.e-5,np.std(feat[1])):return None
    model,levels=load_checkpoint(net_name);p=probabilities(model,feat)[0]
    extra=None
    if include_texture:
        anchor,ac=load_checkpoint('anchor.pt')
        core=probabilities(anchor,feat)[0,0]>=ac[0]
        grid=coordinates(core)
        if grid is not None:
            f=features(feat,grid);tex=predict_table(f,forest())
            extra=unpack(tex,grid,feat.shape[1:])
    return p,extra,box,levels
def green(result,shape,weight,level):
    p,extra,(a,b,c,d),_=result
    prob=p[2];prob=prob*(1-weight)+extra*weight if extra is not None and weight else prob
    out=np.zeros(shape,bool);m=resize(prob,(c-a,d-b))>=level
    # Keep separate angular sectors. Disconnected ribbons can be legitimate.
    labels,n=nd.label(m);sizes=np.bincount(labels.ravel());sizes[0]=0
    out[a:c,b:d]=sizes[labels]>=max(3,.00022*m.size)
    return out
def blue(result,previous,weight,offset,level):
    if not weight:return previous
    p,_,(a,b,c,d),_=result;src=previous[a:c,b:d]
    prob=resize(p[1],(c-a,d-b));cut=np.clip(level,1.e-3,1-1.e-3)
    evidence=np.log(np.clip(prob,.001,.999)/(1-np.clip(prob,.001,.999)))-np.log(cut/(1-cut))
    if np.any(src):
        rad=np.sqrt(src.sum()/np.pi);dist=nd.distance_transform_edt(src)-nd.distance_transform_edt(~src)
        signed=dist/max(2,.26*rad)+offset
        m=(1-weight)*signed+weight*evidence>=0
    else:
        # Only recover a blank proposal with a connected distal response and a clear core/shoulder pair.
        m=cleanup(prob>=max(level,.50),'drag')
        cm=p[0]>.55;ncm=int(cm.sum());nbl=np.count_nonzero(p[1]>=max(level,.50))
        if ncm<30 or not .035*ncm<=nbl<=.63*ncm:return previous
        if np.max(p[1])<.75:return previous
    out=np.zeros(previous.shape,bool);out[a:c,b:d]=cleanup(m,'drag')
    return out
