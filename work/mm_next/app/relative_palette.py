"""Read relative elevation only when an image matches the supported X3P display legend."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree

COLORS = ((15,26,88),(27,72,138),(32,118,152),(49,159,135),(120,187,88),(221,216,70),(250,239,151))
EMPTY = (10,14,25)

@lru_cache(maxsize=1)
def color_tree():
    stops=np.asarray(COLORS,float)
    steps=np.arange(256)/255.
    rgb=np.stack([np.interp(steps,np.linspace(0,1,len(stops)),channel) for channel in stops.T],axis=1)
    return cKDTree(np.rint(rgb))

def decode(image):
    """Return a quantized unit-height field and measured support, or abstain on other legends."""
    rgb=np.asarray(image)
    if rgb.ndim!=3 or rgb.shape[2]<3 or rgb.dtype!=np.uint8:return None
    rgb=rgb[...,:3]
    tree=color_tree()
    def classify(pixels):
        pixels=pixels.astype(np.int16)
        distance,idx=tree.query(pixels)
        # White/black/neutral pixels outside the specimen can be screenshot padding.
        neutral=(pixels.max(-1)-pixels.min(-1)<=5)
        absent=(np.max(abs(pixels-np.asarray(EMPTY)),axis=-1)<=12)|neutral
        supported=(distance<=17)&~absent
        return supported,absent,idx,distance
    small=rgb[::max(1,rgb.shape[0]//160),::max(1,rgb.shape[1]//160)]
    keep,bg,values,distance=classify(small)
    if (keep|bg).mean()<.970 or keep.mean()<.19:return None
    if np.quantile(distance[keep],.85)>5.6 or np.ptp(np.percentile(values[keep],[1,98]))<42:return None
    # Row blocks cap the temporary allocation for full-size uploads.
    mask=np.zeros(rgb.shape[:2],bool);height=np.zeros(rgb.shape[:2],np.float32)
    for y in range(0,len(rgb),128):
        good,_,v,_=classify(rgb[y:y+128]);mask[y:y+128]=good;height[y:y+128]=v/255
    return height,mask

def predict(image):
    result=decode(image)
    if result is None:return None
    from multimodal.height.segment import predict as height_candidates
    heights,valid=result
    candidates=height_candidates(heights,valid)
    layers=('red','cyan','green','drag','purple')
    return {'masks':{k:candidates[k] for k in layers},'status':candidates['statuses'],
            'confidence':candidates['confidence'], 'validity':valid,
            'diagnostics':{'mode':'height_palette','method':'verified_relative_height_palette',
                           'heightUnits':'relative_0_to_1','validFraction':float(valid.mean()),
                           'saturatedFraction':float(((heights[valid]==0)|(heights[valid]==1)).mean()),
                           'nativeCues':candidates['diagnostics']}}
