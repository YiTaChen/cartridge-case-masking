"""Same-grid grayscale relief local segmentation using three observed photometric channels."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from mm_next.paired.orientation import relief_features
from mm_next.paired.fine import restore

def network():
    import torch
    from torch import nn
    def block(i,o):
        return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.GroupNorm(4,o),nn.SiLU(),
                             nn.Conv2d(o,o,3,padding=1,bias=False),nn.GroupNorm(4,o),nn.SiLU())
    class Local(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1=block(3,8);self.e2=block(8,16);self.e3=block(16,24)
            self.d2=block(40,16);self.d1=block(24,8);self.out=nn.Conv2d(8,3,1)
        def forward(self,x):
            from torch.nn.functional import avg_pool2d,interpolate
            a=self.e1(x);b=self.e2(avg_pool2d(a,2));c=self.e3(avg_pool2d(b,2))
            def up(x,y):return torch.cat((interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False),y),1)
            return self.out(self.d1(up(self.d2(up(c,b)),a)))
    return Local()

def probabilities(net,features):
    import torch
    from torch.nn.functional import interpolate
    x=torch.as_tensor(features,dtype=torch.float32)
    if x.ndim==3:x=x[None]
    views=[torch.rot90(x,k,(-2,-1)) for k in range(4)]
    with torch.inference_mode():
        pred=net(interpolate(torch.cat(views),size=(72,72),mode='bilinear',align_corners=False)).sigmoid()
        pred=interpolate(pred,size=x.shape[-2:],mode='bilinear',align_corners=False)
    return torch.stack([torch.rot90(v,-k,(-2,-1)) for k,v in enumerate(pred.chunk(4))]).mean(0).numpy()
