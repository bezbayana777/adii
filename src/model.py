"""Compact U-Net; architecture family: Ronneberger et al., 2015.
Independent implementation for binary Track A segmentation.
"""
import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        w=width
        self.enc=nn.ModuleList([block(1,w),block(w,w*2),block(w*2,w*4)])
        self.bottom=block(w*4,w*8)
        self.dec=nn.ModuleList([block(w*12,w*4),block(w*6,w*2),block(w*3,w)])
        self.out=nn.Conv2d(w,1,1)

    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.bottom(x)
        for layer,skip in zip(self.dec,reversed(skips)):
            x=layer(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        return self.out(x)


def probabilities(model, frame, device):
    """One frame on GPU at a time; large frames use weighted overlapping tiles."""
    import numpy as np
    h,w=frame.shape
    with torch.inference_mode(), torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
        if max(h,w)<=512:
            return model(torch.from_numpy(frame.copy())[None,None].to(device)).sigmoid()[0,0].float().cpu().numpy()
        tile=256;step=192
        padded=np.pad(frame,((0,max(0,tile-h)),(0,max(0,tile-w))),mode='edge')
        ph,pw=padded.shape
        ys=sorted(set(list(range(0,ph-tile+1,step))+[ph-tile]))
        xs=sorted(set(list(range(0,pw-tile+1,step))+[pw-tile]))
        weights=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),.01).astype('float32')
        total=np.zeros_like(padded);den=np.zeros_like(padded)
        for y in ys:
            for x in xs:
                p=model(torch.from_numpy(padded[y:y+tile,x:x+tile].copy())[None,None].to(device)).sigmoid()[0,0].float().cpu().numpy()
                total[y:y+tile,x:x+tile]+=p*weights;den[y:y+tile,x:x+tile]+=weights
        return (total/den)[:h,:w]
