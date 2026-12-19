"""TIFF data access and paired patch augmentation. No FANT dependencies."""
import json
from pathlib import Path
from collections import OrderedDict
import numpy as np
import tifffile
import torch


def load_stack(path):
    a=tifffile.imread(path,maxworkers=1)
    if a.ndim==2:a=a[None]
    if a.ndim!=3 or a.dtype.kind not in 'buif' or not np.isfinite(a).all():
        raise ValueError(f'Expected finite grayscale T,H,W TIFF: {path}')
    return a


def normalize(a):
    sample=a.ravel()[::max(1,a.size//500000)]
    lo,hi=np.percentile(sample,[.5,99.8])
    if hi<=lo:lo,hi=float(a.min()),float(a.max())
    # NumPy scalar percentiles can promote a float32 array to float64.
    x=np.clip((a.astype('float32')-float(lo))/max(float(hi-lo),1e-6),0,1).astype('float32',copy=False)
    return x,{'low':float(lo),'high':float(hi),'rule':'sequence percentiles 0.5,99.8; min/max fallback'}


def counts(truth,pred):
    t=np.asarray(truth,bool);p=np.asarray(pred,bool)
    return np.array([np.sum(t&p),np.sum(~t&p),np.sum(t&~p)],dtype=np.int64)


def metrics(c):
    tp,fp,fn=map(int,c)
    return dict(tp=tp,fp=fp,fn=fn,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)


class Patches:
    def __init__(self,folders,seed=2026,size=192):
        self.folders=[Path(x) for x in folders];self.rng=np.random.default_rng(seed)
        self.size=size;self.cache=OrderedDict()

    def sequence(self,i):
        if i not in self.cache:
            p=self.folders[i];x,_=normalize(load_stack(p/'stack.tif'));y=load_stack(p/'mask.tif')
            self.cache[i]=(x,y)
            if len(self.cache)>4:self.cache.popitem(last=False)
        self.cache.move_to_end(i)
        return self.cache[i]

    def batch(self,n):
        images=[];masks=[];r=self.rng;s=self.size
        for _ in range(n):
            x,y=self.sequence(int(r.integers(len(self.folders))));t=int(r.integers(len(x)))
            h,w=x.shape[-2:]
            if min(h,w)<s:raise ValueError('Training image smaller than crop')
            yy=int(r.integers(h-s+1));xx=int(r.integers(w-s+1))
            if r.random()<.7:
                coords=np.argwhere(y[t]>0)
                if len(coords):
                    cy,cx=coords[int(r.integers(len(coords)))];yy=int(np.clip(cy-r.integers(s),0,h-s));xx=int(np.clip(cx-r.integers(s),0,w-s))
            a=x[t,yy:yy+s,xx:xx+s];b=y[t,yy:yy+s,xx:xx+s]
            k=int(r.integers(4));a=np.rot90(a,k);b=np.rot90(b,k)
            if r.random()<.5:a=a[:,::-1];b=b[:,::-1]
            a=np.clip(a*r.uniform(.8,1.2)+r.uniform(-.03,.03)+r.normal(0,r.uniform(0,.015),a.shape),0,1)
            images.append(a.astype('float32'));masks.append(b.astype('float32'))
        return torch.from_numpy(np.stack(images)[:,None]),torch.from_numpy(np.stack(masks)[:,None])
