"""Exploratory short-object proposals; no ground truth or FANT imports.

Shape and temporal evidence are heuristics, not biological identification.
Compact stationary objects remain uncertain rather than being erased.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class SmallConfig:
    low_probability: float = .12
    noise_high: float = 4.
    noise_low: float = 2.
    min_area: int = 3
    max_area: int = 180
    max_length: float = 30.
    elongation: float = 1.8
    motion_radius: float = 20.
    min_motion: float = 1.5
    motion_cosine: float = .5


def proposals(image,score,base,config):
    smooth=ndi.gaussian_filter(image.astype('float32'),.8)
    residual=smooth-ndi.gaussian_filter(image.astype('float32'),6.)
    center=float(np.median(residual));noise=max(1.4826*float(np.median(np.abs(residual-center))),1e-5)
    snr=(residual-center)/noise
    classical=ndi.binary_propagation(snr>=config.noise_high,mask=snr>=config.noise_low,structure=np.ones((3,3),bool))
    labels,n=ndi.label(classical|(score>=config.low_probability),structure=np.ones((3,3),bool))
    objects=[]
    # Components touching a model detection are not independent short objects.
    # In particular, do not add halos around existing long filaments.
    occupied=ndi.binary_dilation(base,iterations=1)
    for label,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        local=labels[sl]==label;area=int(local.sum())
        if not config.min_area<=area<=config.max_area or np.any(occupied[sl]&local):continue
        coords=np.argwhere(local)+np.array([sl[0].start,sl[1].start])
        covariance=np.cov(coords.astype(float),rowvar=False,bias=True)
        eigenvalues=np.maximum(np.linalg.eigvalsh(covariance),0)
        length=float(4*np.sqrt(eigenvalues[-1]+.25));width=float(4*np.sqrt(eigenvalues[0]+.25))
        if length>config.max_length:continue
        yy,xx=coords.T
        peak=float(snr[yy,xx].max());prob=float(score[yy,xx].max())
        if peak<config.noise_high and prob<.2:continue
        objects.append({'coords':coords,'center':coords.mean(0),'area':area,'length':length,'width':width,
                        'elongation':length/width,'contrast_sigma':peak,'max_probability':prob})
    return objects


def neighbors(obj,objects,tree,config):
    if tree is None:return []
    distances,indices=tree.query(obj['center'],k=min(8,len(objects)),distance_upper_bound=config.motion_radius)
    selected=[]
    for distance,index in zip(np.atleast_1d(distances),np.atleast_1d(indices)):
        if not np.isfinite(distance) or index>=len(objects):continue
        other=objects[int(index)]
        ratio=other['area']/obj['area']
        if .4<=ratio<=2.5:selected.append(other)
    # Do not invent motion by jumping between several stationary neighboring
    # spots until some three-point trajectory happens to fit. Ambiguity stays
    # uncertain; use the nearest compatible observation in each adjacent frame.
    return selected[:1]


def motion_supported(t,obj,all_objects,trees,config):
    # Check first/middle/last positions of an offline three-frame window.
    # Query only a bounded number of nearest candidates, never all pairs.
    for start in range(max(0,t-2),min(t,len(all_objects)-3)+1):
        position=t-start
        paths=[[obj]]
        if position==1:
            left=neighbors(obj,all_objects[start],trees[start],config)
            right=neighbors(obj,all_objects[start+2],trees[start+2],config)
            paths=[[a,obj,b] for a in left for b in right]
        elif position==0:
            paths=[[obj,b,c] for b in neighbors(obj,all_objects[start+1],trees[start+1],config)
                   for c in neighbors(b,all_objects[start+2],trees[start+2],config)]
        else:
            paths=[[a,b,obj] for b in neighbors(obj,all_objects[start+1],trees[start+1],config)
                   for a in neighbors(b,all_objects[start],trees[start],config)]
        for a,b,c in paths:
            v=b['center']-a['center'];w=c['center']-b['center'];nv=float(np.linalg.norm(v));nw=float(np.linalg.norm(w))
            if min(nv,nw)<config.min_motion or max(nv,nw)>config.motion_radius:continue
            if max(nv,nw)/min(nv,nw)>3:continue
            if float(np.dot(v,w)/(nv*nw))>=config.motion_cosine:return True
    return False


def refine(images,scores,base,config=None,progress=None):
    config=config or SmallConfig()
    if images.shape!=scores.shape or images.shape!=base.shape:raise ValueError('Shapes must match')
    objects=[]
    for t in range(len(images)):
        objects.append(proposals(images[t],scores[t],base[t]>0,config))
        if progress:progress(t+1,len(images))
    trees=[cKDTree(np.stack([o['center'] for o in frame])) if frame else None for frame in objects]
    accepted=np.zeros_like(base,dtype='uint8');uncertain=np.zeros_like(base,dtype='uint8');records=[]
    for t,frame in enumerate(objects):
        for i,obj in enumerate(frame):
            shape_supported=(obj['elongation']>=config.elongation and obj['length']>=4 and obj['contrast_sigma']>=5)
            temporal_supported=motion_supported(t,obj,objects,trees,config)
            supported=shape_supported or temporal_supported
            yy,xx=obj['coords'].T
            # A width-3 centerline proposal avoids turning a blurred spot into a large disk.
            y0,x0=yy.min(),xx.min();local=np.zeros((yy.max()-y0+1,xx.max()-x0+1),bool);local[yy-y0,xx-x0]=True
            centerline=skeletonize(local)
            thin=ndi.binary_dilation(centerline,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool))&local
            py,px=np.where(thin);py+=y0;px+=x0
            destination=accepted if supported else uncertain;destination[t,py,px]=1
            records.append({'frame':t,'candidate':i+1,'y':float(obj['center'][0]),'x':float(obj['center'][1]),
                            'area':obj['area'],'length_px_estimate':obj['length'],'elongation':obj['elongation'],
                            'contrast_sigma':obj['contrast_sigma'],'max_probability':obj['max_probability'],
                            'shape_supported':bool(shape_supported),'motion_supported':bool(temporal_supported),
                            'decision':'included_by_rules' if supported else 'uncertain'})
    enhanced=((base>0)|(accepted>0)).astype('uint8')
    return enhanced,accepted,uncertain,{'config':asdict(config),'objects':records,
                                     'included_candidates':sum(r['decision']=='included_by_rules' for r in records),
                                     'uncertain_candidates':sum(r['decision']=='uncertain' for r in records),
                                     'note':'Exploratory rules, not biological ground truth. A moving spot is not proof of a filament. Existing trained weights and base mask are unchanged.'}
