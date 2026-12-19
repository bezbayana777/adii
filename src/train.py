"""Train, select on validation only, then evaluate held-out sequences once."""
import argparse,json,random,time,hashlib,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import UNet,probabilities
from data import Patches,load_stack,normalize,counts,metrics


def evaluate(model,folders,device,thresholds=(.5,),sample=False):
    totals={str(q):np.zeros(3,dtype=np.int64) for q in thresholds};frames={str(q):[] for q in thresholds};sequences=[]
    model.eval()
    for folder in folders:
        p=Path(folder);x,_=normalize(load_stack(p/'stack.tif'));y=load_stack(p/'mask.tif')
        indices=sorted(set([0,len(x)//4,len(x)//2,3*len(x)//4,len(x)-1])) if sample else range(len(x))
        seq=[]
        for t in indices:
            score=probabilities(model,x[t],device)
            for q in thresholds:
                c=counts(y[t],score>=q);totals[str(q)]+=c;m=metrics(c);frames[str(q)].append(m)
                if len(thresholds)==1:seq.append(dict(frame=t,**m))
        if seq:sequences.append({'id':p.name,'frames':seq})
    results={q:{'pooled_pixels':metrics(c),'mean_frame':{k:float(np.mean([m[k] for m in frames[q] if m[k] is not None])) for k in ['dice','iou','precision','recall']},'frames':len(frames[q])} for q,c in totals.items()}
    return {'thresholds':results,'sequences':sequences,'sampled_frames':sample}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data');ap.add_argument('--output',default='outputs/unet_v1')
    ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--steps',type=int,default=96);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'split.json').exists():raise FileExistsError('Choose a fresh output directory to preserve previous runs')
    torch.set_num_threads(2);seed=20261219;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA PyTorch is required for this training run')
    device=torch.device('cuda');torch.cuda.manual_seed_all(seed)
    folders=sorted([p.parent for p in Path(args.data).rglob('annotation.json') if (p.parent/'stack.tif').exists()])
    if len(folders)<10:raise ValueError('At least 10 independent sequences required')
    audit=[];seen=set()
    for p in folders:
        for name in ['stack.tif','mask.tif','annotation.json']:
            if not (p/name).is_file():raise FileNotFoundError(p/name)
        x=load_stack(p/'stack.tif');y=load_stack(p/'mask.tif')
        if x.shape!=y.shape or not np.isin(y,[0,1]).all():raise ValueError(f'Invalid truth: {p}')
        sha=hashlib.sha256((p/'stack.tif').read_bytes()).hexdigest()
        if sha in seen:raise ValueError(f'Duplicate source sequence: {p}')
        seen.add(sha);a=json.loads((p/'annotation.json').read_text(encoding='utf-8'))
        if a.get('source_sha256') and sha!=a['source_sha256']:raise ValueError(f'Hash mismatch: {p}')
        audit.append({'id':p.name,'shape':list(x.shape),'sha256':sha,'foreground_fraction':float(y.mean())})
    del x,y
    order=np.random.default_rng(seed).permutation(len(folders));nt=max(2,round(len(folders)*.15));nv=nt
    split={'train':[str(folders[i]) for i in order[nt+nv:]],'validation':[str(folders[i]) for i in order[nt:nt+nv]],'test':[str(folders[i]) for i in order[:nt]],'seed':seed}
    (out/'split.json').write_text(json.dumps(split,indent=2),encoding='utf-8');(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    config=dict(seed=seed,width=16,crop=192,batch=2,accumulation=2,epochs=args.epochs,steps=args.steps,learning_rate=.001,loss='0.5 BCE(pos_weight=2) + 0.5 soft Dice',normalization='sequence percentiles 0.5/99.8',torch=str(torch.__version__),numpy=str(np.__version__),gpu=torch.cuda.get_device_name(),threads=2,selection='mean frame Dice on five fixed frames per validation sequence; threshold .5; final threshold on full validation only')
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Split', {k:len(split[k]) for k in ['train','validation','test']},flush=True)
    model=UNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda');sampler=Patches(split['train'],seed,192);history=[];best=-1;started=time.perf_counter()
    # Real forward/backward memory probe, before sustained training.
    x,y=sampler.batch(2);x=x.to(device);y=y.to(device);torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda'):
        z=model(x);probe=F.binary_cross_entropy_with_logits(z,y)
    scaler.scale(probe).backward();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
    memory={'probe_peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'probe_peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20,'free_mb':torch.cuda.mem_get_info()[0]/2**20}
    (out/'memory_test.json').write_text(json.dumps(memory,indent=2));print('Memory probe',memory,flush=True)
    del x,y,z,probe
    try:
        for epoch in range(1,args.epochs+1):
            model.train();losses=[];opt.zero_grad(set_to_none=True)
            for step in range(args.steps):
                x,y=sampler.batch(2);x=x.to(device);y=y.to(device)
                with torch.autocast('cuda'):
                    z=model(x);bce=F.binary_cross_entropy_with_logits(z,y,pos_weight=torch.tensor(2.,device=device));p=z.sigmoid().float();dice=1-(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1);loss=.5*bce+.5*dice.mean()
                if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                scaler.scale(loss/2).backward()
                if (step+1)%2==0 or step+1==args.steps:
                    scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
                if (step+1)%24==0:print(f'Epoch {epoch}/{args.epochs} step {step+1}/{args.steps} loss={np.mean(losses):.4f}',flush=True)
            val=evaluate(model,split['validation'],device,sample=True)['thresholds']['0.5']['mean_frame']['dice']
            row={'epoch':epoch,'loss':float(np.mean(losses)),'validation_sample_dice':val,'seconds':time.perf_counter()-started};history.append(row)
            (out/'history.json').write_text(json.dumps(history,indent=2))
            print('EPOCH',json.dumps(row),flush=True)
            checkpoint={'state_dict':model.state_dict(),'width':16,'threshold':.5,'epoch':epoch,'config':config}
            torch.save(checkpoint,out/'last.pt')
            if val>best:best=val;torch.save(checkpoint,out/'best.pt')
            for group in opt.param_groups:group['lr']=.001*(.15+.85*(1-epoch/args.epochs))
    except KeyboardInterrupt:
        print('Interrupted. Completed epochs preserved; no final test performed.',flush=True);return
    ckpt=torch.load(out/'best.pt',map_location=device,weights_only=True);model.load_state_dict(ckpt['state_dict'])
    validation=evaluate(model,split['validation'],device,thresholds=(.25,.35,.45,.5,.55,.65,.75))
    threshold=max(validation['thresholds'],key=lambda q:validation['thresholds'][q]['mean_frame']['dice']);ckpt['threshold']=float(threshold)
    torch.save(ckpt,out/'best.pt');(out/'validation.json').write_text(json.dumps(validation,indent=2))
    print('Selected threshold',threshold,'best epoch',ckpt['epoch'],flush=True)
    test=evaluate(model,split['test'],device,thresholds=(float(threshold),))
    (out/'test.json').write_text(json.dumps(test,indent=2));print('TEST',json.dumps(test['thresholds']),flush=True)
    (out/'completed.json').write_text(json.dumps({'seconds':time.perf_counter()-started,'best_epoch':ckpt['epoch'],'threshold':float(threshold),'peak_gpu_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'weights_sha256':hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':main()
