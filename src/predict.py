"""Predict binary TIFF masks and create a local visual inspection page."""
import argparse,base64,io,json,hashlib,time,webbrowser,uuid
from pathlib import Path
import numpy as np
import tifffile
import torch
from PIL import Image
from model import UNet,probabilities
from data import load_stack,normalize,counts,metrics


def png(a):
    buffer=io.BytesIO();Image.fromarray(a).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


def viewer(path,images,masks,truth=None,base_masks=None,uncertain=None):
    frames=[]
    for t,(x,m) in enumerate(zip(images,masks)):
        gray=(x*255).clip(0,255).astype('uint8');rgb=np.repeat(gray[...,None],3,axis=2)
        overlay=rgb.copy();overlay[m>0]=(overlay[m>0]*.5+np.array([0,255,0])*.5).astype('uint8')
        if base_masks is not None:
            added=(m>0)&(base_masks[t]==0)
            overlay[added]=(rgb[added]*.4+np.array([0,220,255])*.6).astype('uint8')
            if uncertain is not None:
                u=(uncertain[t]>0)&(m==0);overlay[u]=(rgb[u]*.3+np.array([255,195,0])*.7).astype('uint8')
        f={'raw':png(gray),'mask':png((m>0).astype('uint8')*255),'overlay':png(overlay)}
        if base_masks is not None:
            b=base_masks[t]>0;bo=rgb.copy();bo[b]=(bo[b]*.5+np.array([0,255,0])*.5).astype('uint8')
            f['base_mask']=png(b.astype('uint8')*255);f['base_overlay']=png(bo)
            f['all_mask']=png(((m>0)|(uncertain[t]>0)).astype('uint8')*255)
        if truth is not None:
            err=rgb.copy();tp=(m>0)&(truth[t]>0);fp=(m>0)&(truth[t]==0);fn=(m==0)&(truth[t]>0)
            err[tp]=[0,190,0];err[fp]=[255,50,50];err[fn]=[0,130,255];f['errors']=png(err)
            if base_masks is not None:
                err=rgb.copy();err[b&(truth[t]>0)]=[0,190,0];err[b&(truth[t]==0)]=[255,50,50];err[~b&(truth[t]>0)]=[0,130,255];f['base_errors']=png(err)
        frames.append(f)
    html='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка сегментации</title>
<style>body{background:#161b22;color:#e6edf3;font:16px sans-serif;margin:24px}input{width:65%}.grid{display:flex;flex-wrap:wrap;gap:16px}figure{margin:0;max-width:48%}img{width:512px;max-width:100%;image-rendering:pixelated}figcaption{padding:10px 0}button{padding:8px}p{max-width:1000px}</style>
<h1>Проверка сегментации филаментов</h1>
<p>Зелёный на наложении — предсказание модели. Белый на маске — филамент, чёрный — фон. Яркость исходного изображения нормализована для просмотра.</p>
<p id="ruleslegend" hidden>Бирюзовый — короткие кандидаты, добавленные по форме или движению. Жёлтый — сомнительные объекты, не включённые в итоговую маску. Правила дают гипотезы, а не подтверждают биологическую природу объекта. Эталон может не включать самые короткие нити.</p>
<label id="modepanel" hidden>Сравнение: <select id="mode"><option value="enhanced">Модель + правила для коротких объектов</option><option value="base">Исходная модель</option><option value="all">Все кандидаты — до отсеивания</option></select></label>
<button id="prev">←</button> <input id="slider" type="range" min="0" value="0"> <button id="next">→</button> <b id="label"></b>
<div class="grid"><figure><figcaption>Исходный кадр</figcaption><img id="raw"></figure><figure><figcaption>Бинарная маска</figcaption><img id="mask"></figure><figure><figcaption>Наложение</figcaption><img id="overlay"></figure><figure id="errorpanel"><figcaption>Эталон: зелёный — совпадение, красный — лишнее, синий — пропущено</figcaption><img id="errors"></figure></div>
<script>const frames=FRAMES_DATA;const s=document.getElementById('slider');s.max=frames.length-1;
const mode=document.getElementById('mode');document.getElementById('modepanel').hidden=!frames[0].base_mask;document.getElementById('ruleslegend').hidden=!frames[0].base_mask;mode.onchange=show;
function show(){let i=Number(s.value),f=frames[i],base=mode.value==='base'&&!!f.base_mask,all=mode.value==='all'&&!!f.all_mask;document.getElementById('raw').src=f.raw;document.getElementById('mask').src=f[all?'all_mask':base?'base_mask':'mask'];document.getElementById('overlay').src=f[base?'base_overlay':'overlay'];document.getElementById('label').textContent=`Кадр ${i+1} / ${frames.length}`;document.getElementById('errorpanel').hidden=!f.errors||all;if(f.errors)document.getElementById('errors').src=f[base?'base_errors':'errors'];}
s.oninput=show;document.getElementById('prev').onclick=()=>{s.value=Math.max(0,Number(s.value)-1);show()};document.getElementById('next').onclick=()=>{s.value=Math.min(frames.length-1,Number(s.value)+1);show()};show();</script></html>'''
    path.write_text(html.replace('FRAMES_DATA',json.dumps(frames)),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input');ap.add_argument('--output');ap.add_argument('--choose-file',action='store_true');ap.add_argument('--open-viewer',action='store_true')
    ap.add_argument('--weights',default='outputs/unet_v1/best.pt');ap.add_argument('--truth');ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--sensitive',action='store_true',help=argparse.SUPPRESS)  # Compatibility with older commands; always enabled.
    args=ap.parse_args()
    if args.choose_file and not args.input:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk();root.withdraw()
        args.input=filedialog.askopenfilename(title='Выберите запись TIFF для сегментации',initialdir=str(Path('data/unlabeled').resolve()),filetypes=[('TIFF','*.tif *.tiff')])
        root.destroy()
        if not args.input:return
    if not args.input:ap.error('--input is required unless --choose-file is used')
    out=Path(args.output) if args.output else Path('outputs')/('prediction_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    if out.exists():raise FileExistsError('Choose a new output folder; previous results will not be overwritten')
    source=Path(args.input)
    if source.suffix.lower() not in ['.tif','.tiff']:raise ValueError('This independent reader supports grayscale TIFF. GMV requires a separately verified conversion.')
    # Explicit memory limit for this simple viewer. GPU only receives one frame/tile.
    with tifffile.TiffFile(source) as f:
        shape=f.series[0].shape
        if int(np.prod(shape))*(f.series[0].dtype.itemsize+16)>768*2**20:
            raise MemoryError('Input too large for full-sequence visual viewer; split into smaller TIFFs first')
    x,norm=normalize(load_stack(source));truth=load_stack(args.truth) if args.truth else None
    if truth is not None and (truth.shape!=x.shape or not np.isin(truth,[0,1]).all()):raise ValueError('Truth must be matching binary TIFF')
    torch.set_num_threads(2);device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    ckpt=torch.load(args.weights,map_location='cpu',weights_only=True);model=UNet(ckpt['width']).to(device);model.load_state_dict(ckpt['state_dict']);model.eval()
    threshold=ckpt['threshold'];masks=np.empty(x.shape,dtype='uint8');per_frame=[];started=time.perf_counter()
    scores=np.empty(x.shape,dtype='float16')
    for t in range(len(x)):
        score=probabilities(model,x[t],device);masks[t]=(score>=threshold).astype('uint8')
        scores[t]=score
        print(f'Frame {t+1}/{len(x)}',flush=True)
    from small_filaments import refine
    base_masks=masks.copy()
    masks,accepted,uncertain,small_report=refine(x,scores,base_masks,progress=lambda t,n:print(f'Candidate scan {t}/{n}',flush=True))
    del scores
    if truth is not None:per_frame=[dict(frame=t,**metrics(counts(truth[t],masks[t]))) for t in range(len(x))]
    out.mkdir(parents=True)
    tifffile.imwrite(out/'mask.tif',masks,photometric='minisblack',metadata={'axes':'TYX'})
    if base_masks is not None:
        for name,array in [('mask_model',base_masks),('accepted_small',accepted),('uncertain_small',uncertain),('mask_all_candidates',((masks>0)|(uncertain>0)).astype('uint8'))]:
            tifffile.imwrite(out/(name+'.tif'),array,photometric='minisblack',metadata={'axes':'TYX'})
        (out/'small_candidates.json').write_text(json.dumps(small_report,indent=2),encoding='utf-8')
    viewer(out/'viewer.html',x,masks,truth,base_masks,uncertain)
    report={'input':str(source.resolve()),'weights':str(Path(args.weights).resolve()),'weights_sha256':hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),'shape':list(x.shape),'threshold':threshold,'normalization':norm,'device':str(device),'seconds':time.perf_counter()-started,'frame_metrics':per_frame}
    if per_frame:report['mean_frame']={k:float(np.mean([m[k] for m in per_frame if m[k] is not None])) for k in ['dice','iou','precision','recall']}
    report['mode']='sensitive_rules'
    if small_report:
        report['short_object_rules']={k:v for k,v in small_report.items() if k!='objects'}
        if truth is not None:
            original=[metrics(counts(truth[t],base_masks[t])) for t in range(len(x))]
            report['base_mean_frame']={k:float(np.mean([m[k] for m in original if m[k] is not None])) for k in ['dice','iou','precision','recall']}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('Open',out/'viewer.html',flush=True)
    if args.open_viewer:webbrowser.open((out/'viewer.html').resolve().as_uri())


if __name__=='__main__':main()
