"""Evaluate an ADPNet state dictionary on an explicitly held-out dataset."""
import argparse
import csv
from pathlib import Path
import time
import cv2
import torch
from torch.utils.data import DataLoader
from models import ADPNet
from data import PolypDataset
from metrics import NAMES, per_image_metrics
from utils import device_for, load_checkpoint, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','checkpoint','output'): p.add_argument('--'+k,required=True)
    p.add_argument('--size',type=int,default=256); p.add_argument('--device',default='auto')
    p.add_argument('--color',choices=['bgr','rgb'],default='bgr'); p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--legacy-mask',action='store_true'); p.add_argument('--threads',type=int,default=0)
    p.add_argument("--variant",choices=["full","without_asapm","without_dctm","baseline"],default="full")
    p.add_argument("--allow-candidate-ablation",action="store_true")
    p.add_argument("--save-probabilities",action="store_true")
    p.add_argument('--attention-mode',choices=['historical','spatial'],default='historical')
    a=p.parse_args()
    if a.variant != "full" and not a.allow_candidate_ablation: p.error("Candidate ablation requires explicit opt-in")
    if not 0<=a.threshold<=1: p.error('threshold must be in [0,1]')
    if a.threads: torch.set_num_threads(a.threads)
    device=device_for(a.device); model=load_checkpoint(ADPNet(variant=a.variant,attention_mode=a.attention_mode),a.checkpoint).to(device).eval()
    ds=PolypDataset(a.images,a.masks,a.size,a.color,False,a.legacy_mask)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); (out/'masks').mkdir(exist_ok=True)
    if (out/'per_image.csv').exists(): raise FileExistsError('Use a new evaluation directory')
    if a.save_probabilities: (out/"probabilities").mkdir(exist_ok=True)
    rows=[]; timing=[]
    with torch.inference_mode():
        for x,y,names in DataLoader(ds,batch_size=1):
            x,y=x.to(device),y.to(device)
            if device.type=='cuda': torch.cuda.synchronize(device)
            start=time.perf_counter(); z=model(x)
            if device.type=='cuda': torch.cuda.synchronize(device)
            timing.append(time.perf_counter()-start)
            scores=per_image_metrics(z,y,a.threshold)[0].cpu().tolist()
            rows.append({'image':names[0],**dict(zip(NAMES,scores))})
            if a.save_probabilities:
                import numpy as np
                np.save(out/'probabilities'/f'{names[0]}.npy',z.sigmoid()[0,0].float().cpu().numpy())
            mask=(z.sigmoid()[0,0]>a.threshold).byte().cpu().numpy()*255
            if not cv2.imwrite(str(out/'masks'/f'{names[0]}.png'),mask): raise IOError('Mask save failed')
    with (out/'per_image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    result={k:sum(r[k] for r in rows)/len(rows) for k in NAMES}
    result.update(n_images=len(rows),threshold=a.threshold,mean_forward_seconds=sum(timing)/len(timing),checkpoint=a.checkpoint,device=str(device),color=a.color,size=a.size,legacy_mask=a.legacy_mask,variant=a.variant,attention_mode=a.attention_mode)
    write_json(out/'summary.json',result); print(result)

if __name__=='__main__': main()
