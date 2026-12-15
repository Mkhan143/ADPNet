"""Compute mean per-image segmentation metrics from supplied, matched prediction files."""
import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from data import index_dir
from plot_predictions import load_probs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--masks',required=True);p.add_argument('--predictions',action='append',required=True,help='NAME=directory');p.add_argument('--output',type=Path,required=True);p.add_argument('--size',type=int,default=256);p.add_argument('--legacy-mask',action='store_true');a=p.parse_args();gt=index_dir(a.masks)
    if not gt:raise ValueError('Empty ground truth')
    rows=[]
    for spec in a.predictions:
        name,folder=spec.split('=',1);files={}
        for f in Path(folder).iterdir():
            if f.suffix.lower() in {'.npy','.png','.jpg','.jpeg','.tif','.tiff','.bmp'}:
                if f.stem in files:raise ValueError(f'Duplicate prediction stem {f.stem}')
                files[f.stem]=f
        if set(files)!=set(gt):raise ValueError(f'{name}: missing or unexpected prediction stems')
        for stem,mask in gt.items():
            y=cv2.imread(str(mask),0)
            if y is None:raise ValueError(mask)
            y=cv2.resize(y,(a.size,a.size),interpolation=cv2.INTER_LINEAR if a.legacy_mask else cv2.INTER_NEAREST);y=y>(0 if y.max()<=1 else 127);z=load_probs(files[stem],a.size)>.5
            tp=np.count_nonzero(y&z);fp=np.count_nonzero(~y&z);fn=np.count_nonzero(y&~z);e=1e-15
            rows.append({'model':name,'image':stem,'dice':(2*tp+e)/(2*tp+fp+fn+e),'iou':(tp+e)/(tp+fp+fn+e),'recall':(tp+e)/(tp+fn+e),'precision':(tp+e)/(tp+fp+e),'accuracy':np.mean(y==z)})
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'per_image.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    metrics=['dice','iou','recall','precision','accuracy'];summary=[]
    for name in dict.fromkeys(r['model'] for r in rows):
        r=[x for x in rows if x['model']==name];summary.append({'model':name,'n_images':len(r),**{k:float(np.mean([x[k] for x in r])) for k in metrics}})
    with (a.output/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
if __name__=='__main__':main()
