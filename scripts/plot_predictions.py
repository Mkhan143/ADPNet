"""Compare continuous pixel probability maps; never infer confidence from binary masks."""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import index_dir

def load_probs(path, size):
    if path.suffix=='.npy': x=np.load(path,allow_pickle=False)
    else:
        x=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if x is not None and x.ndim==3 and x.shape[2]==3 and np.array_equal(x[:,:,0],x[:,:,1]) and np.array_equal(x[:,:,0],x[:,:,2]): x=x[:,:,0]
        if x is None or x.ndim!=2: raise ValueError(f'Expected grayscale probability image: {path}')
        if not np.issubdtype(x.dtype,np.integer):raise ValueError(path)
        x=x.astype(np.float32)/(1 if x.max()<=1 else np.iinfo(x.dtype).max)
    if x.ndim!=2 or not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError(f'Invalid probability map: {path}')
    return cv2.resize(x.astype(np.float32),(size,size),interpolation=cv2.INTER_LINEAR)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--masks',type=Path,required=True);p.add_argument('--predictions',action='append',required=True,help='NAME=directory of NPY probabilities or grayscale probability images');p.add_argument('--output',type=Path,required=True);p.add_argument('--size',type=int,default=256);p.add_argument('--legacy-mask',action='store_true');p.add_argument('--allow-binary',action='store_true',help='Only for explicitly identified binary-mask comparisons');a=p.parse_args();g=index_dir(a.masks);a.output.mkdir(parents=True,exist_ok=True)
    if not g:raise ValueError('No masks')
    ts=np.linspace(0,1,101); rows=[]; roc=[]; pr=[]; dice=[]
    # 4096-bin pooled histograms approximate ROC/PR without keeping all pixels in memory.
    bins=4096
    for spec in a.predictions:
        name,folder=spec.split('=',1); files={}
        for f in sorted(Path(folder).iterdir()):
            if f.suffix.lower() in {'.npy','.png','.jpg','.jpeg','.tif','.tiff','.bmp'}:
                if f.stem in files:raise ValueError(f'Duplicate prediction stem {f.stem}')
                files[f.stem]=f
        if set(files)!=set(g):raise ValueError(f'{name}: prediction/GT stems differ')
        total_d=np.zeros(len(ts)); hp=np.zeros(bins,dtype=np.int64); hn=hp.copy(); continuous=False
        for stem,gt in g.items():
            y=cv2.imread(str(gt),cv2.IMREAD_GRAYSCALE)
            if y is None:raise ValueError(gt)
            y=cv2.resize(y,(a.size,a.size),interpolation=cv2.INTER_LINEAR if a.legacy_mask else cv2.INTER_NEAREST);y=y>(0 if y.max()<=1 else 127)
            z=load_probs(files[stem],a.size);continuous|=bool(np.any((z>0)&(z<1)))
            pos=np.sort(z[y]); neg=np.sort(z[~y]);tp=len(pos)-np.searchsorted(pos,ts,side='right');fp=len(neg)-np.searchsorted(neg,ts,side='right');total_d+=(2*tp+1e-15)/(len(pos)+tp+fp+1e-15)
            idx=np.minimum((z*(bins-1)).astype(int),bins-1);hp+=np.bincount(idx[y],minlength=bins);hn+=np.bincount(idx[~y],minlength=bins)
        if not continuous and not a.allow_binary:raise ValueError(f'{name}: all maps binary; cannot reconstruct confidence curves')
        if hp.sum()==0 or hn.sum()==0:raise ValueError('Both classes required for ROC/PR')
        tpc=np.r_[0,np.cumsum(hp[::-1])];fpc=np.r_[0,np.cumsum(hn[::-1])];tpr=tpc/hp.sum();fpr=fpc/hn.sum();prec=np.divide(tpc,tpc+fpc,out=np.ones_like(tpr),where=tpc+fpc>0);d=total_d/len(g)
        dice.append((name,ts,d));roc.append((name,fpr,tpr));pr.append((name,tpr,prec))
        integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
        rows.append({'model':name,'images':len(g),'roc_auc_binned':float(integrate(tpr,fpr)),'pr_auc_binned':float(integrate(prec,tpr)),'continuous':continuous,'bins':bins})
    for title,curves,xlabel,ylabel in [('dice_threshold',dice,'Threshold','Mean Dice'),('roc',roc,'False positive rate','True positive rate'),('pr',pr,'Recall','Precision')]:
        fig,ax=plt.subplots(figsize=(6,5))
        for name,x,y in curves:ax.plot(x,y,label=name)
        ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(a.output/(title+'.pdf'));fig.savefig(a.output/(title+'.png'),dpi=1200);plt.close(fig)
        with (a.output/(title+'.csv')).open('w',newline='') as f:w=csv.writer(f);w.writerow(['model','x','y']);w.writerows((name,float(xx),float(yy)) for name,x,y in curves for xx,yy in zip(x,y))
    with (a.output/'curve_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
