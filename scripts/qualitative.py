"""Generate explicit, matched qualitative comparison grids from saved predictions."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import index_dir
from plot_predictions import load_probs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--images',required=True);p.add_argument('--masks',required=True);p.add_argument('--predictions',action='append',required=True,help='NAME=directory');p.add_argument('--ids',nargs='+',required=True,help='Explicit sample stems');p.add_argument('--output',required=True,type=Path);p.add_argument('--size',type=int,default=256);a=p.parse_args()
    x=index_dir(a.images);y=index_dir(a.masks);models=[]
    for spec in a.predictions:
        name,folder=spec.split('=',1);files={}
        for f in Path(folder).iterdir():
            if f.suffix.lower() in {'.npy','.png','.jpg','.jpeg','.tif','.tiff','.bmp'}:
                if f.stem in files:raise ValueError(f'Duplicate {f.stem}')
                files[f.stem]=f
        models.append((name,files))
    fig,axs=plt.subplots(len(a.ids),2+len(models),figsize=(2*(2+len(models)),2*len(a.ids)),squeeze=False)
    for i,id in enumerate(a.ids):
        im=cv2.imread(str(x[id]));gt=cv2.imread(str(y[id]),0)
        axs[i,0].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axs[i,1].imshow(gt,cmap='gray')
        for j,(name,files) in enumerate(models,2):axs[i,j].imshow(load_probs(files[id],a.size)>.5,cmap='gray',vmin=0,vmax=1)
        for ax in axs[i]:ax.axis('off')
    for ax,title in zip(axs[0],['Image','GT']+[n for n,_ in models]):ax.set_title(title)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(a.output,dpi=1200);plt.close(fig)
if __name__=='__main__':main()
