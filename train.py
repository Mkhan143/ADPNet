"""Portable training entry point. Test data must not be used for selection."""
import argparse
import csv
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from models import ADPNet
from data import PolypDataset
from losses import make_loss
from metrics import NAMES, per_image_metrics
from utils import seed_all, device_for, load_checkpoint, write_json


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, help='JSON configuration; CLI overrides values')
    for k in ('train-images','train-masks','val-images','val-masks','output','backbone-weights','initialize-from'):
        p.add_argument('--'+k)
    p.add_argument('--pretrained',action='store_true',help='Download Res2Net weights')
    p.add_argument('--device',default='auto'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--size',type=int,default=256); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--epochs',type=int,default=128); p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--workers',type=int,default=0); p.add_argument('--save-every',type=int,default=8)
    p.add_argument('--loss',choices=['historical','paper_equations'],default='historical')
    p.add_argument('--variant',choices=['full','without_asapm','without_dctm','baseline'],default='full')
    p.add_argument('--allow-candidate-ablation',action='store_true')
    p.add_argument('--selection',choices=['val','train','last'],default='val')
    p.add_argument('--color',choices=['bgr','rgb'],default='bgr')
    p.add_argument('--no-augment',action='store_true'); p.add_argument('--legacy-mask',action='store_true')
    p.add_argument('--historical-logit-threshold',action='store_true',help='Reproduce historical training metric threshold only')
    p.add_argument('--threads',type=int,default=0)
    p.add_argument('--attention-mode',choices=['historical','spatial'],default='historical')
    prelim,_=p.parse_known_args()
    if prelim.config:
        cfg=json.loads(prelim.config.read_text()); allowed={a.dest for a in p._actions}-{'help','config'}
        if not isinstance(cfg,dict) or set(cfg)-allowed: p.error('Unknown configuration keys')
        p.set_defaults(**cfg)
    a=p.parse_args()
    if not all((a.train_images,a.train_masks,a.output)): p.error('Specify train images, masks and output')
    if bool(a.val_images)!=bool(a.val_masks): p.error('Provide both validation paths')
    if a.selection=='val' and not a.val_images: p.error('Validation paths required for val selection; explicitly choose train or last otherwise')
    if a.selection not in ('val','train','last') or a.color not in ('bgr','rgb') or a.loss not in ('historical','paper_equations'): p.error('Invalid config choice')
    if a.batch_size<2 or a.epochs<1 or a.lr<=0 or a.workers<0 or a.save_every<0: p.error('Invalid training settings; batch size must be >=2 for pooled BatchNorm')
    if a.variant != "full" and not a.allow_candidate_ablation: p.error("Ablation code is reconstructed, not recovered; explicitly allow candidate ablation")
    return a

def epoch(model,loader,loss_fn,device,optimizer=None,legacy_threshold=False):
    training=optimizer is not None; model.train(training)
    total=0.; count=0; sums=torch.zeros(len(NAMES),dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for x,y,_ in loader:
            x=x.to(device); y=y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            z=model(x); loss=loss_fn(z,y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            if training:
                loss.backward(); optimizer.step()
            total+=float(loss.detach())*len(x); count+=len(x)
            sums+=per_image_metrics(z.detach(),y,historical_logit_threshold=legacy_threshold and training).sum(0).cpu()
    if not count: raise RuntimeError('No samples processed')
    return {'loss':total/count,**dict(zip(NAMES,(sums/count).tolist())), 'n':count}

def main():
    a=parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    seed_all(a.seed); device=device_for(a.device)
    train_set=PolypDataset(a.train_images,a.train_masks,a.size,a.color,not a.no_augment,a.legacy_mask)
    val_set=PolypDataset(a.val_images,a.val_masks,a.size,a.color,False,a.legacy_mask) if a.val_images else None
    if len(train_set)<2: raise ValueError('At least two training images required')
    if val_set:
        for j in (0,1):
            if {p[j].resolve() for p in train_set.pairs}&{p[j].resolve() for p in val_set.pairs}: raise ValueError('Training/validation file overlap')
    # Only drop a singleton last batch: pooled BN requires more than one value per channel.
    train_loader=DataLoader(train_set,batch_size=a.batch_size,shuffle=True,num_workers=a.workers,drop_last=len(train_set)%a.batch_size==1)
    val_loader=DataLoader(val_set,batch_size=a.batch_size,num_workers=a.workers) if val_set else None
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if (out/'history.csv').exists() or (out/'best.pth').exists(): raise FileExistsError('Use a new output directory to avoid overwriting a run')
    write_json(out/'config.json',{**vars(a),'config':str(a.config) if a.config else None,'resolved_device':str(device),'torch_version':str(torch.__version__)})
    with (out/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['subset','image','mask'])
        for name,ds in [('train',train_set),('val',val_set)]:
            if ds: w.writerows((name,str(x),str(y)) for x,y in ds.pairs)
    model=ADPNet(pretrained=a.pretrained,backbone_weights=a.backbone_weights,variant=a.variant,attention_mode=a.attention_mode).to(device)
    if a.initialize_from: load_checkpoint(model,a.initialize_from,device)
    loss_fn=make_loss(a.loss); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5)
    best=-float('inf')
    for i in range(1,a.epochs+1):
        t=epoch(model,train_loader,loss_fn,device,opt,a.historical_logit_threshold)
        v=epoch(model,val_loader,loss_fn,device) if val_loader else {}
        scheduler.step(v['loss'] if v else t['loss'])
        score=v['dice'] if a.selection=='val' else t['dice'] if a.selection=='train' else float(i)
        if score>best:
            best=score; torch.save(model.state_dict(),out/'best.pth')
            write_json(out/'best.json',{'epoch':i,'selection':a.selection,'score':score})
        torch.save(model.state_dict(),out/'last.pth')
        if a.save_every and i%a.save_every==0: torch.save(model.state_dict(),out/f'epoch_{i:03d}.pth')
        row={'epoch':i,'lr_next':opt.param_groups[0]['lr'],**{'train_'+k:val for k,val in t.items()},**{'val_'+k:val for k,val in v.items()}}
        with (out/'history.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row.keys());
            if i==1: w.writeheader()
            w.writerow(row)
        print(json.dumps(row),flush=True)

if __name__=='__main__': main()
