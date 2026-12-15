"""Manifest-driven ADPNet evaluation and optional candidate retraining."""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
from data import paired_files
ROOT=Path(__file__).resolve().parent

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--data-root',type=Path,default=Path('data'));p.add_argument('--checkpoint-root',type=Path,default=Path('checkpoints'));p.add_argument('--output',type=Path,default=Path('runs/reproduction'));p.add_argument('--device',default='auto');p.add_argument('--mode',choices=['check','evaluate','train'],default='check');p.add_argument('--jobs',nargs='+');p.add_argument('--allow-candidate-ablation',action='store_true');p.add_argument('--allow-unverified-training',action='store_true');p.add_argument('--train-config',type=Path,default=ROOT/'configs/historical.json');p.add_argument('--backbone-weights',type=Path);p.add_argument('--threads',type=int,default=0);a=p.parse_args()
    m=json.loads(a.manifest.read_text());jobs=[j for j in m['jobs'] if not a.jobs or j['id'] in a.jobs];
    if not jobs or (a.jobs and set(a.jobs)!={j['id'] for j in jobs}):p.error('Unknown or empty job selection')
    if a.mode=='train' and not a.allow_unverified_training:p.error('Retraining is an unverified experiment; use --allow-unverified-training explicitly')
    if a.mode=='train':
        cfg=json.loads(a.train_config.read_text())
        if cfg.get('selection','val')=='val':p.error('Suite retraining requires an explicit train/last selection config. For validation selection use train.py with an independently supplied validation split.')
    cache={}; hashes={}; issues=[]; rows=[]
    def get(key):
        if key in cache:return cache[key]
        d=m['datasets'][key];x=a.data_root/d['images'];y=a.data_root/d['masks'];pairs=paired_files(x,y)
        if d.get('count') is not None and len(pairs)!=d['count']:raise ValueError(f'{key}: count {len(pairs)} != {d["count"]}')
        cache[key]=(x,y,pairs);return cache[key]
    def hashes_of(key):
        if key not in hashes: hashes[key]={digest(x) for x,_ in get(key)[2]}
        return hashes[key]
    for j in jobs:
        try:
            ck=a.checkpoint_root/j['checkpoint']; variant=j['variant'];train=j['train'];targets=j['targets'];
            if variant!='full' and not a.allow_candidate_ablation: raise ValueError('Candidate ablation requires explicit opt-in and original provenance is unverified')
            for t in targets:get(t['dataset'])
            # In checkpoint-only mode require training files as well, so exact file overlap can be audited.
            tr=set()
            for k in train:
                h=hashes_of(k)
                if tr&h:raise ValueError(f'Duplicate image bytes across training subsets: {k}')
                tr|=h
            for t in targets:
                if tr & hashes_of(t['dataset']):raise ValueError(f'Train/test image-byte overlap: {t["dataset"]}')
            if a.mode!='train' and not ck.is_file():raise FileNotFoundError(ck)
            if a.mode=='train' and (not a.backbone_weights or not a.backbone_weights.is_file()):raise FileNotFoundError('Provide verified local --backbone-weights')
            rows.append({'job':j['id'],'status':'READY','targets':len(targets)})
        except (ValueError,KeyError,OSError) as e:
            issues.append(j['id']);rows.append({'job':j['id'],'status':'BLOCKED','reason':str(e)})
    print(json.dumps(rows,indent=2),flush=True)
    if a.mode=='check':return int(bool(issues))
    if issues:raise SystemExit('Resolve every blocked selected job before running. No results fabricated.')
    a.output.mkdir(parents=True,exist_ok=True); (a.output/'manifest_used.json').write_text(json.dumps(m,indent=2)+'\n')
    results=[]
    for j in jobs:
        out=a.output/j['id'];out.mkdir(exist_ok=True); variant=j['variant']; extra=['--variant',variant,'--attention-mode',j.get('attention_mode','historical')]+(['--allow-candidate-ablation'] if variant!='full' else []); ck=a.checkpoint_root/j['checkpoint']
        if a.mode=='train':
            stage=out/'train_data';(stage/'images').mkdir(parents=True,exist_ok=False);(stage/'masks').mkdir()
            for i,k in enumerate(j['train']):
                for x,y in get(k)[2]:
                    prefix=f'{i:02d}_{x.stem}';(stage/'images'/(prefix+x.suffix)).symlink_to(x.resolve());(stage/'masks'/(prefix+y.suffix)).symlink_to(y.resolve())
            cmd=[sys.executable,str(ROOT/'train.py'),'--config',str(a.train_config),'--train-images',str(stage/'images'),'--train-masks',str(stage/'masks'),'--output',str(out/'training'),'--device',a.device,'--threads',str(a.threads),'--backbone-weights',str(a.backbone_weights),*extra]
            subprocess.run(cmd,check=True,cwd=Path.cwd());ck=out/'training'/'best.pth'
        for t in j['targets']:
            x,y,_=get(t['dataset']);dest=out/t['dataset'];summary=dest/'summary.json'
            cmd=[sys.executable,str(ROOT/'test.py'),'--images',str(x),'--masks',str(y),'--checkpoint',str(ck),'--output',str(dest),'--device',a.device,'--threads',str(a.threads),'--legacy-mask','--save-probabilities',*extra]
            subprocess.run(cmd,check=True,cwd=Path.cwd());s=json.loads(summary.read_text())
            for ref in t['rows']:
                row={'table':ref['table'],'dataset':t['dataset'],'variant':variant,'job':j['id'],'checkpoint_sha256':digest(ck),'provenance':'candidate_retraining' if a.mode=='train' else 'checkpoint_evaluation','n_images':s['n_images']}
                for k,v in ref['reference'].items():row[k]=s[k];row['paper_'+k]=v;row['delta_'+k]=s[k]-v
                results.append(row)
            fields=list(dict.fromkeys(k for r in results for k in r))
            with (a.output/'measured_vs_published.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
    return 0
if __name__=='__main__':raise SystemExit(main())
