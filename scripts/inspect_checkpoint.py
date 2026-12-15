"""Inspect a trusted local checkpoint; no pickled model execution."""
import argparse, sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models import ADPNet
from utils import load_checkpoint

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('--variant',default='full',choices=['full','baseline','without_asapm','without_dctm']);a=p.parse_args()
    try:
        m=load_checkpoint(ADPNet(variant=a.variant),a.checkpoint)
    except Exception as e:
        print(json.dumps({'compatible':False,'variant':a.variant,'error':str(e)},indent=2));return 1
    h=hashlib.sha256()
    with a.checkpoint.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    print(json.dumps({'compatible':True,'variant':a.variant,'parameters':sum(p.numel() for p in m.parameters()),'sha256':h.hexdigest(),'warning':'Strict shape/key compatibility does not establish historical training provenance.'},indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
