"""Single-image inference with a supplied trained ADPNet checkpoint."""
import argparse
from pathlib import Path
import cv2
import torch
from models import ADPNet
from data import read_image, image_tensor
from utils import device_for, load_checkpoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('image','checkpoint','output'): p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='auto'); p.add_argument('--size',type=int,default=256)
    p.add_argument('--color',choices=['bgr','rgb'],default='bgr'); p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--threads',type=int,default=0)
    p.add_argument('--attention-mode',choices=['historical','spatial'],default='historical')
    a=p.parse_args()
    if not 0<=a.threshold<=1 or a.size<32 or a.size%16: p.error('Invalid threshold or size')
    if a.threads: torch.set_num_threads(a.threads)
    device=device_for(a.device); model=load_checkpoint(ADPNet(attention_mode=a.attention_mode),a.checkpoint).to(device).eval()
    x=image_tensor(read_image(a.image,a.size,a.color))[None].to(device)
    with torch.inference_mode(): mask=(model(x).sigmoid()[0,0]>a.threshold).byte().cpu().numpy()*255
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    if out.suffix.lower()!='.png': p.error('Use PNG for binary masks')
    if not cv2.imwrite(str(out),mask): raise IOError('Mask save failed')
    print(out)
if __name__=='__main__': main()
