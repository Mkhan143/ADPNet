"""Strict image/mask matching and explicit preprocessing."""
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
def index_dir(path):
    p = Path(path)
    if not p.is_dir(): raise FileNotFoundError(p)
    result = {}
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in EXTS:
            if f.stem in result: raise ValueError(f"Duplicate stem: {f.stem} in {p}")
            result[f.stem] = f
    return result

def paired_files(images, masks):
    a, b = index_dir(images), index_dir(masks)
    if not a or set(a) != set(b):
        raise ValueError(f"Empty or mismatched image/mask folders; missing masks={sorted(a.keys()-b.keys())[:10]}, missing images={sorted(b.keys()-a.keys())[:10]}")
    return [(a[k], b[k]) for k in sorted(a)]

def read_image(path, size=256, color="bgr"):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f"Unreadable image: {path}")
    image = cv2.resize(image, (size,size), interpolation=cv2.INTER_LINEAR)
    if color == "rgb": image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def image_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).float()/255

def augment_pair(image, mask, legacy_mask=False):
    # Native OpenCV implementation of supplied augmentation family, not bitwise Albumentations replay.
    for axis in (0,1):
        if random.random()<0.5:
            image, mask = np.flip(image, axis).copy(), np.flip(mask, axis).copy()
    h,w=mask.shape
    if random.random()<0.5:
        m=cv2.getRotationMatrix2D((w/2,h/2), random.uniform(-45,45), random.uniform(.9,1.1))
        m[:,2] += [random.uniform(-.1,.1)*w, random.uniform(-.1,.1)*h]
        image=cv2.warpAffine(image,m,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        mask=cv2.warpAffine(mask,m,(w,h),flags=cv2.INTER_LINEAR if legacy_mask else cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
    if random.random()<.5:
        if random.random()<.5:
            for _ in range(8):
                x=random.randrange(w); y=random.randrange(h)
                image[y:min(y+20,h),x:min(x+20,w)]=0
        else:
            image=np.clip(image.astype(np.float32)+np.random.normal(0,random.uniform(10,50)**.5,image.shape),0,255).astype(np.uint8)
    return image,mask

class PolypDataset(Dataset):
    def __init__(self, images, masks, size=256, color="bgr", augment=False, legacy_mask=False):
        if size < 32 or size%16: raise ValueError("size must be >=32 and divisible by 16")
        self.pairs=paired_files(images,masks); self.size=size; self.color=color
        self.augment=augment; self.legacy_mask=legacy_mask
    def __len__(self): return len(self.pairs)
    def __getitem__(self,i):
        x,y=self.pairs[i]; image=read_image(x,self.size,self.color)
        mask=cv2.imread(str(y),cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError(f"Unreadable mask: {y}")
        mask=cv2.resize(mask,(self.size,self.size),interpolation=cv2.INTER_LINEAR if self.legacy_mask else cv2.INTER_NEAREST)
        if self.augment: image,mask=augment_pair(image,mask,self.legacy_mask)
        # Support 0/1 as well as 0/255 label images.
        if mask.max() <= 1: mask=mask.astype(np.float32)
        else: mask=mask.astype(np.float32)/255
        if not self.legacy_mask: mask=(mask>0.5).astype(np.float32)
        return image_tensor(image),torch.from_numpy(np.ascontiguousarray(mask[None])),x.stem
