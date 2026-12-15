"""Download torchvision ResNet-101 ImageNet V1 weights, not trained ADPNet."""
import argparse
from pathlib import Path
from torchvision.models import ResNet101_Weights
from torch.hub import load_state_dict_from_url
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output-dir',default='checkpoints'); a=p.parse_args()
    url=ResNet101_Weights.IMAGENET1K_V1.url
    load_state_dict_from_url(url,model_dir=a.output_dir,map_location='cpu',check_hash=True)
    print(Path(a.output_dir)/url.rsplit('/',1)[-1])
