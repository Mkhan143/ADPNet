"""ADPNet from the supplied M_M0del.py; historical parameter keys preserved."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet101, ResNet101_Weights

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv = nn.Sequential(nn.Conv2d(in_c,out_c,3,padding=1),nn.BatchNorm2d(out_c),nn.ReLU(),nn.Conv2d(out_c,out_c,3,padding=1),nn.BatchNorm2d(out_c))
        self.shortcut = nn.Sequential(nn.Conv2d(in_c,out_c,1),nn.BatchNorm2d(out_c))
    def forward(self,x):
        return self.relu(self.conv(x)+self.shortcut(x))

class GatedAttentionBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.attention=nn.Sequential(nn.Conv2d(c,c//2,1),nn.ReLU(),nn.Conv2d(c//2,1,1),nn.Sigmoid())
    def forward(self,x):
        return x*self.attention(x)

class DecoderBlock(nn.Module):
    def __init__(self,in_c,out_c):
        super().__init__()
        self.up=nn.Sequential(nn.Conv2d(in_c[0],in_c[0]*4,3,padding=1),nn.PixelShuffle(2),nn.ReLU())
        self.attention=GatedAttentionBlock(sum(in_c))
        self.r1=ResidualBlock(sum(in_c),out_c)
        self.r2=ResidualBlock(out_c,out_c)
    def forward(self,x,skip):
        return self.r2(self.r1(self.attention(torch.cat([self.up(x),skip],dim=1))))

class ASPP(nn.Module):
    def __init__(self,i,o):
        super().__init__()
        self.aspp1=nn.Conv2d(i,o,1)
        self.aspp2=nn.Conv2d(i,o,3,padding=1,dilation=1)
        self.aspp3=nn.Conv2d(i,o,3,padding=3,dilation=3)
        self.aspp4=nn.Conv2d(i,o,3,padding=6,dilation=6)
        self.global_avg_pool=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(i,o,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
        self.conv1=nn.Conv2d(o*5,o,1,bias=False)
        self.bn1=nn.BatchNorm2d(o)
        self.relu=nn.ReLU()
    def forward(self,x):
        pooled=F.interpolate(self.global_avg_pool(x),size=x.shape[-2:],mode='bilinear',align_corners=True)
        return self.relu(self.bn1(self.conv1(torch.cat([self.aspp1(x),self.aspp2(x),self.aspp3(x),self.aspp4(x),pooled],dim=1))))

class conv(nn.Module):
    # Only the 1x1 case is used by the active historical network.
    def __init__(self,i,o):
        super().__init__()
        self.conv=nn.Conv2d(i,o,1,bias=False)
        nn.init.kaiming_normal_(self.conv.weight)
        self.bn=nn.BatchNorm2d(o)
    def forward(self,x):
        return self.bn(self.conv(x))

class Self_Attn(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.query_conv=conv(c,c//8)
        self.key_conv=conv(c,c//8)
        self.value_conv=conv(c,c)
        self.gamma=nn.Parameter(torch.zeros(1))
        self.softmax=nn.Softmax(dim=-1)
    def forward(self,x):
        q=self.query_conv(x).flatten(2).transpose(1,2)
        k=self.key_conv(x).flatten(2)
        v=self.value_conv(x).flatten(2)
        a=self.softmax(torch.bmm(q,k))
        return self.gamma*torch.bmm(v,a.transpose(1,2)).reshape_as(x)+x

class ASAPM(nn.Module):
    def __init__(self,i,o):
        super().__init__()
        self.aspp=ASPP(i,o)
        self.dilated=nn.Sequential(nn.Conv2d(i,o,3,padding=2,dilation=2),nn.BatchNorm2d(o),nn.ReLU(inplace=True),nn.Conv2d(o,o,3,padding=4,dilation=4),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
        self.conv=nn.Conv2d(o*2,o,1)
        self.self_attn=Self_Attn(o)
    def forward(self,x):
        return self.self_attn(self.conv(torch.cat([self.aspp(x),self.dilated(x)],dim=1)))

class DCTM(nn.Module):
    def __init__(self,i,o,attention_mode='historical'):
        super().__init__()
        self.attention_mode=attention_mode
        self.conv1=nn.Sequential(nn.Conv2d(i,o,1),nn.BatchNorm2d(o),nn.ReLU())
        self.dilated_conv=nn.Conv2d(o,o,3,padding=2,dilation=2)
        self.tblock=nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=o,nhead=8),num_layers=2)
        self.conv2=nn.Sequential(nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU())
    def forward(self,x):
        x=self.dilated_conv(self.conv1(x)); b,c,h,w=x.shape
        if self.attention_mode=='historical':
            # Original sequence-first Transformer receives B,C,HW: attention across batch.
            if h*w!=c: raise ValueError('Historical DCTM requires 256x256 input')
            x=self.tblock(x.reshape(b,c,h*w)).reshape(b,c,h,w)
        else:
            # Spatial tokens, with independent samples. New experimental variant.
            x=self.tblock(x.flatten(2).permute(2,0,1)).permute(1,2,0).reshape(b,c,h,w)
        return self.conv2(x)

class ADPNet(nn.Module):
    def __init__(self,pretrained=False,backbone_weights=None,variant='full',attention_mode='historical'):
        super().__init__()
        if variant not in ('full','without_asapm','without_dctm','baseline'): raise ValueError(variant)
        if attention_mode not in ('historical','spatial'): raise ValueError(attention_mode)
        self.variant=variant; self.attention_mode=attention_mode
        backbone=resnet101(weights=ResNet101_Weights.IMAGENET1K_V1 if pretrained and not backbone_weights else None)
        if backbone_weights:
            backbone.load_state_dict(torch.load(backbone_weights,map_location='cpu',weights_only=True),strict=True)
        self.layer0=nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu)
        self.layer1=nn.Sequential(backbone.maxpool,backbone.layer1)
        self.layer2=backbone.layer2
        self.layer3=backbone.layer3
        self.b1=DCTM(1024,256,attention_mode) if variant not in ('without_dctm','baseline') else nn.Sequential(nn.Conv2d(1024,256,1),nn.BatchNorm2d(256),nn.ReLU())
        self.b2=ASAPM(1024,256) if variant not in ('without_asapm','baseline') else nn.Sequential(nn.Conv2d(1024,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU())
        self.d1=DecoderBlock([512,512],256)
        self.d2=DecoderBlock([256,256],128)
        self.d3=DecoderBlock([128,64],64)
        self.d4=DecoderBlock([64,3],32)
        self.output=nn.Conv2d(32,1,1)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or any(n%16 for n in x.shape[-2:]): raise ValueError('Expected B,3,H,W with H,W divisible by 16')
        if self.attention_mode=='historical' and x.shape[-2:]!=(256,256): raise ValueError('Historical mode requires 256x256')
        e1=self.layer0(x); e2=self.layer1(e1); e3=self.layer2(e2); e4=self.layer3(e3)
        z=torch.cat([self.b1(e4),self.b2(e4)],dim=1)
        return self.output(self.d4(self.d3(self.d2(self.d1(z,e3),e2),e1),x))
