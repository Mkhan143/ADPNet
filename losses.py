"""Preserve the supplied HybridLoss; separate paper-equation reconstruction."""
import torch
from torch import nn
from torch.nn import functional as F

class HistoricalLoss(nn.Module):
    def __init__(self,alpha=.5,gamma=2,smooth=1e-8):
        super().__init__(); self.alpha=alpha; self.gamma=gamma; self.smooth=smooth
    def forward(self,pred,mask):
        p=pred.sigmoid(); tp=(p*mask).sum((2,3)); fp=(p*(1-mask)).sum((2,3)); fn=((1-p)*mask).sum((2,3))
        tv=(1-(tp+self.smooth)/(tp+self.alpha*fp+(1-self.alpha)*fn+self.smooth)).pow(self.gamma)
        bce=F.binary_cross_entropy(p,mask,reduction='none').mean((2,3))
        jac=1-(tp+self.smooth)/((p+mask).sum((2,3))-tp+self.smooth)
        return ((tv+bce+jac)/3).mean()

class PaperEquationLoss(nn.Module):
    """Weighted focal and weighted IoU, Eqs. 6–10; epsilon stabilizes empty masks."""
    def __init__(self,alpha=.5,lam=.4,gamma=2,eps=1e-8):
        super().__init__(); self.alpha=alpha; self.lam=lam; self.gamma=gamma; self.eps=eps
    def forward(self,z,y):
        z=z.float(); y=y.float(); p=z.sigmoid()
        w=1+self.lam*(F.avg_pool2d(y,31,1,15)-y).abs()
        q=torch.where(y==1,p,1-p)
        focal=self.alpha*(1-q).pow(self.gamma)*F.binary_cross_entropy_with_logits(z,y,reduction='none')
        focal=(w*focal).sum((2,3))/w.sum((2,3)).clamp_min(self.eps)
        inter=(w*p*y).sum((2,3)); union=(w*(p+y-p*y)).sum((2,3))
        wiou=1-(inter+self.eps)/(union+self.eps)
        return ((focal+wiou)/2).mean()

def make_loss(name):
    if name=='historical': return HistoricalLoss()
    if name=='paper_equations': return PaperEquationLoss()
    raise ValueError(name)
