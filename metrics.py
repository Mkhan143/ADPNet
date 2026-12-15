"""Per-image binary metrics, averaged over images (historical smoothing convention)."""
import torch

NAMES = ("dice", "iou", "recall", "precision", "accuracy")
@torch.no_grad()
def per_image_metrics(logits, masks, threshold=.5, historical_logit_threshold=False):
    pred=(logits if historical_logit_threshold else logits.sigmoid())>threshold
    true=masks>.5
    pred=pred.flatten(1); true=true.flatten(1)
    tp=(pred & true).sum(1).double(); fp=(pred & ~true).sum(1).double(); fn=(~pred & true).sum(1).double(); tn=(~pred & ~true).sum(1).double()
    e=1e-15
    return torch.stack(((2*tp+e)/(2*tp+fp+fn+e),(tp+e)/(tp+fp+fn+e),(tp+e)/(tp+fn+e),(tp+e)/(tp+fp+e),(tp+tn)/(tp+tn+fp+fn)),1)
