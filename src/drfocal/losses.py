"""Loss functions on the 5 ordinal thermometer outputs."""
import torch
import torch.nn.functional as F
from .config import GAMMA

def bce(out, tgt):
    return F.binary_cross_entropy_with_logits(out, tgt, reduction="none").mean()

def focal(out, tgt, gamma=GAMMA):
    b = F.binary_cross_entropy_with_logits(out, tgt, reduction="none")
    p = torch.sigmoid(out); pt = p*tgt + (1-p)*(1-tgt)
    return (((1-pt)**gamma)*b).mean()

def weighted_bce(out, tgt, yb, class_w):
    b = F.binary_cross_entropy_with_logits(out, tgt, reduction="none")
    return (b.mean(1)*class_w[yb]).mean()

def loss_fn(out, tgt, yb, kind, class_w=None, gamma=GAMMA):
    if kind == "bce": return bce(out,tgt)
    if kind == "focal": return focal(out,tgt,gamma)
    if kind == "wbce": return weighted_bce(out,tgt,yb,class_w)
    raise ValueError(f"unknown loss {kind!r}")
