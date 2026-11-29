"""DenseNet121 with a 5-output ordinal head, input normalisation, and flips + zoom augmentation."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
from .preprocessing import PP
_STATS = {}

def get_device(): return "cuda" if torch.cuda.is_available() else "cpu"

def _mean_std(dev):
    if dev not in _STATS:
        _STATS[dev] = (torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1), torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1))
    return _STATS[dev]

def prep(xb,dev):
    mean,std = _mean_std(dev)
    return (xb.permute(0,3,1,2).float()/255.0-mean)/std

def amp(dev): return torch.autocast(device_type=dev,dtype=torch.float16,enabled=(dev=="cuda"))

def augment(x,dev):
    B=x.size(0); s=1+(torch.rand(B,device=dev)*2-1)*.15
    fh=1-2*(torch.rand(B,device=dev)<.5).float(); fv=1-2*(torch.rand(B,device=dev)<.5).float()
    th=torch.zeros(B,2,3,device=dev); th[:,0,0]=s*fh; th[:,1,1]=s*fv
    grid=F.affine_grid(th,list(x.shape),align_corners=False)
    return F.grid_sample(x,grid,mode="bilinear",padding_mode="border",align_corners=False)

def make_model(dev,pretrained=True):
    w=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    m=models.densenet121(weights=w); m.classifier=nn.Sequential(nn.Dropout(.5),nn.Linear(m.classifier.in_features,5))
    return m.to(dev).to(memory_format=torch.channels_last)

@torch.no_grad()
def predict(model,Xg,ids,dev):
    model.eval(); outs=[]
    for i in range(0,len(ids),128):
        xb=prep(Xg[ids[i:i+128]],dev).contiguous(memory_format=torch.channels_last)
        with amp(dev): o=model(xb)
        outs.append(o.float().cpu())
    probs=torch.sigmoid(torch.cat(outs)); bits=(probs>.5).int()
    return (bits.sum(1)-1).clamp(0,4).numpy(),probs.numpy()

class PPCache:
    def __init__(self,X,dev): self.X,self.dev,self._c=X,dev,{}
    def get(self,pp):
        if pp not in self._c: self._c[pp]=torch.from_numpy(np.stack([PP[pp](a) for a in self.X])).to(self.dev)
        return self._c[pp]
