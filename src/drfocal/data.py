"""APTOS 2019 loading (Hugging Face mirror), stratified split, and synthetic stand-in for smoke tests."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import train_test_split
from .config import SPLIT_SEED, N_VAL

@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    tr_idx: np.ndarray
    va_idx: np.ndarray
    @property
    def yv(self): return self.y[self.va_idx]

def _canon(name):
    n=name.lower()
    for key,g in (("prolif",4),("severe",3),("moderate",2),("mild",1)):
        if key in n: return g
    return 0

def load_aptos():
    from datasets import load_dataset
    ds=load_dataset("bumbledeep/aptos",split="train"); feat=ds.features
    img_col=next(k for k,v in feat.items() if type(v).__name__=="Image")
    cl=[k for k,v in feat.items() if type(v).__name__=="ClassLabel"]
    if cl:
        lab_col=cl[0]; lut=np.array([_canon(n) for n in feat[lab_col].names])
    else:
        lab_col=next(k for k in feat if k!=img_col); lut=np.arange(5)
    y=lut[np.array(ds[lab_col])]
    def to224(im):
        im=im.convert("RGB")
        if im.size!=(224,224): im=im.resize((224,224))
        return np.asarray(im,dtype=np.uint8)
    X=np.stack([to224(im) for im in ds[img_col]])
    return X,y

def make_synthetic(n=240):
    rng=np.random.default_rng(0); y=rng.choice(5,n,p=[.49,.10,.27,.06,.08])
    y[:10]=[0,1,2,3,4,3,4,3,4,2]
    X=rng.integers(0,255,(n,224,224,3),dtype=np.uint8)
    return X,y

def split(X,y,n_val=N_VAL,seed=SPLIT_SEED):
    idx=np.arange(len(y)); tr,va=train_test_split(idx,test_size=n_val,stratify=y,random_state=seed)
    return Data(X,y,tr,va)

def get_data(synthetic=False):
    if synthetic:
        X,y=make_synthetic(); return split(X,y,n_val=80)
    X,y=load_aptos(); return split(X,y)
