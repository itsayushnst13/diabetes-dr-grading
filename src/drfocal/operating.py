"""M7: seed ensembles, referable-DR operating points and calibration."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

def ensemble(probs_by_seed):
    return np.mean([np.asarray(p) for p in probs_by_seed.values()], 0)

def ece(p, y, bins=10):
    p,y=np.asarray(p,float),np.asarray(y,float); edges=np.linspace(0,1,bins+1)
    idx=np.clip(np.digitize(p,edges[1:-1]),0,bins-1); out=0.0
    for b in range(bins):
        m=idx==b
        if m.any(): out+=m.mean()*abs(p[m].mean()-y[m].mean())
    return float(out)

def mean_ece(probs,yt):
    return float(np.mean([ece(probs[:,j],(yt>=j).astype(int)) for j in range(1,5)]))

def sens_spec(y_bin,score,thr):
    pos=score>=thr
    return float((pos&(y_bin==1)).sum()/max((y_bin==1).sum(),1)),float((~pos&(y_bin==0)).sum()/max((y_bin==0).sum(),1))

def thr_for_sens(y_bin,score,target):
    for t in np.unique(score)[::-1]:
        if sens_spec(y_bin,score,t)[0]>=target: return float(t)
    return float(score.min())

def referable_operating_point(yt,probs_by_seed,targets=(.90,.95),n_splits=50,seed=0):
    yb=(np.asarray(yt)>=2).astype(int); sss=StratifiedShuffleSplit(n_splits=n_splits,test_size=.5,random_state=seed); out={}
    for tg in targets:
        res={}
        for s,P in probs_by_seed.items():
            sc=np.asarray(P)[:,2]; se=[]; sp=[]
            for a,b in sss.split(sc,yb):
                for tr,te in ((a,b),(b,a)):
                    x,y=sens_spec(yb[te],sc[te],thr_for_sens(yb[tr],sc[tr],tg)); se.append(x); sp.append(y)
            res[s]=(float(np.mean(se)),float(np.mean(sp)))
        out[tg]=res
    return out

def referable_auc(yt,probs):
    return float(roc_auc_score((np.asarray(yt)>=2).astype(int),np.asarray(probs)[:,2]))
