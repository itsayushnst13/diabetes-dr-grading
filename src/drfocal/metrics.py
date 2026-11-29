"""QWK, accuracy, per-class recall with Wilson intervals, ordinal AUCs, binary and referable-DR sensitivity."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

def thermo(g):
    return (np.arange(5)[None, :] <= np.asarray(g)[:, None]).astype(int)

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(float(c-h), 4), round(float(c+h), 4)]

def safe_auc(t, s):
    try: return float(roc_auc_score(t, s))
    except Exception: return None

def evaluate(yt, yp, probs):
    cm = confusion_matrix(yt, yp, labels=list(range(5))); n_i = cm.sum(1)
    rec = [float(cm[i,i] / max(n_i[i],1)) for i in range(5)]
    rec_ci = [wilson(int(cm[i,i]), int(n_i[i])) for i in range(5)]
    qwk = cohen_kappa_score(yt, yp, weights="quadratic")
    rng = np.random.default_rng(0); qs = []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt)); qs.append(cohen_kappa_score(yt[i], yp[i], weights="quadratic"))
    bt, bp = yt >= 1, yp >= 1
    auc = {f"ge{j}": safe_auc(yt >= j, probs[:,j]) for j in range(1,5)}
    return dict(qwk=float(qwk), qwk_ci=[float(np.percentile(qs,2.5)),float(np.percentile(qs,97.5))],
        acc=float((yt==yp).mean()), adj_acc=float((np.abs(yt-yp)<=1).mean()), bit_acc=float((thermo(yt)==thermo(yp)).mean()),
        recall=rec, recall_ci=rec_ci, n_per_class=n_i.tolist(), cm=cm.tolist(), auc=auc,
        bin_sens=float((bp&bt).sum()/max(bt.sum(),1)), bin_spec=float((~bp&~bt).sum()/max((~bt).sum(),1)),
        ref_sens=float(((yp>=2)&(yt>=2)).sum()/max((yt>=2).sum(),1)), ref_spec=float(((yp<2)&(yt<2)).sum()/max((yt<2).sum(),1)))
