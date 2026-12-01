"""12-draw K6 on Kaggle (30 GB RAM): 3-fold spot check vs the 6-draw reference, then a final
submission only if it clears the margin. This is the one lever with a demonstrated direction
(3 -> 6 draws gave +0.024 CV); it OOM-killed twice locally at 11 GB.

6-draw reference on the same folds (both views): ch .7084/.7368/.6326, tn .6732/.6864/.6482 -> mean .6809.
"""
import os, sys, time, gc, numpy as np, pandas as pd
from pathlib import Path

t0 = time.time()
_sub = [p for p in Path('/kaggle/input').rglob('sample_submission.csv')
        if 'train' in [d.name for d in p.parent.iterdir()]]
DATA = str(_sub[0].parent)
SRC = str(next(p.parent for p in Path('/kaggle/input').rglob('batch_solution.py')))
sys.path.insert(0, SRC)
os.makedirs('/kaggle/working/work', exist_ok=True)
os.chdir('/kaggle/working/work')
import aura_io, prepare_clean, batch_solution as b
# source_weighted.py is a local extraction from the public hum-removal notebook, not part
# of the source dataset, so it ships inline with this kernel.
_SW = r'''"""Portable source-distribution weighted K6. Original Apache-2.0.

No target labels, expected label counts, action order or ID features.
Batch statistics and graph operations are noncausal and require the unlabeled file.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
import batch_solution as b

def distance(X,T):
    X=np.asarray(X,dtype='float64');T=np.asarray(T,dtype='float64')
    return np.maximum((X*X).sum(1)[:,None]+(T*T).sum(1)[None,:]-2*(X@T.T),0)/X.shape[1]

def prepare(train,test):
    W=b.fit_csp_cov(train['C'],train['y']);sc=StandardScaler()
    X=sc.fit_transform(b.matrix(train,W));T=sc.transform(b.matrix(test,W))
    groups,inv=np.unique(train['g'],return_inverse=True)
    H=np.eye(len(groups))[inv];H/=H.sum(0)
    return distance(X,X),distance(T,X),np.eye(6)[train['y']],H,inv

def source_weights(K,Kt,H,inv,beta):
    mmd=np.diag(H.T@K@H)-2*(Kt.mean(0)@H)
    z=(mmd-mmd.mean())/(mmd.std(ddof=1)+1e-12)
    w=np.exp(np.clip(-beta*z,-3,3));w/=w.mean();w=np.clip(w,.1,4)
    w=w[inv];return w/w.mean()

def predict(train,test,beta=1.):
    D,Dt,Y,H,inv=prepare(train,test)
    out=np.zeros((len(test['g']),6))
    for gamma in [.5,1.]:
        K=np.exp(-gamma*D);Kt=np.exp(-gamma*Dt)
        for group in np.unique(test['g']):
            ix=np.flatnonzero(test['g']==group)
            w=source_weights(K,Kt[ix],H,inv,beta)
            for alpha in [.01,.03]:
                A=K.copy();A.flat[::len(A)+1]+=alpha/w
                coef=cho_solve(cho_factor(A,overwrite_a=True,check_finite=False),Y,check_finite=False)
                out[ix]+=softmax(4*(Kt[ix]@coef),axis=1)/4
    return out

def smooth(P,F,G):
    out=P.copy()
    for group in np.unique(G):
        mask=G==group;x=F[mask];p=P[mask]
        D=cdist(x,x,'sqeuclidean')/x.shape[1];np.fill_diagonal(D,np.inf)
        D+=2*cdist(np.sqrt(p),np.sqrt(p),'sqeuclidean')
        ps=np.sort(p,axis=1);confidence=ps[:,-1]-ps[:,-2]
        idx=np.argsort(D,axis=1)[:,:2]
        w=np.exp(-np.take_along_axis(D,idx,axis=1)/.5)*(confidence[idx]+.05);w/=w.sum(1,keepdims=True)
        out[mask]=.5*p+.5*(p[idx]*w[:,:,None]).sum(1)
    return out
'''
Path('source_weighted.py').write_text(_SW)
sys.path.insert(0, os.getcwd())
import source_weighted as sw
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

NDRAW, FOLDS, VIEWS = 12, (0, 1, 2), ('ch', 'tn')
REF6 = {('ch', 0): .7084, ('ch', 1): .7368, ('ch', 2): .6326,
        ('tn', 0): .6732, ('tn', 1): .6864, ('tn', 2): .6482}

ss = aura_io.prepare(DATA)
np.savez_compressed('clean2_windows.npz', **prepare_clean.build())
b.make_cache(NDRAW)
print('features built', round(time.time() - t0), 's', flush=True)

val = dict(np.load('b2_ch_val777.npz'))
splits = list(GroupKFold(7).split(val['y'], val['y'], val['g']))
P, got = {}, {}
for v in VIEWS:
    d = b.loadtrain(v, NDRAW)
    P[v] = np.zeros((len(val['y']), 6)); got[v] = []
    for fold in FOLDS:
        it, iv = splits[fold]
        held = np.unique(val['g'][iv])
        tr = ~np.isin(d['g'], held)
        P[v][iv] = sw.predict(b.subset(d, tr), b.subset(val, iv))
        s = f1_score(val['y'][iv], P[v][iv].argmax(1), average='macro')
        got[v].append(s)
        print(f'fold {fold} {v}: {s:.4f} (6-draw ref {REF6[(v, fold)]:.4f}) {round(time.time()-t0)}s', flush=True)
    del d; gc.collect()

new = np.mean([np.mean(got[v]) for v in VIEWS])
ref = np.mean([REF6[(v, f)] for v in VIEWS for f in FOLDS])
print(f'3-fold mean: 12 draws {new:.4f} vs 6 draws {ref:.4f} (delta {new-ref:+.4f})', flush=True)
np.savez('/kaggle/working/k6_12_cv.npz', new=new, ref=ref)

mask = np.zeros(len(val['y']), bool)
for f in FOLDS:
    mask[splits[f][1]] = True
blend = sum(P[v] for v in VIEWS) / len(VIEWS)
print(f'smoothed 3-fold: {f1_score(val["y"][mask], sw.smooth(blend, np.c_[val["R"], val["M"]], val["g"])[mask].argmax(1), average="macro"):.4f}', flush=True)
del P; gc.collect()

if new <= ref + 0.002:
    print('NO IMPROVEMENT -> no submission written', flush=True)
    raise SystemExit(0)

te = dict(np.load('b2_ch_test.npz'))
acc = np.zeros((len(te['ids']), 6))
for v in VIEWS:
    d = b.loadtrain(v, NDRAW)
    acc += sw.predict(d, te) / len(VIEWS)
    del d; gc.collect()
Ste = sw.smooth(acc, np.c_[te['R'], te['M']], te['g'])
np.savez('/kaggle/working/k6_12_test.npz', P=acc, S=Ste, ids=te['ids'], g=te['g'])
sub = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))[['action_id']].merge(
    pd.DataFrame({'action_id': te['ids'], 'gesture': np.array(b.CLASSES)[Ste.argmax(1)]}),
    on='action_id', how='left', validate='one_to_one')
assert len(sub) == len(ss) and sub.gesture.notna().all()
sub.to_csv('/kaggle/working/submission_k6_12.csv', index=False)
print('wrote submission_k6_12.csv', len(sub), flush=True)
print(pd.crosstab(te['g'], sub.gesture)[b.CLASSES].to_string())
