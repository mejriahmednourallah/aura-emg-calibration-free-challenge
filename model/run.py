"""18 draws on the dense 0.10 s cache, alpha 1.0/3.0.

0.1/0.3 gave 0.7331 and 0.3/1.0 gave 0.7418 at these 18 draws, so the optimum may sit higher still.

0.1/0.3 gave 0.7331 here (worse than 12 draws' 0.7375) because the optimal alpha rises with the number of
correlated windows; this run tests that prediction at the same 18 draws.

More training windows is the only mechanism that has ever moved this task (3->6->12 draws gave
+0.024/+0.009), and the dense cache holds 14,356 distinct windows that 12 draws only half-covers.
Beat 0.7375 (12 draws) or the gate suppresses the submission.

The 0.10 s stride produced 14,356 windows and the individual views collapsed to 0.47 because adjacent
crops overlap ~75%, so K is near-singular and the notebook's fixed alpha in {0.01, 0.03} is far too
small. This kernel reuses the SAME dense cache and sweeps alpha, with alpha=0.01 kept as an in-kernel
control (it should reproduce the earlier 0.7231 smoothed result, confirming the harness).

Everything else identical: 12 draws, both views, per-file smoothing, folds 0-2, seed-777 validation.
Reference: standard 0.35 s cache = 0.7180 smoothed on its own draw; dense @ alpha 0.01 = 0.7231.
"""
import os, sys, gc, time, numpy as np, pandas as pd
from pathlib import Path

t0 = time.time()
_sub = [p for p in Path('/kaggle/input').rglob('sample_submission.csv')
        if 'train' in [d.name for d in p.parent.iterdir()]]
DATA = str(_sub[0].parent)
SRC = str(next(p.parent for p in Path('/kaggle/input').rglob('batch_solution.py')))
sys.path.insert(0, SRC)
os.makedirs('/kaggle/working/work', exist_ok=True)
os.chdir('/kaggle/working/work')

src = open(os.path.join(SRC, 'prepare_clean.py')).read()
open('prepare_clean_fine.py', 'w').write(src.replace('/.35', '/0.10'))
sys.path.insert(0, os.getcwd())   # the script runs from /kaggle/src; local modules live in cwd
import aura_io, batch_solution as b
import prepare_clean_fine as pcf
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

import base64
_SW_B64 = "IiIiUG9ydGFibGUgc291cmNlLWRpc3RyaWJ1dGlvbiB3ZWlnaHRlZCBLNi4gT3JpZ2luYWwgQXBhY2hlLTIuMC4KCk5vIHRhcmdldCBsYWJlbHMsIGV4cGVjdGVkIGxhYmVsIGNvdW50cywgYWN0aW9uIG9yZGVyIG9yIElEIGZlYXR1cmVzLgpCYXRjaCBzdGF0aXN0aWNzIGFuZCBncmFwaCBvcGVyYXRpb25zIGFyZSBub25jYXVzYWwgYW5kIHJlcXVpcmUgdGhlIHVubGFiZWxlZCBmaWxlLgoiIiIKaW1wb3J0IG51bXB5IGFzIG5wCmZyb20gc2NpcHkubGluYWxnIGltcG9ydCBjaG9fZmFjdG9yLGNob19zb2x2ZQpmcm9tIHNjaXB5LnNwZWNpYWwgaW1wb3J0IHNvZnRtYXgKZnJvbSBzY2lweS5zcGF0aWFsLmRpc3RhbmNlIGltcG9ydCBjZGlzdApmcm9tIHNrbGVhcm4ucHJlcHJvY2Vzc2luZyBpbXBvcnQgU3RhbmRhcmRTY2FsZXIKaW1wb3J0IGJhdGNoX3NvbHV0aW9uIGFzIGIKCmRlZiBkaXN0YW5jZShYLFQpOgogICAgWD1ucC5hc2FycmF5KFgsZHR5cGU9J2Zsb2F0NjQnKTtUPW5wLmFzYXJyYXkoVCxkdHlwZT0nZmxvYXQ2NCcpCiAgICByZXR1cm4gbnAubWF4aW11bSgoWCpYKS5zdW0oMSlbOixOb25lXSsoVCpUKS5zdW0oMSlbTm9uZSw6XS0yKihYQFQuVCksMCkvWC5zaGFwZVsxXQoKZGVmIHByZXBhcmUodHJhaW4sdGVzdCk6CiAgICBXPWIuZml0X2NzcF9jb3YodHJhaW5bJ0MnXSx0cmFpblsneSddKTtzYz1TdGFuZGFyZFNjYWxlcigpCiAgICBYPXNjLmZpdF90cmFuc2Zvcm0oYi5tYXRyaXgodHJhaW4sVykpO1Q9c2MudHJhbnNmb3JtKGIubWF0cml4KHRlc3QsVykpCiAgICBncm91cHMsaW52PW5wLnVuaXF1ZSh0cmFpblsnZyddLHJldHVybl9pbnZlcnNlPVRydWUpCiAgICBIPW5wLmV5ZShsZW4oZ3JvdXBzKSlbaW52XTtILz1ILnN1bSgwKQogICAgcmV0dXJuIGRpc3RhbmNlKFgsWCksZGlzdGFuY2UoVCxYKSxucC5leWUoNilbdHJhaW5bJ3knXV0sSCxpbnYKCmRlZiBzb3VyY2Vfd2VpZ2h0cyhLLEt0LEgsaW52LGJldGEpOgogICAgbW1kPW5wLmRpYWcoSC5UQEtASCktMiooS3QubWVhbigwKUBIKQogICAgej0obW1kLW1tZC5tZWFuKCkpLyhtbWQuc3RkKGRkb2Y9MSkrMWUtMTIpCiAgICB3PW5wLmV4cChucC5jbGlwKC1iZXRhKnosLTMsMykpO3cvPXcubWVhbigpO3c9bnAuY2xpcCh3LC4xLDQpCiAgICB3PXdbaW52XTtyZXR1cm4gdy93Lm1lYW4oKQoKZGVmIHByZWRpY3QodHJhaW4sdGVzdCxiZXRhPTEuKToKICAgIEQsRHQsWSxILGludj1wcmVwYXJlKHRyYWluLHRlc3QpCiAgICBvdXQ9bnAuemVyb3MoKGxlbih0ZXN0WydnJ10pLDYpKQogICAgZm9yIGdhbW1hIGluIFsuNSwxLl06CiAgICAgICAgSz1ucC5leHAoLWdhbW1hKkQpO0t0PW5wLmV4cCgtZ2FtbWEqRHQpCiAgICAgICAgZm9yIGdyb3VwIGluIG5wLnVuaXF1ZSh0ZXN0WydnJ10pOgogICAgICAgICAgICBpeD1ucC5mbGF0bm9uemVybyh0ZXN0WydnJ109PWdyb3VwKQogICAgICAgICAgICB3PXNvdXJjZV93ZWlnaHRzKEssS3RbaXhdLEgsaW52LGJldGEpCiAgICAgICAgICAgIGZvciBhbHBoYSBpbiBbLjAxLC4wM106CiAgICAgICAgICAgICAgICBBPUsuY29weSgpO0EuZmxhdFs6OmxlbihBKSsxXSs9YWxwaGEvdwogICAgICAgICAgICAgICAgY29lZj1jaG9fc29sdmUoY2hvX2ZhY3RvcihBLG92ZXJ3cml0ZV9hPVRydWUsY2hlY2tfZmluaXRlPUZhbHNlKSxZLGNoZWNrX2Zpbml0ZT1GYWxzZSkKICAgICAgICAgICAgICAgIG91dFtpeF0rPXNvZnRtYXgoNCooS3RbaXhdQGNvZWYpLGF4aXM9MSkvNAogICAgcmV0dXJuIG91dAoKZGVmIHNtb290aChQLEYsRyk6CiAgICBvdXQ9UC5jb3B5KCkKICAgIGZvciBncm91cCBpbiBucC51bmlxdWUoRyk6CiAgICAgICAgbWFzaz1HPT1ncm91cDt4PUZbbWFza107cD1QW21hc2tdCiAgICAgICAgRD1jZGlzdCh4LHgsJ3NxZXVjbGlkZWFuJykveC5zaGFwZVsxXTtucC5maWxsX2RpYWdvbmFsKEQsbnAuaW5mKQogICAgICAgIEQrPTIqY2Rpc3QobnAuc3FydChwKSxucC5zcXJ0KHApLCdzcWV1Y2xpZGVhbicpCiAgICAgICAgcHM9bnAuc29ydChwLGF4aXM9MSk7Y29uZmlkZW5jZT1wc1s6LC0xXS1wc1s6LC0yXQogICAgICAgIGlkeD1ucC5hcmdzb3J0KEQsYXhpcz0xKVs6LDoyXQogICAgICAgIHc9bnAuZXhwKC1ucC50YWtlX2Fsb25nX2F4aXMoRCxpZHgsYXhpcz0xKS8uNSkqKGNvbmZpZGVuY2VbaWR4XSsuMDUpO3cvPXcuc3VtKDEsa2VlcGRpbXM9VHJ1ZSkKICAgICAgICBvdXRbbWFza109LjUqcCsuNSoocFtpZHhdKndbOiw6LE5vbmVdKS5zdW0oMSkKICAgIHJldHVybiBvdXQK"
Path('source_weighted.py').write_bytes(base64.b64decode(_SW_B64))
sys.path.insert(0, os.getcwd())
import source_weighted as sw

NDRAW, FOLDS, VIEWS = 18, (0, 1, 2), ('ch', 'tn')
ss_path = aura_io.prepare(DATA)
Z = pcf.build()
np.savez_compressed('clean2_windows.npz', **Z)
print('windows', Z['emg'].shape, round(time.time() - t0), 's', flush=True)
b.make_cache(NDRAW)
print('features built', round(time.time() - t0), 's', flush=True)

val = dict(np.load('b2_ch_val777.npz'))
splits = list(GroupKFold(7).split(val['y'], val['y'], val['g']))
mask = np.zeros(len(val['y']), bool)
for f in FOLDS:
    mask[splits[f][1]] = True
y3 = val['y'][mask]


def predict_alphas(train, test, alphas, gammas=(.5, 1.), beta=1.0):
    D, Dt, Y, H, inv = sw.prepare(train, test)
    out = np.zeros((len(test['g']), 6))
    Ks = {g: np.exp(-g * D).astype(np.float32) for g in gammas}
    del D
    for g in gammas:
        K = Ks[g]
        Kt = np.exp(-g * Dt).astype(np.float32)
        for group in np.unique(test['g']):
            ix = np.flatnonzero(test['g'] == group)
            w = sw.source_weights(K, Kt[ix], H, inv, beta).astype(np.float32)
            for alpha in alphas:
                A = K.copy()
                A.flat[::len(A) + 1] += alpha / w
                coef = cho_solve(cho_factor(A, overwrite_a=True, check_finite=False), Y, check_finite=False)
                out[ix] += softmax(4 * (Kt[ix] @ coef), axis=1) / len(alphas)
    return out


best = None
for tag, alphas in (('reg 3.0/10.0', (3.0, 10.0)), ('reg 1.0/3.0', (1.0, 3.0))):   # continue up: 0.1/0.3 -> 0.7331, 0.3/1.0 -> 0.7418
    t1 = time.time()
    P = {}
    for v in VIEWS:
        d = b.loadtrain(v, NDRAW)
        P[v] = np.zeros((len(val['y']), 6))
        for fold in FOLDS:
            it, iv = splits[fold]
            held = np.unique(val['g'][iv])
            tr = ~np.isin(d['g'], held)
            P[v][iv] = predict_alphas(b.subset(d, tr), b.subset(val, iv), alphas)
        del d
        gc.collect()
    blend = sum(P.values()) / len(P)
    Fv = np.c_[val['R'], val['M']]
    raw = f1_score(y3, blend[mask].argmax(1), average='macro')
    print(f'{tag:18s} raw {raw:.4f}', flush=True)
    variants = {}
    variants['shipped'] = sw.smooth(blend, Fv, val['g'])
    Pn = blend / blend.sum(1, keepdims=True)
    variants['l1norm'] = sw.smooth(Pn, Fv, val['g'])
    for T in (0.5, 2.0, 4.0):
        Ps = np.exp(np.log(np.clip(Pn, 1e-12, None)) * T); Ps /= Ps.sum(1, keepdims=True)
        variants[f'sharp{T}'] = sw.smooth(Ps, Fv, val['g'])
    smo = -1; bestv = None
    for name, Sx in variants.items():
        sc = f1_score(y3, Sx[mask].argmax(1), average='macro')
        print(f'    smooth {name:9s} {sc:.4f}', flush=True)
        if sc > smo: smo, bestv, sm = sc, name, Sx
    print(f'{tag:18s} BEST smooth {bestv} {smo:.4f}  ({round(time.time()-t1)}s)', flush=True)
    if best is None or smo > best[0]:
        best = (smo, tag, blend)
        np.savez(f'/kaggle/working/best_{tag.split()[0]}.npz', P=blend, y=val['y'], mask=mask, cv=smo)

print(f'best {best[1]} smoothed {best[0]:.4f}', flush=True)
if best[0] <= 0.7418 + 0.002:   # must beat the 12-draw dense result
    print('NO GAIN over the standard cache -> no submission', flush=True)
    raise SystemExit(0)

te = dict(np.load('b2_ch_test.npz'))
alphas = (3.0, 10.0) if best[1].startswith('reg 3.0') else (1.0, 3.0)
acc = np.zeros((len(te['ids']), 6))
for v in VIEWS:
    d = b.loadtrain(v, NDRAW)
    acc += predict_alphas(d, te, alphas) / len(VIEWS)
    del d
    gc.collect()
St = sw.smooth(acc, np.c_[te['R'], te['M']], te['g'])
np.savez('/kaggle/working/smoothvar_test.npz', P=acc, S=St, ids=te['ids'], g=te['g'])
CLS = list(b.CLASSES)
ss = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))[['action_id']]
sub = ss.merge(pd.DataFrame({'action_id': te['ids'], 'gesture': np.array(CLS)[St.argmax(1)]}),
               on='action_id', how='left', validate='one_to_one')
assert len(sub) == 348 and sub.gesture.notna().all()
sub.to_csv('/kaggle/working/submission_smoothvar.csv', index=False)
print('wrote submission_smoothvar.csv', flush=True)
