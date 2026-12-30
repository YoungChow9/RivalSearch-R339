import numpy as np
def finalize(stage,E,w):
    keys=stage['keys']
    x=np.array(stage['logits'])
    assert x.shape==E.shape==(len(keys),4) and np.isfinite(x).all() and np.isfinite(E).all()
    Z=np.stack([x,E],2)
    joint=(Z-Z.mean(1,keepdims=True))@w['joint']
    ix=np.argsort(-joint,axis=1,kind='stable')
    out={}
    inner=np.asarray(stage['inner'])
    assert inner.shape==(len(keys),10) and np.isfinite(inner).all()
    for i,(q,p) in enumerate(zip(keys,ix)):
        old=stage['lists'][q]
        t=np.argsort(-inner[i],kind='stable')
        out[q]=[old[p[0]]]+[old[j] for j in t if j!=p[0]]+old[10:]
        assert set(out[q][:10])==set(old[:10]) and out[q][10:]==old[10:]
    return out
