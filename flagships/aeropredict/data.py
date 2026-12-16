"""C-MAPSS format reader and leakage-aware feature construction."""
import numpy as np
from pathlib import Path

def trajectories(matrix):
    x=np.asarray(matrix,dtype=float)
    if x.ndim!=2 or x.shape[1]!=26 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError("Expected finite 26-column C-MAPSS rows")
    if np.any(x[:,:2]<=0) or not np.equal(x[:,:2],np.floor(x[:,:2])).all():
        raise ValueError("Invalid engine or cycle identifier")
    result={}
    for ident in np.unique(x[:,0]).astype(int):
        rows=x[x[:,0]==ident]
        if not np.array_equal(rows[:,1],np.arange(1,len(rows)+1)): raise ValueError("Noncontiguous or unordered cycles")
        result[ident]=rows[:,2:].copy()
    return result

def features(history,window=20):
    history=np.asarray(history,dtype=float)
    if history.ndim!=2 or history.shape[1]!=24 or not len(history) or not np.isfinite(history).all() or type(window)!=int or window<1:
        raise ValueError("Invalid history")
    trailing=history[-window:]
    return np.r_[trailing[-1],trailing.mean(axis=0), (trailing[-1]-trailing[0])/max(1,len(trailing)-1),len(history)]

def split(ids,seed=42):
    ids=np.array(sorted(ids))
    if len(ids)<5 or len(set(ids))!=len(ids):raise ValueError("Need five unique engines")
    ids=np.random.default_rng(seed).permutation(ids)
    n=max(1,len(ids)//5)
    return sorted(ids[n:].tolist()),sorted(ids[:n].tolist())

def training_rows(engines,ids):
    xs=[];ys=[]
    for ident in ids:
        h=engines[ident]
        for j in range(1,len(h)+1):
            xs.append(features(h[:j]));ys.append(len(h)-j)
    return np.array(xs),np.array(ys,dtype=float)

def validation_rows(engines,ids,seed=43):
    # One predeclared, randomly truncated trajectory per validation engine.
    rng=np.random.default_rng(seed)
    xs=[];ys=[]
    for ident in ids:
        h=engines[ident]; end=max(1,int(len(h)*rng.uniform(.5,.9)))
        xs.append(features(h[:end]));ys.append(len(h)-end)
    return np.array(xs),np.array(ys,dtype=float)

def load_fd001(folder):
    folder=Path(folder)
    train=trajectories(np.loadtxt(folder/"train_FD001.txt",ndmin=2))
    test=trajectories(np.loadtxt(folder/"test_FD001.txt",ndmin=2))
    labels=np.loadtxt(folder/"RUL_FD001.txt",ndmin=1)
    if sorted(test)!=list(range(1,len(test)+1)) or labels.shape!=(len(test),) or not np.isfinite(labels).all() or np.any(labels<0):
        raise ValueError("Test-end labels do not match engine identifiers")
    return train,test,labels

def toy(seed=7):
    """Invented sensor trajectories, not NASA data or realistic physics."""
    rng=np.random.default_rng(seed)
    def full():
        n=int(rng.integers(45,100));remaining=np.arange(n-1,-1,-1)
        signal=(remaining/100)[:,None]*np.linspace(.2,2,24)[None,:]
        return signal+rng.normal(0,.06,(n,24))
    train={i:full() for i in range(1,41)}
    test={};labels=[]
    for i in range(1,13):
        h=full();end=int(len(h)*rng.uniform(.4,.85))
        test[i]=h[:end];labels.append(len(h)-end)
    return train,test,np.array(labels,dtype=float)
