import sys; from core import *
from scipy.spatial import cKDTree
IMP="split"  # LightGBM split counts as variable weights
def aoa_share(d, g, feats=F2, seed=0):
    X=d[feats].astype(float).values; y=d.y.values
    Xtr=X[~g]; mu=Xtr.mean(0); sdv=Xtr.std(0)
    m=lgb.LGBMRegressor(**P,random_state=seed).fit(d.loc[~g,feats],y[~g])
    w=m.booster_.feature_importance(IMP); w=w/w.max()
    Z=(X-mu)/sdv*w; Ztr=Z[~g]
    rng=np.random.default_rng(seed)
    a=rng.integers(0,len(Ztr),20000); b=rng.integers(0,len(Ztr),20000)
    dbar=np.mean(np.linalg.norm(Ztr[a]-Ztr[b],axis=1))
    f=rng.integers(0,5,len(Ztr)); ditr=np.zeros(len(Ztr))
    for k in range(5):
        t=cKDTree(Ztr[f!=k]); ditr[f==k]=t.query(Ztr[f==k],k=1)[0]/dbar
    q1,q3=np.percentile(ditr,[25,75]); thr=q3+1.5*(q3-q1)
    di=cKDTree(Ztr).query(Z[g],k=1)[0]/dbar
    return np.mean(di<=thr)*100, di/thr
