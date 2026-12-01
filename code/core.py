import numpy as np, pandas as pd, lightgbm as lgb
from prep import *
P=dict(n_estimators=300,learning_rate=0.1,num_leaves=31,min_child_samples=20,verbose=-1)
def fit_pred(tr,te,feats,seed=0,w=None,target='y'):
    m=lgb.LGBMRegressor(**P,random_state=seed)
    m.fit(tr[feats],tr[target],sample_weight=w)
    return m.predict(te[feats])
def fp2(tr,te,feats,**k): return np.mean([fit_pred(tr,te,feats,seed=s,**k) for s in (0,1)],axis=0)
def r2(y,p): return 1-np.sum((y-p)**2)/np.sum((y-np.mean(y))**2)
def mape(y,p): return np.mean(np.abs(p-y)/y)*100
def split_idx(d): 
    n=len(d); cut=int(np.floor(n*0.8)); return cut, d.date.iloc[cut]
