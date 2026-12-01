"""Section 4.2, Table 2: failure diagnostics by held-out station area (needs table1.py and table3_fig4.py)."""
import sys, pickle; from core import *
from config import INT, TAB
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
d=load(); cut,sd=split_idx(d); pre=np.arange(len(d))<cut
pr=pd.read_pickle(INT/'taiwan_predictions.pkl').rename(columns={'Leave-one-group-out (station area / county)':'LOSAO','Random five-fold':'Random'})
y=d.y.values; rows=[]
st=list(d.station.cat.categories)
for s in st:
    g=(d.station==s).values; ys=y[g]
    pl=pr['LOSAO'].values[g]; pr_=pr['Random'].values[g]
    e=(pl-ys)/ys
    bench=d.y[~g].mean(); 
    a=pl-ys; maec=np.mean(np.abs(a-a.mean())); mae=np.mean(np.abs(a))
    rho=spearmanr(pl,ys).statistic
    rows.append(dict(station=s,n=g.sum(),mape_rand=mape(ys,pr_),mape_losao=mape(ys,pl),bench=mape(ys,np.full_like(ys,bench)),
        r2=r2(ys,pl),bias=e.mean()*100,maered=(1-maec/mae)*100,rho=rho,
        mean_price=ys.mean(),pct_above99=np.mean(ys>np.percentile(y[~g],99))*100))
T=pd.DataFrame(rows)
from aoa import aoa_share
rng=np.random.default_rng(0)
for i,s_ in enumerate(st):
    g=(d.station==s_).values
    T.loc[i,'aoa'],_=aoa_share(d,g)
    lab=g.astype(int); sel=np.r_[np.where(g)[0], rng.choice(np.where(~g)[0],min((~g).sum(),max(5*g.sum(),20000)),replace=False)]
    Xa=d.iloc[sel][F2]; la=lab[sel]; pa=np.zeros(len(sel))
    for trk,tek in StratifiedKFold(5,shuffle=True,random_state=0).split(Xa,la):
        c=lgb.LGBMClassifier(n_estimators=200,verbose=-1,random_state=0).fit(Xa.iloc[trk],la[trk]); pa[tek]=c.predict_proba(Xa.iloc[tek])[:,1]
    T.loc[i,'adv']=roc_auc_score(la,pa)
    # AOA with commercial density added
    T.loc[i,'aoa_cd'],_=aoa_share(d,g,feats=F2+['cd500','cd1000','cd1500'])
T['fail']=((T.r2<=0)|(T.mape_losao>=T.bench)).astype(int)
C=pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,tuple)} for r in pd.read_pickle(INT/'calibration_main.pkl')]).set_index('station')
T['probe_k30']=T.station.map(C.probe)*100; T['post_split']=T.station.map(C.post_bias)*100   # same two-seed LOGO+future model as Table 3
T.to_csv(TAB/'Table2_full.csv',index=False)
mn=lambda v,d=2:(f'{v:.{d}f}').replace('-','−'); sg=lambda v:('+' if v>0 else '')+mn(v,1)
order=['Taipei','Nangang','Banqiao','Hsinchu','Miaoli','Taichung','Tainan','Zuoying','Songshan','Songzhu','Kaohsiung','Gangshan','Yingge','Taoyuan','Changhua','Yunlin','Chiayi']
rows=[]
for s in order:
    t=T.set_index('station').loc[s]
    rows.append({'Station area':s,'MAPE (%) random → LOSAO':f'{t.mape_rand:.1f} → {t.mape_losao:.1f}','Bench. MAPE⁰ (%)':f'{t.bench:.1f}',
      'LOSAO R²':mn(t.r2)+(' (F)' if t.fail else ''),'AOA (%) / adv. AUC':f'{t.aoa:.1f} / {t.adv:.3f}',
      'Bias / probe / post-split (%)':f'{sg(t.bias)} / {sg(t.probe_k30)} / {sg(t.post_split)}','MAE reduction (%) / ρ':f'{t.maered:.1f} / {t.rho:.2f}'})
O=pd.DataFrame(rows); O.to_csv(TAB/'Table2.csv',index=False,encoding='utf-8-sig')
pd.set_option('display.width',250); print(O.to_string(index=False)); print('failing:',int(T.fail.sum()),'of',len(T))
