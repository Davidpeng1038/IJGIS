"""Section 4.4, Table 3 and Figure 4: few-shot local calibration under leave-one-station-area-out + future.
Optional argument: a split date (YYYY-MM-DD) for the robustness check of Table S8a; default = main split."""
import sys, json; from core import *
import gpboost as gpb
from config import INT, TAB, FIG
SPLIT=sys.argv[1] if len(sys.argv)>1 else 'main'; SEEDS=(0,1) if SPLIT=='main' else (0,)
d=load()
if SPLIT=='main': cut,sd=split_idx(d)
else: sd=pd.Timestamp(SPLIT); cut=int((d.date<sd).sum())
pre=np.arange(len(d))<cut; y=d.y.values; st=list(d.station.cat.categories)
d['logy']=np.log(d.y)
KS=[0,10,30,100,300]
# EB variance components from full-period LOSAO residuals of pre-split rows
pr=pd.read_pickle(INT/'taiwan_predictions.pkl')['Leave-one-group-out (station area / county)'].values
res_raw=y-pr
def eb_params(excl):
    m=pre&(d.station!=excl).values
    gm=pd.Series(res_raw[m]).groupby(d.station.values[m],observed=True).agg(['mean','var','count'])
    return gm['mean'].var(), np.average(gm['var'],weights=gm['count'])
out=[]; 
for s in st:
    g=(d.station==s).values; tr=(~g)&pre
    loc_pre=np.where(g&pre)[0]; post=np.where(g&~pre)[0]
    if len(post)==0: continue
    yp=y[post]
    base=np.mean([fit_pred(d[tr],d.iloc[np.r_[loc_pre,post]],F0,seed=sd_) for sd_ in SEEDS],axis=0)
    bpre=base[:len(loc_pre)]; bpost=base[len(loc_pre):]
    f3=np.exp(np.mean([fit_pred(d[tr],d.iloc[np.r_[loc_pre,post]],F2,seed=sd_,target='logy') for sd_ in SEEDS],axis=0))
    f3pre=f3[:len(loc_pre)]; f3post=f3[len(loc_pre):]
    sa2,sig2=eb_params(s)
    rec=dict(station=s,n_pre=len(loc_pre),n_post=len(post))
    rec['oracle']=(mape(yp,bpost-np.mean(bpost-yp)), r2(yp,bpost-np.mean(bpost-yp)))
    # probe bias (k=30)
    pidx=np.arange(len(loc_pre))[-30:]
    e30=(bpre[pidx]-y[loc_pre][pidx])/y[loc_pre][pidx]
    rec['probe']=e30.mean(); rec['post_bias']=np.mean((bpost-yp)/yp)
    rec['sigw']=e30.std(ddof=1)
    # cluster-robust k_eff (cluster = same coordinate)
    sub=d.iloc[loc_pre[pidx]]; cl=(sub.Latitude2.round(6).astype(str)+sub.Longitude2.round(6).astype(str)).values
    ec=e30-e30.mean(); vc=sum(ec[cl==c].sum()**2 for c in np.unique(cl)); vn=np.sum(ec**2)
    keff=30*vn/vc if vc>0 else 30; rec['keff']=min(keff,30) if vc>0 else 30
    rec['rho']=max(0,(30/keff-1)/29) if vc>0 else 0
    for k in KS:
        kk=min(k,len(loc_pre))
        idx=loc_pre[-kk:] if kk>0 else np.array([],dtype=int)
        r={}
        if kk==0:
            r['level']=bpost; r['eb']=bpost; r['wr']=bpost; r['f3']=f3post; r['local']=np.full_like(yp,d.y[tr].mean())
        else:
            c=np.mean(y[idx]-bpre[-kk:]); Bk=sa2/(sa2+sig2/kk)
            r['level']=bpost+c; r['eb']=bpost+Bk*c
            trw=d[tr|np.isin(np.arange(len(d)),idx)]; w=np.where(trw.station==s,10.0,1.0)
            r['wr']=np.mean([fit_pred(trw,d.iloc[post],F0,seed=sd_,w=w) for sd_ in SEEDS],axis=0)
            r['f3']=f3post*np.exp(np.mean(np.log(y[idx])-np.log(f3pre[-kk:])))
            r['local']=np.full_like(yp,y[idx].mean())
        # GPBoost untuned (standardized target, LightGBM params), group RE = station
        trg=tr|np.isin(np.arange(len(d)),idx)
        mu,sdv=d.y[trg].mean(),d.y[trg].std()
        Xg=d.loc[trg,NUM]; gm=gpb.GPModel(group_data=np.asarray(d.station.astype(str).values[trg],dtype=object),likelihood='gaussian')
        ds=gpb.Dataset(Xg,(d.y[trg]-mu)/sdv)
        bst=gpb.train(params=dict(learning_rate=0.1,num_leaves=31,min_data_in_leaf=20,verbose=-1),train_set=ds,gp_model=gm,num_boost_round=300)
        pgp=bst.predict(data=d.loc[d.index[post],NUM],group_data_pred=np.asarray(d.station.astype(str).values[post],dtype=object),predict_var=False,pred_latent=False)['response_mean']
        r['gpb']=pgp*sdv+mu
        for m_,p in r.items(): rec[f'{m_}_{k}']=(mape(yp,p),r2(yp,p))
        if k==0: rec['b_uncal']=np.mean((bpost-yp)/yp)
        if k==30:
            vi=post[:10]; # next 10 labels after calibration (post-split first 10) for B6
            rec['vb_level30']=np.mean((r['level'][:10]-yp[:10])/yp[:10])
    out.append(rec); print(s, {k:(round(v[0],1) if isinstance(v,tuple) else v) for k,v in rec.items() if k.endswith('_30') or k in('probe','post_bias')}, flush=True)
pd.to_pickle(out,INT/f'calibration_{SPLIT}.pkl')

if SPLIT=='main':
    C=out; KS=[0,10,30,100,300]
    lab={'level':'Level shift','eb':'EB shrinkage','wr':'Weighted retraining (w = 10)','gpb':'GPBoost (untuned)','f3':'F3 multiplicative correction','local':'Local mean'}
    rows=[]
    for m,l in lab.items():
        r={'Method':l}
        for k in KS:
            r[f'k = {k}']=f"{np.mean([c[f'{m}_{k}'][0] for c in C]):.1f} / {np.mean([c[f'{m}_{k}'][1] for c in C]):.2f}".replace('-','−')
        rows.append(r)
    T=pd.DataFrame(rows); T.to_csv(TAB/'Table3.csv',index=False,encoding='utf-8-sig'); print(T.to_string(index=False))
    print('Oracle level correction: %.1f / %.2f'%(np.mean([c['oracle'][0] for c in C]),np.mean([c['oracle'][1] for c in C])))
    import fig4; fig4.draw(C)
