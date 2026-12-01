"""Section 4.1, Table 1: LightGBM under validation designs (Taiwan: 17 station areas; California: 29 counties)."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from core import *
from config import INT, TAB
import california

d = load(); cut, sd = split_idx(d); test = d.index >= cut; y = d.y.values
print('n', len(d), 'test', test.sum(), 'split date', sd.date(), flush=True)
res = {}
def cv(groups=None):
    p = np.zeros(len(d))
    it = KFold(5, shuffle=True, random_state=0).split(d) if groups is None else GroupKFold(5).split(d, groups=groups)
    for tr, te in it: p[te] = fp2(d.iloc[tr], d.iloc[te], F0)
    return p
res['Random five-fold'] = cv()
loc = d.station.astype(str)+'_'+d.Latitude2.round(6).astype(str)+'_'+d.Longitude2.round(6).astype(str)
res['Location-grouped five-fold'] = cv(loc.values)
blk = (d.Latitude2/0.01).astype(int).astype(str)+'_'+(d.Longitude2/0.01).astype(int).astype(str)   # ~1 km blocks
ub = blk.unique(); f = blk.map(dict(zip(ub, np.random.default_rng(0).integers(0, 5, len(ub))))).values
p = np.zeros(len(d))
for k in range(5): p[f == k] = fp2(d[f != k], d[f == k], F0)
res['Spatial-block five-fold'] = p
p = np.full(len(d), np.nan); p[cut:] = fp2(d.iloc[:cut], d.iloc[cut:], F0); res['Temporal holdout (final 20%)'] = p
p = np.full(len(d), np.nan); yr = d.date.dt.year
for Y in range(2018, 2027):
    tr, te = yr < Y, yr == Y
    if te.sum(): p[te.values] = fp2(d[tr], d[te], F0)
res['Rolling origin (2018–2026)'] = p
CITY = {'Taipei':'TPE','Nangang':'TPE','Songshan':'TPE','Banqiao':'NTP','Yingge':'NTP','Taoyuan':'TY','Hsinchu':'HC','Miaoli':'ML',
        'Taichung':'TC','Songzhu':'TC','Changhua':'CH','Yunlin':'YL','Chiayi':'CY','Tainan':'TN','Zuoying':'KH','Kaohsiung':'KH','Gangshan':'KH'}
cg = d.station.astype(str).map(CITY); p = np.zeros(len(d))
for c in cg.unique():
    te = (cg == c).values; p[te] = fp2(d[~te], d[te], F0)
res['Leave-one-city-out'] = p
p = np.zeros(len(d))
for s in d.station.cat.categories:
    te = (d.station == s).values
    if te.sum(): p[te] = fp2(d[~te], d[te], F0)
res['Leave-one-group-out (station area / county)'] = p
p = np.full(len(d), np.nan); pre = np.arange(len(d)) < cut
for s in d.station.cat.categories:
    te = (d.station == s).values & ~pre; tr = ~(d.station == s).values & pre
    if te.sum(): p[te] = fp2(d[tr], d[te], F0)
res['Leave-one-group-out + future period'] = p
P = pd.DataFrame(res); P.to_pickle(INT / 'taiwan_predictions.pkl')   # out-of-sample predictions, used by later scripts

ca, _ = california.run()
camap = {'Random five-fold': 'Random five-fold', 'Spatial-block five-fold': 'Spatial-block five-fold',
         'Leave-one-group-out (station area / county)': 'Leave-one-group-out'}
rows = []
for k, p in res.items():
    m = test & ~np.isnan(p)
    c = ca.get(camap.get(k, ''), None)
    rows.append({'Validation design': k, 'Taiwan R²': round(r2(y[m], p[m]), 2), 'Taiwan MAPE (%)': round(mape(y[m], p[m]), 1),
                 'California R²': '—' if c is None else round(c[0], 2), 'California MAPE (%)': '—' if c is None else round(c[1], 1)})
T = pd.DataFrame(rows); T.to_csv(TAB / 'Table1.csv', index=False, encoding='utf-8-sig'); print(T.to_string(index=False))
