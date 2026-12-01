"""Compares the reproduced Tables 1-4 with the values printed in the manuscript (V1.8) and writes
output/tables/check_vs_manuscript.csv. Differences in the California column of Table 1 and in Table 4 are expected:
the manuscript values come from the original implementations (see README)."""
import re, pandas as pd, numpy as np
from config import TAB
num = lambda s: [float(x.replace('−', '-')) for x in re.findall(r'[−-]?\d+\.?\d*', str(s))]
MS = {
 'Table1': {'Random five-fold': '0.87 13.0 0.78 18.2', 'Location-grouped five-fold': '0.85 14.1', 'Spatial-block five-fold': '0.79 16.7 0.75 19.7',
            'Temporal holdout (final 20%)': '0.78 16.9', 'Rolling origin (2018–2026)': '0.83 15.0', 'Leave-one-city-out': '−0.25 34.6',
            'Leave-one-group-out (station area / county)': '−0.18 32.9 −0.38 39.3', 'Leave-one-group-out + future period': '−0.64 38.8'},
 'Table3': {'Level shift': '37.1 −1.75 23.4 −0.03 22.1 0.06 22.1 −0.02 22.0 0.04', 'EB shrinkage': '37.1 −1.75 23.3 −0.02 22.0 0.06 22.1 −0.02 22.0 0.04',
            'Weighted retraining (w = 10)': '37.1 −1.75 20.7 0.11 20.3 0.12 19.0 0.18 18.4 0.21', 'GPBoost (untuned)': '54.9 −4.37 34.9 −1.27 32.6 −1.18 30.1 −0.87 29.6 −0.74',
            'F3 multiplicative correction': '43.6 −2.21 27.1 −0.46 25.2 −0.28 25.5 −0.39 25.2 −0.32', 'Local mean': '41.1 −1.65 27.8 −0.32 27.0 −0.28 26.7 −0.35 27.2 −0.41'},
 'Table4': {('Independent', 0, 0.5): '8 0.82 0.54 0.51 0.59 0.99', ('Independent', 0, 1.5): '58 0.92 −1.41 0.41 0.40 1.00',
            ('Independent', 1, 0.5): '4 0.89 0.58 0.41 0.51 0.98', ('Independent', 1, 1.5): '49 0.93 −0.92 0.47 0.48 0.99',
            ('Independent', 2, 0): '13 0.94 0.40 0.69 0.56 0.96', ('Independent', 2, 1.5): '56 0.95 −1.48 0.47 0.56 0.96',
            ('Correlated', 1, 0.5): '7 0.90 0.56 0.66 0.59 0.98', ('Correlated', 2, 1.5): '59 0.95 −1.26 0.57 0.47 0.97'}}
T2MS = {'Taipei':'−5.13 −72.2 −68.1 −70.7','Nangang':'−5.80 −70.9 −71.0 −71.7','Banqiao':'−2.22 −50.5 −53.4 −58.3','Hsinchu':'−0.43 −34.5 −39.5 −47.6',
        'Miaoli':'0.56 5.0 −0.3 −14.0','Taichung':'0.57 −6.5 0.9 −8.5','Tainan':'0.76 7.5 −8.0 −16.4','Zuoying':'0.24 −19.6 −23.6 −24.9',
        'Songshan':'−0.41 −27.1 −71.5 −69.8','Songzhu':'−0.08 −26.3 −32.0 −36.1','Kaohsiung':'−1.18 61.3 66.1 38.6','Gangshan':'0.36 34.5 33.5 14.5',
        'Yingge':'0.55 0.4 1.3 −2.5','Taoyuan':'−0.07 −27.6 −26.9 −29.7','Changhua':'0.11 27.5 38.8 22.6','Yunlin':'−0.15 28.4 21.0 3.3','Chiayi':'0.59 11.3 2.1 −15.2'}
rows = []
def add(tab, key, ms, rep):
    a, b = num(ms), rep
    for i, (x, z) in enumerate(zip(a, b)): rows.append(dict(table=tab, row=str(key), item=i+1, manuscript=x, reproduced=round(z, 3), diff=round(z-x, 3)))
try:
    t = pd.read_csv(TAB/'Table1.csv')
    for _, r in t.iterrows():
        rep = [v for v in num(' '.join(str(r[c]) for c in t.columns[1:]))]
        add('Table1', r.iloc[0], MS['Table1'][r.iloc[0]], rep)
except FileNotFoundError: pass
try:
    t = pd.read_csv(TAB/'Table2_full.csv').set_index('station')
    for s, ms in T2MS.items():
        r = t.loc[s]; add('Table2 (R², bias, probe, post)', s, ms, [r.r2, r.bias, r.probe_k30, r.post_split])
except FileNotFoundError: pass
try:
    t = pd.read_csv(TAB/'Table3.csv')
    for _, r in t.iterrows(): add('Table3', r.Method, MS['Table3'][r.Method], num(' '.join(r.iloc[1:].astype(str)))[0::1])
except FileNotFoundError: pass
try:
    t = pd.read_csv(TAB/'Table4.csv')
    for _, r in t.iterrows():
        k = (r.Scenario, r['δx'], r['σα']); add('Table4', k, MS['Table4'][k], [r[c] for c in t.columns[3:]])
except FileNotFoundError: pass
C = pd.DataFrame(rows); C.to_csv(TAB/'check_vs_manuscript.csv', index=False, encoding='utf-8-sig')
print(C.groupby('table')['diff'].agg(lambda x: np.nanmax(np.abs(x))).rename('max |diff|'))
