"""Section 4.2 and Supplementary S17 (Table 1, rows 9 and 11): spatial information and deflation as alternative explanations.
(a) F0 + projected coordinates (TWD97 / EPSG:3826) with five rotated axes (Moller et al., 2020) + mean log unit price of the
    10 and 50 nearest earlier training transactions and the distance to the 10th / 50th neighbour. Neighbours come only from
    other station areas in the training fold (never the held-out area, never a training transaction's own area), as at
    deployment; "earlier" = transacted before the first day of the month of the target transaction.
(b) LOGO + future with a deflated target: quarterly time-dummy hedonic index (Hill, 2013) estimated in each fold from the
    pre-split transactions of the training station areas, frozen at the last pre-split quarter; predictions are reflated.
Needs nothing from other scripts. Writes output/tables/TableS17.csv and output/intermediate/s17_values.json."""
import json
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from pyproj import Transformer
from core import *
from config import INT, TAB

d = load(); cut, sd = split_idx(d); n = len(d); y = d.y.values; test = np.arange(n) >= cut; pre = ~test
st = list(d.station.cat.categories); S = len(st); code = d.station.cat.codes.values
ly = np.log(y)

# ---------- (a) spatial features ----------
X, Y = Transformer.from_crs(4326, 3826, always_xy=True).transform(d.Longitude2.values, d.Latitude2.values)
X = np.asarray(X) / 1000; Y = np.asarray(Y) / 1000                       # km
d['x'], d['y_'] = X, Y
ROT = []
for a in (30, 60, 90, 120, 150):                                          # five rotated axes at 30-degree steps
    th = np.deg2rad(a); c = f'rot{a}'; d[c] = X * np.cos(th) + Y * np.sin(th); ROT.append(c)
KMAX = 50
mon = d.date.dt.to_period('M').values
months = pd.PeriodIndex(sorted(pd.unique(mon)))
# F[row, j, :] = (nb10, nb50, dist10, dist50) using neighbours from stations other than the row's own and station j;
# j = S means "exclude own station only".
F = np.full((n, S + 1, 4), np.nan, dtype=np.float32)
order_by_st = {k: np.where(code == k)[0] for k in range(S)}              # rows already date-sorted
for m in months:
    rows = np.where(mon == m)[0]
    if len(rows) == 0: continue
    start = m.start_time
    q = np.c_[X[rows], Y[rows]]
    Dall = np.full((len(rows), S, KMAX), np.inf); Lall = np.full((len(rows), S, KMAX), np.nan)
    for k in range(S):
        idx = order_by_st[k]; idx = idx[d.date.values[idx] < np.datetime64(start)]
        if len(idx) == 0: continue
        kk = min(KMAX, len(idx)); tr = cKDTree(np.c_[X[idx], Y[idx]])
        dd, ii = tr.query(q, k=kk)
        if kk == 1: dd, ii = dd[:, None], ii[:, None]
        Dall[:, k, :kk] = dd; Lall[:, k, :kk] = ly[idx[ii]]
    own = code[rows]
    for j in range(S + 1):
        D = Dall.copy(); D[np.arange(len(rows)), own, :] = np.inf
        if j < S: D[:, j, :] = np.inf
        D = D.reshape(len(rows), -1); L = Lall.reshape(len(rows), -1)
        o = np.argsort(D, axis=1)[:, :KMAX]
        Ds = np.take_along_axis(D, o, 1); Ls = np.take_along_axis(L, o, 1)
        for c_, k_ in ((0, 10), (1, 50)):
            ok = np.isfinite(Ds[:, k_ - 1])
            F[rows, j, c_] = np.where(ok, np.nanmean(np.where(np.isfinite(Ds[:, :k_]), Ls[:, :k_], np.nan), axis=1), np.nan)
            F[rows, j, c_ + 2] = np.where(ok, Ds[:, k_ - 1], np.nan)
print('neighbour features done', flush=True)
NB = ['nb10', 'nb50', 'dk10', 'dk50']; FS = F0 + ['x', 'y_'] + ROT + NB

def bench_fail(ys, p, bench):
    return int((r2(ys, p) <= 0) or (mape(ys, p) >= mape(ys, np.full_like(ys, bench))))

p_sp = np.zeros(n)
for g in range(S):
    te = code == g; trn = ~te
    dd_ = d.copy()
    dd_.loc[trn, NB] = F[trn, g, :]                                       # training rows: exclude own and held-out station
    dd_.loc[te, NB] = F[te, S, :]                                         # held-out rows: exclude own (= held-out) station
    p_sp[te] = fp2(dd_[trn], dd_[te], FS)
    print('spatial LOGO', st[g], flush=True)
rows_sp = []
for g, s in enumerate(st):
    m = code == g; ys = y[m]; p = p_sp[m]
    rows_sp.append(dict(station=s, r2=r2(ys, p), mape=mape(ys, p), bias=np.mean((p - ys) / ys) * 100,
                        fail=bench_fail(ys, p, y[~m].mean())))
SP = pd.DataFrame(rows_sp)

# distance to nearest other hub vs |bias|  (as in fig5.py)
hx, hy = Transformer.from_crs(4326, 3826, always_xy=True).transform([HUB[s][1] for s in st], [HUB[s][0] for s in st])
xy = np.c_[hx, hy]; Dh = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) / 1000; np.fill_diagonal(Dh, np.inf)
rho_sp, p_rho = spearmanr(SP.bias.abs(), Dh.min(1))

# ---------- (b) deflated target under LOGO + future ----------
q = d.date.dt.to_period('Q').astype(str).values
H = pd.DataFrame({'la': np.log(d['Main Building Area'].values), 'age': d['Building Age'].values, 'age2': d['Building Age'].values ** 2,
                  'floor': d.floor.values, 'bed': d.Bedrooms.clip(upper=10).values, 'liv': d['Living Rooms'].clip(upper=5).values,
                  'park': d['Parking Lot'].values, 'dist': d.dist.values})
def hedonic_index(mask):
    """Time-dummy hedonic index from rows in mask. Only quarters in which at least five training station areas have
    >= 10 transactions enter the regression (earlier quarters are dominated by one or two station areas, so quarter and
    station effects are confounded); other quarters take the value of the nearest eligible quarter."""
    cnt = pd.crosstab(q[mask], code[mask]); ok = set(cnt.index[(cnt >= 10).sum(axis=1) >= 5])
    m2 = mask & np.isin(q, list(ok))
    Q = pd.get_dummies(pd.Series(q[m2]), drop_first=True, dtype=float)
    Sd = pd.get_dummies(pd.Series(d.station.astype(str).values[m2]), drop_first=True, dtype=float)
    A = np.c_[np.ones(m2.sum()), H.values[m2], Sd.values, Q.values]
    b = np.linalg.lstsq(A, ly[m2], rcond=None)[0]
    qs = sorted(ok); I = dict(zip(qs, np.exp(np.r_[0.0, b[-Q.shape[1]:]])))
    for v in sorted(set(q[mask]) - ok):
        I[v] = I[min(qs, key=lambda k: abs(pd.Period(k).ordinal - pd.Period(v).ordinal))]
    return I
rows_df = []; P_nom = np.full(n, np.nan); P_def = np.full(n, np.nan)
for g, s in enumerate(st):
    gm = code == g; tr = (~gm) & pre; loc_pre = np.where(gm & pre)[0]; post = np.where(gm & test)[0]
    if len(post) == 0: continue
    I = hedonic_index(tr); last = I[max(I)]
    It = lambda idx: np.array([I.get(v, last) for v in q[idx]])       # frozen after the last training quarter
    dtr = d[tr].copy(); dtr['yd'] = y[tr] / It(np.where(tr)[0])
    ev = np.r_[loc_pre, post]
    pn = fp2(d[tr], d.iloc[ev], F0)
    pdf = fp2(dtr, d.iloc[ev], F0, target='yd') * It(ev)
    P_nom[ev] = pn; P_def[ev] = pdf
    bench = y[tr].mean(); yp = y[post]; k = loc_pre[-30:]
    rec = dict(station=s, index_last=last)
    for lab, p in (('nom', pn), ('def', pdf)):
        ppre, ppost = p[:len(loc_pre)], p[len(loc_pre):]
        probe = np.mean((ppre[-30:] - y[k]) / y[k]); postb = np.mean((ppost - yp) / yp)
        rec.update({f'r2_{lab}': r2(yp, ppost), f'mape_{lab}': mape(yp, ppost), f'probe_{lab}': probe * 100,
                    f'post_{lab}': postb * 100, f'drift_{lab}': (postb - probe) * 100, f'fail_{lab}': bench_fail(yp, ppost, bench)})
    rows_df.append(rec); print('deflation', s, {k_: round(v, 2) for k_, v in rec.items() if not isinstance(v, str)}, flush=True)
DF = pd.DataFrame(rows_df)

# ---------- outputs ----------
base = pd.read_csv(TAB / 'Table2_full.csv').set_index('station') if (TAB / 'Table2_full.csv').exists() else None
T = SP.merge(DF, on='station')
if base is not None: T['bias_F0'] = T.station.map(base.bias); T['r2_F0'] = T.station.map(base.r2)
T.round(3).to_csv(TAB / 'TableS17.csv', index=False, encoding='utf-8-sig')
m = test
V = {'LOGO+spatial pooled R2 (test period)': r2(y[m], p_sp[m]), 'LOGO+spatial pooled MAPE (test period)': mape(y[m], p_sp[m]),
     'LOGO+spatial unit mean R2 (full period)': SP.r2.mean(), 'LOGO+spatial unit median R2': SP.r2.median(),
     'LOGO+spatial failing units': int(SP.fail.sum()),
     'Nangang bias (%)': float(SP.set_index('station').bias['Nangang']), 'Songshan bias (%)': float(SP.set_index('station').bias['Songshan']),
     'Spearman rho |bias| vs distance to nearest hub (spatial)': rho_sp, 'p': p_rho,
     'LOGO+future pooled R2 nominal': r2(y[m], P_nom[m]), 'LOGO+future pooled MAPE nominal': mape(y[m], P_nom[m]),
     'LOGO+future pooled R2 deflated': r2(y[m], P_def[m]), 'LOGO+future pooled MAPE deflated': mape(y[m], P_def[m]),
     'mean drift nominal (pp)': DF.drift_nom.mean(), 'mean drift deflated (pp)': DF.drift_def.mean(),
     'stations with negative drift, deflated': int((DF.drift_def < 0).sum()),
     'failing units LOGO+future nominal': int(DF.fail_nom.sum()), 'failing units LOGO+future deflated': int(DF.fail_def.sum())}
json.dump({k: (round(float(v), 4)) for k, v in V.items()}, open(INT / 's17_values.json', 'w'), indent=1, ensure_ascii=False)
pd.set_option('display.width', 250); print(T.round(2).to_string(index=False))
for k, v in V.items(): print(f'{k}: {v:.3f}')
