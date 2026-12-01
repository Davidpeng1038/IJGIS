"""Section 4.5, Table 4 (and all 25 cells, Table S5): simulation of level shift and covariate shift.
Design (Supplementary S5): G = 18 groups, n_g ~ U{200..600}; x in R^10 = U[0,1]^10 + group mean shift;
f = Friedman #1; y = f(x) + alpha_g + eps, eps ~ N(0, SD(f)^2/4); LightGBM (200 trees, lr 0.05, 15 leaves)
with the group identifier as a feature; a held-out group fails when its LOGO R^2 <= 0."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import Pool
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.spatial import cKDTree
from config import TAB, INT
G, REPS, NOISE = 18, 10, 0.5
SX = 1/np.sqrt(12)                     # SD of a U[0,1] input
P = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=1)
def friedman(x): return 10*np.sin(np.pi*x[:,0]*x[:,1]) + 20*(x[:,2]-0.5)**2 + 10*x[:,3] + 5*x[:,4]
SDF = friedman(np.random.default_rng(123).random((1_000_000, 10))).std()
XC = [f'x{j}' for j in range(10)]

def simulate(dx, sa, corr, seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(200, 601, G); z1 = rng.standard_normal(G); z2 = rng.standard_normal(G)
    mu = rng.standard_normal((G, 10)) * dx * SX; mu[:, 0] = z1 * dx * SX
    a = sa * SDF * ((0.5*z1 + np.sqrt(0.75)*z2) if corr else z2)
    frames = []
    for g in range(G):
        x = rng.random((n[g], 10)) + mu[g]
        y = friedman(x) + a[g] + rng.normal(0, NOISE*SDF, n[g])
        f = pd.DataFrame(x, columns=XC); f['grp'] = g; f['y'] = y; frames.append(f)
    d = pd.concat(frames, ignore_index=True); d['grp'] = d.grp.astype('category')
    return d

def aoa_share(Xtr, Xte, w, rng):
    mu, sd = Xtr.mean(0), Xtr.std(0); Ztr = (Xtr-mu)/sd*w; Zte = (Xte-mu)/sd*w
    i, j = rng.integers(0, len(Ztr), 5000), rng.integers(0, len(Ztr), 5000)
    dbar = np.mean(np.linalg.norm(Ztr[i]-Ztr[j], axis=1))
    f = rng.integers(0, 5, len(Ztr)); di = np.zeros(len(Ztr))
    for k in range(5): di[f == k] = cKDTree(Ztr[f != k]).query(Ztr[f == k])[0]/dbar
    q1, q3 = np.percentile(di, [25, 75])
    return np.mean(cKDTree(Ztr).query(Zte)[0]/dbar <= q3 + 1.5*(q3-q1))

def one_rep(args):
    dx, sa, corr, seed = args
    d = simulate(dx, sa, corr, seed); y = d.y.values; F = XC + ['grp']; rng = np.random.default_rng(seed)
    p = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(d):
        p[te] = lgb.LGBMRegressor(**P, random_state=0).fit(d.iloc[tr][F], y[tr]).predict(d.iloc[te][F])
    r2rand = 1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2)
    rows = []
    for g in range(G):
        h = (d.grp == g).values
        m = lgb.LGBMRegressor(**P, random_state=0).fit(d[~h][F], y[~h])
        ph = m.predict(d[h][F]); yh = y[h]; res = (ph-yh)/SDF
        r2g = 1 - np.sum((yh-ph)**2)/np.sum((yh-yh.mean())**2)
        imp = m.booster_.feature_importance('split')[:10].astype(float); w = imp/imp.max()
        aoa = aoa_share(d[~h][XC].values, d[h][XC].values, w, rng)
        sel = np.r_[np.where(h)[0], rng.choice(np.where(~h)[0], 2*h.sum(), replace=False)]
        lab = h[sel].astype(int); pa = np.zeros(len(sel)); Xa = d.iloc[sel][XC]
        for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(Xa, lab):
            pa[b] = lgb.LGBMClassifier(n_estimators=50, num_leaves=15, verbose=-1, n_jobs=1).fit(Xa.iloc[a], lab[a]).predict_proba(Xa.iloc[b])[:, 1]
        rows.append(dict(dx=dx, sa=sa, corr=corr, seed=seed, g=g, r2rand=r2rand, r2g=r2g, fail=int(r2g <= 0), aoa=aoa,
                         adv=roc_auc_score(lab, pa), probe10=res[:10].mean(), probe30=res[:30].mean(),
                         probe100=res[:100].mean(), post=res[100:].mean()))
    return rows

CELLS = [(dx, sa, False) for dx in (0, 0.5, 1, 2) for sa in (0, 0.5, 1.0, 1.5)] + \
        [(dx, sa, True) for dx in (0.5, 1, 2) for sa in (0.5, 1.0, 1.5)]
if __name__ == '__main__':
    jobs = [(dx, sa, c, 1000*i+r) for i, (dx, sa, c) in enumerate(CELLS) for r in range(REPS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        R = pd.DataFrame([row for rows in pool.imap(one_rep, jobs) for row in rows])
    R.to_csv(INT/'simulation_groups.csv', index=False)
    def auc(f, s):
        return roc_auc_score(f, s) if 0 < f.sum() < len(f) else np.nan
    out = []
    for (dx, sa, c), g in R.groupby(['dx', 'sa', 'corr']):
        out.append({'Scenario': 'Correlated' if c else 'Independent', 'δx': dx, 'σα': sa, 'Failure (%)': round(100*g.fail.mean()),
                    'R² random': round(g.groupby('seed').r2rand.first().mean(), 2), 'R² LOGO': round(g.r2g.mean(), 2),
                    'AUROC AOA': round(auc(g.fail, -g.aoa), 2), 'AUROC adv.': round(auc(g.fail, g.adv), 2),
                    'AUROC probe (k = 30)': round(auc(g.fail, g.probe30.abs()), 2)})
    A = pd.DataFrame(out).sort_values(['Scenario', 'δx', 'σα'], ascending=[False, True, True])
    A.to_csv(TAB/'TableS5_all_cells.csv', index=False, encoding='utf-8-sig')
    sel = [('Independent', 0, 0.5), ('Independent', 0, 1.5), ('Independent', 1, 0.5), ('Independent', 1, 1.5),
           ('Independent', 2, 0), ('Independent', 2, 1.5), ('Correlated', 1, 0.5), ('Correlated', 2, 1.5)]
    T = pd.concat([A[(A.Scenario == s) & (A['δx'] == dx) & (A['σα'] == sa)] for s, dx, sa in sel])
    T.to_csv(TAB/'Table4.csv', index=False, encoding='utf-8-sig'); print(T.to_string(index=False))
