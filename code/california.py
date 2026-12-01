"""California case: block groups assigned to counties, leave-one-county-out (LOCO) LightGBM.
Used by table1.py (validation designs) and fig5.py (county bias map)."""
import numpy as np, pandas as pd, geopandas as gpd, lightgbm as lgb
from sklearn.model_selection import KFold
from config import CALIF, GEO, INT

FEATS = ['housing_median_age','rooms','bedr','pph','population','households','median_income','ocean_proximity','county']

def load_ca():
    d = pd.read_csv(CALIF)
    c = gpd.read_file(GEO / 'california_counties.geojson').to_crs(4326)
    p = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=4326)
    j = gpd.sjoin(p, c[['NAME','geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated()]
    miss = j.NAME.isna()
    if miss.any():  # coastal points outside all polygons -> nearest county
        nn = gpd.sjoin_nearest(j[miss][['geometry']].to_crs(3310), c[['NAME','geometry']].to_crs(3310))
        nn = nn[~nn.index.duplicated()]
        j.loc[miss, 'NAME'] = nn.NAME
    d = pd.DataFrame(j.drop(columns=['geometry','index_right'])).rename(columns={'NAME':'county'})
    d = d[(d.median_house_value < 500000) & d.total_bedrooms.notna()].copy()   # drop top-coded and missing
    d['rooms'] = d.total_rooms / d.households
    d['bedr'] = d.total_bedrooms / d.total_rooms
    d['pph'] = d.population / d.households
    d['county'] = d.county.astype('category'); d['ocean_proximity'] = d.ocean_proximity.astype('category')
    n = d.county.value_counts()
    held = sorted(n[n >= 120].index)
    return d.reset_index(drop=True), held

def fit_pred(tr, te, seed=0):
    m = lgb.LGBMRegressor(verbose=-1, random_state=seed).fit(tr[FEATS], tr.median_house_value)
    return m.predict(te[FEATS])

def r2(y, p): return 1 - np.sum((y-p)**2) / np.sum((y-y.mean())**2)
def mape(y, p): return np.mean(np.abs(p-y)/y) * 100

def run():
    d, held = load_ca(); y = d.median_house_value.values
    H = d.county.isin(held).values          # evaluation restricted to the 29 held-out counties
    out = {}
    # random five-fold
    p = np.zeros(len(d))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(d): p[te] = fit_pred(d.iloc[tr], d.iloc[te])
    out['Random five-fold'] = (r2(y[H], p[H]), mape(y[H], p[H]))
    # spatial-block five-fold (0.1 degree blocks assigned at random)
    blk = (d.latitude/0.1).astype(int).astype(str) + '_' + (d.longitude/0.1).astype(int).astype(str)
    ub = blk.unique(); f = blk.map(dict(zip(ub, np.random.default_rng(0).integers(0, 5, len(ub))))).values
    p = np.zeros(len(d))
    for k in range(5): p[f == k] = fit_pred(d[f != k], d[f == k])
    out['Spatial-block five-fold'] = (r2(y[H], p[H]), mape(y[H], p[H]))
    # leave-one-county-out
    p = np.full(len(d), np.nan); rows = []
    for h in held:
        g = (d.county == h).values; p[g] = fit_pred(d[~g], d[g])
        yy, pp = y[g], p[g]; e = (pp-yy)/yy
        bench = mape(yy, np.full_like(yy, y[~g].mean()))
        pr = [e[np.random.default_rng(s).choice(len(yy), 30, replace=False)].mean()*100 for s in (0, 1)]
        rows.append(dict(county=h, n=int(g.sum()), r2=r2(yy, pp), mape=mape(yy, pp), bench=bench,
                         bias=e.mean()*100, probe1=pr[0], probe2=pr[1],
                         fail=int(r2(yy, pp) <= 0 or mape(yy, pp) >= bench)))
    out['Leave-one-group-out'] = (r2(y[H], p[H]), mape(y[H], p[H]))
    C = pd.DataFrame(rows)
    C.to_csv(INT / 'california_counties.csv', index=False)
    pd.Series({k: v for k, v in out.items()}).to_pickle(INT / 'california_designs.pkl')
    return out, C

if __name__ == '__main__':
    out, C = run()
    print(out); print(C.fail.sum(), 'failing counties')
