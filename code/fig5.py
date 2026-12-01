"""Section 4.6, Figure 5: spatial distribution of the geographic bias b_g (Taiwan station areas, California counties),
with global Moran's I (k = 3, 4, 5 nearest neighbours) and LISA. Needs table2.py and table1.py (California)."""
import numpy as np, pandas as pd, geopandas as gpd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, pearsonr, mannwhitneyu
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
from prep import HUB
from config import TAB, INT, FIG, GEO
mpl.rcParams.update({"font.family":["Liberation Sans","Arial","Helvetica","DejaVu Sans"],"font.size":9,"axes.titlesize":9,"legend.fontsize":9})

T = pd.read_csv(TAB/'Table2_full.csv')
tw = gpd.GeoDataFrame(T, geometry=gpd.points_from_xy(T.station.map(lambda s: HUB[s][1]), T.station.map(lambda s: HUB[s][0])), crs=4326).to_crs(3826)
C = pd.read_csv(INT/'california_counties.csv')
allca = gpd.read_file(GEO/'california_counties.geojson').to_crs(3310)
ca = allca.merge(C, left_on='NAME', right_on='county')
stats = []
def moran(vals, xy, label):
    for k in (3, 4, 5):
        w = KNN.from_array(xy, k=k); w.transform = 'r'; np.random.seed(0); m = Moran(vals, w, permutations=9999)
        stats.append(dict(case=label, statistic=f"Moran's I (k = {k})", value=round(m.I, 3), p=round(m.p_sim, 4)))
    w = KNN.from_array(xy, k=4); w.transform = 'r'; lm = Moran_Local(vals, w, permutations=9999, seed=0)
    q = {1:'HH', 2:'LH', 3:'LL', 4:'HL'}
    return [q[a] if p < 0.05 else 'ns' for a, p in zip(lm.q, lm.p_sim)]
tw['lisa'] = moran(tw.bias.values, np.c_[tw.geometry.x, tw.geometry.y], 'Taiwan')
cxy = ca.geometry.centroid; ca['lisa'] = moran(ca.bias.values, np.c_[cxy.x, cxy.y], 'California')
r, p = pearsonr(tw.bias, np.log(tw.mean_price)); rho, p2 = spearmanr(tw.bias, np.log(tw.mean_price))
stats += [dict(case='Taiwan', statistic='Pearson r (bias, log mean price)', value=round(r, 3), p=round(p, 4)),
          dict(case='Taiwan', statistic='Spearman rho (bias, log mean price)', value=round(rho, 3), p=round(p2, 4)),
          dict(case='Taiwan', statistic='Bias change per doubling of mean price (pp)', value=round(np.polyfit(np.log(tw.mean_price), tw.bias, 1)[0]*np.log(2), 1), p=np.nan)]
xy = np.c_[tw.geometry.x, tw.geometry.y]; D = np.sqrt(((xy[:, None]-xy[None])**2).sum(-1))/1000; np.fill_diagonal(D, np.inf)
rho, p = spearmanr(tw.bias.abs(), D.min(1)); stats.append(dict(case='Taiwan', statistic='Spearman rho (|bias|, distance to nearest hub)', value=round(rho, 3), p=round(p, 4)))
REG = {'Taipei':'North','Nangang':'North','Songshan':'North','Banqiao':'North','Yingge':'North','Taoyuan':'North','Hsinchu':'North',
       'Miaoli':'Central','Taichung':'Central','Songzhu':'Central','Changhua':'Central','Yunlin':'Central',
       'Chiayi':'South','Tainan':'South','Zuoying':'South','Kaohsiung':'South','Gangshan':'South'}
for reg, g in tw.groupby(tw.station.map(REG)):
    stats.append(dict(case='Taiwan', statistic=f'Mean bias, {reg} (n = {len(g)}, failing = {int(g.fail.sum())})', value=round(g.bias.mean(), 1), p=np.nan))
COAST = {"Humboldt","Sonoma","Marin","San Francisco","San Mateo","Santa Cruz","Monterey","San Luis Obispo","Santa Barbara",
         "Ventura","Los Angeles","Orange","San Diego"} | {"Alameda","Contra Costa","Santa Clara","Solano"}   # Pacific coast + Bay Area
co = ca.county.isin(COAST)
u = mannwhitneyu(ca.bias[co], ca.bias[~co])
stats += [dict(case='California', statistic=f'Mean bias, coastal and Bay Area (n = {co.sum()})', value=round(ca.bias[co].mean(), 1), p=np.nan),
          dict(case='California', statistic=f'Mean bias, inland (n = {(~co).sum()})', value=round(ca.bias[~co].mean(), 1), p=np.nan),
          dict(case='California', statistic='Mann–Whitney U (coastal vs inland)', value=u.statistic, p=round(u.pvalue, 4))]
pd.DataFrame(stats).to_csv(TAB/'Figure5_spatial_statistics.csv', index=False, encoding='utf-8-sig')
pd.concat([tw[['station','bias','fail','lisa']].rename(columns={'station':'unit'}).assign(case='Taiwan'),
           ca[['county','bias','fail','lisa']].rename(columns={'county':'unit'}).assign(case='California')]).to_csv(TAB/'Figure5_unit_bias.csv', index=False)

twn = gpd.read_file(GEO/'taiwan_outline.geojson').to_crs(3826)
norm = TwoSlopeNorm(vmin=-75, vcenter=0, vmax=75); cmap = plt.get_cmap("RdBu_r")
fig = plt.figure(figsize=(6.27, 5.0))
axs = [fig.add_axes([0.0, 0.27, 0.47, 0.66]), fig.add_axes([0.49, 0.27, 0.51, 0.66])]
ax = axs[0]; twn.plot(ax=ax, color="#eeeeee", edgecolor="#888888", lw=0.5)
for _, r in tw.iterrows():
    ax.scatter(r.geometry.x, r.geometry.y, s=60, c=[cmap(norm(r.bias))], marker="o" if r.fail else "s", edgecolor="k",
               lw=1.2 if r.fail else 0.4, zorder=4 if r.fail else 3)
lab = {"Songshan":(-60e3,35e3),"Kaohsiung":(-95e3,-25e3),"Hsinchu":(-80e3,0),"Taichung":(-85e3,0),"Changhua":(-90e3,-5e3),"Yunlin":(-75e3,-5e3),
       "Chiayi":(-75e3,0),"Tainan":(-75e3,0),"Miaoli":(-75e3,-5e3),"Taoyuan":(-95e3,15e3),"Songzhu":(25e3,25e3),"Yingge":(10e3,-35e3)}
for _, r in tw.iterrows():
    if r.station in lab:
        dx, dy = lab[r.station]; t = {"Songshan":"Taipei metro (4)","Kaohsiung":"Kaohsiung metro (3)"}.get(r.station, r.station)
        ax.annotate(t, (r.geometry.x, r.geometry.y), (r.geometry.x+dx, r.geometry.y+dy), fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.4, color="0.4"), va="center")
ax.set_xlim(95e3, 365e3); ax.set_ylim(2.43e6, 2.81e6); ax.set_title("(a) Taiwan: 17 station areas", loc="left", y=1.02); ax.set_axis_off()
ax = axs[1]; allca.plot(ax=ax, color="#f2f2f2", edgecolor="#bbbbbb", lw=0.3)
ca.plot(ax=ax, column="bias", cmap=cmap, norm=norm, edgecolor="k", lw=0.3); ca[ca.fail == 1].boundary.plot(ax=ax, color="k", lw=1.1)
ax.set_title(f"(b) California: {len(ca)} held-out counties", loc="left", y=1.02); ax.set_axis_off()
cax = fig.add_axes([0.12, 0.19, 0.76, 0.025]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_label("Leave-one-group-out mean signed error (ŷ − y)/y (%): \nblue = underestimated (ŷ < y), red = overestimated (ŷ > y)")
h = [Line2D([], [], marker="o", ls="", mfc="w", mec="k", mew=1.2, ms=7, label="Failing unit (thick outline)"),
     Line2D([], [], marker="s", ls="", mfc="w", mec="k", mew=0.4, ms=6, label="Non-failing unit"),
     Line2D([], [], color="0.85", lw=6, label="Not held out (California)")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.savefig(FIG/'Figure5.png', dpi=600)
print(pd.DataFrame(stats).to_string(index=False))
