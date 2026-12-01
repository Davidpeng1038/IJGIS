"""Figure 4: few-shot calibration curves (called by table3_fig4.py)."""
import pandas as pd, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({"font.family":["Liberation Sans","Arial","Helvetica","DejaVu Sans"],"font.size":9,"axes.titlesize":9,"axes.labelsize":9,"xtick.labelsize":9,"ytick.labelsize":9,"legend.fontsize":9})
def draw(C, fail=None):
  K=[0,10,30,100,300]; x=np.arange(5)
  fig=plt.figure(figsize=(6.27,4.6))
  ax=fig.add_axes([0.09,0.40,0.39,0.53]); bx=fig.add_axes([0.59,0.40,0.39,0.53])
  sty={'level':('F0 + level shift','#2f66b0','o','-'),'wr':('F0 + weighted retraining','#1a9e77','D','-'),'f3':('F3 + multiplicative','#c0392b','s','-'),'local':('Local mean','#333333','^','--')}
  for m,(lab,c,mk,ls) in sty.items():
      ax.plot(x,[np.mean([r[f'{m}_{k}'][0] for r in C]) for k in K],color=c,marker=mk,ls=ls,lw=1.5,ms=4,label=lab)
  ax.axhline(np.mean([r['oracle'][0] for r in C]),color='#2f66b0',ls=':',lw=1,label='Oracle level correction')
  ax.set_xticks(x,K); ax.set_xlabel('k (most recent local transactions)'); ax.set_ylabel('MAPE (%)'); ax.set_title('(a) Mean MAPE, 17 station areas',loc='left'); ax.grid(alpha=.3)
  ax.legend(loc='upper right',frameon=False,handlelength=1.8,borderaxespad=0.2)
  if fail is None:
    import pandas as _pd; from config import TAB as _T
    try: fail=set(_pd.read_csv(_T/'Table2_full.csv').query('fail==1').station)
    except Exception: fail={'Banqiao','Hsinchu','Kaohsiung','Nangang','Songshan','Songzhu','Taipei','Taoyuan','Yunlin'}
  cm=plt.get_cmap('tab20')
  for i,r in enumerate(sorted(C,key=lambda r:-r['wr_0'][0])):
      bx.plot(x,[r[f'wr_{k}'][0] for k in K],color=cm(i%20),lw=1.6 if r['station'] in fail else 0.9,ls='-' if r['station'] in fail else '--',marker='o',ms=2.5,label=r['station']+(' (F)' if r['station'] in fail else ''))
  bx.set_xticks(x,K); bx.set_xlabel('k (most recent local transactions)'); bx.set_ylabel('MAPE (%)'); bx.set_title('(b) Weighted retraining by station area',loc='left'); bx.grid(alpha=.3)
  fig.legend(*bx.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(0.5,0.0),ncol=5,frameon=False,handlelength=1.5,columnspacing=0.9,title='Panel (b): held-out station area (F = failure; solid = failing)')
  from config import FIG
  fig.savefig(FIG/'Figure4.png',dpi=600)

if __name__ == '__main__':
    from config import INT
    draw(pd.read_pickle(INT/'calibration_main.pkl'))
