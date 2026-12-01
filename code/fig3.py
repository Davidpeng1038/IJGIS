from dg import *
from matplotlib.patches import Polygon, FancyBboxPatch
PB="#f9e9cf"; PE="#b5651d"
def param(d,x,y,w,h,t): d.box(x,y,w,h,body=t,c=PE,fill="#fdf3e3",ls="--",lw=1.0)
# ---------- (a) Phase A
W,H=6.27,4.35; d=D(W,H)
d.box(0.6,H-0.62,5.07,0.55,"Define the deployment unit (deployment scale) first","→ the held-out validation unit must be the same unit",c="#222222",lw=1.3,tsize=9.5,gap=0.25)
d.arrow((3.135,H-0.62),(3.135,H-0.8),c="#222222")
d.ax.add_patch(FancyBboxPatch((0.05,0.05),W-0.1,H-0.87,boxstyle="round,pad=0,rounding_size=0.08",fc="#edf2fa",ec="none",zorder=0))
d.text(0.15,H-0.95,"PHASE A · Development audit",color=BLUE,fontweight="bold",fontsize=10.5,va="top")
d.text(W-0.15,H-0.97,"once per model version, on labelled source groups",color=BLUE,style="italic",va="top",ha="right")
bw,bh=2.95,1.05
A=[("A1  LOGO (+ future)","Hold out each group $g$; train on the other\n$G-1$ before the split date; score $g$ after it.\nFailure if $R_g^2\\leq 0$ or MAPE ≥ global mean."),
   ("A2  Error decomposition","$e_{ig}=b_g+u_{ig}$;  MSE$_g=b_g^2+\\mathrm{Var}_g(u)$.\nRecord AOA share, adversarial AUC and\nshare of targets beyond the training range."),
   ("A3  Method selection","Level shift · EB · weighted retraining ·\nGPBoost · multiplicative · local mean,\nunder LOGO + future; nested LOGO for τ."),
   ("A4  Probe design","Estimate $\\sigma_w$, $\\bar{\\rho}$ and drift $d$ from held-out\ngroups; $k_{\\mathrm{eff}}\\geq[z_{1-\\beta}\\sigma_w/(\\delta-|d|)]^2$\n(Eqs. 4–5) → $k_{\\min}$, τ.")]
pos=[(0.15,2.2),(3.17,2.2),(0.15,1.05),(3.17,1.05)]
for (t,b),(x,y) in zip(A,pos): d.box(x,y,bw,bh,t,b,c=BLUE,talign="left",gap=0.26)
d.arrow((3.1,2.72),(3.17,2.72),c=BLUE); d.arrow((3.1,1.57),(3.17,1.57),c=BLUE)
d.line([4.645,4.645,1.625,1.625],[2.2,2.13,2.13,2.1],c=BLUE); d.arrow((1.625,2.13),(1.625,2.1),c=BLUE)
d.box(0.15,0.15,5.97,0.72,c=BLUE,lw=1.4)
d.text(0.28,0.51,"Frozen\ndeployment rule",color=BLUE,fontweight="bold",va="center")
ps=["τ","$c\\tau$","$k_{\\min}$","$a_{\\min}$, $r_{\\max}$","method, $w$","$m$","$n_{\\mathrm{mon}}$"]
x=1.38
for p,w in zip(ps,[0.42,0.42,0.5,0.85,0.9,0.42,0.55]):
    param(d,x,0.3,w,0.42,p); x+=w+0.07
for xx in (1.625,4.645): d.arrow((xx,1.05),(xx,0.87),c=BLUE)
d.save("Figure3a.png")
# ---------- (b) Phase B
W,H=6.27,8.7; d=D(W,H)
d.ax.add_patch(FancyBboxPatch((0.05,1.1),W-0.1,H-1.15,boxstyle="round,pad=0,rounding_size=0.08",fc="#ecf6f0",ec="none",zorder=0))
d.text(0.15,H-0.12,"PHASE B · Deployment gate",color=GRN,fontweight="bold",fontsize=10.5,va="top")
d.text(W-0.15,H-0.14,"for each unseen group $h$, before it goes live",color=GRN,style="italic",va="top",ha="right")
lx,lw_=0.15,3.0; px,pw=3.3,1.05; rx,rw=4.5,1.67
B=[("B1  Minimum local sample","Local labels available for $h$: $n_h\\geq k_{\\min}$?",H-1.25,0.75,"$k_{\\min}=30$\nprovisional ≥ 10"),
   ("B2  Covariate and range flags","Flag $h$ if AOA share $<a_{\\min}$ or $>r_{\\max}$ of\nprobe beyond the training target range.\nA flag forces calibration, never release.",H-2.45,0.95,"$a_{\\min}=90\\%$\n$r_{\\max}=20\\%$"),
   ("B3  Local probe bias","Probe $P_h$: $k$ most recent local labels,\nspread over projects, buildings, dates;\n$\\hat{b}_h$ = mean of $(\\hat{y}-y)/y$ on $P_h$.",H-3.65,0.95,"$k=k_{\\min}$\ncheck $k_{\\mathrm{eff}}$ (Eq. 4)")]
for t,b,y,h,p in B:
    d.box(lx,y,lw_,h,t,b,c=GRN,gap=0.25); param(d,px,y+h/2-0.3,pw,0.6,p)
d.arrow((1.65,H-1.25),(1.65,H-1.5),c=GRN); d.text(1.72,H-1.38,"yes",color=GRN,style="italic",va="center")
d.arrow((1.65,H-2.45),(1.65,H-2.7),c=GRN)
d.arrow((1.65,H-3.65),(1.65,H-3.9),c=GRN)
# B1 no -> hold
d.box(rx,H-1.25,rw,0.75,"No → hold","$10\\leq n_h<k_{\\min}$: provisional\nuse, 'level not verified'",c=GRY,gap=0.24)
d.line([3.15,3.3],[H-0.75,H-0.75],c=GRY); d.arrow((4.35,H-0.75),(4.5,H-0.75),c=GRY); d.text(4.42,H-0.68,"no",color=GRY,style="italic",ha="center",va="bottom")
# B4 diamond
cy=H-4.55; d.ax.add_patch(Polygon([[0.45,cy],[1.65,cy+0.62],[2.85,cy],[1.65,cy-0.62]],closed=True,ec=GRN,fc="white",lw=1.3,zorder=2))
d.text(1.65,cy+0.15,"B4  Gate",color=GRN,fontweight="bold",ha="center",va="center",fontsize=9.5)
d.text(1.65,cy-0.17,"$|\\hat{b}_h|$ vs. $c\\tau$, τ",ha="center",va="center")
param(d,px,cy-0.3,pw,0.6,"τ = 20%\n$c$ = 0.75")
outs=[(GRN,"Release","$|\\hat{b}_h|\\leq c\\tau$, no flag",cy+0.55),(GOLD,"Release + watch","$c\\tau<|\\hat{b}_h|\\leq\\tau$, no flag",cy-0.15),(RED,"Calibrate","$|\\hat{b}_h|>\\tau$ or any flag",cy-0.85)]
d.line([2.85,4.42],[cy,cy],c=GRY); d.line([4.42,4.42],[cy-0.55,cy+0.85],c=GRY)
for c,t,b,y in outs:
    d.box(rx,y,rw,0.6,t,b,c=c,gap=0.24,tsize=9.5); d.arrow((4.42,y+0.3),(4.5,y+0.3),c=c)
# B5, B6
y5=H-6.2
d.box(lx,y5,lw_,0.75,"B5  Calibrate","Apply the Phase-A method using $C_h=P_h$\n(no extra labels; $P_h$ cannot validate it).",c=RED,gap=0.25)
param(d,px,y5+0.08,pw,0.6,"method from A3\n$w$ = 10")
d.line([rx+rw/2,rx+rw/2,3.15],[cy-0.85,y5+0.375,y5+0.375],c=RED); d.arrow((3.2,y5+0.375),(3.15,y5+0.375),c=RED)
y6=H-7.2
d.box(lx,y6,lw_,0.75,"B6  Independent validation","Next $m$ new labels $V_h$ ($V_h\\cap P_h=\\varnothing$):\n$|\\hat{b}_V|\\leq\\tau$?",c=RED,gap=0.25)
param(d,px,y6+0.08,pw,0.6,"$m$ = 10")
d.arrow((1.65,y5),(1.65,y6+0.75),c=RED)
d.line([lx,0.08,0.08],[y6+0.3,y6+0.3,y5+0.375],c=RED,ls="--"); d.arrow((0.08,y5+0.375),(lx,y5+0.375),c=RED)
d.text(0.11,y6+0.47,"no",color=RED,style="italic",fontsize=9)
d.arrow((1.65,y6),(1.65,1.0),c=GRN); d.text(1.72,1.2,"yes → release",color=GRN,style="italic",va="center")
# B7
d.box(0.15,0.05,5.97,0.95,c=TEAL,lw=1.4)
d.text(0.28,0.92,"B7  Continuous monitoring (all released groups)",color=TEAL,fontweight="bold",va="top",fontsize=9.5)
d.text(0.28,0.67,"Rolling bias every $n_{\\mathrm{mon}}$ new sales or quarterly; $|\\hat{b}_{\\mathrm{roll}}|>\\tau$ → recalibrate (B5).\nPersistent or structural error (low within-group rank correlation)\n→ new model version (return to Phase A).",va="top",linespacing=1.3)
param(d,4.65,0.6,1.35,0.34,"$n_{\\mathrm{mon}}$ = 30 / quarter")
for c,y in [(GRN,cy+0.85),(GOLD,cy+0.15)]:
    d.line([rx+rw,6.2,6.2],[y,y,1.0],c=c)
d.arrow((6.2,1.02),(6.2,1.0),c=GOLD)
d.save("Figure3b.png")
