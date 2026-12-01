from dg import *
from matplotlib.patches import Circle
W,H=6.27,7.3; d=D(W,H)
steps=[(BLUE,"Deployment unit","Where will the model be used?","Fix the deployment scale first: the unit\nlevel at which the model enters a new\nmarket (station area; county)"),
 (PUR,"Validation unit","Hold out what will be deployed","Validation scale = deployment scale:\nleave-one-group-out (+ future period);\nNNDM / kNNDM only within a unit"),
 (PUR,"Failure diagnosis","Does transfer fail, and why?","$R_g^2\\leq 0$ or MAPE ≥ benchmark;\n$e_{ig}=b_g+u_{ig}$ (Eqs. 1–2);\nAOA / adversarial AUC as flags only"),
 (GRN,"Local probe","Is the target level shifted here?","$k$ local labels → probe bias $\\hat{b}_g$;\nSE $=\\sigma_w/\\sqrt{k_{\\mathrm{eff}}}$ (Eqs. 4–5):\nsize the probe by $k_{\\mathrm{eff}}$, not $k$"),
 (GRN,"Calibration","Correct the level with few labels","Level shift / EB / weighted retraining\n(method chosen in Phase A);\nverified on new labels $V_g$"),
 (GRN,"Governance decision","Release, watch, or recalibrate?","$|\\hat{b}_g|\\leq 0.75\\tau$ release; $\\leq\\tau$ watch;\n$>\\tau$ or flag: calibrate;\nrolling monitoring, auditable log")]
bh,gap=0.92,0.26; top=H-0.15
ys=[]
for i,(c,t,q,desc) in enumerate(steps):
    y=top-bh-i*(bh+gap); ys.append(y)
    d.box(0.55,y,2.5,bh,fill=LIGHT[c],c=c,lw=1.6)
    d.ax.add_patch(Circle((0.85,y+bh/2),0.2,color=c,zorder=3)); d.text(0.85,y+bh/2,str(i+1),color="white",fontweight="bold",ha="center",va="center",fontsize=11,zorder=4)
    d.text(1.15,y+bh-0.2,t,color=c,fontweight="bold",fontsize=10,va="top",zorder=3)
    d.text(1.15,y+0.2,q,style="italic",va="bottom",zorder=3)
    d.box(3.2,y+0.04,2.55,bh-0.08,body=desc,c="#aaaaaa",lw=0.9,talign="left")
    d.line([3.05,3.2],[y+bh/2]*2,c="#aaaaaa",ls="--",lw=0.8)
    if i<5: d.arrow((1.8,y),(1.8,y-gap))
def bracket(i0,i1,c,lab):
    y0=ys[i1]; y1=ys[i0]+bh; x=5.9
    d.line([x-0.08,x,x,x-0.08],[y1,y1,y0,y0],c=c,lw=1.6)
    d.text(x+0.15,(y0+y1)/2,lab,rotation=90,ha="center",va="center",color=c,fontweight="bold",fontsize=9.5)
bracket(0,0,BLUE,"Design"); bracket(1,2,PUR,"Phase A\ndevelopment audit"); bracket(3,5,GRN,"Phase B\ndeployment gate")
# feedback loops
y6=ys[5]
d.line([0.55,0.38,0.38],[y6+0.3,y6+0.3,ys[3]+bh/2],c=RED,ls="--"); d.arrow((0.38,ys[3]+bh/2),(0.55,ys[3]+bh/2),c=RED)
d.line([0.55,0.15,0.15],[y6+0.12,y6+0.12,ys[2]+bh/2],c=GRY,ls="--"); d.arrow((0.15,ys[2]+bh/2),(0.55,ys[2]+bh/2),c=GRY)
d.text(0.3,(ys[3]+y6)/2+0.3,"rolling bias > τ: re-probe, recalibrate",rotation=90,color=RED,style="italic",ha="center",va="center")
d.text(0.07,(ys[2]+y6)/2+0.4,"new model version: re-audit",rotation=90,color=GRY,style="italic",ha="center",va="center")
d.save("Figure2.png")
