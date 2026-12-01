from dg import *
W,H=6.27,4.5; d=D(W,H)
d.box(2.23,3.95,2.6,0.45,"Geographic transfer failure",c="#222222",lw=1.4,tsize=10.5)
cols=[(1.78,BLUE,"Covariate shift","$P(x)$ changes\n$P_g(x)\\neq P_{\\mathrm{train}}(x)$","observable\nbefore deployment","AOA / adversarial\nvalidation","label-free flag (B2);\nforces calibration"),
      (3.53,RED,"Level shift","$\\alpha_g$ changes\n$\\alpha_g\\neq 0$","needs local\nlabels","Local probe → calibration","$k_{\\mathrm{eff}}\\geq k_{\\min}$ labels (B3–B4);\nlevel shift / EB (B5–B6)"),
      (5.28,ORG,"Structural shift","slopes change\n$f_g\\neq f$","needs labels\nand time","Monitoring → retraining","rank correlation (B7);\nweighted retraining\nor new model")]
d.line([1.78,5.28],[3.6,3.6]); d.line([3.53,3.53],[3.95,3.6])
for x,c,t,b,lab,t2,b2 in cols:
    d.arrow((x,3.6),(x,3.3),c=c)
    d.box(x-0.8,2.45,1.6,0.85,t,b,c=c,fill=LIGHT[c],tsize=9.5,gap=0.22)
    d.arrow((x,2.45),(x,1.95),c=c)
    d.text(x+0.06,2.2,lab,color=c,style="italic",va="center",ha="left")
    d.box(x-0.82,1.05,1.64,0.9,t2,b2,c=c,tsize=9,gap=0.38 if "\n" in t2 else 0.22)
    d.line([x,x],[1.05,0.85],c=c)
d.line([1.78,5.28],[0.85,0.85]); d.arrow((3.53,0.85),(3.53,0.62))
d.box(2.23,0.05,2.6,0.57,"Deployment decision","Release  /  Observe  /  Calibrate",c="#222222",fill="#f3f3f3",lw=1.4,tsize=10,gap=0.24)
for y,t in [(2.87,"Source of\nfailure"),(1.5,"Detection\nand\nresponse"),(0.33,"Gate\noutcome")]:
    d.text(0.02,y,t,color="#555555",style="italic",va="center")
d.save("Figure1.png")
