import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
mpl.rcParams.update({"font.family":["Liberation Sans","Arial","Helvetica","DejaVu Sans"],"font.size":9,"mathtext.fontset":"custom",
 "mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.bf":"Liberation Sans:bold"})
BLUE="#2f66b0";RED="#c0392b";ORG="#d4801f";PUR="#6a4c9c";GRN="#2e8b57";GRY="#555555";TEAL="#1f6f78";GOLD="#b8860b"
LIGHT={BLUE:"#edf2fa",RED:"#fbeceb",ORG:"#fbf3e8",PUR:"#f1edf8",GRN:"#ecf6f0",GRY:"#f3f3f3",TEAL:"#eaf4f5",GOLD:"#fff8e6"}
class D:
    def __init__(s,w,h):
        s.fig=plt.figure(figsize=(w,h)); s.ax=s.fig.add_axes([0,0,1,1]); s.ax.set_xlim(0,w); s.ax.set_ylim(0,h); s.ax.axis("off")
    def box(s,x,y,w,h,title=None,body=None,c=GRY,fill=None,lw=1.2,ls="-",tsize=9.5,bsize=9,talign="center",bstyle="normal",r=0.06,tcolor=None,gap=0.2):
        s.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",ec=c,fc=fill if fill is not None else "white",lw=lw,ls=ls,zorder=2))
        cx=x+w/2 if talign=="center" else x+0.1
        if title and body:
            s.ax.text(cx,y+h-0.12,title,ha=talign,va="top",fontsize=tsize,fontweight="bold",color=tcolor or c,zorder=3)
            s.ax.text(cx,y+h-0.12-gap,body,ha=talign,va="top",fontsize=bsize,style=bstyle,color="#222222",zorder=3,linespacing=1.25)
        elif title:
            s.ax.text(cx,y+h/2,title,ha=talign,va="center",fontsize=tsize,fontweight="bold",color=tcolor or c,zorder=3)
        elif body:
            s.ax.text(cx,y+h/2,body,ha=talign,va="center",fontsize=bsize,style=bstyle,color="#222222",zorder=3,linespacing=1.25)
    def arrow(s,p,q,c=GRY,lw=1.2,ls="-",head=True):
        s.ax.annotate("",q,p,arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3" if head else "-",color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0),zorder=1)
    def line(s,xs,ys,c=GRY,lw=1.2,ls="-"):
        s.ax.plot(xs,ys,color=c,lw=lw,ls=ls,zorder=1,solid_capstyle="butt")
    def text(s,x,y,t,**k):
        k.setdefault("fontsize",9); s.ax.text(x,y,t,**k)
    def save(s,f):
        from config import FIG
        s.fig.savefig(FIG / f, dpi=600)
