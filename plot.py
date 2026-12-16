"""Regenerate vector figures from the machine-readable outputs."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import ROOT, DIR, OUT, read
from matplotlib.lines import Line2D

INK, SEA, GOLD, BLUE, GRAY = "#172D40", "#007A71", "#B4522E", "#34629A", "#647687"
mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.4,
    "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.edgecolor":"#A8B5BF","axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,
    "axes.axisbelow":True,"grid.color":"#D8E1E7","grid.linewidth":0.5,"axes.unicode_minus":True})
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True,parents=True)

def save(fig,name):
    fig.savefig(FIG / (name + ".pdf"),bbox_inches="tight",pad_inches=.035,
                metadata={"Creator":"Matplotlib","CreationDate":None})
    plt.close(fig)

def paired():
    rec = [r for r in read(OUT/"paired.csv") if r["method"].startswith("weighted")]
    neg, pos = [[r for r in rec if float(r["delta_ndcg"])*k>1e-12] for k in (-1,1)]
    fig, ax = plt.subplots(figsize=(3.32,1.93))
    for j,(rows,color,label) in enumerate([(neg,GOLD,"lower"),(pos,SEA,"higher")]):
        rows.sort(key=lambda r:float(r["delta_ndcg"]))
        x=np.arange(len(rows))+(0 if j==0 else len(neg)+2)
        y=[float(r["delta_ndcg"]) for r in rows]
        ax.bar(x,y,width=.83,color=color)
        for i,row in enumerate(rows):
            if row["category"]=="left":
                ax.scatter(x[i],y[i]-.055,marker="v",color=INK,s=7,zorder=4)
        ax.text(x.mean(),.435 if not j else -.52,f"{len(rows)} {label}",ha="center",
                va="center",fontsize=8.8,weight="bold",color=color)
    ax.axhline(0,c=INK,lw=.7)
    ax.set_xlim(-1.5,len(neg)+len(pos)+2.5)
    ax.set_ylim(-.68,.56)
    ax.set_yticks([-.6,-.4,-.2,0,.2,.4])
    ax.grid(axis="y")
    ax.set_xticks([])
    ax.set_ylabel("Change in nDCG@10")
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(f"{len(neg)+len(pos)} changed queries, ordered by difference",labelpad=5)
    ax.legend(handles=[Line2D([],[],marker="v",ms=4,ls="",color=INK,label="Last hit lost")],
          loc="lower right",bbox_to_anchor=(1.02,.155),frameon=False,handlelength=.8,handletextpad=.3,fontsize=7.6)
    save(fig,"paired")

def selection():
    data=read(DIR/"tune"/"summary.csv")+read(DIR/"tune"/"controls.csv")
    vals={r["method"]:float(r["nDCG@10"]) for r in data}
    fig,axes=plt.subplots(1,2,figsize=(3.38,1.62),sharey=True,gridspec_kw={"wspace":.18})
    for ax,pref,labels,title,color in zip(axes,["weighted","repeat"],[["0.25","0.50","0.75"],["2","3","4"]],
                                       ["Title weight","Title copies"],[SEA,BLUE]):
        y=[vals[pref+"_"+s] for s in labels]
        ax.grid(axis="y")
        ax.axhline(vals["concat"],ls="--",lw=1,c=GRAY)
        ax.plot(range(3),y,color=color,marker="o",ms=4,lw=1.5)
        ax.scatter([np.argmax(y)],[max(y)],ec=color,facecolor="white",lw=1.6,s=30,zorder=4)
        for i,m in enumerate(y):
            ax.annotate(f"{m:.3f}".lstrip("0"),(i,m),xytext=(-9 if pref=="weighted" and i==1 else 0,7 if pref=="repeat" or i==0 else -12),
                        textcoords="offset points",ha="center",fontsize=7.4,color=color)
        ax.set_xticks(range(3),labels)
        ax.set_xlabel(title)
        ax.set(xlim=(-.4,2.4),ylim=(.530,.70))
    axes[0].set_yticks([.55,.60,.65,.70])
    axes[0].set_ylabel("Training nDCG@10")
    axes[1].text(1,.617,"Concat. = %.3f"%vals["concat"],fontsize=7.3,ha="center",color=GRAY)
    save(fig,"selection")

def depth():
    data=read(OUT/"depth.csv")
    pairs=read(OUT/"paired.csv")
    ids=[r["qid"] for r in pairs if r["method"].startswith("weighted") and r["category"]=="left"]
    ranks=read(OUT/"positive_ranks.csv")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.15),gridspec_kw={"wspace":.36})
    ax.axvspan(.5,10.5,color="#E6F2EE")
    ax.axvline(10.5,c=GRAY,ls="--",lw=.8)
    for i,q in enumerate(ids):
        rows=[r for r in ranks if r["qid"]==q]
        left,right=[min(int(r[key]) for r in rows if r[key]) for key in ("concat_rank","fusion_rank")]
        ax.plot([left,right],[i,i],color="#ADB9C0",lw=1.4)
        ax.scatter(left,i,s=25,marker="o",color=BLUE,zorder=3)
        ax.scatter(right,i,s=24,marker="D",color=GOLD,zorder=3)
        ax.text(left-1.6,i,str(left),ha="right",va="center",fontsize=8,color=BLUE)
        ax.text(right+1.6,i,str(right),ha="left",va="center",fontsize=8,color=GOLD)
    ax.set(yticks=range(len(ids)),yticklabels=["Q"+q for q in ids],xticks=[1,10,20,30,40,50],
           xlim=(.5,50),ylim=(len(ids)-.45,-.55),xlabel="Rank of first labeled document")
    ax.set_title("(a)  First hits that leave the top ten",loc="left",fontsize=9.1,fontweight="bold",pad=10)
    ax.legend(handles=[Line2D([],[],marker=m,ls="",ms=5,color=c,label=n)
                       for m,c,n in [("o",BLUE,"Concatenation"),("D",GOLD,"Fusion")]],
                       loc="upper right",fontsize=7.4,frameon=False,handlelength=1,borderpad=0.2)
    methods=list(dict.fromkeys(r["method"] for r in data))
    base=np.array([float(r["ndcg"]) for r in data if r["method"]=="concat"])
    labels=[r["k"] for r in data if r["method"]=="concat"]
    bx.axhline(0,c=INK,lw=.8)
    bx.grid(axis="y")
    for method,marker,name,color in zip(methods[1:],["D","s"],["Fusion","Repetition"],[GOLD,SEA]):
        score=[float(r["ndcg"]) for r in data if r["method"]==method]
        bx.plot(np.arange(len(labels)),score-base,marker=marker,color=color,label=name,ms=4,lw=1.4)
    bx.set_xticks(np.arange(len(labels)),labels)
    bx.set_yticks([-.005,0,.005,.01,.015,.02])
    bx.set(ylabel="Change in nDCG",xlabel="Retrieval depth k",ylim=(-.007,.022))
    bx.set_title("(b)  Differences across retrieval depths",loc="left",fontsize=9.1,fontweight="bold",pad=10)
    bx.legend(loc="upper right",fontsize=7.5,frameon=False,handlelength=1.6)
    save(fig,"depth")

if __name__ == "__main__":
    paired()
    selection()
    depth()
