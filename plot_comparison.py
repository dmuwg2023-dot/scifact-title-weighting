"""Two manuscript figures computed entirely from the exported CSVs."""
from plot import INK, SEA, BLUE, GOLD, GRAY, plt, np, save
from analyze import DIR, read


def comparison():
    fig, ax = plt.subplots(figsize=(3.45, 2.23))
    for folder, name, shift, marker, color in [
        ("extended", "SciFact", .12, "o", SEA), ("transfer", "NFCorpus", -.12, "s", GOLD)
    ]:
        rows = [r for r in read(DIR/folder/"contrasts.csv") if r["metric"] == "nDCG@10"]
        assert [r["method"] for r in rows] == ["weighted_0.25", "weighted_0.32", "repeat_2", "bm25f_3"]
        lo, mid, hi = [np.array([float(r[k]) for r in rows])*1000
                       for k in ("query_lo", "delta", "query_hi")]
        ax.errorbar(mid, np.arange(3,-1,-1)+shift, xerr=[mid-lo, hi-mid], fmt=marker,
                    color=color, label=name, ms=4.0, lw=1.1, capsize=2, mew=.9)
    ax.set(yticks=[3,2,1,0], yticklabels=["Fusion .25", "Fusion .32", "Two copies", "BM25F"],
           xlim=(-20,25), ylim=(-.45,3.45), xticks=[-20,-10,0,10,20],
           xlabel="Change in nDCG@10 × 1,000")
    ax.axvline(0, color=INK, lw=.85, zorder=0)
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.4,1.0), ncol=2, frameon=False,
              fontsize=8, columnspacing=1.8, borderaxespad=0)
    save(fig, "comparison")


def sweep():
    rows = read(DIR/"extended"/"train_grid.csv")
    baseline = next(float(r["nDCG@10"]) for r in read(DIR/"tune"/"summary.csv")
                    if r["method"]=="concat")
    fig, axes = plt.subplots(1, 2, figsize=(3.37, 1.8), gridspec_kw={"wspace":.44})
    for ax, family, color, title in zip(axes, ["fusion","bm25f"], [SEA,BLUE],
                                       ["Fusion coefficient", "BM25F weight"]):
        vals = [r for r in rows if r["family"] == family]
        x, y = [np.array([float(r[k]) for r in vals]) for k in ("weight","nDCG@10")]
        ax.grid(axis="y")
        ax.axhline(baseline, lw=.8, ls="--", color=GRAY)
        i=y.argmax()
        ax.plot(x,y,color=color,lw=1.3,marker="." if family=="bm25f" else None,ms=4)
        ax.scatter(x[i], y[i], facecolor="white", edgecolor=color, linewidth=1.4, s=24, zorder=3)
        if family=="fusion":
            ax.set(xticks=[0,.5,1],yticks=[.45,.55,.65],ylim=(.4,.73),xlim=(0,1))
            ax.set_ylabel("Training nDCG@10")
            ax.annotate("0.32",(x[i],y[i]),xytext=(0,7),textcoords="offset points",
                        ha="center",color=color)
        else:
            ax.set(xticks=[1,2,3,4],yticks=[.662,.667,.672],ylim=(.660,.6775),xlim=(0,4.25))
            ax.annotate("3",(x[i],y[i]),xytext=(0,7),textcoords="offset points",
                        ha="center",color=color)
        ax.set_xlabel(title)
        ax.tick_params(labelsize=7.3)
    save(fig,"grid")


if __name__ == "__main__":
    comparison()
    sweep()
