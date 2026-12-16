"""Figures 4 and 5 for the COS 475 Project 2 report.

<run_dir> is the folder har-baseline-dimreduction.ipynb ran in: it reads that run's
results/reduction_sweep.csv, results/baselines.csv and figures/05_embedding_{pca,umap}.html.
The figures in report/figures/ come from the run on the UCI HAR text files (Clayton's model settings).

usage: python paper_figs.py <run_dir> <out_dir>"""
import json, sys, base64
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#d4d4d4"
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.facecolor": "white",
})
halo = [pe.withStroke(linewidth=2.5, foreground="white")]

# ---------- Figure 4: reduction sweep, one panel per model ----------
sweep = pd.read_csv(RUN / "results" / "reduction_sweep.csv")
base = pd.read_csv(RUN / "results" / "baselines.csv").set_index("model")["test_macroF1"]
models = [("LogReg", "Logistic regression"), ("RBF SVC", "RBF SVM"), ("RandForest", "Random forest")]
methods = [("PCA", "PCA", S1), ("UMAP", "UMAP", S2), ("Corr-prune", "Correlation pruning", S3)]

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7), sharey=True)
for ax, (m, title) in zip(axes, models):
    b = base[m]
    ax.axhline(b, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(2.1, b + 0.006, f"all 561 features ({b:.3f})", color=INK2, fontsize=6.5, va="bottom")
    for key, label, col in methods:
        g = sweep[(sweep.method == key) & (sweep.model == m)].sort_values("k")
        ax.plot(g.k, g.test_macroF1, color=col, lw=1.5, zorder=2)
        worse = g.vs_full == "worse"
        ax.scatter(g.k[worse], g.test_macroF1[worse], s=16, color=col, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(g.k[~worse], g.test_macroF1[~worse], s=18, facecolor="white", edgecolor=col, lw=1.3, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 561])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "561"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 650)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", color=INK)
    ax.set_xlabel("features or components kept (log scale)", fontsize=7)
axes[0].set_ylabel("test macro-F1")

from matplotlib.lines import Line2D
handles = [Line2D([], [], color=c, lw=2, label=l) for _, l, c in methods]
handles += [Line2D([], [], ls="none", marker="o", ms=4.5, color=INK2, mec="white", label="significantly worse than all 561"),
            Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=INK2, mew=1.2, label="not significantly worse")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02),
           handlelength=1.6, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "fig4_reduction_sweep.png")
plt.close(fig)

# ---------- Figure 5: 2-D PCA and UMAP embeddings of the test windows ----------
def load_embedding(name):
    h = open(RUN / "figures" / f"05_embedding_{name}.html", encoding="utf-8").read()
    i = h.index("Plotly.newPlot("); j = h.index("[{", i)
    data, _ = json.JSONDecoder().raw_decode(h[j:])
    rows = []
    for tr in data:
        xs, ys = tr["x"], tr["y"]
        if isinstance(xs, dict):
            xs = np.frombuffer(base64.b64decode(xs["bdata"]), np.dtype(xs["dtype"]))
            ys = np.frombuffer(base64.b64decode(ys["bdata"]), np.dtype(tr["y"]["dtype"]))
        rows.append(pd.DataFrame({"x": np.asarray(xs, float), "y": np.asarray(ys, float), "label": tr["name"]}))
    return pd.concat(rows, ignore_index=True)

emb = {"PCA": load_embedding("pca"), "UMAP": load_embedding("umap")}
groups = [("Moving activities", [("WALKING", "Walking", S1), ("WALKING_UPSTAIRS", "Upstairs", S2),
                                 ("WALKING_DOWNSTAIRS", "Downstairs", S3)]),
          ("Static postures", [("SITTING", "Sitting", S4), ("STANDING", "Standing", S5), ("LAYING", "Laying", S6)])]

fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.6))
for c, meth in enumerate(["PCA", "UMAP"]):
    d = emb[meth]
    for r, (gname, classes) in enumerate(groups):
        ax = axes[r, c]
        names = [k for k, _, _ in classes]
        other = d[~d.label.isin(names)]
        ax.scatter(other.x, other.y, s=2, color=MUTED, lw=0, rasterized=True, zorder=1)
        for k, lab, col in classes:
            p = d[d.label == k]
            ax.scatter(p.x, p.y, s=3, color=col, alpha=0.75, lw=0, rasterized=True, zorder=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GRID)
        ax.set_title(f"{meth}: {gname.lower()}", fontsize=8.5, fontweight="bold", loc="left")
        hl = [Line2D([], [], ls="none", marker="o", ms=4, color=col, label=lab) for _, lab, col in classes]
        hl.append(Line2D([], [], ls="none", marker="o", ms=4, color=MUTED, label="other windows"))
        ax.legend(handles=hl, loc="best", fontsize=6.5, frameon=True, framealpha=0.9, edgecolor=GRID,
                  handletextpad=0.2, borderpad=0.4, labelspacing=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig5_embeddings.png")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
