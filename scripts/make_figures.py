"""Regenerates the five data figures of the paper (paper numbering: Fig. 2-6) from the stored results (CPU only).
Fig. 2  per-seed test MRR, tgbl-wiki          -> figures/fig2_per_seed_wiki.png
Fig. 3  per-seed test MRR, tgbl-review        -> figures/fig3_per_seed_review.png
Fig. 4  recurring vs novel queries (wiki, review) -> figures/fig4_recurring_novel.png
Fig. 5  ablation of Local Recency, tgbl-wiki     -> figures/fig5_ablation_wiki.png
Fig. 6  validation MRR vs window ratio        -> figures/fig6_sensitivity_wiki.png
(Fig. 1, the workflow diagram, is drawn by hand.)  Every plotted number is read from a file; nothing is typed in."""
import os, csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STRICT = os.environ.get("FIG_STRICT", "1") == "1"       # stop if a plotted value disagrees with the paper's tables
INCLUDE_GRAPHMIXER = os.environ.get("FIG_GRAPHMIXER", "1") == "1"   # set to 0 if GraphMixer moves to the appendix
os.makedirs(f"{REPO}/figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
rd = lambda p: list(csv.DictReader(open(f"{REPO}/{p}")))
mean_sd = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
plotted = []                                            # (figure, series, value) -> results/figure_data.csv

def check(name, got, want, tol=6e-4):
    ok = abs(got - want) <= tol
    print(f"  {'OK ' if ok else 'MISMATCH'} {name}: {got:.4f} (paper {want})")
    if STRICT and not ok: raise SystemExit(f"plotted value for {name} disagrees with the paper; fix the data or the table first")

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(f"{REPO}/figures/{name}.png", dpi=600); fig.savefig(f"{REPO}/figures/{name}.pdf"); plt.close(fig)

def strip(ax, x, vals, color, marker="o", filled=True, dx=0.0, bar=True):
    n = len(vals); xs = x + dx + (np.arange(n) - (n - 1) / 2) * 0.10          # small horizontal offsets so points never overlap
    ax.scatter(xs, vals, s=16, marker=marker, zorder=3, facecolors=color if filled else "none", edgecolors=color, linewidths=1.2)
    if bar and n > 1:
        m, s = mean_sd(vals); ax.errorbar(x + dx, m, yerr=s, fmt="_", color="k", capsize=4, lw=1.2, zorder=4)

def note(ax, x, v, dy=6, fmt="{:.3f}"):
    ax.annotate(fmt.format(v), (x, v), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8)

# ------------------------------------------------------------------ Fig. 2
tf = {r["config"]: r for r in rd("results/test_final_wiki.csv")}
tfv = {k: float(r["test_mrr"]) for k, r in tf.items()}
gm = rd("results/graphmixer_wiki.csv")
dy = [float(r["test_mrr"]) for r in rd("results/dyrep_wiki.csv")]
tg = [float(r["test_mrr"]) for r in rd("results/tgn_wiki.csv")]
tg_re = [float(np.load(f"{REPO}/results/perquery/tgn_wiki_test_seed{s}.npy").mean()) for s in (1, 2, 3)]   # reruns used for the paired tests
gm_ok = [float(r["test_mrr"]) for r in gm if r["failed"] == "False"]; gm_bad = [float(r["test_mrr"]) for r in gm if r["failed"] == "True"]
print("Fig. 2 values")
check("DyRep mean", mean_sd(dy)[0], 0.0399); check("TGN mean (Table 6 runs)", mean_sd(tg)[0], 0.3328)
check("TGN rerun mean", mean_sd(tg_re)[0], 0.3297); check("EdgeBank (window)", tfv["tw_default_rho0.15"], 0.5710)
check("Local Recency", tfv["full_R-EdgeBank"], 0.7248)
if INCLUDE_GRAPHMIXER: check("GraphMixer mean (non-failed)", mean_sd(gm_ok)[0], 0.1577)
names = ["DyRep", "TGN"] + (["GraphMixer"] if INCLUDE_GRAPHMIXER else []) + ["EdgeBank (window)", "Local Recency"]
col = dict(zip(["DyRep", "TGN", "GraphMixer", "EdgeBank (window)", "Local Recency"], plt.rcParams["axes.prop_cycle"].by_key()["color"]))
fig, ax = plt.subplots(figsize=(3.5, 3.6))
for i, n in enumerate(names):
    if n == "DyRep": strip(ax, i, dy, col[n])
    elif n == "TGN":
        strip(ax, i, tg, col[n], dx=-0.17); strip(ax, i, tg_re, col[n], marker="D", filled=False, dx=0.17)
    elif n == "GraphMixer":
        strip(ax, i, gm_ok, col[n]); ax.scatter([i] * len(gm_bad), gm_bad, s=40, facecolors="none", edgecolors="r", zorder=3)
    else:
        v = tfv["tw_default_rho0.15" if n == "EdgeBank (window)" else "full_R-EdgeBank"]; ax.scatter([i], [v], s=30, color=col[n], zorder=3); note(ax, i, v)
for n, vals in [("DyRep", dy), ("TGN, Table 6 runs", tg), ("TGN, per-query reruns", tg_re), ("GraphMixer non-failed", gm_ok)]:
    plotted += [("fig2", f"{n} seed {k + 1}", v) for k, v in enumerate(vals)]
plotted += [("fig2", "EdgeBank (window)", tfv["tw_default_rho0.15"]), ("fig2", "Local Recency", tfv["full_R-EdgeBank"])]
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", rotation_mode="anchor"); ax.set_ylabel("Test MRR (tgbl-wiki)"); ax.set_ylim(-0.03, 0.8); ax.set_xlim(-0.5, len(names) - 0.5)
h = [Line2D([], [], marker="o", ls="", color="grey", label="learned models, runs of Table 6"),
     Line2D([], [], marker="D", ls="", mfc="none", color="grey", label="TGN reruns with per-query logging")]
if INCLUDE_GRAPHMIXER and gm_bad: h.append(Line2D([], [], marker="o", ls="", mfc="none", color="r", label="failed GraphMixer run"))
h.append(Line2D([], [], marker="_", ls="", color="k", markersize=9, label="mean \u00b1 SD of the same-marker runs"))
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.42, 1.01), frameon=False); savefig(fig, "fig2_per_seed_wiki")

# ------------------------------------------------------------------ Fig. 3
rv = rd("results/review_runs_summary.csv")
tg_r = [float(r["test_mrr"]) for r in rv if r["model"] == "TGN"]; dy_r = [float(r["test_mrr"]) for r in rv if r["model"] == "DyRep"]
eb_r = float(np.load(f"{REPO}/results/perquery_test_review_tw_default_rho0.15.npz")["rr"].mean())      # EdgeBank (window, rho 0.15)
reb_r = float({r["config"]: r for r in rd("results/test_final_review.csv")}["full_R-EdgeBank"]["test_mrr"])
print("Fig. 3 values")
check("TGN mean", mean_sd(tg_r)[0], 0.3844); check("DyRep mean", mean_sd(dy_r)[0], 0.1733)
check("EdgeBank (window)", eb_r, 0.0253); check("Local Recency", reb_r, 0.0284)
fig, ax = plt.subplots(figsize=(3.5, 3.0)); c3 = plt.rcParams["axes.prop_cycle"].by_key()["color"]
strip(ax, 0, tg_r, c3[0]); strip(ax, 1, dy_r, c3[1])
for i, v in [(2, eb_r), (3, reb_r)]: ax.scatter([i], [v], s=30, color=c3[i], zorder=3); note(ax, i, v, fmt="{:.4f}")
plotted += [("fig3", f"TGN seed {k}", v) for k, v in zip((1, 3, 4), tg_r)] + [("fig3", f"DyRep seed {k}", v) for k, v in zip((1, 3, 4), dy_r)]
plotted += [("fig3", "EdgeBank (window)", eb_r), ("fig3", "Local Recency", reb_r)]
ax.set_xticks(range(4)); ax.set_xticklabels(["TGN", "DyRep", "EdgeBank\n(window)", "Local\nRecency"], rotation=0)
ax.set_ylabel("Test MRR (tgbl-review)"); ax.set_ylim(0, 0.45); ax.set_xlim(-0.5, 3.5)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="grey", label="seeds 1, 3, 4 (5-epoch cap)"),
                   Line2D([], [], marker="_", ls="", color="k", markersize=9, label="mean \u00b1 SD")], loc="lower center", bbox_to_anchor=(0.45, 1.01), frameon=False)
savefig(fig, "fig3_per_seed_review")

# ------------------------------------------------------------------ Fig. 4
def slice_table(path):
    t = {}
    for r in rd(path): t.setdefault(r["model"], {})[r["slice"]] = (float(r["mrr"]), int(r["n_queries"]))
    return t
panels = [("tgbl-wiki", slice_table("results/rq2_slices_wiki.csv"),
           [("EdgeBank\n(window)", ["tw_default_rho0.15"]), ("Local\nRecency", ["full_R-EdgeBank"]), ("TGN\n(mean of 3 seeds)", ["TGN_seed1", "TGN_seed2", "TGN_seed3"])]),
          ("tgbl-review", slice_table("results/rq2_slices_review.csv"),
           [("EdgeBank\n(window)", ["EdgeBank_tw"]), ("Local\nRecency", ["R-EdgeBank"]), ("TGN\n(mean of 3 seeds)", ["TGN_seed1", "TGN_seed3", "TGN_seed4"])])]
print("Fig. 4 values")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True); w = 0.38
for ax, (ds, tab, groups) in zip(axes, panels):
    first = tab[groups[0][1][0]]; n_rec, n_nov = first["recurring"][1], first["novel"][1]
    for j, kind in enumerate(["recurring", "novel"]):
        stats = [mean_sd([tab[m][kind][0] for m in ms]) for _, ms in groups]
        xs = np.arange(len(groups)) + (j - 0.5) * w
        ax.bar(xs, [s[0] for s in stats], w, label=kind, color=c3[j])
        sp = [(x, m, sd) for x, (m, sd) in zip(xs, stats) if sd > 0]          # error bars only where there is a seed spread
        if sp: ax.errorbar([a for a, _, _ in sp], [b for _, b, _ in sp], yerr=[c for _, _, c in sp], fmt="none", ecolor="k", capsize=3, lw=1)
        for x, (m, s) in zip(xs, stats): ax.annotate(f"{m:.3f}", (x, m + s), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
        plotted += [("fig4", f"{ds} {g[0].splitlines()[0].replace("Local", "Local Recency")} {kind}", st[0]) for g, st in zip(groups, stats)]
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups])
    ax.set_title(f"{ds}: recurring queries are {n_rec / (n_rec + n_nov):.1%} of the test set", fontsize=8.5)
axes[0].set_ylabel("Test MRR"); axes[0].set_ylim(0, 1.1); axes[0].legend(loc="upper right")
wt = panels[0][1]; check("wiki Local Recency recurring", wt["full_R-EdgeBank"]["recurring"][0], 0.8643)
check("wiki TGN recurring mean", mean_sd([wt[f"TGN_seed{s}"]["recurring"][0] for s in (1, 2, 3)])[0], 0.3888)
check("wiki TGN novel mean", mean_sd([wt[f"TGN_seed{s}"]["novel"][0] for s in (1, 2, 3)])[0], 0.0235, 6e-4)
rt = panels[1][1]; check("review Local Recency recurring", rt["R-EdgeBank"]["recurring"][0], 0.9725); check("review TGN recurring mean", mean_sd([rt[f"TGN_seed{s}"]["recurring"][0] for s in (1, 3, 4)])[0], 0.5810)
check("review TGN novel mean", mean_sd([rt[f"TGN_seed{s}"]["novel"][0] for s in (1, 3, 4)])[0], 0.3823)
savefig(fig, "fig4_recurring_novel")

# ------------------------------------------------------------------ Fig. 5
# recency inside EdgeBank's own window (0.15), from the update-frequency test, batch of 200
uf = {r["update"]: r for r in rd("results/update_frequency/tgbl-wiki.csv")}
tf["recency_0.15"] = {"rho": "0.15"}; tfv["recency_0.15"] = float(uf["batch200"]["recency0.15"])
ab = [(f"EdgeBank\n(window, \u03c1={float(tf['tw_default_rho0.15']['rho']):.2f})", "tw_default_rho0.15"),
      (f"recency inside\nwindow (\u03c1={float(tf['recency_0.15']['rho']):.2f})", "recency_0.15"),
      ("Local Recency\n(no window)", "full_R-EdgeBank")]
print("Fig. 5 values"); check("recency inside window", tfv["recency_0.15"], 0.6733)
fig, ax = plt.subplots(figsize=(4.8, 3.5)); vals = [tfv[k] for _, k in ab]
ax.bar(range(3), vals, color=c3[0])
for i, v in enumerate(vals): note(ax, i, v, dy=3)
plotted += [("fig5", k, v) for (_, k), v in zip(ab, vals)]
ax.set_xticks(range(3)); ax.set_xticklabels([n for n, _ in ab]); ax.set_ylabel("Test MRR (tgbl-wiki)"); ax.set_ylim(0, 0.85)
savefig(fig, "fig5_ablation_wiki")

# ------------------------------------------------------------------ Fig. 6
sw = rd("results/sweep_val_wiki.csv"); rhos = sorted({float(r["rho"]) for r in sw})
best = lambda mode, a: max(float(r["val_mrr"]) for r in sw if r["mode"] == mode and float(r["rho"]) == a)
nowin = max(float(r["val_mrr"]) for r in sw if r["mode"] == "full")
print("Fig. 6 values"); check("val, no window", nowin, 0.7555); check("val, window peak", max(best("tw", a) for a in rhos), 0.5997)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(rhos, [best("tw", a) for a in rhos], marker="o", label="EdgeBank (window)")
ax.plot(rhos, [best("recency", a) for a in rhos], marker="s", label="recency inside window")
ax.axhline(nowin, ls="--", color="k", label=f"Local Recency (no window): {nowin:.4f}")
plotted += [("fig6", f"EdgeBank (window) rho={a}", best("tw", a)) for a in rhos] + [("fig6", f"recency rho={a}", best("recency", a)) for a in rhos] + [("fig6", "no window", nowin)]
ax.set_xlabel("window ratio \u03c1"); ax.set_ylabel("Validation MRR (tgbl-wiki)"); ax.legend(loc="center right")
savefig(fig, "fig6_sensitivity_wiki")

os.makedirs(f"{REPO}/results", exist_ok=True)
with open(f"{REPO}/results/figure_data.csv", "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["figure", "series", "value"]); w_.writerows([(a, b, round(c, 6)) for a, b, c in plotted])
print("figures written to", f"{REPO}/figures")
