"""Figures for the final report (reads result files only).
  .venv/bin/python final_report/make_figures.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"T": "#257de0", "B": "#f47230"}          # reference palette slots 1-2
MK = {"T": "o", "B": "s"}
NAME = {"T": "T cells", "B": "B cells"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

c = pd.read_csv("results/nominate/calibration.tsv", sep="\t")
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for lib in ("T", "B"):
    d = c[c.exp == f"single_{lib}_k7_borzoi"].sort_values("top_pct", ascending=False)
    x = range(len(d))
    ax.plot(x, 100 * d.emvar_rate, color=COL[lib], lw=2, marker=MK[lib], ms=5,
            markeredgecolor="white", markeredgewidth=1, label=NAME[lib])
    base = 100 * d.base_rate.iloc[0]
    ax.axhline(base, color=COL[lib], lw=1, ls=(0, (3, 2)))
    ax.text(len(d) - 1 + 0.08, 100 * d.emvar_rate.iloc[-1], f"{NAME[lib]} {100*d.emvar_rate.iloc[-1]:.0f}%",
            color=INK, va="center", fontsize=7)
bt, bb = (100 * c[c.exp == f"single_{l}_k7_borzoi"].base_rate.iloc[0] for l in ("T", "B"))
ax.text(3.85, bt + 1.0, f"dashed: base rates (T {bt:.1f}%, B {bb:.1f}%)", color=INK2, fontsize=6.5, ha="right")
ax.set_xticks(range(4)); ax.set_xticklabels(["top 10%", "top 5%", "top 2%", "top 1%"])
ax.set_ylabel("emVars among these (%)")
ax.set_xlim(-0.2, 3.9); ax.set_ylim(0, 36)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=7)
fig.tight_layout()
fig.savefig("final_report/figures/calibration.pdf"); fig.savefig("final_report/figures/calibration.png", dpi=200)
print("wrote figures/calibration")


# ---- Figure 2: skew rho, cross-validation vs lockbox (needs results/lockbox_eval/final_summary.tsv) ----
import os
if os.path.exists("results/lockbox_eval/final_summary.tsv"):
    cv = pd.read_csv("results/FINAL_summary_all.tsv", sep="\t")
    lb = pd.read_csv("results/lockbox_eval/final_summary.tsv", sep="\t")
    ROWS = [("CNN from scratch", "single_{L}_scratch_cnn"), ("CNN + lentiMPRA", "single_{L}_lenti_cnn"),
            ("Selected CNN", "single_{L}_srch_k7_deep6"), ("+ Borzoi features", "single_{L}_k7_borzoi"),
            ("50/50 avg. with ChromBPNet", "ens_{L}_k7_cbpzs"), ("ChromBPNet zero-shot", "zs_chrombpnet_genomic_select"),
            ("AlphaGenome zero-shot", "zs_alphagenome_atlas_genomic_select"), ("Borzoi zero-shot", "zs_borzoi_genomic_select")]
    CV_C, LB_C = "#257de0", "#f47230"
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, L in zip(axes, ("B", "T")):
        for i, (name, e) in enumerate(ROWS):
            e = e.format(L=L)
            a = cv[(cv.exp == e) & (cv.study == L)].iloc[0]
            b = lb[(lb.exp == e) & (lb.study == L)].iloc[0]
            y = len(ROWS) - 1 - i
            ax.errorbar(a.skew_rho, y + 0.15, xerr=[[a.skew_rho - a.rho_lo], [a.rho_hi - a.skew_rho]], fmt="o",
                        color=CV_C, ms=4.5, lw=1.2, capsize=0, label="cross-validation" if i == 0 else None)
            ax.errorbar(b.skew_rho, y - 0.15, xerr=[[b.skew_rho - b.skew_rho_lo], [b.skew_rho_hi - b.skew_rho]], fmt="s",
                        color=LB_C, ms=4.5, lw=1.2, capsize=0, label="lockbox" if i == 0 else None)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS][::-1])
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(NAME[L], fontsize=8, color=INK)
        ax.set_xlabel(r"skew Spearman $\rho$ (95% CI)")
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("final_report/figures/cv_vs_lockbox.pdf"); fig.savefig("final_report/figures/cv_vs_lockbox.png", dpi=200)
    print("wrote figures/cv_vs_lockbox")
