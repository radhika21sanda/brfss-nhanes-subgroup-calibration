"""C2 - Step 8: figures for the paper (PDF + PNG, IEEE single-column width)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from c2_common import RES, FIG

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.5})
W = 3.45


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(W, 2.55))
    ax.set_xlim(-0.2, 10.2); ax.set_ylim(0, 7.2); ax.axis("off")
    def box(x, y, w, h, txt, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="white", ec=color, lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.9, color=INK)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    box(0.0, 5.6, 4.7, 1.4, "BRFSS 2024 (self-report)\n452,464 respondents", BLUE)
    box(5.3, 5.6, 4.7, 1.4, "NHANES 2017-2023 (examined)\n14,532 adults aged 20+", ORANGE)
    box(0.0, 3.5, 10.0, 1.4, "Harmonise 15 shared survey predictors and the CHD/MI outcome;\n"
        "NHANES adds measured SBP, DBP, lipids, HbA1c, waist", INK2)
    box(0.0, 1.0, 4.7, 1.8, "Train LR, GBT, MLP\n(64/16/20 split, no class\nweighting) -> internal test", BLUE)
    box(5.3, 1.0, 4.7, 1.8, "External test, survey-weighted,\ndesign-based bootstrap;\nrecalibration, subgroups,\nbiomarkers, proxy audit", ORANGE)
    arrow(2.35, 5.6, 2.35, 4.9); arrow(7.65, 5.6, 7.65, 4.9)
    arrow(2.35, 3.5, 2.35, 2.8); arrow(7.65, 3.5, 7.65, 2.8)
    arrow(4.75, 1.9, 5.25, 1.9)
    ax.text(5.0, 0.35, "frozen BRFSS model applied to NHANES", ha="center", fontsize=6.2, color=INK2)
    save(fig, "fig1_pipeline")


def deciles(y, p, w):
    q = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
    mp, oy = [], []
    for b in range(10):
        m = idx == b
        mp.append(np.average(p[m], weights=w[m])); oy.append(np.average(y[m], weights=w[m]))
    return np.array(mp), np.array(oy)


def fig_calibration():
    d = np.load(RES / "03_predictions.npz")
    fig, ax = plt.subplots(figsize=(W, 2.6))
    lim = 0.45
    ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=(0, (3, 3)))
    x, yv = deciles(d["y_test"], d["MLP_test"], np.ones(len(d["y_test"])))
    ax.plot(x, yv, "-o", color=BLUE, ms=4, mec="white", mew=1.0, label="BRFSS test")
    x, yv = deciles(d["y_nh"], d["MLP_nhanes"], d["w_nh"])
    ax.plot(x, yv, "-s", color=ORANGE, ms=4, mec="white", mew=1.0,
            label="NHANES (weighted)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed proportion")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(fig, "fig2_calibration")


def fig_subgroups():
    df = pd.read_csv(RES / "07_subgroup_recalibration.csv")
    order = [("race", "white"), ("race", "black"), ("race", "hispanic"), ("race", "other"),
             ("age", "20-44"), ("age", "45-64"), ("age", "65+")]
    labels = ["White", "Black", "Hispanic", "Other race", "Age 20-44", "Age 45-64", "Age 65+"]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    ypos = np.arange(len(order))[::-1].astype(float)
    for strat, col, off, mk, lab in [("none", ORANGE, 0.15, "o", "Transported MLP"),
                                     ("race_age_int", BLUE, -0.15, "s",
                                      "After race x age intercept update")]:
        s = df[df.strategy == strat].set_index(["group", "level"])
        r = [s.loc[k] for k in order]
        oe = np.array([v.oe for v in r]); lo = np.array([v.oe_lo for v in r]); hi = np.array([v.oe_hi for v in r])
        ax.errorbar(oe, ypos + off, xerr=[oe - lo, hi - oe], fmt=mk, color=col, ms=4,
                    mec="white", mew=0.8, elinewidth=1.0, capsize=0, label=lab)
    ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(ypos); ax.set_yticklabels(labels)
    ax.set_xlabel("Observed / expected cases (survey-weighted, 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    save(fig, "fig3_subgroups")


def fig_learning():
    s = pd.read_csv(RES / "04_recalibration_summary.csv")
    s = s[s.model == "MLP"]
    base = s[s.strategy == "none"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(W + 0.2, 2.0))
    for ax, k, lab in [(axes[0], "ece", "ECE"), (axes[1], "auroc", "AUROC")]:
        ax.axhline(base[f"{k}_mean"], color=INK2, lw=0.9, ls=(0, (3, 3)))
        for strat, col, mk, name in [("intercept", BLUE, "o", "Intercept update"),
                                     ("logistic", AQUA, "^", "Logistic update"),
                                     ("refit_lr", ORANGE, "s", "Local LR refit")]:
            t = s[s.strategy == strat].sort_values("n")
            ax.plot(t.n, t[f"{k}_mean"], "-" + mk, color=col, ms=3.5, mec="white", mew=0.7, label=name)
        ax.set_xscale("log")
        ax.set_ylabel(lab); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].text(110, base["ece_mean"], "no update", va="bottom", fontsize=6.3, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=6.6)
    fig.supxlabel("Local NHANES adults used for updating (n, log scale)", fontsize=8, y=0.04)
    fig.tight_layout()
    save(fig, "fig4_learning_curve")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_pipeline(); fig_calibration(); fig_subgroups(); fig_learning()
    print("figures written")
