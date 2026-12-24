"""
C2 revision: figures as SVG (vector) files for the paper.

  figA_subgroup_oe.svg      Stage 1: subgroup O/E in NHANES, Rao-Wu 95% CI   (from 09)
  figB_source_vs_target.svg Stage 2: O/E in BRFSS vs NHANES, and UR (the survey
                            difference), by group                 (from 10_decomposition_v2)
  figC_repair_curve.svg     Stage 3: subgroup calibration error (median and IQR)
                            and share of draws better than no update (from 11)
  figD_calibration.svg      Decile calibration, BRFSS test vs NHANES weighted (npz)
  fig0_design.svg           Study design diagram

Every figure is also saved as PDF (same name) for inclusion in LaTeX.

Each figure is drawn only if its input file exists.
Run from the C2_Calibrated_Fair_CVD folder:  python code/12_figures_svg.py
Output folder: results/figures_svg/
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from c2_common import RES

OUT = RES / "figures_svg"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8e5cd9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "svg.fonttype": "none",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.5})
W = 3.45
ORDER = [("race", "white", "White"), ("race", "black", "Black"),
         ("race", "hispanic", "Hispanic"), ("race", "other", "Other race"),
         ("age", "20-44", "Age 20-44"), ("age", "45-64", "Age 45-64"),
         ("age", "65+", "Age 65+"), ("sex", "female", "Female"), ("sex", "male", "Male")]


def save(fig, name):
    """Save the SVG (editable vector) and a PDF copy (for LaTeX)."""
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg", "and .pdf")


def fig_design():
    """Study design diagram (no data needed).

    The SVG keeps text editable, so each viewer draws it with its own serif
    font, which can be wider than matplotlib's. Every label is therefore
    shrunk until it fills at most 72% of its box width and 70% of its height.
    """
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.set_xlim(-0.2, 10.2); ax.set_ylim(0.6, 8.6); ax.axis("off")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    def fit(t, w, h, size):
        to_px = ax.transData.transform
        bw = to_px((w, 0))[0] - to_px((0, 0))[0]
        bh = to_px((0, h))[1] - to_px((0, 0))[1]
        while size > 4.0:
            t.set_fontsize(size)
            e = t.get_window_extent(renderer=rend)
            if e.width <= 0.72 * bw and e.height <= 0.70 * bh:
                break
            size -= 0.2

    labels = []

    def box(x, y, w, h, txt, col, size=6.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="white", ec=col, lw=1.2))
        t = ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                    color=INK, linespacing=1.3)
        fit(t, w, h, size)
        labels.append(t)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

    box(0.0, 7.0, 4.6, 1.4, "BRFSS 2024\n(telephone survey)\n452,464 adults", BLUE)
    box(5.4, 7.0, 4.6, 1.4, "NHANES 2017-2023\n(in-person survey)\n14,532 adults aged 20+", ORANGE)
    box(0.0, 4.6, 10.0, 1.6, "Same 15 predictors and CHD/MI outcome in both surveys\n"
        "MLP trained on BRFSS\napplied unchanged to NHANES", INK2)
    box(0.0, 1.9, 3.0, 1.9, "1. Audit\nsubgroup O/E\n(Rao-Wu CI)", BLUE)
    box(3.5, 1.9, 3.0, 1.9, "2. Diagnose\nmodel error vs\nsurvey difference", PURPLE)
    box(7.0, 1.9, 3.0, 1.9, "3. Repair\nwith n local\nadults", ORANGE)
    arrow(2.3, 7.0, 2.3, 6.2); arrow(7.7, 7.0, 7.7, 6.2)
    for x in (1.5, 5.0, 8.5):
        arrow(x, 4.6, x, 3.8)
    arrow(3.05, 2.85, 3.45, 2.85); arrow(6.55, 2.85, 6.95, 2.85)
    common = min(t.get_fontsize() for t in labels)   # one size for every box
    for t in labels:
        t.set_fontsize(common)
    q = ax.text(5.0, 1.0, "Does good aggregate calibration hide subgroup error,\n"
                "and how much local data repairs it?", ha="center", va="center",
                color=INK2, style="italic")
    fit(q, 10.0, 0.9, common)
    save(fig, "fig0_design")


def ref_line(ax):
    ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_a():
    f = RES / "09_subgroup_oe_raowu.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[d.model == "MLP"].set_index(["group", "level"])
    rows = [("all", "all", "All adults")] + ORDER
    fig, ax = plt.subplots(figsize=(W, 2.9))
    y = np.arange(len(rows))[::-1]
    for yi, (g, lv, lab) in zip(y, rows):
        r = d.loc[(g, lv)]
        sig = (r.oe_w_hi < 1) or (r.oe_w_lo > 1)
        col = ORANGE if sig else BLUE
        ax.errorbar(r.oe_w, yi, xerr=[[r.oe_w - r.oe_w_lo], [r.oe_w_hi - r.oe_w]],
                    fmt="o", color=col, ms=4, mec="white", mew=0.8, elinewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, _, lab in rows])
    ref_line(ax)
    ax.set_xlabel("Observed / expected in NHANES (95% CI)")
    save(fig, "figA_subgroup_oe")


def fig_b():
    """Left: O/E in BRFSS (model error) and NHANES. Right: UR, the survey difference.
    OE_NHANES = OE_BRFSS x UR exactly (all BRFSS quantities from the test set)."""
    f = RES / "10_decomposition_v2.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).set_index(["group", "level"])
    rows = ORDER
    y = np.arange(len(rows))[::-1].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(W + 1.6, 2.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for yi, (g, lv, _) in zip(y, rows):
        r = d.loc[(g, lv)]
        ax.errorbar(r.OE_B, yi + 0.15, xerr=[[r.OE_B - r.OE_B_lo], [r.OE_B_hi - r.OE_B]],
                    fmt="o", color=BLUE, ms=3.5, mec="white", mew=0.7, elinewidth=0.9,
                    label="O/E in BRFSS (model error)" if yi == y[0] else None)
        ax.errorbar(r.OE_N, yi - 0.15, xerr=[[r.OE_N - r.OE_N_lo], [r.OE_N_hi - r.OE_N]],
                    fmt="s", color=ORANGE, ms=3.5, mec="white", mew=0.7, elinewidth=0.9,
                    label="O/E in NHANES" if yi == y[0] else None)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, _, lab in rows])
    ref_line(ax)
    ax.set_xlabel("Observed / expected\n(95% CI)")
    ax = axes[1]
    for yi, (g, lv, _) in zip(y, rows):
        r = d.loc[(g, lv)]
        ax.errorbar(r.UR, yi, xerr=[[r.UR - r.UR_lo], [r.UR_hi - r.UR]],
                    fmt="D", color=PURPLE, ms=3.2, mec="white", mew=0.7, elinewidth=0.9,
                    label="UR (survey difference)" if yi == y[0] else None)
    ref_line(ax)
    ax.set_xlabel("Unexplained survey ratio\nUR (95% CI)")
    h, l = [], []
    for a_ in axes:
        hh, ll = a_.get_legend_handles_labels()
        h += hh; l += ll
    fig.tight_layout()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    save(fig, "figB_source_vs_target")


def fig_c():
    """Median subgroup calibration error with interquartile band over the 30 draws,
    and share of draws better than no update, by local sample size."""
    f = RES / "11_repair_summary.csv"
    fr = RES / "11_repair_raw.csv"
    if not f.exists() or not fr.exists():
        return
    s = pd.read_csv(f)
    s = s[s.n.astype(str) != "all"].copy()
    s["n"] = s.n.astype(int)
    raw = pd.read_csv(fr)
    raw = raw[raw.n.astype(str) != "all"].copy()
    raw["n"] = raw.n.astype(int)
    iqr = raw.groupby(["strategy", "n"]).sce.quantile([0.25, 0.5, 0.75]).unstack()
    base = s[s.strategy == "none"].sce.median()
    styles = [("global", INK2, "v", "Global"),
              ("age", AQUA, "^", "Age (race-free)"),
              ("race", PURPLE, "D", "Race"),
              ("race_age", ORANGE, "s", "Race x age"),
              ("race_age_shrunk", BLUE, "o", "Race x age, shrunk")]
    fig, axes = plt.subplots(1, 2, figsize=(W + 1.6, 2.5))
    for strat, col, mk, lab in styles:
        t = s[s.strategy == strat].sort_values("n")
        b = iqr.loc[strat].sort_index()
        axes[0].fill_between(b.index, b[0.25], b[0.75], color=col, alpha=0.12, lw=0)
        axes[0].plot(b.index, b[0.5], "-" + mk, color=col, ms=3.8, mec="white", mew=0.7, label=lab)
        axes[1].plot(t.n, t.share_beats_none, "-" + mk, color=col, ms=3.8, mec="white", mew=0.7)
    axes[0].axhline(base, color=INK2, lw=0.9, ls=(0, (3, 3)), label="No update")
    axes[0].set_ylabel("Subgroup calibration error\n(median, IQR band)", fontsize=8)
    axes[1].set_ylabel("Share of draws better\nthan no update", fontsize=8)
    axes[1].set_ylim(0, 1.02)
    ticks = sorted(s.n.unique())
    labels = [f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks]
    for ax in axes:
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.supxlabel("Local NHANES adults used for the update (n, log scale)", fontsize=8, y=0.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=7)
    save(fig, "figC_repair_curve")


def deciles(y, p, w):
    q = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
    return (np.array([np.average(p[idx == b], weights=w[idx == b]) for b in range(10)]),
            np.array([np.average(y[idx == b], weights=w[idx == b]) for b in range(10)]))


def fig_d():
    f = RES / "03_predictions.npz"
    if not f.exists():
        return
    d = np.load(f)
    fig, ax = plt.subplots(figsize=(W, 2.6))
    lim = 0.45
    ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=(0, (3, 3)))
    x, yv = deciles(d["y_test"], d["MLP_test"], np.ones(len(d["y_test"])))
    ax.plot(x, yv, "-o", color=BLUE, ms=4, mec="white", mew=1.0, label="BRFSS test")
    x, yv = deciles(d["y_nh"], d["MLP_nhanes"], d["w_nh"])
    ax.plot(x, yv, "-s", color=ORANGE, ms=4, mec="white", mew=1.0, label="NHANES (weighted)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed proportion")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(fig, "figD_calibration")


if __name__ == "__main__":
    fig_design(); fig_a(); fig_b(); fig_c(); fig_d()
