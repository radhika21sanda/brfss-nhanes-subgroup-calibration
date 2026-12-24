"""
C2 revision, Stage 3: how much local NHANES data is needed to repair subgroup
calibration of the transported BRFSS MLP, and which repair works best?

Repair strategies (all keep the MLP and only shift its log-odds, so the
ranking within each group is unchanged):
  none            MLP as transported
  global          one intercept for everyone
  age             one intercept per age band (20-44, 45-64, 65+)   [race-free]
  race            one intercept per race group
  race_age        one intercept per race x age cell (12 cells)
  race_age_shrunk race x age intercepts shrunk towards the global intercept
                  by empirical Bayes (DerSimonian-Laird between-cell variance);
                  small cells borrow strength, large cells keep their own value

Design: 5-fold cross-validation on NHANES. For each local sample size n, a
simple random sample of n adults is drawn from the 4 training folds and used to
fit the intercepts (survey-weighted). The held-out fold is predicted. Doing this
for all 5 folds gives one out-of-fold prediction for every adult, so each draw
is scored on the full NHANES sample with survey weights. 30 draws per n.

Scores per draw (survey-weighted):
  oe_<group>  O/E for all, 4 race groups and 3 age bands
  sce         subgroup calibration error = mean |log O/E| over the 7 groups
  max_dev     largest |log O/E| over the 7 groups
  ece, auroc, brier
  beats_none  1 if sce is lower than the sce of the unmodified MLP

Run from the C2_Calibrated_Fair_CVD folder:  python code/11_subgroup_repair.py
Needs results/03_predictions.npz. Output: results/11_repair_raw.csv and
results/11_repair_summary.csv
"""
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

from c2_common import load, ece, RES, SEED

SIZES = [250, 500, 1000, 2000, 4000, 8000]
DRAWS = 30
STRATEGIES = ["none", "global", "age", "race", "race_age", "race_age_shrunk"]
RACES = ["black", "hispanic", "other", "white"]
AGES = ["20-44", "45-64", "65+"]


def age_band(age_grp):
    a = pd.to_numeric(age_grp, errors="coerce").values
    return np.where(a <= 5, "20-44", np.where(a <= 9, "45-64", "65+"))


def fit_int(lp, y, w):
    """Survey-weighted intercept with log-odds offset; returns (a, variance)."""
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.inf
    w = w / w.mean()
    a = 0.0
    for _ in range(100):
        q = expit(lp + a)
        h = np.sum(w * q * (1 - q))
        step = np.sum(w * (y - q)) / h
        a += step
        if abs(step) < 1e-10:
            break
    q = expit(lp + a)
    return a, 1.0 / np.sum(w * q * (1 - q))


def group_intercepts(lp, y, w, g, a_global, min_cases=3):
    out = {}
    for level in np.unique(g):
        m = g == level
        a, v = fit_int(lp[m], y[m], w[m]) if y[m].sum() >= min_cases else (np.nan, np.inf)
        out[level] = (a, v)
    return {k: (a if np.isfinite(a) else a_global) for k, (a, v) in out.items()}, out


def shrunk_intercepts(lp, y, w, g, a_global):
    _, raw = group_intercepts(lp, y, w, g, a_global)
    keys = [k for k, (a, v) in raw.items() if np.isfinite(a) and np.isfinite(v)]
    if len(keys) < 3:
        return {k: a_global for k in raw}
    a = np.array([raw[k][0] for k in keys])
    v = np.array([raw[k][1] for k in keys])
    wi = 1 / v
    mu = np.sum(wi * a) / np.sum(wi)
    Q = np.sum(wi * (a - mu) ** 2)
    tau2 = max(0.0, (Q - (len(a) - 1)) / (np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)))
    out = {}
    for k, (ak, vk) in raw.items():
        if np.isfinite(ak) and np.isfinite(vk):
            b = tau2 / (tau2 + vk) if tau2 > 0 else 0.0
            out[k] = a_global + b * (ak - a_global)
        else:
            out[k] = a_global
    return out


def fit_strategy(name, lp, y, w, race, age, cell):
    """Return a function that maps held-out (lp, race, age, cell) to shifted lp."""
    if name == "none":
        return lambda lp_, r_, a_, c_: lp_
    a_g, _ = fit_int(lp, y, w)
    a_g = 0.0 if not np.isfinite(a_g) else a_g
    if name == "global":
        return lambda lp_, r_, a_, c_: lp_ + a_g
    if name == "age":
        d, _ = group_intercepts(lp, y, w, age, a_g)
        return lambda lp_, r_, a_, c_: lp_ + np.array([d.get(x, a_g) for x in a_])
    if name == "race":
        d, _ = group_intercepts(lp, y, w, race, a_g)
        return lambda lp_, r_, a_, c_: lp_ + np.array([d.get(x, a_g) for x in r_])
    if name == "race_age":
        d, _ = group_intercepts(lp, y, w, cell, a_g)
        return lambda lp_, r_, a_, c_: lp_ + np.array([d.get(x, a_g) for x in c_])
    if name == "race_age_shrunk":
        d = shrunk_intercepts(lp, y, w, cell, a_g)
        return lambda lp_, r_, a_, c_: lp_ + np.array([d.get(x, a_g) for x in c_])
    raise ValueError(name)


def score(y, p, w, race, age):
    row = {"auroc": roc_auc_score(y, p, sample_weight=w),
           "brier": brier_score_loss(y, p, sample_weight=w),
           "ece": ece(y, p, w),
           "oe_all": np.sum(w * y) / np.sum(w * p)}
    devs = []
    for lab, g, levels in [("race", race, RACES), ("age", age, AGES)]:
        for lv in levels:
            m = g == lv
            oe = np.sum(w[m] * y[m]) / np.sum(w[m] * p[m])
            row[f"oe_{lv}"] = oe
            devs.append(abs(np.log(oe)))
    row["sce"] = float(np.mean(devs))
    row["max_dev"] = float(np.max(devs))
    return row


def main():
    _, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    y = pred["y_nh"].astype(float)
    w = pred["w_nh"]
    lp = logit(np.clip(pred["MLP_nhanes"], 1e-6, 1 - 1e-6))
    race = nh["race4"].astype(str).values
    age = age_band(nh["age_grp"])
    cell = np.char.add(np.char.add(race, "|"), age.astype(str))

    base = score(y, expit(lp), w, race, age)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(lp, y))
    rng = np.random.default_rng(SEED)
    sizes = SIZES + ["all"]

    rows = []
    for n in sizes:
        for d in range(DRAWS if n != "all" else 1):
            # one local sample per training fold, shared by all strategies
            subs = []
            for tr, te in folds:
                subs.append(tr if n == "all" else rng.choice(tr, size=n, replace=False))
            for strat in STRATEGIES:
                oof = np.empty(len(y))
                for (tr, te), sub in zip(folds, subs):
                    f = fit_strategy(strat, lp[sub], y[sub], w[sub],
                                     race[sub], age[sub], cell[sub])
                    oof[te] = expit(f(lp[te], race[te], age[te], cell[te]))
                r = score(y, oof, w, race, age)
                r.update({"strategy": strat, "n": n, "draw": d,
                          "beats_none": int(r["sce"] < base["sce"])})
                rows.append(r)
        print("n =", n, "done", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RES / "11_repair_raw.csv", index=False)
    metrics = ["sce", "max_dev", "ece", "auroc", "brier", "oe_all"] + \
              [f"oe_{x}" for x in RACES + AGES]
    summ = []
    for (s, n), g in raw.groupby(["strategy", "n"], sort=False):
        row = {"strategy": s, "n": n, "draws": len(g),
               "share_beats_none": g["beats_none"].mean()}
        for k in metrics:
            row[k] = g[k].median()
            row[k + "_lo"] = g[k].quantile(0.025)
            row[k + "_hi"] = g[k].quantile(0.975)
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "11_repair_summary.csv", index=False)

    print("\nUnmodified MLP on NHANES: sce = %.3f, max_dev = %.3f" % (base["sce"], base["max_dev"]))
    pd.set_option("display.width", 220)
    show = summ[["strategy", "n", "share_beats_none", "sce", "sce_lo", "sce_hi",
                 "max_dev", "auroc", "oe_black", "oe_hispanic", "oe_20-44"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
