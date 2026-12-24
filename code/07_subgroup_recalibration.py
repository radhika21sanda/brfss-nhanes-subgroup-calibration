"""
C2 - Step 7: can subgroup miscalibration of the transported MLP be repaired
with a small amount of local data?

Strategies (fitted on NHANES training folds, survey-weighted, evaluated on the
held-out fold; 5 repeats x 5-fold CV, out-of-fold predictions averaged):
  none           - BRFSS-trained MLP as is
  global_int     - one intercept update for everyone
  race_int       - a separate intercept per race/ethnicity group
  race_age_int   - a separate intercept per race x age-band cell
Per-group observed/expected (O/E) ratios and ECE with design-based bootstrap CIs.
"""
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.model_selection import StratifiedKFold

from c2_common import load, metrics, rao_wu_multipliers, RES, SEED

REPEATS = 5
N_BOOT = 500


def fit_int(lp, y, w):
    w = w / w.mean()
    a = 0.0
    for _ in range(50):
        q = expit(lp + a)
        step = np.sum(w * (y - q)) / np.sum(w * q * (1 - q))
        a += step
        if abs(step) < 1e-10:
            break
    return a


def age_band(age_grp):
    a = age_grp.astype(float)
    return np.where(a <= 5, "20-44", np.where(a <= 9, "45-64", "65+"))


def main():
    _, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    y, w = pred["y_nh"], pred["w_nh"]
    lp = logit(np.clip(pred["MLP_nhanes"], 1e-6, 1 - 1e-6))
    race = nh["race4"].values
    age = age_band(nh["age_grp"])
    cells = {"global_int": np.array(["all"] * len(y)),
             "race_int": race,
             "race_age_int": np.char.add(np.char.add(race.astype(str), "|"), age.astype(str))}

    oof = {k: np.zeros((REPEATS, len(y))) for k in cells}
    for r in range(REPEATS):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
        for tr, te in skf.split(lp, y):
            for name, g in cells.items():
                out = np.empty(len(te))
                for level in np.unique(g[te]):
                    mt = g[tr] == level
                    a = fit_int(lp[tr][mt], y[tr][mt], w[tr][mt]) if y[tr][mt].sum() >= 3 else 0.0
                    me = g[te] == level
                    out[me] = expit(lp[te][me] + a)
                oof[name][r, te] = out
    preds = {"none": expit(lp), **{k: v.mean(axis=0) for k, v in oof.items()}}

    rng = np.random.default_rng(SEED)
    reps = [rao_wu_multipliers(nh, rng) for _ in range(N_BOOT)]
    groups = {"all": np.array(["all"] * len(y)), "race": race, "age": age}
    rows = []
    for strat, p in preds.items():
        for gname, g in groups.items():
            for level in np.unique(g):
                m = g == level
                est = metrics(y[m], p[m], w=w[m])
                bs = []
                for r in reps:
                    k = m & (r > 0)
                    if y[k].sum() >= 5:
                        bs.append(metrics(y[k], p[k], w=(w * r)[k]))
                bs = pd.DataFrame(bs)
                rows.append({"strategy": strat, "group": gname, "level": level,
                             "n": int(m.sum()), **est,
                             "oe_lo": bs.oe.quantile(.025), "oe_hi": bs.oe.quantile(.975),
                             "ece_lo": bs.ece.quantile(.025), "ece_hi": bs.ece.quantile(.975)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "07_subgroup_recalibration_raowu.csv", index=False)
    print(df[["strategy", "group", "level", "n", "auroc", "oe", "oe_lo", "oe_hi", "ece"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
