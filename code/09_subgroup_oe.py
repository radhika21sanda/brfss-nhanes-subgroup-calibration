"""
C2 revision, Stage 1, item 2: observed/expected (O/E) ratios with 95% CIs
in NHANES for the BRFSS-trained models, by race, age band, sex and race x age.

O/E = weighted observed cases / weighted sum of predicted probabilities.
O/E below 1 means the model predicts more cases than were observed.
Intervals use the Rao-Wu rescaling bootstrap (m_h = n_h - 1), 1,000 replicates.

Needs results/03_predictions.npz, written by 03_train_external.py.
Run from the C2_Calibrated_Fair_CVD folder:  python code/09_subgroup_oe.py
Output: results/09_subgroup_oe_raowu.csv
"""
import numpy as np
import pandas as pd

from c2_common import load, rao_wu_multipliers, psu_per_stratum, RES, SEED

N_BOOT = 1000
MODELS = ["MLP", "LR", "GBT"]


def age_band(age_grp):
    a = age_grp.astype(float)
    return np.where(a <= 5, "20-44", np.where(a <= 9, "45-64", "65+"))


def oe(y, p, w):
    return np.sum(w * y) / np.sum(w * p)


def main():
    _, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    y = pred["y_nh"].astype(float)
    w = pred["w_nh"]
    assert len(y) == len(nh), "03_predictions.npz does not match nhanes_clean.csv"

    print("PSUs per stratum (count of strata):", psu_per_stratum(nh).to_dict())

    race = nh["race4"].values.astype(str)
    age = age_band(nh["age_grp"])
    sex = nh["sex"].values.astype(str)
    groups = {
        "all": np.array(["all"] * len(y)),
        "race": race,
        "age": age,
        "sex": sex,
        "race_x_age": np.char.add(np.char.add(race, " | "), age.astype(str)),
    }

    rng = np.random.default_rng(SEED)
    reps = [rao_wu_multipliers(nh, rng) for _ in range(N_BOOT)]

    rows = []
    for model in MODELS:
        p = pred[f"{model}_nhanes"]
        for gname, g in groups.items():
            for level in sorted(np.unique(g)):
                m = g == level
                est_w = oe(y[m], p[m], w[m])
                est_u = oe(y[m], p[m], np.ones(m.sum()))
                bs = np.array([oe(y[m], p[m], (w * r)[m]) for r in reps
                               if (w * r)[m].sum() > 0])
                rows.append({
                    "model": model, "group": gname, "level": level,
                    "n": int(m.sum()), "cases": int(y[m].sum()),
                    "obs_prev_w": np.average(y[m], weights=w[m]),
                    "mean_pred_w": np.average(p[m], weights=w[m]),
                    "oe_w": est_w,
                    "oe_w_lo": np.quantile(bs, 0.025),
                    "oe_w_hi": np.quantile(bs, 0.975),
                    "oe_unweighted": est_u,
                    "n_reps_used": len(bs),
                    "small_cell": int(y[m].sum()) < 30,
                })
    out = pd.DataFrame(rows)
    out.to_csv(RES / "09_subgroup_oe_raowu.csv", index=False)
    show = out[out.model == "MLP"][["group", "level", "n", "cases", "oe_w",
                                     "oe_w_lo", "oe_w_hi", "oe_unweighted", "small_cell"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
