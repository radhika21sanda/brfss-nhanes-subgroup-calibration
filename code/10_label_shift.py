"""
C2 revision, Stage 2 (version 2): is the subgroup miscalibration in NHANES a model
error, or a difference between the two surveys?

Change from version 1 (reviewer point 1)
  Version 1 took P_B from all 452,464 BRFSS respondents but E_B and OE_B from the
  BRFSS test set, so OE_N = UR x OE_B did not hold. Now every BRFSS quantity uses
  the SAME rows (the held-out test set, 90,493 respondents) and the SAME weights
  (_LLCPWT), and every bootstrap replicate recomputes P_B, E_B and OE_B together.
  The identity is then exact:

      UR = PR / ER = (P_N / P_B) / (E_N / E_B) = OE_N / OE_B

  so OE_N = OE_B x UR. OE_B measures model error in the source survey, UR measures
  the survey difference at the same predictor values, and the two multiply.

For each subgroup g (race, age band, sex, race x age):
  BRFSS test set : P_B (weighted prevalence), E_B (weighted mean prediction), OE_B
  NHANES         : P_N, E_N, OE_N (survey-weighted)
  Ratios         : PR = P_N / P_B, ER = E_N / E_B, UR = PR / ER

Intervals
  NHANES: Rao-Wu bootstrap (m_h = n_h - 1), 1,000 replicates.
  BRFSS test set: weighted person-level bootstrap, 1,000 replicates.
  Replicate i of NHANES is paired with replicate i of BRFSS for PR, ER and UR.

Also writes the angina-only share of NHANES cases (unchanged from version 1).

Run from the C2_Calibrated_Fair_CVD folder:  python code/10_label_shift.py
Output: results/10_decomposition_v2.csv and results/10_angina_share.csv
(the old results/10_label_shift.csv is left as it is)
"""
import numpy as np
import pandas as pd

from c2_common import load, rao_wu_multipliers, RES, SEED, ROOT

N_REP = 1000
MODEL = "MLP"


def age_band(age_grp):
    a = pd.to_numeric(age_grp, errors="coerce").values
    return np.where(np.isnan(a), "missing",
                    np.where(a <= 5, "20-44", np.where(a <= 9, "45-64", "65+")))


def groups_of(df):
    race = df["race4"].astype(str).values
    age = age_band(df["age_grp"])
    sex = df["sex"].astype(str).values
    return {
        "all": np.array(["all"] * len(df)),
        "race": race,
        "age": age,
        "sex": sex,
        "race_x_age": np.char.add(np.char.add(race, " | "), age.astype(str)),
    }


def three(y, p, w):
    """Weighted prevalence, weighted mean prediction and O/E for one sample."""
    sw = np.sum(w)
    P = np.sum(w * y) / sw
    E = np.sum(w * p) / sw
    return P, E, P / E


def q(a, lo):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return np.quantile(a, 0.025 if lo else 0.975) if len(a) else np.nan


def angina_share(nh):
    """Share of NHANES positives that are angina-only, by group (weighted)."""
    parts = []
    for cycle, name in [("2017_2020", "P_MCQ.xpt"), ("2021_2023", "MCQ_L.xpt")]:
        m = pd.read_sas(ROOT / "data" / "nhanes" / cycle / name, format="xport")
        m = m[["SEQN", "MCQ160C", "MCQ160D", "MCQ160E"]].copy()
        m["cycle"] = cycle
        parts.append(m)
    mcq = pd.concat(parts, ignore_index=True)
    d = nh[["seqn", "cycle", "mi_chd", "weight"]].merge(
        mcq, left_on=["seqn", "cycle"], right_on=["SEQN", "cycle"], how="left")
    assert len(d) == len(nh)
    chd = d["MCQ160C"].round() == 1
    ang = d["MCQ160D"].round() == 1
    mi = d["MCQ160E"].round() == 1
    d["angina_only"] = (ang & ~chd & ~mi).astype(float)
    rows = []
    for gname, g in groups_of(nh).items():
        for level in sorted(np.unique(g)):
            m = (g == level) & (d["mi_chd"].values == 1)
            if m.sum() == 0:
                continue
            w = d["weight"].values[m]
            rows.append({"group": gname, "level": level, "cases": int(m.sum()),
                         "angina_only_cases": int(d["angina_only"].values[m].sum()),
                         "angina_only_share_w": np.sum(w * d["angina_only"].values[m]) / np.sum(w)})
    return pd.DataFrame(rows)


def main():
    br, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    test = pred["test_idx"]
    p_te = pred[f"{MODEL}_test"]
    y_te = pred["y_test"].astype(float)
    p_nh = pred[f"{MODEL}_nhanes"]
    y_nh = pred["y_nh"].astype(float)
    w_nh = pred["w_nh"]
    assert len(y_nh) == len(nh)
    assert np.array_equal(y_te, br["mi_chd"].values[test].astype(float))
    w_te = br["weight"].values[test]

    g_te = {k: v[test] for k, v in groups_of(br).items()}
    g_nh = groups_of(nh)

    rng = np.random.default_rng(SEED)
    reps_nh = [rao_wu_multipliers(nh, rng) for _ in range(N_REP)]
    rng_b = np.random.default_rng(SEED + 7)
    reps_br = [np.bincount(rng_b.integers(0, len(test), len(test)),
                           minlength=len(test)).astype(float) for _ in range(N_REP)]

    rows = []
    for gname in g_nh:
        for level in sorted(np.unique(g_nh[gname])):
            if level.endswith("missing"):
                continue
            mt = g_te[gname] == level
            mn = g_nh[gname] == level
            if mt.sum() == 0 or mn.sum() == 0:
                continue
            P_B, E_B, OE_B = three(y_te[mt], p_te[mt], w_te[mt])
            P_N, E_N, OE_N = three(y_nh[mn], p_nh[mn], w_nh[mn])
            PR, ER = P_N / P_B, E_N / E_B
            UR = PR / ER

            b = {k: [] for k in ["OE_B", "OE_N", "PR", "ER", "UR"]}
            for rb, rn in zip(reps_br, reps_nh):
                wb = (w_te * rb)[mt]
                wn = (w_nh * rn)[mn]
                if wb.sum() <= 0 or wn.sum() <= 0:
                    for k in b:
                        b[k].append(np.nan)
                    continue
                pb, eb, oeb = three(y_te[mt], p_te[mt], wb)
                pn, en, oen = three(y_nh[mn], p_nh[mn], wn)
                b["OE_B"].append(oeb)
                b["OE_N"].append(oen)
                b["PR"].append(pn / pb if pb > 0 else np.nan)
                b["ER"].append(en / eb)
                b["UR"].append((pn / pb) / (en / eb) if pb > 0 else np.nan)

            row = {"group": gname, "level": level,
                   "n_brfss_test": int(mt.sum()), "cases_brfss_test": int(y_te[mt].sum()),
                   "n_nhanes": int(mn.sum()), "cases_nhanes": int(y_nh[mn].sum()),
                   "P_B": P_B, "E_B": E_B, "P_N": P_N, "E_N": E_N}
            for k, v in [("OE_B", OE_B), ("OE_N", OE_N), ("PR", PR), ("ER", ER), ("UR", UR)]:
                row[k] = v
                row[k + "_lo"] = q(b[k], True)
                row[k + "_hi"] = q(b[k], False)
            row["identity_gap"] = OE_N - OE_B * UR      # should be ~1e-15
            row["small_cell"] = int(y_nh[mn].sum()) < 30 or int(y_te[mt].sum()) < 30
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "10_decomposition_v2.csv", index=False)
    angina_share(nh).to_csv(RES / "10_angina_share.csv", index=False)

    pd.set_option("display.width", 220)
    print("Largest |OE_N - OE_B x UR| over all groups:", float(out.identity_gap.abs().max()))
    show = out[out.group.isin(["all", "race", "age", "sex"])]
    cols = ["group", "level", "cases_brfss_test", "cases_nhanes",
            "OE_B", "OE_B_lo", "OE_B_hi", "P_B", "P_N", "PR", "PR_lo", "PR_hi",
            "ER", "UR", "UR_lo", "UR_hi", "OE_N", "OE_N_lo", "OE_N_hi"]
    print(show[cols].round(3).to_string(index=False))
    print()
    print(out[out.group == "race_x_age"][["level", "cases_brfss_test", "cases_nhanes", "OE_B",
          "OE_B_lo", "OE_B_hi", "UR", "UR_lo", "UR_hi", "OE_N"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
