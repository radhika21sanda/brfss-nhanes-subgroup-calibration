"""
C2 - Step 6: subgroup calibration and fairness of the BRFSS-trained MLP on
NHANES (external), survey-weighted with design-based bootstrap CIs.

Groups: race/ethnicity, sex, age band, income-to-poverty ratio (PIR; NHANES only).
Thresholds: (i) one global threshold from BRFSS validation; (ii) group-specific
thresholds chosen on BRFSS validation (race, sex, age; PIR has no BRFSS analogue).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from c2_common import load, metrics, best_f1_threshold, rao_wu_multipliers, RES, SEED

N_BOOT = 500


def age_band(age_grp):
    a = age_grp.astype(float)
    return np.where(a <= 5, "20-44", np.where(a <= 9, "45-64", "65+"))


def main():
    br, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    model = "MLP"
    p_nh = pred[f"{model}_nhanes"]
    y_nh = pred["y_nh"]
    w_nh = pred["w_nh"]
    va = pred["val_idx"]
    p_va = pred[f"{model}_val"]
    y_va = pred["y_val"]
    t_glob = best_f1_threshold(y_va, p_va)

    bv = br.iloc[va].reset_index(drop=True)
    groups_br = {"race": bv["race4"].values, "sex": bv["sex"].values,
                 "age": age_band(bv["age_grp"])}
    pir = nh["pir"].values
    groups_nh = {"race": nh["race4"].values, "sex": nh["sex"].values,
                 "age": age_band(nh["age_grp"]),
                 "pir": np.where(np.isnan(pir), "missing",
                                 np.where(pir < 1.3, "<1.3",
                                          np.where(pir < 3.5, "1.3-3.49", ">=3.5")))}

    rng = np.random.default_rng(SEED)
    reps = [rao_wu_multipliers(nh, rng) for _ in range(N_BOOT)]
    rows = []
    for gname, gvals in groups_nh.items():
        for level in sorted(set(gvals)):
            if level == "missing":
                continue
            mask = gvals == level
            t_grp = None
            if gname in groups_br:
                mb = groups_br[gname] == level
                t_grp = best_f1_threshold(y_va[mb], p_va[mb])
            est = metrics(y_nh[mask], p_nh[mask], t_glob, w_nh[mask])
            row = {"group": gname, "level": level, "n": int(mask.sum()),
                   "cases": int(y_nh[mask].sum()), "t_global": t_glob, "t_group": t_grp}
            row.update(est)
            if t_grp is not None:
                eg = metrics(y_nh[mask], p_nh[mask], t_grp, w_nh[mask])
                row.update({"recall_grp": eg["recall"], "precision_grp": eg["precision"],
                            "f1_grp": eg["f1"]})
            bs = []
            for r in reps:
                k = mask & (r > 0)
                if y_nh[k].sum() < 5:
                    continue
                bs.append(metrics(y_nh[k], p_nh[k], t_glob, (w_nh * r)[k]))
            bs = pd.DataFrame(bs)
            for k in ["auroc", "ece", "oe", "cal_int", "recall"]:
                row[k + "_lo"] = bs[k].quantile(0.025)
                row[k + "_hi"] = bs[k].quantile(0.975)
            rows.append(row)
            print(gname, level, {k: round(row[k], 3) for k in ["auroc", "ece", "oe", "recall"]},
                  "grp-thr recall", round(row.get("recall_grp", np.nan), 3), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "06_fairness_raowu.csv", index=False)

    # recall gap (max - min across levels) per grouping, global vs group thresholds
    gaps = []
    for gname in groups_nh:
        g = out[out.group == gname]
        rec = {"group": gname, "recall_gap_global": g.recall.max() - g.recall.min(),
               "oe_range": f"{g.oe.min():.2f}-{g.oe.max():.2f}",
               "auroc_range": f"{g.auroc.min():.3f}-{g.auroc.max():.3f}"}
        if "recall_grp" in g and g.recall_grp.notna().all():
            rec["recall_gap_group_thr"] = g.recall_grp.max() - g.recall_grp.min()
        gaps.append(rec)
    pd.DataFrame(gaps).to_csv(RES / "06_fairness_gaps_raowu.csv", index=False)
    print(pd.DataFrame(gaps).to_string())


if __name__ == "__main__":
    main()
