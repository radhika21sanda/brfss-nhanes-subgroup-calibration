"""
C2 - Step 5 (within NHANES): (a) what do measured biomarkers add to the 15
survey predictors, and (b) does adding them reduce reliance on the
reverse-causation-prone predictors identified in C1 (general health,
employment, stroke), compared with a placebo removal (sex, smoking, marital)?

Five repeats of stratified 5-fold CV; out-of-fold predictions averaged over
repeats; paired bootstrap (1,000) for differences. LR and MLP.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from c2_common import load, preprocessor, CAT, NUM, SHARED, BIO, S1, P1, RES, SEED

REPEATS = 5
N_BOOT = 1000


def configs():
    a = SHARED
    b = SHARED + BIO
    drop = lambda cols, s: [c for c in cols if c not in s]
    return {
        "A_survey": a, "A_minus_S1": drop(a, S1), "A_minus_P1": drop(a, P1),
        "B_survey_bio": b, "B_minus_S1": drop(b, S1), "B_minus_P1": drop(b, P1),
        "C_bio_only": ["age_grp", "sex"] + BIO,
    }


def make(model):
    if model == "LR":
        return LogisticRegression(C=1.0, max_iter=3000)
    return MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, batch_size=256,
                         max_iter=200, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=10, random_state=SEED)


def main():
    _, nh = load()
    y = nh["mi_chd"].astype(int).values
    oof = {}
    for model in ["LR", "MLP"]:
        for name, cols in configs().items():
            cat = [c for c in cols if c in CAT]
            num = [c for c in cols if c not in CAT]
            P = np.zeros((REPEATS, len(y)))
            for r in range(REPEATS):
                skf = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
                for tr, te in skf.split(nh, y):
                    pre = preprocessor(cat, num).fit(nh.iloc[tr][cols])
                    m = make(model).fit(pre.transform(nh.iloc[tr][cols]), y[tr])
                    P[r, te] = m.predict_proba(pre.transform(nh.iloc[te][cols]))[:, 1]
            oof[(model, name)] = P.mean(axis=0)
            print(model, name, round(roc_auc_score(y, oof[(model, name)]), 4),
                  round(average_precision_score(y, oof[(model, name)]), 4), flush=True)

    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]

    def stat(p, idx):
        return (roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx]),
                brier_score_loss(y[idx], p[idx]))

    rows = []
    for (model, name), p in oof.items():
        est = stat(p, np.arange(len(y)))
        bs = np.array([stat(p, b) for b in boots])
        rows.append({"model": model, "config": name,
                     "auroc": est[0], "auroc_lo": np.quantile(bs[:, 0], .025), "auroc_hi": np.quantile(bs[:, 0], .975),
                     "prauc": est[1], "prauc_lo": np.quantile(bs[:, 1], .025), "prauc_hi": np.quantile(bs[:, 1], .975),
                     "brier": est[2]})
    pd.DataFrame(rows).to_csv(RES / "05_configs.csv", index=False)

    # paired differences
    comps = [("B_survey_bio", "A_survey", "biomarker gain"),
             ("A_minus_S1", "A_survey", "S1 loss without biomarkers"),
             ("B_minus_S1", "B_survey_bio", "S1 loss with biomarkers"),
             ("A_minus_P1", "A_survey", "placebo loss without biomarkers"),
             ("B_minus_P1", "B_survey_bio", "placebo loss with biomarkers")]
    drows = []
    for model in ["LR", "MLP"]:
        for x, ref, label in comps:
            px, pr = oof[(model, x)], oof[(model, ref)]
            d0 = np.subtract(stat(px, np.arange(len(y)))[:2], stat(pr, np.arange(len(y)))[:2])
            ds = np.array([np.subtract(stat(px, b)[:2], stat(pr, b)[:2]) for b in boots])
            drows.append({"model": model, "comparison": label, "d_auroc": d0[0],
                          "d_auroc_lo": np.quantile(ds[:, 0], .025), "d_auroc_hi": np.quantile(ds[:, 0], .975),
                          "d_prauc": d0[1], "d_prauc_lo": np.quantile(ds[:, 1], .025),
                          "d_prauc_hi": np.quantile(ds[:, 1], .975)})
        # difference-in-differences: does the S1 loss shrink once biomarkers are present?
        a, a1, b, b1 = (oof[(model, k)] for k in ["A_survey", "A_minus_S1", "B_survey_bio", "B_minus_S1"])
        def did(idx):
            sa, sa1, sb, sb1 = (stat(p, idx)[1] for p in (a, a1, b, b1))
            return (sb1 - sb) - (sa1 - sa)
        d0 = did(np.arange(len(y)))
        ds = np.array([did(bi) for bi in boots])
        drows.append({"model": model, "comparison": "S1 loss change (with - without biomarkers), PR-AUC",
                      "d_prauc": d0, "d_prauc_lo": np.quantile(ds, .025), "d_prauc_hi": np.quantile(ds, .975)})
    out = pd.DataFrame(drows)
    out.to_csv(RES / "05_differences.csv", index=False)
    print(out.round(4).to_string())
    np.savez_compressed(RES / "05_oof.npz", y=y, **{f"{m}_{n}": p for (m, n), p in oof.items()})


if __name__ == "__main__":
    main()
