"""
C2 - Step 4: how much local NHANES data is needed to update the BRFSS-trained
models for the new population?

Compared strategies (fitted on n NHANES adults, evaluated on held-out NHANES):
  none          - BRFSS model as is
  intercept     - recalibration-in-the-large (logit p as offset, new intercept)
  logistic      - intercept + slope recalibration
  refit_lr      - new logistic regression fitted from scratch on the n adults
Repeated stratified 5-fold CV; training subsets of size n drawn from the 4
training folds (20 draws per n). Metrics are survey-weighted on the test fold.
"""
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from c2_common import load, preprocessor, metrics, CAT, NUM, SHARED, RES, SEED

SIZES = [100, 250, 500, 1000, 2000, 5000]
DRAWS = 20


def main():
    _, nh = load()
    pred = np.load(RES / "03_predictions.npz")
    y = pred["y_nh"]
    w = pred["w_nh"]
    rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    for model in ["MLP", "LR"]:
        p = np.clip(pred[f"{model}_nhanes"], 1e-6, 1 - 1e-6)
        lp = logit(p)
        for fold, (tr, te) in enumerate(skf.split(lp, y)):
            base = metrics(y[te], p[te], w=w[te])
            rows.append({"model": model, "fold": fold, "n": 0, "draw": 0,
                         "strategy": "none", **base})
            for n in SIZES:
                for d in range(DRAWS):
                    sub = rng.choice(tr, size=n, replace=False)
                    if y[sub].sum() < 3:
                        continue
                    ww = w[sub] / w[sub].mean()
                    # intercept-only update
                    a = 0.0
                    for _ in range(50):
                        q = expit(lp[sub] + a)
                        step = np.sum(ww * (y[sub] - q)) / np.sum(ww * q * (1 - q))
                        a += step
                        if abs(step) < 1e-10:
                            break
                    p_int = expit(lp[te] + a)
                    # logistic (intercept + slope) update
                    m = LogisticRegression(C=1e6, max_iter=1000).fit(
                        lp[sub].reshape(-1, 1), y[sub], sample_weight=ww)
                    p_log = m.predict_proba(lp[te].reshape(-1, 1))[:, 1]
                    # refit from scratch on the n adults
                    pre = preprocessor(CAT, NUM).fit(nh.iloc[sub][SHARED])
                    r = LogisticRegression(C=1.0, max_iter=2000).fit(
                        pre.transform(nh.iloc[sub][SHARED]), y[sub], sample_weight=ww)
                    p_ref = r.predict_proba(pre.transform(nh.iloc[te][SHARED]))[:, 1]
                    for name, pp in [("intercept", p_int), ("logistic", p_log),
                                     ("refit_lr", p_ref)]:
                        rows.append({"model": model, "fold": fold, "n": n, "draw": d,
                                     "strategy": name, **metrics(y[te], pp, w=w[te])})
            print(model, "fold", fold, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "04_recalibration_raw.csv", index=False)
    summ = (df.groupby(["model", "strategy", "n"])
              [["auroc", "prauc", "brier", "ece", "cal_int", "cal_slope", "oe"]]
              .agg(["mean", lambda s: s.quantile(0.025), lambda s: s.quantile(0.975)]))
    summ.columns = [f"{a}_{'mean' if b == 'mean' else ('lo' if b == '<lambda_0>' else 'hi')}"
                    for a, b in summ.columns]
    summ.reset_index().to_csv(RES / "04_recalibration_summary.csv", index=False)
    print(summ.reset_index()[["model", "strategy", "n", "auroc_mean", "ece_mean",
                              "cal_int_mean", "cal_slope_mean", "brier_mean"]].round(4).to_string())


if __name__ == "__main__":
    main()
