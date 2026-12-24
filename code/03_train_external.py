"""
C2 - Step 3: train on BRFSS 2024 (15 shared predictors), test internally (BRFSS
held-out 20%) and externally (NHANES 2017-2023 adults, survey-weighted and
unweighted, with design-based bootstrap CIs).

Models: logistic regression (reference), histogram gradient boosting (tree
reference) and a multilayer perceptron (main model). No class weighting.
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from c2_common import (load, preprocessor, metrics, best_f1_threshold,
                       rao_wu_multipliers, psu_per_stratum, CAT, NUM, SHARED, RES, SEED)

N_BOOT = 500


def main():
    t0 = time.time()
    br, nh = load()
    y = br["mi_chd"].astype(int).values
    idx = np.arange(len(br))
    dev, test = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
    tr, va = train_test_split(dev, test_size=0.20, stratify=y[dev], random_state=SEED)

    pre = preprocessor(CAT, NUM).fit(br.iloc[tr][SHARED])
    Xtr, Xva, Xte = (pre.transform(br.iloc[i][SHARED]) for i in (tr, va, test))
    Xnh = pre.transform(nh[SHARED])
    ynh = nh["mi_chd"].astype(int).values
    wnh = nh["weight"].values
    print("features:", Xtr.shape[1], "train", len(tr), "val", len(va), "test", len(test))

    models = {}
    models["LR"] = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr])
    models["GBT"] = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, early_stopping=True,
        validation_fraction=0.1, random_state=SEED).fit(Xtr, y[tr])

    # MLP: small grid, selected by validation log-loss (probability quality)
    grid = [(h, a) for h in [(64,), (64, 32), (128, 64)] for a in [1e-4, 1e-3]]
    tuning = []
    best = None
    for h, a in grid:
        m = MLPClassifier(hidden_layer_sizes=h, alpha=a, batch_size=1024,
                          learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=5,
                          random_state=SEED).fit(Xtr, y[tr])
        ll = log_loss(y[va], m.predict_proba(Xva)[:, 1])
        tuning.append({"hidden": str(h), "alpha": a, "val_logloss": ll,
                       "epochs": m.n_iter_})
        print("MLP", h, a, round(ll, 5), m.n_iter_, f"{time.time()-t0:.0f}s", flush=True)
        if best is None or ll < best[0]:
            best = (ll, m, h, a)
    models["MLP"] = best[1]
    pd.DataFrame(tuning).to_csv(RES / "03_mlp_tuning.csv", index=False)

    rows, preds, thr = [], {}, {}
    rng = np.random.default_rng(SEED)
    print("PSUs per stratum (count of strata):", psu_per_stratum(nh).to_dict(), flush=True)
    reps_nh = [rao_wu_multipliers(nh, rng) for _ in range(N_BOOT)]
    rng2 = np.random.default_rng(SEED + 1)
    pos, neg = np.where(y[test] == 1)[0], np.where(y[test] == 0)[0]
    boot_br = [np.concatenate([rng2.choice(pos, len(pos)), rng2.choice(neg, len(neg))])
               for _ in range(N_BOOT)]

    for name, m in models.items():
        pva = m.predict_proba(Xva)[:, 1]
        pte = m.predict_proba(Xte)[:, 1]
        pnh = m.predict_proba(Xnh)[:, 1]
        t = best_f1_threshold(y[va], pva)
        thr[name] = t
        preds[name] = {"val": pva, "test": pte, "nhanes": pnh}
        settings = [("BRFSS test (internal)", y[test], pte, None, "iid"),
                    ("NHANES unweighted (external)", ynh, pnh, None, "raowu"),
                    ("NHANES weighted (external)", ynh, pnh, wnh, "raowu")]
        for label, yy, pp, ww, kind in settings:
            est = metrics(yy, pp, t, ww)
            bs = []
            if kind == "iid":
                for b in boot_br:
                    bs.append(metrics(yy[b], pp[b], t, None))
            else:
                base = np.ones(len(yy)) if ww is None else ww
                for r in reps_nh:
                    keep = r > 0
                    bs.append(metrics(yy[keep], pp[keep], t, (base * r)[keep]))
            bs = pd.DataFrame(bs)
            row = {"model": name, "setting": label, "threshold": t}
            for k, v in est.items():
                row[k] = v
                row[k + "_lo"] = bs[k].quantile(0.025)
                row[k + "_hi"] = bs[k].quantile(0.975)
            rows.append(row)
            print(name, label, {k: round(v, 4) for k, v in est.items()}, flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(RES / "03_internal_external_raowu.csv", index=False)
    np.savez_compressed(RES / "03_predictions.npz",
                        y_val=y[va], y_test=y[test], y_nh=ynh, w_nh=wnh,
                        val_idx=va, test_idx=test,
                        **{f"{n}_{k}": v for n, d in preds.items() for k, v in d.items()})
    info = {"thresholds": thr, "mlp_best": {"hidden": str(best[2]), "alpha": best[3]},
            "n_features": int(Xtr.shape[1]), "n_train": len(tr), "n_val": len(va),
            "n_test": len(test), "n_nhanes": len(nh), "nhanes_cases": int(ynh.sum()),
            "n_boot": N_BOOT, "bootstrap": "Rao-Wu, m_h = n_h - 1", "runtime_s": time.time() - t0}
    (RES / "03_info_raowu.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
