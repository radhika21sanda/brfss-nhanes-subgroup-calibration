"""
C2 revision: survey-weighted performance on the BRFSS test set (reviewer item
"weighted BRFSS AUROC" and "label which BRFSS results are weighted").

Table I so far reports the BRFSS test set UNWEIGHTED (script 03 passes no weights).
This script adds the weighted version (_LLCPWT) for MLP, LR and GBT, with a
weighted person-level bootstrap (500 replicates). It also prints the software
versions, so the paper can state the correct scikit-learn version.

Run from the C2_Calibrated_Fair_CVD folder:  python code/13_brfss_weighted.py
Needs: results/03_predictions.npz, data/processed/brfss_clean.csv
Output: results/13_brfss_weighted.csv
"""
import sys
import numpy as np
import pandas as pd
import sklearn

from c2_common import load, metrics, RES, SEED

N_BOOT = 500


def main():
    print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__,
          "| numpy", np.__version__, "| pandas", pd.__version__)
    br, _ = load()
    pred = np.load(RES / "03_predictions.npz")
    test = pred["test_idx"]
    y = pred["y_test"].astype(int)
    w = br["weight"].values[test]

    rng = np.random.default_rng(SEED + 13)
    reps = [np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
            for _ in range(N_BOOT)]

    rows = []
    for model in ["MLP", "LR", "GBT"]:
        p = pred[f"{model}_test"]
        for label, ww in [("BRFSS test, unweighted", None), ("BRFSS test, weighted", w)]:
            est = metrics(y, p, None, ww)
            bs = []
            for r in reps:
                base = np.ones(len(y)) if ww is None else ww
                k = r > 0
                bs.append(metrics(y[k], p[k], None, (base * r)[k]))
            bs = pd.DataFrame(bs)
            row = {"model": model, "setting": label}
            for key in ["auroc", "prauc", "brier", "ece", "cal_int", "cal_slope", "oe", "prev"]:
                row[key] = est[key]
                row[key + "_lo"] = bs[key].quantile(0.025)
                row[key + "_hi"] = bs[key].quantile(0.975)
            rows.append(row)
            print(model, label, {k: round(est[k], 4) for k in ["auroc", "cal_slope", "oe"]},
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "13_brfss_weighted.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["model", "setting", "auroc", "auroc_lo", "auroc_hi", "cal_slope",
               "cal_slope_lo", "cal_slope_hi", "oe", "oe_lo", "oe_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
