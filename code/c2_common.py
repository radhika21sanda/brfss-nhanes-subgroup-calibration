"""Shared helpers for the C2 analysis scripts (data loading, preprocessing, metrics)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"
SEED = 42

# 15 predictors shared by BRFSS and NHANES
CAT = ["age_grp", "sex", "race4", "educ", "genhlth", "diabetes", "smoker",
       "employ3", "marital3", "stroke", "active", "alcohol30", "arthritis", "kidney"]
NUM = ["bmi"]
SHARED = CAT + NUM
# measured biomarkers available only in NHANES
BIO = ["sbp", "dbp", "tchol", "hdl", "hba1c", "waist"]
# reverse-causation-prone set (proxy-predictor audit) and a placebo set
S1 = ["genhlth", "employ3", "stroke"]
P1 = ["sex", "smoker", "marital3"]


def load():
    br = pd.read_csv(DATA / "brfss_clean.csv")
    nh = pd.read_csv(DATA / "nhanes_clean.csv")
    for d in (br, nh):
        d["bmi"] = d["bmi"].clip(12, 80)
        for c in CAT:
            d[c] = d[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return br, nh


def preprocessor(cat, num):
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
    ], sparse_threshold=0.0)


# ------------------------------------------------------------------ metrics
def ece(y, p, w=None, bins=10):
    """Expected calibration error with equal-width probability bins."""
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    tot, e = w.sum(), 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            wb = w[m]
            e += wb.sum() / tot * abs(np.average(y[m], weights=wb) - np.average(p[m], weights=wb))
    return e


def cal_int_slope(y, p, w=None):
    """Calibration slope (logistic of y on logit p) and calibration-in-the-large
    intercept (logistic with logit p as offset)."""
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    w = w / w.mean()
    slope_m = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y, sample_weight=w)
    slope = slope_m.coef_[0, 0]
    # intercept with offset: Newton iterations on a single parameter
    a = 0.0
    for _ in range(50):
        q = expit(lp + a)
        g = np.sum(w * (y - q))
        h = np.sum(w * q * (1 - q))
        step = g / h
        a += step
        if abs(step) < 1e-10:
            break
    return a, slope


def metrics(y, p, thr=None, w=None):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    a, s = cal_int_slope(y, p, w)
    out = {
        "auroc": roc_auc_score(y, p, sample_weight=w),
        "prauc": average_precision_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "ece": ece(y, p, w),
        "cal_int": a,
        "cal_slope": s,
        "oe": np.average(y, weights=w) / np.average(p, weights=w),
        "prev": np.average(y, weights=w),
        "mean_p": np.average(p, weights=w),
    }
    if thr is not None:
        yh = (p >= thr).astype(int)
        out.update({
            "precision": precision_score(y, yh, sample_weight=w, zero_division=0),
            "recall": recall_score(y, yh, sample_weight=w, zero_division=0),
            "f1": f1_score(y, yh, sample_weight=w, zero_division=0),
        })
    return out


def best_f1_threshold(y, p):
    grid = np.linspace(0.02, 0.6, 117)
    f = [f1_score(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f))])


def design_bootstrap_idx(df, rng):
    """Resample PSUs with replacement within each stratum (NHANES design)."""
    parts = []
    for _, g in df.groupby("strata"):
        psus = g["psu"].unique()
        pick = rng.choice(psus, size=len(psus), replace=True)
        for ps in pick:
            parts.append(g.index[g["psu"] == ps].values)
    return np.concatenate(parts)


# ------------------------------------------------------------------ Rao-Wu bootstrap
def rao_wu_multipliers(df, rng):
    """One Rao-Wu (1988) rescaling bootstrap replicate for the NHANES design.

    In each stratum h with n_h PSUs, draw m_h = n_h - 1 PSUs with replacement.
    Every person in PSU i gets the multiplier (n_h / m_h) * k_hi, where k_hi is
    the number of times PSU i was drawn. Replicate weight = base weight * multiplier.
    People in PSUs that were not drawn get multiplier 0.
    """
    r = np.zeros(len(df))
    strata = df["strata"].values
    psu = df["psu"].values
    for h in np.unique(strata):
        in_h = strata == h
        psus = np.unique(psu[in_h])
        n_h = len(psus)
        if n_h < 2:
            raise ValueError(f"stratum {h} has only {n_h} PSU; collapse it first")
        draws = rng.choice(psus, size=n_h - 1, replace=True)
        for p in psus:
            r[in_h & (psu == p)] = (n_h / (n_h - 1)) * np.sum(draws == p)
    return r


def psu_per_stratum(df):
    """Table of how many PSUs each stratum has (check before using Rao-Wu)."""
    return df.groupby("strata")["psu"].nunique().value_counts().sort_index()
