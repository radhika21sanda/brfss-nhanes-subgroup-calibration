"""
C2 paper - Step 2: harmonise BRFSS 2024 and NHANES (2017-Mar 2020 + Aug 2021-Aug 2023).

Produces, in data/processed/:
  brfss_clean.csv   - 15 shared survey predictors + outcome + survey design vars
  nhanes_clean.csv  - the same 15 predictors + outcome + measured biomarkers
                      + income-to-poverty ratio + survey design vars (adults 20+)

Shared predictors (same names and categories in both files):
  age_grp (1-13, BRFSS 5-year bands), sex, race4, educ, bmi, genhlth (1-5),
  diabetes (yes/no/borderline), stroke, smoker (4 levels), active, alcohol30,
  arthritis, kidney, employ3, marital3

Outcome mi_chd = 1 if ever told CHD/angina or heart attack (BRFSS _MICHD; NHANES
MCQ160C / MCQ160D / MCQ160E), 0 if no to all, missing otherwise.

Run from the C2_Calibrated_Fair_CVD folder:  python code/02_harmonise.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "processed"
OUT.mkdir(exist_ok=True)


def clean(s: pd.Series) -> pd.Series:
    """SAS transport stores 0 as a tiny float; round those to 0."""
    s = s.astype(float)
    return s.where(s.isna() | (s.abs() > 1e-10), 0.0)


def yn(s: pd.Series) -> pd.Series:
    """1 = yes -> 1, 2 = no -> 0, anything else missing."""
    s = clean(s)
    return s.map({1.0: 1.0, 2.0: 0.0})


# ---------------------------------------------------------------- BRFSS
BRFSS_COLS = ["_MICHD", "_AGEG5YR", "SEXVAR", "_RACEGR3", "_EDUCAG", "_BMI5",
              "GENHLTH", "DIABETE4", "CVDSTRK3", "_SMOKER3", "_TOTINDA",
              "DRNKANY6", "HAVARTH4", "CHCKDNY2", "EMPLOY1", "MARITAL",
              "_LLCPWT", "_STSTR", "_PSU"]


def load_brfss() -> pd.DataFrame:
    parts = []
    for chunk in pd.read_sas(DATA / "brfss" / "LLCP2024.XPT", format="xport",
                             chunksize=50000):
        parts.append(chunk[BRFSS_COLS].copy())
    b = pd.concat(parts, ignore_index=True)
    b = b.apply(clean)

    o = pd.DataFrame(index=b.index)
    o["mi_chd"] = b["_MICHD"].map({1.0: 1.0, 2.0: 0.0})
    o["age_grp"] = b["_AGEG5YR"].where(b["_AGEG5YR"].between(1, 13))
    o["sex"] = b["SEXVAR"].map({1.0: "male", 2.0: "female"})
    o["race4"] = b["_RACEGR3"].map({1.0: "white", 2.0: "black", 3.0: "other",
                                    4.0: "other", 5.0: "hispanic"})
    o["educ"] = b["_EDUCAG"].where(b["_EDUCAG"].between(1, 4))
    o["bmi"] = b["_BMI5"] / 100.0
    o["genhlth"] = b["GENHLTH"].where(b["GENHLTH"].between(1, 5))
    o["diabetes"] = b["DIABETE4"].map({1.0: "yes", 2.0: "no", 3.0: "no",
                                       4.0: "borderline"})
    o["stroke"] = yn(b["CVDSTRK3"])
    o["smoker"] = b["_SMOKER3"].map({1.0: "daily", 2.0: "someday",
                                     3.0: "former", 4.0: "never"})
    o["active"] = yn(b["_TOTINDA"])
    o["alcohol30"] = yn(b["DRNKANY6"])
    o["arthritis"] = yn(b["HAVARTH4"])
    o["kidney"] = yn(b["CHCKDNY2"])
    o["employ3"] = b["EMPLOY1"].map({1.0: "employed", 2.0: "employed",
                                     3.0: "unemployed", 4.0: "unemployed",
                                     5.0: "not_in_lf", 6.0: "not_in_lf",
                                     7.0: "not_in_lf", 8.0: "not_in_lf"})
    o["marital3"] = b["MARITAL"].map({1.0: "married", 6.0: "married",
                                      2.0: "previously", 3.0: "previously",
                                      4.0: "previously", 5.0: "never"})
    o["weight"] = b["_LLCPWT"]
    o["strata"] = b["_STSTR"]
    o["psu"] = b["_PSU"]
    o = o[o["mi_chd"].notna()].reset_index(drop=True)
    return o


# ---------------------------------------------------------------- NHANES
def read(cycle: str, base: str) -> pd.DataFrame:
    name = f"P_{base}.xpt" if cycle == "2017_2020" else f"{base}_L.xpt"
    d = pd.read_sas(DATA / "nhanes" / cycle / name, format="xport")
    return d


def age_band(age: pd.Series) -> pd.Series:
    """Map age in years to BRFSS _AGEG5YR bands (1 = 18-24 ... 13 = 80+)."""
    bins = [17, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79, 200]
    return pd.cut(age, bins=bins, labels=range(1, 14)).astype(float)


def load_nhanes_cycle(cycle: str) -> pd.DataFrame:
    demo = read(cycle, "DEMO")
    d = demo.copy()
    for base in ["MCQ", "BMX", "BPXO", "TCHOL", "HDL", "GHB", "DIQ", "SMQ",
                 "HUQ", "PAQ", "ALQ", "KIQ_U", "OCQ", "BPQ"]:
        d = d.merge(read(cycle, base), on="SEQN", how="left",
                    suffixes=("", f"_{base}"))
    d = d.apply(lambda s: clean(s) if s.dtype.kind in "fi" else s)
    d = d[d["RIDAGEYR"] >= 20].reset_index(drop=True)

    o = pd.DataFrame(index=d.index)
    o["seqn"] = d["SEQN"]
    o["cycle"] = cycle
    chd, ang, mi = yn(d["MCQ160C"]), yn(d["MCQ160D"]), yn(d["MCQ160E"])
    any_yes = (chd == 1) | (ang == 1) | (mi == 1)
    all_no = (chd == 0) & (ang == 0) & (mi == 0)
    o["mi_chd"] = np.where(any_yes, 1.0, np.where(all_no, 0.0, np.nan))

    o["age"] = d["RIDAGEYR"]
    o["age_grp"] = age_band(d["RIDAGEYR"])
    o["sex"] = d["RIAGENDR"].map({1.0: "male", 2.0: "female"})
    o["race4"] = d["RIDRETH3"].map({1.0: "hispanic", 2.0: "hispanic",
                                    3.0: "white", 4.0: "black",
                                    6.0: "other", 7.0: "other"})
    o["educ"] = d["DMDEDUC2"].map({1.0: 1.0, 2.0: 1.0, 3.0: 2.0,
                                   4.0: 3.0, 5.0: 4.0})
    o["bmi"] = d["BMXBMI"]
    o["genhlth"] = d["HUQ010"].where(d["HUQ010"].between(1, 5))
    o["diabetes"] = d["DIQ010"].map({1.0: "yes", 2.0: "no", 3.0: "borderline"})
    o["stroke"] = yn(d["MCQ160F"])

    smk = pd.Series(np.nan, index=d.index, dtype=object)
    smk[d["SMQ020"] == 2] = "never"
    ever = d["SMQ020"] == 1
    smk[ever & (d["SMQ040"] == 1)] = "daily"
    smk[ever & (d["SMQ040"] == 2)] = "someday"
    smk[ever & (d["SMQ040"] == 3)] = "former"
    o["smoker"] = smk

    if cycle == "2017_2020":
        vig, mod = yn(d["PAQ650"]), yn(d["PAQ665"])
        act = np.where((vig == 1) | (mod == 1), 1.0,
                       np.where((vig == 0) & (mod == 0), 0.0, np.nan))
    else:
        m = d["PAD790Q"].where(d["PAD790Q"] < 7777)
        v = d["PAD810Q"].where(d["PAD810Q"] < 7777)
        act = np.where((m > 0) | (v > 0), 1.0,
                       np.where((m == 0) & (v == 0), 0.0, np.nan))
    o["active"] = act

    # any alcohol in the past 30 days: at least monthly in the past year
    q = d["ALQ121"]
    alc = np.where(q.between(1, 7), 1.0,
                   np.where(q.isin([0, 8, 9, 10]) | (d["ALQ111"] == 2), 0.0, np.nan))
    o["alcohol30"] = alc
    o["arthritis"] = yn(d["MCQ160A"])
    o["kidney"] = yn(d["KIQ022"])
    o["employ3"] = d["OCD150"].map({1.0: "employed", 2.0: "employed",
                                    3.0: "unemployed", 4.0: "not_in_lf"})
    o["marital3"] = d["DMDMARTZ"].map({1.0: "married", 2.0: "previously",
                                       3.0: "never"})

    # measured biomarkers (NHANES only)
    o["sbp"] = d[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    o["dbp"] = d[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    o["tchol"] = d["LBXTC"]
    o["hdl"] = d["LBDHDD"]
    o["hba1c"] = d["LBXGH"]
    o["waist"] = d["BMXWAIST"]
    o["pir"] = d["INDFMPIR"]

    if cycle == "2017_2020":
        o["weight_raw"] = d["WTMECPRP"]
        o["share"] = 3.2 / 5.2   # Jan 2017 - Mar 2020
        o["strata"] = d["SDMVSTRA"] + 1000
    else:
        o["weight_raw"] = d["WTMEC2YR"]
        o["share"] = 2.0 / 5.2   # Aug 2021 - Aug 2023
        o["strata"] = d["SDMVSTRA"] + 2000
    o["psu"] = d["SDMVPSU"]
    o["weight"] = o["weight_raw"] * o["share"]
    return o


def main() -> None:
    nh = pd.concat([load_nhanes_cycle("2017_2020"),
                    load_nhanes_cycle("2021_2023")], ignore_index=True)
    nh = nh[nh["mi_chd"].notna() & (nh["weight"] > 0)].reset_index(drop=True)
    nh.to_csv(OUT / "nhanes_clean.csv", index=False)
    print(f"NHANES adults with outcome: {len(nh)}, cases: {int(nh.mi_chd.sum())} "
          f"({nh.mi_chd.mean():.2%})")
    print(nh.isna().mean().round(3).to_string())

    br = load_brfss()
    br.to_csv(OUT / "brfss_clean.csv", index=False)
    print(f"BRFSS respondents with outcome: {len(br)}, cases: {int(br.mi_chd.sum())} "
          f"({br.mi_chd.mean():.2%})")
    print(br.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
