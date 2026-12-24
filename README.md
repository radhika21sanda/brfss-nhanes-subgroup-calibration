# BRFSS to NHANES: subgroup calibration of a transported CHD/MI model

Code for the study *"Does good aggregate calibration hide subgroup error when a
BRFSS model is moved to NHANES, and how much local data is needed to repair it?"*

A multilayer perceptron (with logistic regression and gradient-boosted trees as
references) is trained on the 2024 Behavioral Risk Factor Surveillance System
(BRFSS) to classify self-reported coronary heart disease or myocardial infarction
(CHD/MI) history. The frozen models are applied to adults in the National Health
and Nutrition Examination Survey (NHANES, 2017 to March 2020 and August 2021 to
August 2023). The code then:

1. audits calibration by race and ethnicity, age, sex and race x age, with survey
   weights and Rao-Wu bootstrap intervals,
2. separates model error in the source survey from differences between the two
   surveys in how the outcome is recorded, and
3. measures how many local NHANES records each repair strategy needs before it
   beats the unmodified model.

The outcome is a history of diagnosed disease, not incident disease. The models
are research tools, not clinical screening tools.

## Repository layout

```
code/            analysis scripts, run in numbered order
legacy/          figure script used by an earlier draft (not needed)
data/            empty; see data/README.md for what to download
results/         created when the scripts run (not tracked by git)
run_all.py       runs every step in order
requirements.txt Python packages
```

## Data

No survey data are included. Both surveys are public and free from the CDC.
Download them as described in [`data/README.md`](data/README.md).

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

Results were produced with Python 3.14 and scikit-learn 1.9.0. Other versions can give slightly
different neural-network weights.

## Running

From the repository folder:

```
python run_all.py
```

or one step at a time:

| Step | Script | What it does | Main output (in `results/`) |
|---|---|---|---|
| 1 | `01_check_nhanes_files.py` | Checks that every NHANES file opens | `01_file_check.txt` (printed) |
| 2 | `02_harmonise.py` | Builds 15 shared predictors and the outcome in both surveys | `data/processed/*.csv` |
| 3 | `03_train_external.py` | Trains LR, GBT and MLP on BRFSS; internal and external tests | `03_internal_external_raowu.csv`, `03_predictions.npz` |
| 4 | `04_recalibration.py` | Global updating against local sample size | `04_recalibration_summary.csv` |
| 5 | `05_biomarkers_proxy.py` | Within NHANES: measured biomarkers and proxy-predictor audit | `05_configs.csv`, `05_differences.csv` |
| 6 | `06_fairness.py` | Discrimination, calibration and recall by subgroup | `06_fairness_raowu.csv` |
| 7 | `07_subgroup_recalibration.py` | Cross-validated subgroup intercept updates | `07_subgroup_recalibration_raowu.csv` |
| 8 | `09_subgroup_oe.py` | Observed/expected ratios by subgroup and race x age | `09_subgroup_oe_raowu.csv` |
| 9 | `10_label_shift.py` | Splits each subgroup's NHANES error exactly into model error in BRFSS and the survey difference (OE_NHANES = OE_BRFSS x UR) | `10_decomposition_v2.csv`, `10_angina_share.csv` |
| 10 | `11_subgroup_repair.py` | Subgroup repair strategies against local sample size | `11_repair_summary.csv` |
| 11 | `13_brfss_weighted.py` | Survey-weighted and unweighted performance on the BRFSS test set, and prints package versions | `13_brfss_weighted.csv` |
| 12 | `12_figures_svg.py` | Figures as SVG and PDF | `figures_svg/*.svg`, `*.pdf` |

Approximate run time on a laptop: step 3 about 4 minutes, step 10 about 20 to 30
minutes, the rest a few minutes each.

## Methods notes

- **Survey uncertainty in NHANES** uses the Rao-Wu rescaling bootstrap
  (in each stratum, draw n_h - 1 PSUs with replacement and rescale the weights).
  The pooled NHANES file has 38 strata with 2 PSUs and 1 with 3.
- **Pooling NHANES cycles:** examination weights are scaled by each cycle's share
  of the 5.2 years covered, and strata are given cycle-specific codes.
- **Decomposition (step 9):** all BRFSS quantities (prevalence, mean prediction, O/E)
  come from the same test-set rows and weights, and are recomputed together in each
  bootstrap replicate, so OE_NHANES = OE_BRFSS x UR holds exactly. The script prints
  the largest gap as a check (about 1e-16).
- **Random seed** is 42 throughout (`SEED` in `code/c2_common.py`).

## Known limitations

- `05_biomarkers_proxy.py` uses a person-level bootstrap that ignores the NHANES
  design, so its intervals are likely too narrow.
- Intervals on the BRFSS test set use a person-level bootstrap, not the BRFSS design.
- Harmonisation of alcohol use, physical activity and employment between the two
  surveys is approximate (see the comments in `02_harmonise.py`).
- Repair intervals in steps 7 and 10 treat the fitted intercepts as fixed or show
  variation between local samples. They are not full design-based intervals.

## Data use

BRFSS and NHANES public-use files are released by the U.S. Centers for Disease
Control and Prevention. Follow the CDC data use terms, and do not attempt to
identify any respondent.

## Citation

If you use this code, please cite the accompanying paper (details in
`CITATION.cff`, to be updated after publication).

## AI assistance

Claude (Anthropic) assisted in writing this code. The authors checked and ran
every script and take responsibility for it.

## Licence

MIT, see [`LICENSE`](LICENSE).
