# Data: what to download and where to put it

No data are stored in this repository. Download the files below from the CDC and
place them exactly as shown.

```
data/
  brfss/
    LLCP2024.XPT
  nhanes/
    2017_2020/   P_DEMO.xpt  P_BPXO.xpt  P_BMX.xpt  P_TCHOL.xpt  P_HDL.xpt
                 P_GLU.xpt   P_GHB.xpt   P_TRIGLY.xpt  P_MCQ.xpt  P_BPQ.xpt
                 P_DIQ.xpt   P_SMQ.xpt   P_RXQ_RX.xpt  P_HUQ.xpt  P_PAQ.xpt
                 P_ALQ.xpt   P_KIQ_U.xpt P_OCQ.xpt
    2021_2023/   DEMO_L.xpt  BPXO_L.xpt  BMX_L.xpt  TCHOL_L.xpt  HDL_L.xpt
                 GLU_L.xpt   GHB_L.xpt   TRIGLY_L.xpt  MCQ_L.xpt  BPQ_L.xpt
                 DIQ_L.xpt   SMQ_L.xpt   RXQ_RX_L.xpt  HUQ_L.xpt  PAQ_L.xpt
                 ALQ_L.xpt   KIQ_U_L.xpt OCQ_L.xpt
  processed/     created by code/02_harmonise.py
```

## BRFSS 2024

Page: https://www.cdc.gov/brfss/annual_data/annual_2024.html
Download the SAS Transport Format (XPT) zip, unzip it, and put `LLCP2024.XPT`
in `data/brfss/`.

## NHANES

- 2017 to March 2020 (pre-pandemic):
  https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020
- August 2021 to August 2023:
  https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023

On each cycle page, open the Demographics, Examination, Laboratory and
Questionnaire sections and download the "Data File" (.xpt) for each file listed
above. The scripts read the files by these exact names.
