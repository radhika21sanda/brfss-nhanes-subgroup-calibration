"""
C2 paper - Step 1: check that every downloaded NHANES file opens correctly.

Reads each .xpt file in data/nhanes/2021_2023 and data/nhanes/2017_2020,
prints rows, columns, whether the participant ID (SEQN) is present,
and checks the key variables C2 needs.

Run from the C2_Calibrated_Fair_CVD folder:
    python code/01_check_nhanes_files.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NHANES = ROOT / "data" / "nhanes"

CYCLES = {
    "2021_2023": "_L",
    "2017_2020": "P_",
}
FILES = ["DEMO", "BPXO", "BMX", "TCHOL", "HDL", "GLU", "GHB", "TRIGLY",
         "MCQ", "BPQ", "DIQ", "SMQ", "RXQ_RX"]

# Key variables for C2 (from the NHANES codebooks)
KEY_VARS = {
    "DEMO": ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR", "SDMVPSU", "SDMVSTRA"],
    "MCQ": ["MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ160B"],  # CHD, angina, heart attack, stroke, heart failure
    "BPXO": ["BPXOSY1", "BPXODI1"],
    "BMX": ["BMXBMI"],
    "TCHOL": ["LBXTC"],
    "HDL": ["LBDHDD"],
    "GHB": ["LBXGH"],
    "DIQ": ["DIQ010"],
    "SMQ": ["SMQ020"],
    "BPQ": ["BPQ020"],
}


def file_name(base: str, cycle: str) -> str:
    suffix = CYCLES[cycle]
    return f"P_{base}.xpt" if suffix == "P_" else f"{base}_L.xpt"


def main() -> None:
    for cycle in CYCLES:
        print(f"\n===== Cycle {cycle} =====")
        for base in FILES:
            path = NHANES / cycle / file_name(base, cycle)
            if not path.exists():
                print(f"  {base:8s} MISSING  ({path.name})")
                continue
            try:
                df = pd.read_sas(path, format="xport")
            except Exception as exc:  # noqa: BLE001
                print(f"  {base:8s} ERROR reading: {exc}")
                continue
            has_id = "SEQN" in df.columns
            persons = df["SEQN"].nunique() if has_id else 0
            msg = f"  {base:8s} rows={len(df):6d} persons={persons:6d} cols={df.shape[1]:3d}"
            wanted = KEY_VARS.get(base, [])
            missing = [v for v in wanted if v not in df.columns]
            if missing:
                msg += f"  key vars not found: {missing}"
            print(msg)
            if base == "MCQ":
                for v in ["MCQ160C", "MCQ160E", "MCQ160D"]:
                    if v in df.columns:
                        counts = df[v].value_counts(dropna=False).sort_index()
                        print(f"           {v}: " + ", ".join(f"{int(k) if pd.notna(k) else 'NA'}={n}" for k, n in counts.items()))
            if base == "DEMO":
                wt = [c for c in df.columns if c.startswith("WTMEC") or c.startswith("WTINT")]
                print(f"           weight vars: {wt}; adults 20+: {(df['RIDAGEYR'] >= 20).sum()}")


if __name__ == "__main__":
    main()
