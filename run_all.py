"""Run every analysis step in order. Stops at the first step that fails.

Usage (from the repository folder):  python run_all.py
Skip steps already done with, for example:  python run_all.py --from 03
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["01_check_nhanes_files", "02_harmonise", "03_train_external",
         "04_recalibration", "05_biomarkers_proxy", "06_fairness",
         "07_subgroup_recalibration", "09_subgroup_oe", "10_label_shift",
         "11_subgroup_repair", "13_brfss_weighted", "12_figures_svg"]


def main():
    start = "01"
    if "--from" in sys.argv:
        start = sys.argv[sys.argv.index("--from") + 1]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        if step[:2] < start and not (step.startswith("12") and start <= "13"):
            continue
        print(f"\n=== {step} ===", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "code" / f"{step}.py")], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"Step {step} failed with exit code {r.returncode}.")
    print("\nAll steps finished. Outputs are in results/.")


if __name__ == "__main__":
    main()
