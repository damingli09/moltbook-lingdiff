"""Step 18: Stable-cohort convergence figure.

Renders fig_stable_cohort (paper appendix): full-population vs. stable-cohort
convergence slopes per submolt. The stable-cohort slopes are computed by
step8_validation.py (results/tables/stable_cohort.csv); this driver only draws
the figure, so it can be run offline from the shipped intermediates.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dialects.viz.figures import fig_stable_cohort

BASE = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = BASE / "data" / "analysis"
TABLES_DIR = BASE / "results" / "tables"
FIG_DIR = BASE / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=== Step 18: Stable-Cohort Convergence Figure ===")

stable = pd.read_csv(TABLES_DIR / "stable_cohort.csv")
trends = pd.read_parquet(ANALYSIS_DIR / "convergence_slopes.parquet")

fig_stable_cohort(stable, trends, FIG_DIR / "fig_stable_cohort.pdf")
print(f"Figure saved to {FIG_DIR / 'fig_stable_cohort.pdf'}")
