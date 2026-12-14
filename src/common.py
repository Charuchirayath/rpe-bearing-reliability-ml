"""Shared paths and data loading for the bearing reliability project."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Field-Data.xlsx"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

FIG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def load_field_data() -> pd.DataFrame:
    """Load the bearing field data and add a binary target column (1 = function OK)."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}. See data/README.md for how to add it."
        )
    df = pd.read_excel(DATA_FILE)
    df["Function_binary"] = (df["Function OK"] == "Yes").astype(int)
    return df
