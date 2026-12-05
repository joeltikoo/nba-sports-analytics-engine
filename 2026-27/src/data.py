from pathlib import Path
import pandas as pd

# the data folder sits next to src/, whatever machine this runs on
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_results(name="results.csv"):
    """Load one season's games from its CSV, oldest first."""
    df = pd.read_csv(DATA_DIR / name, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)