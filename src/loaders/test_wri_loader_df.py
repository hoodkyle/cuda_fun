"""Test script to load WRI CSV into a pandas DataFrame."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import load_wri_powerplants_df


def main() -> None:
    csv_path = REPO_ROOT / "data" / "WRI" / "global_power_plant_database.csv"
    df = load_wri_powerplants_df(csv_path)
    print(f"Loaded rows: {len(df)}")
    print(df.head(3))


if __name__ == "__main__":
    main()
