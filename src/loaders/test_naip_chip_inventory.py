"""Test script for NAIP chip inventory."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import inventory_naip_chips


def main() -> None:
    pos_dir = REPO_ROOT / "data" / "naip"
    neg_dir = REPO_ROOT / "data" / "naip_negatives"
    wri_csv = REPO_ROOT / "data" / "WRI" / "global_power_plant_database.csv"

    df, report = inventory_naip_chips(pos_dir, neg_dir, wri_csv)

    print("Inventory rows:", len(df))
    print("Positive chips:", report.positive_count)
    print("Negative chips:", report.negative_count)


if __name__ == "__main__":
    main()
