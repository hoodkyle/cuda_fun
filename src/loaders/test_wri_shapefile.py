"""Test script to build a WRI power plant shapefile."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import wri_points_to_shapefile


def main() -> None:
    csv_path = REPO_ROOT / "data" / "WRI" / "global_power_plant_database.csv"
    out_path = REPO_ROOT / "data" / "WRI" / "wri_powerplants.shp"
    result = wri_points_to_shapefile(csv_path, out_path, country_filter="USA", target_epsg=3857)
    print(f"Wrote shapefile: {result}")


if __name__ == "__main__":
    main()
