"""Quick test script for the WRI loader."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import download_wri_powerplants, load_wri_powerplants


def _write_sample_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "gppd_idnr,name,latitude,longitude,country,primary_fuel,capacity_mw,source\n"
        "WRI0001,Test Plant A,34.05,-118.25,USA,Gas,123.4,https://example.com\n"
        "WRI0002,Test Plant B,48.85,2.35,FRA,Wind,250,https://example.com\n"
        "WRI0003,Bad Plant,,2.35,FRA,Wind,250,https://example.com\n",
        encoding="utf-8",
    )


def main() -> None:
    data_dir = REPO_ROOT / "data" / "wri_test"
    csv_path = data_dir / "sample_wri.csv"

    _write_sample_csv(csv_path)
    dataset = load_wri_powerplants(csv_path)
    print(f"Loaded records: {len(dataset)}")
    if dataset.records:
        print("First record:", dataset.records[0])

    url = os.environ.get("WRI_TEST_URL")
    if url:
        download_dir = data_dir / "downloads"
        paths = download_wri_powerplants([url], download_dir=download_dir)
        print("Downloaded:", paths[0])
    else:
        print("WRI_TEST_URL not set; download test skipped.")


if __name__ == "__main__":
    main()
