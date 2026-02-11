"""Run NAIP chip extraction for WRI power plant points."""

from __future__ import annotations

import argparse
from pathlib import Path

from loaders import WriNaipChipConfig, build_wri_naip_chips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wri-dir", type=Path, default=Path("data/wri"))
    parser.add_argument("--naip-dir", type=Path, default=Path("data/naip"))
    parser.add_argument("--start-date", type=str, default="2019-01-01")
    parser.add_argument("--end-date", type=str, default="2021-12-31")
    parser.add_argument("--epsg", type=int, default=3857)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=1024)
    parser.add_argument("--country-filter", type=str, default="USA")
    parser.add_argument("--primary-fuel", type=str, default="Solar")
    parser.add_argument("--chip-size-m", type=float, default=2000.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--wri-url", type=str, default=None)
    args = parser.parse_args()
    config = WriNaipChipConfig(
        wri_dir=args.wri_dir,
        naip_dir=args.naip_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        epsg=args.epsg,
        resolution=args.resolution,
        max_items=args.max_items,
        chunksize=args.chunksize,
        country_filter=args.country_filter,
        primary_fuel_filter=args.primary_fuel,
        chip_size_m=args.chip_size_m,
        limit=args.limit,
        wri_url=args.wri_url,
    )

    build_wri_naip_chips(config)


if __name__ == "__main__":
    main()
