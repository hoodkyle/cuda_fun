"""Sample OSM buildings and download NAIP negative chips."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from loaders.naip_negative_sampler import NaipNegativeConfig, identify_negative_chips, download_negative_chips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wri-shapefile", type=Path, default=Path("data/wri/wri_powerplants.shp"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/naip_negatives"))
    parser.add_argument("--num-chips", type=int, required=True)
    parser.add_argument("--chip-size", type=int, default=384)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--start-date", type=str, default="2019-01-01")
    parser.add_argument("--end-date", type=str, default="2021-12-31")
    parser.add_argument("--max-items", type=int, default=1)
    parser.add_argument("--chunksize", type=int, default=512)
    parser.add_argument("--urban-ratio", type=float, default=0.5)
    parser.add_argument("--min-distance-km", type=float, default=2.0)
    parser.add_argument("--jitter-m", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--building-regex", type=str, default=None)
    parser.add_argument("--tile-deg", type=float, default=0.2)
    parser.add_argument("--max-attempts", type=int, default=0) # 0 for unlimited
    parser.add_argument("--urban-threshold", type=int, default=15)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    building_regex = args.building_regex if args.building_regex not in (None, "") else None
    config = NaipNegativeConfig(
        wri_shapefile=args.wri_shapefile,
        output_dir=args.output_dir,
        num_chips=args.num_chips,
        chip_size_px=args.chip_size,
        resolution=args.resolution,
        start_date=args.start_date,
        end_date=args.end_date,
        max_items=args.max_items,
        chunksize=args.chunksize,
        urban_ratio=args.urban_ratio,
        min_distance_km=args.min_distance_km,
        jitter_m=args.jitter_m,
        seed=args.seed,
        building_regex=building_regex or "warehouse|industrial|commercial|retail|hangar|construction|greenhouse",
        tile_deg=args.tile_deg,
        max_attempts=args.max_attempts,
        urban_threshold=args.urban_threshold,
    )

    plan_df = identify_negative_chips(config)
    plan_path = config.output_dir / "naip_negative_plan.csv"
    plan_df.to_csv(plan_path, index=False)
    print(f"Planned negatives: {len(plan_df)} -> {plan_path}")

    if args.plan_only:
        return

    results_df = download_negative_chips(config, plan_df)
    results_path = config.output_dir / "naip_negative_results.csv"
    results_df.to_csv(results_path, index=False)


if __name__ == "__main__":
    main()
