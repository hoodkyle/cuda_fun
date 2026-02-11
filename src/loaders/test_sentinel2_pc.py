"""Test script for Sentinel-2 Planetary Computer loader.

Writes a georeferenced GeoTIFF composite.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import Sentinel2CompositeConfig, default_small_bbox, load_sentinel2_composite


def main() -> None:
    out_dir = REPO_ROOT / "data" / "sentinel2_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tiny bbox to keep memory usage low for the test.
    tiny_bbox = (-122.342, 47.610, -122.338, 47.613)
    config = Sentinel2CompositeConfig(
        bbox=tiny_bbox,
        start_date="2021-04-01",
        end_date="2021-05-15",
        max_cloud_cover=15.0,
        include_swir=False,
        epsg=3857,
        resolution=10.0,
        max_items=8,
        chunksize=1024,
    )

    composite = load_sentinel2_composite(config)

    try:
        import rioxarray  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("rioxarray is required to write GeoTIFF.") from exc

    composite = composite.rio.write_crs(f"EPSG:{config.epsg}", inplace=False)
    out_path = out_dir / "sentinel2_l2a_composite.tif"
    composite.rio.to_raster(out_path)

    print(f"Wrote composite: {out_path}")


if __name__ == "__main__":
    main()
