"""Test script for NAIP Planetary Computer loader.

Writes a georeferenced GeoTIFF composite.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loaders import NaipCompositeConfig, load_naip_composite


def main() -> None:
    out_dir = REPO_ROOT / "data" / "naip_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Small bbox to keep memory usage low for the test (Washington, DC).
    tiny_bbox = (-77.040, 38.895, -77.030, 38.905)
    config = NaipCompositeConfig(
        bbox=tiny_bbox,
        start_date="2019-01-01",
        end_date="2021-12-31",
        epsg=3857,
        resolution=1.0,
        max_items=4,
        chunksize=1024,
    )

    composite = load_naip_composite(config)

    try:
        import rioxarray  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("rioxarray is required to write GeoTIFF.") from exc

    composite = composite.rio.write_crs(f"EPSG:{config.epsg}", inplace=False)
    out_path = out_dir / "naip_composite.tif"
    composite.rio.to_raster(out_path)

    print(f"Wrote composite: {out_path}")


if __name__ == "__main__":
    main()
