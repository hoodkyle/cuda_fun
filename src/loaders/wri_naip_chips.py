"""Build NAIP chips centered on WRI power plant points."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import time
from pathlib import Path
from typing import Optional, Tuple

import geopandas as gpd
from pyproj import Transformer
import pandas as pd

from .naip_pc import NaipCompositeConfig, load_naip_composite
from .wri_powerplants import download_wri_powerplants, wri_points_to_shapefile


@dataclass
class WriNaipChipConfig:
    wri_dir: Path
    naip_dir: Path
    start_date: str
    end_date: str
    epsg: int = 3857
    resolution: float = 1.0
    max_items: Optional[int] = 4
    chunksize: int = 1024
    country_filter: Optional[str] = "USA"
    primary_fuel_filter: Optional[str] = None
    chip_size_m: float = 2000.0
    limit: Optional[int] = None
    wri_url: Optional[str] = None

    @property
    def wri_shapefile(self) -> Path:
        return self.wri_dir / "wri_powerplants.shp"

    @property
    def wri_csv(self) -> Path:
        return self.wri_dir / "global_power_plant_database.csv"


def _ensure_wri_shapefile(config: WriNaipChipConfig) -> Path:
    config.wri_dir.mkdir(parents=True, exist_ok=True)
    if config.wri_shapefile.exists():
        return config.wri_shapefile
    csv_path = config.wri_csv
    if not csv_path.exists():
        alt = config.wri_dir.parent / "WRI" / "global_power_plant_database.csv"
        if alt.exists():
            csv_path = alt
    if not csv_path.exists() and config.wri_url:
        download_wri_powerplants([config.wri_url], download_dir=config.wri_dir)
        if config.wri_csv.exists():
            csv_path = config.wri_csv
    if csv_path.exists():
        return wri_points_to_shapefile(
            csv_path=csv_path,
            output_path=config.wri_shapefile,
            country_filter=config.country_filter,
            primary_fuel_filter=config.primary_fuel_filter,
            target_epsg=config.epsg,
        )
    raise FileNotFoundError(
        "WRI shapefile not found and CSV missing. "
        "Place global_power_plant_database.csv in data/wri/."
    )


def _bbox_from_point(lon: float, lat: float, size_m: float, epsg: int) -> Tuple[float, float, float, float]:
    half = size_m / 2.0
    to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

    x, y = to_m.transform(lon, lat)
    minx, miny, maxx, maxy = x - half, y - half, x + half, y + half
    minlon, minlat = to_wgs84.transform(minx, miny)
    maxlon, maxlat = to_wgs84.transform(maxx, maxy)
    return (minlon, minlat, maxlon, maxlat)


def build_wri_naip_chips(config: WriNaipChipConfig) -> None:
    """Create NAIP chips for each WRI point and save as GeoTIFFs."""

    shapefile = _ensure_wri_shapefile(config)
    gdf = gpd.read_file(shapefile)
    if gdf.crs is not None:
        gdf = gdf.to_crs(epsg=4326)

    results = []

    if config.primary_fuel_filter:
        fuel_col = None
        for col in ("primary_fuel", "primary_fu"):
            if col in gdf.columns:
                fuel_col = col
                break
        if fuel_col:
            fuel_mask = gdf[fuel_col] == config.primary_fuel_filter
            skipped = gdf[~fuel_mask]
            for idx, row in skipped.iterrows():
                plant_id = None
                for key in ("gppd_idnr", "gppd_idn", "gppd_id", "gppd_id_"):
                    if key in row and row.get(key):
                        plant_id = str(row.get(key))
                        break
                if not plant_id:
                    plant_id = "unknown"
                results.append(
                    {
                        "index": idx,
                        "plant_id": plant_id,
                        "status": "skipped_fuel",
                        "filename": "",
                        "error": f"primary_fuel={row.get(fuel_col)}",
                    }
                )
            gdf = gdf[fuel_mask]

    if config.limit:
        gdf = gdf.head(config.limit)

    config.naip_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for idx, row in gdf.iterrows():
        plant_id = None
        for key in ("gppd_idnr", "gppd_idn", "gppd_id", "gppd_id_"):
            if key in row and row.get(key):
                plant_id = str(row.get(key))
                break
        if not plant_id:
            plant_id = "unknown"
        out_path = config.naip_dir / f"naip_{plant_id}.tif"
        if out_path.exists():
            results.append(
                {
                    "index": idx,
                    "plant_id": plant_id,
                    "status": "exists",
                    "filename": str(out_path),
                }
            )
        else:
            pending.append((idx, row, plant_id, out_path))

    total_to_download = len(pending)
    completed_downloads = 0
    ema_seconds: Optional[float] = None
    ema_alpha = 0.3

    for idx, row, plant_id, out_path in pending:
        print(f"Downloading NAIP chip for {plant_id}...")
        start_time = time.time()

        geom = row.geometry
        if geom is None:
            continue
        if geom.geom_type == "Point":
            lon, lat = geom.x, geom.y
        else:
            lon, lat = geom.centroid.x, geom.centroid.y

        bbox = _bbox_from_point(lon, lat, config.chip_size_m, config.epsg)
        try:
            composite = load_naip_composite(
                NaipCompositeConfig(
                    bbox=bbox,
                    start_date=config.start_date,
                    end_date=config.end_date,
                    epsg=config.epsg,
                    resolution=config.resolution,
                    max_items=config.max_items,
                    chunksize=config.chunksize,
                )
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Failed NAIP chip for {plant_id}: {exc}")
            results.append(
                {
                    "index": idx,
                    "plant_id": plant_id,
                    "status": "error",
                    "filename": "",
                    "error": str(exc),
                }
            )
            continue

        try:
            import rioxarray  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("rioxarray is required to write GeoTIFF.") from exc

        composite = composite.rio.write_crs(f"EPSG:{config.epsg}", inplace=False)
        composite.rio.to_raster(out_path)
        print(f"Success NAIP chip for {plant_id}: {out_path}")
        elapsed = time.time() - start_time
        completed_downloads += 1
        if ema_seconds is None:
            ema_seconds = elapsed
        else:
            ema_seconds = ema_alpha * elapsed + (1 - ema_alpha) * ema_seconds
        remaining = max(0, total_to_download - completed_downloads)
        eta_seconds = (ema_seconds or 0.0) * remaining
        print(
            f"NAIP downloads: {completed_downloads}/{total_to_download} "
            f"avg={ema_seconds:.1f}s ETA~{eta_seconds/60:.1f}m"
        )
        results.append(
            {
                "index": idx,
                "plant_id": plant_id,
                "status": "created",
                "filename": str(out_path),
            }
        )

        del composite
        gc.collect()

    report_path = config.naip_dir / "naip_chip_report.csv"
    pd.DataFrame(results).to_csv(report_path, index=False)
