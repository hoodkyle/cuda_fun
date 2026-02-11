"""Loader for the WRI Global Power Plant Database.

This module downloads the WRI dataset (CSV) and exposes a typed loader that
returns records suitable for geospatial sampling or label joins.

Notes:
- WRI distributes releases as downloadable files (no official public API).
- You can pass multiple URLs to `download_wri_powerplants` to fetch multiple files.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import requests


@dataclass(frozen=True)
class WriPowerPlantRecord:
    """A minimal representation of a WRI power plant record."""

    plant_id: str
    name: str
    latitude: float
    longitude: float
    country: str
    primary_fuel: str
    capacity_mw: Optional[float]
    source_url: Optional[str] = None


@dataclass
class WriPowerPlantDataset:
    """Container for WRI power plant records."""

    records: List[WriPowerPlantRecord]

    def __len__(self) -> int:
        return len(self.records)


def _stream_download(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_wri_powerplants(
    urls: Iterable[str],
    download_dir: Path,
    expected_sha256: Optional[str] = None,
    overwrite: bool = False,
) -> List[Path]:
    """Download one or more WRI files to `download_dir`.

    Args:
        urls: One or more file URLs (CSV or zipped releases).
        download_dir: Folder to save downloads.
        expected_sha256: Optional checksum to verify the first file.
        overwrite: If True, re-download even if file exists.
    """

    paths: List[Path] = []
    for url in urls:
        filename = url.split("/")[-1]
        dest = download_dir / filename
        if overwrite or not dest.exists():
            _stream_download(url, dest)
        if expected_sha256 and dest.exists():
            actual = _sha256(dest)
            if actual != expected_sha256:
                raise ValueError(f"Checksum mismatch for {dest}: {actual} != {expected_sha256}")
        paths.append(dest)
    return paths


def _parse_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_wri_powerplants(csv_path: Path) -> WriPowerPlantDataset:
    """Load WRI power plants from a CSV file path."""

    records: List[WriPowerPlantRecord] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lat = _parse_float(row.get("latitude"))
            lon = _parse_float(row.get("longitude"))
            if lat is None or lon is None:
                continue
            records.append(
                WriPowerPlantRecord(
                    plant_id=str(row.get("gppd_idnr", "")),
                    name=str(row.get("name", "")),
                    latitude=lat,
                    longitude=lon,
                    country=str(row.get("country", "")),
                    primary_fuel=str(row.get("primary_fuel", "")),
                    capacity_mw=_parse_float(row.get("capacity_mw")),
                    source_url=row.get("source"),
                )
            )
    return WriPowerPlantDataset(records=records)


def load_wri_powerplants_df(csv_path: Path, country_filter: Optional[str] = "USA") -> pd.DataFrame:
    """Load WRI power plants from a CSV file path into a pandas DataFrame.

    Args:
        csv_path: Path to the WRI CSV file.
        country_filter: Optional 3-letter ISO country code (e.g., "USA").
    """

    df = pd.read_csv(csv_path)
    if country_filter:
        df = df[df["country"] == country_filter].reset_index(drop=True)
    return df


def wri_points_to_shapefile(
    csv_path: Path,
    output_path: Path,
    country_filter: Optional[str] = "USA",
    primary_fuel_filter: Optional[str] = None,
    target_epsg: int = 3857,
) -> Path:
    """Create a shapefile from WRI points (lat/lon) with attributes.

    The resulting shapefile is reprojected to `target_epsg` for alignment with
    Sentinel-2 GeoTIFFs (test output uses EPSG:3857).
    """

    try:
        import geopandas as gpd  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ImportError("Missing dependency 'geopandas'. Install with: pip install geopandas") from exc

    df = load_wri_powerplants_df(csv_path, country_filter=country_filter)
    if primary_fuel_filter:
        df = df[df["primary_fuel"] == primary_fuel_filter].reset_index(drop=True)
    if "latitude" not in df.columns or "longitude" not in df.columns:
        raise ValueError("CSV is missing required latitude/longitude columns.")

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )

    if target_epsg:
        gdf = gdf.to_crs(epsg=target_epsg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="ESRI Shapefile")
    return output_path
