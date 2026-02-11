"""Sample NAIP negative chips using OSM (Overpass) building footprints."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Iterable, Optional, Tuple
import random
import time

import geopandas as gpd
import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import Point

from .naip_pc import NaipCompositeConfig, load_naip_composite


CONUS_BBOX = (-125.0, 24.5, -66.9, 49.5)
DEFAULT_BUILDING_REGEX = "warehouse|industrial|commercial|retail|hangar|construction|greenhouse"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
]


@dataclass
class NaipNegativeConfig:
    wri_shapefile: Path
    output_dir: Path
    num_chips: int
    chip_size_px: int = 384
    resolution: float = 1.0
    epsg: int = 3857
    start_date: str = "2019-01-01"
    end_date: str = "2021-12-31"
    max_items: Optional[int] = 1
    chunksize: int = 512
    seed: int = 1337
    urban_ratio: float = 0.5
    building_regex: str = DEFAULT_BUILDING_REGEX
    min_distance_km: float = 2.0
    jitter_m: float = 100.0
    tile_deg: float = 0.2
    max_attempts: Optional[int] = 1200
    urban_threshold: int = 15
    max_buildings_per_tile: int = 5  # K: max buildings to sample per tile
    skip_existing_tiles: bool = True

    @property
    def chip_size_m(self) -> float:
        return float(self.chip_size_px) * float(self.resolution)


def _overpass_query(bbox: Tuple[float, float, float, float], building_regex: Optional[str]) -> str:
    min_lon, min_lat, max_lon, max_lat = bbox
    south, west, north, east = min_lat, min_lon, max_lat, max_lon
    if building_regex:
        building_filter = f"[\"building\"~\"{building_regex}\"]"
    else:
        building_filter = "[\"building\"]"
    power_exclude = "[\"power\"!~\"plant|generator|substation\"]"
    return (
        "[out:json][timeout:60];("
        f"node{building_filter}{power_exclude}({south},{west},{north},{east});"
        f"way{building_filter}{power_exclude}({south},{west},{north},{east});"
        f"relation{building_filter}{power_exclude}({south},{west},{north},{east});"
        ");out center;"
    )


def _fetch_building_centers(bbox: Tuple[float, float, float, float], building_regex: Optional[str]) -> list[dict]:
    query = _overpass_query(bbox, building_regex)
    last_exc: Optional[Exception] = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            t0 = time.time()
            response = requests.post(
                endpoint,
                data=query,
                timeout=120,
                headers={"User-Agent": "cuda_fun/naip_negative_sampler"},
            )
            response.raise_for_status()
            data = response.json()
            dt = time.time() - t0
            print(f"Overpass OK ({endpoint}) in {dt:.2f}s")
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.5)
    else:
        raise RuntimeError(f"Overpass request failed: {last_exc}")
    results = []
    for elem in data.get("elements", []):
        tags = elem.get("tags", {})
        if "lat" in elem and "lon" in elem:
            lat, lon = elem["lat"], elem["lon"]
        else:
            center = elem.get("center") or {}
            lat, lon = center.get("lat"), center.get("lon")
        if lat is None or lon is None:
            continue
        results.append({"lat": lat, "lon": lon, "tags": tags})
    return results


def _bbox_from_center(lon: float, lat: float, size_m: float, epsg: int) -> Tuple[float, float, float, float]:
    half = size_m / 2.0
    to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    x, y = to_m.transform(lon, lat)
    minx, miny, maxx, maxy = x - half, y - half, x + half, y + half
    minlon, minlat = to_wgs84.transform(minx, miny)
    maxlon, maxlat = to_wgs84.transform(maxx, maxy)
    return (minlon, minlat, maxlon, maxlat)


def _jitter_point(lon: float, lat: float, jitter_m: float, epsg: int, rng: random.Random) -> Tuple[float, float]:
    to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    x, y = to_m.transform(lon, lat)
    dx = rng.uniform(-jitter_m, jitter_m)
    dy = rng.uniform(-jitter_m, jitter_m)
    x2, y2 = x + dx, y + dy
    return to_wgs84.transform(x2, y2)


def _format_name(lat: float, lon: float) -> str:
    def fmt(v: float) -> str:
        s = f"{v:.5f}"
        return s.replace("-", "m").replace(".", "p")

    return f"naip_neg_{fmt(lat)}_{fmt(lon)}.tif"


def _parse_name_lat_lon(name: str) -> Optional[Tuple[float, float]]:
    if not name.startswith("naip_neg_") or not name.endswith(".tif"):
        return None
    stem = name[len("naip_neg_") : -len(".tif")]
    try:
        lat_str, lon_str = stem.split("_", 1)
        lat = float(lat_str.replace("m", "-").replace("p", "."))
        lon = float(lon_str.replace("m", "-").replace("p", "."))
    except Exception:  # noqa: BLE001
        return None
    return lat, lon


def _tile_index(lon: float, lat: float, tile_deg: float) -> Optional[Tuple[int, int]]:
    west, south, east, north = CONUS_BBOX
    if not (west <= lon < east and south <= lat < north):
        return None
    i = int((lon - west) // tile_deg)
    j = int((lat - south) // tile_deg)
    return (i, j)


def _build_wri_index(wri_shapefile: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(wri_shapefile)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(epsg=3857)
    return gdf


def _far_from_powerplants(lon: float, lat: float, wri_gdf: gpd.GeoDataFrame, min_distance_m: float) -> bool:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x, y = transformer.transform(lon, lat)
    point = Point(x, y)
    if wri_gdf.empty:
        return True
    sindex = wri_gdf.sindex
    if sindex is None:
        return point.distance(wri_gdf.unary_union) >= min_distance_m
    bbox = (x - min_distance_m, y - min_distance_m, x + min_distance_m, y + min_distance_m)
    candidates = list(sindex.intersection(bbox))
    if not candidates:
        return True
    return point.distance(wri_gdf.iloc[candidates].unary_union) >= min_distance_m


def _classify_tile(buildings: list[dict], urban_threshold: int) -> str:
    return "urban" if len(buildings) >= urban_threshold else "rural"


def _sample_tiles(
    config: NaipNegativeConfig,
) -> list[dict]:
    rng = random.Random(config.seed)
    target_urban = int(config.num_chips * config.urban_ratio)
    target_rural = config.num_chips - target_urban

    wri_gdf = _build_wri_index(config.wri_shapefile)
    min_distance_m = config.min_distance_km * 1000.0

    samples: list[dict] = []
    counts = {"urban": 0, "rural": 0}

    occupied_tiles: set[Tuple[int, int]] = set()
    if config.skip_existing_tiles and config.output_dir.exists():
        for path in config.output_dir.glob("naip_neg_*.tif"):
            parsed = _parse_name_lat_lon(path.name)
            if not parsed:
                continue
            lat, lon = parsed
            tile_idx = _tile_index(lon, lat, config.tile_deg)
            if tile_idx is not None:
                occupied_tiles.add(tile_idx)

    samples: list[dict] = []
    counts = {"urban": 0, "rural": 0}

    attempts = 0
    print("Sampling OSM buildings for negatives...")
    t_start = time.time()
    def can_continue() -> bool:
        if config.max_attempts is None:
            return True
        if config.max_attempts <= 0:
            return True
        return attempts < config.max_attempts

    while can_continue() and (counts["urban"] < target_urban or counts["rural"] < target_rural):
        attempts += 1
        west, south, east, north = CONUS_BBOX
        tile_w = config.tile_deg
        tile_h = config.tile_deg
        min_lon = rng.uniform(west, east - tile_w)
        min_lat = rng.uniform(south, north - tile_h)
        bbox = (min_lon, min_lat, min_lon + tile_w, min_lat + tile_h)
        tile_idx = _tile_index(min_lon, min_lat, config.tile_deg)
        if tile_idx is not None and tile_idx in occupied_tiles:
            print(f"Skipping tile {tile_idx} (existing negatives present)")
            continue

        try:
            buildings = _fetch_building_centers(bbox, config.building_regex)
        except Exception:
            time.sleep(1.0)
            continue
        if not buildings:
            continue

        tile_class = _classify_tile(buildings, config.urban_threshold)
        if tile_class == "urban" and counts["urban"] >= target_urban:
            continue
        if tile_class == "rural" and counts["rural"] >= target_rural:
            continue

        rng.shuffle(buildings)
        # Select up to K random buildings from this tile
        selected_buildings = buildings[:config.max_buildings_per_tile]
        for item in selected_buildings:
            lon, lat = item["lon"], item["lat"]
            if not _far_from_powerplants(lon, lat, wri_gdf, min_distance_m):
                continue
            lon_j, lat_j = _jitter_point(lon, lat, config.jitter_m, config.epsg, rng)
            filename = _format_name(lat_j, lon_j)
            out_path = config.output_dir / filename
            if out_path.exists():
                # Already downloaded, skip
                continue
            samples.append(
                {
                    "lon": lon_j,
                    "lat": lat_j,
                    "tile_class": tile_class,
                    "building": item.get("tags", {}).get("building", "unknown"),
                }
            )
            counts[tile_class] += 1
            if counts["urban"] >= target_urban and counts["rural"] >= target_rural:
                break
        if counts["urban"] >= target_urban and counts["rural"] >= target_rural:
            break

    dt = time.time() - t_start
    print(
        f"Sampling complete in {dt:.1f}s. "
        f"urban={counts['urban']} rural={counts['rural']} attempts={attempts}."
    )

    return samples


def identify_negative_chips(config: NaipNegativeConfig) -> pd.DataFrame:
    print("Identifying negative chip locations...")
    samples = _sample_tiles(config)
    if not samples:
        return pd.DataFrame(columns=["lat", "lon", "tile_class", "building", "filename"])
    df = pd.DataFrame(samples)
    df["filename"] = df.apply(lambda r: _format_name(r["lat"], r["lon"]), axis=1)
    return df


def download_negative_chips(config: NaipNegativeConfig, plan_df: pd.DataFrame) -> pd.DataFrame:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"Downloading {len(plan_df)} negative chips...")

    for idx, row in plan_df.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        filename = str(row["filename"])
        out_path = config.output_dir / filename
        if out_path.exists():
            results.append({"index": idx, "status": "exists", "filename": str(out_path)})
            continue

        print(f"Downloading negative chip {idx + 1}/{len(plan_df)} -> {filename}")
        bbox = _bbox_from_center(lon, lat, config.chip_size_m, config.epsg)
        try:
            t0 = time.time()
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
            composite = composite.rio.write_crs(f"EPSG:{config.epsg}", inplace=False)
            composite.rio.to_raster(out_path)
            dt = time.time() - t0
            results.append({"index": idx, "status": "created", "filename": str(out_path)})
            print(f"Success: {out_path} ({dt:.1f}s)")
            del composite
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            results.append({"index": idx, "status": "error", "filename": "", "error": str(exc)})
            print(f"Failed: {filename} -> {exc}")

    return pd.DataFrame(results)
