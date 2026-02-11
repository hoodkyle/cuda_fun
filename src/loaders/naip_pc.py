"""NAIP loader via Microsoft Planetary Computer.

Produces a median composite for a given period and AOI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple


@dataclass
class NaipCompositeConfig:
    bbox: Tuple[float, float, float, float]
    start_date: str
    end_date: str
    epsg: int = 3857
    resolution: float = 1.0
    max_items: Optional[int] = 6
    chunksize: int = 2048


def _require(module_name: str, install_hint: str) -> None:
    raise ImportError(f"Missing dependency '{module_name}'. Install with: {install_hint}")


def _safe_imports():
    try:
        import planetary_computer  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("planetary-computer", "pip install planetary-computer")
        raise exc
    try:
        import pystac_client  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("pystac-client", "pip install pystac-client")
        raise exc
    try:
        import xarray as xr  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("xarray", "pip install xarray")
        raise exc
    try:
        import rioxarray  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _require("rioxarray", "pip install rioxarray")
        raise exc
    try:
        from pyproj import Transformer  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("pyproj", "pip install pyproj")
        raise exc
    try:
        import numpy as np  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("numpy", "pip install numpy")
        raise exc
    try:
        from rasterio.transform import from_origin  # type: ignore
        from rasterio.enums import Resampling  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("rasterio", "pip install rasterio")
        raise exc

    return planetary_computer, pystac_client, xr, Transformer, np, from_origin, Resampling


def _parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value)


def load_naip_composite(config: NaipCompositeConfig):
    """Load NAIP composite from Planetary Computer.

    Returns:
        xarray.DataArray with bands as a dimension.
    """

    planetary_computer, pystac_client, xr, Transformer, np, from_origin, Resampling = _safe_imports()

    _ = _parse_date(config.start_date)
    _ = _parse_date(config.end_date)

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["naip"],
        bbox=config.bbox,
        datetime=f"{config.start_date}/{config.end_date}",
    )

    items = list(search.items())
    if config.max_items:
        items = items[: config.max_items]
    if not items:
        raise ValueError("No NAIP items found for the given search parameters.")

    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{config.epsg}", always_xy=True)
    minx, miny, maxx, maxy = transformer.transform_bounds(*config.bbox)

    width = int(np.ceil((maxx - minx) / config.resolution))
    height = int(np.ceil((maxy - miny) / config.resolution))
    transform = from_origin(minx, maxy, config.resolution, config.resolution)

    stacks = []
    for item in items:
        asset = item.assets.get("image")
        if asset is None:
            continue
        href = asset.href
        import rioxarray

        da = rioxarray.open_rasterio(href, masked=True)
        da = da.rio.reproject(
            f"EPSG:{config.epsg}",
            transform=transform,
            shape=(height, width),
            resampling=Resampling.bilinear,
        )
        da = da.assign_coords(band=["red", "green", "blue", "nir"])
        da = da.expand_dims(time=[item.datetime])
        stacks.append(da)

    if not stacks:
        raise ValueError("No NAIP assets available for the given search parameters.")

    data = xr.concat(stacks, dim="time", join="exact")
    composite = data.median(dim="time", skipna=True)
    return composite


def default_small_bbox() -> Tuple[float, float, float, float]:
    """Return a small default bbox (Seattle downtown) for quick tests."""

    return (-122.342, 47.610, -122.338, 47.613)
