"""Sentinel-2 L2A loader via Microsoft Planetary Computer.

Produces a median composite for a given period and AOI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional, Sequence, Tuple


@dataclass
class Sentinel2CompositeConfig:
    bbox: Tuple[float, float, float, float]
    start_date: str
    end_date: str
    max_cloud_cover: float = 20.0
    include_swir: bool = False
    epsg: int = 4326
    resolution: float = 10.0
    max_items: Optional[int] = 12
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
        import stackstac  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("stackstac", "pip install stackstac")
        raise exc
    try:
        import xarray as xr  # type: ignore
    except Exception as exc:  # noqa: BLE001
        _require("xarray", "pip install xarray")
        raise exc

    return planetary_computer, pystac_client, stackstac, xr


def _parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _build_band_list(include_swir: bool) -> Sequence[str]:
    bands = ["B02", "B03", "B04", "B08", "SCL"]
    if include_swir:
        bands.extend(["B11", "B12"])
    return bands


def _mask_scl(data, scl_band_name: str = "SCL"):
    # SCL classes to mask: 3 (cloud shadow), 8 (cloud medium prob), 9 (cloud high prob),
    # 10 (thin cirrus), 11 (snow/ice)
    invalid = {3, 8, 9, 10, 11}
    scl = data.sel(band=scl_band_name)
    mask = ~scl.isin(list(invalid))
    return data.where(mask)


def load_sentinel2_composite(config: Sentinel2CompositeConfig):
    """Load Sentinel-2 L2A composite from Planetary Computer.

    Returns:
        xarray.DataArray with bands as a dimension.
    """

    planetary_computer, pystac_client, stackstac, xr = _safe_imports()

    _ = _parse_date(config.start_date)
    _ = _parse_date(config.end_date)

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=config.bbox,
        datetime=f"{config.start_date}/{config.end_date}",
        query={"eo:cloud_cover": {"lt": config.max_cloud_cover}},
    )

    items = list(search.items())
    if config.max_items:
        items = items[: config.max_items]
    if not items:
        raise ValueError("No Sentinel-2 items found for the given search parameters.")

    band_list = _build_band_list(config.include_swir)

    data = stackstac.stack(
        items,
        assets=band_list,
        epsg=config.epsg,
        resolution=config.resolution,
        rescale=False,
        chunksize=config.chunksize,
    )

    data = _mask_scl(data)
    # Drop SCL after masking
    data = data.drop_sel(band="SCL")

    composite = data.median(dim="time", skipna=True)
    return composite


def default_small_bbox() -> Tuple[float, float, float, float]:
    """Return a small default bbox (Seattle downtown) for quick tests."""

    return (-122.356, 47.606, -122.330, 47.620)
