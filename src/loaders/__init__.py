"""Dataset loaders for the project."""

from .wri_powerplants import (
    WriPowerPlantRecord,
    WriPowerPlantDataset,
    download_wri_powerplants,
    load_wri_powerplants,
    load_wri_powerplants_df,
    wri_points_to_shapefile,
)
from .sentinel2_pc import (
    Sentinel2CompositeConfig,
    default_small_bbox,
    load_sentinel2_composite,
)
from .naip_pc import (
    NaipCompositeConfig,
    load_naip_composite,
)
from .wri_naip_chips import (
    WriNaipChipConfig,
    build_wri_naip_chips,
)
from .naip_negative_sampler import (
    NaipNegativeConfig,
    identify_negative_chips,
    download_negative_chips,
)
from .naip_chip_inventory import (
    NaipChipInventoryReport,
    inventory_naip_chips,
)

__all__ = [
    "WriPowerPlantRecord",
    "WriPowerPlantDataset",
    "download_wri_powerplants",
    "load_wri_powerplants",
    "load_wri_powerplants_df",
    "wri_points_to_shapefile",
    "Sentinel2CompositeConfig",
    "default_small_bbox",
    "load_sentinel2_composite",
    "NaipCompositeConfig",
    "load_naip_composite",
    "WriNaipChipConfig",
    "build_wri_naip_chips",
    "NaipNegativeConfig",
    "identify_negative_chips",
    "download_negative_chips",
    "NaipChipInventoryReport",
    "inventory_naip_chips",
]
