"""Dataset for NAIP chip GeoTIFFs with labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class NaipChipRecord:
    path: Path
    label: int


class NaipChipDataset(Dataset):
    def __init__(self, records: list[NaipChipRecord], image_processor, image_size: int = 384) -> None:
        self.records = records
        self.image_processor = image_processor
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def _read_rgb(self, path: Path) -> Image.Image:
        with rasterio.open(path) as src:
            data = src.read([1, 2, 3])
        data = np.transpose(data, (1, 2, 0))
        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)
        return Image.fromarray(data)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        image = self._read_rgb(record.path)
        processed = self.image_processor(images=image, return_tensors="pt")
        pixel_values = processed["pixel_values"].squeeze(0)
        return {"pixel_values": pixel_values, "labels": record.label}


def load_naip_labels_csv(csv_path: Path, naip_dir: Path) -> list[NaipChipRecord]:
    df = pd.read_csv(csv_path)
    if "filename" not in df.columns or "label" not in df.columns:
        raise ValueError("Labels CSV must contain 'filename' and 'label' columns.")
    records = []
    for _, row in df.iterrows():
        path = naip_dir / str(row["filename"])
        records.append(NaipChipRecord(path=path, label=int(row["label"])))
    return records
