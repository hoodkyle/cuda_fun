"""
Scaffold for training a transformer on Landsat 8 imagery with point-based microdata labels.

This script is intentionally a starting point. Fill in the dataset-specific loaders in
`build_point_labels()` and `build_landsat_dataset()` once you've chosen the sources.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


@dataclass
class Config:
    landsat_root: Path
    points_path: Path
    output_dir: Path
    batch_size: int = 32
    num_epochs: int = 5
    lr: float = 1e-4
    num_workers: int = 4
    image_size: int = 224
    num_classes: int = 2


class LandsatPointDataset(Dataset):
    """
    Placeholder dataset for pairing Landsat 8 image chips with point-based labels.

    Expected output:
      - image tensor: (C, H, W)
      - label tensor: (num_classes,) or scalar class index
    """

    def __init__(
        self,
        image_chips: List[Path],
        labels: List[int],
        image_size: int,
    ) -> None:
        self.image_chips = image_chips
        self.labels = labels
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.image_chips)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: replace with real Landsat 8 chip loading + preprocessing.
        # Placeholder: random data for smoke-testing.
        image = torch.rand(6, self.image_size, self.image_size)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


class SimpleViT(nn.Module):
    """
    Minimal ViT-style encoder using Torch nn.TransformerEncoder.
    """

    def __init__(self, in_channels: int, image_size: int, patch_size: int, num_classes: int, dim: int = 256):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = in_channels * patch_size * patch_size

        self.proj = nn.Linear(self.patch_dim, dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)
        x = x.contiguous().view(b, c, -1, p, p)
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(b, self.num_patches, -1)
        x = self.proj(x)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed

        x = self.encoder(x)
        x = x[:, 0]
        return self.mlp_head(x)


def build_point_labels(points_path: Path) -> List[int]:
    """
    TODO: implement point-label parsing.

    Expected input: GeoJSON/GeoPackage/CSV with point coordinates and labels.
    Returns a list of labels aligned with `image_chips`.
    """

    # Placeholder: binary labels
    return [0, 1] * 256


def build_landsat_dataset(landsat_root: Path, points_path: Path, image_size: int) -> LandsatPointDataset:
    """
    TODO: implement chip extraction or precomputed chip indexing.

    Strategy:
      1) Read point geometries.
      2) Sample Landsat 8 imagery around each point (chip extraction).
      3) Store chips or lazily read and crop on the fly.
    """

    labels = build_point_labels(points_path)
    # Placeholder paths for chips
    image_chips = [landsat_root / f"chip_{i}.tif" for i in range(len(labels))]
    return LandsatPointDataset(image_chips=image_chips, labels=labels, image_size=image_size)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(1, len(loader))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--landsat-root", required=True, type=Path)
    parser.add_argument("--points-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=2)
    args = parser.parse_args()

    cfg = Config(
        landsat_root=args.landsat_root,
        points_path=args.points_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        num_workers=args.num_workers,
        image_size=args.image_size,
        num_classes=args.num_classes,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_landsat_dataset(cfg.landsat_root, cfg.points_path, cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)

    model = SimpleViT(in_channels=6, image_size=cfg.image_size, patch_size=16, num_classes=cfg.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for epoch in range(cfg.num_epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, device)
        print(f"epoch={epoch} loss={avg_loss:.4f}")

    torch.save(model.state_dict(), cfg.output_dir / "landsat_points_vit.pt")


if __name__ == "__main__":
    main()
